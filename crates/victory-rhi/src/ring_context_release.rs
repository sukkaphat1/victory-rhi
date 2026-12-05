//! Genuine scheduler job-end relinquishment of a retained allocator.
//! Only the closed-list case is admitted: the original close is a no-op
//! and cannot recursively allocate. No host completion, free-slot
//! publication, scheduler credit or additional wait is inferred.
use super::{
    Mode, Site,
    ring_owner_release::{self, Table},
    ring_provenance::{self, PoolClass},
    shadow::{self, Shadow},
    tramp::{Jump, ShadowSite},
    tracker_close::{read, writable},
};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

static BASE: AtomicUsize = AtomicUsize::new(0);
static GRAPHICS: Shadow = Shadow::new("RING_CONTEXT_RELEASE_G", ShadowSite {
    site: Site { name: "RING_CONTEXT_RELEASE_G", rva: 0x4daa110,
        expected: &[0x56, 0x53, 0x48, 0x83, 0xec, 0x28] },
    insns: &[&[0x56], &[0x53], &[0x48, 0x83, 0xec, 0x28]], jump: Jump::Near5,
});
static COMPUTE: Shadow = Shadow::new("RING_CONTEXT_RELEASE_C", ShadowSite {
    site: Site { name: "RING_CONTEXT_RELEASE_C", rva: 0x4fb3b70,
        expected: &[0x56, 0x48, 0x83, 0xec, 0x30] },
    insns: &[&[0x56], &[0x48, 0x83, 0xec, 0x30]], jump: Jump::Near5,
});

#[derive(Clone, Copy)]
enum Path { Graphics, Compute }
impl Path {
    fn offset(self) -> usize { match self { Self::Graphics => 0x12780, Self::Compute => 0x12300 } }
    fn packet(self) -> usize { match self { Self::Graphics => 0x590, Self::Compute => 0x110 } }
    fn arena(self) -> usize { match self { Self::Graphics => 0x5d0, Self::Compute => 0x150 } }
    fn close(self) -> usize { match self { Self::Graphics => 0x7270, Self::Compute => 0x10e0b0 } }
    fn sideband(self) -> usize { match self { Self::Graphics => 0x4daa1c0, Self::Compute => 0x4fb3be0 } }
    fn class(self) -> PoolClass { match self { Self::Graphics => PoolClass::Graphics, Self::Compute => PoolClass::Compute } }
    fn hook(self) -> &'static Shadow { match self { Self::Graphics => &GRAPHICS, Self::Compute => &COMPUTE } }
}

// Verify the unpublished root/packet chain and the existing sideband
// producer's fast reservation. The recording caller owns the cursor and
// chain; the original producer remains authoritative for reclamation.
fn sideband_ready(list: usize, path: Path) -> Option<()> {
    let arena = list.checked_sub(path.arena())?;
    let root = read::<usize>(list.checked_sub(path.packet())?)?;
    let base = read::<usize>(arena)?;
    let cap = read::<u32>(arena + 8)? as usize;
    let cursor = read::<u32>(arena + 0x10)? as usize;
    let limit = read::<u32>(arena + 0x20)? as usize;
    let end = base.checked_add(cap)?;
    let next = base.checked_add(cursor)?.checked_add(7)? & !7;
    let next_end = next.checked_add(0x7c)?;
    if base == 0 || cursor > cap || limit > cap || next_end > end
        || !(limit > next_end - base || cursor >= limit)
        || !writable(next, 0x78) || !writable(arena, path.arena() + 0x88)
    { return None; }
    if matches!(path, Path::Graphics) {
        list.checked_add(0x352c8)?;
        if !writable(list + 0x352b8, 16) { return None; }
    }
    let extent = |at: usize, len: usize| {
        at >= base && at & 7 == 0 && at.checked_add(len).is_some_and(|e|
            e <= end && (e <= next || at >= next_end))
    };
    if !extent(root, 0x70) || read::<usize>(root)? != arena { return None; }
    let tail = read::<usize>(list + 0x58)?;
    let mut field = root + 0x58;
    let mut previous = 0;
    for _ in 0..4096 {
        let packet = read::<usize>(field)?;
        if packet == 0 {
            return (field == tail && writable(field, 8)
                && (previous == 0 || read::<usize>(list + 0x60)? == previous)).then_some(());
        }
        if !extent(packet, 0x78) || packet == root || packet + 0x70 == field { return None; }
        previous = field;
        field = packet + 0x70;
    }
    None
}

/// The caller at job finish owns the live context. Require an actual
/// retained current bump node, its allocator/serial, and the existing
/// pending retirement chain. We neither close an unrelated context nor
/// acquire an outer scheduler lock. Every unsupported case is refused
/// before the first callback or mutation.
fn prepare(
    table: Table, list: usize, path: Path, retained: impl FnOnce(usize, usize) -> bool,
) -> Option<(usize, usize)> {
    let ctx = list.checked_sub(path.offset()).filter(|&p| p != 0)?;
    let packet_field = list.checked_sub(path.packet())?;
    list.checked_add(0x1b1a4)?;
    if read::<usize>(packet_field)? == 0
        || read::<u8>(ctx + 0xc)? != 1
        || read::<usize>(ctx + 0x12198)? == 0
        || read::<usize>(list + 0x48)? != 0
        || read::<u32>(list + 0x1b1a0)? != 0
        || read::<usize>(list + 0x18)? != 0
        || !writable(list + 8, 16)
        || !writable(list + 0x58, 16)
        || !writable(list + 0x88, 20)
    { return None; }
    let allocator = read::<usize>(list + 8)?;
    let node = read::<usize>(list + 0x88)?;
    if allocator == 0 || node == 0 || read::<usize>(list + 0x10)? != node
        || !ring_owner_release::can_release_final(table, ctx, node, list + 0x80)
        || !retained(node, allocator)
    { return None; }
    sideband_ready(list, path)?;
    Some((ctx, node))
}

fn put(at: usize, value: usize) {
    unsafe { (at as *mut usize).write_unaligned(value) }
}

/// Match the original final (flag-false graphics or compute) sequence.
/// The original close was proven to be an empty no-op; the actual
/// release leaf and sideband finalizer stay at their original positions.
/// No fallback or duplicate release is possible past the first write.
fn relinquish(
    table: Option<Table>, list: usize, path: Path,
    retained: impl FnOnce(usize, usize) -> bool,
    close: impl FnOnce(usize), release: impl FnOnce(usize, usize),
    sideband: impl FnOnce(usize), original: impl FnOnce() -> usize,
) -> usize {
    let Some((ctx, node)) = table.and_then(|t| prepare(t, list, path, retained)) else {
        path.hook().stats.skip();
        return original();
    };
    close(list);
    // The graphics original clears room before the two pointers;
    // compute clears the pointers first. Both remove the bump reference
    // before releasing it, then detach the retained allocator/node.
    let clear_room = || unsafe { ((list + 0x98) as *mut u32).write_unaligned(0) };
    if matches!(path, Path::Graphics) { clear_room(); }
    put(list + 0x88, 0);
    put(list + 0x90, 0);
    if matches!(path, Path::Compute) { clear_room(); }
    release(ctx, node);
    put(list + 8, 0);
    put(list + 0x10, 0);
    sideband(list);
    put(list + 0x58, 0);
    put(list + 0x60, 0);
    path.hook().stats.matches.fetch_add(1, Relaxed);
    // The original reloads this pointer after the sideband callback.
    unsafe { ((list - path.packet()) as *const usize).read_unaligned() }
}

fn run(list: usize, path: Path, original: impl FnOnce() -> usize) -> usize {
    let base = BASE.load(Relaxed);
    let close: extern "win64" fn(usize) = unsafe { std::mem::transmute(base + path.close()) };
    let release: extern "win64" fn(usize, usize) = unsafe { std::mem::transmute(base + 0x4d9f4f0) };
    let sideband: extern "win64" fn(usize) = unsafe { std::mem::transmute(base + path.sideband()) };
    relinquish(Table::live(base), list, path,
        |node, allocator| ring_provenance::retained_slot(path.class(), node, allocator),
        |l| close(l), |ctx, node| release(ctx, node), |l| sideband(l), original)
}

extern "win64" fn graphics(list: usize, retain: u8) -> usize {
    let original: extern "win64" fn(usize, u8) -> usize = unsafe { std::mem::transmute(GRAPHICS.original()) };
    GRAPHICS.stats.calls.fetch_add(1, Relaxed);
    if retain != 0 { GRAPHICS.stats.skip(); return original(list, retain); }
    run(list, Path::Graphics, || original(list, retain))
}
extern "win64" fn compute(list: usize) -> usize {
    let original: extern "win64" fn(usize) -> usize = unsafe { std::mem::transmute(COMPUTE.original()) };
    COMPUTE.stats.calls.fetch_add(1, Relaxed);
    run(list, Path::Compute, || original(list))
}

pub(super) fn install(base: usize, size: usize) {
    if base == 0 || base.checked_add(size).is_none() || !ring_provenance::enabled() { return; }
    let checked = |checks: &[(usize, usize, u64)]| checks.iter().all(|&(rva, n, hash)| {
        rva.checked_add(n).is_some_and(|end| end <= size)
            && super::ring_outer::fingerprint(unsafe {
                std::slice::from_raw_parts((base + rva) as *const u8, n)
            }) == hash
    });
    if !checked(&[
        (0x4d9f4f0, 5, 0x99badebf88fba97d),
        (0x4da9f80, 0x35, 0x64152ec2fec07a34),
        (0x43c45ef, 0x1b, 0xc8ec16c9af20cdab),
    ]) { return; }
    BASE.store(base, Relaxed);
    for (path, wrapper, checks) in [
        (Path::Graphics, graphics as *const () as usize, &[
            (0x4daa110, 0xa6, 0x4c6c23971ae7361b),
            (0x4da9fc0, 0x141, 0x443e72799217aa2a),
            (0x7270, 0xb3, 0x70522bdc185b6cc3),
            (0x4e34010, 5, 0x0a97e4ec98496a1f),
            (0x4e34020, 0xe, 0x43ad880e6727470d),
            (0x4daa1c0, 0x2b, 0xd603d301fbebb4f6),
            (0x4da9e70, 0x42, 0xc08dd19a4c235f65),
            (0x4f202c0, 0x5e, 0x4363a5f1e7db1adf),
            (0x4f20320, 0x11e, 0x88e6b610bef77983),
        ][..]),
        (Path::Compute, compute as *const () as usize, &[
            (0x4fb3b70, 0x6c, 0x7af87c1efe9c2cee),
            (0x4fb3ad0, 0x9b, 0x75aca914bc055037),
            (0x10e0b0, 0xb3, 0x4d91aec24214ab76),
            (0x4da6190, 5, 0x0a97e4ec98496a1f),
            (0x4da61a0, 0xe, 0x05044c401f59530b),
            (0x4fb3be0, 0x2b, 0x4ec4be76f5c77621),
            (0x4fb3ab0, 0x20, 0x6076c18b5f7bd9a4),
            (0x52234f0, 0x10, 0x75b9ff39ca556d69),
            (0x5223500, 0x10b, 0x3e4437c4b4c5cd3c),
        ][..]),
    ] {
        let hook = path.hook();
        if Mode::of(hook.name) == Mode::On && checked(checks) {
            let _ = shadow::install_replacement(base, size, hook, wrapper);
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    [(&GRAPHICS, "graphics"), (&COMPUTE, "compute")].into_iter()
        .filter(|(hook, _)| hook.stats.installed.load(Relaxed))
        .map(|(hook, name)| format!("{name}: released={} original={}",
            hook.stats.matches.load(Relaxed), hook.stats.skipped.load(Relaxed)))
        .reduce(|a, b| a + "; " + &b)
        .map(|s| format!("title retained context release: {s}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    struct Fixture {
        context: Vec<u64>, nodes: Vec<u64>, storage: Vec<u64>, table: Table, path: Path,
    }
    impl Fixture {
        fn new(path: Path) -> Self {
            let mut context = vec![0; (path.offset() + 0x352c8) / 8];
            let mut nodes = vec![0; 0x58 * 2 / 8];
            let mut storage = vec![0u64; 0x1000 / 8];
            let ctx = context.as_mut_ptr() as usize;
            let node = nodes.as_mut_ptr() as usize;
            let list = ctx + path.offset();
            let arena = list - path.arena();
            let root = storage.as_mut_ptr() as usize;
            let table = Table::test_table(node, 2, 0x100000, 0x1000);
            nodes[0x10 / 8] = 0x100000;
            nodes[0x18 / 8] = u64::MAX - 1;
            nodes[0x20 / 8] = 1;
            nodes[0x40 / 8] = ctx as u64;
            nodes[0x48 / 8] = 0x100100;
            context[(0x12200) / 8] = (list + 0x80) as u64;
            unsafe { ((ctx + 0xc) as *mut u8).write(1) };
            put(ctx + 0x12198, 0x1111);
            put(arena, root);
            put(arena + 8, 0x1000);
            put(arena + 0x10, 0x70);
            put(root, arena);
            put(list - path.packet(), root);
            put(list + 8, 0x2222);
            put(list + 0x10, node);
            put(list + 0x58, root + 0x58);
            put(list + 0x88, node);
            put(list + 0x90, 0x100200);
            put(list + 0x98, 0xdeadbeef00000080);
            Self { context, nodes, storage, table, path }
        }
        fn ctx(&self) -> usize { self.context.as_ptr() as usize }
        fn list(&self) -> usize { self.ctx() + self.path.offset() }
        fn node(&self) -> usize { self.nodes.as_ptr() as usize }
    }
    #[test]
    fn b159_context_relinquishment_orders_actual_release_and_sideband() {
        for path in [Path::Graphics, Path::Compute] {
            let f = Fixture::new(path);
            let (list, ctx, node) = (f.list(), f.ctx(), f.node());
            let calls = RefCell::new(Vec::new());
            let read_word = |off| read::<usize>(list + off).unwrap();
            let result = relinquish(Some(f.table), list, path,
                |n, a| n == node && a == 0x2222,
                |l| { assert_eq!(l, list); assert_eq!(read_word(8), 0x2222); calls.borrow_mut().push("close"); },
                |c, n| {
                    assert_eq!((c, n), (ctx, node));
                    assert_eq!(read_word(0x88), 0);
                    assert_eq!(read_word(0x90), 0);
                    assert_eq!(read_word(0x98), 0xdeadbeef00000000);
                    assert_eq!(read_word(8), 0x2222);
                    assert_eq!(read_word(0x10), node);
                    assert_eq!(ring_owner_release::release(Some(f.table), c, n,
                        || panic!("unexpected release fallback")), 1);
                    calls.borrow_mut().push("release");
                },
                |l| {
                    assert_eq!(l, list);
                    assert_eq!((read_word(8), read_word(0x10)), (0, 0));
                    assert_eq!(read_word(0x58), f.storage.as_ptr() as usize + 0x58);
                    assert_eq!(read_word(0x80), node);
                    assert_eq!(read::<usize>(node + 0x40), Some(0));
                    assert_eq!(read::<u32>(node + 0x20), Some(0));
                    put(list - path.packet(), 0x5678);
                    calls.borrow_mut().push("sideband");
                }, || panic!("unexpected original"));
            assert_eq!(result, 0x5678);
            assert_eq!(calls.into_inner(), ["close", "release", "sideband"]);
            assert_eq!((read_word(0x58), read_word(0x60)), (0, 0));
            assert_eq!(read::<u64>(node + 0x18), Some(u64::MAX - 1));
            assert_eq!(read::<usize>(node + 0x48), Some(0x100100));
        }
    }

    #[test]
    fn b159_context_relinquishment_refuses_before_any_callback_or_write() {
        for path in [Path::Graphics, Path::Compute] {
            for case in 0..11 {
                let mut f = Fixture::new(path);
                let list = f.list();
                match case {
                    0 => put(list + 0x48, 0x1000),
                    1 => put(list + 0x1b1a0, 1),
                    2 => put(list + 0x10, 0),
                    3 => f.nodes[0x40 / 8] = 0,
                    4 => f.nodes[0x18 / 8] = 9,
                    5 => put(list + 0x18, f.node()),
                    6 => {},
                    7 => f.nodes[0x20 / 8] = 2,
                    8 => put(list + 0x58, 0x3333),
                    9 => put(list - path.arena() + 0x10, 0xff0),
                    10 => unsafe { ((f.ctx() + 0xc) as *mut u8).write(0) },
                    _ => unreachable!(),
                }
                let before = (f.context.clone(), f.nodes.clone(), f.storage.clone());
                let mut fallback = 0;
                assert_eq!(relinquish(Some(f.table), list, path, |_, _| case != 6,
                    |_| panic!("close"), |_, _| panic!("release"), |_| panic!("sideband"),
                    || { fallback += 1; 42 }), 42);
                assert_eq!(fallback, 1);
                assert_eq!((f.context, f.nodes, f.storage), before);
            }
        }
    }
}
