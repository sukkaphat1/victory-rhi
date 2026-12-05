//! Genuine scheduler job-end relinquishment of a retained allocator.
//! Closed and exact open-list cases (including fixed-array barriers
//! and bounded same-arena deferred chains)
//! are admitted at the actual original close boundary. No host completion, free-slot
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
fn sideband_ready(list: usize, path: Path) -> Option<Option<usize>> {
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
    let mut last = None;
    for _ in 0..4096 {
        let packet = read::<usize>(field)?;
        if packet == 0 {
            return (field == tail && writable(field, 8)
                && (previous == 0 || read::<usize>(list + 0x60)? == previous)).then_some(last);
        }
        if !extent(packet, 0x78) || packet == root || packet + 0x70 == field { return None; }
        previous = field;
        last = Some(packet);
        field = packet + 0x70;
    }
    None
}

/// Close appends each deferred packet to the main chain before releasing
/// the list reference. For a nonempty deferred chain, prove both complete
/// disjoint chains are within the same currently occupied, nonwrapping
/// recording-arena interval. The original retains opaque packet payload
/// semantics; we validate only the exact links it mutates.
fn deferred_ready(list: usize, path: Path) -> Option<()> {
    let deferred = read::<usize>(list + 0x68)?;
    let deferred_tail = read::<usize>(list + 0x70)?;
    if deferred == 0 {
        return (deferred_tail == list + 0x68).then_some(());
    }
    let arena = list.checked_sub(path.arena())?;
    let root = read::<usize>(list.checked_sub(path.packet())?)?;
    let base = read::<usize>(arena)?;
    let cursor = read::<u32>(arena + 0x10)? as usize;
    let cap = read::<u32>(arena + 8)? as usize;
    let used_end = base.checked_add(cursor)?;
    let first_packet = root.checked_add(0x70)?;
    if cursor > cap || root < base || first_packet > used_end { return None; }
    // No allocation in the common empty case. The nonempty case bounds
    // scratch and refuses on allocation failure before any native callback.
    let mut extents = Vec::<usize>::new();
    for (head, tail) in [(root + 0x58, read::<usize>(list + 0x58)?),
        (list + 0x68, deferred_tail)] {
        let mut field = head;
        loop {
            let at = read::<usize>(field)?;
            if at == 0 {
                if field != tail || !writable(field, 8) { return None; }
                break;
            }
            if extents.len() >= 4096 || at & 7 != 0 || at < first_packet
                || at.checked_add(0x78)? > used_end
                || !writable(at, 0x78)
            { return None; }
            extents.try_reserve(1).ok()?;
            extents.push(at);
            field = at + 0x70;
        }
    }
    // Reject all aliasing, including cross-chain cycles, duplicate
    // packets and partially overlapping records, not just equal tails.
    extents.sort_unstable();
    if extents.windows(2).any(|w| w[0] + 0x78 > w[1]) { return None; }
    Some(())
}

/// The original Close derives its current packet from the tail minus
/// 0x70, closes the exact list, and on error marks that packet. Require
/// the list/cache association and its owner.
fn open_packet(list: usize, packet: usize, cache_owner: usize) -> Option<()> {
    let com = read::<usize>(list + 0x48)?;
    let entry = read::<usize>(list + 0x50)?;
    let owner = read::<usize>(packet + 0x18)?;
    if com == 0 || entry == 0 || read::<usize>(entry)? != com
        || read::<u8>(packet)? != 0
        || read::<usize>(packet + 8)? != com
        || read::<usize>(packet + 0x10)? != entry
        || (owner != list + 0x20 && (cache_owner == 0 || owner != cache_owner))
        || read::<usize>(list + 0x58)? != packet + 0x70
        || !writable(packet, 0x78)
        || !writable(list + 0x18, 8)
        || !writable(list + 0x48, 8)
        || !writable(list + 0x68, 16)
    { return None; }
    Some(())
}

/// The caller at job finish owns the live context. Require an actual
/// retained current bump node, its allocator/serial, and the existing
/// pending retirement chain. We neither close an unrelated context nor
/// acquire an outer scheduler lock. Every unsupported case is refused
/// before the first callback or mutation.
fn prepare(
    table: Table, list: usize, path: Path, cache_owner: usize,
    retained: impl FnOnce(usize, usize, bool) -> bool,
) -> Option<(usize, usize)> {
    let ctx = list.checked_sub(path.offset()).filter(|&p| p != 0)?;
    let packet_field = list.checked_sub(path.packet())?;
    list.checked_add(0x1b1b8)?;
    if read::<usize>(packet_field)? == 0
        || read::<u8>(ctx + 0xc)? != 1
        || read::<usize>(ctx + 0x12198)? == 0
        || !writable(list + 8, 16)
        || !writable(list + 0x58, 16)
        || !writable(list + 0x88, 20)
    { return None; }
    let allocator = read::<usize>(list + 8)?;
    let node = read::<usize>(list + 0x88)?;
    let open = read::<usize>(list + 0x48)? != 0;
    let list_ref = read::<usize>(list + 0x18)?;
    let groups = read::<u32>(list + 0x1b1a0)?;
    if allocator == 0 || node == 0 || read::<usize>(list + 0x10)? != node
        || (list_ref != 0 && (!open || table.node_for_pointer(list_ref) != Some(node)))
    { return None; }
    let packet = sideband_ready(list, path)?;
    if open {
        open_packet(list, packet?, cache_owner)?;
        deferred_ready(list, path)?;
        // With an existing recording, the original flush sends the
        // exact fixed-array groups through the existing list ABI and
        // clears counters. It cannot enter the title's lazy branch.
        if groups != 0 && !super::batch3::job_final_flush_ready(
            list, read::<usize>(list + 0x48)?) { return None; }
        if !ring_owner_release::can_release_after_close(table, ctx, node, list + 0x80, list_ref != 0) {
            return None;
        }
    } else if groups != 0 || !ring_owner_release::can_release_final(table, ctx, node, list + 0x80) {
        return None;
    }
    if !retained(node, allocator, open) { return None; }
    Some((ctx, node))
}

fn put(at: usize, value: usize) {
    unsafe { (at as *mut usize).write_unaligned(value) }
}

/// Match the original final (flag-false graphics or compute) sequence.
/// The original close is either an empty no-op or closes the exact open
/// recording and drops its separate reference. The actual release leaf
/// and sideband finalizer stay at their original positions.
/// No fallback or duplicate release is possible past the first write.
fn relinquish(
    table: Option<Table>, list: usize, path: Path, cache_owner: usize,
    retained: impl FnOnce(usize, usize, bool) -> bool,
    close: impl FnOnce(usize), release: impl FnOnce(usize, usize),
    sideband: impl FnOnce(usize), original: impl FnOnce() -> usize,
) -> usize {
    let Some((ctx, node)) = table.and_then(|t| prepare(t, list, path, cache_owner, retained)) else {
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
    let cache_rva = match path { Path::Graphics => 0x75e7360, Path::Compute => 0x75e7370 };
    let cache_owner = read::<usize>(base + cache_rva).unwrap_or(0);
    relinquish(Table::live(base), list, path, cache_owner,
        |node, allocator, open| if open {
            ring_provenance::retained_open_slot(path.class(), list, node, allocator)
        } else {
            ring_provenance::retained_slot(path.class(), node, allocator)
        },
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
    if base == 0 || base.checked_add(size).is_none() || size < 0x75e7378
        || !ring_provenance::enabled() { return; }
    let checked = |checks: &[(usize, usize, u64)]| checks.iter().all(|&(rva, n, hash)| {
        rva.checked_add(n).is_some_and(|end| end <= size)
            && super::ring_outer::fingerprint(unsafe {
                std::slice::from_raw_parts((base + rva) as *const u8, n)
            }) == hash
    });
    if !checked(&[
        (0x4d9f4f0, 5, 0x99badebf88fba97d),
        (0x4da9f50, 0x25, 0x9d73e7d2452de1b9),
        (0x4da9f80, 0x35, 0x64152ec2fec07a34),
        (0x55ac620, 4, 0xbb3d1fda605ed9f7),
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
            (0x320e0, 0x50, 0xba75fdaeb7001c42),
            (0x4e8a3a0, 0x3b, 0x4cc1064ae92d8ef2),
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
            (0x4da61b0, 0x44, 0x0623c1315def2968),
            (0x555e600, 0x3a, 0xab56255565fbea7e),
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
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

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
        fn open(&mut self, separate_ref: bool) -> usize {
            let list = self.list();
            let root = self.storage.as_ptr() as usize;
            let packet = root + 0x70;
            let entry = list + 0x20;
            let com = 0x123456;
            put(entry, com);
            put(list + 0x48, com);
            put(list + 0x50, entry);
            put(root + 0x58, packet);
            put(list + 0x60, root + 0x58);
            put(list + 0x58, packet + 0x70);
            put(list + 0x70, list + 0x68);
            put(packet + 8, com);
            put(packet + 0x10, entry);
            put(packet + 0x18, list + 0x20);
            put(list - self.path.arena() + 0x10, 0xe8);
            if separate_ref {
                self.nodes[0x20 / 8] = 2;
                // The real Close passes this backing pointer to its
                // pointer-to-node adapter, not the descriptor address.
                put(list + 0x18, 0x100128);
            }
            packet
        }
        fn recording(&mut self, packet: usize, com: usize) {
            let list = self.list();
            put(list + 0x20, com);
            put(list + 0x48, com);
            put(packet + 8, com);
        }
        fn barriers(&mut self) {
            let list = self.list();
            put(list + 0xa0, (1usize << 32) | 2);
            put(list + 0xa8, list + 0x11178 + 40);
            put(list + 0xb0, (2usize << 32) | 1);
            put(list + 0xb8, list + 0x1160 + 64);
            put(list + 0xc0, (1usize << 32) | 2);
            put(list + 0xc8, list + 0x11178 + 80);
            put(list + 0x1b1a0, 3);
            put(list + 0x1b1a8, (2usize << 32) | 2);
            put(list + 0x1b1b0, 0x1234);
        }
    }
    #[test]
    fn b159_context_relinquishment_orders_actual_release_and_sideband() {
        for path in [Path::Graphics, Path::Compute] {
            let f = Fixture::new(path);
            let (list, ctx, node) = (f.list(), f.ctx(), f.node());
            let calls = RefCell::new(Vec::new());
            let read_word = |off| read::<usize>(list + off).unwrap();
            let result = relinquish(Some(f.table), list, path, 0,
                |n, a, open| n == node && a == 0x2222 && !open,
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
                assert_eq!(relinquish(Some(f.table), list, path, 0, |_, _, _| case != 6,
                    |_| panic!("close"), |_, _| panic!("release"), |_| panic!("sideband"),
                    || { fallback += 1; 42 }), 42);
                assert_eq!(fallback, 1);
                assert_eq!((f.context, f.nodes, f.storage), before);
            }
        }
    }

    #[test]
    fn b160_open_context_closes_exact_packet_then_releases_final_reference() {
        for path in [Path::Graphics, Path::Compute] {
            for separate_ref in [false, true] {
                let mut f = Fixture::new(path);
                let packet = f.open(separate_ref);
                let (list, ctx, node) = (f.list(), f.ctx(), f.node());
                let root = f.storage.as_ptr() as usize;
                let calls = RefCell::new(Vec::new());
                let result = relinquish(Some(f.table), list, path, 0,
                    |n, a, open| n == node && a == 0x2222 && open,
                    |l| {
                        assert_eq!(l, list);
                        assert_eq!(read::<usize>(l + 0x48), Some(0x123456));
                        assert_eq!(read::<usize>(l + 0x58), Some(packet + 0x70));
                        assert_eq!(read::<usize>(packet + 8), Some(0x123456));
                        put(l + 0x48, 0);
                        if separate_ref {
                            let ptr = read::<usize>(l + 0x18).unwrap();
                            let target = f.table.node_for_pointer(ptr).unwrap();
                            assert_eq!(target, node);
                            assert_eq!(ring_owner_release::release(Some(f.table), ctx, target,
                                || panic!("unexpected close ref fallback")), 0);
                            put(l + 0x18, 0);
                        }
                        calls.borrow_mut().push("close");
                    },
                    |c, n| {
                        assert_eq!(read::<usize>(list + 0x48), Some(0));
                        assert_eq!(read::<u32>(node + 0x20), Some(1));
                        assert_eq!(ring_owner_release::release(Some(f.table), c, n,
                            || panic!("unexpected final ref fallback")), 1);
                        calls.borrow_mut().push("release");
                    },
                    |l| {
                        assert_eq!(read::<usize>(l + 8), Some(0));
                        assert_eq!(read::<usize>(l + 0x80), Some(node));
                        assert_eq!(read::<usize>(packet + 0x70), Some(0));
                        assert_eq!(read::<usize>(l + 0x58), Some(packet + 0x70));
                        calls.borrow_mut().push("sideband");
                    }, || panic!("unexpected original"));
                assert_eq!(result, root);
                assert_eq!(calls.into_inner(), ["close", "release", "sideband"]);
                assert_eq!(read::<u64>(node + 0x18), Some(u64::MAX - 1));
                assert_eq!(read::<usize>(node + 0x48), Some(0x100100));
                assert_eq!(read::<usize>(list + 0x58), Some(0));
            }
        }
    }

    #[test]
    fn b160_open_context_refuses_unknown_packet_cache_pointer_or_epoch_before_close() {
        for path in [Path::Graphics, Path::Compute] {
            for case in 0..10 {
                let mut f = Fixture::new(path);
                let packet = f.open(true);
                let list = f.list();
                match case {
                    0 => put(packet + 8, 0x123457),
                    1 => put(packet + 0x10, 0),
                    2 => put(packet + 0x18, 0x123457),
                    3 => put(list + 0x18, f.node()),
                    4 => put(list + 0x18, 0x101000),
                    5 => put(list + 0x68, packet),
                    6 => put(list + 0x70, 0),
                    7 => f.nodes[0x20 / 8] = 3,
                    8 => put(list - path.arena() + 0x10, 0xff0),
                    9 => {},
                    _ => unreachable!(),
                }
                let before = (f.context.clone(), f.nodes.clone(), f.storage.clone());
                assert_eq!(relinquish(Some(f.table), list, path, 0, |_, _, _| case != 9,
                    |_| panic!("close"), |_, _| panic!("release"), |_| panic!("sideband"),
                    || 42), 42);
                assert_eq!((f.context, f.nodes, f.storage), before);
            }
        }
    }

    // The same real ABI consumed by the title's existing-list flush.
    // All work here is CPU-only; the fixture is a synthetic COM table.
    static FLUSH_CALLS: AtomicUsize = AtomicUsize::new(0);
    extern "win64" fn record_barriers(com: usize, count: u32, groups: usize) {
        assert_eq!(count, 3);
        let list = groups - 0xa0;
        assert_eq!(read::<usize>(list + 0x48), Some(com));
        assert_eq!(read::<usize>(groups), Some((1usize << 32) | 2));
        assert_eq!(read::<usize>(groups + 8), Some(list + 0x11178 + 40));
        assert_eq!(read::<usize>(groups + 16), Some((2usize << 32) | 1));
        assert_eq!(read::<usize>(groups + 24), Some(list + 0x1160 + 64));
        assert_eq!(read::<usize>(groups + 32), Some((1usize << 32) | 2));
        assert_eq!(read::<usize>(groups + 40), Some(list + 0x11178 + 80));
        assert_eq!(read::<usize>(list + 0x1b1a0), Some(3));
        assert_eq!(read::<usize>(list + 0x1b1a8), Some((2usize << 32) | 2));
        assert_eq!(read::<usize>(list + 0x1b1b0), Some(0x1234));
        FLUSH_CALLS.fetch_add(1, SeqCst);
    }

    #[test]
    fn b161_job_final_flushes_nonempty_fixed_groups_before_close_and_release() {
        use super::super::batch3::{flush_tracker_overflow_with_lazy, TrackerFlush};
        FLUSH_CALLS.store(0, SeqCst);
        for path in [Path::Graphics, Path::Compute] {
            let mut f = Fixture::new(path);
            let packet = f.open(true);
            let mut vt = [0usize; 0x498 / 8];
            vt[0x490 / 8] = record_barriers as *const () as usize;
            let com_object = [vt.as_ptr() as usize];
            let com = com_object.as_ptr() as usize;
            f.recording(packet, com);
            f.barriers();
            let (list, ctx, node) = (f.list(), f.ctx(), f.node());
            let root = f.storage.as_ptr() as usize;
            let calls = RefCell::new(Vec::new());
            let before_calls = FLUSH_CALLS.load(SeqCst);
            let result = relinquish(Some(f.table), list, path, 0,
                |n, a, open| n == node && a == 0x2222 && open,
                |l| {
                    assert_eq!(l, list);
                    assert_eq!(read::<usize>(l + 0x48), Some(com));
                    assert_eq!(unsafe { flush_tracker_overflow_with_lazy(l, None::<fn(usize)>,
                        |_| panic!("unexpected original tail")) }, TrackerFlush::Replaced);
                    assert_eq!(FLUSH_CALLS.load(SeqCst), before_calls + 1);
                    assert_eq!(read::<[usize; 3]>(l + 0x1b1a0), Some([0; 3]));
                    assert_eq!(read::<usize>(l + 8), Some(0x2222));
                    assert_eq!(read::<usize>(packet + 8), Some(com));
                    // The original Close owns this transition, including
                    // its independent reference decrement.
                    put(l + 0x48, 0);
                    let target = f.table.node_for_pointer(read::<usize>(l + 0x18).unwrap()).unwrap();
                    assert_eq!(ring_owner_release::release(Some(f.table), ctx, target,
                        || panic!("unexpected close ref fallback")), 0);
                    put(l + 0x18, 0);
                    calls.borrow_mut().push("flush and close");
                },
                |c, n| {
                    assert_eq!(read::<u32>(node + 0x20), Some(1));
                    assert_eq!(ring_owner_release::release(Some(f.table), c, n,
                        || panic!("unexpected final ref fallback")), 1);
                    calls.borrow_mut().push("release");
                },
                |l| {
                    assert_eq!(read::<usize>(l + 0x80), Some(node));
                    assert_eq!(read::<usize>(l + 8), Some(0));
                    calls.borrow_mut().push("sideband");
                }, || panic!("unexpected original"));
            assert_eq!(result, root);
            assert_eq!(calls.into_inner(), ["flush and close", "release", "sideband"]);
            assert_eq!(read::<usize>(list + 0x58), Some(0));
            assert_eq!(read::<u64>(node + 0x18), Some(u64::MAX - 1));
            std::hint::black_box(&vt);
            std::hint::black_box(&com_object);
        }
        assert_eq!(FLUSH_CALLS.load(SeqCst), 2);
    }

    #[test]
    fn b161_job_final_refuses_invalid_groups_and_lazy_before_any_mutation() {
        for path in [Path::Graphics, Path::Compute] {
            for case in 0..11 {
                let mut f = Fixture::new(path);
                let packet = f.open(true);
                let mut vt = [0usize; 0x498 / 8];
                vt[0x490 / 8] = record_barriers as *const () as usize;
                let com = [vt.as_ptr() as usize];
                f.recording(packet, com.as_ptr() as usize);
                f.barriers();
                let list = f.list();
                match case {
                    0 => put(list + 0x48, 0),
                    1 => vt[0x490 / 8] = 0,
                    2 => put(list + 0x1b1a0, 257),
                    3 => put(list + 0x1b1a0, (1usize << 32) | 3),
                    4 => put(list + 0x1b1a8, (2usize << 32) | 1025),
                    5 => put(list + 0xa0, 2),
                    6 => put(list + 0xa8, 0),
                    7 => put(list + 0xc8, list + 0x11178 + 40),
                    8 => put(list + 0x1b1a8, (3usize << 32) | 2),
                    9 => put(list + 0xa0, (1usize << 32) | 0),
                    10 => {},
                    _ => unreachable!(),
                }
                let before = (f.context.clone(), f.nodes.clone(), f.storage.clone());
                assert_eq!(relinquish(Some(f.table), list, path, 0, |_, _, _| case != 10,
                    |_| panic!("close"), |_, _| panic!("release"), |_| panic!("sideband"),
                    || 42), 42, "case {case}");
                assert_eq!((f.context, f.nodes, f.storage), before);
                // Keep the fake table alive across the raw-pointer probes.
                std::hint::black_box(&vt);
                std::hint::black_box(&com);
            }
        }
    }

    fn deferred_fixture(path: Path) -> (Fixture, usize, usize, usize) {
        let mut f = Fixture::new(path);
        let packet = f.open(true);
        let list = f.list();
        let first = packet + 0x78;
        let second = first + 0x78;
        // The native Close only touches these links; retain all other
        // payload bytes for the original dispatcher.
        put(first, 1);
        put(first + 0x50, 0x1234);
        put(first + 0x70, second);
        put(second, 1);
        put(second + 0x60, 0x5678);
        put(list + 0x68, first);
        put(list + 0x70, second + 0x70);
        put(list - path.arena() + 0x10, 0x1d8);
        (f, packet, first, second)
    }

    #[test]
    fn b161_job_final_preserves_deferred_chain_and_original_close_splice_order() {
        for path in [Path::Graphics, Path::Compute] {
            let (f, packet, first, second) = deferred_fixture(path);
            let (list, ctx, node) = (f.list(), f.ctx(), f.node());
            let root = f.storage.as_ptr() as usize;
            let result = relinquish(Some(f.table), list, path, 0,
                |n, a, open| n == node && a == 0x2222 && open,
                |l| {
                    // Current Close identifies the open packet before
                    // the splice; never mistake the deferred tail for it.
                    assert_eq!(read::<usize>(l + 0x58), Some(packet + 0x70));
                    assert_eq!(read::<usize>(packet + 8), Some(0x123456));
                    put(l + 0x48, 0);
                    let mut tail = read::<usize>(l + 0x58).unwrap();
                    let mut at = read::<usize>(l + 0x68).unwrap();
                    while at != 0 {
                        put(l + 0x60, tail);
                        put(tail, at);
                        tail = at + 0x70;
                        put(l + 0x58, tail);
                        at = read::<usize>(tail).unwrap();
                    }
                    put(l + 0x68, 0);
                    put(l + 0x70, l + 0x68);
                    let target = f.table.node_for_pointer(read::<usize>(l + 0x18).unwrap()).unwrap();
                    assert_eq!(ring_owner_release::release(Some(f.table), ctx, target,
                        || panic!("unexpected close ref fallback")), 0);
                    put(l + 0x18, 0);
                },
                |c, n| {
                    assert_eq!(read::<usize>(list + 0x58), Some(second + 0x70));
                    assert_eq!(ring_owner_release::release(Some(f.table), c, n,
                        || panic!("unexpected final ref fallback")), 1);
                },
                |l| {
                    assert_eq!(read::<usize>(l + 0x80), Some(node));
                    assert_eq!(read::<usize>(l + 0x68), Some(0));
                    assert_eq!(read::<usize>(l + 0x70), Some(l + 0x68));
                    assert_eq!(read::<usize>(l + 0x60), Some(first + 0x70));
                    assert_eq!(read::<usize>(l + 0x58), Some(second + 0x70));
                    assert_eq!(read::<usize>(packet + 0x70), Some(first));
                    assert_eq!(read::<usize>(first + 0x70), Some(second));
                    assert_eq!(read::<usize>(second + 0x70), Some(0));
                    assert_eq!(read::<usize>(first + 0x50), Some(0x1234));
                    assert_eq!(read::<usize>(second + 0x60), Some(0x5678));
                    // Original final sideband uses the post-splice tail.
                    let marker = root + 0x1d8;
                    put(second + 0x70, marker);
                    put(marker, 1);
                    put(l + 0x60, second + 0x70);
                    put(l + 0x58, marker + 0x70);
                }, || panic!("unexpected original"));
            assert_eq!(result, root);
            assert_eq!(read::<usize>(second + 0x70), Some(root + 0x1d8));
            assert_eq!(read::<usize>(list + 0x58), Some(0));
            assert_eq!(read::<usize>(list + 0x60), Some(0));
            assert_eq!(read::<u64>(node + 0x18), Some(u64::MAX - 1));
        }
    }

    #[test]
    fn b161_job_final_rejects_deferred_overlap_cycle_and_unreserved_extents() {
        for path in [Path::Graphics, Path::Compute] {
            for case in 0..8 {
                let (f, packet, first, second) = deferred_fixture(path);
                let list = f.list();
                match case {
                    0 => put(list + 0x70, first + 0x70),
                    1 => put(second + 0x70, first),
                    2 => put(list + 0x68, packet),
                    3 => put(list + 0x68, packet + 8),
                    4 => put(first + 0x70, second + 8),
                    5 => put(list - path.arena() + 0x10, 0xe8),
                    6 => put(list + 0x68, f.storage.as_ptr() as usize),
                    7 => put(list + 0x68, usize::MAX - 7),
                    _ => unreachable!(),
                }
                let before = (f.context.clone(), f.nodes.clone(), f.storage.clone());
                assert_eq!(relinquish(Some(f.table), list, path, 0, |_, _, _| true,
                    |_| panic!("close"), |_, _| panic!("release"), |_| panic!("sideband"),
                    || 42), 42, "case {case}");
                assert_eq!((f.context, f.nodes, f.storage), before);
            }
        }
    }
}
