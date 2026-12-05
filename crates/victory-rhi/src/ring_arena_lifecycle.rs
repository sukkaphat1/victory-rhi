//! Recording-owned root allocation and seal, the actual scheduler and
//! pressure-close boundaries. Native reclamation and parked wait/wake
//! remain authoritative. No new lock or inferred scheduler credit.
use super::{Path, Section, read, writable, put};
use crate::{Mode, Site, shadow::{self, Shadow}, tramp::{Jump, ShadowSite}};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::{Acquire, Release, Relaxed}};

const ROOT_BYTES: usize = 0x70;
const RESERVE: usize = ROOT_BYTES + 4;
static BASE: AtomicUsize = AtomicUsize::new(0);
static ROOT_G: Shadow = Shadow::new("RING_ARENA_ROOT_G", ShadowSite {
    site: Site { name: "RING_ARENA_ROOT_G", rva: 0x4e8a560,
        expected: &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28] },
    insns: &[&[0x56], &[0x57], &[0x48, 0x83, 0xec, 0x28]], jump: Jump::Near5,
});
static ROOT_C: Shadow = Shadow::new("RING_ARENA_ROOT_C", ShadowSite {
    site: Site { name: "RING_ARENA_ROOT_C", rva: 0x4e89e00,
        expected: &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28] },
    insns: &[&[0x56], &[0x57], &[0x48, 0x83, 0xec, 0x28]], jump: Jump::Near5,
});
static SEAL: Shadow = Shadow::new("RING_ARENA_SEAL", ShadowSite {
    site: Site { name: "RING_ARENA_SEAL", rva: 0x55ac2f0,
        expected: &[0x8b, 0x41, 0x0c, 0x8b, 0x51, 0x08] },
    insns: &[&[0x8b, 0x41, 0x0c], &[0x8b, 0x51, 0x08]], jump: Jump::Near5,
});

fn dword(at: usize, value: u32) {
    unsafe { (at as *mut u32).write_unaligned(value) }
}

fn tagged(at: usize) -> Option<u64> {
    if at & 7 != 0 { return None; }
    read::<u64>(at)?;
    Some(unsafe { (&*(at as *const AtomicU64)).load(Acquire) })
}

fn align8(at: usize) -> Option<usize> { Some(at.checked_add(7)? & !7) }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RootReservation { Direct, NativeWrap, NativeReset }

struct RootPlan {
    arena: usize,
    base: usize,
    cap: usize,
    at: usize,
    start: usize,
    sequence: u32,
    kind: RootReservation,
}

/// This entry creates a new root after the original job initializer or
/// pressure-close dispatch. Only an empty, unsealed writer section is
/// admissible here. The old root field may still contain a consumed
/// pointer; it is the caller's responsibility to replace it.
fn root_plan(list: usize, path: Path) -> Option<RootPlan> {
    let ctx = list.checked_sub(path.offset())?;
    let arena = list.checked_sub(path.arena())?;
    list.checked_add(0x80)?;
    if arena & 15 != 0 || read::<u8>(ctx.checked_add(0xc)?)? != 1
        || !writable(arena, 0x58) {
        return None;
    }
    let base = read::<usize>(arena)?;
    let [cap, start, cursor, sequence] = read::<[u32; 4]>(arena + 8)?;
    let (cap, start, cursor) = (cap as usize, start as usize, cursor as usize);
    if base == 0 || cap >= 0x80000000 || cap & 3 != 0 || base & 3 != 0 || start & 3 != 0
        || start.checked_add(4)? != cursor || cursor > cap
        || read::<u32>(base.checked_add(start)?)? != 0
    { return None; }
    base.checked_add(cap)?;
    let state = tagged(arena + 0x20)?;
    let frontier = state as u32 as usize;
    let age = sequence.wrapping_sub((state >> 32) as u32) as i32;
    if frontier & 3 != 0 || frontier.checked_add(4)? > cap || age < 0
        || ((age == 0) != (frontier == start))
        || (frontier > start && frontier <= cursor)
    { return None; }
    let next = align8(base.checked_add(cursor)?)?;
    let end = next.checked_sub(base)?.checked_add(RESERVE)?;
    let (at, kind) = if end <= cap && (frontier > end || cursor >= frontier) {
        (next, RootReservation::Direct)
    } else if end > cap && frontier <= start {
        let wrap = align8(base)?;
        let wrap_end = wrap.checked_sub(base)?.checked_add(RESERVE)?;
        if wrap_end < frontier {
            (wrap, RootReservation::NativeWrap)
        } else {
            // The native slow reset is allowed only when all sealed
            // sections have actually retired, the active section is
            // exactly its four-byte header, and no waiter is registered.
            // Let the original own the tagged reset itself.
            let tag = tagged(arena + 0x28)?;
            if age != 0 || frontier != start || tag & (1 << 32) != 0
                || tagged(arena + 0x20)? != state { return None; }
            let fresh = align8(base.checked_add(4)?)?;
            if fresh.checked_sub(base)?.checked_add(RESERVE)? > cap
                || !writable(base, 4) { return None; }
            (fresh, RootReservation::NativeReset)
        }
    } else { return None; };
    if at.checked_sub(base)?.checked_add(RESERVE)? > cap || !writable(at, RESERVE) {
        return None;
    }
    Some(RootPlan { arena, base, cap, at, start, sequence, kind })
}

/// Original slow allocator owns both wrap and the exact idle reset.
/// It reserves 0x74; root construction consumes 0x70. No native call
/// follows a refusal, and no original constructor is replayed after a
/// successful reservation. The native callback cannot park under the
/// admitted monotonic frontier/empty-section proof.
fn construct_root(list: usize, path: Path,
    slow: impl FnOnce(usize, u32) -> usize) -> Option<usize> {
    let p = root_plan(list, path)?;
    let end = p.at - p.base + RESERVE;
    if p.kind != RootReservation::Direct {
        let at = slow(p.arena, RESERVE as u32);
        let (start, sequence) = if p.kind == RootReservation::NativeReset {
            (0, 0)
        } else { (p.start as u32, p.sequence) };
        // Native allocation is already consumed. Fail closed rather
        // than replaying a potentially reset arena on impossible state.
        if at != p.at || read::<usize>(p.arena) != Some(p.base)
            || read::<[u32; 4]>(p.arena + 8) != Some([p.cap as u32, start, end as u32, sequence])
        { std::process::abort(); }
    }
    dword(p.arena + 0x10, (end - 4) as u32);
    unsafe { std::ptr::write_bytes(p.at as *mut u8, 0, ROOT_BYTES); }
    put(p.at, p.arena);
    put(p.arena + 0x48, list + 0x78);
    put(p.arena + 0x50, list + 0x80);
    Some(p.at)
}

/// The original callers (job final and pressure close for both classes)
/// exclusively own the writer fields and root until token publication.
/// Native consumers cannot reclaim an unmarked section header. The
/// next header is the reserved four-byte suffix, outside that section.
fn seal(arena: usize) -> Option<u64> {
    let s = Section::read(arena)?;
    if arena & 15 != 0 || s.cap & 3 != 0 || s.base & 3 != 0 || s.start & 3 != 0 || s.cursor & 3 != 0
        || s.frontier & 3 != 0 || !writable(arena + 0xc, 12) { return None; }
    let root = read::<usize>(arena.checked_add(0x40)?)?;
    let direct = align8(s.base.checked_add(s.start)?.checked_add(4)?)?;
    let expected = if direct.checked_sub(s.base)?.checked_add(RESERVE)? <= s.cap {
        direct
    } else { align8(s.base)? };
    if root != expected || s.occupied(root, ROOT_BYTES).is_none()
        || read::<usize>(root)? != arena || read::<u64>(root + 8)? != 0
        || !writable(s.base + s.cursor, 4) { return None; }
    let length = u32::try_from(s.distance(s.cursor)).ok()?;
    let sequence = read::<u32>(arena + 0x14)?;
    // Exact native store order: current span, next zero header,
    // then the recording-side section metadata. The caller alone
    // writes the returned token into the root before dispatch.
    unsafe {
        (&*((s.base + s.start) as *const AtomicU32)).store(length, Release);
        (&*((s.base + s.cursor) as *const AtomicU32)).store(0, Release);
    }
    dword(arena + 0xc, s.cursor as u32);
    dword(arena + 0x10, (s.cursor + 4) as u32);
    dword(arena + 0x14, sequence.wrapping_add(1));
    Some((u64::from(sequence) << 32) | s.start as u64)
}

fn root_live(list: usize, path: Path, hook: &'static Shadow) -> usize {
    hook.stats.calls.fetch_add(1, Relaxed);
    let base = BASE.load(Relaxed);
    if let Some(root) = construct_root(list, path, |arena, size| {
        let slow: extern "win64" fn(usize, u32) -> usize =
            unsafe { std::mem::transmute(base + 0xa370) };
        slow(arena, size)
    }) {
        hook.stats.matches.fetch_add(1, Relaxed);
        root
    } else {
        hook.stats.skip();
        let original: extern "win64" fn(usize) -> usize =
            unsafe { std::mem::transmute(hook.original()) };
        original(list)
    }
}
extern "win64" fn root_g(list: usize) -> usize { root_live(list, Path::Graphics, &ROOT_G) }
extern "win64" fn root_c(list: usize) -> usize { root_live(list, Path::Compute, &ROOT_C) }
extern "win64" fn seal_live(arena: usize) -> u64 {
    SEAL.stats.calls.fetch_add(1, Relaxed);
    if let Some(token) = seal(arena) {
        SEAL.stats.matches.fetch_add(1, Relaxed);
        token
    } else {
        SEAL.stats.skip();
        let original: extern "win64" fn(usize) -> u64 =
            unsafe { std::mem::transmute(SEAL.original()) };
        original(arena)
    }
}

pub(super) fn install(base: usize, size: usize) {
    if base == 0 || base.checked_add(size).is_none()
        || ![&ROOT_G, &ROOT_C, &SEAL].iter().any(|hook| Mode::of(hook.name) == Mode::On) {
        return;
    }
    let check = |checks: &[(usize, usize, u64)]| checks.iter().all(|&(rva, n, hash)| {
        rva.checked_add(n).is_some_and(|end| end <= size)
            && crate::ring_outer::fingerprint(unsafe {
                std::slice::from_raw_parts((base + rva) as *const u8, n)
            }) == hash
    });
    // Check all four original sealing callers, both root entries and
    // the original concurrent retire/slow allocator before patching.
    if !check(&[
        (0x55ac2f0, 0x5a, 0x88d54727b37fde69),
        (0x55ac400, 0x177, 0xac0222cde9ad52c1),
        (0xa370, 0x261, 0xd735d27e8d4bf99d),
        (0x7210, 0x58, 0x9080bc3e33930de4),
        (0x10e070, 0x3f, 0x9df7c9069e003a8c),
        (0x57300, 0x21b, 0xc30220c669c6672a),
        (0x94460, 0x231, 0x267dcc92f1329d2f),
        (0x4e8a480, 0x41, 0xf807d4b1a5c9165b),
        (0x4e89cf0, 0xc, 0xbd8bbdd8ba54a4b7),
        (0x4e8a560, 0xd3, 0x6ae4b2f068cc1007),
        (0x4e89e00, 0xc7, 0x4010c4138c71d543),
    ]) { return; }
    BASE.store(base, Relaxed);
    for (hook, entry) in [(&ROOT_G, root_g as *const () as usize),
        (&ROOT_C, root_c as *const () as usize), (&SEAL, seal_live as *const () as usize)] {
        if Mode::of(hook.name) == Mode::On {
            let _ = shadow::install_replacement(base, size, hook, entry);
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    [&ROOT_G, &ROOT_C, &SEAL].into_iter()
        .filter(|hook| hook.stats.installed.load(Relaxed))
        .map(|hook| format!("{}: replaced={} original={}", hook.name,
            hook.stats.matches.load(Relaxed), hook.stats.skipped.load(Relaxed)))
        .reduce(|a, b| a + "; " + &b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(align(16))]
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Aligned([u64; 2]);

    struct Fixture {
        context: Vec<Aligned>,
        storage: Vec<Aligned>,
        path: Path,
    }
    impl Fixture {
        fn new(path: Path, cap: usize, start: u32, sequence: u32, frontier: u32, retired: u32) -> Self {
            let f = Self {
                context: vec![Aligned([0; 2]); (path.offset() + 0x100 + 15) / 16],
                storage: vec![Aligned([0; 2]); (cap + 15) / 16],
                path,
            };
            let ctx = f.context.as_ptr() as usize;
            unsafe { ((ctx + 0xc) as *mut u8).write(1) };
            let arena = f.arena();
            put(arena, f.base());
            dword(arena + 8, cap as u32);
            dword(arena + 0xc, start);
            dword(arena + 0x10, start + 4);
            dword(arena + 0x14, sequence);
            put(arena + 0x20, ((retired as usize) << 32) | frontier as usize);
            put(arena + 0x28, 0x123);
            put(arena + 0x40, 0x1234); // old root field: caller owns replacement
            f
        }
        fn base(&self) -> usize { self.storage.as_ptr() as usize }
        fn list(&self) -> usize { self.context.as_ptr() as usize + self.path.offset() }
        fn arena(&self) -> usize { self.list() - self.path.arena() }
        fn snap(&self) -> (Vec<Aligned>, Vec<Aligned>) {
            (self.context.clone(), self.storage.clone())
        }
        fn check_root(&self, root: usize) {
            let arena = self.arena();
            assert_eq!(read::<usize>(root), Some(arena));
            assert_eq!(read::<[u8; ROOT_BYTES - 8]>(root + 8), Some([0; ROOT_BYTES - 8]));
            assert_eq!(read::<u32>(arena + 0x10), Some((root - self.base() + ROOT_BYTES) as u32));
            assert_eq!(read::<usize>(arena + 0x40), Some(0x1234));
            assert_eq!(read::<usize>(arena + 0x48), Some(self.list() + 0x78));
            assert_eq!(read::<usize>(arena + 0x50), Some(self.list() + 0x80));
        }
    }

    #[test]
    fn b164_root_idle_reset_uses_native_reservation_once_and_constructs_exact_root() {
        for path in [Path::Graphics, Path::Compute] {
            // Small exact arena: direct reservation cannot fit at the
            // end, wrapping would overwrite the idle header. This is
            // the native reset branch, not an invented frontier.
            let f = Fixture::new(path, 0x80, 0x70, 7, 0x70, 7);
            let arena = f.arena();
            let base = f.base();
            let plan = root_plan(f.list(), path).unwrap();
            assert_eq!(plan.kind, RootReservation::NativeReset);
            assert_eq!(plan.at, base + 8);
            let mut calls = 0;
            let root = construct_root(f.list(), path, |a, size| {
                assert_eq!((a, size), (arena, RESERVE as u32));
                assert_eq!(read::<u32>(base + 0x70), Some(0));
                assert_eq!(read::<u64>(arena + 0x20), Some((7u64 << 32) | 0x70));
                // CPU stub for the unchanged native reset/allocate.
                calls += 1;
                put(arena + 0x20, 0);
                put(arena + 0x28, 0);
                dword(arena + 0xc, 0);
                dword(arena + 0x14, 0);
                dword(base, 0);
                dword(arena + 0x10, 0x7c);
                base + 8
            }).unwrap();
            assert_eq!(calls, 1);
            f.check_root(root);
            // Original caller publishes the root, then the replacement
            // seal returns the same exact initial generation/offset token.
            put(arena + 0x40, root);
            assert_eq!(seal(arena), Some(0));
            assert_eq!(read::<u32>(base), Some(0x78));
            assert_eq!(read::<u32>(base + 0x78), Some(0));
            assert_eq!(read::<[u32; 3]>(arena + 0xc), Some([0x78, 0x7c, 1]));
        }
    }

    #[test]
    fn b164_direct_and_native_wrap_root_seal_preserve_real_frontier_and_token_order() {
        for path in [Path::Graphics, Path::Compute] {
            for wrap in [false, true] {
                let start = if wrap { 0xfe0 } else { 0x100 };
                let seq = if wrap { 8 } else { u32::MAX };
                let f = Fixture::new(path, 0x1000, start, seq,
                    if wrap { 0x200 } else { start }, if wrap { seq - 1 } else { seq });
                let arena = f.arena();
                let base = f.base();
                let mut calls = 0;
                let root = construct_root(f.list(), path, |a, size| {
                    assert!(wrap);
                    assert_eq!((a, size), (arena, RESERVE as u32));
                    // Older native retirement advances to the current
                    // unsealed header; it cannot reclaim past it.
                    put(arena + 0x20, ((seq as usize) << 32) | start as usize);
                    dword(arena + 0x10, RESERVE as u32);
                    calls += 1;
                    base
                }).unwrap();
                assert_eq!(calls, usize::from(wrap));
                assert_eq!(root, if wrap { base } else { base + 0x108 });
                f.check_root(root);
                put(arena + 0x40, root);
                let cursor = read::<u32>(arena + 0x10).unwrap();
                dword(base + cursor as usize, 0x12345678);
                // A real parked bit may be present when sealing. The
                // writer does not touch it or fabricate a wake.
                put(arena + 0x28, (1usize << 32) | 0x345);
                let before_frontier = read::<[u64; 2]>(arena + 0x20);
                let token = seal(arena).unwrap();
                assert_eq!(token, (u64::from(seq) << 32) | u64::from(start));
                let length = if wrap { 0x1000 - start + cursor } else { cursor - start };
                assert_eq!(read::<u32>(base + start as usize), Some(length));
                assert_eq!(read::<u32>(base + cursor as usize), Some(0));
                assert_eq!(read::<[u32; 3]>(arena + 0xc), Some([cursor, cursor + 4, seq.wrapping_add(1)]));
                assert_eq!(read::<[u64; 2]>(arena + 0x20), before_frontier);
                assert_eq!(read::<u64>(root + 8), Some(0));
                // The actual caller publishes the token after seal.
                put(root + 8, token as usize);
                assert_eq!(read::<u64>(root + 8), Some(token));
            }
        }
    }

    #[test]
    fn b164_root_refuses_parked_reset_live_payload_or_bad_frontier_without_writes() {
        for path in [Path::Graphics, Path::Compute] {
            for case in 0..7 {
                let f = Fixture::new(path, 0x80, 0x70, 7, 0x70, 7);
                let arena = f.arena();
                match case {
                    0 => put(arena + 0x28, 1usize << 32), // existing waiter
                    1 => put(arena + 0x20, (6usize << 32) | 0x20), // real older section
                    2 => dword(arena + 0x10, 0x78), // not empty
                    3 => dword(f.base() + 0x70, 0x10), // sealed header
                    4 => put(arena + 0x20, (8usize << 32) | 0x70), // future sequence
                    5 => put(arena + 0x20, (7usize << 32) | 0x20), // wrong same generation
                    6 => dword(arena + 8, 0x78), // reset cannot fit reservation
                    _ => unreachable!(),
                }
                let before = f.snap();
                assert_eq!(construct_root(f.list(), path, |_, _| panic!("unexpected native slow")), None);
                assert_eq!(f.snap(), before, "case {case}");
            }
        }
    }

    #[test]
    fn b164_seal_refuses_unknown_root_or_overlapping_frontier_before_mutation() {
        for path in [Path::Graphics, Path::Compute] {
            for case in 0..6 {
                let f = Fixture::new(path, 0x1000, 0x100, 4, 0x100, 4);
                let arena = f.arena();
                let root = construct_root(f.list(), path, |_, _| panic!("unexpected native slow")).unwrap();
                put(arena + 0x40, root);
                match case {
                    0 => put(arena + 0x40, root + 8),
                    1 => put(root, arena + 8),
                    2 => put(root + 8, 1),
                    3 => dword(f.base() + 0x100, 0x78),
                    4 => put(arena + 0x20, (3usize << 32) | 0x178),
                    5 => dword(arena + 0x10, 0x1000),
                    _ => unreachable!(),
                }
                let before = f.snap();
                assert_eq!(seal(arena), None, "case {case}");
                assert_eq!(f.snap(), before);
            }
        }
    }
}
