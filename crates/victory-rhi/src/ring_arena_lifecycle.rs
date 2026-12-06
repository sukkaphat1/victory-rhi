//! Recording-owned root allocation and seal, the actual scheduler and
//! pressure-close boundaries. Native reclamation and semaphore
//! notification remain authoritative. No new lock or inferred credit.
use super::{Path, Section, read, writable, put};
use crate::{Mode, Site, shadow::{self, Shadow}, tramp::{Jump, ShadowSite}};
use crate::ring_arena_tagged::{Tagged, WAITER, cas, snapshot};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::{Release, Relaxed}};

const ROOT_BYTES: usize = 0x70;
const RESERVE: usize = ROOT_BYTES + 4;
static BASE: AtomicUsize = AtomicUsize::new(0);
static PARK_ENABLED: AtomicBool = AtomicBool::new(false);
static PARK_WAITS: AtomicU64 = AtomicU64::new(0);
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
// The original generic slow allocator, not a second root constructor.
static RESET: Shadow = Shadow::new("RING_ARENA_IDLE_RESET", ShadowSite {
    site: Site { name: "RING_ARENA_IDLE_RESET", rva: 0xa370,
        expected: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55] },
    insns: &[&[0x41, 0x57], &[0x41, 0x56], &[0x41, 0x55]], jump: Jump::Near5,
});

fn dword(at: usize, value: u32) {
    unsafe { (at as *mut u32).write_unaligned(value) }
}

fn align8(at: usize) -> Option<usize> { Some(at.checked_add(7)? & !7) }

/// The generic native slow entry owns its writer cursor continuously.
/// Admit only the original tail-exhausted, prefix-too-small idle reset
/// branch, with the stronger proof that no active bytes are discarded.
/// The shared B171 retirement leaf is a required live prerequisite:
/// after the final head publication, no previous-epoch consumer may
/// still mark or CAS this arena. The writer never takes a release stripe.
fn idle_reset(arena: usize, request: u32,
    before_cas: impl FnOnce(usize)) -> Option<usize> {
    if !std::is_x86_feature_detected!("cmpxchg16b") || arena & 15 != 0
        || request == 0 || request & 3 != 0 || !writable(arena, 0x38) { return None; }
    let base = read::<usize>(arena)?;
    let [cap, start, cursor, sequence] = read::<[u32; 4]>(arena + 8)?;
    let (cap, start, cursor, request) = (cap as usize, start as usize, cursor as usize, request as usize);
    if base == 0 || cap >= 0x80000000 || (base | cap | start) & 3 != 0
        || start.checked_add(4)? != cursor || cursor > cap
        || read::<u32>(base.checked_add(start)?)? != 0 { return None; }
    let handle = read::<usize>(arena + 0x30)?;
    if handle == 0 || handle == usize::MAX { return None; }
    let end = base.checked_add(cap)?;
    let direct = align8(base.checked_add(cursor)?)?;
    let prefix = align8(base)?;
    let fresh = align8(base.checked_add(4)?)?;
    // Exact native branch selection. Equality is insufficient prefix
    // room; a direct reservation ending at capacity is still allowed.
    if direct.checked_add(request)? <= end
        || prefix.checked_sub(base)?.checked_add(request)? < start
        || fresh.checked_add(request)? > end
        || !writable(base, 4) || !writable(fresh, request) { return None; }
    let cell = arena + 0x20;
    let state = snapshot(cell);
    if state.head != ((u64::from(sequence) << 32) | start as u64) || state.tag & WAITER != 0 {
        return None;
    }
    let reset = Tagged { head: 0, tag: 0 };
    before_cas(cell);
    // No metadata is changed on a lost CAS. All fallback arguments
    // remain intact, and the native allocator owns any subsequent wait.
    if cas(cell, state, reset) != state { return None; }
    // Native reset publishes start=0, cursor=4, zero sentinel, seq=0
    // and finally the full slow reservation cursor. The caller, not
    // this generic leaf, consumes the reservation or writes its packet.
    dword(arena + 0xc, 0);
    dword(arena + 0x10, 4);
    unsafe { (&*(base as *const AtomicU32)).store(0, Release); }
    dword(arena + 0x14, 0);
    dword(arena + 0x10, (fresh - base + request) as u32);
    Some(fresh)
}

fn reset_or_original(arena: usize, request: u32, before_cas: impl FnOnce(usize),
    original: impl FnOnce(usize, u32) -> usize) -> (usize, bool) {
    match idle_reset(arena, request, before_cas) {
        Some(at) => (at, true),
        None => (original(arena, request), false),
    }
}

extern "win64" fn reset_live(arena: usize, request: u32) -> usize {
    RESET.stats.calls.fetch_add(1, Relaxed);
    let (at, replaced) = reset_or_original(arena, request, |_| {}, |a, n| {
        let original: extern "win64" fn(usize, u32) -> usize =
            unsafe { std::mem::transmute(RESET.original()) };
        original(a, n)
    });
    if replaced { RESET.stats.matches.fetch_add(1, Relaxed); }
    else { RESET.stats.skip(); }
    at
}

// Install after the B171 shared release hook and all existing consumers
// of the original slow leaf fingerprint. A failed/disabled B171 hook
// must leave this reset path completely native.
pub(super) fn install_reset(base: usize, size: usize) {
    if Mode::of(RESET.name) != Mode::On
        || !crate::tracker_dispatch::shared_arena_retire_installed()
        || !std::is_x86_feature_detected!("cmpxchg16b")
        || base == 0 || base.checked_add(size).is_none()
        || RESET.site.site.rva + 0x261 > size { return; }
    let bytes = unsafe { std::slice::from_raw_parts((base + 0xa370) as *const u8, 0x261) };
    if crate::ring_outer::fingerprint(bytes) != 0xd735d27e8d4bf99d { return; }
    let _ = shadow::install_replacement(base, size, &RESET, reset_live as *const () as usize);
}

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

struct RootWriter {
    arena: usize,
    base: usize,
    cap: usize,
    start: usize,
    cursor: usize,
    sequence: u32,
}

enum RootStep { Ready(RootPlan), Park }

/// This entry creates a new root after the original job initializer or
/// pressure-close dispatch. Only an empty, unsealed writer section is
/// admissible here. The old root field may still contain a consumed
/// pointer; it is the caller's responsibility to replace it.
fn root_writer(list: usize, path: Path) -> Option<RootWriter> {
    let ctx = list.checked_sub(path.offset())?;
    let arena = list.checked_sub(path.arena())?;
    list.checked_add(0x80)?;
    if !std::is_x86_feature_detected!("cmpxchg16b") || arena & 15 != 0
        || read::<u8>(ctx.checked_add(0xc)?)? != 1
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
    Some(RootWriter { arena, base, cap, start, cursor, sequence })
}

impl RootWriter {
    fn cell(&self) -> usize { self.arena + 0x20 }

    fn still_owned(&self, handle: usize) -> bool {
        read::<usize>(self.arena) == Some(self.base)
            && read::<[u32; 4]>(self.arena + 8) == Some([
                self.cap as u32, self.start as u32, self.cursor as u32, self.sequence])
            && read::<u32>(self.base + self.start) == Some(0)
            && read::<usize>(self.arena + 0x30) == Some(handle)
    }

    // Both original slow branches use strict room before the oldest
    // header. The writer owns this still-zero section continuously,
    // including while asleep; readers cannot advance past its start.
    fn step(&self, state: Tagged) -> Option<RootStep> {
        let Self { arena, base, cap, start, cursor, sequence } = *self;
        let frontier = state.head as u32 as usize;
        let age = sequence.wrapping_sub((state.head >> 32) as u32) as i32;
        if frontier & 3 != 0 || frontier.checked_add(4)? > cap || age < 0
            || ((age == 0) != (frontier == start))
            || (frontier > start && frontier <= cursor)
        { return None; }
        let preceding = if start >= frontier { start - frontier } else { cap - frontier + start };
        if (age as usize).checked_mul(4)? > preceding { return None; }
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
                if age != 0 { return Some(RootStep::Park); }
                if state.tag & WAITER != 0 { return None; }
                let fresh = align8(base.checked_add(4)?)?;
                if fresh.checked_sub(base)?.checked_add(RESERVE)? > cap
                    || !writable(base, 4) { return None; }
                (fresh, RootReservation::NativeReset)
            }
        } else { return Some(RootStep::Park); };
        if at.checked_sub(base)?.checked_add(RESERVE)? > cap || !writable(at, RESERVE) {
            return None;
        }
        Some(RootStep::Ready(RootPlan { arena, base, cap, at, start, sequence, kind }))
    }
}

fn root_plan(list: usize, path: Path) -> Option<RootPlan> {
    let writer = root_writer(list, path)?;
    match writer.step(snapshot(writer.cell()))? {
        RootStep::Ready(plan) => Some(plan),
        RootStep::Park => None,
    }
}

/// Original slow allocator owns both wrap and the exact idle reset.
/// It reserves 0x74; root construction consumes 0x70. No native call
/// follows a refusal, and no original constructor is replayed after a
/// successful reservation. The native callback cannot park under the
/// admitted monotonic frontier/empty-section proof.
fn construct_root(list: usize, path: Path,
    slow: impl FnOnce(usize, u32) -> usize) -> Option<usize> {
    let p = root_plan(list, path)?;
    Some(complete_root(list, p, slow))
}

fn complete_root(list: usize, p: RootPlan,
    slow: impl FnOnce(usize, u32) -> usize) -> usize {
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
    p.at
}

/// The checked root constructor inherits the native single recording
/// writer. It may park at the same slow allocation boundary, with
/// precisely the original tagged CAS and semaphore wait. No lock is
/// acquired by the replacement, and no credit is inferred from wake.
fn construct_parked_root(list: usize, path: Path,
    mut before_cas: impl FnMut(usize), mut wait: impl FnMut(usize),
    slow: impl FnOnce(usize, u32) -> usize) -> Option<usize> {
    let writer = root_writer(list, path)?;
    let mut state = snapshot(writer.cell());
    if state.tag & WAITER != 0 { return None; }
    // All possible root placements, including an eventual native idle
    // reset, must fit before publishing the first waiter. The backing
    // cannot change while the original writer owns the active arena.
    let fresh = align8(writer.base.checked_add(4)?)?;
    if fresh.checked_sub(writer.base)?.checked_add(RESERVE)? > writer.cap
        || !writable(writer.base, writer.cap) { return None; }
    let handle = read::<usize>(writer.arena + 0x30)?;
    if handle == 0 || handle == usize::MAX { return None; }
    let mut registered = false;
    loop {
        if !registered && state.tag & WAITER != 0 { return None; }
        match writer.step(state) {
            Some(RootStep::Ready(plan)) => {
                // Native head advancement clears the writer's waiter.
                // A ready reservation with that bit still set is not
                // admissible under the unique writer contract.
                if state.tag & WAITER != 0 {
                    if registered { std::process::abort(); }
                    return None;
                }
                return Some(complete_root(list, plan, slow));
            }
            Some(RootStep::Park) => {
                let desired = state.parked();
                before_cas(writer.cell());
                let observed = cas(writer.cell(), state, desired);
                if observed != state {
                    // A concurrent release changed the frontier or tag.
                    // Re-evaluate actual room before entering any wait.
                    state = observed;
                    continue;
                }
                registered = true;
                // Exactly the original semaphore and one wait per
                // successful registration. An early native wake stays
                // queued in the semaphore until this wait consumes it.
                wait(handle);
                // A wake is not ownership or free space. Confirm that
                // the same unpublished section and writer state survived
                // the wait, then classify the actual tagged frontier.
                if !writer.still_owned(handle) { std::process::abort(); }
                state = snapshot(writer.cell());
            }
            None => {
                if registered { std::process::abort(); }
                return None;
            }
        }
    }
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
    let slow = |arena, size| {
        let slow: extern "win64" fn(usize, u32) -> usize =
            unsafe { std::mem::transmute(base + 0xa370) };
        slow(arena, size)
    };
    let root = construct_root(list, path, slow).or_else(|| {
        if !PARK_ENABLED.load(Relaxed) { return None; }
        construct_parked_root(list, path, |_| {}, |handle| {
            let wait: extern "win64" fn(usize, u32) =
                unsafe { std::mem::transmute(base + 0x2a1be0) };
            wait(handle, 1);
            PARK_WAITS.fetch_add(1, Relaxed);
        }, slow)
    });
    if let Some(root) = root {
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
    // Keep the existing B164 nonblocking paths available if the
    // independent parked-writer fingerprint contract is unavailable.
    let park_ok = Mode::of("RING_ARENA_PARK") == Mode::On
        && std::is_x86_feature_detected!("cmpxchg16b")
        && check(&[
            (0x2a1be0, 5, 0x8a933feb2e0df9eb),
            (0x569f0, 0x29, 0xc356eee1595cfdb7),
            (0x4daa220, 5, 0xa13d9ced7e7a8d98),
            (0x7330, 0xa, 0xc39c99f52998791a),
        ]);
    BASE.store(base, Relaxed);
    for (hook, entry) in [(&ROOT_G, root_g as *const () as usize),
        (&ROOT_C, root_c as *const () as usize), (&SEAL, seal_live as *const () as usize)] {
        if Mode::of(hook.name) == Mode::On {
            let _ = shadow::install_replacement(base, size, hook, entry);
        }
    }
    PARK_ENABLED.store(park_ok && [&ROOT_G, &ROOT_C].iter()
        .any(|hook| hook.stats.installed.load(Relaxed)), Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    let summary = [&ROOT_G, &ROOT_C, &SEAL, &RESET].into_iter()
        .filter(|hook| hook.stats.installed.load(Relaxed))
        .map(|hook| format!("{}: replaced={} original={}", hook.name,
            hook.stats.matches.load(Relaxed), hook.stats.skipped.load(Relaxed)))
        .reduce(|a, b| a + "; " + &b);
    summary.map(|s| if PARK_ENABLED.load(Relaxed) {
        format!("{s}; arena parked root waits={}", PARK_WAITS.load(Relaxed))
    } else { s })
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
        fn cell(&self) -> usize { self.arena() + 0x20 }
        fn old_root(&self, start: usize, seq: u32, length: u32) -> (usize, u64) {
            let base = self.base();
            let direct = align8(base + start + 4).unwrap();
            let cap = read::<u32>(self.arena() + 8).unwrap() as usize;
            let root = if direct + RESERVE <= base + cap { direct } else { align8(base).unwrap() };
            let token = (u64::from(seq) << 32) | start as u64;
            dword(base + start, length);
            put(root, self.arena());
            put(root + 8, token as usize);
            put(self.arena() + 0x30, 0x1234);
            (root, token)
        }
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

    #[test]
    fn b167_parked_direct_root_uses_actual_retirement_and_exact_wake() {
        for path in [Path::Graphics, Path::Compute] {
            // An older section wraps over the desired direct root.
            // The exact frontier equals the reservation end, which
            // is not sufficient space under the native comparison.
            let f = Fixture::new(path, 0x1000, 0x100, 5, 0x17c, 4);
            let (old_root, token) = f.old_root(0x17c, 4, 0xf84);
            let mut waits = 0;
            let mut wakes = 0;
            let root = construct_parked_root(f.list(), path, |_| {}, |handle| {
                waits += 1;
                assert_eq!(handle, 0x1234);
                let parked = snapshot(f.cell());
                assert_eq!(parked, Tagged { head: token, tag: 0x123 | WAITER });
                assert_eq!(read::<u32>(f.arena() + 0x10), Some(0x104));
                // Run the actual B166 replacement against the same
                // backing and tag; the wake callback represents the
                // original semaphore release, not a scheduler credit.
                assert!(crate::tracker_dispatch::retire_for_test(old_root, f.arena(), token, |h| {
                    wakes += 1;
                    assert_eq!(h, handle);
                    assert_eq!(snapshot(f.cell()), Tagged { head: (5u64 << 32) | 0x100, tag: 0x124 });
                }));
            }, |_, _| panic!("direct root must not re-enter native allocator")).unwrap();
            assert_eq!((waits, wakes), (1, 1));
            assert_eq!(root, f.base() + 0x108);
            f.check_root(root);
            put(f.arena() + 0x40, root);
            assert_eq!(seal(f.arena()), Some((5u64 << 32) | 0x100));
        }
    }

    #[test]
    fn b167_park_cas_lost_to_real_retirement_rechecks_without_waiting() {
        let f = Fixture::new(Path::Graphics, 0x1000, 0x100, 5, 0x17c, 4);
        let (old_root, token) = f.old_root(0x17c, 4, 0xf84);
        let mut attempts = 0;
        let root = construct_parked_root(f.list(), f.path, |cell| {
            attempts += 1;
            assert_eq!(attempts, 1);
            assert_eq!(snapshot(cell), Tagged { head: token, tag: 0x123 });
            assert!(crate::tracker_dispatch::retire_for_test(old_root, f.arena(), token,
                |_| panic!("no waiter registered yet")));
        }, |_| panic!("lost CAS must not wait"), |_, _| panic!("direct root")).unwrap();
        assert_eq!(attempts, 1);
        assert_eq!(snapshot(f.cell()), Tagged { head: (5u64 << 32) | 0x100, tag: 0x124 });
        f.check_root(root);
    }

    #[test]
    fn b167_parked_wrap_retries_tag_and_waits_until_actual_room() {
        // Equality at the prefix reservation end must park as well.
        let f = Fixture::new(Path::Compute, 0x1000, 0xfe0, 10, 0x74, 8);
        let (old_root, token) = f.old_root(0x74, 8, 0x18c);
        let (later_root, later_token) = f.old_root(0x200, 9, 0xde0);
        let mut attempts = 0;
        let mut waits = 0;
        let mut wakes = 0;
        let mut slow_calls = 0;
        let root = construct_parked_root(f.list(), f.path, |cell| {
            attempts += 1;
            if attempts == 1 {
                // A real nonhead completion wins the first park CAS.
                assert_eq!(snapshot(cell), Tagged { head: token, tag: 0x123 });
                assert!(crate::tracker_dispatch::retire_for_test(later_root, f.arena(), later_token,
                    |_| panic!("nonhead cannot wake")));
            }
        }, |handle| {
            waits += 1;
            assert_eq!(handle, 0x1234);
            assert_eq!(snapshot(f.cell()), Tagged { head: token, tag: 0x124 | WAITER });
            assert_eq!(read::<u32>(f.arena() + 0x10), Some(0xfe4));
            if waits == 2 {
                // The first return has no progress (as the native wait
                // wrapper ignores its result). The same bit is retained
                // and the actual head release authorizes the only wake.
                assert!(crate::tracker_dispatch::retire_for_test(old_root, f.arena(), token, |h| {
                    wakes += 1;
                    assert_eq!(h, handle);
                }));
            }
        }, |arena, size| {
            slow_calls += 1;
            assert_eq!((arena, size), (f.arena(), RESERVE as u32));
            assert_eq!(snapshot(f.cell()), Tagged { head: (10u64 << 32) | 0xfe0, tag: 0x125 });
            dword(arena + 0x10, RESERVE as u32);
            f.base()
        }).unwrap();
        assert_eq!((attempts, waits, wakes, slow_calls), (3, 2, 1, 1));
        assert_eq!(root, f.base());
        f.check_root(root);
        put(f.arena() + 0x40, root);
        assert_eq!(seal(f.arena()), Some((10u64 << 32) | 0xfe0));
    }

    #[test]
    fn b167_parked_root_can_reach_original_idle_reset_after_real_wake() {
        // The preceding root is wrapped. After its real retirement,
        // neither the tail nor the prefix before the active header
        // can fit another root without the original idle reset.
        let f = Fixture::new(Path::Graphics, 0xe0, 0x70, 7, 0x90, 6);
        let (old_root, token) = f.old_root(0x90, 6, 0xc0);
        let mut waits = 0;
        let mut wakes = 0;
        let mut resets = 0;
        let root = construct_parked_root(f.list(), f.path, |_| {}, |handle| {
            waits += 1;
            assert_eq!(handle, 0x1234);
            assert_eq!(snapshot(f.cell()), Tagged { head: token, tag: 0x123 | WAITER });
            assert!(crate::tracker_dispatch::retire_for_test(old_root, f.arena(), token, |h| {
                wakes += 1;
                assert_eq!(h, handle);
            }));
        }, |arena, size| {
            resets += 1;
            assert_eq!((arena, size), (f.arena(), RESERVE as u32));
            assert_eq!(snapshot(f.cell()), Tagged { head: (7u64 << 32) | 0x70, tag: 0x124 });
            put(arena + 0x20, 0);
            put(arena + 0x28, 0);
            dword(arena + 0xc, 0);
            dword(arena + 0x14, 0);
            dword(f.base(), 0);
            dword(arena + 0x10, 0x7c);
            f.base() + 8
        }).unwrap();
        assert_eq!((waits, wakes, resets), (1, 1, 1));
        f.check_root(root);
        put(f.arena() + 0x40, root);
        assert_eq!(seal(f.arena()), Some(0));
    }

    #[test]
    fn b167_park_refuses_unowned_or_impossible_writer_before_registration() {
        for case in 0..6 {
            let f = Fixture::new(Path::Graphics, 0x1000, 0x100, 5, 0x17c, 4);
            put(f.arena() + 0x30, 0x1234);
            match case {
                0 => put(f.arena() + 0x30, 0),
                1 => put(f.arena() + 0x28, 0x123 | WAITER as usize),
                2 => dword(f.arena() + 0x10, 0x108),
                3 => dword(f.base() + 0x100, 0x78),
                4 => put(f.arena() + 0x20, (5usize << 32) | 0x17c),
                5 => dword(f.arena() + 8, 0x104),
                _ => unreachable!(),
            }
            let before = f.snap();
            assert_eq!(construct_parked_root(f.list(), f.path, |_| panic!("unexpected CAS"),
                |_| panic!("unexpected wait"), |_, _| panic!("unexpected native slow")), None);
            assert_eq!(f.snap(), before, "case {case}");
        }
    }

    #[test]
    fn b173_parked_root_reaches_real_idle_reset_and_retires_reused_epoch() {
        for path in [Path::Graphics, Path::Compute] {
            let f = Fixture::new(path, 0xe0, 0x70, 7, 0x90, 6);
            let (_, token) = f.old_root(0x90, 6, 0xc0);
            let arena = f.arena();
            let base = f.base();
            let mut waits = 0;
            let mut wakes = 0;
            let mut resets = 0;
            let root = construct_parked_root(f.list(), path, |_| {}, |handle| {
                waits += 1;
                assert_eq!(handle, 0x1234);
                assert_eq!(snapshot(f.cell()), Tagged { head: token, tag: WAITER | 0x123 });
                assert!(crate::tracker_dispatch::serialized_retire_for_test(arena, token, |h| {
                    wakes += 1;
                    assert_eq!(h, handle);
                }));
            }, |a, n| {
                resets += 1;
                assert_eq!(snapshot(f.cell()), Tagged { head: (7u64 << 32) | 0x70, tag: 0x124 });
                let (at, replaced) = reset_or_original(a, n, |_| {}, |_, _| panic!("native reset fallback"));
                assert!(replaced);
                assert_eq!(read::<[u32; 3]>(a + 0xc), Some([0, 0x7c, 0]));
                assert_eq!(snapshot(f.cell()), Tagged { head: 0, tag: 0 });
                at
            }).unwrap();
            assert_eq!((waits, wakes, resets), (1, 1, 1));
            assert_eq!(root, base + 8);
            f.check_root(root);
            put(arena + 0x40, root);
            let token = seal(arena).unwrap();
            assert_eq!(token, 0);
            put(root + 8, token as usize);
            assert!(crate::tracker_dispatch::serialized_retire_for_test(arena, token,
                |_| panic!("no new waiter")));
            assert_eq!(snapshot(f.cell()), Tagged { head: (1u64 << 32) | 0x78, tag: 1 });
            assert_eq!(read::<u32>(base), Some(0x8000_0078));
        }
    }

    #[test]
    fn b173_generic_idle_reset_during_final_release_wake_preserves_reservation_and_handle() {
        let f = Fixture::new(Path::Graphics, 0x1000, 0x178, 4, 0x100, 3);
        let (_, token) = f.old_root(0x100, 3, 0x78);
        let a = f.arena();
        let b = f.base();
        put(a + 0x28, (WAITER | 0x123) as usize);
        dword(b, 0x98765432);
        dword(b + 4, 0x11223344);
        dword(b + 8, 0x55667788);
        dword(b + 0xf08, 0xaabbccdd);
        let mut calls = 0;
        assert!(crate::tracker_dispatch::serialized_retire_for_test(a, token, |h| {
            // Release is still inside the B171 consumer stripe.
            // Reset must not acquire that stripe or wait for it.
            calls += 1;
            assert_eq!(h, 0x1234);
            assert_eq!(snapshot(f.cell()), Tagged { head: (4u64 << 32) | 0x178, tag: 0x124 });
            let (at, replaced) = reset_or_original(a, 0xf00, |_| {}, |_, _| panic!("native fallback"));
            assert_eq!((at, replaced), (b + 8, true));
            assert_eq!(read::<[u32; 3]>(a + 0xc), Some([0, 0xf08, 0]));
            assert_eq!(snapshot(f.cell()), Tagged { head: 0, tag: 0 });
            assert_eq!(read::<usize>(a + 0x30), Some(h));
        }));
        assert_eq!(calls, 1);
        // Generic allocation leaves all payload and unrelated arena
        // fields untouched; the original caller initializes its data.
        assert_eq!(read::<[u32; 3]>(b), Some([0, 0x11223344, 0x55667788]));
        assert_eq!(read::<u32>(b + 0xf08), Some(0xaabbccdd));
        assert_eq!(read::<u32>(b + 0x100), Some(0x80000078));
        assert_eq!(read::<usize>(a + 0x40), Some(0x1234));
        for insn in RESET.site.insns { assert!(crate::tramp::parse(insn).is_ok()); }
    }

    #[test]
    fn b173_idle_reset_obeys_strict_prefix_equality_and_base_alignment() {
        // Prefix exactly equals the requested extent, so it would
        // overwrite the active header suffix boundary if admitted.
        let f = Fixture::new(Path::Compute, 0xe0, 0x74, 7, 0x74, 7);
        let a = f.arena();
        let b = f.base();
        put(a + 0x30, 0x1234);
        assert_eq!(idle_reset(a, 0x74, |_| {}), Some(b + 8));
        assert_eq!(read::<u32>(a + 0x10), Some(0x7c));

        // The native alignment is absolute, not arena-relative.
        let f = Fixture::new(Path::Compute, 0xe4, 0x78, 8, 0x78, 8);
        let a = f.arena();
        let b = f.base() + 4;
        put(a, b);
        dword(a + 8, 0xe0);
        put(a + 0x30, 0x1234);
        assert_eq!(idle_reset(a, 0x74, |_| {}), Some(b + 4));
        assert_eq!(read::<u32>(a + 0x10), Some(0x78));
    }

    #[test]
    fn b173_idle_reset_falls_back_before_mutation_and_on_lost_cas() {
        for case in 0..10 {
            let f = Fixture::new(Path::Graphics, 0xe0, 0x70, 7, 0x70, 7);
            let a = f.arena();
            put(a + 0x30, 0x1234);
            let mut request = 0x74;
            match case {
                0 => dword(a + 8, 0x1000), // direct branch
                1 => request = 0x6c, // prefix strictly fits
                2 => put(a + 0x28, WAITER as usize | 0x123),
                3 => put(a + 0x20, (6usize << 32) | 0x90),
                4 => dword(a + 0x10, 0x78), // active payload
                5 => dword(f.base() + 0x70, 0x78), // sealed header
                6 => dword(a + 0x14, 8), // wrong generation
                7 => request = 0xe0, // fresh reservation cannot fit
                8 => put(a + 0x30, 0),
                9 => request = 0,
                _ => unreachable!(),
            }
            let before = f.snap();
            let mut calls = 0;
            assert_eq!(reset_or_original(a, request, |_| panic!("CAS"), |aa, nn| {
                calls += 1;
                assert_eq!((aa, nn), (a, request));
                assert_eq!(f.snap(), before);
                0x4567
            }), (0x4567, false));
            assert_eq!(calls, 1);
            assert_eq!(f.snap(), before);
        }
        let f = Fixture::new(Path::Graphics, 0xe0, 0x70, 7, 0x70, 7);
        let a = f.arena();
        put(a + 0x30, 0x1234);
        let writer = read::<[u32; 4]>(a + 8);
        let mut calls = 0;
        assert_eq!(reset_or_original(a, 0x74, |cell| {
            let old = snapshot(cell);
            assert_eq!(cas(cell, old, old.parked()), old);
        }, |aa, nn| {
            calls += 1;
            assert_eq!((aa, nn), (a, 0x74));
            assert_eq!(snapshot(f.cell()), Tagged { head: (7u64 << 32) | 0x70, tag: WAITER | 0x123 });
            assert_eq!(read::<[u32; 4]>(a + 8), writer);
            0x4567
        }), (0x4567, false));
        assert_eq!(calls, 1);
    }
}
