//! Exact section retirement at the original dispatcher release
//! boundary. The dispatcher has finished consuming the unique root;
//! no GPU fence, allocator slot or scheduler credit is inferred here.
//! The optional shared leaf covers all three native release callers,
//! including the alternate submission path. The native writer still
//! owns parking and reset.
use super::{Mode, matches, read, writable};
use crate::{Site, shadow::{self, Shadow}, tramp::{Jump, ShadowSite}};
use crate::ring_arena_tagged::{Tagged, WAITER, cas, snapshot};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, SeqCst}};
use std::sync::Mutex;

const MARK: u32 = 1 << 31;
const ROOT_SIZE: usize = 0x70;
static ENABLED: AtomicBool = AtomicBool::new(false);
static RETIRED: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static WAKES: AtomicU64 = AtomicU64::new(0);
const LEAF_RVA: usize = 0x55ac400;
static LEAF: Shadow = Shadow::new("RING_ARENA_RETIRE_SERIAL", ShadowSite {
    site: Site { name: "RING_ARENA_RETIRE_SERIAL", rva: LEAF_RVA,
        expected: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54] },
    insns: &[&[0x41, 0x57], &[0x41, 0x56], &[0x41, 0x54]], jump: Jump::Near5,
});
static DESTROY: Shadow = Shadow::new("RING_ARENA_DESTROY_SERIAL", ShadowSite {
    site: Site { name: "RING_ARENA_DESTROY_SERIAL", rva: 0x24751f0,
        expected: &[0x56, 0x48, 0x83, 0xec, 0x20] },
    insns: &[&[0x56], &[0x48, 0x83, 0xec, 0x20]], jump: Jump::Near5,
});
// No allocation or per-arena identity cache. Release leaves and the
// optional idle destructor barrier take a stripe, never producers or
// waiters. The destructor drops it before native free/CloseHandle.
static RELEASE_LOCKS: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];

fn release_lock(arena: usize) -> &'static Mutex<()> {
    &RELEASE_LOCKS[(arena >> 4 ^ arena >> 12) & (RELEASE_LOCKS.len() - 1)]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IdleDestroy {
    base: usize,
    fields: [u32; 4],
    handle: usize,
    owned: u8,
    tagged: Tagged,
}

/// The original context destructor owns the retiring recording context.
/// Require an empty writer and no outstanding sealed sections BEFORE
/// joining a consumer stripe. A final release may have published this
/// frontier but still be inside its native semaphore wake. Do not wait
/// for an outstanding token, producer, or registered writer here.
fn idle_destroy(arena: usize) -> Option<IdleDestroy> {
    if !std::is_x86_feature_detected!("cmpxchg16b") || arena & 15 != 0
        || !writable(arena, 0x39) { return None; }
    // The only statically identified direct caller has returned the
    // context index and set this exact inactive identity marker.
    if read::<u32>(arena.checked_sub(0x20)?)? != 0x80808080 { return None; }
    let base = read::<usize>(arena)?;
    let fields @ [cap, start, cursor, seq] = read::<[u32; 4]>(arena + 8)?;
    let handle = read::<usize>(arena + 0x30)?;
    let owned = read::<u8>(arena + 0x38)?;
    if base == 0 || cap >= MARK || (base | cap as usize | start as usize) & 3 != 0
        || start.checked_add(4)? != cursor || cursor > cap
        || handle == 0 || handle == usize::MAX || owned > 1 { return None; }
    base.checked_add(cap as usize)?;
    let header = base.checked_add(start as usize)?;
    if !writable(header, 4) { return None; }
    let tagged = snapshot(arena + 0x20);
    if tagged.head != ((u64::from(seq) << 32) | u64::from(start))
        || tagged.tag & WAITER != 0
        || unsafe { (&*(header as *const AtomicU32)).load(Acquire) } != 0 {
        return None;
    }
    Some(IdleDestroy { base, fields, handle, owned, tagged })
}

/// Once the final sealed section is retired, native context ownership
/// excludes a new writer/consumer for this incarnation. Synchronize the
/// tail of the actual shared release leaf, including native fallback,
/// then let the original destructor perform its exact free/close order.
/// No native free, close or allocator callback runs under the stripe.
fn destroy_or_original(arena: usize, before_barrier: impl FnOnce(),
    original: impl FnOnce(usize) -> u32) -> (u32, bool) {
    let synchronized = if let Some(identity) = idle_destroy(arena) {
        before_barrier();
        let guard = release_lock(arena).lock().unwrap_or_else(|_| std::process::abort());
        let unchanged = idle_destroy(arena) == Some(identity);
        drop(guard);
        unchanged
    } else { false };
    (original(arena), synchronized)
}

extern "win64" fn destroy_live(arena: usize) -> u32 {
    DESTROY.stats.calls.fetch_add(1, Relaxed);
    let (result, synchronized) = destroy_or_original(arena, || {}, |a| {
        // The original tail calls CloseHandle (BOOL). Preserve its
        // return and the conditional owned-backing free.
        let original: extern "win64" fn(usize) -> u32 =
            unsafe { std::mem::transmute(DESTROY.original()) };
        original(a)
    });
    if synchronized { DESTROY.stats.matches.fetch_add(1, Relaxed); }
    else { DESTROY.stats.skip(); }
    result
}

pub(super) fn install_destroy(base: usize, size: usize) {
    if Mode::of(DESTROY.name) != Mode::On || !shared_leaf_installed()
        || !std::is_x86_feature_detected!("cmpxchg16b")
        || base == 0 || base.checked_add(size).is_none()
        || ![
            // Actual enclosing destructor returns the context index
            // before calling this arena leaf; verify that call site.
            (0x2475140, 0x71, 0x3ccd81abfc0c99f2),
            (0x24751c0, 0x23, 0x8cd648e04206b116),
            (0x24751f0, 0x2f, 0x027a79b2ec628273),
            (0x4d9c130, 5, 0xa42a571fba5332f),
            (0x1534710, 7, 0x04bc6ff5a5cafeb6),
            (0x5861c40, 0x3a, 0x3e492409cc6e5434),
            (0x58365b0, 0x2d, 0x924ae31a12900277),
        ].into_iter().all(|(a,n,h)| matches(base,size,a,n,h)) { return; }
    let _ = shadow::install_replacement(base, size, &DESTROY, destroy_live as *const () as usize);
}

fn expected_root(base: usize, cap: usize, start: usize) -> Option<usize> {
    if base == 0 || cap < ROOT_SIZE + 8 || cap >= MARK as usize
        || (base | cap | start) & 3 != 0 || start.checked_add(4)? > cap {
        return None;
    }
    let end = base.checked_add(cap)?;
    let direct = base.checked_add(start)?.checked_add(4)?.checked_add(7)? & !7;
    let root = if direct.checked_add(ROOT_SIZE + 4)? <= end { direct }
        else { base.checked_add(7)? & !7 };
    (root.checked_add(ROOT_SIZE)? <= end).then_some(root)
}

struct Section {
    base: usize,
    cap: usize,
    cell: usize,
    handle: usize,
    start: usize,
    length: u32,
    token: u64,
}

impl Section {
    fn header(&self, offset: usize) -> &AtomicU32 {
        // Complete mapped backing and dword-aligned extents were
        // checked. An unmarked owned section prevents reuse during
        // preparation; after marking, only an exact head permits a
        // scan. Never read the chain after observing a passed token.
        unsafe { &*((self.base + offset) as *const AtomicU32) }
    }

    fn next(&self, offset: usize, length: usize) -> Option<usize> {
        if length < 4 || length & 3 != 0 || length >= self.cap { return None; }
        let end = offset.checked_add(length)?;
        let next = if end >= self.cap { end - self.cap } else { end };
        (next.checked_add(4)? <= self.cap).then_some(next)
    }

    // Same native walk: consume marked successors, stop at the first
    // unmarked header, including the writer's zero sentinel. A racing
    // out-of-order release or waiter changes the tag; retry the walk.
    fn scan(&self) -> Option<(usize, u32)> {
        let mut consumed = self.length as usize;
        let mut offset = self.next(self.start, consumed)?;
        let mut seq = ((self.token >> 32) as u32).wrapping_add(1);
        loop {
            let word = self.header(offset).load(Acquire);
            if word & MARK == 0 { return Some((offset, seq)); }
            let len = (word & !MARK) as usize;
            consumed = consumed.checked_add(len)?;
            if consumed >= self.cap { return None; }
            offset = self.next(offset, len)?;
            seq = seq.wrapping_add(1);
        }
    }
}

fn prepare(root: usize, arena: usize, token: u64) -> Option<Section> {
    if !std::is_x86_feature_detected!("cmpxchg16b") || arena & 15 != 0
        || !writable(arena, 0x38) { return None; }
    let base = read::<usize>(arena)?;
    let cap = read::<u32>(arena + 8)? as usize;
    let start = token as u32 as usize;
    let handle = read::<usize>(arena + 0x30)?;
    if cap < ROOT_SIZE + 8 || cap >= MARK as usize || cap & 3 != 0
        || base & 3 != 0 || start & 3 != 0 || start.checked_add(4)? > cap
        || handle == 0 || handle == usize::MAX || !writable(base, cap) { return None; }
    if root != expected_root(base, cap, start)?
        || read::<[u64; 2]>(root)? != [arena as u64, token] { return None; }
    let cell = arena.checked_add(0x20)?;
    let state = snapshot(cell);
    // The dispatcher supplies unique ownership of a consumed root,
    // not an arbitrary token. Reject stale or incoherent generations
    // before touching its section. An outstanding section occupies
    // at least its four-byte header in the circular interval.
    let frontier = state.head as u32 as usize;
    let age = state.relative(token);
    if frontier & 3 != 0 || frontier.checked_add(4)? > cap || age < 0
        || ((age == 0) != (state.head == token))
        || (age != 0 && frontier == start) { return None; }
    let preceding = if start >= frontier { start - frontier } else { cap - frontier + start };
    if (age as usize).checked_mul(4)? > preceding { return None; }
    let length = unsafe { (&*((base + start) as *const AtomicU32)).load(Acquire) };
    let offset = root - base;
    let distance = if offset >= start { offset - start } else { cap - start + offset };
    if length & MARK != 0 || distance.checked_add(ROOT_SIZE)? > length as usize {
        return None;
    }
    let section = Section { base, cap, cell, handle, start, length, token };
    section.scan()?; // refuse malformed already-marked successors before mutation
    Some(section)
}

/// Read-only receipt for the dispatcher that still owns this unmarked
/// section. Unlike a retirement receipt this never marks or advances it.
pub(super) struct DispatchSection {
    section: Section,
    root: usize,
    arena: usize,
}

impl DispatchSection {
    pub(super) fn read(root: usize) -> Option<Self> {
        let [arena, token] = read::<[u64; 2]>(root)?;
        let arena = arena as usize;
        Some(Self { section: prepare(root, arena, token)?, root, arena })
    }

    pub(super) fn current(&self) -> bool {
        let s = &self.section;
        if !(read::<[u64; 2]>(self.root) == Some([self.arena as u64, s.token])
            && read::<usize>(self.arena) == Some(s.base)
            && read::<u32>(self.arena + 8) == Some(s.cap as u32)
            && read::<u32>(s.base + s.start) == Some(s.length)) {
            return false;
        }
        let state = snapshot(s.cell);
        let age = state.relative(s.token);
        let frontier = state.head as u32 as usize;
        if frontier & 3 != 0 || frontier.checked_add(4).is_none_or(|end| end > s.cap)
            || age < 0 || ((age == 0) != (state.head == s.token))
            || (age != 0 && frontier == s.start) { return false; }
        let preceding = if s.start >= frontier { s.start - frontier }
            else { s.cap - frontier + s.start };
        (age as usize).checked_mul(4).is_some_and(|distance| distance <= preceding)
    }

    // Return circular position, while requiring each allocation itself
    // to be contiguous and completely inside the sealed section.
    pub(super) fn occupied(&self, at: usize, len: usize) -> Option<usize> {
        let s = &self.section;
        let offset = at.checked_sub(s.base)?;
        if at & 7 != 0 || offset.checked_add(len)? > s.cap { return None; }
        let distance = if offset >= s.start { offset - s.start }
            else { s.cap - s.start + offset };
        (distance >= 4 && distance.checked_add(len)? <= s.length as usize)
            .then_some(distance)
    }
}

/// The only irreversible operation before the tagged CAS is marking
/// the uniquely owned section. No native replay after this point.
/// A test-only closure can arrange real competing CAS operations.
fn retire(root: usize, arena: usize, token: u64,
    mut before_cas: impl FnMut(usize), wake: impl FnOnce(usize)) -> bool {
    let Some(section) = prepare(root, arena, token) else { return false; };
    if section.header(section.start).compare_exchange(section.length, section.length | MARK,
        SeqCst, SeqCst).is_err() {
        // Two consumers for one root violate the original ownership
        // contract. Never replay a potentially already released root.
        std::process::abort();
    }
    // The native release marks before taking its coherent tagged
    // snapshot. A preceding owner may have swept this section
    // already, or advanced only as far as its header.
    let mut state = snapshot(section.cell);
    loop {
        let relative = state.relative(token);
        // The earlier head has already swept our marked section.
        // Native release returns without another tag increment, wake
        // or header read; that backing may already be in use again.
        if relative < 0 { return true; }
        let at_head = relative == 0;
        let desired = if at_head {
            if state.head != token { std::process::abort(); }
            let Some((next, seq)) = section.scan() else { std::process::abort(); };
            state.advanced(next, seq)
        } else {
            state.marked()
        };
        before_cas(section.cell);
        let observed = cas(section.cell, state, desired);
        if observed == state {
            // The successful CAS, and only that CAS, consumes the
            // native parked bit. An original semaphore wait may be
            // pending or about to enter; ReleaseSemaphore preserves
            // the notification in either case.
            if at_head && state.tag & WAITER != 0 { wake(section.handle); }
            return true;
        }
        state = observed;
    }
}

/// The original leaf receives the consumed arena/token, not the root.
/// All statically verified callers load those two words from their
/// consumed root immediately before entry. Re-derive its first
/// reservation and validate the exact root identity under the stripe.
/// Native fallback MUST remain inside the same stripe: it can mark
/// and sweep a predecessor just as the replacement can.
fn serialized_release(arena: usize, token: u64,
    before_cas: impl FnMut(usize), wake: impl FnOnce(usize),
    fallback: impl FnOnce(usize, u64)) -> bool {
    let _guard = release_lock(arena).lock().unwrap_or_else(|_| std::process::abort());
    let root = (|| {
        let base = read::<usize>(arena)?;
        let cap = read::<u32>(arena.checked_add(8)?)? as usize;
        expected_root(base, cap, token as u32 as usize)
    })();
    if root.is_some_and(|root| retire(root, arena, token, before_cas, wake)) {
        true
    } else {
        fallback(arena, token);
        false
    }
}

extern "win64" fn release_leaf(arena: usize, token: u64) {
    let base = super::BASE.load(Relaxed);
    LEAF.stats.calls.fetch_add(1, Relaxed);
    let done = serialized_release(arena, token, |_| {}, |handle| {
        let release: extern "win64" fn(usize, u32) =
            unsafe { std::mem::transmute(base + 0x4daa220) };
        release(handle, 1);
        WAKES.fetch_add(1, Relaxed);
    }, |arena, token| {
        let original: extern "win64" fn(usize, u64) =
            unsafe { std::mem::transmute(LEAF.original()) };
        original(arena, token);
    });
    if done { LEAF.stats.matches.fetch_add(1, Relaxed); }
    else { LEAF.stats.skip(); }
}

#[cfg(test)]
pub(crate) fn retire_for_test(root: usize, arena: usize, token: u64,
    wake: impl FnOnce(usize)) -> bool {
    retire(root, arena, token, |_| {}, wake)
}

#[cfg(test)]
pub(crate) fn serialized_retire_for_test(arena: usize, token: u64,
    wake: impl FnOnce(usize)) -> bool {
    serialized_release(arena, token, |_| {}, wake, |_, _| panic!("unexpected release fallback"))
}

pub(super) fn shared_leaf_installed() -> bool {
    LEAF.stats.installed.load(Relaxed)
}

pub(super) fn configure(base: usize, size: usize) {
    if Mode::of("RING_ARENA_RETIRE") != Mode::On { return; }
    // Called after the normal dispatcher gate, before its entries
    // are patched. The original leaf remains available for fallback.
    if !std::is_x86_feature_detected!("cmpxchg16b") || ![
        (0x2a42d0, 0x2de, 0x5dd91448706ccd70),
        (0x607530, 0x1f8, 0xc2cf6fa6e95eefca),
        (0x1f6130, 0x1f5, 0xa235ed43f0283793),
        (0x55ac400, 0x177, 0xac0222cde9ad52c1),
        (0xa370, 0x261, 0xd735d27e8d4bf99d),
        (0x4daa220, 5, 0xa13d9ced7e7a8d98),
        (0x7330, 0xa, 0xc39c99f52998791a),
        (0x2a1be0, 5, 0x8a933feb2e0df9eb),
        (0x569f0, 0x29, 0xc356eee1595cfdb7),
    ].into_iter().all(|(a,n,h)| matches(base,size,a,n,h)) { return; }
    ENABLED.store(true, Relaxed);
}

// Called after every original leaf fingerprint consumer. The early
// configure check proved all three original callers before patching.
pub(super) fn install_leaf(base: usize, size: usize) {
    if !ENABLED.load(Relaxed) || Mode::of(LEAF.name) != Mode::On
        || !super::DISPATCH.stats.installed.load(Relaxed)
        || ![(LEAF_RVA, 0x177, 0xac0222cde9ad52c1),
            (0x1f6130, 0x1f5, 0xa235ed43f0283793),
            (0x4daa220, 5, 0xa13d9ced7e7a8d98),
            (0x7330, 0xa, 0xc39c99f52998791a)]
            .into_iter().all(|(a,n,h)| matches(base,size,a,n,h)) {
        return;
    }
    let _ = shadow::install_replacement(base, size, &LEAF, release_leaf as *const () as usize);
}

pub(super) fn try_live(base: usize, root: usize, arena: usize, token: u64) -> bool {
    // When the shared leaf is installed, the dispatcher must enter it
    // as well, not take the old unlocked direct replacement path.
    if !ENABLED.load(Relaxed) || LEAF.stats.installed.load(Relaxed) { return false; }
    let done = retire(root, arena, token, |_| {}, |handle| {
        let release: extern "win64" fn(usize, u32) =
            unsafe { std::mem::transmute(base + 0x4daa220) };
        release(handle, 1);
        WAKES.fetch_add(1, Relaxed);
    });
    if done { RETIRED.fetch_add(1, Relaxed); } else { FALLBACK.fetch_add(1, Relaxed); }
    done
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    ENABLED.load(Relaxed).then(|| format!("arena section retirement replaced={} original={} wakes={}; shared leaf installed={} replaced={} original={}; idle destruction barrier installed={} synchronized={} original={}",
        RETIRED.load(Relaxed), FALLBACK.load(Relaxed), WAKES.load(Relaxed),
        LEAF.stats.installed.load(Relaxed), LEAF.stats.matches.load(Relaxed),
        LEAF.stats.skipped.load(Relaxed), DESTROY.stats.installed.load(Relaxed),
        DESTROY.stats.matches.load(Relaxed), DESTROY.stats.skipped.load(Relaxed)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(align(16))]
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Aligned([u64; 2]);

    struct Fixture {
        arena: Box<[Aligned; 6]>,
        storage: Vec<Aligned>,
        root: usize,
        token: u64,
    }
    impl Fixture {
        fn new(start: usize, length: u32, seq: u32, tag: u64) -> Self {
            let mut f = Self {
                arena: Box::new(std::array::from_fn(|_| Aligned([0; 2]))),
                storage: vec![Aligned([0; 2]); 0x1000 / 16],
                root: 0,
                token: (u64::from(seq) << 32) | start as u64,
            };
            let a = f.arena();
            let base = f.base();
            let direct = (base + start + 4 + 7) & !7;
            f.root = if direct + ROOT_SIZE + 4 <= base + 0x1000 { direct } else { base };
            unsafe {
                (a as *mut usize).write(base);
                ((a + 8) as *mut u32).write(0x1000);
                ((a + 0x20) as *mut u64).write(f.token);
                ((a + 0x28) as *mut u64).write(tag);
                ((a + 0x30) as *mut usize).write(0x1234);
                (f.root as *mut u64).write(a as u64);
                ((f.root + 8) as *mut u64).write(f.token);
            }
            f.header(start).store(length, SeqCst);
            f
        }
        fn arena(&self) -> usize { self.arena.as_ptr() as usize + 0x20 }
        fn base(&self) -> usize { self.storage.as_ptr() as usize }
        fn cell(&self) -> usize { self.arena() + 0x20 }
        fn set_head(&self, offset: usize, seq: u32, tag: u64) {
            let old = snapshot(self.cell());
            assert_eq!(cas(self.cell(), old, Tagged { head: (u64::from(seq) << 32) | offset as u64, tag }), old);
        }
        fn header(&self, offset: usize) -> &AtomicU32 {
            unsafe { &*((self.base() + offset) as *const AtomicU32) }
        }
        fn retire(&self, before: impl FnMut(usize), wake: impl FnOnce(usize)) -> bool {
            retire(self.root, self.arena(), self.token, before, wake)
        }
        fn snap(&self) -> (Box<[Aligned; 6]>, Vec<Aligned>) {
            (self.arena.clone(), self.storage.clone())
        }
        fn destroy_fields(&self, start: u32, seq: u32, owned: u8) {
            let a = self.arena();
            unsafe {
                ((a - 0x20) as *mut u32).write(0x80808080);
                ((a + 0xc) as *mut u32).write(start);
                ((a + 0x10) as *mut u32).write(start + 4);
                ((a + 0x14) as *mut u32).write(seq);
                ((a + 0x38) as *mut u8).write(owned);
            }
        }
    }

    #[test]
    fn b165_exact_head_marks_and_stops_at_first_unmarked_header() {
        let f = Fixture::new(0x100, 0x78, 9, 0x8000_0000_ffff_ffff);
        f.header(0x178).store(0x80, SeqCst);
        f.header(0x1f8).store(MARK | 0x80, SeqCst);
        assert!(f.retire(|_| {}, |_| panic!("no parked waiter")));
        assert_eq!(f.header(0x100).load(Acquire), MARK | 0x78);
        assert_eq!(f.header(0x178).load(Acquire), 0x80);
        assert_eq!(snapshot(f.cell()), Tagged {
            head: (10u64 << 32) | 0x178, tag: 0x8000_0000_0000_0000
        });
    }

    #[test]
    fn b165_wrapped_head_sweeps_marked_sections_and_wakes_exact_waiter_once() {
        let f = Fixture::new(0xfe0, 0x90, u32::MAX, 0xa000_0001_0000_0007);
        f.header(0x70).store(MARK | 0x78, SeqCst);
        f.header(0xe8).store(MARK | 0x80, SeqCst);
        let mut wakes = 0;
        assert!(f.retire(|_| {}, |handle| {
            assert_eq!(handle, 0x1234);
            assert_eq!(snapshot(f.cell()), Tagged {
                head: (2u64 << 32) | 0x168, tag: 0xa000_0000_0000_0008
            });
            wakes += 1;
        }));
        assert_eq!(wakes, 1);
        assert_eq!(f.header(0xfe0).load(Acquire), MARK | 0x90);
        assert_eq!(f.header(0x168).load(Acquire), 0);
        let before = f.snap();
        assert!(!f.retire(|_| panic!("replay"), |_| panic!("replay wake")));
        assert_eq!(f.snap(), before);
    }

    #[test]
    fn b165_failed_cas_rescans_real_marked_successor_and_new_parked_bit() {
        let f = Fixture::new(0x100, 0x78, 3, 0x24);
        f.header(0x178).store(0x88, SeqCst);
        let mut attempts = 0;
        let mut wakes = 0;
        assert!(f.retire(|cell| {
            attempts += 1;
            if attempts == 1 {
                assert_eq!(f.header(0x100).load(Acquire), MARK | 0x78);
                // Interleave the original nonhead completion and
                // original writer's park CAS after the first scan.
                f.header(0x178).store(MARK | 0x88, SeqCst);
                let old = snapshot(cell);
                let changed = Tagged { head: old.head, tag: (old.tag + 1) | WAITER };
                assert_eq!(cas(cell, old, changed), old);
            }
        }, |handle| {
            assert_eq!(handle, 0x1234);
            wakes += 1;
            assert_eq!(snapshot(f.cell()), Tagged { head: (5u64 << 32) | 0x200, tag: 0x26 });
        }));
        assert_eq!((attempts, wakes), (2, 1));
    }

    #[test]
    fn b165_refuses_nonhead_unknown_root_duplicate_or_malformed_chain_before_mark() {
        for case in 0..11 {
            let f = Fixture::new(0x100, 0x78, 3, 0x24);
            let root = if case == 0 { f.root + 8 } else { f.root };
            match case {
                0 => (),
                1 => {
                    let old = snapshot(f.cell());
                    assert_eq!(cas(f.cell(), old, Tagged { head: (2u64 << 32) | 0x100, tag: old.tag }), old);
                }
                2 => f.header(0x100).store(MARK | 0x78, SeqCst),
                3 => f.header(0x100).store(0x70, SeqCst),
                4 => f.header(0x178).store(MARK, SeqCst),
                5 => f.header(0x178).store(MARK | 0xf88, SeqCst),
                6 => unsafe { ((f.arena() + 0x30) as *mut usize).write(0) },
                7 => unsafe { ((f.root + 8) as *mut u64).write(f.token + 1) },
                8 => f.set_head(0x80, 3, 0x24),
                9 => f.set_head(0x180, 4, 0x24),
                10 => f.set_head(0xfc, 1, 0x24),
                _ => unreachable!(),
            }
            let before = f.snap();
            assert!(!retire(root, f.arena(), f.token, |_| panic!("CAS"), |_| panic!("wake")), "case {case}");
            assert_eq!(f.snap(), before, "case {case}");
        }
    }

    #[test]
    fn b166_nonhead_publishes_only_count_and_preserves_parked_bit_across_wrap() {
        let f = Fixture::new(0x100, 0x78, 0, 0);
        let tag = 0xa000_0001_ffff_ffff;
        f.set_head(0xf80, u32::MAX, tag);
        f.header(0xf80).store(0x180, SeqCst);
        f.header(0x178).store(MARK | 0x80, SeqCst);
        assert!(f.retire(|_| {
            assert_eq!(f.header(0x100).load(Acquire), MARK | 0x78);
        }, |_| panic!("nonhead cannot wake")));
        assert_eq!(snapshot(f.cell()), Tagged { head: (u64::from(u32::MAX) << 32) | 0xf80, tag: 0xa000_0001_0000_0000 });
        assert_eq!(f.header(0xf80).load(Acquire), 0x180);
        assert_eq!(f.header(0x178).load(Acquire), MARK | 0x80);
    }

    #[test]
    fn b166_nonhead_cas_retry_promotes_to_head_and_wakes_native_waiter_once() {
        let f = Fixture::new(0x100, 0x78, 3, 0);
        f.set_head(0x80, 2, 7);
        f.header(0x80).store(0x80, SeqCst);
        f.header(0x178).store(MARK | 0x80, SeqCst);
        let mut attempts = 0;
        let mut wakes = 0;
        assert!(f.retire(|cell| {
            attempts += 1;
            if attempts == 1 {
                // The preceding release scanned before our mark and
                // now advances only to us. A writer subsequently parks.
                f.header(0x80).store(MARK | 0x80, SeqCst);
                let old = snapshot(cell);
                assert_eq!(cas(cell, old, old.advanced(0x100, 3)), old);
                let old = snapshot(cell);
                assert_eq!(cas(cell, old, Tagged { head: old.head, tag: old.tag | WAITER }), old);
            }
        }, |handle| {
            assert_eq!(handle, 0x1234);
            assert_eq!(snapshot(f.cell()), Tagged { head: (5u64 << 32) | 0x1f8, tag: 9 });
            wakes += 1;
        }));
        assert_eq!((attempts, wakes), (2, 1));
    }

    #[test]
    fn b166_nonhead_swept_by_preceding_head_does_not_replay_or_read_reused_header() {
        let f = Fixture::new(0x100, 0x78, 3, 0);
        f.set_head(0x80, 2, WAITER | 9);
        f.header(0x80).store(0x80, SeqCst);
        let mut attempts = 0;
        assert!(f.retire(|cell| {
            attempts += 1;
            assert_eq!(attempts, 1);
            assert_eq!(f.header(0x100).load(Acquire), MARK | 0x78);
            f.header(0x80).store(MARK | 0x80, SeqCst);
            let old = snapshot(cell);
            assert_eq!(cas(cell, old, old.advanced(0x178, 4)), old);
            // Native writer is now free to overwrite the retired bytes.
            f.header(0x100).store(0, SeqCst);
            f.header(0x178).store(MARK, SeqCst);
        }, |_| panic!("preceding head already consumed waiter")));
        assert_eq!(attempts, 1);
        assert_eq!(snapshot(f.cell()), Tagged { head: (4u64 << 32) | 0x178, tag: 10 });
        assert_eq!(f.header(0x100).load(Acquire), 0);
    }

    #[test]
    fn b166_nonhead_retry_reloads_tag_without_consuming_waiter() {
        let f = Fixture::new(0x100, 0x78, 3, 0);
        f.set_head(0x80, 2, 10);
        f.header(0x80).store(0x80, SeqCst);
        let mut attempts = 0;
        assert!(f.retire(|cell| {
            attempts += 1;
            if attempts == 1 {
                let old = snapshot(cell);
                assert_eq!(cas(cell, old, Tagged { head: old.head, tag: old.tag | WAITER }), old);
            }
        }, |_| panic!("nonhead cannot wake")));
        assert_eq!(attempts, 2);
        assert_eq!(snapshot(f.cell()), Tagged { head: (2u64 << 32) | 0x80, tag: WAITER | 11 });
    }

    #[test]
    fn b171_shared_leaf_serializes_delayed_nonhead_before_real_head_sweep_and_reset() {
        use std::sync::{TryLockError, mpsc};
        // Exact two sealed sections followed by a zero active header.
        let f = Fixture::new(0x100, 0x78, 3, 0);
        f.set_head(0x80, 2, WAITER | 9);
        f.header(0x80).store(0x80, SeqCst);
        let arena = f.arena();
        let first_token = (2u64 << 32) | 0x80;
        unsafe {
            ((f.base() + 0x88) as *mut usize).write(arena);
            ((f.base() + 0x90) as *mut u64).write(first_token);
            ((arena + 0xc) as *mut u32).write(0x178);
            ((arena + 0x10) as *mut u32).write(0x17c);
            ((arena + 0x14) as *mut u32).write(4);
        }
        let (marked_tx, marked_rx) = mpsc::channel();
        let (blocked_tx, blocked_rx) = mpsc::channel();
        std::thread::scope(|scope| {
            let f = &f;
            scope.spawn(move || {
                marked_rx.recv().unwrap();
                assert_eq!(f.header(0x100).load(Acquire), MARK | 0x78);
                // The earlier consumer cannot sweep while the delayed
                // nonhead owner is between its mark and tagged CAS.
                assert!(matches!(release_lock(arena).try_lock(), Err(TryLockError::WouldBlock)));
                blocked_tx.send(()).unwrap();
                assert!(serialized_release(arena, first_token, |_| {
                    assert_eq!(snapshot(f.cell()), Tagged { head: first_token, tag: WAITER | 10 });
                }, |handle| {
                    assert_eq!(handle, 0x1234);
                    assert_eq!(snapshot(f.cell()), Tagged { head: (4u64 << 32) | 0x178, tag: 11 });
                    // CPU fixture of the original idle-reset stores
                    // for a general slow reservation of 0xf00 bytes.
                    // Neither the tail nor the prefix can fit this
                    // request until reset, while the fresh arena can.
                    // The writer never acquires the release stripe.
                    let request = 0xf00;
                    assert!(0x180 + request > 0x1000 && request >= 0x178);
                    assert!(8 + request <= 0x1000);
                    unsafe {
                        ((arena + 0x20) as *mut u64).write(0);
                        ((arena + 0x28) as *mut u64).write(0);
                        ((arena + 0xc) as *mut u32).write(0);
                        ((arena + 0x10) as *mut u32).write(4);
                        ((arena + 0x14) as *mut u32).write(0);
                    }
                    f.header(0).store(0, SeqCst);
                    // Old bytes may immediately become writer storage.
                    f.header(0x100).store(0, SeqCst);
                    unsafe { ((arena + 0x10) as *mut u32).write((8 + request) as u32); }
                }, |_, _| panic!("head fallback")));
            });
            let mut attempts = 0;
            assert!(serialized_release(arena, f.token, |_| {
                attempts += 1;
                assert_eq!(attempts, 1);
                marked_tx.send(()).unwrap();
                blocked_rx.recv().unwrap();
                assert_eq!(snapshot(f.cell()), Tagged { head: first_token, tag: WAITER | 9 });
            }, |_| panic!("nonhead must not wake"), |_, _| panic!("nonhead fallback")));
            assert_eq!(attempts, 1);
        });
        assert_eq!(snapshot(f.cell()), Tagged { head: 0, tag: 0 });
        assert_eq!(f.header(0x100).load(Acquire), 0);
        assert_eq!(read::<[u32; 3]>(arena + 0xc), Some([0, 0xf08, 0]));
    }

    #[test]
    fn b171_leaf_fallback_holds_same_stripe_and_keeps_unadmitted_token_untouched() {
        use std::sync::TryLockError;
        let f = Fixture::new(0x100, 0x78, 3, 0x24);
        let before = f.snap();
        let mut calls = 0;
        // A root mismatch must preserve the original native argument
        // pair, with the same exclusion as the replacement path.
        let unknown = f.token + 8;
        assert!(!serialized_release(f.arena(), unknown, |_| panic!("CAS"),
            |_| panic!("wake"), |a, t| {
                assert_eq!((a, t), (f.arena(), unknown));
                assert!(matches!(release_lock(a).try_lock(), Err(TryLockError::WouldBlock)));
                calls += 1;
            }));
        assert_eq!(calls, 1);
        assert_eq!(f.snap(), before);
        drop(release_lock(f.arena()).lock().unwrap());
        assert!(serialized_release(f.arena(), f.token, |_| {
            assert!(matches!(release_lock(f.arena()).try_lock(), Err(TryLockError::WouldBlock)));
        }, |_| panic!("wake"), |_, _| panic!("fallback")));
        assert_eq!(snapshot(f.cell()), Tagged { head: (4u64 << 32) | 0x178, tag: 0x25 });
        drop(release_lock(f.arena()).lock().unwrap());
    }

    #[test]
    fn b171_shared_leaf_rederives_wrapped_root_and_preserves_native_waiter_wake() {
        let f = Fixture::new(0xfe0, 0x90, u32::MAX, 0x123);
        let mut wakes = 0;
        let mut attempts = 0;
        assert!(serialized_release(f.arena(), f.token, |cell| {
            attempts += 1;
            if attempts == 1 {
                // A writer registers without acquiring the release
                // stripe, so the original CAS retry still matters.
                let old = snapshot(cell);
                assert_eq!(cas(cell, old, old.parked()), old);
            }
        }, |handle| {
            assert_eq!(handle, 0x1234);
            assert_eq!(snapshot(f.cell()), Tagged { head: 0x70, tag: 0x124 });
            wakes += 1;
        }, |_, _| panic!("wrapped root fallback")));
        assert_eq!((attempts, wakes), (2, 1));
        assert_eq!(f.header(0xfe0).load(Acquire), MARK | 0x90);
        for insn in LEAF.site.insns { assert!(crate::tramp::parse(insn).is_ok()); }
    }

    #[test]
    fn b175_idle_destructor_joins_actual_final_release_wake_before_native_close() {
        use std::sync::{TryLockError, mpsc};
        let f = Fixture::new(0x100, 0x78, 3, WAITER | 0x123);
        let a = f.arena();
        f.destroy_fields(0x178, 4, 1);
        let (published_tx, published_rx) = mpsc::channel();
        let (barrier_tx, barrier_rx) = mpsc::channel();
        let wake_done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let f = &f;
            let wake_done = &wake_done;
            scope.spawn(move || {
                assert!(serialized_release(a, f.token, |_| {}, |h| {
                    assert_eq!(h, 0x1234);
                    assert_eq!(snapshot(f.cell()), Tagged { head: (4u64 << 32) | 0x178, tag: 0x124 });
                    // This is still inside the real release leaf,
                    // after publication and before its wake returns.
                    published_tx.send(()).unwrap();
                    barrier_rx.recv().unwrap();
                    wake_done.store(true, SeqCst);
                }, |_, _| panic!("release fallback")));
            });
            published_rx.recv().unwrap();
            let before = idle_destroy(a).unwrap();
            let mut calls = 0;
            assert_eq!(destroy_or_original(a, || {
                assert!(!wake_done.load(SeqCst));
                assert!(matches!(release_lock(a).try_lock(), Err(TryLockError::WouldBlock)));
                barrier_tx.send(()).unwrap();
            }, |arena| {
                calls += 1;
                assert_eq!(arena, a);
                assert!(wake_done.load(SeqCst));
                assert_eq!(idle_destroy(a), Some(before));
                // Native free/close callbacks never own the stripe.
                drop(release_lock(a).try_lock().unwrap());
                1
            }), (1, true));
            assert_eq!(calls, 1);
        });
        for insn in DESTROY.site.insns { assert!(crate::tramp::parse(insn).is_ok()); }
    }

    #[test]
    fn b175_idle_destructor_also_joins_native_release_fallback_tail() {
        use std::sync::{TryLockError, mpsc};
        let f = Fixture::new(0x100, 0x78, 3, WAITER | 0x123);
        let a = f.arena();
        f.destroy_fields(0x178, 4, 0); // borrowed backing: native closes only
        // Refuse checked release before its first mutation, forcing
        // the original callback under the exact same B171 stripe.
        unsafe { ((f.root + 8) as *mut u64).write(f.token + 8); }
        let (published_tx, published_rx) = mpsc::channel();
        let (barrier_tx, barrier_rx) = mpsc::channel();
        let finished = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let f = &f;
            let finished = &finished;
            scope.spawn(move || {
                assert!(!serialized_release(a, f.token, |_| panic!("checked CAS"),
                    |_| panic!("checked wake"), |arena, token| {
                        assert_eq!((arena, token), (a, f.token));
                        // CPU native fallback fixture: exact mark and
                        // final head publication before its tail wake.
                        f.header(0x100).store(MARK | 0x78, SeqCst);
                        let old = snapshot(f.cell());
                        assert_eq!(cas(f.cell(), old, old.advanced(0x178, 4)), old);
                        published_tx.send(()).unwrap();
                        barrier_rx.recv().unwrap();
                        finished.store(true, SeqCst);
                    }));
            });
            published_rx.recv().unwrap();
            assert_eq!(destroy_or_original(a, || {
                assert!(matches!(release_lock(a).try_lock(), Err(TryLockError::WouldBlock)));
                assert!(!finished.load(SeqCst));
                barrier_tx.send(()).unwrap();
            }, |arena| {
                assert_eq!(arena, a);
                assert!(finished.load(SeqCst));
                assert_eq!(idle_destroy(a).unwrap().owned, 0);
                drop(release_lock(a).try_lock().unwrap());
                0 // preserve native close failure
            }), (0, true));
        });
    }

    #[test]
    fn b175_nonidle_or_unknown_destructor_never_waits_and_replays_original_once() {
        for case in 0..9 {
            let f = Fixture::new(0x100, 0x78, 3, 0x123);
            let a = f.arena();
            f.destroy_fields(0x178, 4, 1);
            f.set_head(0x178, 4, 0x124);
            match case {
                0 => f.set_head(0x100, 3, 0x123), // outstanding section
                1 => f.set_head(0x178, 4, WAITER | 0x124),
                2 => f.set_head(0x178, 5, 0x124), // wrong epoch
                3 => unsafe { ((a + 0x10) as *mut u32).write(0x180); },
                4 => f.header(0x178).store(0x78, SeqCst),
                5 => unsafe { ((a + 0x30) as *mut usize).write(0); },
                6 => unsafe { ((a + 0x38) as *mut u8).write(2); },
                7 => unsafe { ((a - 0x20) as *mut u32).write(0); },
                8 => unsafe { (a as *mut usize).write(0); },
                _ => unreachable!(),
            }
            let before = f.snap();
            // If the wrapper joined the stripe on unsupported work,
            // this held guard would deadlock the test.
            let guard = release_lock(a).lock().unwrap();
            let mut calls = 0;
            assert_eq!(destroy_or_original(a, || panic!("must not join stripe"), |arena| {
                calls += 1;
                assert_eq!(arena, a);
                assert_eq!(f.snap(), before);
                17
            }), (17, false));
            assert_eq!(calls, 1);
            assert_eq!(f.snap(), before);
            drop(guard);
        }
    }

    #[test]
    fn b175_destructor_rechecks_exact_identity_after_barrier_and_preserves_new_fields() {
        let f = Fixture::new(0x100, 0x78, 3, 0x123);
        let a = f.arena();
        f.destroy_fields(0x178, 4, 1);
        f.set_head(0x178, 4, 0x124);
        let mut calls = 0;
        assert_eq!(destroy_or_original(a, || {
            // Model a violated lifetime assumption before acquisition:
            // the replacement must not claim this identity or edit it.
            unsafe { ((a + 0x30) as *mut usize).write(0x5678); }
        }, |arena| {
            calls += 1;
            assert_eq!(arena, a);
            assert_eq!(read::<usize>(a + 0x30), Some(0x5678));
            drop(release_lock(a).try_lock().unwrap());
            1
        }), (1, false));
        assert_eq!(calls, 1);
    }
}
