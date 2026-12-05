//! Exact head-section retirement at the original dispatcher release
//! boundary. The dispatcher has finished consuming the unique root;
//! no GPU fence, allocator slot or scheduler credit is inferred here.
//! Out-of-order tokens and the alternate native submission path keep
//! the original release leaf. The native writer still owns parking.
use super::{Mode, matches, read, writable};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, SeqCst}};

const MARK: u32 = 1 << 31;
const WAITER: u64 = 1 << 32;
const ROOT_SIZE: usize = 0x70;
static ENABLED: AtomicBool = AtomicBool::new(false);
static RETIRED: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static WAKES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tagged { head: u64, tag: u64 }
impl Tagged {
    fn bits(self) -> u128 { u128::from(self.head) | (u128::from(self.tag) << 64) }
    fn from_bits(bits: u128) -> Self { Self { head: bits as u64, tag: (bits >> 64) as u64 } }
    fn advanced(self, offset: usize, seq: u32) -> Self {
        // Low dword counts successful releases modulo 2^32. The
        // head CAS consumes the parked bit but preserves other flags.
        let count = (self.tag as u32).wrapping_add(1);
        Self { head: (u64::from(seq) << 32) | offset as u64,
            tag: (self.tag & 0xffff_fffe_0000_0000) | u64::from(count) }
    }
}

// The native release and slow writer both use the same aligned
// cmpxchg16b cell. A 0->0 comparison supplies a coherent snapshot.
fn cas(cell: usize, expected: Tagged, desired: Tagged) -> Tagged {
    let old = unsafe { std::arch::x86_64::cmpxchg16b(
        cell as *mut u128, expected.bits(), desired.bits(), SeqCst, SeqCst) };
    Tagged::from_bits(old)
}
fn snapshot(cell: usize) -> Tagged {
    let zero = Tagged { head: 0, tag: 0 };
    cas(cell, zero, zero)
}

struct Head {
    base: usize,
    cap: usize,
    cell: usize,
    handle: usize,
    start: usize,
    length: u32,
    token: u64,
    state: Tagged,
}

impl Head {
    fn header(&self, offset: usize) -> &AtomicU32 {
        // Complete mapped backing and dword-aligned extents were
        // checked. The still-owned head prevents reuse of this chain
        // until our successful CAS. Never read it afterwards.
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

fn prepare(root: usize, arena: usize, token: u64) -> Option<Head> {
    if !std::is_x86_feature_detected!("cmpxchg16b") || arena & 15 != 0
        || !writable(arena, 0x38) { return None; }
    let base = read::<usize>(arena)?;
    let cap = read::<u32>(arena + 8)? as usize;
    let start = token as u32 as usize;
    let handle = read::<usize>(arena + 0x30)?;
    if cap < ROOT_SIZE + 8 || cap >= MARK as usize || cap & 3 != 0
        || base & 3 != 0 || start & 3 != 0 || start.checked_add(4)? > cap
        || handle == 0 || handle == usize::MAX || !writable(base, cap) { return None; }
    let end = base.checked_add(cap)?;
    let direct = base.checked_add(start)?.checked_add(4)?.checked_add(7)? & !7;
    let expected = if direct.checked_add(ROOT_SIZE + 4)? <= end { direct }
        else { base.checked_add(7)? & !7 };
    if root != expected || root.checked_add(ROOT_SIZE)? > end
        || read::<[u64; 2]>(root)? != [arena as u64, token] { return None; }
    let cell = arena.checked_add(0x20)?;
    let state = snapshot(cell);
    // No arbitrary late/out-of-order token enters this replacement.
    // Exact head ownership follows from the original dispatcher
    // caller and its consumed root, not from the memory probe alone.
    if state.head != token { return None; }
    let length = unsafe { (&*((base + start) as *const AtomicU32)).load(Acquire) };
    let offset = root - base;
    let distance = if offset >= start { offset - start } else { cap - start + offset };
    if length & MARK != 0 || distance.checked_add(ROOT_SIZE)? > length as usize {
        return None;
    }
    let head = Head { base, cap, cell, handle, start, length, token, state };
    head.scan()?; // refuse malformed already-marked successors before mutation
    Some(head)
}

/// The only irreversible operation before the tagged CAS is marking
/// the uniquely owned section. No native replay after this point.
/// A test-only closure can arrange real competing CAS operations.
fn retire(root: usize, arena: usize, token: u64,
    mut before_cas: impl FnMut(usize), wake: impl FnOnce(usize)) -> bool {
    let Some(head) = prepare(root, arena, token) else { return false; };
    if head.header(head.start).compare_exchange(head.length, head.length | MARK,
        SeqCst, SeqCst).is_err() {
        // Two consumers for one root violate the original ownership
        // contract. Never replay a potentially already released root.
        std::process::abort();
    }
    let mut state = head.state;
    loop {
        // Only this exact head owner can advance past its own header.
        // A native nonhead retirement can change the tag, not the
        // head. If this invariant breaks, no safe original replay.
        if state.head != token { std::process::abort(); }
        let Some((next, seq)) = head.scan() else { std::process::abort(); };
        let desired = state.advanced(next, seq);
        before_cas(head.cell);
        let observed = cas(head.cell, state, desired);
        if observed == state {
            // The successful CAS, and only that CAS, consumes the
            // native parked bit. An original semaphore wait may be
            // pending or about to enter; ReleaseSemaphore preserves
            // the notification in either case.
            if state.tag & WAITER != 0 { wake(head.handle); }
            return true;
        }
        state = observed;
    }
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

pub(super) fn try_live(base: usize, root: usize, arena: usize, token: u64) -> bool {
    if !ENABLED.load(Relaxed) { return false; }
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
    ENABLED.load(Relaxed).then(|| format!("arena head retirement replaced={} original={} wakes={}",
        RETIRED.load(Relaxed), FALLBACK.load(Relaxed), WAKES.load(Relaxed)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(align(16))]
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Aligned([u64; 2]);

    struct Fixture {
        arena: Box<[Aligned; 4]>,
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
        fn arena(&self) -> usize { self.arena.as_ptr() as usize }
        fn base(&self) -> usize { self.storage.as_ptr() as usize }
        fn cell(&self) -> usize { self.arena() + 0x20 }
        fn header(&self, offset: usize) -> &AtomicU32 {
            unsafe { &*((self.base() + offset) as *const AtomicU32) }
        }
        fn retire(&self, before: impl FnMut(usize), wake: impl FnOnce(usize)) -> bool {
            retire(self.root, self.arena(), self.token, before, wake)
        }
        fn snap(&self) -> (Box<[Aligned; 4]>, Vec<Aligned>) {
            (self.arena.clone(), self.storage.clone())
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
        for case in 0..8 {
            let f = Fixture::new(0x100, 0x78, 3, 0x24);
            let root = if case == 0 { f.root + 8 } else { f.root };
            match case {
                0 => (),
                1 => {
                    let old = snapshot(f.cell());
                    assert_eq!(cas(f.cell(), old, Tagged { head: (2u64 << 32) | 0x80, tag: old.tag }), old);
                }
                2 => f.header(0x100).store(MARK | 0x78, SeqCst),
                3 => f.header(0x100).store(0x70, SeqCst),
                4 => f.header(0x178).store(MARK, SeqCst),
                5 => f.header(0x178).store(MARK | 0xf88, SeqCst),
                6 => unsafe { ((f.arena() + 0x30) as *mut usize).write(0) },
                7 => unsafe { ((f.root + 8) as *mut u64).write(f.token + 1) },
                _ => unreachable!(),
            }
            let before = f.snap();
            assert!(!retire(root, f.arena(), f.token, |_| panic!("CAS"), |_| panic!("wake")), "case {case}");
            assert_eq!(f.snap(), before, "case {case}");
        }
    }
}
