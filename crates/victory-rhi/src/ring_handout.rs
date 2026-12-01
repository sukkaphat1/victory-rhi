//! Original ring-node hand-out under the title's existing lock.
//! No change to fence polling, reference counts or backing memory.
use super::{
    Mode, Site,
    shadow::{self, Shadow},
    tramp::{Jump, ShadowSite},
};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

static SITE: Shadow = Shadow::new(
    "RING_HANDOUT",
    ShadowSite {
        site: Site {
            name: "RING_HANDOUT",
            rva: 0x5C280,
            expected: &[
                0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCF, 0x48,
                0x8D, 0x0D,
            ],
        },
        insns: &[&[0x41, 0x56], &[0x56], &[0x57], &[0x55]],
        jump: Jump::Near5,
    },
);
const LOCK: usize = 0x75DF198;
const TABLE: usize = 0x75DF1C0;
const COUNT: usize = 0x75DF1C8;
const HEAD: usize = 0x75DF1D8;
const STRIDE: usize = 0x58;
const FRESH: u64 = u64::MAX;
const IN_USE: u64 = u64::MAX - 1;
const TAKE_LOCK: usize = 0x4B40;
const DROP_LOCK: usize = 0x4D9DAB0;
const FENCE_DONE: usize = 0x4DAD000;
static BASE: AtomicUsize = AtomicUsize::new(0);
static SELECTED: AtomicU64 = AtomicU64::new(0);
static NO_NODE: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);

// These checked spans contain no image-base relocation. The original
// lock/unlock and fence helpers remain callable.
const CHECKS: &[(usize, usize, u64)] = &[
    (0x5C280, 0xA8, 0x49d0bc0452c8a0b0),
    (TAKE_LOCK, 0x20, 0x1c93fe0a9437ce19),
    (DROP_LOCK, 0x33, 0x79252be37cd4a042),
    (FENCE_DONE, 0x36, 0xdfa2ec947e336c69),
    (0x4DAD040, 0x4A, 0x17af41076c54fc62),
];

unsafe fn get(at: usize) -> usize {
    unsafe { (at as *const usize).read_unaligned() }
}
unsafe fn put(at: usize, value: usize) {
    unsafe { (at as *mut usize).write_unaligned(value) }
}

#[derive(Clone, Copy)]
struct Ring {
    head: usize,
    table: usize,
    count: usize,
    end: usize,
}
impl Ring {
    fn new(head: usize, table: usize, count: usize) -> Option<Self> {
        let end = table.checked_add(count.checked_mul(STRIDE)?)?;
        head.checked_add(16)?;
        if head == 0
            || table == 0
            || count == 0
            || count > u32::MAX as usize
            || head % 8 != 0
            || table % 8 != 0
            || (head < end && table < head + 16)
        {
            return None;
        }
        Some(Self {
            head,
            table,
            count,
            end,
        })
    }
    fn node(&self, p: usize) -> bool {
        p >= self.table && p < self.end && (p - self.table) % STRIDE == 0
    }
    /// Under the existing ring lock, validate the original list before
    /// any fence polling (which can refresh the title's cache) or writes.
    /// Malformed or unrecognized layout delegates to original after unlock.
    unsafe fn validate(&self) -> bool {
        let mut prev = self.head;
        let mut p = unsafe { get(self.head + 8) };
        for _ in 0..self.count {
            if p == self.head {
                return unsafe { get(self.head) == prev };
            }
            if !self.node(p) || unsafe { get(p) != prev } {
                return false;
            }
            prev = p;
            p = unsafe { get(p + 8) };
        }
        p == self.head && unsafe { get(self.head) == prev }
    }
    /// Exactly the original reserve rule: remember the first eligible
    /// node, but accept it only upon seeing an eligible node at traversal
    /// index >= 2. The index counts visited nodes, not eligible nodes.
    /// The old list-serial chain at +0x48 remains for the original caller.
    unsafe fn handout(&self, ctx: usize, mut done: impl FnMut(u64) -> bool) -> usize {
        let mut first = 0;
        let mut p = unsafe { get(self.head + 8) };
        for index in 0..self.count {
            if p == self.head {
                return 0;
            }
            let token = unsafe { get(p + 0x18) } as u64;
            if token != IN_USE && (token == FRESH || done(token)) {
                if first == 0 {
                    first = p;
                }
                if index >= 2 {
                    // The same original lock protects all list and node
                    // mutations. No extra reference or fence transition.
                    unsafe {
                        put(first + 0x40, ctx);
                        let prev = get(first);
                        let next = get(first + 8);
                        put(prev + 8, next);
                        put(next, prev);
                        put(first, 0);
                        put(first + 8, 0);
                        let generation = (first + 0x24) as *mut u32;
                        generation.write_unaligned(generation.read_unaligned().wrapping_add(1));
                        put(first + 0x50, 0);
                        put(first + 0x30, 0);
                        put(first + 0x38, 0);
                    }
                    return first;
                }
            }
            p = unsafe { get(p + 8) };
        }
        0
    }
}

type Lock = unsafe extern "win64" fn(usize);
type Done = unsafe extern "win64" fn(u64) -> u8;
type Original = unsafe extern "win64" fn(usize) -> usize;
struct Locked {
    addr: usize,
    unlock: Lock,
}
impl Drop for Locked {
    fn drop(&mut self) {
        unsafe { (self.unlock)(self.addr) }
    }
}

extern "win64" fn replace(ctx: usize) -> usize {
    let base = BASE.load(Relaxed);
    unsafe {
        let original: Original = std::mem::transmute(SITE.original());
        if ctx == 0 {
            FALLBACK.fetch_add(1, Relaxed);
            return original(ctx);
        }
        let lock: Lock = std::mem::transmute(base + TAKE_LOCK);
        let unlock: Lock = std::mem::transmute(base + DROP_LOCK);
        let done: Done = std::mem::transmute(base + FENCE_DONE);
        lock(base + LOCK);
        let guard = Locked {
            addr: base + LOCK,
            unlock,
        };
        // The original initializer sets this table pointer and u32 count.
        let table = get(base + TABLE);
        let count = ((base + COUNT) as *const u32).read_unaligned() as usize;
        let ring = Ring::new(base + HEAD, table, count);
        if let Some(ring) = ring.filter(|r| r.validate()) {
            let node = ring.handout(ctx, |token| done(token) != 0);
            drop(guard);
            if node == 0 {
                NO_NODE.fetch_add(1, Relaxed);
            } else {
                SELECTED.fetch_add(1, Relaxed);
            }
            return node;
        }
        // No polling or node writes yet. Release before the original call;
        // it acquires the same lock itself.
        drop(guard);
        FALLBACK.fetch_add(1, Relaxed);
        original(ctx)
    }
}

pub(super) fn install(base: usize, size: usize) {
    if Mode::of(SITE.name) != Mode::On || base == 0 || base.checked_add(size).is_none() {
        return;
    }
    if HEAD + 16 > size
        || !CHECKS.iter().all(|&(rva, len, hash)| {
            rva.checked_add(len).is_some_and(|end| end <= size)
                && super::ring_outer::fingerprint(unsafe {
                    std::slice::from_raw_parts((base + rva) as *const u8, len)
                }) == hash
        })
    {
        eprintln!(
            "VIctory: {} original retained (ring/lock/fence fingerprint mismatch)",
            SITE.name
        );
        return;
    }
    BASE.store(base, Relaxed);
    let _ = shadow::install_replacement(base, size, &SITE, replace as *const () as usize);
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    SITE.stats.installed.load(Relaxed).then(|| {
        format!(
            "selected={} none={} original_fallback={}",
            SELECTED.load(Relaxed),
            NO_NODE.load(Relaxed),
            FALLBACK.load(Relaxed)
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Fixture {
        head: Box<[usize; 2]>,
        nodes: Box<[[usize; 11]]>,
    }
    impl Fixture {
        fn new(tokens: &[u64]) -> Self {
            let mut f = Self {
                head: Box::new([0; 2]),
                nodes: vec![[0; 11]; tokens.len()].into_boxed_slice(),
            };
            let head = f.head.as_mut_ptr() as usize;
            let table = f.nodes.as_mut_ptr() as usize;
            f.head[0] = if tokens.is_empty() {
                head
            } else {
                table + (tokens.len() - 1) * STRIDE
            };
            f.head[1] = if tokens.is_empty() { head } else { table };
            for (i, &token) in tokens.iter().enumerate() {
                f.nodes[i][0] = if i == 0 {
                    head
                } else {
                    table + (i - 1) * STRIDE
                };
                f.nodes[i][1] = if i + 1 == tokens.len() {
                    head
                } else {
                    table + (i + 1) * STRIDE
                };
                f.nodes[i][2] = 0x100000 + i * 0x1000;
                f.nodes[i][3] = token as usize;
                f.nodes[i][4] = 0xFFFFFFFF_00000007;
                f.nodes[i][5] = 0xABAB;
                f.nodes[i][6] = 0xCCCC;
                f.nodes[i][7] = 0xDDDD;
                f.nodes[i][8] = 0xEEEE;
                f.nodes[i][9] = 0x1234;
                f.nodes[i][10] = 0x5678;
            }
            f
        }
        fn ring(&mut self) -> Ring {
            Ring::new(
                self.head.as_mut_ptr() as usize,
                self.nodes.as_mut_ptr() as usize,
                self.nodes.len(),
            )
            .unwrap()
        }
    }
    #[test]
    fn reserve_is_traversal_index_not_eligible_count() {
        let mut f = Fixture::new(&[FRESH, IN_USE, 17, 23]);
        let ring = f.ring();
        let mut polls = vec![];
        assert!(unsafe { ring.validate() });
        let got = unsafe {
            ring.handout(0x4321, |t| {
                polls.push(t);
                t == 17
            })
        };
        assert_eq!(got, ring.table);
        assert_eq!(polls, [17]);
        assert_eq!(&*f.head, &[ring.table + 3 * STRIDE, ring.table + STRIDE]);
        assert_eq!(f.nodes[1][0], ring.head);
        assert_eq!(
            f.nodes[0],
            [
                0,
                0,
                0x100000,
                FRESH as usize,
                7,
                0xABAB,
                0,
                0,
                0x4321,
                0x1234,
                0
            ]
        );
        assert!(unsafe { ring.validate() });
    }
    #[test]
    fn no_later_eligible_node_leaves_earlier_candidate_untouched() {
        let mut f = Fixture::new(&[FRESH, FRESH, IN_USE, 9]);
        let ring = f.ring();
        let before = f.nodes.clone();
        let mut polls = vec![];
        assert_eq!(
            unsafe {
                ring.handout(1, |t| {
                    polls.push(t);
                    false
                })
            },
            0
        );
        assert_eq!(polls, [9]);
        assert_eq!(f.nodes, before);
    }
    #[test]
    fn selects_later_candidate_and_unlinks_middle_node() {
        let mut f = Fixture::new(&[IN_USE, 9, 10, FRESH]);
        let ring = f.ring();
        let mut polls = vec![];
        let got = unsafe {
            ring.handout(3, |t| {
                polls.push(t);
                t == 9
            })
        };
        assert_eq!(got, ring.table + STRIDE);
        assert_eq!(polls, [9, 10]);
        assert_eq!(f.nodes[0][1], ring.table + 2 * STRIDE);
        assert_eq!(f.nodes[2][0], ring.table);
        assert_eq!(f.nodes[1][9], 0x1234);
        assert!(unsafe { ring.validate() });
    }
    #[test]
    fn invalid_links_and_bounds_refused_before_polling() {
        let mut f = Fixture::new(&[FRESH, FRESH, FRESH]);
        let ring = f.ring();
        assert!(unsafe { ring.validate() });
        f.nodes[1][1] = 1;
        assert!(!unsafe { ring.validate() });
        f.nodes[1][1] = ring.table + 2 * STRIDE;
        f.nodes[2][0] = ring.head;
        assert!(!unsafe { ring.validate() });
        assert!(Ring::new(ring.head, usize::MAX - 7, 3).is_none());
        assert!(Ring::new(ring.table, ring.table, 3).is_none());
        assert!(Ring::new(ring.head, ring.table, 0).is_none());
    }
    #[test]
    fn empty_and_two_node_lists_do_not_hand_out() {
        let mut f = Fixture::new(&[FRESH, FRESH]);
        let ring = f.ring();
        assert!(unsafe { ring.validate() });
        assert_eq!(
            unsafe { ring.handout(1, |_| panic!("fresh must not poll")) },
            0
        );
        f.head[0] = ring.head;
        f.head[1] = ring.head;
        assert!(unsafe { ring.validate() });
        assert_eq!(
            unsafe { ring.handout(1, |_| panic!("empty must not poll")) },
            0
        );
    }
    #[test]
    fn entry_trampoline_moves_complete_instructions() {
        let site = &SITE.site;
        let plan =
            super::super::tramp::plan(site, site.site.expected, 0x10000, 0x20000, 0x21000, 0x30000)
                .unwrap();
        assert_eq!(plan.patch.len(), 5);
        assert!(plan.stub.len() >= 19);
    }
}
