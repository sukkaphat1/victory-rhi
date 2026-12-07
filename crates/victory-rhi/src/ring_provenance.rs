//! Observe exact original chain publishers and associate their serials
//! with registered synthetic allocator epochs. The separately gated
//! selector retires exact, quiescent epochs before unlinking a block.
//! No native backing relocation or completion inferred from a serial.
use super::{
    Site,
    shadow::{self, Shadow},
    tramp::{Jump, ShadowSite},
};
use std::collections::BTreeMap;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Mutex, OnceLock, RwLock};
use victory_gpu::list::{AllocatorEpoch, capture_allocator_epoch};

#[path = "ring_lazy.rs"]
mod ring_lazy;
pub(super) use ring_lazy::CachePressureTarget;

const BLOCK_BASE: usize = 0x75DF1B8;
const TABLE: usize = 0x75DF1C0;
const COUNT: usize = 0x75DF1C8;
const SIZE: usize = 0x75DF1CC;
const STRIDE: usize = 0x58;
const RECORD: usize = 0x18;
const MAX_NODES: usize = 65536;
const MAX_RECORDS: usize = 4096;
const ENTRY: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x4c, 0x8b, 0x71,
];
const MOVED: &[&[u8]] = &[&[0x41, 0x56], &[0x56], &[0x57], &[0x53]];
static G: Shadow = Shadow::new(
    "RING_SERIAL_LAZY_G",
    ShadowSite {
        site: Site {
            name: "RING_SERIAL_LAZY_G",
            rva: 0x188430,
            expected: ENTRY,
        },
        insns: MOVED,
        jump: Jump::Near5,
    },
);
static C: Shadow = Shadow::new(
    "RING_SERIAL_LAZY_C",
    ShadowSite {
        site: Site {
            name: "RING_SERIAL_LAZY_C",
            rva: 0x2474A90,
            expected: ENTRY,
        },
        insns: MOVED,
        jump: Jump::Near5,
    },
);
static INIT: Shadow = Shadow::new(
    "RING_SERIAL_INIT",
    ShadowSite {
        site: Site {
            name: "RING_SERIAL_INIT",
            rva: 0x247AC20,
            expected: &[
                0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x44, 0x89, 0xc0, 0x48, 0x89,
            ],
        },
        insns: &[&[0x56], &[0x57], &[0x53], &[0x48, 0x83, 0xec, 0x20]],
        jump: Jump::Near5,
    },
);
static POOL_INIT: Shadow = Shadow::new(
    "RING_SERIAL_POOL_INIT",
    ShadowSite {
        site: Site {
            name: "RING_SERIAL_POOL_INIT",
            rva: 0x161CEF0,
            expected: &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
            ],
        },
        insns: &[&[0x41, 0x57], &[0x41, 0x56], &[0x41, 0x55]],
        jump: Jump::Near5,
    },
);
static POOL_CLEANUP: Shadow = Shadow::new(
    "RING_SERIAL_POOL_CLEANUP",
    ShadowSite {
        site: Site {
            name: "RING_SERIAL_POOL_CLEANUP",
            rva: 0x2472480,
            expected: &[
                0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8b, 0x3d, 0xb2, 0xcd,
            ],
        },
        insns: &[&[0x56], &[0x57], &[0x53], &[0x48, 0x83, 0xec, 0x20]],
        jump: Jump::Near5,
    },
);
static SHUTDOWN: Shadow = Shadow::new(
    "RING_SERIAL_SHUTDOWN",
    ShadowSite {
        site: Site {
            name: "RING_SERIAL_SHUTDOWN",
            rva: 0x248B570,
            expected: &[
                0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec,
            ],
        },
        insns: &[&[0x41, 0x57], &[0x41, 0x56], &[0x41, 0x54]],
        jump: Jump::Near5,
    },
);
static BASE: AtomicUsize = AtomicUsize::new(0);
static CAPTURED: AtomicU64 = AtomicU64::new(0);
static MISSING: AtomicU64 = AtomicU64::new(0);
static PROVEN: AtomicU64 = AtomicU64::new(0);
static UNPROVEN: AtomicU64 = AtomicU64::new(0);
static ACTIVE: AtomicBool = AtomicBool::new(false);
// Nonblocking pool replenishment can run before the original lazy
// publisher and during the original hand-out without replacing either
// publisher. This is separate from strict ownership admission.
static POOL_PROGRESS_ACTIVE: AtomicBool = AtomicBool::new(false);
static PRESSURE_LAZY_CHECKED: AtomicBool = AtomicBool::new(false);
static READY_LAZY_CHECKED: AtomicBool = AtomicBool::new(false);
static ROTATION_LAZY_CHECKED: AtomicBool = AtomicBool::new(false);
// Separate from speculative pressure recovery: this executes only at
// an original selected node's serial-wait call position.
static SELECTED_RETIRE_ACTIVE: AtomicBool = AtomicBool::new(false);
static SELECTED_RETIREMENTS: AtomicU64 = AtomicU64::new(0);
// The original credit wake does not by itself publish an allocator slot.
// The normal empty-pool continuation must be proven before any of the
// strict replacements can alter original node/serial ownership.
const PRESSURE_CONTRACT_COMPLETE: bool = false;
static POOL_QUARANTINED: AtomicBool = AtomicBool::new(false);
static RETIRED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
const SLOT_POOL: usize = 0x75DF220;
const SLOT_HEAD: usize = 0x75DF228;
const SLOT_STRIDE: usize = 0x30;
const SLOT_UNLOCK: usize = 0x4E9B630;
const WAIT_DISABLED: usize = 0x75E7620;

/// Original initialization calls 0x161CEF0 with the distinct
/// graphics/class-zero and compute/class-two arrays. Class one is
/// not created by this checked initializer and is never admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PoolClass {
    Graphics,
    Compute,
}
impl PoolClass {
    pub(super) const ALL: [Self; 2] = [Self::Graphics, Self::Compute];
    fn index(self) -> usize {
        usize::from(self == Self::Compute)
    }
    fn kind(self) -> u32 {
        if self == Self::Graphics { 0 } else { 2 }
    }
    fn pool(self) -> usize {
        SLOT_POOL + self.kind() as usize * 0x10
    }
    fn head(self) -> usize {
        SLOT_HEAD + self.kind() as usize * 0x10
    }
    fn from_call(base: usize, pool: usize, kind: u32) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|class| class.kind() == kind && base.checked_add(class.pool()) == Some(pool))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PoolHead {
    Available,
    Empty,
    Unknown,
}

fn classify_head(head: u64, count: usize) -> PoolHead {
    let index = head as u32 as usize;
    if count == 0 || count > MAX_NODES {
        PoolHead::Unknown
    } else if index < count {
        PoolHead::Available
    } else if index == count {
        // The original initializer uses count, not UINT_MAX, as its
        // terminal index. Never read the nonexistent slot at that index.
        PoolHead::Empty
    } else {
        PoolHead::Unknown
    }
}

pub(super) fn pressure_progress_enabled() -> bool {
    POOL_PROGRESS_ACTIVE.load(Acquire) && !POOL_QUARANTINED.load(Acquire)
}

pub(super) fn bounded_landing_progress_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    pressure_progress_enabled()
        && *ON.get_or_init(|| {
            std::env::var_os("VICTORY_RING_POOL_LANDING_PROGRESS").is_some_and(|v| v == "1")
        })
}

/// Snapshot of the exact live class-zero pool. This does NOT reserve
/// a slot; another original publisher may win the next pop.
pub(super) fn pool_head(class: PoolClass) -> PoolHead {
    let base = BASE.load(Relaxed);
    let Ok(lifetime) = pool_lifetime().try_read() else {
        return PoolHead::Unknown;
    };
    let Some(pool) = (unsafe { live_pool(base, &lifetime, class) }) else {
        return PoolHead::Unknown;
    };
    pool_head_in(base, pool)
}

// Caller retains the live pool lifetime read guard.
fn pool_head_in(base: usize, pool: PoolIdentity) -> PoolHead {
    if POOL_QUARANTINED.load(Acquire) {
        return PoolHead::Unknown;
    }
    let head = unsafe { (&*((base + pool.class.head()) as *const AtomicU64)).load(Acquire) };
    classify_head(head, pool.count)
}

/// Independent slot pressure: a completed allocator may return to the
/// pool even if another serial in the same original chain is still busy.
/// This never implies that the node or its bytes may be reused.
fn replenish_ready<'a, T: 'a>(
    stamps: impl IntoIterator<Item = &'a T>,
    mut head: impl FnMut() -> PoolHead,
    mut ready: impl FnMut(&T) -> bool,
    mut retire: impl FnMut(&T) -> bool,
) -> bool {
    for stamp in stamps {
        match head() {
            PoolHead::Available => return true,
            PoolHead::Unknown => return false,
            PoolHead::Empty => {}
        }
        if ready(stamp) {
            let _ = retire(stamp);
        }
    }
    head() == PoolHead::Available
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PoolIdentity {
    class: PoolClass,
    start: usize,
    count: usize,
    generation: u64,
}

#[derive(Default)]
struct PoolLifetime {
    generation: [u64; 2],
    current: [Option<PoolIdentity>; 2],
}

impl PoolLifetime {
    fn invalidate(&mut self, class: PoolClass) -> u64 {
        let i = class.index();
        self.current[i] = None;
        self.generation[i] = self.generation[i].saturating_add(1);
        self.generation[i]
    }
    fn publish(&mut self, class: PoolClass, generation: u64, start: usize, count: usize) -> bool {
        let i = class.index();
        if self.current[i].is_some()
            || generation != self.generation[i]
            || generation == u64::MAX
            || start < 8
            || start % 8 != 0
            || count == 0
            || count > MAX_NODES
            || count
                .checked_mul(SLOT_STRIDE)
                .and_then(|n| start.checked_add(n))
                .is_none()
        {
            return false;
        }
        let end = start + count * SLOT_STRIDE;
        if self
            .current
            .iter()
            .flatten()
            .any(|p| start < p.start + p.count * SLOT_STRIDE && p.start < end)
        {
            return false;
        }
        self.current[i] = Some(PoolIdentity {
            class,
            start,
            count,
            generation,
        });
        true
    }
}

fn pool_lifetime() -> &'static RwLock<PoolLifetime> {
    static POOL: OnceLock<RwLock<PoolLifetime>> = OnceLock::new();
    POOL.get_or_init(Default::default)
}

/// The original 0x161CEF0 allocates count*0x30+8 and stores its
/// array length at start-8. Only the live, successfully published
/// class-zero allocation may be used by retirement.
unsafe fn live_pool(
    base: usize,
    lifetime: &PoolLifetime,
    class: PoolClass,
) -> Option<PoolIdentity> {
    if POOL_QUARANTINED.load(Acquire) || base == 0 {
        return None;
    }
    let pool = lifetime.current[class.index()]?;
    if unsafe { get(base + class.pool()) } != pool.start
        || unsafe { get32(base + COUNT) } as usize != pool.count
        || unsafe { get(pool.start - 8) } != pool.count
    {
        return None;
    }
    Some(pool)
}

fn pool_contains(pool: PoolIdentity, at: usize) -> bool {
    at.checked_sub(pool.start)
        .is_some_and(|off| off % SLOT_STRIDE == 0 && off / SLOT_STRIDE < pool.count)
}

/// At the genuine job-end context release only, identify the retained
/// allocator and its current serial in the active bump node. This is
/// not evidence of completion. The caller owns the context; take no
/// slot/host lock and release the pool lifetime lease before callbacks.
pub(super) fn retained_slot(class: PoolClass, node: usize, allocator: usize) -> bool {
    use super::tracker_close::read;
    let base = BASE.load(Relaxed);
    let Ok(lifetime) = pool_lifetime().try_read() else { return false; };
    let Some(pool) = (unsafe { live_pool(base, &lifetime, class) }) else { return false; };
    let Some(slot) = (unsafe { Slot::of(pool.start, pool.count, base + class.head(), allocator, class) })
        else { return false; };
    let Some(node) = (unsafe { node_at(base, node) }) else { return false; };
    let Some(head) = read::<usize>(node.at + 0x48).filter(|&at| node.record(at)) else { return false; };
    let Some(record_allocator) = read::<usize>(head + 8) else { return false; };
    let Some(serial) = read::<u32>(head + 0x10) else { return false; };
    let Some(next) = read::<usize>(head) else { return false; };
    record_allocator == allocator && next != head && (next == 0 || node.record(next))
        && read::<usize>(allocator).is_some_and(|com| com != 0)
        && unsafe { slot.current() == serial && slot.completed().wrapping_add(1) == serial }
}

/// At the original job-end open-list close, match the actual recording
/// against the previously captured chain head, pool generation and serial.
/// All observation locks are nonblocking and dropped before Close.
pub(super) fn retained_open_slot(class: PoolClass, l: usize, at: usize, allocator: usize) -> bool {
    let base = BASE.load(Relaxed);
    let Ok(lifetime) = pool_lifetime().try_read() else { return false; };
    let Some(captured) = (unsafe { sample_locked(&lifetime, l, allocator) }) else { return false; };
    if captured.pool.class != class { return false; }
    let Some(node) = (unsafe { node_at(base, at) }) else { return false; };
    let Some(head) = super::tracker_close::read::<usize>(at + 0x48) else { return false; };
    let Some(link) = (unsafe { read_link(node, head) }) else { return false; };
    let Some(slot) = (unsafe { Slot::of(captured.pool.start, captured.pool.count,
        base + class.head(), allocator, class) }) else { return false; };
    if link.allocator != allocator || link.serial != captured.serial
        || unsafe { slot.current() != captured.serial || slot.completed().wrapping_add(1) != captured.serial }
    { return false; }
    let Ok(ledger) = ledger().try_lock() else { return false; };
    let backing=node_publication(node);
    ledger.0.get(&at).is_some_and(|chain| chain.node == node && chain.complete
        && chain.revision!=0 && backing.is_some() && chain.backing==backing
        && chain.links.first().is_some_and(|stamp| stamp.link == link
            && stamp.com == captured.com && stamp.pool == captured.pool
            && stamp.epoch.same_epoch(&captured.epoch)))
}

unsafe fn live_pool_for(base: usize, lifetime: &PoolLifetime, at: usize) -> Option<PoolIdentity> {
    PoolClass::ALL
        .into_iter()
        .filter_map(|class| unsafe { live_pool(base, lifetime, class) })
        .find(|&pool| pool_contains(pool, at))
}

pub(super) fn active() -> bool {
    ACTIVE.load(Acquire)
}

pub(super) fn cache_pressure_for_resolver(base:usize)->Option<CachePressureTarget> {
    if BASE.load(Relaxed)!=base || !READY_LAZY_CHECKED.load(Acquire)
        || !bounded_landing_progress_enabled() {return None;}
    ring_lazy::cache_pressure_for_resolver(base)
}

fn strict_admission(checked: impl FnOnce() -> bool) -> bool {
    PRESSURE_CONTRACT_COMPLETE && checked()
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RING_SERIAL_PROVENANCE").is_some_and(|v| v == "1"))
}

unsafe fn get(at: usize) -> usize {
    unsafe { (at as *const usize).read_unaligned() }
}
unsafe fn get32(at: usize) -> u32 {
    unsafe { (at as *const u32).read_unaligned() }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Node {
    at: usize,
    generation: u32,
    start: usize,
    size: usize,
}
impl Node {
    fn record(self, at: usize) -> bool {
        at >= self.start
            && at % 8 == 0
            && at
                .checked_add(RECORD)
                .zip(self.start.checked_add(self.size))
                .is_some_and(|(end, limit)| end <= limit)
    }
}

/// Only read a node in the title's original table whose CPU address is
/// the corresponding exact block in the original allocation.
unsafe fn node_at(base: usize, at: usize) -> Option<Node> {
    if base == 0 {
        return None;
    }
    let table = unsafe { get(base + TABLE) };
    let count = unsafe { get32(base + COUNT) } as usize;
    let size = unsafe { get32(base + SIZE) } as usize;
    let block_base = unsafe { get(base + BLOCK_BASE) };
    let offset = at.checked_sub(table)?;
    if table == 0
        || block_base == 0
        || size < RECORD
        || offset % STRIDE != 0
        || offset / STRIDE >= count
        || at.checked_add(STRIDE).is_none()
    {
        return None;
    }
    let start = block_base.checked_add((offset / STRIDE).checked_mul(size)?)?;
    start.checked_add(size)?;
    if unsafe { get(at + 0x10) } != start {
        return None;
    }
    Some(Node {
        at,
        generation: unsafe { get32(at + 0x24) },
        start,
        size,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Link {
    at: usize,
    next: usize,
    allocator: usize,
    serial: u32,
}

/// A free node's native serial consumer waits on each record
/// independently. Missing provenance for a sibling is not evidence
/// against a different exact slot. Audit the ENTIRE actual chain before
/// allowing any individual record to enter the existing retirement
/// transaction. Every captured record must occur in publication order
/// with its exact original bytes. Unknown records may not alias a
/// candidate allocator, even if their serial appears old.
fn partial_pool_records<T>(
    node: Node,
    mut head: usize,
    known: &[T],
    stamp_link: impl Fn(&T) -> Link,
    mut read: impl FnMut(usize) -> Option<Link>,
) -> Option<Vec<&T>> {
    let limit = (node.size / RECORD).min(MAX_RECORDS);
    if known.is_empty() || known.len() > limit { return None; }
    let mut actual: Vec<(Link, bool)> = Vec::new();
    let mut matched = 0;
    while head != 0 {
        if actual.len() >= limit || !node.record(head) { return None; }
        let link = read(head)?;
        if link.at != head || link.allocator == 0 || link.next == head
            || (link.next != 0 && !node.record(link.next)) { return None; }
        let exact = known.get(matched).is_some_and(|s| stamp_link(s).at == head);
        if exact {
            if stamp_link(&known[matched]) != link { return None; }
            matched += 1;
        }
        actual.try_reserve(1).ok()?;
        actual.push((link, exact));
        head = link.next;
    }
    if matched != known.len() { return None; }
    // This rejects cycles, repeated addresses and overlapping records
    // without quadratic walking or an infallible allocation.
    actual.sort_unstable_by_key(|(link, _)| link.at);
    if actual.windows(2).any(|w| w[0].0.at + RECORD > w[1].0.at) { return None; }
    actual.sort_unstable_by_key(|(link, exact)| (link.allocator, *exact));
    let mut admitted = Vec::new();
    admitted.try_reserve_exact(known.len()).ok()?;
    for stamp in known {
        let allocator = stamp_link(stamp).allocator;
        let first = actual.partition_point(|(link, _)| link.allocator < allocator);
        // Unknown occurrences sort first; refuse this allocator if any
        // of its actual records lack exact provenance.
        if actual.get(first).is_some_and(|(link, exact)| link.allocator == allocator && *exact) {
            admitted.push(stamp);
        }
    }
    Some(admitted)
}

unsafe fn read_link(node: Node, at: usize) -> Option<Link> {
    if !node.record(at) {
        return None;
    }
    let link = Link {
        at,
        next: unsafe { get(at) },
        allocator: unsafe { get(at + 8) },
        serial: unsafe { get32(at + 0x10) },
    };
    if link.allocator == 0 || link.next == at || (link.next != 0 && !node.record(link.next)) {
        return None;
    }
    Some(link)
}

#[derive(Clone)]
struct Stamp {
    link: Link,
    com: usize,
    epoch: AllocatorEpoch,
    pool: PoolIdentity,
}
struct Chain {
    node: Node,
    links: Vec<Stamp>, // head first
    complete: bool,
    revision:u64,
    // None means that the publisher lacked an admitted backing;
    // Some(None) is the ordinary, shared-backing-disabled path.
    backing:Option<Option<u64>>,
}

fn node_publication(node:Node)->Option<Option<u64>> {
    super::ring_backing::node_backing_epoch(BASE.load(Relaxed),node.at,node.start,node.size)
}

// Never recycle a ledger publication identity, even across native
// initializer clears or a wrapping original node generation.
fn next_chain_revision()->u64 {
    static NEXT:AtomicU64=AtomicU64::new(1);
    NEXT.fetch_update(Relaxed,Relaxed,|n|n.checked_add(1)).unwrap_or(0)
}

/// The concrete, sole closed recording in an actual pending graphics
/// submission, together with its released node and original serial.
#[derive(Clone)]
pub(super) struct PressureTarget {
    node: Node,
    stamp: Stamp,
    token: u64,
    revision:u64,
    backing:Option<u64>,
    active_fence:Option<usize>,
}

impl PressureTarget {
    pub(super) fn node(&self) -> usize { self.node.at }
    pub(super) fn token(&self) -> u64 { self.token }
    pub(super) fn class(&self) -> PoolClass { self.stamp.pool.class }
    pub(super) fn active_fence(&self) -> Option<usize> { self.active_fence }
}
impl Chain {
    fn append(&mut self, stamp: Stamp) {
        let expected = self.links.first().map_or(0, |old| old.link.at);
        if stamp.link.next != expected || self.links.iter().any(|old| old.link.at == stamp.link.at)
        {
            self.complete = false;
        }
        if self.links.len() >= MAX_RECORDS {
            self.complete = false;
            return;
        }
        self.links.insert(0, stamp);
    }
}
#[derive(Default)]
struct Ledger(BTreeMap<usize, Chain>);
impl Ledger {
    fn publish(&mut self, node: Node, stamp: Option<Stamp>, initial: bool,
        backing:Option<Option<u64>>) {
        let revision=next_chain_revision();
        if initial {
            self.0.remove(&node.at);
        }
        if !self.0.contains_key(&node.at) && self.0.len() >= MAX_NODES {
            return;
        }
        let chain = self.0.entry(node.at).or_insert_with(|| Chain {
            node,
            links: Vec::new(),
            complete: initial && backing.is_some(),
            revision,
            backing,
        });
        if chain.node != node || chain.backing!=backing {
            *chain = Chain {
                node,
                links: Vec::new(),
                complete: false,
                revision,
                backing,
            };
        }
        match stamp {
            Some(stamp) => chain.append(stamp),
            None => chain.complete = false,
        }
        chain.revision=revision;
    }

    fn empty(&mut self, node: Node,backing:Option<Option<u64>>) {
        if self.0.contains_key(&node.at) || self.0.len() < MAX_NODES {
            self.0.insert(
                node.at,
                Chain {
                    node,
                    links: Vec::new(),
                    complete: backing.is_some(),
                    revision:next_chain_revision(),
                    backing,
                },
            );
        }
    }

    // The caller supplies a snapshot of the *actual* live chain under the
    // original ring lock. No current-epoch or unknown publisher may pass.
    fn retired(
        &self,
        node: Node,
        actual: &[Link],
        pool_live: impl Fn(PoolIdentity) -> bool,
    ) -> bool {
        let Some(chain) = self.0.get(&node.at) else {
            return false;
        };
        chain.node == node
            && chain.complete
            && !actual.is_empty()
            && actual.len() == chain.links.len()
            && actual.iter().zip(&chain.links).all(|(actual, stamp)| {
                *actual == stamp.link
                    && pool_live(stamp.pool)
                    && stamp.com != 0
                    && stamp.epoch.retired()
            })
    }
}
fn ledger() -> &'static Mutex<Ledger> {
    static LEDGER: OnceLock<Mutex<Ledger>> = OnceLock::new();
    LEDGER.get_or_init(Default::default)
}

/// The original caller owns L and its active allocator. Only accept a
/// matching registered synthetic list, not merely the current COM epoch.
pub(super) struct Captured {
    com: usize,
    epoch: AllocatorEpoch,
    pool: PoolIdentity,
    serial: u32,
}
unsafe fn sample(l: usize, allocator: usize) -> Option<Captured> {
    let lifetime = pool_lifetime().try_read().ok()?;
    unsafe { sample_locked(&lifetime, l, allocator) }
}

unsafe fn sample_locked(lifetime: &PoolLifetime, l: usize, allocator: usize) -> Option<Captured> {
    if allocator == 0 || unsafe { get(l + 8) } != allocator {
        return None;
    }
    let base = BASE.load(Relaxed);
    let pool = unsafe { live_pool_for(base, lifetime, allocator) }?;
    let slot = unsafe {
        Slot::of(
            pool.start,
            pool.count,
            base + pool.class.head(),
            allocator,
            pool.class,
        )
    }?;
    let serial = unsafe { slot.current() };
    let com = unsafe { get(allocator) };
    let list = unsafe { get(l + 0x48) };
    let epoch = capture_allocator_epoch(com, list)?;
    if unsafe { get(l + 8) } != allocator
        || unsafe { get(allocator) } != com
        || unsafe { get(l + 0x48) } != list
        || unsafe { slot.current() } != serial
    {
        return None;
    }
    Some(Captured {
        com,
        epoch,
        pool,
        serial,
    })
}

fn publish(node: Node, stamp: Option<Stamp>, initial: bool,backing:Option<Option<u64>>) {
    // Do not re-label a record observed under an earlier publication.
    let backing=backing.filter(|_|node_publication(node)==backing);
    let stamp=stamp.filter(|_|backing.is_some());
    if stamp.is_some() {
        CAPTURED.fetch_add(1, Relaxed);
    } else {
        MISSING.fetch_add(1, Relaxed);
    }
    ledger()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .publish(node, stamp, initial,backing);
}

/// Called by the actual checked block publisher, before its head becomes
/// visible. The serial was sampled around the original serial-reader call.
pub(super) unsafe fn initial(
    l: usize,
    at: usize,
    record: usize,
    allocator: usize,
    serial: u32,
    before: Option<Captured>,
) {
    if !enabled() {
        return;
    }
    let base = BASE.load(Relaxed);
    let Some(node) = (unsafe { node_at(base, at) }) else {
        return;
    };
    let backing=node_publication(node);
    let stamp = (|| {
        let Captured {
            com,
            epoch,
            pool,
            serial: sampled,
        } = before?;
        let link = unsafe { read_link(node, record) }?;
        let again = unsafe { sample(l, allocator) }?;
        if link.next != 0
            || link.allocator != allocator
            || link.serial != serial
            || sampled != serial
            || again.serial != serial
            || com != again.com
            || pool != again.pool
            || !epoch.same_epoch(&again.epoch)
        {
            return None;
        }
        Some(Stamp {
            link,
            com,
            epoch,
            pool,
        })
    })();
    publish(node, stamp, true,backing);
}

pub(super) unsafe fn initial_empty(at: usize) {
    if !enabled() {
        return;
    }
    if let Some(node) = unsafe { node_at(BASE.load(Relaxed), at) } {
        let backing=node_publication(node);
        ledger()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .empty(node,backing);
    }
}

pub(super) unsafe fn before_serial(l: usize, allocator: usize) -> Option<Captured> {
    if !enabled() {
        return None;
    }
    unsafe { sample(l, allocator) }
}

/// Post-original lazy-list publisher observation. The original publishes
/// the head before it fills the allocator/serial fields, so never sample
/// an in-progress chain. Refuse changed state/unknown tail effects.
unsafe fn lazy_after(l: usize) {
    let Ok(lifetime) = pool_lifetime().try_read() else {
        return;
    };
    let _ = unsafe { lazy_after_locked(l, &lifetime, None) };
}
unsafe fn lazy_after_locked(l: usize, lifetime: &PoolLifetime, expected: Option<&AllocatorEpoch>) -> bool {
    let base = BASE.load(Relaxed);
    let allocator = unsafe { get(l + 8) };
    let at = unsafe { get(l + 0x10) };
    let Some(node) = (unsafe { node_at(base, at) }) else {
        return false;
    };
    let backing=node_publication(node);
    let stamp = (|| {
        let head = unsafe { get(at + 0x48) };
        let link = unsafe { read_link(node, head) }?;
        if link.allocator != allocator {
            return None;
        }
        let Captured {
            com,
            epoch,
            pool,
            serial,
        } = unsafe { sample_locked(lifetime, l, allocator) }?;
        let again = unsafe { sample_locked(lifetime, l, allocator) }?;
        if serial != link.serial
            || again.serial != serial
            || com != again.com
            || pool != again.pool
            || !epoch.same_epoch(&again.epoch)
            || expected.is_some_and(|expected| !expected.same_epoch(&epoch))
            || unsafe { get(l + 0x10) } != at
            || unsafe { get(at + 0x48) } != head
            || unsafe { node_at(base, at) } != Some(node)
            || unsafe { read_link(node, head) } != Some(link)
        {
            return None;
        }
        Some(Stamp {
            link,
            com,
            epoch,
            pool,
        })
    })();
    if expected.is_none() {
        let captured = stamp.is_some() && backing.is_some() && node_publication(node)==backing;
        publish(node, stamp, false,backing);
        return captured;
    }
    // Strict producer still owns its logical reservation. Do not block
    // on a ledger potentially used by a caller holding other title locks.
    let Ok(mut ledger) = ledger().try_lock() else { return false; };
    if stamp.is_none() || backing.is_none() || node_publication(node)!=backing { return false; }
    ledger.publish(node, stamp, false,backing);
    let complete = ledger.0.get(&node.at).is_some_and(|chain| chain.node == node && chain.complete);
    if complete { CAPTURED.fetch_add(1, Relaxed); }
    complete
}

type Original = unsafe extern "win64" fn(usize) -> usize;

// A successful scan may make a slot available, but only the original
// publisher's pop transfers it. Always enter the original exactly once,
// including if another publisher wins the slot or nothing can retire.
fn original_with_pool_progress<T>(
    new_record: bool,
    progress_enabled: bool,
    head: impl FnOnce() -> PoolHead,
    replenish: impl FnOnce(),
    original: impl FnOnce() -> T,
) -> T {
    if new_record && progress_enabled && head() == PoolHead::Empty {
        replenish();
    }
    original()
}

unsafe fn lazy(site: &Shadow, l: usize) -> usize {
    let original: Original = unsafe { std::mem::transmute(site.original()) };
    let new_record = l != 0 && l.checked_add(0x50).is_some() && unsafe { get(l + 8) } == 0;
    // The opt-in backing proof is an extra prerequisite for checked
    // lazy rotation and recovery, never an original-path replacement.
    if new_record && !super::ring_backing::ready(BASE.load(Relaxed),l,std::ptr::eq(site,&C)) {
        let result=unsafe {original(l)};
        unsafe {lazy_after(l)};
        return result;
    }
    if active() && new_record {
        return unsafe { ring_lazy::create(l, std::ptr::eq(site, &C)) };
    }
    let class = if std::ptr::eq(site, &C) {
        PoolClass::Compute
    } else {
        PoolClass::Graphics
    };
    if new_record && READY_LAZY_CHECKED.load(Acquire) && bounded_landing_progress_enabled() {
        ring_lazy::recover_embedded_cache(l,class);
    }
    let mut assisted=false;
    if new_record && class == PoolClass::Graphics
        && PRESSURE_LAZY_CHECKED.load(Acquire) && READY_LAZY_CHECKED.load(Acquire)
        && bounded_landing_progress_enabled() {
        if let Some(target) = super::tracker_dispatch::pressure_target() {
            if let Some(value) = unsafe { ring_lazy::try_pressure_create(l, original, &target,&mut assisted) } {
                return value;
            }
        }
    }
    if new_record && READY_LAZY_CHECKED.load(Acquire) && bounded_landing_progress_enabled() {
        if let Some(value)=unsafe { ring_lazy::try_ready_create(l,class,original,&mut assisted) } {
            return value;
        }
        if ROTATION_LAZY_CHECKED.load(Acquire) {
            if let Some(value)=unsafe {ring_lazy::try_rotate_create(l,class,original,&mut assisted)} {
                return value;
            }
        }
    }
    let result = original_with_pool_progress(
        new_record,
        !assisted && pressure_progress_enabled(),
        || pool_head(class),
        || {
            // No pool lifetime or provenance ledger guard is held.
            // The original call may perform its own block acquisition.
            super::ring_handout::recover_for_original_lazy(class);
        },
        || unsafe { original(l) },
    );
    if new_record {
        unsafe { lazy_after(l) };
    }
    result
}
extern "win64" fn graphics(l: usize) -> usize {
    unsafe { lazy(&G, l) }
}
extern "win64" fn compute(l: usize) -> usize {
    unsafe { lazy(&C, l) }
}
extern "win64" fn init(cpu: usize, count: u32, size: u32) {
    let original: unsafe extern "win64" fn(usize, u32, u32) =
        unsafe { std::mem::transmute(INIT.original()) };
    let mut scope=super::ring_backing::begin(super::ring_backing::InitKind::Nodes);
    invalidate_pool();
    // The original initializer owns the ring teardown/setup contract.
    // Do not retain provenance from the previous ring allocation.
    ledger().lock().unwrap_or_else(|e| e.into_inner()).0.clear();
    POOL_QUARANTINED.store(false, Release);
    unsafe { original(cpu, count, size) };
    scope.finish_nodes(BASE.load(Relaxed),cpu,count,size);
}

extern "win64" fn pool_init(pool: usize, device: usize, kind: u32) -> u8 {
    let original: unsafe extern "win64" fn(usize, usize, u32) -> u8 =
        unsafe { std::mem::transmute(POOL_INIT.original()) };
    let base = BASE.load(Relaxed);
    let Some(class) = PoolClass::from_call(base, pool, kind) else {
        return unsafe { original(pool, device, kind) };
    };
    let generation = pool_lifetime()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .invalidate(class);
    let result = unsafe { original(pool, device, kind) };
    if result != 0 {
        let mut lifetime = pool_lifetime().write().unwrap_or_else(|e| e.into_inner());
        if lifetime.generation[class.index()] == generation {
            let start = unsafe { get(pool) };
            let count = unsafe { get32(base + COUNT) } as usize;
            if start >= 8
                && start % 8 == 0
                && count > 0
                && count <= MAX_NODES
                && unsafe { get(start - 8) } == count
                && lifetime.publish(class, generation, start, count)
            {
                // Do not clear a different class's quarantine.
            }
        }
    }
    result
}

fn invalidate_pool() {
    // Wait only for finite CPU readers of this array, never GPU/queue
    // completion. Clear before invoking the original deallocator.
    let mut lifetime = pool_lifetime().write().unwrap_or_else(|e| e.into_inner());
    for class in PoolClass::ALL {
        lifetime.invalidate(class);
    }
}

extern "win64" fn pool_cleanup() -> usize {
    invalidate_pool();
    let original: unsafe extern "win64" fn() -> usize =
        unsafe { std::mem::transmute(POOL_CLEANUP.original()) };
    unsafe { original() }
}
extern "win64" fn shutdown() -> usize {
    let _scope=super::ring_backing::begin(super::ring_backing::InitKind::Shutdown);
    invalidate_pool();
    let original: unsafe extern "win64" fn() -> usize =
        unsafe { std::mem::transmute(SHUTDOWN.original()) };
    unsafe { original() }
}

pub(super) fn backing_lifecycle_installed()->bool {
    INIT.stats.installed.load(Relaxed) && SHUTDOWN.stats.installed.load(Relaxed)
}

pub(super) fn install(base: usize, size: usize) {
    if !enabled()
        || base == 0
        || base.checked_add(size).is_none()
        || PoolClass::Compute.head() + 8 > size
    {
        return;
    }
    BASE.store(base, Relaxed);
    for (site, hash, wrapper) in [
        (&G, 0x81d513ea11d61330, graphics as *const () as usize),
        (&C, 0x441ca84bdcab6447, compute as *const () as usize),
    ] {
        let rva = site.site.site.rva;
        if rva + 0x14d <= size
            && super::ring_outer::fingerprint(unsafe {
                std::slice::from_raw_parts((base + rva) as *const u8, 0x14d)
            }) == hash
        {
            let _ = shadow::install(base, size, site, wrapper);
        }
    }
    let check = |rva: usize, n: usize, hash: u64| {
        rva.checked_add(n).is_some_and(|e| e <= size)
            && super::ring_outer::fingerprint(unsafe {
                std::slice::from_raw_parts((base + rva) as *const u8, n)
            }) == hash
    };
    if check(0x247AC20, 0xE8, 0x9cce64763978c1e5) {
        let _ = shadow::install(base, size, &INIT, init as *const () as usize);
    }
    if [
        (0x161CEF0, 0x16D, 0xae8f77af5e25de7d),
        (0x161D060, 0x20, 0x09150309d95927a5),
        (0x161D080, 0x52, 0xde161c6acec71b32),
        (0x2472480, 0xC2, 0x319035bab867b05a),
        (0x248B570, 0x8D6, 0xd6f0abefeb8bed61),
    ]
    .into_iter()
    .all(|(r, n, h)| check(r, n, h))
    {
        let _ = shadow::install(base, size, &POOL_INIT, pool_init as *const () as usize);
        let _ = shadow::install(
            base,
            size,
            &POOL_CLEANUP,
            pool_cleanup as *const () as usize,
        );
        let _ = shadow::install(base, size, &SHUTDOWN, shutdown as *const () as usize);
    }
    // Replenishment needs all original publishers, pool lifetime hooks,
    // checked selection, serial and unlock contracts. It does not need
    // the strict lazy CAS replacement: the original still owns the pop.
    let retirement_checked = || {
        victory_gpu::list::allocator_completion_enabled()
            && G.stats.installed.load(Relaxed)
            && C.stats.installed.load(Relaxed)
            && INIT.stats.installed.load(Relaxed)
            && POOL_INIT.stats.installed.load(Relaxed)
            && POOL_CLEANUP.stats.installed.load(Relaxed)
            && SHUTDOWN.stats.installed.load(Relaxed)
            && super::ring_block::installed_both()
            && super::ring_handout::installed()
            && WAIT_DISABLED < size
            && [
                (0x4E9B530, 0xE4, 0x3bd6ef12ea571a59),
                (SLOT_UNLOCK, 0xB, 0x25c748940aad666f),
                (0x5C330, 0x5E, 0x1240f0c3784d5bd1),
            ]
            .into_iter()
            .all(|(r, n, h)| check(r, n, h))
    };
    let progress_requested =
        std::env::var_os("VICTORY_RING_POOL_PROGRESS").is_some_and(|v| v == "1");
    let progress = progress_requested && retirement_checked();
    POOL_PROGRESS_ACTIVE.store(progress, Release);
    PRESSURE_LAZY_CHECKED.store(progress && ring_lazy::pressure_checked(base, size), Release);
    READY_LAZY_CHECKED.store(progress && ring_lazy::ready_checked(base,size),Release);
    ROTATION_LAZY_CHECKED.store(progress && ring_lazy::rotation_checked(base,size),Release);
    if progress_requested && !progress {
        eprintln!("VIctory: original allocator pool progress refused (missing checked retirement dependencies)");
    }
    let selected_requested =
        std::env::var_os("VICTORY_RING_SELECTED_RETIRE").is_some_and(|v| v == "1");
    let selected = selected_requested && retirement_checked();
    SELECTED_RETIRE_ACTIVE.store(selected, Release);
    if selected_requested && !selected {
        eprintln!("VIctory: selected-node retirement refused (missing checked dependencies)");
    }
    if std::env::var_os("VICTORY_RING_SERIAL_RETIRE").is_some_and(|v| v == "1") {
        let ok = strict_admission(|| retirement_checked()
            && std::env::var_os("VICTORY_RING_POOL_ACQUIRE").is_some_and(|v| v == "1")
            && ring_lazy::checked(base, size));
        ACTIVE.store(ok, Release);
        if !ok {
            if !PRESSURE_CONTRACT_COMPLETE {
                eprintln!("VIctory: exact ring retirement disabled (original empty-pool progress contract incomplete)");
            } else {
                eprintln!("VIctory: exact ring retirement refused (missing checked publishers, selector or allocator tracking)");
            }
        }
    }
}

fn serial_passed(completed: u32, wanted: u32) -> bool {
    (wanted.wrapping_sub(completed) as i32) <= 0
}

#[derive(Clone, Copy)]
struct Slot {
    at: usize,
    index: u32,
    head: usize,
    count: u32,
}
impl Slot {
    unsafe fn of(
        pool: usize,
        count: usize,
        head: usize,
        at: usize,
        class: PoolClass,
    ) -> Option<Self> {
        let off = at.checked_sub(pool)?;
        at.checked_add(SLOT_STRIDE)?;
        if pool == 0
            || at == 0
            || at % 8 != 0
            || head == 0
            || head % 8 != 0
            || off % SLOT_STRIDE != 0
            || count == 0
            || count > MAX_NODES
            || pool.checked_add(count.checked_mul(SLOT_STRIDE)?).is_none()
            || off / SLOT_STRIDE >= count
        {
            return None;
        }
        let index = u32::try_from(off / SLOT_STRIDE).ok()?;
        if index == u32::MAX || unsafe { get32(at + 0x28) } != class.kind() {
            return None;
        }
        Some(Self {
            at,
            index,
            head,
            count: count as u32,
        })
    }
    unsafe fn current(self) -> u32 {
        unsafe { (&*((self.at + 8) as *const AtomicU32)).load(Acquire) }
    }
    unsafe fn completed(self) -> u32 {
        unsafe { (&*((self.at + 0xc) as *const AtomicU32)).load(Acquire) }
    }
    /// The original fast lock path adds one at slot+0x18. CAS only zero
    /// to one, never joining a contended lock or waiting on a queue.
    unsafe fn try_lock(self) -> bool {
        unsafe {
            (&*((self.at + 0x18) as *const AtomicU32))
                .compare_exchange(0, 1, AcqRel, Acquire)
                .is_ok()
        }
    }
    fn valid_head(self, head: u64) -> bool {
        // The original initializer links the last slot to count, its
        // one-past-end sentinel. A head already naming this slot is not
        // a new retirement.
        let index = head as u32;
        index <= self.count && index != self.index
    }
    /// Exact original successful retirement publication. The caller has
    /// already performed a genuine exact synthetic allocator Reset and
    /// owns the original slot lock. If the head becomes invalid, revoke
    /// guarded selection rather than attempting to undo the host reset.
    unsafe fn publish(self, serial: u32) -> bool {
        unsafe {
            let head = &*(self.head as *const AtomicU64);
            let mut old = head.load(Acquire);
            if !self.valid_head(old) {
                return false;
            }
            (&*((self.at + 0xc) as *const AtomicU32)).store(serial, Release);
            (&*((self.at + 8) as *const AtomicU32)).store(serial.wrapping_add(1), Release);
            let next = &*((self.at + 0x2c) as *const AtomicU32);
            loop {
                if !self.valid_head(old) {
                    return false;
                }
                next.store(old as u32, Relaxed);
                let new = (old & 0xffffffff00000000) | u64::from(self.index);
                match head.compare_exchange_weak(old, new, AcqRel, Acquire) {
                    Ok(_) => return true,
                    Err(actual) => old = actual,
                }
            }
        }
    }
}
type Unlock = unsafe extern "win64" fn(usize);
struct SlotLock {
    slot: Slot,
    unlock: Unlock,
}
impl Drop for SlotLock {
    fn drop(&mut self) {
        unsafe { (self.unlock)(self.slot.at + 0x10) }
    }
}

// No original title serial is advanced merely because it claims to have
// completed. Every record must match its exact publisher, owner and epoch.
unsafe fn slot_for(base: usize, lifetime: &PoolLifetime, stamp: &Stamp) -> Option<Slot> {
    let pool = unsafe { live_pool(base, lifetime, stamp.pool.class) }?;
    if pool != stamp.pool {
        return None;
    }
    unsafe {
        Slot::of(
            pool.start,
            pool.count,
            base + pool.class.head(),
            stamp.link.allocator,
            pool.class,
        )
    }
}
unsafe fn ready(base: usize, lifetime: &PoolLifetime, stamp: &Stamp) -> bool {
    let Some(slot) = (unsafe { slot_for(base, lifetime, stamp) }) else {
        return false;
    };
    if serial_passed(unsafe { slot.completed() }, stamp.link.serial) {
        return stamp.epoch.retired();
    }
    (unsafe { get(slot.at) }) == stamp.com
        && (unsafe { slot.current() }) == stamp.link.serial
        && (unsafe { slot.completed() }).wrapping_add(1) == stamp.link.serial
        && stamp.epoch.ready_to_retire(stamp.com)
}
unsafe fn retire(base: usize, lifetime: &PoolLifetime, node:Node, backing:Option<u64>, stamp: &Stamp) -> bool {
    match unsafe { retire_outcome(base, lifetime, node,backing,stamp) } {
        Retirement::Done=>true,
        Retirement::Refused=>false,
        Retirement::LostPublication=>{
            // All callers can subsequently enter the original wait,
            // selection or lazy publisher. After an actual epoch reset
            // failed to publish its native slot, that is not safe.
            eprintln!("VIctory: ring retirement lost native publication; refusing original replay");
            std::process::abort();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Retirement { Refused, Done, LostPublication }

unsafe fn retire_outcome(base: usize, lifetime: &PoolLifetime, node:Node,backing:Option<u64>,stamp: &Stamp) -> Retirement {
    let Some(slot) = (unsafe { slot_for(base, lifetime, stamp) }) else {
        return Retirement::Refused;
    };
    if serial_passed(unsafe { slot.completed() }, stamp.link.serial) {
        return if stamp.epoch.retired() { Retirement::Done } else { Retirement::Refused };
    }
    let unlock: Unlock = unsafe { std::mem::transmute(base + SLOT_UNLOCK) };
    let mut attempted = false;
    let done = unsafe {
        retire_slot_transaction(
            slot,
            stamp.link.serial,
            unlock,
            || stamp.epoch.retired(),
            |publish| (get(slot.at) == stamp.com) && super::ring_backing::with_node_epoch(
                base,node.at,node.start,node.size,backing,||stamp.epoch.try_retire_with(stamp.com, || {
                // Host epoch changed before this callback. A refused
                // publication is no longer a pre-mutation refusal.
                attempted = true;
                publish()
            })),
        )
    };
    if done { Retirement::Done } else if attempted { Retirement::LostPublication } else { Retirement::Refused }
}

/// The exact checked slot operation, shared by production and CPU
/// fixtures. A refused host reset cannot advance either serial or head.
unsafe fn retire_slot(
    slot: Slot,
    serial: u32,
    unlock: Unlock,
    already: impl Fn() -> bool,
    reset: impl FnOnce() -> bool,
) -> bool {
    unsafe { retire_slot_transaction(slot, serial, unlock, already, |publish| reset() && publish()) }
}

unsafe fn retire_slot_transaction(
    slot: Slot,
    serial: u32,
    unlock: Unlock,
    already: impl Fn() -> bool,
    reset_publish: impl FnOnce(&mut dyn FnMut() -> bool) -> bool,
) -> bool {
    if !unsafe { slot.try_lock() } {
        return false;
    }
    let _guard = SlotLock { slot, unlock };
    if serial_passed(unsafe { slot.completed() }, serial) {
        return already();
    }
    let head = unsafe { (&*(slot.head as *const AtomicU64)).load(Acquire) };
    if unsafe { slot.current() } != serial
        || unsafe { slot.completed() }.wrapping_add(1) != serial
        || !slot.valid_head(head) {
        return false;
    }
    let mut attempted = false;
    let mut published = false;
    let ok = reset_publish(&mut || {
        if attempted { return false; }
        attempted = true;
        published = unsafe { slot.publish(serial) };
        published
    });
    if attempted && !published {
        POOL_QUARANTINED.store(true, Release);
    }
    if !ok || !published { return false; }
    RETIRED.fetch_add(1, Relaxed);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn b197_chain_republication_invalidates_identical_node_and_head_receipt() {
        let previous=Node {at:0x1000,generation:u32::MAX,start:0x2000,size:0x1000};
        let current=Node {generation:0,..previous};
        let mut ledger=Ledger::default();
        ledger.empty(previous,Some(Some(8)));
        let revision=ledger.0[&previous.at].revision;
        let pools=[PoolIdentity {class:PoolClass::Graphics,start:0x4000,count:2,generation:3},
            PoolIdentity {class:PoolClass::Compute,start:0x5000,count:2,generation:4}];
        let receipt=SelectedReceipt {ctx:7,previous,current,token:19,head:0x2000,
            revision,pools,backing:None};
        assert!(receipt.matches(7,previous,current,19,0x2000,revision,pools));
        assert!(!receipt.matches(7,previous,current,20,0x2000,revision,pools));
        assert!(!receipt.matches(7,previous,current,19,0x2018,revision,pools));
        assert!(!receipt.matches(8,previous,current,19,0x2000,revision,pools));
        let changed=[PoolIdentity {generation:5,..pools[0]},pools[1]];
        assert!(!receipt.matches(7,previous,current,19,0x2000,revision,changed));
        ledger.empty(previous,Some(Some(8)));
        assert_ne!(ledger.0[&previous.at].revision,revision);
        assert!(!receipt.matches(7,previous,current,19,0x2000,ledger.0[&previous.at].revision,pools));
        ledger.publish(previous,None,false,Some(Some(9)));
        assert_eq!(ledger.0[&previous.at].backing,Some(Some(9)));
        assert!(!ledger.0[&previous.at].complete);
        ledger.0.clear();
        ledger.empty(previous,None);
        assert!(!ledger.0[&previous.at].complete);
        ledger.empty(previous,Some(None));
        assert!(ledger.0[&previous.at].complete);
        assert_ne!(ledger.0[&previous.at].revision,revision);
    }

    #[test]
    fn b197_scoped_selector_receipt_cannot_leak_or_follow_original_fallback() {
        let previous=Node {at:0x1000,generation:1,start:0x2000,size:0x1000};
        let current=Node {generation:2,..previous};
        let receipt=SelectedReceipt {ctx:7,previous,current,token:19,head:0x2000,
            revision:1,pools:[PoolIdentity {class:PoolClass::Graphics,start:0x4000,count:2,generation:3},
            PoolIdentity {class:PoolClass::Compute,start:0x5000,count:2,generation:4}],backing:None};
        let node=current.at;
        // The normal original selection is still returned if no checked
        // receipt is captured at its own exact handout boundary.
        assert_eq!(select_scoped(7,Some(None),||node),(node,None));
        assert_eq!(select_scoped(7,Some(None),|| {
            record_selection(7,|b| {assert!(b.is_none());Some(receipt)});
            node
        }),(node,Some(receipt)));
        assert_eq!(select_scoped(7,Some(None),|| {
            record_selection(7,|_|Some(receipt));
            record_selection(7,|_|panic!("duplicate selection must refuse"));
            node
        }),(node,None));
        assert_eq!(select_scoped(7,Some(None),|| {
            record_selection(8,|_|panic!("foreign selection must refuse"));
            node
        }),(node,None));
        assert_eq!(select_scoped(7,None,|| {
            record_selection(7,|_|panic!("unpublished backing must refuse"));
            node
        }),(node,None));
        assert_eq!(select_scoped(7,Some(None),|| {
            record_selection(7,|_|Some(receipt));
            node+0x58
        }),(node+0x58,None));
        assert_eq!(select_scoped(7,Some(None),|| {
            let inner=select_scoped(7,Some(None),|| {
                record_selection(7,|_|Some(receipt));node
            });
            assert_eq!(inner,(node,Some(receipt)));
            node
        }),(node,None));
        record_selection(7,|_|panic!("no enclosing selector"));
        assert!(SELECTING.with(|s|s.get().is_none()));
    }

    #[test]
    fn b194_complete_rotation_chain_requires_every_exact_landing_owner() {
        // Class-zero and class-two serial owners may share a node. The
        // ready/landing predicates are the production complete-chain
        // decision; a missing sibling blocks even a valid first wait.
        let stamps=[(PoolClass::Graphics,1),(PoolClass::Compute,2),(PoolClass::Graphics,3)];
        assert_eq!(complete_chain_landing(&stamps,|s|s.1==1,|s|Some(*s)),Some(Some(stamps[1])));
        assert_eq!(complete_chain_landing(&stamps,|s|s.1==1,|s|
            (s.1==2).then_some(*s)),None);
        assert_eq!(complete_chain_landing(&stamps,|_|true,|_|panic!("already retired")),Some(None::<(PoolClass,u32)>));
        assert_eq!(complete_chain_landing(&stamps,|s|s.1!=1,|_|None::<()>),None);
    }
    #[test]
    fn b158_selected_retirement_requires_exact_handoff_fence_and_chain_record() {
        let old = Node { at: 0x1000, generation: u32::MAX, start: 0x2000, size: 0x1000 };
        let live = Node { generation: 0, ..old };
        let token = (2u64 << 56) | 19;
        assert!(selected_identity(old, live, 7, 7, 0, [0, 0], token));
        assert!(!selected_identity(old, old, 7, 7, 0, [0, 0], token));
        assert!(!selected_identity(old, live, 8, 7, 0, [0, 0], token));
        assert!(!selected_identity(old, live, 7, 7, 1, [0, 0], token));
        assert!(!selected_identity(old, live, 7, 7, 0, [1, 0], token));
        assert!(!selected_identity(old, live, 7, 7, 0, [0, 0], u64::MAX - 1));
        assert!(!selected_identity(old, Node { start: 0x3000, ..live }, 7, 7, 0, [0, 0], token));
        assert!(ordinary_fence_passed(token, 19));
        assert!(!ordinary_fence_passed(token, 18));
        assert!(!ordinary_fence_passed(token, u64::MAX));
        assert!(!ordinary_fence_passed((5u64 << 56) | 19, 19));
        assert!(ordinary_fence_passed((1u64 << 56) - 1, 0));
        let a = Link { at: 0x2018, next: 0x2000, allocator: 0x4000, serial: 11 };
        let b = Link { at: 0x2000, next: 0, allocator: 0x5000, serial: 12 };
        let links = [a, b];
        let lookup = |at| links.iter().copied().find(|s| s.at == at);
        assert_eq!(selected_chain_index(a.at, links.into_iter(), b.at, b.allocator, b.serial, lookup), Some(1));
        assert_eq!(selected_chain_index(a.at, links.into_iter(), b.at, a.allocator, b.serial, lookup), None);
        assert_eq!(selected_chain_index(a.at, links.into_iter(), b.at, b.allocator, 13, lookup), None);
        assert_eq!(selected_chain_index(a.at, [a].into_iter(), a.at, a.allocator, a.serial, lookup), None);
        assert_eq!(selected_chain_index(a.at, links.into_iter(), a.at, a.allocator, a.serial,
            |at| if at == b.at { Some(Link { serial: 13, ..b }) } else { lookup(at) }), None);
    }

    #[test]
    fn b144_original_lazy_returns_exact_slot_before_original_pop() {
        use std::cell::Cell;
        let mut slots = [[0u64; 6]; 2];
        slots[1][1] = (3u64 << 32) | 4;
        let pool = slots.as_mut_ptr() as usize;
        let head = AtomicU64::new(0x1234567800000002);
        let slot = unsafe {
            Slot::of(pool, 2, &head as *const _ as usize, pool + SLOT_STRIDE, PoolClass::Graphics)
        }.unwrap();
        let scans = Cell::new(0);
        let calls = Cell::new(0);
        let resets = Cell::new(0);
        let got = original_with_pool_progress(
            true,
            true,
            || classify_head(head.load(Acquire), 2),
            || {
                scans.set(scans.get() + 1);
                assert!(replenish_ready(
                    &[slot],
                    || classify_head(head.load(Acquire), 2),
                    |_| true,
                    |slot| unsafe { retire_slot(*slot, 4, unlock, || false, || {
                        resets.set(resets.get() + 1);
                        true
                    }) },
                ));
            },
            || {
                calls.set(calls.get() + 1);
                assert_eq!(head.load(Acquire), 0x1234567800000001);
                assert_eq!(unsafe { slot.completed() }, 4);
                assert_eq!(unsafe { slot.current() }, 5);
                // The original old-chain wait checks the signed serial
                // difference before invoking Reset or returning a slot.
                assert!(serial_passed(unsafe { slot.completed() }, 4));
                assert!(unsafe { retire_slot(slot, 4, unlock, || true, || panic!("duplicate reset")) });
                0x1234
            },
        );
        assert_eq!((got, scans.get(), calls.get(), resets.get()), (0x1234, 1, 1, 1));
        assert_eq!(head.load(Acquire), 0x1234567800000001);
        assert_eq!(slots[0], [0; 6]);
    }

    #[test]
    fn b144_original_lazy_never_invents_credit_or_replays_original() {
        use std::cell::Cell;
        for (new_record, enabled, state) in [
            (false, true, PoolHead::Empty),
            (true, false, PoolHead::Empty),
            (true, true, PoolHead::Unknown),
            (true, true, PoolHead::Available),
            (true, true, PoolHead::Empty),
        ] {
            let scans = Cell::new(0);
            let original = Cell::new(0);
            assert_eq!(original_with_pool_progress(
                new_record,
                enabled,
                || state,
                || { scans.set(scans.get() + 1); },
                || { original.set(original.get() + 1); 17 },
            ), 17);
            let attempts = usize::from(new_record && enabled && state == PoolHead::Empty);
            assert_eq!((scans.get(), original.get()), (attempts, 1));
        }
    }

    #[test]
    fn pressure51_all_checked_sites_cannot_admit_incomplete_progress() {
        // Fingerprints, installed hooks and opt-in flags cannot establish
        // a recoverable empty-pool continuation. No strict hook may be
        // armed even if all those prerequisites would succeed.
        assert!(!strict_admission(|| true));
        assert!(!strict_admission(|| panic!("incomplete pressure must refuse before checking hooks")));
    }
    unsafe extern "win64" fn unlock(at: usize) {
        unsafe {
            (&*((at + 8) as *const AtomicU32)).fetch_sub(1, AcqRel);
        }
    }
    #[test]
    fn serial43_pool_generation_and_exact_bounds() {
        let mut life = PoolLifetime::default();
        let class = PoolClass::Graphics;
        let g = life.invalidate(class);
        assert!(!life.publish(class, g, 0, 2));
        assert!(!life.publish(class, g, 0x1000, MAX_NODES + 1));
        assert!(!life.publish(class, g, usize::MAX & !7, 2));
        assert!(life.publish(class, g, 0x1000, 2));
        let old = life.current[class.index()].unwrap();
        assert!(!life.publish(class, g, 0x2000, 2));
        let next = life.invalidate(class);
        assert!(life.current[class.index()].is_none());
        assert!(!life.publish(class, g, 0x1000, 2));
        assert!(life.publish(class, next, 0x1000, 2));
        assert_ne!(life.current[class.index()].unwrap(), old);
        let head = AtomicU64::new(2);
        let h = &head as *const _ as usize;
        let mut slots = [[0u64; 6]; 2];
        slots[1][5] = 2;
        let base = slots.as_mut_ptr() as usize;
        assert!(unsafe { Slot::of(base, 2, h, base, class) }.is_some());
        assert!(unsafe { Slot::of(base, 2, h, base + 0x30, class) }.is_none());
        assert!(unsafe { Slot::of(base, 2, h, base + 0x60, class) }.is_none());
        assert!(unsafe { Slot::of(base, 2, h, base + 8, class) }.is_none());
        assert!(unsafe { Slot::of(base, 2, h, base - 8, class) }.is_none());
    }
    #[test]
    fn pressure44_class_zero_head_uses_real_count_sentinel() {
        let tag = 0x1234567800000000u64;
        assert_eq!(classify_head(tag | 1, 2), PoolHead::Available);
        assert_eq!(classify_head(tag | 2, 2), PoolHead::Empty);
        assert_eq!(classify_head(tag | 3, 2), PoolHead::Unknown);
        assert_eq!(
            classify_head(tag | u64::from(u32::MAX), 2),
            PoolHead::Unknown
        );
        assert_eq!(classify_head(tag, 0), PoolHead::Unknown);
    }

    #[test]
    fn pressure44_completed_slot_returns_while_other_serial_is_busy() {
        use std::cell::Cell;
        let mut slots = [[0u64; 6]; 2];
        slots[1][1] = (3u64 << 32) | 4;
        let pool = slots.as_mut_ptr() as usize;
        let head = AtomicU64::new(0x1234567800000002);
        let slot = unsafe {
            Slot::of(
                pool,
                2,
                &head as *const _ as usize,
                pool + SLOT_STRIDE,
                PoolClass::Graphics,
            )
        }
        .unwrap();
        let reset = Cell::new(0);
        assert!(replenish_ready(
            &[0, 1],
            || classify_head(head.load(Acquire), 2),
            |&i| i == 1,
            |&i| {
                assert_eq!(i, 1);
                unsafe {
                    retire_slot(
                        slot,
                        4,
                        unlock,
                        || false,
                        || {
                            reset.set(reset.get() + 1);
                            true
                        },
                    )
                }
            },
        ));
        assert_eq!(reset.get(), 1);
        assert_eq!(head.load(Acquire), 0x1234567800000001);
        assert_eq!(unsafe { slot.completed() }, 4);
        assert_eq!(unsafe { slot.current() }, 5);
        assert_eq!(slots[0], [0; 6]);
    }

    #[test]
    fn pressure44_unknown_head_never_attempts_reset() {
        assert!(!replenish_ready(
            &[1],
            || PoolHead::Unknown,
            |_| panic!("unknown pool cannot probe"),
            |_| panic!("unknown pool cannot retire"),
        ));
        assert!(!replenish_ready(
            &[1],
            || PoolHead::Empty,
            |_| true,
            |_| false,
        ));
    }
    #[test]
    fn serial43_invalid_head_never_resets_or_publishes() {
        let mut slots = [[0u64; 6]; 2];
        slots[1][1] = (3u64 << 32) | 4;
        let base = slots.as_mut_ptr() as usize;
        let head = AtomicU64::new(3);
        let slot = unsafe {
            Slot::of(
                base,
                2,
                &head as *const _ as usize,
                base + 0x30,
                PoolClass::Graphics,
            )
        }
        .unwrap();
        let before = slots;
        for invalid in [3, 1, u32::MAX as u64] {
            head.store(invalid, Release);
            assert!(!unsafe {
                retire_slot(slot, 4, unlock, || false, || panic!("invalid head reset"))
            });
            assert_eq!(head.load(Acquire), invalid);
            assert_eq!(slots, before);
        }
    }
    #[test]
    fn serial40_failed_reset_preserves_serials_and_pool() {
        let mut slots = [[0u64; 6]; 2];
        slots[1][1] = (3u64 << 32) | 4;
        let pool = slots.as_mut_ptr() as usize;
        let head = AtomicU64::new(0x1200000002);
        let slot = unsafe {
            Slot::of(
                pool,
                2,
                &head as *const _ as usize,
                pool + 0x30,
                PoolClass::Graphics,
            )
        }
        .unwrap();
        let before = slots;
        assert!(!unsafe { retire_slot(slot, 4, unlock, || false, || false) });
        assert_eq!(slots, before);
        assert_eq!(head.load(Acquire), 0x1200000002);
        slots[1][3] = 1;
        assert!(!unsafe { retire_slot(slot, 4, unlock, || false, || panic!("contended")) });
        assert_eq!(slots[1][3], 1);
        assert_eq!(head.load(Acquire), 0x1200000002);
    }
    #[test]
    fn serial40_success_publishes_exact_once_and_wraps() {
        let mut slots = [[0u64; 6]; 2];
        slots[1][1] = (u64::from(u32::MAX - 1) << 32) | u64::from(u32::MAX);
        let pool = slots.as_mut_ptr() as usize;
        let head = AtomicU64::new(0x1234567800000002);
        let slot = unsafe {
            Slot::of(
                pool,
                2,
                &head as *const _ as usize,
                pool + 0x30,
                PoolClass::Graphics,
            )
        }
        .unwrap();
        assert!(unsafe { retire_slot(slot, u32::MAX, unlock, || false, || true) });
        assert_eq!(unsafe { slot.current() }, 0);
        assert_eq!(unsafe { slot.completed() }, u32::MAX);
        assert_eq!(slots[1][3], 0);
        assert_eq!(slots[1][5] >> 32, 2);
        assert_eq!(head.load(Acquire), 0x1234567800000001);
        assert!(unsafe { retire_slot(slot, u32::MAX, unlock, || true, || panic!("reset twice")) });
        assert!(!unsafe {
            retire_slot(slot, u32::MAX, unlock, || false, || panic!("fake credit"))
        });
        assert!(!serial_passed(u32::MAX, 0));
        assert!(serial_passed(0, u32::MAX));
    }
    #[test]
    fn serial40_publisher_trampolines_are_whole_instructions() {
        for site in [&G, &C, &INIT, &POOL_INIT, &POOL_CLEANUP, &SHUTDOWN] {
            let s = &site.site;
            assert_eq!(
                super::super::tramp::plan(s, s.site.expected, 0x10000, 0x20000, 0x21000, 0x30000)
                    .unwrap()
                    .patch
                    .len(),
                5
            );
        }
    }

    #[test]
    fn classes50_distinct_original_pool_calls_and_generations() {
        let g = PoolClass::Graphics;
        let c = PoolClass::Compute;
        assert_eq!((g.pool(), g.head()), (0x75DF220, 0x75DF228));
        assert_eq!((c.pool(), c.head()), (0x75DF240, 0x75DF248));
        assert_eq!(PoolClass::from_call(0x1000, 0x1000 + g.pool(), 0), Some(g));
        assert_eq!(PoolClass::from_call(0x1000, 0x1000 + c.pool(), 2), Some(c));
        assert_eq!(PoolClass::from_call(0x1000, 0x1000 + g.pool(), 2), None);
        assert_eq!(PoolClass::from_call(0x1000, 0x1000 + c.pool(), 0), None);
        assert_eq!(
            PoolClass::from_call(0x1000, 0x1000 + g.pool() + 0x10, 1),
            None
        );
        let mut life = PoolLifetime::default();
        let ge = life.invalidate(g);
        let ce = life.invalidate(c);
        assert!(life.publish(g, ge, 0x1000, 2));
        assert!(!life.publish(c, ce, 0x1030, 2));
        assert!(life.publish(c, ce, 0x2000, 2));
        let g_pool = life.current[g.index()].unwrap();
        let c_pool = life.current[c.index()].unwrap();
        assert!(pool_contains(g_pool, 0x1030));
        assert!(!pool_contains(c_pool, 0x1030));
        assert!(pool_contains(c_pool, 0x2030));
        assert!(!pool_contains(c_pool, 0x2060));
        let next = life.invalidate(c);
        assert_eq!(life.current[g.index()], Some(g_pool));
        assert_eq!(life.current[c.index()], None);
        assert!(!life.publish(c, ce, 0x2000, 2));
        assert!(life.publish(c, next, 0x2000, 2));
        assert_ne!(life.current[c.index()], Some(c_pool));
    }

    #[test]
    fn classes50_retirement_publishes_only_exact_class_head() {
        let mut g = [[0u64; 6]; 2];
        let mut c = [[0u64; 6]; 2];
        c[1][1] = (8u64 << 32) | 9;
        c[1][5] = 2;
        let gp = g.as_mut_ptr() as usize;
        let cp = c.as_mut_ptr() as usize;
        let gh = AtomicU64::new(0x100000002);
        let ch = AtomicU64::new(0x200000002);
        let c_head = &ch as *const _ as usize;
        let g_head = &gh as *const _ as usize;
        assert!(unsafe { Slot::of(cp, 2, c_head, cp + 0x30, PoolClass::Graphics) }.is_none());
        assert!(unsafe { Slot::of(gp, 2, g_head, gp, PoolClass::Compute) }.is_none());
        let slot = unsafe { Slot::of(cp, 2, c_head, cp + 0x30, PoolClass::Compute) }.unwrap();
        assert!(unsafe { retire_slot(slot, 9, unlock, || false, || true) });
        assert_eq!(gh.load(Acquire), 0x100000002);
        assert_eq!(ch.load(Acquire), 0x200000001);
        assert_eq!(unsafe { slot.current() }, 10);
        assert_eq!(unsafe { slot.completed() }, 9);
        assert_eq!(g, [[0; 6]; 2]);
    }

    #[test]
    fn b176_partial_chain_recovers_exact_slot_despite_unknown_sibling() {
        // Both classes use the real serial/free-head transaction.
        // A missing observation never makes the node reusable.
        for class in PoolClass::ALL {
            let mut slots = [[0u64; 6]; 3];
            slots[0][1] = (9u64 << 32) | 10;
            slots[1][1] = (3u64 << 32) | 4;
            slots[2][1] = (6u64 << 32) | 7;
            for slot in &mut slots { slot[5] = u64::from(class.kind()); }
            let pool = slots.as_mut_ptr() as usize;
            let head = AtomicU64::new(0x1234567800000003);
            let node = Node { at: 0x1000, start: 0x2000, size: 0x100, generation: 4 };
            let a = Link { at: 0x2060, next: 0x2040, allocator: pool, serial: 10 };
            let b = Link { at: 0x2040, next: 0x2000, allocator: pool + SLOT_STRIDE, serial: 4 };
            let c = Link { at: 0x2000, next: 0, allocator: pool + SLOT_STRIDE * 2, serial: 7 };
            let actual = [a, b, c];
            let known = [a, c]; // capture of middle sibling was refused
            let admitted = partial_pool_records(node, a.at, &known, |s| *s,
                |at| actual.iter().copied().find(|l| l.at == at)).unwrap();
            assert_eq!(admitted, [&a, &c]);
            let mut resets = 0;
            let before = slots;
            assert!(replenish_ready(admitted,
                || classify_head(head.load(Acquire), 3),
                |link| link.serial == 7, // known a remains busy
                |link| {
                    let slot = unsafe { Slot::of(pool, 3, &head as *const _ as usize,
                        link.allocator, class) }.unwrap();
                    unsafe { retire_slot(slot, link.serial, unlock, || false, || {
                        resets += 1;
                        true
                    }) }
                }));
            assert_eq!(resets, 1);
            assert_eq!(head.load(Acquire), 0x1234567800000002);
            assert_eq!(slots[0], before[0]);
            assert_eq!(slots[1], before[1]);
            assert_eq!(slots[2][1], (7u64 << 32) | 8);
            assert_eq!(slots[2][5] >> 32, 3);
            let slot = unsafe { Slot::of(pool, 3, &head as *const _ as usize,
                c.allocator, class) }.unwrap();
            // Old serial consumer sees the real completed serial.
            assert!(unsafe { retire_slot(slot, 7, unlock, || true, || panic!("duplicate reset")) });
            assert_eq!(actual, [a, b, c]);
        }
    }

    #[test]
    fn b176_partial_chain_refuses_aliases_stale_records_and_malformed_topology() {
        let node = Node { at: 0x1000, start: 0x2000, size: 0x100, generation: 4 };
        let a = Link { at: 0x2060, next: 0x2040, allocator: 0x4000, serial: 10 };
        let b = Link { at: 0x2040, next: 0x2000, allocator: 0x4000, serial: 9 };
        let c = Link { at: 0x2000, next: 0, allocator: 0x5000, serial: 7 };
        let known = [a, c];
        let actual = [a, b, c];
        let audit = |head, known: &[Link], records: &[Link]| {
            partial_pool_records(node, head, known, |s| *s,
                |at| records.iter().copied().find(|l| l.at == at))
                .map(|admitted| admitted.into_iter().copied().collect::<Vec<_>>())
        };
        // Unknown sibling aliases a, so only unrelated c is admitted.
        assert_eq!(audit(a.at, &known, &actual), Some(vec![c]));
        assert_eq!(audit(a.at, &[a], &actual), Some(vec![]));
        assert_eq!(audit(a.at, &[a, b, c], &actual), Some(vec![a, b, c]));
        assert_eq!(audit(a.at, &[c, a], &actual), None); // order
        assert_eq!(audit(a.at, &[a, a], &actual), None); // duplicate
        assert_eq!(audit(a.at, &[Link { serial: 11, ..a }, c], &actual), None);
        assert_eq!(audit(a.at, &known, &[a, b]), None); // missing tail
        assert_eq!(audit(a.at, &known, &[a, Link { next: a.at, ..b }, c]), None);
        assert_eq!(audit(a.at, &known, &[a, Link { next: 0x3000, ..b }, c]), None);
        let overlap = Link { at: 0x2010, next: 0x2000, allocator: b.allocator, serial: 9 };
        let first = Link { next: overlap.at, ..a };
        assert_eq!(audit(first.at, &[first, c], &[first, overlap, c]), None);
        assert_eq!(audit(a.at, &[], &actual), None);
    }

    #[test]
    fn b176_slot_retirement_refuses_a_skipped_current_serial_before_reset() {
        let mut slots = [[0u64; 6]; 2];
        let pool = slots.as_mut_ptr() as usize;
        let head = AtomicU64::new(0x1200000002);
        slots[1][1] = (2u64 << 32) | 4;
        let slot = unsafe { Slot::of(pool, 2, &head as *const _ as usize,
            pool + SLOT_STRIDE, PoolClass::Graphics) }.unwrap();
        let before = slots;
        assert!(!unsafe { retire_slot(slot, 4, unlock, || false, || panic!("unproved serial reset")) });
        assert_eq!(slots, before);
        assert_eq!(head.load(Acquire), 0x1200000002);
        // Wraparound is still exactly one serial ahead.
        slots[1][1] = (u64::from(u32::MAX) << 32) | 0;
        assert!(unsafe { retire_slot(slot, 0, unlock, || false, || true) });
        assert_eq!(slots[1][1], 1);
    }
}

/// The original ring lock protects the free-list node until unlink.
/// Shared lifetime/topology preflight for both node recycling and
/// independent pool-slot pressure. No scheduler wait or close while
/// the provenance and pool guards are held.
unsafe fn with_linked_chain(
    at: usize,
    check: impl FnOnce(usize, &PoolLifetime, Node, usize, Option<u64>, Option<&Chain>) -> bool,
) -> bool {
    let base = BASE.load(Relaxed);
    if POOL_QUARANTINED.load(Acquire) {return false;}
    let Ok(lifetime) = pool_lifetime().try_read() else {
        return false;
    };
    if PoolClass::ALL
        .into_iter()
        .any(|class| unsafe { live_pool(base, &lifetime, class) }.is_none())
    {
        return false;
    }
    let Some(node) = (unsafe { node_at(base, at) }) else {
        return false;
    };
    let Some(backing)=node_publication(node) else {return false;};
    if unsafe { get32(at + 0x20) } != 0
        || unsafe { get(at + 0x40) } != 0
        || unsafe { *((base + WAIT_DISABLED) as *const u8) } & 1 != 0
    {
        return false;
    }
    let Ok(held) = ledger().try_lock() else {
        return false;
    };
    let head = unsafe { get(at + 0x48) };
    let chain = held.0.get(&at);
    if chain.is_some_and(|chain| chain.node != node || chain.revision==0 || chain.backing!=Some(backing)) { return false; }
    check(base, &lifetime, node, head, backing,chain) && !POOL_QUARANTINED.load(Acquire)
}

fn exact_chain(node: Node, mut head: usize, chain: &Chain) -> bool {
    if !chain.complete { return false; }
    for stamp in &chain.links {
        if head != stamp.link.at || unsafe { read_link(node, head) } != Some(stamp.link) {
            return false;
        }
        head = stamp.link.next;
    }
    head == 0
}

// Different recorded epochs for the same slot/serial are ambiguous
// even when their record bytes are individually valid. The incomplete
// chain path must not pick whichever host identity happens to be idle.
fn consistent_pool_stamps(stamps: &mut Vec<&Stamp>) -> bool {
    stamps.sort_unstable_by_key(|s| (s.link.allocator, s.link.serial));
    let valid = stamps.windows(2).all(|pair| {
        let (a, b) = (pair[0], pair[1]);
        a.link.allocator != b.link.allocator || a.link.serial != b.link.serial
            || (a.pool == b.pool && a.com == b.com && a.epoch.same_epoch(&b.epoch))
    });
    // Individual pressure retirement is independent of record order;
    // the original complete path still uses head-first order.
    valid
}

unsafe fn partial_chain_stamps<'a>(base: usize, lifetime: &PoolLifetime, node: Node,
    head: usize, chain: &'a Chain) -> Option<Vec<&'a Stamp>> {
    let mut admitted = partial_pool_records(node, head, &chain.links,
        |stamp| stamp.link, |at| unsafe {
            let link = read_link(node, at)?;
            // Even unknown siblings must name an actual live slot
            // and a non-future original serial. No dereference of
            // an arbitrary allocator pointer is admitted.
            let pool = live_pool_for(base, lifetime, link.allocator)?;
            let slot = Slot::of(pool.start, pool.count, base + pool.class.head(),
                link.allocator, pool.class)?;
            serial_passed(slot.current(), link.serial).then_some(link)
        })?;
    consistent_pool_stamps(&mut admitted).then_some(admitted)
}

/// Node selection/reuse ALWAYS requires the complete chain. Fresh
/// empty generation-zero nodes are initialized by checked 0x247AC20.
unsafe fn with_chain(
    at: usize,
    check: impl FnOnce(usize, &PoolLifetime, Node,Option<u64>,&[Stamp]) -> bool,
) -> bool {
    unsafe { with_linked_chain(at, |base, lifetime, node, head,backing, chain| {
        let Some(chain) = chain else {
            return node.generation == 0 && head == 0 && get(at + 0x18) == usize::MAX;
        };
        exact_chain(node, head, chain) && check(base, lifetime,node,backing, &chain.links)
    }) }
}

/// Independent pressure can return a known slot from a structurally
/// sound but incompletely observed free chain. It cannot authorize
/// recycling that chain or touch unknown siblings. Both landing
/// receipt capture and actual retirement use the same proof.
unsafe fn with_pool_records(
    at: usize,
    check: impl FnOnce(usize, &PoolLifetime, Node,Option<u64>,u64, &mut dyn Iterator<Item = &Stamp>) -> bool,
) -> bool {
    unsafe { with_linked_chain(at, |base, lifetime, node, head,backing, chain| {
        let Some(chain) = chain else { return false; };
        if chain.complete {
            if !exact_chain(node, head, chain) { return false; }
            return check(base, lifetime,node,backing, chain.revision, &mut chain.links.iter());
        }
        let Some(admitted) = partial_chain_stamps(base, lifetime, node, head, chain)
            else { return false; };
        check(base, lifetime,node,backing, chain.revision, &mut admitted.into_iter())
    }) }
}

/// Called under the original validated linked-list lock, before the
/// pending range leaves the close ring. A node token alone cannot name
/// the list whose actual execution will retire this allocator.
pub(super) unsafe fn pressure_target_for_node(at: usize, token: u64, lists: &[usize]) -> Option<PressureTarget> {
    if token>>56!=0 {return None;}
    unsafe {pressure_target_for_class(at,token,lists,PoolClass::Graphics,None)}
}

/// Capture an exact sole closed recording while the actual packet
/// occurrence is still protected by its native range credits.
/// Queue class and allocator class are distinct: the stamp proves
/// the latter, not the token's high byte.
pub(super) unsafe fn pressure_target_for_class(at:usize,token:u64,lists:&[usize],class:PoolClass,
    active_fence:Option<usize>)
    ->Option<PressureTarget> {
    let mut target = None;
    if !PRESSURE_LAZY_CHECKED.load(Acquire) { return None; }
    let valid = unsafe { with_pool_records(at, |base, lifetime,node,backing, revision, stamps| {
        if get(at+0x18) as u64 != token || token >> 56 > 4 { return false; }
        if active_fence.is_some_and(|expected|
            ordinary_fence_state(base,token).is_none_or(|(fence,cached)|fence!=expected || cached==u64::MAX)) {return false;}
        for stamp in stamps.filter(|s| s.pool.class == class) {
            let Some(slot) = slot_for(base, lifetime, stamp) else { continue; };
            if get(slot.at) != stamp.com || slot.current() != stamp.link.serial
                || slot.completed().wrapping_add(1) != stamp.link.serial { continue; }
            if lists.iter().any(|&list| list != 0
                && lists.iter().filter(|&&other| other == list).count() == 1
                && stamp.epoch.sole_closed_list(stamp.com, list)) {
                target=Some(PressureTarget { node, stamp: stamp.clone(), token,revision,backing,active_fence });
                break;
            }
        }
        true
    }) };
    valid.then_some(target).flatten()
}

/// Exact active-popped target observation. A captured sole closed
/// list is not a landing producer. Pending means only a bounded
/// resnapshot may be useful; Wait requires existing independent host
/// evidence. Revalidate every native lifetime field and the recorded
/// host epoch, never follow a recycled packet/list address.
pub(super) unsafe fn active_target_progress(target:&PressureTarget)
    ->super::ring_handout::ActiveProgress<super::ring_handout::PoolLanding> {
    use super::ring_handout::{ActiveProgress,PoolLanding};
    let mut progress=ActiveProgress::Refused;
    let valid=unsafe {with_pool_records(target.node.at,|base,lifetime,node,backing,revision,stamps| {
        if node!=target.node || backing!=target.backing || revision!=target.revision
            || get(node.at+0x18) as u64!=target.token {return false;}
        let Some((fence,cached))=ordinary_fence_state(base,target.token) else {return false;};
        if target.active_fence!=Some(fence) || cached==u64::MAX {return false;}
        let passed=ordinary_fence_passed(target.token,cached);
        let landing=||victory_gpu::pending_fence_landing(fence,
            |value|ordinary_fence_passed(target.token,value));
        let Some(stamp)=stamps.filter(|s|s.link==target.stamp.link
            && s.pool==target.stamp.pool && s.com==target.stamp.com
            && s.epoch.same_epoch(&target.stamp.epoch)).next() else {return false;};
        let Some(slot)=slot_for(base,lifetime,stamp) else {return false;};
        if get(slot.at)!=stamp.com || slot.current()!=stamp.link.serial
            || slot.completed().wrapping_add(1)!=stamp.link.serial
            || serial_passed(slot.completed(),stamp.link.serial) || stamp.epoch.retired() {return false;}
        progress=if ready(base,lifetime,stamp) {
            if passed {ActiveProgress::Ready}
            else if let Some(fence)=landing() {
                ActiveProgress::Wait(PoolLanding::Fence(fence))
            } else {ActiveProgress::Pending}
        } else if let Some(wait)=stamp.epoch.bounded_landing_wait(stamp.com) {
            // Do not turn a pre-execute receipt into a wait for the
            // submit thread's signal. Require its own admitted fence
            // too (or an already passed native token).
            if passed || landing().is_some() {
                ActiveProgress::Wait(PoolLanding::Allocator(wait))
            } else {ActiveProgress::Pending}
        } else {ActiveProgress::Pending};
        true
    })};
    if valid {progress} else {ActiveProgress::Refused}
}

/// Revalidate the target's generation, node, original serial and exact
/// host identity at the actual completion boundary. The caller holds
/// the shared ring lock and has checked that the node fence passed.
unsafe fn claim_pressure_target(target: &PressureTarget,
    destination: Node, previous: usize,
    claim: impl FnOnce(&Stamp, Slot) -> bool) -> Option<(
        std::sync::RwLockReadGuard<'static, PoolLifetime>, victory_gpu::list::AllocatorProducer)> {
    use victory_gpu::list::AllocatorPoolClaim;
    let base=BASE.load(Relaxed);
    let lifetime=pool_lifetime().try_read().ok()?;
    let mut held=ledger().try_lock().ok()?;
    unsafe {
        // The new native record must append to an independently owned
        // complete chain. Reserve its ledger capacity before transfer.
        // A released source cannot also be the active destination.
        if destination.at == target.node.at
            || node_at(base,destination.at) != Some(destination)
            || get(destination.at+0x48) != previous { return None; }
        let dest_chain=held.0.get_mut(&destination.at)?;
        if dest_chain.node != destination || dest_chain.backing!=Some(target.backing)
            || !exact_chain(destination,previous,dest_chain)
            || dest_chain.links.len() >= MAX_RECORDS { return None; }
        dest_chain.links.try_reserve(1).ok()?;
        if node_at(base,target.node.at) != Some(target.node)
            || get(target.node.at+0x18) as u64 != target.token
            || get32(target.node.at+0x20) != 0 || get(target.node.at+0x40) != 0
            || *((base+WAIT_DISABLED) as *const u8)&1 != 0 { return None; }
        if super::ring_backing::node_backing_epoch(base,target.node.at,target.node.start,target.node.size)
            !=Some(target.backing) || !selected_fence_complete(base,target.token) {return None;}
        let chain=held.0.get(&target.node.at)?;
        if chain.node != target.node || chain.revision!=target.revision || chain.backing!=Some(target.backing) { return None; }
        let head=get(target.node.at+0x48);
        let matches=|s: &&Stamp| s.link == target.stamp.link
            && s.com == target.stamp.com && s.pool == target.stamp.pool
            && s.epoch.same_epoch(&target.stamp.epoch);
        let stamp=if chain.complete {
            if !exact_chain(target.node,head,chain) { return None; }
            chain.links.iter().find(matches)?
        } else { partial_chain_stamps(base,&lifetime,target.node,head,chain)?.into_iter().find(matches)? };
        let slot=slot_for(base,&lifetime,stamp)?;
        if !slot.try_lock() { return None; }
        let unlock: Unlock = std::mem::transmute(base+SLOT_UNLOCK);
        let _slot = SlotLock { slot, unlock };
        if get(slot.at) != stamp.com || slot.current() != stamp.link.serial
            || slot.completed().wrapping_add(1) != stamp.link.serial
            || POOL_QUARANTINED.load(Acquire) { return None; }
        match stamp.epoch.try_retire_reserve(stamp.com, || claim(stamp,slot)) {
            AllocatorPoolClaim::Reserved(producer) => {
                RETIRED.fetch_add(1, Relaxed);
                Some((lifetime,producer))
            }
            _ => None,
        }
    }
}
pub(super) unsafe fn eligible(at: usize) -> bool {
    unsafe {
        with_chain(at, |base, pool, _,_,stamps| {
            stamps.iter().all(|s| ready(base, pool, s))
        })
    }
}
pub(super) unsafe fn retire_before_unlink(at: usize) -> bool {
    // Recheck under the original lock. Partial success leaves the node
    // linked and its bytes untouched; each successful slot retirement
    // is real and the next attempt sees its passed serial.
    let ok = unsafe {
        with_chain(at, |base, pool,node,backing, stamps| {
            (stamps.is_empty() || selected_fence_complete(base,get(at+0x18) as u64))
                && stamps.iter().all(|s| ready(base, pool, s))
                && stamps.iter().all(|s| retire(base, pool,node,backing,s))
        })
    };
    if !ok {
        REFUSED.fetch_add(1, Relaxed);
    }
    ok
}

/// Rotation can delegate to the ordinary original publisher on a
/// pre-commit refusal. It must not delegate after a host Reset that
/// failed to publish its native slot: the original would reset/reuse
/// the already advanced owner. Keep that outcome terminal.
unsafe fn retire_before_rotation(at:usize)->bool {
    unsafe { with_chain(at, |base,lifetime,node,backing,stamps| {
        (stamps.is_empty() || selected_fence_complete(base,get(at+0x18) as u64))
            && stamps.iter().all(|s|ready(base,lifetime,s))
            && stamps.iter().all(|s|retire(base,lifetime,node,backing,s))
    }) }
}

/// Return exact completed slots from a still-linked node. The same
/// live pool, owner, generation and original lock checks apply as in
/// retirement before unlink; unlike node reuse, a busy or unobserved
/// unrelated sibling does not prevent returning a proven allocator.
pub(super) unsafe fn retire_for_pool(at: usize, class: PoolClass) -> bool {
    unsafe {
        with_pool_records(at, |base, lifetime,node,backing, _, stamps| {
            if !selected_fence_complete(base,get(at+0x18) as u64) {return false;}
            let Some(pool) = live_pool(base, lifetime, class) else {
                return false;
            };
            replenish_ready(
                stamps,
                || pool_head_in(base, pool),
                |stamp| stamp.pool.class == class && ready(base, lifetime, stamp),
                |stamp| retire(base, lifetime,node,backing,stamp),
            )
        })
    }
}

/// Original hand-out increments the generation and assigns the owner
/// before the old serial chain is consumed. Its old block extent and
/// chain must still match the exact preceding publication.
fn selected_identity(previous: Node, current: Node, owner: usize, ctx: usize,
    refs: u32, links: [usize; 2], token: u64) -> bool {
    ctx != 0 && owner == ctx && refs == 0 && links == [0, 0]
        && token != u64::MAX - 1
        && previous.at == current.at && previous.start == current.start
        && previous.size == current.size
        && previous.generation.wrapping_add(1) == current.generation
}

/// The actual checked selector publishes this receipt while it still
/// owns the original ring lock, after the exact unlink/generation bump.
/// No receipt from an unrelated handout or native fallback is accepted.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(super) struct SelectedReceipt {
    ctx:usize,
    previous:Node,
    current:Node,
    token:u64,
    head:usize,
    revision:u64,
    pools:[PoolIdentity;2],
    backing:Option<super::ring_backing::ContextBacking>,
}

impl SelectedReceipt {
    fn matches(self,ctx:usize,previous:Node,current:Node,token:u64,head:usize,revision:u64,
        pools:[PoolIdentity;2])->bool {
        self.ctx==ctx && self.previous==previous && self.current==current
            && self.token==token && self.head==head && revision!=0 && self.revision==revision
            && self.pools==pools
    }
}

#[derive(Clone,Copy)]
struct SelectionFrame {
    ctx:usize,
    backing:Option<Option<super::ring_backing::ContextBacking>>,
    seen:bool,
    receipt:Option<SelectedReceipt>,
}

thread_local! {
    static SELECTING:std::cell::Cell<Option<SelectionFrame>>=const {std::cell::Cell::new(None)};
}

struct RestoreSelection(Option<SelectionFrame>);
impl Drop for RestoreSelection {
    fn drop(&mut self) {let _=SELECTING.try_with(|slot|slot.set(self.0));}
}

/// Scope the real selector call in both checked block consumers. The
/// receipt cannot survive this call or attach to another selection.
pub(super) fn select_with_receipt(ctx:usize,select:impl FnOnce()->usize)
    ->(usize,Option<SelectedReceipt>) {
    if !SELECTED_RETIRE_ACTIVE.load(Acquire) {return (select(),None);}
    select_scoped(ctx,super::ring_backing::context_backing(BASE.load(Relaxed),ctx),select)
}

fn select_scoped(ctx:usize,backing:Option<Option<super::ring_backing::ContextBacking>>,
    select:impl FnOnce()->usize)->(usize,Option<SelectedReceipt>) {
    let frame=SelectionFrame {ctx,backing,seen:false,receipt:None};
    let Ok(previous)=SELECTING.try_with(|slot|slot.replace(Some(frame))) else {
        return (select(),None);
    };
    let _restore=RestoreSelection(previous);
    let node=select();
    let receipt=SELECTING.try_with(|slot|slot.get()).ok().flatten()
        .and_then(|frame|frame.receipt).filter(|receipt|receipt.current.at==node);
    (node,receipt)
}

fn selected_pools(base:usize,lifetime:&PoolLifetime)->Option<[PoolIdentity;2]> {
    Some([unsafe {live_pool(base,lifetime,PoolClass::Graphics)}?,
        unsafe {live_pool(base,lifetime,PoolClass::Compute)}?])
}

/// Called only from the actual replacement selector, before unlock.
pub(super) unsafe fn record_selected(ctx:usize,at:usize) {
    record_selection(ctx,|backing| {
        let base=BASE.load(Relaxed);
        if super::ring_backing::context_backing(base,ctx)!=Some(backing)
            || POOL_QUARANTINED.load(Acquire) {return None;}
        let lifetime=pool_lifetime().try_read().ok()?;
        let pools=selected_pools(base,&lifetime)?;
        let held=ledger().try_lock().ok()?;
        let current=unsafe {node_at(base,at)}?;
        let chain=held.0.get(&at)?;
        let token=unsafe {get(at+0x18)} as u64;
        let head=unsafe {get(at+0x48)};
        if chain.revision==0 || chain.backing!=Some(backing.map(|b|b.epoch())) || token>>56>4 || head==0
            || backing.is_some_and(|b|!b.node_matches(at,current.start,current.size))
            || !selected_identity(chain.node,current,unsafe {get(at+0x40)},ctx,
                unsafe {get32(at+0x20)},[unsafe {get(at)},unsafe {get(at+8)}],token) {
            return None;
        }
        Some(SelectedReceipt {ctx,previous:chain.node,current,token,head,
            revision:chain.revision,pools,backing})
    });
}

fn record_selection(ctx:usize,
    capture:impl FnOnce(Option<super::ring_backing::ContextBacking>)->Option<SelectedReceipt>) {
    let _=SELECTING.try_with(|slot| {
        let Some(mut frame)=slot.get() else {return;};
        if frame.seen || frame.ctx!=ctx {
            frame.seen=true;
            frame.receipt=None;
            slot.set(Some(frame));
            return;
        }
        frame.seen=true;
        frame.receipt=frame.backing.and_then(capture);
        slot.set(Some(frame));
    });
}

fn ordinary_fence_passed(token: u64, cached: u64) -> bool {
    token >> 56 <= 4 && cached != u64::MAX && (cached.wrapping_sub(token) >> 55) & 1 == 0
}

/// The original selector has polled the fence already. Refuse the
/// exceptional/missing queue path, removed-device sentinel, or cached
/// token that does not actually cover this ordinary queue serial.
fn ordinary_fence_state(base:usize,token:u64)->Option<(usize,u64)> {
    use super::tracker_close::read;
    let queue = (token >> 56) as usize;
    if queue>4 {return None;}
    let record=base.checked_add(0x68929D0+queue*8).and_then(read::<usize>).filter(|&r|r!=0)?;
    let fence=record.checked_add(0x10).and_then(read::<usize>).filter(|&f|f!=0)?;
    let cached=record.checked_add(0x18).and_then(read::<u64>)?;
    Some((fence,cached))
}

fn selected_fence_complete(base: usize, token: u64) -> bool {
    ordinary_fence_state(base,token).is_some_and(|(_,cached)|ordinary_fence_passed(token,cached))
}

fn selected_chain_index(mut head: usize, links: impl Iterator<Item = Link>, record: usize,
    allocator: usize, serial: u32, mut read_link: impl FnMut(usize) -> Option<Link>) -> Option<usize> {
    let mut target = None;
    for (i, link) in links.enumerate() {
        if head == 0 || head != link.at || read_link(head)? != link { return None; }
        if head == record && link.allocator == allocator && link.serial == serial {
            if target.replace(i).is_some() { return None; }
        }
        head = link.next;
    }
    if head == 0 { target } else { None }
}

/// Called exclusively from the checked ring-block consumer, AFTER the
/// original selector has admitted the actual node fence and handed out
/// this node. No new pressure wait, earlier release, or inference from
/// an idle epoch. The old serial chain is intact until this call returns.
/// If the exact nonblocking reset/publication cannot be admitted, the
/// existing original serial wait remains authoritative.
pub(super) unsafe fn retire_selected(receipt:Option<SelectedReceipt>,ctx: usize, at: usize, record: usize,
    allocator: usize, serial: u32) -> bool {
    if !SELECTED_RETIRE_ACTIVE.load(Acquire) || POOL_QUARANTINED.load(Acquire) {
        return false;
    }
    let base = BASE.load(Relaxed);
    let Some(receipt)=receipt else {return false;};
    if receipt.ctx!=ctx || receipt.current.at!=at
        || super::ring_backing::context_backing(base,ctx)!=Some(receipt.backing) {return false;}
    if base == 0 || unsafe { *((base + WAIT_DISABLED) as *const u8) } & 1 != 0 {
        return false;
    }
    let Ok(lifetime) = pool_lifetime().try_read() else { return false; };
    let Ok(ledger) = ledger().try_lock() else { return false; };
    let Some(current) = (unsafe { node_at(base, at) }) else { return false; };
    let Some(chain) = ledger.0.get(&at) else { return false; };
    let token = unsafe { get(at + 0x18) as u64 };
    let head = unsafe { get(at + 0x48) };
    let Some(pools)=selected_pools(base,&lifetime) else {return false;};
    let backing=receipt.backing.map(|b|b.epoch());
    if chain.backing!=Some(backing) || !receipt.matches(ctx,chain.node,current,token,head,chain.revision,pools) {
        return false;
    }
    if !selected_identity(chain.node, current,
        unsafe { get(at + 0x40) }, ctx, unsafe { get32(at + 0x20) },
        [unsafe { get(at) }, unsafe { get(at + 8) }],
        token) || !selected_fence_complete(base, token) {
        return false;
    }
    let stamp = if chain.complete {
        let Some(index) = selected_chain_index(head,
            chain.links.iter().map(|s| s.link), record, allocator, serial,
            |head| unsafe { read_link(current, head) }) else { return false; };
        &chain.links[index]
    } else {
        // The selected node is already unlinked and exclusively
        // owned by the original caller. Its previous generation was
        // checked above. Only the exact native wait's own record can
        // use this partial proof; every other wait remains original.
        let Some(admitted) = (unsafe { partial_chain_stamps(base, &lifetime, current, head, chain) })
            else { return false; };
        let Some(stamp) = admitted.into_iter().find(|s| s.link.at == record
            && s.link.allocator == allocator && s.link.serial == serial)
            else { return false; };
        stamp
    };
    if POOL_QUARANTINED.load(Acquire) { return false; }
    match unsafe { retire_outcome(base, &lifetime,current,backing,stamp) } {
        Retirement::Done => {
            SELECTED_RETIREMENTS.fetch_add(1, Relaxed);
            true
        }
        Retirement::Refused => false,
        Retirement::LostPublication => {
            // The epoch was advanced and the original transaction
            // quarantined it. Never replay Reset on that owner.
            eprintln!("VIctory: selected-node retirement lost publication; refusing original replay");
            std::process::abort();
        }
    }
}

/// Snapshot one independently landing, current allocator epoch in this
/// still-linked free node. The node token is checked again by the normal
/// retirement pass; observing host landing alone cannot authorize reuse.
pub(super) unsafe fn landing_for_pool(
    at: usize,
    class: PoolClass,
    bounded: bool,
) -> Option<victory_gpu::list::AllocatorLandingWait> {
    let mut wait = None;
    let valid = unsafe {
        with_pool_records(at, |base, lifetime, _,_,_,stamps| {
            wait = stamps.filter(|s| s.pool.class == class).find_map(|s| {
                let slot = slot_for(base, lifetime, s)?;
                if get(slot.at) != s.com || slot.current() != s.link.serial
                    || slot.completed().wrapping_add(1) != s.link.serial
                    || serial_passed(slot.completed(), s.link.serial)
                {
                    return None;
                }
                if bounded { s.epoch.bounded_landing_wait(s.com) } else { s.epoch.landing_wait(s.com) }
            });
            true
        })
    };
    valid.then_some(wait).flatten()
}

/// A node can only become a new bump block when *all* its recorded
/// allocator epochs can retire, not just the exhausted class's slot.
/// Retain one exact wait, but refuse if any sibling has no independently
/// admitted completion. A successful wait is not a retirement receipt.
fn complete_chain_landing<T,W>(stamps:&[T],mut ready:impl FnMut(&T)->bool,
    mut landing:impl FnMut(&T)->Option<W>)->Option<Option<W>> {
    let mut wait=None;
    for stamp in stamps {
        if !ready(stamp) {
            let next=landing(stamp)?;
            if wait.is_none() {wait=Some(next);}
        }
    }
    Some(wait)
}

/// A fence-eligible node may still have an independently landing host
/// allocator epoch. Distinguish that exact shortage from an unsupported
/// chain or a generic retirement transaction refusal. The node remains
/// linked; only a subsequent native selection can transfer ownership.
pub(super) unsafe fn rotation_selected_chain(at:usize,token:u64)
    ->super::ring_handout::NodeAvailability<super::ring_handout::PoolLanding> {
    use super::ring_handout::{NodeAvailability,PoolLanding};
    let mut wait=None;
    let valid=unsafe {with_chain(at,|base,lifetime,_,_,stamps| {
        if get(at+0x18) as u64!=token
            || (token!=u64::MAX && !selected_fence_complete(base,token)) {return false;}
        let Some(allocator)=complete_chain_landing(stamps,|s|ready(base,lifetime,s),|s| {
            let slot=slot_for(base,lifetime,s)?;
            if get(slot.at)!=s.com || slot.current()!=s.link.serial
                || slot.completed().wrapping_add(1)!=s.link.serial
                || serial_passed(slot.completed(),s.link.serial) {return None;}
            s.epoch.bounded_landing_wait(s.com)
        }) else {return false;};
        wait=allocator.map(PoolLanding::Allocator);
        true
    })};
    if !valid {NodeAvailability::Refused}
    else if let Some(wait)=wait {NodeAvailability::Wait(wait)}
    else {NodeAvailability::Ready}
}

/// Original linked node, complete serial chain and actual ordinary
/// fence producer. Never infer completion from a queued packet number.
/// The requested allocator pool is a separate obligation: the actual
/// first selected node can have only the other class's serial records.
pub(super) unsafe fn rotation_landing_for_node(at:usize,token:u64)
    ->Option<super::ring_handout::PoolLanding> {
    use super::ring_handout::PoolLanding;
    let mut wait=None;
    let valid=unsafe {with_chain(at,|base,lifetime,_,_,stamps| {
        if token>>56>4 || get(at+0x18) as u64!=token || stamps.is_empty() {return false;}
        let fence=if selected_fence_complete(base,token) {None} else {
            let Some(fence)=ordinary_fence_landing(base,token) else {return false;};
            Some(PoolLanding::Fence(fence))
        };
        let Some(allocator)=complete_chain_landing(stamps,|s|ready(base,lifetime,s),|s| {
            let slot=slot_for(base,lifetime,s)?;
            if get(slot.at)!=s.com || slot.current()!=s.link.serial
                || slot.completed().wrapping_add(1)!=s.link.serial
                || serial_passed(slot.completed(),s.link.serial) {return None;}
            s.epoch.bounded_landing_wait(s.com)
        }) else {return false;};
        // An allocator can land independently first. The next scan
        // still requires the exact native node fence, and vice versa.
        wait=allocator.map(PoolLanding::Allocator).or(fence);
        true
    })};
    valid.then_some(wait).flatten()
}

/// A distinct linked node may independently supply the requested class
/// even while the native selector has no eligible reserve witness.
/// This observation is NOT a free-head credit. It requires a currently
/// unretired exact slot of that class, its own ordinary fence and its
/// own host epoch. Unlike selecting a node, known partial records can
/// prove a slot without claiming the unknown siblings.
pub(super) unsafe fn rotation_pool_obligation(at:usize,token:u64,class:PoolClass)
    ->super::ring_handout::NodeAvailability<super::ring_handout::PoolLanding> {
    use super::ring_handout::{NodeAvailability,PoolLanding};
    let mut availability=NodeAvailability::Refused;
    let valid=unsafe {with_pool_records(at,|base,lifetime,_,_,_,stamps| {
        if token>>56>4 || get(at+0x18) as u64!=token {return false;}
        // No actual fence producer means no independent class-slot
        // progress, even if its allocator flight is already landing.
        let fence_complete=selected_fence_complete(base,token);
        let mut fence=if fence_complete {None} else {
            let Some(fence)=ordinary_fence_landing(base,token) else {return false;};
            Some(fence)
        };
        for s in stamps.filter(|s|s.pool.class==class) {
            let Some(slot)=slot_for(base,lifetime,s) else {continue;};
            if get(slot.at)!=s.com || slot.current()!=s.link.serial
                || slot.completed().wrapping_add(1)!=s.link.serial
                || serial_passed(slot.completed(),s.link.serial) {continue;}
            // Prefer a real retireable slot over any wait for this
            // node. Never count a passed/previously returned serial.
            if ready(base,lifetime,s) {
                if fence_complete {
                    availability=NodeAvailability::Ready;
                    return true;
                }
                if matches!(availability,NodeAvailability::Refused) {
                    if let Some(fence)=fence.take() {
                        availability=NodeAvailability::Wait(PoolLanding::Fence(fence));
                    }
                }
            } else if matches!(availability,NodeAvailability::Refused) {
                if let Some(wait)=s.epoch.bounded_landing_wait(s.com) {
                    availability=NodeAvailability::Wait(PoolLanding::Allocator(wait));
                }
            }
        }
        !matches!(availability,NodeAvailability::Refused)
    })};
    if valid {availability} else {NodeAvailability::Refused}
}

fn ordinary_fence_landing(base:usize,token:u64)->Option<victory_gpu::FenceLandingWait> {
    let queue=(token>>56) as usize;
    if queue>4 {return None;}
    let record=super::tracker_close::read::<usize>(base.checked_add(0x68929D0+queue*8)?)?;
    if record==0 {return None;}
    let fence=super::tracker_close::read::<usize>(record.checked_add(0x10)?)?;
    victory_gpu::pending_fence_landing(fence,|value|ordinary_fence_passed(token,value))
}

/// A later ordinary linked node may satisfy the original traversal
/// reserve without being selected. Its actual fence alone is the
/// dependency, not the serial chain which will remain untouched.
/// Caller owns the validated original ring lock. Snapshot only an
/// exact native token and independently admitted host fence producer.
pub(super) unsafe fn rotation_reserve_landing(at:usize,token:u64)
    ->Option<super::ring_handout::PoolLanding> {
    let mut wait=None;
    let valid=unsafe {with_linked_chain(at,|base,_,_,_,_,_| {
        if token>>56>4 || get(at+0x18) as u64!=token
            || selected_fence_complete(base,token) {return false;}
        wait=ordinary_fence_landing(base,token);
        true
    })};
    valid.then_some(wait).flatten().map(super::ring_handout::PoolLanding::Fence)
}

/// A completed allocator epoch can still be behind the original node's
/// deferred fence signal. Wait for that exact signal only for a validated
/// chain containing a still-current, otherwise retireable slot of this
/// class. The fence table and +0x10 field are the original checked
/// 0x4DAD000/0x4DAD040/0x4DAD090 path; queues 5..10 use another path.
pub(super) unsafe fn fence_landing_for_pool(
    at: usize,
    class: PoolClass,
    token: u64,
) -> Option<victory_gpu::FenceLandingWait> {
    let mut wait = None;
    let valid = unsafe {
        with_pool_records(at, |base, lifetime, _,_,_,stamps| {
            let queue = (token >> 56) as usize;
            // The public map establishes queues 0..4. Other queue-table
            // extents and the exceptional 5..10 path are not proved.
            if queue > 4 || token >= u64::MAX - 1
                || stamps.filter(|s| {
                    s.pool.class == class
                        && slot_for(base, lifetime, s).is_some_and(|slot| {
                            !serial_passed(slot.completed(), s.link.serial)
                                && ready(base, lifetime, s)
                        })
                }).next().is_none()
            {
                return false;
            }
            wait = ordinary_fence_landing(base,token);
            true
        })
    };
    valid.then_some(wait).flatten()
}

/// Called before original selection under its original ring lock. This is
/// a nonblocking observation ONLY, not a new eligibility predicate.
pub(super) unsafe fn observe_before_selection(at: usize) {
    if !enabled() {
        return;
    }
    let base = BASE.load(Relaxed);
    let Ok(lifetime) = pool_lifetime().try_read() else {
        return;
    };
    let Some(node) = (unsafe { node_at(base, at) }) else {
        return;
    };
    let Some(held) = ledger().try_lock().ok() else {
        UNPROVEN.fetch_add(1, Relaxed);
        return;
    };
    let Some(chain) = held.0.get(&at) else {
        UNPROVEN.fetch_add(1, Relaxed);
        return;
    };
    // Never traverse arbitrary chain links. Every observed record must
    // match the exact published address and tuple, with a finite bound.
    let mut actual = Vec::with_capacity(chain.links.len());
    let mut head = unsafe { get(at + 0x48) };
    for stamp in &chain.links {
        if head != stamp.link.at {
            break;
        }
        let Some(link) = (unsafe { read_link(node, head) }) else {
            break;
        };
        actual.push(link);
        head = link.next;
    }
    if head == 0
        && held.retired(
            node,
            &actual,
            |pool| unsafe { live_pool(base, &lifetime, pool.class) } == Some(pool),
        )
    {
        PROVEN.fetch_add(1, Relaxed);
    } else {
        UNPROVEN.fetch_add(1, Relaxed);
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    enabled().then(|| format!(
        "ring serial provenance: observed={} unknown={} retired_observations={} unproved={} guarded_selection={} pool_progress={} exact_retirements={} refused={} selected_retirement={} selected_waits={}",
        CAPTURED.load(Relaxed), MISSING.load(Relaxed), PROVEN.load(Relaxed), UNPROVEN.load(Relaxed),active(),pressure_progress_enabled(),RETIRED.load(Relaxed),REFUSED.load(Relaxed), SELECTED_RETIRE_ACTIVE.load(Acquire), SELECTED_RETIREMENTS.load(Relaxed)))
}
