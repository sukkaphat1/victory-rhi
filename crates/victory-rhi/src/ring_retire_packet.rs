//! Packet attachment is the genuine pending-retirement consumer. The
//! caller owns the packet; the original shared ring lock owns publication.
//! This is not GPU completion or allocator Reset.
use super::{
    Mode, Site, StaticTlsInfo,
    ring_owner_release::Table,
    shadow::{self, Shadow},
    tramp::{Jump, ShadowSite},
    tracker_close::{read, writable},
};
use std::{collections::HashSet, sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed}};

const LOCK: usize = 0x75df198;
const HEAD: usize = 0x75df1d8;
const STAMPS: usize = 0x75df1e8;
const FRAME: usize = 0xa9437ac;
const TAKE: usize = 0x4b40;
const DROP: usize = 0x4d9dab0;
const IN_USE: u64 = u64::MAX - 1;
const MAX_CHAIN: usize = 4096;
const CLASSES: u32 = 5;

static SITE: Shadow = Shadow::new("RING_RETIRE_PACKET", ShadowSite {
    site: Site {
        name: "RING_RETIRE_PACKET",
        rva: 0x24749d0,
        expected: &[0x41, 0x56, 0x56, 0x57, 0x55],
    },
    insns: &[&[0x41, 0x56], &[0x56], &[0x57], &[0x55]],
    jump: Jump::Near5,
});
static BASE: AtomicUsize = AtomicUsize::new(0);
static PACKETS: AtomicU64 = AtomicU64::new(0);
static NODES: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);

fn chain(t: Table, mut at: usize, next: usize) -> Option<Vec<usize>> {
    let mut result = Vec::new();
    let mut seen = HashSet::new();
    while at != 0 {
        if result.len() >= t.count.min(MAX_CHAIN) || seen.contains(&at) {
            return None;
        }
        t.node(at)?;
        // Fallible allocation while the original lock is held; no
        // writes have occurred if the scratch space cannot be obtained.
        result.try_reserve(1).ok()?;
        seen.try_reserve(1).ok()?;
        seen.insert(at);
        result.push(at);
        at = read(at.checked_add(next)?)?;
    }
    Some(result)
}

struct Attachment {
    head: usize,
    tail: usize,
    mark: Vec<usize>,
    retire: Vec<usize>,
    stamp_at: usize,
    stamp: u32,
    new_stamp: bool,
    frame: u32,
    serial: u64,
}

/// The global sentinel and its current tail are checked under the same
/// lock that the original selector and publisher use. The packet's
/// retire chain must be unlinked, owner-free and still in use: a previous
/// publication, duplicate or stale owner cannot be reattached.
fn prepare(t: Table, head: usize, stamps: usize, frame: u32, class: u32,
    owner: usize, pending: usize, serial: u64) -> Option<Attachment> {
    if class >= CLASSES || serial >> 56 != u64::from(class) { return None; }
    let stamp_at = stamps.checked_add(class as usize * 4)?;
    let old = read::<u32>(stamp_at)?;
    let new_stamp = old >> 24 != frame & 0xff;
    let stamp = if new_stamp { (frame << 24) | (class << 16) } else { old };
    if new_stamp && !writable(stamp_at, 4) { return None; }
    let mark = chain(t, owner, 0x30)?;
    let retire = chain(t, pending, 0x38)?;
    let mut live_owner = 0;
    for &at in &mark {
        let owner = read::<usize>(at + 0x40)?;
        let refs = read::<u32>(at + 0x20)?;
        if read::<[usize; 2]>(at)? != [0, 0]
            || read::<u64>(at + 0x18)? != IN_USE
            || !writable(at + 0x54, 1) { return None; }
        if owner == 0 {
            // A node allocated and finally released during this packet
            // appears in both chains. It is marked before publication.
            if refs != 0 || !retire.contains(&at) { return None; }
        } else {
            if refs == 0 || (live_owner != 0 && live_owner != owner) { return None; }
            live_owner = owner;
        }
    }
    for &at in &retire {
        if read::<[usize; 2]>(at)? != [0, 0]
            || read::<u32>(at + 0x20)? != 0
            || read::<usize>(at + 0x40)? != 0
            || read::<u64>(at + 0x18)? != IN_USE
            || !writable(at, 16)
            || !writable(at + 0x18, 8)
            || !writable(at + 0x28, 4)
            || !writable(at + 0x50, 4) { return None; }
    }
    let tail = if retire.is_empty() { 0 } else {
        let [tail, first] = read::<[usize; 2]>(head)?;
        if tail == head {
            if first != head { return None; }
        } else {
            t.node(tail)?;
            t.node(first)?;
            if read::<usize>(tail + 8)? != head
                || read::<usize>(first)? != head
                || retire.contains(&tail) || retire.contains(&first) { return None; }
        }
        if !writable(head, 8) || !writable(tail + 8, 8) { return None; }
        tail
    };
    Some(Attachment { head, tail, mark, retire, stamp_at, stamp, new_stamp, frame, serial })
}

/// Exactly the original publication order. There are no callbacks or
/// fallible operations after mutation, and no allocator-chain changes.
unsafe fn publish(plan: Attachment) {
    unsafe {
        if plan.new_stamp {
            (plan.stamp_at as *mut u32).write_unaligned(plan.stamp);
        }
        for at in plan.mark {
            let flag = (at + 0x54) as *mut u8;
            flag.write(flag.read() | 1);
        }
        let mut tail = plan.tail;
        let n = plan.retire.len();
        for at in plan.retire {
            ((tail + 8) as *mut usize).write_unaligned(at);
            (at as *mut usize).write_unaligned(tail);
            ((at + 0x18) as *mut u64).write_unaligned(plan.serial);
            ((at + 0x50) as *mut u32).write_unaligned(plan.frame);
            ((at + 0x28) as *mut u32).write_unaligned(plan.stamp);
            tail = at;
        }
        if n != 0 {
            ((tail + 8) as *mut usize).write_unaligned(plan.head);
            (plan.head as *mut usize).write_unaligned(tail);
        }
        PACKETS.fetch_add(1, Relaxed);
        NODES.fetch_add(n as u64, Relaxed);
    }
}

type Lock = extern "win64" fn(usize);
struct Held { addr: usize, unlock: Lock }
impl Drop for Held {
    fn drop(&mut self) { (self.unlock)(self.addr); }
}

extern "win64" fn replace(class: u32, owner: usize, pending: usize, serial: u64) {
    let base = BASE.load(Relaxed);
    let original: extern "win64" fn(u32, usize, usize, u64) =
        unsafe { std::mem::transmute(SITE.original()) };
    let take: Lock = unsafe { std::mem::transmute(base + TAKE) };
    let unlock: Lock = unsafe { std::mem::transmute(base + DROP) };
    take(base + LOCK);
    let held = Held { addr: base + LOCK, unlock };
    let plan = Table::live(base).and_then(|t| {
        prepare(t, base + HEAD, base + STAMPS, read(base + FRAME)?, class, owner, pending, serial)
    });
    if let Some(plan) = plan {
        unsafe { publish(plan); }
        return; // unlock by guard
    }
    drop(held);
    FALLBACK.fetch_add(1, Relaxed);
    // The original acquires its lock itself, and no writes have occurred.
    original(class, owner, pending, serial);
}

pub(super) fn install(base: usize, size: usize, tls: Option<StaticTlsInfo>) {
    if Mode::of(SITE.name) != Mode::On || base == 0 || base.checked_add(size).is_none()
        || FRAME + 4 > size || !super::ring_handout::lock_checked(base, size, tls) { return; }
    let checked = [
        (0x24749d0, 0xba, 0xcee13c6b7ee44e7c),
        (0x55ac580, 0x95, 0x9b8695590a097c5a),
        (DROP, 0x33, 0x79252be37cd4a042),
    ].into_iter().all(|(at, n, h)| {
        at + n <= size && super::ring_outer::fingerprint(unsafe {
            std::slice::from_raw_parts((base + at) as *const u8, n)
        }) == h
    });
    if !checked {
        eprintln!("VIctory: packet retirement original retained (dependency mismatch)");
        return;
    }
    BASE.store(base, Relaxed);
    let _ = shadow::install_replacement(base, size, &SITE, replace as *const () as usize);
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    SITE.stats.installed.load(Relaxed).then(|| format!(
        "title packet retirement: packets={} nodes={} original_fallback={}",
        PACKETS.load(Relaxed), NODES.load(Relaxed), FALLBACK.load(Relaxed)))
}

#[cfg(test)]
mod tests {
    use super::*;
    const STRIDE: usize = 0x58;
    struct Fixture {
        nodes: Vec<u64>,
        head: Box<[usize; 2]>,
        stamps: [u32; 5],
        t: Table,
    }
    impl Fixture {
        fn new() -> Self {
            let mut nodes = vec![0u64; 5 * STRIDE / 8];
            let t = Table::test_table(nodes.as_mut_ptr() as usize, 5, 0x100000, 0x1000);
            let mut head = Box::new([0usize; 2]);
            let h = head.as_ptr() as usize;
            *head = [h, h];
            for i in 0..5 {
                let off = i * STRIDE / 8;
                nodes[off + 2] = 0x100000 + i as u64 * 0x1000;
                nodes[off + 3] = IN_USE;
                nodes[off + 4] = 7u64 << 32;
                nodes[off + 5] = 0x11223344_00000000;
                nodes[off + 9] = 0x12340000 + i as u64;
                nodes[off + 10] = 0x80u64 << 32;
            }
            Self { nodes, head, stamps: [0; 5], t }
        }
        fn node(&self, i: usize) -> usize { self.nodes.as_ptr() as usize + i * STRIDE }
        fn put(&mut self, i: usize, off: usize, value: u64) {
            self.nodes[(i * STRIDE + off) / 8] = value;
        }
        fn get(&self, i: usize, off: usize) -> u64 {
            self.nodes[(i * STRIDE + off) / 8]
        }
        fn plan(&mut self, class: u32, owner: usize, pending: usize, token: u64) -> Option<Attachment> {
            prepare(self.t, self.head.as_ptr() as usize, self.stamps.as_mut_ptr() as usize,
                0x1234, class, owner, pending, token)
        }
        fn snapshot(&self) -> (Vec<u64>, [usize; 2], [u32; 5]) {
            (self.nodes.clone(), *self.head, self.stamps)
        }
    }

    #[test]
    fn b158_packet_retirement_appends_exact_token_and_preserves_serial_chains() {
        for class in 0..5u32 {
            let mut f = Fixture::new();
            let (a, b, c, d) = (f.node(0), f.node(1), f.node(2), f.node(3));
            let h = f.head.as_ptr() as usize;
            // First attach an existing retirement, then append a two-node
            // chain and mark a distinct node that is still context-owned.
            let token = (u64::from(class) << 56) | 17;
            let plan = f.plan(class, a, a, token).unwrap();
            unsafe { publish(plan); }
            assert_eq!(*f.head, [a, a]);
            f.put(1, 0x38, c as u64);
            f.put(1, 0x30, d as u64);
            f.put(3, 0x40, 0x1234);
            f.put(3, 0x20, (7u64 << 32) | 2);
            f.stamps[class as usize] |= 5; // same frame preserves low stamp
            let before = f.nodes.clone();
            let token2 = token + 1;
            let plan = f.plan(class, b, b, token2).unwrap();
            unsafe { publish(plan); }
            assert_eq!(*f.head, [c, a]);
            assert_eq!((f.get(0, 0), f.get(0, 8)), (h as u64, b as u64));
            assert_eq!((f.get(1, 0), f.get(1, 8)), (a as u64, c as u64));
            assert_eq!((f.get(2, 0), f.get(2, 8)), (b as u64, h as u64));
            assert_eq!(f.get(0, 0x18), token);
            assert_eq!(f.get(1, 0x18), token2);
            assert_eq!(f.get(2, 0x18), token2);
            assert_eq!(f.stamps[class as usize], 0x34000005 | (class << 16));
            for i in [1, 2] {
                assert_eq!(f.get(i, 0x28), 0x11223344_00000000 | u64::from(f.stamps[class as usize]));
                assert_eq!(f.get(i, 0x20), before[(i * STRIDE + 0x20) / 8]);
                assert_eq!(f.get(i, 0x48), before[(i * STRIDE + 0x48) / 8]);
                assert_eq!(f.get(i, 0x50) as u32, 0x1234);
            }
            assert_eq!(f.get(1, 0x50) >> 32, 0x81);
            assert_eq!(f.get(2, 0x50) >> 32, 0x80);
            assert_eq!(f.get(3, 0x50) >> 32, 0x81);
            assert_eq!(f.get(3, 0x40), 0x1234);
            assert_eq!(f.get(3, 0x18), IN_USE);
            assert_eq!(f.get(1, 0x38), c as u64);
        }
    }

    #[test]
    fn b158_packet_retirement_refuses_cycles_live_owners_and_replay_before_writes() {
        for case in 0..12 {
            let mut f = Fixture::new();
            let (a, b) = (f.node(0), f.node(1));
            let mut class = 2;
            let mut token = (2u64 << 56) | 1;
            match case {
                0 => f.put(0, 0x38, a as u64),
                1 => f.put(0, 0x30, a as u64),
                2 => f.put(0, 0x20, 1),
                3 => f.put(0, 0x40, 0x1234),
                4 => f.put(0, 0x10, 1),
                5 => f.put(0, 0x38, (b + 8) as u64),
                6 => { let plan = f.plan(class, a, a, token).unwrap(); unsafe { publish(plan); } },
                7 => class = 5,
                8 => token = 1,
                9 => { f.put(0, 0x30, b as u64); f.put(1, 0x18, 2); },
                10 => { f.put(0, 0x30, b as u64); },
                11 => {
                    f.put(0, 0x30, b as u64);
                    f.put(1, 0x40, 0x1234); // no refs
                },
                _ => unreachable!(),
            }
            let before = f.snapshot();
            assert!(f.plan(class, a, a, token).is_none(), "case {case}");
            assert_eq!(f.snapshot(), before, "case {case}");
        }
        let mut f = Fixture::new();
        let a = f.node(0);
        f.put(0, 0x40, 0x1234);
        f.put(0, 0x20, (7u64 << 32) | 1);
        let plan = f.plan(0, a, 0, 0).unwrap();
        unsafe { publish(plan); }
        assert_eq!(f.get(0, 0x18), IN_USE);
        assert_eq!(f.get(0, 0x50) >> 32, 0x81);
        let h = f.head.as_ptr() as usize;
        assert_eq!(*f.head, [h, h]);
    }
}
