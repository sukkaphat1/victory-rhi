//! Exact graphics packet and tracker-node ownership at close dispatch.
//! The original caller retains the sealed arena until dispatch releases
//! its root. This receipt binds identities, never duplicates usage bits.
use super::{arena_retire::DispatchSection, read, writable, MAX_CHAIN};
use crate::tracker_model as model;
use std::collections::HashSet;
use std::cell::RefCell;
use std::rc::Rc;

const RECORD_COUNT: usize = 0xa943ab8;
const MAX_SUBRESOURCES: usize = 2048;

#[derive(Clone, Copy)]
struct Table { at: usize, count: usize }
impl Table {
    fn live(base: usize) -> Option<Self> {
        Some(Self { at: read(base.checked_add(model::RECORD_TABLE)?)?,
            count: read(base.checked_add(RECORD_COUNT)?)? })
    }
    fn record(self, texture: usize) -> Option<(u16, usize, u16)> {
        let id = read::<u16>(texture.checked_add(0x12)?)?;
        if id == 0 || usize::from(id) > self.count || self.at == 0 { return None; }
        let record = read::<usize>(self.at.checked_add((usize::from(id)-1)*8)?)?;
        if record == 0 { return None; }
        let nsub = read::<u16>(record.checked_add(0x80)?)?;
        if nsub == 0 || usize::from(nsub) > MAX_SUBRESOURCES { return None; }
        Some((id, record, nsub))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Node {
    at: usize,
    next: usize,
    texture: usize,
    identity: (u16, usize, u16),
}
impl Node {
    fn read(at: usize, table: Table) -> Option<Self> {
        let [next, texture] = read::<[usize; 2]>(at)?;
        if texture == 0 { return None; }
        Some(Self { at, next, texture, identity: table.record(texture)? })
    }
    fn current(self, table: Table) -> bool {
        Self::read(self.at, table) == Some(self)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Packet {
    at: usize,
    kind_flags: [u8; 2],
    list_cache_owner: [usize; 3],
    serial: u64,
    // A, B, retirement owner, retirement argument and next packet.
    links: [usize; 5],
}
impl Packet {
    fn read(at: usize) -> Option<Self> {
        Some(Self { at, kind_flags: read(at)?,
            list_cache_owner: read(at.checked_add(8)?)?,
            serial: read(at.checked_add(0x20)?)?,
            links: read(at.checked_add(0x50)?)? })
    }
}

enum PacketReceipt {
    Tracked(Packet),
    // The empty-chain resolver can close an existing fix-up. Only its
    // sealed packet topology is required; owner/stamp/retirement fields
    // still belong to the original late reads.
    Pending { at: usize, next: usize },
}
impl PacketReceipt {
    fn at(&self) -> usize {
        match self { Self::Tracked(p) => p.at, Self::Pending {at,..} => *at }
    }
    fn current(&self) -> bool {
        match self {
            Self::Tracked(p) => Packet::read(p.at) == Some(*p),
            Self::Pending {at,next} => read::<[usize;2]>(*at+0x50)==Some([0,0])
                && read::<usize>(*at+0x70)==Some(*next),
        }
    }
}

struct Occurrence {
    packet: PacketReceipt,
    a: Vec<Node>,
    b: Vec<Node>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Phase { Packet, Resolve, Publish }

pub(super) struct Proof {
    section: DispatchSection,
    occurrences: Vec<Occurrence>,
}

fn add_extent(section: &DispatchSection, extents: &mut Vec<(usize, usize)>,
    at: usize, len: usize) -> Option<()> {
    if extents.len() >= MAX_CHAIN { return None; }
    let start = section.occupied(at, len)?;
    extents.try_reserve(1).ok()?;
    extents.push((start, start.checked_add(len)?));
    Some(())
}

fn chain(section: &DispatchSection, table: Table, extents: &mut Vec<(usize, usize)>,
    mut at: usize, first: bool) -> Option<Vec<Node>> {
    let mut nodes = Vec::new();
    let mut seen = HashSet::new();
    while at != 0 {
        if extents.len() >= MAX_CHAIN { return None; }
        seen.try_reserve(1).ok()?;
        if !seen.insert(at) { return None; }
        section.occupied(at, 0x10)?;
        let node = Node::read(at, table)?;
        let nsub = node.identity.2;
        let len = if first { model::node_size_a(nsub) } else { model::node_size_b(nsub) };
        let len = usize::try_from(len).ok()?;
        add_extent(section, extents, at, len)?;
        if !writable(at, len) { return None; }
        nodes.try_reserve(1).ok()?;
        nodes.push(node);
        at = node.next;
    }
    Some(nodes)
}

impl Proof {
    /// The ordinary no-tracker path needs no new allocation. An outer
    /// resolver with an existing pending fix-up can recurse even when
    /// both chains are empty; bind that sealed root before dispatch.
    /// Tracked roots additionally prove both chains before mutation.
    pub(super) fn admit(base: usize, root: usize, count: usize,
        pending: impl FnOnce() -> Option<bool>) -> Option<Option<Self>> {
        let mut at = read::<usize>(root.checked_add(0x58)?)?;
        let mut tracked = false;
        for _ in 0..count {
            if at == 0 { return None; }
            let links = read::<[usize; 5]>(at.checked_add(0x50)?)?;
            tracked |= links[0] != 0 || links[1] != 0;
            at = links[4];
        }
        if at != 0 { return None; }
        if !tracked {
            if count == 0 || !pending()? { return Some(None); }
            return Some(Some(Self::capture(root, None, count)?));
        }
        Some(Some(Self::capture(root, Some(Table::live(base)?), count)?))
    }

    fn capture(root: usize, table: Option<Table>, count: usize) -> Option<Self> {
        if count == 0 || count >= MAX_CHAIN { return None; }
        let section = DispatchSection::read(root)?;
        let mut extents = Vec::new();
        add_extent(&section, &mut extents, root, 0x70)?;
        let mut occurrences = Vec::new();
        occurrences.try_reserve(count).ok()?;
        let mut at = read::<usize>(root.checked_add(0x58)?)?;
        for _ in 0..count {
            add_extent(&section, &mut extents, at, 0x78)?;
            let occurrence = if let Some(table) = table {
                let packet = Packet::read(at)?;
                let a = chain(&section, table, &mut extents, packet.links[0], true)?;
                let b = chain(&section, table, &mut extents, packet.links[1], false)?;
                at = packet.links[4];
                Occurrence { packet: PacketReceipt::Tracked(packet), a, b }
            } else {
                if read::<[usize;2]>(at+0x50)? != [0,0] { return None; }
                let next = read::<usize>(at+0x70)?;
                let packet = PacketReceipt::Pending {at,next};
                at = next;
                Occurrence { packet, a: Vec::new(), b: Vec::new() }
            };
            occurrences.push(occurrence);
        }
        if at != 0 { return None; }
        // Reject shared/cyclic heads and partial aliases across any
        // packets, A/B nodes, or the root itself.
        extents.sort_unstable();
        if extents.windows(2).any(|w| w[0].1 > w[1].0) || !section.current() {
            return None;
        }
        Some(Self { section, occurrences })
    }

    pub(super) fn current(&self, base: usize, index: usize, at: usize, phase: Phase) -> bool {
        let Some(occ) = self.occurrences.get(index) else { return false; };
        if !self.root_current() || occ.packet.at() != at || !occ.packet.current() {
            return false;
        }
        let nodes = match phase {
            Phase::Packet => return true,
            Phase::Resolve => &occ.a,
            Phase::Publish => &occ.b,
        };
        nodes.is_empty() || Table::live(base).is_some_and(|table| Self::current_nodes(table, nodes))
    }

    fn current_nodes(table: Table, nodes: &[Node]) -> bool {
        // The table can grow or move; its current entry must still name
        // the exact captured record. Do not substitute another record
        // with the same 16-bit texture ID.
        nodes.iter().all(|n| n.current(table))
    }

    fn nodes(&self, index: usize, phase: Phase) -> Option<&[Node]> {
        let occurrence = self.occurrences.get(index)?;
        match phase {
            Phase::Resolve => Some(&occurrence.a),
            Phase::Publish => Some(&occurrence.b),
            Phase::Packet => None,
        }
    }

    fn packet_current(&self, index: usize) -> bool {
        self.root_current() && self.occurrences.get(index)
            .is_some_and(|occ| occ.packet.current())
    }

    pub(super) fn root_current(&self) -> bool { self.section.current() }
}

// A nested fix-up dispatcher can establish its own occurrence without
// replacing the parent resolver's cursor. No Rust borrow or reference
// to the arena crosses an original callback.
struct Active { proof: Rc<Proof>, index: usize, phase: Phase, cursor: usize }
thread_local! {
    static ACTIVE: RefCell<Option<Active>> = const { RefCell::new(None) };
}
pub(super) struct WalkScope(Option<Active>);
impl WalkScope {
    pub(super) fn enter(proof: Option<&Rc<Proof>>, index: usize, phase: Phase) -> Self {
        Self(ACTIVE.with(|slot| slot.replace(proof.map(|p| Active {
            proof: Rc::clone(p), index, phase, cursor: 0
        }))))
    }
}
impl Drop for WalkScope {
    fn drop(&mut self) { ACTIVE.with(|slot| { slot.replace(self.0.take()); }); }
}

pub(crate) fn scoped() -> bool { ACTIVE.with(|slot| slot.borrow().is_some()) }

pub(crate) fn step(base: usize, phase: Phase, at: usize) -> bool {
    step_with_table(phase, at, || Table::live(base))
}

fn step_with_table(phase: Phase, at: usize, table: impl FnOnce() -> Option<Table>) -> bool {
    ACTIVE.with(|slot| {
        let mut active = slot.borrow_mut();
        let Some(a) = active.as_mut() else { return true; };
        if a.phase != phase || !a.proof.packet_current(a.index) { return false; }
        let Some(node) = a.proof.nodes(a.index, phase).and_then(|nodes| nodes.get(a.cursor)) else {
            return false;
        };
        if node.at != at || !table().is_some_and(|table| node.current(table)) { return false; }
        a.cursor += 1;
        true
    })
}

pub(crate) fn after(base: usize, phase: Phase, at: usize) -> bool {
    after_with_table(phase, at, || Table::live(base))
}

fn after_with_table(phase: Phase, at: usize, table: impl FnOnce() -> Option<Table>) -> bool {
    ACTIVE.with(|slot| {
        let active = slot.borrow();
        let Some(a) = active.as_ref() else { return true; };
        a.phase == phase && a.proof.packet_current(a.index)
            && a.cursor.checked_sub(1).and_then(|i| a.proof.nodes(a.index, phase)
                .and_then(|nodes| nodes.get(i))).is_some_and(|node|
                    node.at == at && table().is_some_and(|table| node.current(table)))
    })
}

pub(crate) fn end(phase: Phase) -> bool {
    ACTIVE.with(|slot| {
        let active = slot.borrow();
        let Some(a) = active.as_ref() else { return true; };
        a.phase == phase && a.proof.packet_current(a.index)
            && a.proof.nodes(a.index, phase).is_some_and(|nodes| nodes.len() == a.cursor)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(align(16))]
    #[derive(Clone, Copy)]
    struct Aligned([u64; 2]);

    struct Fixture {
        arena: Box<[Aligned; 4]>,
        storage: Vec<Aligned>,
        texture: Box<[u8; 0x43]>,
        record: Box<[u8; 0x84]>,
        entries: Box<[usize; 1]>,
        root: usize,
        start: usize,
        token: u64,
    }

    fn put<T: Copy>(at: usize, value: T) {
        unsafe { (at as *mut T).write_unaligned(value) }
    }

    impl Fixture {
        fn new(wrap: bool) -> Self {
            let mut f = Self {
                arena: Box::new([Aligned([0; 2]); 4]),
                storage: vec![Aligned([0; 2]); 0x1000 / 16],
                texture: Box::new([0; 0x43]),
                record: Box::new([0; 0x84]),
                entries: Box::new([0]),
                root: 0, start: if wrap { 0xfe0 } else { 0x100 }, token: 0,
            };
            let base = f.storage.as_mut_ptr() as usize;
            let arena = f.arena.as_mut_ptr() as usize;
            f.root = if wrap { base } else { base + 0x108 };
            f.token = (7u64 << 32) | f.start as u64;
            put(arena, base);
            put(arena + 8, 0x1000u32);
            put(arena + 0x20, f.token);
            put(arena + 0x30, 0x123usize);
            put(base + f.start, 0x240u32);
            put(f.root, arena);
            put(f.root + 8, f.token);
            put(f.root + 0x58, f.packet());
            put(f.packet() + 8, 0x1234usize);
            put(f.packet() + 0x20, 0x42u64);
            put(f.packet() + 0x50, f.a());
            put(f.packet() + 0x58, f.b());
            put(f.packet() + 0x60, 0x9876usize);
            put(f.packet() + 0x68, 0x4567usize);
            put(f.packet() + 0x70, f.second());
            let texture = f.texture.as_mut_ptr() as usize;
            put(texture + 0x12, 1u16);
            put(f.a() + 8, texture);
            put(f.b() + 8, texture);
            f.record[0x80] = 4;
            f.entries[0] = f.record.as_mut_ptr() as usize;
            f
        }
        fn packet(&self) -> usize { self.root + 0x70 }
        fn a(&self) -> usize { self.root + 0xe8 }
        fn b(&self) -> usize { self.root + 0x108 }
        fn second(&self) -> usize { self.root + 0x128 }
        fn table(&self) -> Table { Table { at: self.entries.as_ptr() as usize, count: 1 } }
        fn capture(&self) -> Option<Proof> { Proof::capture(self.root, Some(self.table()), 2) }
    }

    #[test]
    fn b193_sealed_graphics_proof_binds_wrapped_root_packets_and_both_record_identities() {
        for wrap in [false, true] {
            let mut f = Fixture::new(wrap);
            // Both chains can legitimately refer to the same texture,
            // but they must use distinct allocations and bit layouts.
            let proof = f.capture().expect("owned sealed root");
            assert!(proof.section.current());
            assert_eq!(proof.occurrences.len(), 2);
            assert_eq!(proof.occurrences[0].packet.at(), f.packet());
            assert!(matches!(&proof.occurrences[0].packet, PacketReceipt::Tracked(p) if p.serial == 0x42));
            assert_eq!(proof.occurrences[0].a[0].at, f.a());
            assert_eq!(proof.occurrences[0].b[0].at, f.b());
            assert!(Proof::current_nodes(f.table(), &proof.occurrences[0].a));
            assert!(Proof::current_nodes(f.table(), &proof.occurrences[0].b));
            // A changed usage payload is deliberately not copied or
            // frozen; the original resolver reads it in live order.
            put(f.a() + 0x10, 0x55u8);
            assert!(Proof::current_nodes(f.table(), &proof.occurrences[0].a));
            // Reused texture ID must not silently select another record.
            let mut replacement = Box::new([0u8; 0x84]);
            replacement[0x80] = 4;
            f.entries[0] = replacement.as_mut_ptr() as usize;
            assert!(!Proof::current_nodes(f.table(), &proof.occurrences[0].a));
            assert!(!Proof::current_nodes(f.table(), &proof.occurrences[0].b));
            // Rebound native list, serial, or root generation is detected.
            put(f.packet() + 8, 0x5678usize);
            assert!(!proof.occurrences[0].packet.current());
            put(f.packet() + 8, 0x1234usize);
            put(f.packet() + 0x20, 0x43u64);
            assert!(!proof.occurrences[0].packet.current());
            put(f.root + 8, f.token + (1 << 32));
            assert!(!proof.section.current());
        }
    }

    #[test]
    fn b193_scoped_walk_preserves_parent_occurrence_and_refuses_rebound_node() {
        let f = Fixture::new(false);
        let nested = Fixture::new(true);
        let proof = Rc::new(f.capture().unwrap());
        let inner = Rc::new(nested.capture().unwrap());
        assert!(!scoped());
        {
            let _scope = WalkScope::enter(Some(&proof), 0, Phase::Resolve);
            assert!(scoped());
            assert!(!end(Phase::Resolve));
            assert!(!step_with_table(Phase::Publish, f.a(), || Some(f.table())));
            assert!(step_with_table(Phase::Resolve, f.a(), || Some(f.table())));
            {
                let _nested = WalkScope::enter(Some(&inner), 0, Phase::Publish);
                assert!(step_with_table(Phase::Publish, nested.b(), || Some(nested.table())));
                assert!(after_with_table(Phase::Publish, nested.b(), || Some(nested.table())));
                assert!(end(Phase::Publish));
            }
            {
                let _untracked = WalkScope::enter(None, 0, Phase::Publish);
                assert!(!scoped());
            }
            assert!(after_with_table(Phase::Resolve, f.a(), || Some(f.table())));
            assert!(end(Phase::Resolve));
            put(f.a(), f.b());
            assert!(!after_with_table(Phase::Resolve, f.a(), || Some(f.table())));
        }
        assert!(!scoped());
    }

    #[test]
    fn b207_pending_only_dispatch_binds_sealed_topology_without_freezing_late_fields() {
        for wrap in [false,true] {
            let f=Fixture::new(wrap);
            put(f.packet()+0x50,[0usize;2]);
            assert!(matches!(Proof::admit(0,f.root,2,||Some(false)),Some(None)));
            let proof=Rc::new(Proof::admit(0,f.root,2,||Some(true)).unwrap().unwrap());
            assert!(proof.current(0,0,f.packet(),Phase::Resolve));
            assert!(proof.current(0,1,f.second(),Phase::Publish));
            {
                let _walk=WalkScope::enter(Some(&proof),0,Phase::Resolve);
                assert!(end(Phase::Resolve));
                // These are live reads by dispatch after the native
                // continuation, not a frozen tracker-node identity.
                put(f.root+0x18,[0x11usize,0x22]);
                put(f.packet()+0x60,[0x33usize,0x44]);
                put(f.packet()+0x20,0x55u64);
                assert!(end(Phase::Resolve));
                put(f.packet()+0x50,f.a());
                assert!(!end(Phase::Resolve));
                put(f.packet()+0x50,0usize);
                put(f.packet()+0x70,0usize);
                assert!(!end(Phase::Resolve));
                put(f.packet()+0x70,f.second());
                put(f.root+8,f.token+(1<<32));
                assert!(!end(Phase::Resolve));
                assert!(!proof.root_current());
            }
            assert!(Proof::admit(0,f.root,2,||Some(true)).is_none());
        }
        let f=Fixture::new(false);
        put(f.root+0x58,0usize);
        assert!(matches!(Proof::admit(0,f.root,0,||panic!("empty packet chain cannot resolve")),Some(None)));
    }

    #[test]
    fn b193_sealed_graphics_proof_refuses_cross_packet_alias_cycles_foreign_and_truncated_nodes() {
        for wrap in [false, true] {
            for case in 0..7 {
                let mut f = Fixture::new(wrap);
                let foreign = [0usize, f.texture.as_ptr() as usize, 0];
                match case {
                    0 => put(f.packet() + 0x58, f.a()),
                    1 => put(f.a(), f.a()),
                    2 => put(f.second() + 0x50, f.a()),
                    3 => put(f.packet() + 0x50, foreign.as_ptr() as usize),
                    4 => {
                        // Header is in range, but the 2048-entry payload
                        // would run beyond the sealed extent.
                        put(f.record.as_mut_ptr() as usize + 0x80, 2048u16);
                    }
                    5 => put(f.packet() + 0x70, f.packet()),
                    6 => put(f.root + 8, f.token + (1 << 32)),
                    _ => unreachable!(),
                }
                let before = f.storage.iter().map(|a| a.0).collect::<Vec<_>>();
                assert!(f.capture().is_none(), "case {case}, wrap {wrap}");
                assert_eq!(before, f.storage.iter().map(|a| a.0).collect::<Vec<_>>());
            }
        }
    }
}
