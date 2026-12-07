//! Original context-owned ring reference release. This entry is called
//! only at the title's existing release sites, never as a pressure probe.
//! Last reference transfers the node to the context's pending retire
//! chain; neither the fence token nor allocator pool is released here.
use super::{
    Mode, Site,
    shadow::{self, Shadow},
    tramp::{Jump, ShadowSite},
    tracker_close::{read, writable},
};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

const BLOCK_BASE: usize = 0x75DF1B8;
const TABLE: usize = 0x75DF1C0;
const COUNT: usize = 0x75DF1C8;
const SIZE: usize = 0x75DF1CC;
const STRIDE: usize = 0x58;
const REFS: usize = 0x20;
const OWNER: usize = 0x40;
const NEXT: usize = 0x38;
const RETIRE_TAIL: usize = 0x12200;
const RETIRE_COUNT: usize = 0x12208;
const HEADS: [usize; 2] = [0x12780 + 0x80, 0x12300 + 0x80];
const IN_USE: u64 = u64::MAX - 1;
const MAX_CHAIN: usize = 4096;

static SITE: Shadow = Shadow::new("RING_OWNER_RELEASE", ShadowSite {
    site: Site {
        name: "RING_OWNER_RELEASE",
        rva: 0x4DA9F80,
        expected: &[0x8b, 0x42, 0x20, 0xff, 0xc8, 0x89, 0x42, 0x20],
    },
    insns: &[&[0x8b, 0x42, 0x20], &[0xff, 0xc8]],
    jump: Jump::Near5,
});
static BASE: AtomicUsize = AtomicUsize::new(0);
static NONFINAL: AtomicU64 = AtomicU64::new(0);
static LAST: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
pub(super) struct Table {
    start: usize,
    pub(super) count: usize,
    backing: usize,
    block: usize,
}
impl Table {
    #[cfg(test)]
    pub(super) fn test_table(start: usize, count: usize, backing: usize, block: usize) -> Self {
        Self { start, count, backing, block }
    }

    pub(super) fn live(base: usize) -> Option<Self> {
        if base == 0 { return None; }
        let t = Self {
            start: read(base.checked_add(TABLE)?)?,
            count: read::<u32>(base.checked_add(COUNT)?)? as usize,
            backing: read(base.checked_add(BLOCK_BASE)?)?,
            block: read::<u32>(base.checked_add(SIZE)?)? as usize,
        };
        t.valid().then_some(t)
    }
    fn valid(self) -> bool {
        self.start != 0 && self.start % 8 == 0 && self.backing != 0
            && self.count != 0 && self.block != 0
            && self.count.checked_mul(STRIDE).and_then(|n| self.start.checked_add(n)).is_some()
            && self.count.checked_mul(self.block).and_then(|n| self.backing.checked_add(n)).is_some()
    }
    pub(super) fn node(self, at: usize) -> Option<()> {
        let delta = at.checked_sub(self.start)?;
        if delta % STRIDE != 0 || delta / STRIDE >= self.count { return None; }
        let expected = self.backing.checked_add((delta / STRIDE).checked_mul(self.block)?)?;
        (read::<usize>(at.checked_add(0x10)?)? == expected).then_some(())
    }
    /// The original pointer-release adapter translates an address
    /// within ring backing to its descriptor, not a descriptor pointer.
    pub(super) fn node_for_pointer(self, pointer: usize) -> Option<usize> {
        if !self.valid() { return None; }
        let index = pointer.checked_sub(self.backing)?.checked_div(self.block)?;
        if index >= self.count { return None; }
        let at = self.start.checked_add(index.checked_mul(STRIDE)?)?;
        self.node(at)?;
        Some(at)
    }
}

/// Validate the actual pending chain, not merely a writable arbitrary
/// tail pointer. The packet builder initializes one of the embedded
/// head fields; the last-reference path advances the tail to node+0x38.
fn tail_matches_head(t: Table, ctx: usize, node: usize, tail: usize, count: u32, off: usize) -> bool {
    let count = count as usize;
    if count >= t.count || count > MAX_CHAIN { return false; }
    let matches = || -> Option<bool> {
        let mut field = ctx.checked_add(off)?;
        for _ in 0..count {
            let at = read::<usize>(field)?;
            if at == node { return Some(false); }
            t.node(at)?;
            if read::<u32>(at + REFS)? != 0 || read::<usize>(at + OWNER)? != 0
                || read::<u64>(at + 0x18)? != IN_USE {
                return Some(false);
            }
            field = at.checked_add(NEXT)?;
        }
        Some(field == tail && read::<usize>(field)? == 0)
    };
    matches() == Some(true)
}
fn tail_matches(t: Table, ctx: usize, node: usize, tail: usize, count: u32) -> bool {
    HEADS.into_iter().filter(|&off| tail_matches_head(t, ctx, node, tail, count, off)).count() == 1
}

enum Release {
    Nonfinal { node: usize, refs: u32 },
    Last { ctx: usize, node: usize, tail: usize, count: u32 },
}

/// The title's existing caller owns this context and the node's reference
/// mutation. No additional locks or callbacks are taken. Unknown
/// ownership or queue state is refused before the first write.
fn prepare(t: Table, ctx: usize, node: usize) -> Option<Release> {
    if ctx == 0 || !t.valid() { return None; }
    ctx.checked_add(HEADS[0] + 8)?;
    t.node(node)?;
    if read::<usize>(node + OWNER)? != ctx
        || read::<u64>(node + 0x18)? != IN_USE
        || read::<[usize; 2]>(node)? != [0, 0]
        || !writable(node + REFS, 4) {
        return None;
    }
    let refs = read::<u32>(node + REFS)?;
    match refs {
        0 => None,
        2.. => Some(Release::Nonfinal { node, refs: refs - 1 }),
        1 => {
            let tail = read::<usize>(ctx + RETIRE_TAIL)?;
            let count = read::<u32>(ctx + RETIRE_COUNT)?;
            if read::<usize>(node + NEXT)? != 0
                || !tail_matches(t, ctx, node, tail, count)
                || !writable(node + OWNER, 8)
                || !writable(tail, 8)
                || !writable(ctx + RETIRE_TAIL, 12) {
                return None;
            }
            Some(Release::Last { ctx, node, tail, count: count.checked_add(1)? })
        }
    }
}

pub(super) fn can_release_final(t: Table, ctx: usize, node: usize, head: usize) -> bool {
    can_release_after_close(t, ctx, node, head, false)
}

/// The actual outer allocator drops exactly one previous bump reference.
/// A nonfinal decrement has no pending-chain effect; the final branch
/// requires the exact current class's pending-chain identity.
pub(super) fn can_rotate_release(t:Table,ctx:usize,node:usize,head:usize)->bool {
    match prepare(t,ctx,node) {
        Some(Release::Nonfinal {..})=>true,
        Some(Release::Last {..})=>can_release_final(t,ctx,node,head),
        None=>false,
    }
}

/// The genuine open-list close may first drop one reference to this
/// same node. Prove both decrements and the eventual last-reference
/// publication before allowing either one. No reference is reserved
/// or modified here.
pub(super) fn can_release_after_close(t: Table, ctx: usize, node: usize, head: usize, first: bool) -> bool {
    let refs = if first { 2 } else { 1 };
    let plan = prepare(t, ctx, node);
    if !matches!((&plan, first),
        (Some(Release::Nonfinal { refs: 1, .. }), true) | (Some(Release::Last { .. }), false))
        || read::<u32>(node + REFS) != Some(refs) { return false; }
    let Some(tail) = read::<usize>(ctx + RETIRE_TAIL) else { return false; };
    let Some(count) = read::<u32>(ctx + RETIRE_COUNT) else { return false; };
    read::<usize>(node + NEXT) == Some(0)
        && tail_matches(t, ctx, node, tail, count)
        && head.checked_sub(ctx).is_some_and(|off| HEADS.contains(&off)
            && tail_matches_head(t, ctx, node, tail, count, off))
        && writable(node + OWNER, 8)
        && writable(tail, 8)
        && writable(ctx + RETIRE_TAIL, 12)
}

pub(super) fn release(
    table: Option<Table>, ctx: usize, node: usize,
    original: impl FnOnce() -> u8,
) -> u8 {
    let Some(plan) = table.and_then(|t| prepare(t, ctx, node)) else {
        FALLBACK.fetch_add(1, Relaxed);
        return original();
    };
    // SAFETY: the original caller owns the live context/node; all writes
    // were bounded before mutation. Match original order and return byte.
    unsafe {
        match plan {
            Release::Nonfinal { node, refs } => {
                ((node + REFS) as *mut u32).write_unaligned(refs);
                NONFINAL.fetch_add(1, Relaxed);
                0
            }
            Release::Last { ctx, node, tail, count } => {
                ((node + REFS) as *mut u32).write_unaligned(0);
                ((node + OWNER) as *mut usize).write_unaligned(0);
                (tail as *mut usize).write_unaligned(node);
                ((ctx + RETIRE_TAIL) as *mut usize).write_unaligned(node + NEXT);
                ((ctx + RETIRE_COUNT) as *mut u32).write_unaligned(count);
                LAST.fetch_add(1, Relaxed);
                1
            }
        }
    }
}

extern "win64" fn replace(ctx: usize, node: usize) -> u8 {
    let original: extern "win64" fn(usize, usize) -> u8 =
        unsafe { std::mem::transmute(SITE.original()) };
    release(Table::live(BASE.load(Relaxed)), ctx, node, || original(ctx, node))
}

pub(super) fn install(base: usize, size: usize) {
    if Mode::of(SITE.name) != Mode::On || base == 0 || base.checked_add(size).is_none()
        || SIZE + 4 > size { return; }
    // Verify the entire release leaf, pointer-to-node adapter, and
    // graphics/compute packet builder tails, not just the entry prefix.
    fn checked<const N: usize>(base: usize, size: usize, at: usize, hash: u64) -> bool {
        at.checked_add(N).is_some_and(|end| end <= size)
            && base.checked_add(at).and_then(read::<[u8; N]>)
                .is_some_and(|b| super::ring_outer::fingerprint(&b) == hash)
    }
    if !checked::<0x35>(base, size, 0x4da9f80, 0x64152ec2fec07a34)
        || !checked::<0x25>(base, size, 0x4da9f50, 0x9d73e7d2452de1b9)
        || !checked::<0x41>(base, size, 0x4e8a5cd, 0x79722bc3bf2b5dde)
        || !checked::<0x41>(base, size, 0x4e89e66, 0xbda2af7e9bdf2fcd) {
        eprintln!("VIctory: ring owner release original retained (dependency mismatch)");
        return;
    }
    BASE.store(base, Relaxed);
    let _ = shadow::install_replacement(base, size, &SITE, replace as *const () as usize);
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    SITE.stats.installed.load(Relaxed).then(|| format!(
        "title ring owner release: nonfinal={} pending_retire={} original_fallback={}",
        NONFINAL.load(Relaxed), LAST.load(Relaxed), FALLBACK.load(Relaxed)))
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Fixture { ctx: Vec<u64>, nodes: Vec<u64>, table: Table }
    impl Fixture {
        fn new(head: usize) -> Self {
            let mut ctx = vec![0u64; 0x12808 / 8];
            let mut nodes = vec![0u64; 4 * STRIDE / 8];
            let table = Table {
                start: nodes.as_mut_ptr() as usize, count: 4,
                backing: 0x100000, block: 0x1000,
            };
            let c = ctx.as_mut_ptr() as usize;
            ctx[RETIRE_TAIL / 8] = (c + head) as u64;
            for i in 0..4 {
                let b = i * STRIDE / 8;
                nodes[b + 0x10 / 8] = (table.backing + i * table.block) as u64;
                nodes[b + 0x18 / 8] = IN_USE;
                nodes[b + REFS / 8] = (7u64 << 32) | 1;
                nodes[b + OWNER / 8] = c as u64;
                nodes[b + 0x48 / 8] = 0x12345678;
            }
            Self { ctx, nodes, table }
        }
        fn ctx(&self) -> usize { self.ctx.as_ptr() as usize }
        fn node(&self, i: usize) -> usize { self.table.start + i * STRIDE }
        fn run(&mut self, i: usize) -> u8 {
            release(Some(self.table), self.ctx(), self.node(i), || panic!("unexpected original"))
        }
        fn get(&self, i: usize, off: usize) -> u64 { self.nodes[(i * STRIDE + off) / 8] }
    }

    #[test]
    fn b157_owner_release_exact_nonfinal_and_last_refs_preserve_allocator_chain() {
        for head in HEADS {
            let mut f = Fixture::new(head);
            f.nodes[REFS / 8] += 1;
            let before = f.ctx.clone();
            let mut expected = f.nodes.clone();
            expected[REFS / 8] -= 1;
            assert_eq!(f.run(0), 0);
            assert_eq!(f.ctx, before);
            assert_eq!(f.nodes, expected);
            assert_eq!(f.run(0), 1);
            assert_eq!(f.ctx[head / 8], f.node(0) as u64);
            assert_eq!(f.ctx[RETIRE_TAIL / 8], (f.node(0) + NEXT) as u64);
            assert_eq!(f.ctx[RETIRE_COUNT / 8], 1);
            expected[REFS / 8] -= 1;
            expected[OWNER / 8] = 0;
            assert_eq!(f.nodes, expected);
            assert_eq!(f.run(1), 1);
            assert_eq!(f.get(0, NEXT), f.node(1) as u64);
            assert_eq!(f.ctx[RETIRE_COUNT / 8], 2);
            assert_eq!(f.ctx[RETIRE_TAIL / 8], (f.node(1) + NEXT) as u64);
            assert_eq!(f.get(0, 0x18), IN_USE);
            assert_eq!(f.get(1, 0x18), IN_USE);
            assert_eq!(f.get(0, 0x48), 0x12345678);
            assert_eq!(f.get(1, 0x48), 0x12345678);
        }
    }

    #[test]
    fn b157_owner_release_unknown_owner_tail_and_duplicate_ref_fall_back_atomically() {
        for case in 0..9 {
            let mut f = Fixture::new(HEADS[0]);
            match case {
                0 => f.nodes[OWNER / 8] = 0,
                1 => f.nodes[REFS / 8] &= 0xffffffff00000000,
                2 => f.nodes[0x18 / 8] = 123,
                3 => f.nodes[0x10 / 8] += 1,
                4 => f.nodes[0] = 1,
                5 => f.ctx[RETIRE_TAIL / 8] = f.node(3) as u64,
                6 => f.ctx[RETIRE_COUNT / 8] = 1,
                7 => f.nodes[NEXT / 8] = f.node(1) as u64,
                8 => { assert_eq!(f.run(0), 1); },
                _ => unreachable!(),
            }
            let before = (f.ctx.clone(), f.nodes.clone());
            let mut calls = 0;
            assert_eq!(release(Some(f.table), f.ctx(), f.node(0), || {
                calls += 1; 42
            }), 42, "case {case}");
            assert_eq!(calls, 1);
            assert_eq!((f.ctx, f.nodes), before, "case {case}");
        }
    }
}
