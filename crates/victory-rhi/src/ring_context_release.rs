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
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed}};
use crate::ring_arena_tagged::{Tagged, WAITER, cas, snapshot};

#[path = "ring_arena_lifecycle.rs"]
mod arena_lifecycle;
pub(super) fn configure_arena_slow_wait(base: usize, size: usize) {
    arena_lifecycle::configure_slow_wait(base, size);
}

// All consumers of the original fingerprints install first.
pub(super) fn install_arena_lifecycle(base: usize, size: usize) {
    arena_lifecycle::install(base, size);
}
pub(super) fn install_arena_reset(base: usize, size: usize) {
    arena_lifecycle::install_reset(base, size);
}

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

/// The native seal at 0x55ac2f0 records a circular section length
/// (including the leading four-byte header), advances the writer's
/// section start and publishes a sequence/offset token in the root.
/// 0x55ac400 advances the tagged reclaim frontier over released
/// headers, stopping at the first unreleased header (zero for this
/// still-recording section). The recording thread exclusively owns
/// start/cursor/sequence and the unpublished root until the seal.
#[derive(Clone, Copy)]
struct Section {
    base: usize,
    cap: usize,
    start: usize,
    cursor: usize,
    frontier: usize,
}

impl Section {
    fn read(arena: usize) -> Option<Self> {
        let base = read::<usize>(arena)?;
        let [cap, start, cursor, sequence] = read::<[u32; 4]>(arena.checked_add(8)?)?;
        let (cap, start, cursor) = (cap as usize, start as usize, cursor as usize);
        if base == 0 || cap >= 0x80000000 || start.checked_add(4)? > cap
            || cursor.checked_add(4)? > cap || start == cursor
            || read::<u32>(base.checked_add(start)?)? != 0
            || !writable(base.checked_add(start)?, 4)
        { return None; }
        base.checked_add(cap)?;
        // The original release publishes offset and generation together
        // through its 16-byte CAS. Read the aligned low qword atomically,
        // never combine separately sampled offset/generation values.
        let at = arena.checked_add(0x20)?;
        if at & 7 != 0 { return None; }
        read::<u64>(at)?;
        let tagged = unsafe { (&*(at as *const AtomicU64)).load(Acquire) };
        let frontier = tagged as u32 as usize;
        let age = sequence.wrapping_sub((tagged >> 32) as u32) as i32;
        if frontier.checked_add(4)? > cap || age < 0
            || ((age == 0) != (frontier == start))
        { return None; }
        let s = Self { base, cap, start, cursor, frontier };
        // Reclamation may advance toward this header but cannot enter
        // the current unsealed interval. This excludes impossible or
        // torn ownership states rather than guessing capacity credits.
        if frontier != start && s.distance(frontier) <= s.distance(cursor) {
            return None;
        }
        Some(s)
    }

    fn distance(&self, offset: usize) -> usize {
        if offset >= self.start { offset - self.start }
        else { self.cap - self.start + offset }
    }

    fn occupied(&self, at: usize, len: usize) -> Option<usize> {
        let offset = at.checked_sub(self.base)?;
        if at & 7 != 0 || offset.checked_add(len)? > self.cap { return None; }
        let d = self.distance(offset);
        (d >= 4 && d.checked_add(len)? <= self.distance(self.cursor)).then_some(d)
    }

    /// Only accept the native fast reservation or the immediate wrap
    /// branch of 0xa370. The latter requires strict room before the
    /// oldest outstanding header. Older releases can move the frontier
    /// toward our still-zero header, never back into this free interval.
    /// No parking/reset branch of 0xa370 is admitted by this proof.
    fn sideband(&self) -> Option<usize> {
        let next = self.base.checked_add(self.cursor)?.checked_add(7)? & !7;
        let offset = next.checked_sub(self.base)?;
        let end = offset.checked_add(0x7c)?;
        let at = if end <= self.cap
            && (self.frontier > end || self.cursor >= self.frontier) {
            next
        } else if end > self.cap && self.start < self.cursor
            && self.frontier <= self.start {
            let wrap = self.base.checked_add(7)? & !7;
            let wrap_end = wrap.checked_sub(self.base)?.checked_add(0x7c)?;
            if wrap_end >= self.frontier || wrap_end > self.cap { return None; }
            wrap
        } else { return None; };
        // The four-byte reservation suffix is the next section header
        // written by the caller's native seal, not usable packet space.
        if !writable(at, 0x7c) { return None; }
        Some(at)
    }
}

/// Prove the exact append reservation for the recording-owned packet
/// producer. Native close, dispatch and retirement share this section
/// geometry; a mapped null pointer alone cannot identify its tail.
/// No blocking branch of the original slow allocator is admitted.
pub(super) fn packet_reservation(list: usize, graphics: bool) -> Option<(usize, usize, u32)> {
    let path = if graphics { Path::Graphics } else { Path::Compute };
    let arena = list.checked_sub(path.arena())?;
    let ctx = list.checked_sub(path.offset())?;
    if read::<u8>(ctx.checked_add(0xc)?)? != 1 || arena & 15 != 0 {
        return None;
    }
    let s = Section::read(arena)?;
    if (s.base | s.start | s.cursor | s.frontier | s.cap) & 3 != 0 {
        return None;
    }
    let root = read::<usize>(arena.checked_add(0x40)?)?;
    let direct = s.base.checked_add(s.start)?.checked_add(4)?.checked_add(7)? & !7;
    let expected = if direct.checked_sub(s.base)?.checked_add(0x74)? <= s.cap {
        direct
    } else { s.base.checked_add(7)? & !7 };
    if root != expected || read::<usize>(root)? != arena || read::<u64>(root + 8)? != 0
        || !writable(root, 0x70) {
        return None;
    }
    let root_end = s.occupied(root, 0x70)?.checked_add(0x70)?;
    let packet_distance = |at| {
        let d = s.occupied(at, 0x78)?;
        (d >= root_end && writable(at, 0x78)).then_some(d)
    };
    let tail = read::<usize>(list.checked_add(0x58)?)?;
    if !writable(tail, 8) || read::<usize>(tail)? != 0 {
        return None;
    }
    if tail != root + 0x58 {
        let packet = tail.checked_sub(0x70)?;
        let d = packet_distance(packet)?;
        let first = read::<usize>(root + 0x58)?;
        let fd = packet_distance(first)?;
        let previous = read::<usize>(list + 0x60)?;
        if previous == root + 0x58 {
            if first != packet { return None; }
        } else {
            let predecessor = previous.checked_sub(0x70)?;
            let pd = packet_distance(predecessor)?;
            if first == packet || (fd.checked_add(0x78)? > d && d.checked_add(0x78)? > fd)
                || (first != predecessor && fd.checked_add(0x78)? > pd && pd.checked_add(0x78)? > fd)
            {
                return None;
            }
            if pd.checked_add(0x78)? > d && d.checked_add(0x78)? > pd {
                return None;
            }
            if read::<usize>(previous)? != packet { return None; }
        }
    }
    let at = s.sideband()?;
    // The newly replaced native slow branch is infrequent. Before
    // wrapping, prove the entire existing append chain is connected,
    // disjoint and bounded using the same pre-close audit. The fast
    // path retains the original exclusive writer's constant-size
    // root/previous/tail proof instead of rescanning all old packets
    // on every append.
    if at.checked_sub(s.base)? < s.cursor {
        sideband_ready(list, path, false)?;
    }
    let cursor = u32::try_from(at.checked_sub(s.base)?.checked_add(0x78)?).ok()?;
    Some((at, tail, cursor))
}

// Verify both unpublished chains against the same active section.
// The original producer and native seal/release retain authority over
// the actual reservation and the subsequent frontier publication.
fn sideband_ready(list: usize, path: Path, open: bool) -> Option<Option<usize>> {
    let arena = list.checked_sub(path.arena())?;
    let root = read::<usize>(list.checked_sub(path.packet())?)?;
    let section = Section::read(arena)?;
    section.sideband()?;
    audit_packet_chains(list, path, open, &section, root)
}

fn audit_packet_chains(list: usize, path: Path, open: bool, section: &Section, root: usize) -> Option<Option<usize>> {
    let arena = list.checked_sub(path.arena())?;
    if !writable(arena, path.arena() + 0x88) { return None; }
    if matches!(path, Path::Graphics) {
        list.checked_add(0x352c8)?;
        if !writable(list + 0x352b8, 16) { return None; }
    }
    let root_end = section.occupied(root, 0x70)?.checked_add(0x70)?;
    if read::<usize>(root)? != arena || read::<u64>(root + 8)? != 0
        || !writable(root, 0x70) { return None; }
    // Keep ordinary small jobs allocation-free. Larger packet chains
    // reserve bounded scratch fallibly before any native callback.
    let mut inline = [0usize; 16];
    let mut extra = Vec::<usize>::new();
    let mut count = 0usize;
    let mut last = None;
    for (head, tail, main) in [(root + 0x58, read::<usize>(list + 0x58)?, true),
        (list + 0x68, if open { read::<usize>(list + 0x70)? } else { 0 }, false)] {
        if !main && !open { break; }
        let mut field = head;
        let mut previous = 0;
        loop {
            let at = read::<usize>(field)?;
            if at == 0 {
                if field != tail || !writable(field, 8) { return None; }
                if main && previous != 0 && read::<usize>(list + 0x60)? != previous {
                    return None;
                }
                break;
            }
            let distance = section.occupied(at, 0x78)?;
            if count >= 4096 || distance < root_end
                || !writable(at, 0x78) || at + 0x70 == field
            { return None; }
            if count < inline.len() {
                inline[count] = distance;
            } else {
                if extra.is_empty() {
                    extra.try_reserve(inline.len() + 1).ok()?;
                    extra.extend_from_slice(&inline);
                } else { extra.try_reserve(1).ok()?; }
                extra.push(distance);
            }
            count += 1;
            if main { last = Some(at); }
            previous = field;
            field = at + 0x70;
        }
    }
    // Reject all aliasing, including cross-chain cycles, duplicate
    // packets and partially overlapping records, not just equal tails.
    let extents = if extra.is_empty() { &mut inline[..count] } else { extra.as_mut_slice() };
    extents.sort_unstable();
    if extents.windows(2).any(|w| w[0] + 0x78 > w[1]) { return None; }
    Some(last)
}

/// The original packet constructors can block on the arena's oldest
/// sealed section. Unlike the empty-root constructor, the current
/// unsealed section contains live packets and must never be reset.
/// Prove it can fit the reservation when all older sections retire,
/// then perform only the original wait-registration protocol.
pub(super) fn packet_park_reservation(list: usize, graphics: bool,
    mut before_cas: impl FnMut(usize), mut wait: impl FnMut(usize))
    -> Option<(usize, usize, u32)> {
    let path = if graphics { Path::Graphics } else { Path::Compute };
    let arena = list.checked_sub(path.arena())?;
    let ctx = list.checked_sub(path.offset())?;
    if !std::is_x86_feature_detected!("cmpxchg16b") || arena & 15 != 0
        || read::<u8>(ctx.checked_add(0xc)?)? != 1
        || !writable(arena, path.arena() + 0x88) { return None; }
    let s = Section::read(arena)?;
    if (s.base | s.start | s.cursor | s.frontier | s.cap) & 3 != 0
        || !writable(s.base, s.cap) { return None; }
    let sequence = read::<u32>(arena + 0x14)?;
    let root = read::<usize>(arena + 0x40)?;
    let direct = s.base.checked_add(s.start)?.checked_add(4)?.checked_add(7)? & !7;
    let expected = if direct.checked_sub(s.base)?.checked_add(0x74)? <= s.cap {
        direct
    } else { s.base.checked_add(7)? & !7 };
    if root != expected { return None; }
    // A parked producer may retain a deferred chain too. Audit both
    // connected, nonoverlapping chains before publishing the waiter.
    audit_packet_chains(list, path, true, &s, root)?;
    let tail = read::<usize>(list + 0x58)?;
    let handle = read::<usize>(arena + 0x30)?;
    if handle == 0 || handle == usize::MAX { return None; }
    // With the frontier at the active zero header, this must still be
    // a normal direct or wrap reservation. A section that has consumed
    // too much of its own arena cannot make progress by waiting for
    // older sections. Never enter native reset with this live root.
    Section { frontier: s.start, ..s }.sideband()?;
    let owner = read::<[u32; 4]>(arena + 8)?;
    if owner != [s.cap as u32, s.start as u32, s.cursor as u32, sequence] { return None; }
    let links = read::<[usize; 6]>(list + 0x58)?;
    let extra = if graphics { Some(read::<[usize; 2]>(list + 0x352b8)?) } else { None };
    let cell = arena + 0x20;
    let mut state = snapshot(cell);
    let mut registered = false;
    loop {
        if !registered && state.tag & WAITER != 0 { return None; }
        let classify = |state: Tagged| -> Option<Option<usize>> {
            let frontier = state.head as u32 as usize;
            let age = sequence.wrapping_sub((state.head >> 32) as u32) as i32;
            if frontier & 3 != 0 || frontier.checked_add(4)? > s.cap || age < 0
                || ((age == 0) != (frontier == s.start))
                || (frontier != s.start && s.distance(frontier) <= s.distance(s.cursor))
                || (age as usize).checked_mul(4)? > if s.start >= frontier {
                    s.start - frontier
                } else { s.cap - frontier + s.start }
            { return None; }
            Some(Section { frontier, ..s }.sideband())
        };
        match classify(state) {
            Some(Some(at)) => {
                if state.tag & WAITER != 0 {
                    if registered { std::process::abort(); }
                    return None;
                }
                let cursor = (at - s.base + 0x78) as u32;
                return Some((at, tail, cursor));
            }
            Some(None) => {
                before_cas(cell);
                let observed = cas(cell, state, state.parked());
                if observed != state {
                    state = observed;
                    continue;
                }
                registered = true;
                wait(handle);
                // This is the original recording writer's context.
                // Waiting does not hand its unpublished chains to
                // anyone. Confirm that lifetime before any append.
                if read::<u8>(ctx + 0xc) != Some(1)
                    || read::<usize>(arena) != Some(s.base)
                    || read::<[u32; 4]>(arena + 8) != Some(owner)
                    || read::<usize>(arena + 0x30) != Some(handle)
                    || read::<usize>(arena + 0x40) != Some(root)
                    || read::<u32>(s.base + s.start) != Some(0)
                    || read::<[usize; 2]>(root) != Some([arena, 0])
                    || read::<[usize; 6]>(list + 0x58) != Some(links)
                    || read::<usize>(tail) != Some(0)
                    || extra.is_some_and(|v| read::<[usize; 2]>(list + 0x352b8) != Some(v))
                { std::process::abort(); }
                state = snapshot(cell);
            }
            None => {
                if registered { std::process::abort(); }
                return None;
            }
        }
    }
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
    let packet = sideband_ready(list, path, open)?;
    if open {
        open_packet(list, packet?, cache_owner)?;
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
        (0x55ac2f0, 0x5a, 0x88d54727b37fde69),
        (0x55ac400, 0x177, 0xac0222cde9ad52c1),
        (0xa370, 0x261, 0xd735d27e8d4bf99d),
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
            (0x4e8a560, 0xd3, 0x6ae4b2f068cc1007),
            (0x7210, 0x58, 0x9080bc3e33930de4),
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
            (0x4e89e00, 0xc7, 0x4010c4138c71d543),
            (0x10e070, 0x3f, 0x9df7c9069e003a8c),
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
        .into_iter().chain(arena_lifecycle::summary()).reduce(|a, b| a + "; " + &b)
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
            let base = storage.as_mut_ptr() as usize;
            let root = base + 8;
            let table = Table::test_table(node, 2, 0x100000, 0x1000);
            nodes[0x10 / 8] = 0x100000;
            nodes[0x18 / 8] = u64::MAX - 1;
            nodes[0x20 / 8] = 1;
            nodes[0x40 / 8] = ctx as u64;
            nodes[0x48 / 8] = 0x100100;
            context[(0x12200) / 8] = (list + 0x80) as u64;
            unsafe { ((ctx + 0xc) as *mut u8).write(1) };
            put(ctx + 0x12198, 0x1111);
            put(arena, base);
            put(arena + 8, 0x1000);
            put(arena + 0x10, 0x78);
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
        fn root(&self) -> usize { read::<usize>(self.list() - self.path.packet()).unwrap() }
        fn open(&mut self, separate_ref: bool) -> usize {
            let list = self.list();
            let root = self.root();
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
            put(list - self.path.arena() + 0x10, 0xf0);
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
                    assert_eq!(read_word(0x58), f.root() + 0x58);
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
                let root = f.root();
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
            let root = f.root();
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
        put(list - path.arena() + 0x10, 0x1e0);
        (f, packet, first, second)
    }

    #[test]
    fn b161_job_final_preserves_deferred_chain_and_original_close_splice_order() {
        for path in [Path::Graphics, Path::Compute] {
            let (f, packet, first, second) = deferred_fixture(path);
            let (list, ctx, node) = (f.list(), f.ctx(), f.node());
            let root = f.root();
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
                    5 => put(list - path.arena() + 0x10, 0xf0),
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

    // Model the original recording-side section metadata exactly. The
    // test's native callbacks stand in for the fingerprinted title
    // helpers; never run the title or any GPU code.
    fn late_section(path: Path, wrapped: bool) -> (Fixture, usize) {
        let mut f = Fixture::new(path);
        let base = f.storage.as_ptr() as usize;
        let list = f.list();
        let arena = list - path.arena();
        let root = base + 0xd08;
        put(root, arena);
        put(list - path.packet(), root);
        put(list + 0x58, root + 0x58);
        let packet = f.open(true);
        put(arena + 8, (0xd00usize << 32) | 0x1000);
        put(arena + 0x10, (4usize << 32) | if wrapped { 0x200 } else { 0xfe0 });
        // Older section sequence 3, still unretired. It can advance
        // to current start/sequence 4 but not beyond its zero header.
        put(arena + 0x20, (3usize << 32) | if wrapped { 0x900 } else { 0x200 });
        (f, packet)
    }

    #[test]
    fn b163_job_final_admits_native_immediate_wrap_and_keeps_section_token_unsealed() {
        for path in [Path::Graphics, Path::Compute] {
            let (f, packet) = late_section(path, false);
            let (list, ctx, node) = (f.list(), f.ctx(), f.node());
            let arena = list - path.arena();
            let base = f.storage.as_ptr() as usize;
            let root = f.root();
            let result = relinquish(Some(f.table), list, path, 0,
                |n, a, open| n == node && a == 0x2222 && open,
                |l| {
                    // Older dispatch finishes concurrently. Native
                    // reclamation stops at our still-unsealed header.
                    put(arena + 0x20, (4usize << 32) | 0xd00);
                    put(l + 0x48, 0);
                    let target = f.table.node_for_pointer(read::<usize>(l + 0x18).unwrap()).unwrap();
                    assert_eq!(ring_owner_release::release(Some(f.table), ctx, target,
                        || panic!("unexpected close fallback")), 0);
                    put(l + 0x18, 0);
                },
                |c, n| {
                    assert_eq!(ring_owner_release::release(Some(f.table), c, n,
                        || panic!("unexpected release fallback")), 1);
                },
                |l| {
                    assert_eq!(read::<usize>(l + 0x80), Some(node));
                    let s = Section::read(arena).unwrap();
                    // The original 0xa370 direct wrap branch reserves
                    // 0x7c; its packet producer consumes only 0x78.
                    assert_eq!(s.sideband(), Some(base));
                    put(packet + 0x70, base);
                    put(base, 1);
                    unsafe { ((arena + 0x10) as *mut u32).write_unaligned(0x78) };
                    put(l + 0x58, base + 0x70);
                }, || panic!("unexpected original"));
            assert_eq!(result, root);
            assert_eq!(read::<u32>(base + 0xd00), Some(0));
            assert_eq!(read::<u64>(root + 8), Some(0));
            assert_eq!(read::<usize>(packet + 0x70), Some(base));
            assert_eq!(read::<u32>(arena + 0x10), Some(0x78));
            // Caller still owns the native circular seal and future
            // dispatcher retirement; no new token was fabricated.
            assert_eq!(read::<u64>(arena + 0x20), Some((4u64 << 32) | 0xd00));
        }
    }

    #[test]
    fn b163_job_final_wrapped_deferred_packets_stay_inside_current_section() {
        for path in [Path::Graphics, Path::Compute] {
            let (f, packet) = late_section(path, true);
            let (list, ctx, node) = (f.list(), f.ctx(), f.node());
            let base = f.storage.as_ptr() as usize;
            let arena = list - path.arena();
            let first = base + 0xf00;
            let second = base + 0x80;
            put(first + 0x70, second);
            put(list + 0x68, first);
            put(list + 0x70, second + 0x70);
            let result = relinquish(Some(f.table), list, path, 0,
                |n, a, open| n == node && a == 0x2222 && open,
                |l| {
                    put(l + 0x48, 0);
                    // Original Close appends the high then low extent.
                    put(packet + 0x70, first);
                    put(l + 0x60, first + 0x70);
                    put(l + 0x58, second + 0x70);
                    put(l + 0x68, 0);
                    put(l + 0x70, l + 0x68);
                    assert_eq!(ring_owner_release::release(Some(f.table), ctx, node,
                        || panic!("unexpected close fallback")), 0);
                    put(l + 0x18, 0);
                },
                |c, n| {
                    assert_eq!(ring_owner_release::release(Some(f.table), c, n,
                        || panic!("unexpected release fallback")), 1);
                },
                |l| {
                    let marker = Section::read(arena).unwrap().sideband().unwrap();
                    assert_eq!(marker, base + 0x200);
                    assert_eq!(read::<usize>(l + 0x58), Some(second + 0x70));
                    put(second + 0x70, marker);
                    put(marker, 1);
                    unsafe { ((arena + 0x10) as *mut u32).write_unaligned(0x278) };
                }, || panic!("unexpected original"));
            assert_eq!(result, f.root());
            assert_eq!(read::<usize>(packet + 0x70), Some(first));
            assert_eq!(read::<usize>(first + 0x70), Some(second));
            assert_eq!(read::<usize>(second + 0x70), Some(base + 0x200));
            assert_eq!(read::<u64>(f.root() + 8), Some(0));
        }
    }

    #[test]
    fn b163_job_final_refuses_blocking_wrap_old_extent_and_stale_section_before_close() {
        for path in [Path::Graphics, Path::Compute] {
            for case in 0..10 {
                let (f, packet) = late_section(path, case >= 5);
                let list = f.list();
                let arena = list - path.arena();
                let base = f.storage.as_ptr() as usize;
                match case {
                    0 => put(arena + 0x20, (3usize << 32) | 0x7c), // exact boundary, native wait
                    1 => put(arena + 0x20, (3usize << 32) | 0x40), // no room
                    2 => put(arena + 0x20, (5usize << 32) | 0xd00), // stale sequence
                    3 => put(base + 0xd00, 0x200), // already sealed
                    4 => put(f.root() + 8, (4usize << 32) | 0xd00), // already tokenized
                    5 => put(arena + 0x20, (3usize << 32) | 0x200), // frontier at cursor
                    6 => put(arena + 0x20, (3usize << 32) | 0x100), // frontier in active extent
                    7 => {
                        put(list + 0x68, base + 0x900); // older allocation
                        put(list + 0x70, base + 0x970);
                    },
                    8 => {
                        put(list + 0x68, packet + 8); // overlap
                        put(list + 0x70, packet + 0x78);
                    },
                    9 => {
                        put(list + 0x68, base + 0xfe8); // crosses physical end
                        put(list + 0x70, base + 0x1058);
                    },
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
