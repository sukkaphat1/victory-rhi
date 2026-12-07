//! Levels on demand: host copies of title textures that take the card's
//! memory level by level, as the title holds the levels.
//!
//! The title places a texture's whole chain of levels in its address space
//! and holds only some of them: the smallest first, at the start of the
//! texture's memory. The memory of the larger ones is either not mapped,
//! or belongs to the next texture, which the title packs where they would
//! be (run 188). A host copy was a committed texture: every level of it
//! took the card's memory from the first upload on. Run 189's accounting
//! line counted 2.2 to 3.0 GB of 4.3 to 5.5 GB of host copies in levels
//! whose title memory was not mapped, on some 1,600 copies; with about
//! 2.2 to 3.1 GB of render targets that filled the card, and textures
//! that needed a new host copy waited for room (the main character's face
//! among them, runs 188 and 189).
//!
//! The experimental reserved-resource path preserves native mip numbering.
//! Mapping reserves complete tile groups (including packed tails) before
//! publication. An immutable upload and its actual completion fence prove
//! initialized coverage; mapping alone does not prove initialized data.
//! Idle, exclusively owned textures may retire unused complete mip groups;
//! their leases remain charged until the exact unmap fence completes.
//! The ordinary committed path remains the fallback. Reserved admission is
//! blocked until all descriptor consumers, partial writes and fallback
//! contracts are validated. Array geometry is supported by the allocator,
//! but array texture admission and upload coverage are not yet supported.

use std::ffi::c_void;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

use crate::host::host;

/// The card's tile: 64 KiB.
const TILE: u64 = 64 << 10;

/// Tiles in one heap of the pool (64 MiB). The largest level given is a
/// 4096x4096 one of one byte a texel: 256 tiles.
const HEAP_TILES: u32 = 1024;
// Preserve a small, physically reusable lane in already committed heaps.
// No heap is preallocated for this reserve, and mandatory writers retain
// priority over it. Keep this reserve modest relative to the 64 MiB
// occurrence-wide pressure-relief bound.
const RECOVERY_TILES: u32 = 256;
const RECOVERY_BYTES: u64 = RECOVERY_TILES as u64 * TILE;
const MAX_GROUP_PARTS: usize = 16;
const MAX_GROUP_TILES: u32 = HEAP_TILES * MAX_GROUP_PARTS as u32;

/// Since the start, or now: such textures alive; the bytes all their
/// levels would take; the bytes of the tiles given to them; the bytes of
/// the pool's heaps; such textures made in all; levels given; calls of
/// `UpdateTileMappings`; their microseconds; heaps given back to the card;
/// uploads that left a held level without tiles (the card had no room, or
/// no heap could be had); uploads recorded again for such a level.
pub(crate) static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
/// Successfully constructed descriptor pins with exact completed source
/// coverage. Counts publication opportunities, not shader invocations.
pub(crate) static SAMPLEABLE_PINS: AtomicU64 = AtomicU64::new(0);

/// Whether textures are made this way: the switch
/// (`VICTORY_LEVELS_ON_DEMAND=1`; off by default), and a card that reads
/// zeros from, and drops writes to, levels without memory (tiled resources
/// tier 2).
pub(crate) fn requested() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LEVELS_ON_DEMAND").is_some_and(|v| v == "1"))
}

fn sparse_capable(requested: bool, policy: bool, safe_views: bool, tier: Option<i32>) -> bool {
    requested && policy && safe_views && tier.is_some_and(|tier| tier >= 2)
}

pub(crate) fn sparse_policy_enabled() -> bool {
    requested() && virtual_streaming() && crate::descriptor::host::reserved_view_admission()
        && !crate::host::two_queues::on()
}

/// Never initialize the host from a descriptor/resource lock. Do not cache
/// "unsupported" merely because no native device has been created yet.
pub(crate) fn wanted() -> bool {
    if !sparse_policy_enabled() { return false; }
    let Some(host) = crate::host::host_made() else { return false; };
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: a plain query into a struct of its own size.
        let asked = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        let tier = options.TiledResourcesTier.0;
        let on = sparse_capable(requested(), virtual_streaming(), crate::descriptor::host::reserved_view_admission(),
            asked.ok().map(|_| tier));
        tracing::info!(
            tier,
            on,
            floor_kb = floor() >> 10,
            "host copies of title textures take the card's memory level by level (VICTORY_LEVELS_ON_DEMAND=1)"
        );
        on
    })
}

/// A globally unavailable experiment leaves the baseline ordinary path
/// unchanged. When sparse admission is possible, individual unsupported
/// resources must retain their original mip numbering.
pub(crate) fn ordinary_full_fallback() -> bool {
    wanted()
}

fn parse_floor(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(1 << 20, |kb| kb.max(64).saturating_mul(1024))
}

/// The bytes from which a texture is made this way: a megabyte, or
/// `VICTORY_LEVELS_MIN_KB`. (The accounting of run 189: the levels not
/// held are 1.9 MB a copy on some 1,600 copies; a 512x512 texture has six
/// tiles at most, and most of the calls for nothing.)
pub(crate) fn floor() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| parse_floor(std::env::var("VICTORY_LEVELS_MIN_KB").ok().as_deref()))
}

/// The bytes of tiles allocated or awaiting safe return: the card's
/// memory they hold (`resource.rs` `room` counts it with the other copies).
pub(crate) fn given_total() -> u64 {
    STATS[2].load(Ordering::Relaxed)
}

/// Fixed bitmap for a 64 MiB heap. A landed return must not allocate
/// bookkeeping memory, even when the heap is maximally fragmented.
#[derive(Clone, Debug, PartialEq, Eq)]
struct FreeTiles {
    words: [u64; HEAP_TILES as usize / 64],
}

impl FreeTiles {
    fn full() -> Self {
        Self { words: [u64::MAX; HEAP_TILES as usize / 64] }
    }

    #[cfg(test)]
    fn from_runs(runs: &[(u32, u32)]) -> Self {
        let mut free = Self { words: [0; HEAP_TILES as usize / 64] };
        for &(start, count) in runs {
            free.set(start, count, true);
        }
        free
    }

    fn count(&self) -> u32 {
        self.words.iter().map(|word| word.count_ones()).sum()
    }

    fn next_bit(&self, start: u32, free: bool) -> u32 {
        if start >= HEAP_TILES { return HEAP_TILES; }
        for (i, &word) in self.words.iter().enumerate().skip((start / 64) as usize) {
            let mut bits = if free { word } else { !word };
            if i == (start / 64) as usize {
                bits &= u64::MAX << (start % 64);
            }
            if bits != 0 { return i as u32 * 64 + bits.trailing_zeros(); }
        }
        HEAP_TILES
    }

    fn runs(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        let mut cursor = 0;
        std::iter::from_fn(move || {
            let start = self.next_bit(cursor, true);
            if start == HEAP_TILES { return None; }
            let end = self.next_bit(start, false);
            cursor = end;
            Some((start, end - start))
        })
    }

    fn overlaps(&self, start: u32, count: u32) -> bool {
        self.next_bit(start, true) < start + count
    }

    // Validate and mark a range in scratch ownership bits. Checking the
    // existing bits before setting also rejects overlapping input runs.
    fn claim_disjoint(&mut self, start: u32, count: u32) -> bool {
        if count == 0 || start.checked_add(count).is_none_or(|end| end > HEAP_TILES)
            || self.overlaps(start, count) { return false; }
        self.set(start, count, true);
        true
    }

    fn set(&mut self, start: u32, count: u32, free: bool) {
        let end = start + count;
        debug_assert!(count != 0 && end <= HEAP_TILES);
        for i in start / 64..=(end - 1) / 64 {
            let low = start.saturating_sub(i * 64);
            let high = (end - i * 64).min(64);
            let mask = (u64::MAX << low) & (u64::MAX >> (64 - high));
            let word = &mut self.words[i as usize];
            if free { *word |= mask; } else { *word &= !mask; }
        }
    }
}

/// One heap of the pool with exact free-tile ownership.
struct Heap<B> {
    heap: B,
    free: FreeTiles,
    // A landed return could not detach this exact empty heap because
    // its caller was reserving tiles or had no release slot. Recheck
    // on the next completion; acquiring a lease cancels the request.
    auto_retire: bool,
}

// SAFETY: a heap of the device, named only in queue and device calls, which
// any thread may make; its free runs are plain numbers behind `POOL`'s lock.
unsafe impl Send for Heap<ID3D12Heap> {}

impl<B> Heap<B> {
    fn free_tiles(&self) -> u32 {
        self.free.count()
    }
}

/// The pool's heaps by place; a place is empty after its heap went back to
/// the card (a texture names its heaps by place).
struct TilePool<B> {
    heaps: Vec<Option<Heap<B>>>,
    pending: Vec<PendingRuns>,
    // Never reuse allocation identities, including across heap slot reuse.
    next_lease: u64,
    live: std::collections::HashMap<u64, TileLease>,
    // Exact reservation ledger under POOL. Budget admission must not
    // walk every texture's leases on every new tile request.
    live_bytes: u64,
    pending_bytes: u64,
    // A settled required recovery owns the optional allocation lane
    // until its retry has reserved or refused real physical tiles.
    recovery_active: bool,
    quiescent_recovery_active: bool,
    // Native creation may block in the driver. Only one growth operation
    // may be outstanding; existing free ranges remain accessible.
    growth_in_flight: bool,
    // Detached native owners are still charged until their Release
    // returns. They cannot authorize new growth or supply free tiles.
    retiring_heaps: usize,
    auto_retire_pending: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecoveryLane { Settled, Quiescent }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeapGrant { Existing(usize, u32), Fresh(u32) }

#[derive(Clone, Debug, PartialEq, Eq)]
struct TileLease {
    id: u64,
    index: usize,
    runs: Vec<(u32, u32)>,
}

struct PendingRuns {
    index: usize,
    runs: Vec<(u32, u32)>,
    after: u64,
}

impl<B> TilePool<B> {
    fn new() -> Self {
        Self { heaps: Vec::new(), pending: Vec::new(), next_lease: 1,
            live: std::collections::HashMap::new(), live_bytes: 0, pending_bytes: 0,
            recovery_active: false, quiescent_recovery_active: false, growth_in_flight: false,
            retiring_heaps: 0, auto_retire_pending: false }
    }

    fn begin_recovery(&mut self) -> bool {
        if self.recovery_active { return false; }
        self.recovery_active = true;
        true
    }

    fn end_recovery(&mut self) {
        self.recovery_active = false;
    }

    fn begin_quiescent_recovery(&mut self) -> bool {
        if self.optional_paused() { return false; }
        self.quiescent_recovery_active = true;
        true
    }

    fn end_quiescent_recovery(&mut self) {
        self.quiescent_recovery_active = false;
    }

    fn optional_paused(&self) -> bool {
        self.recovery_active || self.quiescent_recovery_active
    }

    fn admits_recovery_lane(&self, required: bool, lane: Option<RecoveryLane>) -> bool {
        // Legacy required GPU writes must not be starved. They retain
        // their existing priority; optional work cannot steal the retry.
        match lane {
            Some(RecoveryLane::Settled) => self.recovery_active,
            Some(RecoveryLane::Quiescent) => self.quiescent_recovery_active && !self.recovery_active,
            None => required || !self.optional_paused(),
        }
    }

    fn space(&self, count: u32, partial: bool) -> Option<(usize, u32)> {
        self.space_with_policy(count, partial, false)
    }

    fn space_with_policy(&self, count: u32, partial: bool, pack: bool) -> Option<(usize, u32)> {
        let mut full: Option<(usize, u32)> = None;
        let mut best = None;
        for (index, heap) in self.heaps.iter().enumerate() {
            let free = heap.as_ref().map_or(0, Heap::free_tiles);
            if free >= count {
                if !pack { return Some((index, count)); }
                // Fill the most occupied heap that can satisfy the
                // request. Preserve emptier heaps for large groups or
                // eventual whole-heap retirement.
                if full.is_none_or(|(_, prior)| free < prior) {
                    full = Some((index, free));
                }
                if free == count { break; }
                continue;
            }
            if partial && free > best.map_or(0, |(_, n)| n) {
                best = Some((index, free));
            }
        }
        full.map(|(index, _)| (index, count)).or(best)
    }

    fn free_tiles(&self) -> u64 {
        self.heaps.iter().flatten().map(|h| u64::from(h.free_tiles())).sum()
    }

    fn space_for(&self, count: u32, partial: bool, pack: bool, preserve: bool) -> Option<(usize, u32)> {
        let count = if preserve {
            recovery_allocation_count(self.free_tiles(), count, partial, true)?
        } else { count };
        self.space_with_policy(count, partial, pack)
    }

    fn growth_grant(&self, count: u32, partial: bool, pack: bool, preserve: bool,
        required: bool, lane: Option<RecoveryLane>) -> Option<HeapGrant> {
        if !self.admits_recovery_lane(required, lane) { return None; }
        if let Some((index, grant)) = self.space_for(count, partial, pack, preserve) {
            return Some(HeapGrant::Existing(index, grant));
        }
        // The current creator may finish publishing the heap that was
        // already admitted. A new native allocation must wait/refuse.
        if self.retiring_heaps != 0 && !self.growth_in_flight { return None; }
        let grant = if preserve {
            recovery_allocation_count(self.free_tiles().saturating_add(u64::from(HEAP_TILES)),
                count, partial, true)?
        } else { count };
        Some(HeapGrant::Fresh(grant))
    }

    // Include pending fence returns and in-progress reservations. The
    // public mapped-byte counter does not include the latter until a
    // complete group is issued.
    fn reserved_bytes(&self) -> u64 {
        self.live_bytes.saturating_add(self.pending_bytes)
    }

    // One coherent accounting domain, captured under the pool lock.
    // Live includes prepared reservations and mapping-flight leases;
    // pending includes returned leases still waiting for a fence.
    // These are owned heap bytes, not sampled physical residency.
    #[cfg(any(test, feature = "diagnostics"))]
    fn memory_snapshot(&self) -> Option<[u64; 4]> {
        // A detached heap is neither usable capacity nor a pending
        // tile return. Do not publish an incomplete partition.
        if self.retiring_heaps != 0 || self.growth_in_flight { return None; }
        let capacity = (self.heaps.iter().flatten().count() as u64)
            .checked_mul(u64::from(HEAP_TILES) * TILE)?;
        let free = self.free_tiles().checked_mul(TILE)?;
        (self.live_bytes.checked_add(self.pending_bytes)?.checked_add(free)? == capacity)
            .then_some([capacity, self.live_bytes, self.pending_bytes, free])
    }

    #[cfg(test)]
    fn ledger_matches(&self) -> bool {
        let bytes = |runs: &[(u32, u32)]| runs.iter()
            .map(|&(_, count)| u64::from(count) * TILE).sum::<u64>();
        self.live_bytes == self.live.values().map(|lease| bytes(&lease.runs)).sum::<u64>()
            && self.pending_bytes == self.pending.iter().map(|pending| bytes(&pending.runs)).sum::<u64>()
    }

    fn take_runs(&mut self, index: usize, count: u32) -> Option<TileLease> {
        let h = self.heaps.get_mut(index)?.as_mut()?;
        if count == 0 || h.free_tiles() < count { return None; }
        let live_bytes = self.live_bytes.checked_add(u64::from(count) * TILE)?;
        let id = self.next_lease;
        let next_id = id.checked_add(1)?;
        // Reserve a future pending slot for every live lease. Returning
        // an issued owner must never require growing the pending vector.
        self.live.try_reserve(1).ok()?;
        self.pending.try_reserve(self.live.len().checked_add(1)?).ok()?;
        let mut runs = Vec::new();
        let mut left = count;
        for (start, tiles) in h.free.runs() {
            if left == 0 { break; }
            let part = tiles.min(left);
            runs.try_reserve(1).ok()?;
            runs.push((start, part));
            left -= part;
        }
        if left != 0 { return None; }
        // The exact ledger has its own immutable copy. Complete all
        // fallible preparation before changing free bits or lease identity.
        let mut ledger_runs = Vec::new();
        ledger_runs.try_reserve_exact(runs.len()).ok()?;
        ledger_runs.extend_from_slice(&runs);
        for &(start, part) in &runs { h.free.set(start, part, false); }
        h.auto_retire = false;
        self.next_lease = next_id;
        let lease = TileLease { id, index, runs };
        self.live.insert(id, TileLease { id, index, runs: ledger_runs });
        self.live_bytes = live_bytes;
        Some(lease)
    }

    fn return_lease_into(&mut self, lease: TileLease, after: u64, finished: u64,
        released: &mut [Option<B>]) -> (u64, u64) {
        if self.live.get(&lease.id) != Some(&lease) || !self.valid_return(lease.index, &lease.runs) {
            tracing::warn!(id = lease.id, "refusing stale or mismatched texture tile lease");
            return (0, 0);
        }
        let bytes = lease.runs.iter().map(|r| u64::from(r.1) * TILE).sum::<u64>();
        self.live_bytes = self.live_bytes.checked_sub(bytes).expect("live tile accounting");
        self.live.remove(&lease.id);
        self.return_validated(lease.index, lease.runs, after, finished, bytes, released)
    }

    #[cfg(test)]
    fn return_lease(&mut self, lease: TileLease, after: u64, finished: u64) -> (u64, u64) {
        let mut released = [None];
        let result = self.return_lease_into(lease, after, finished, &mut released);
        drop(released);
        self.finish_retirement(result.1 as usize);
        result
    }

    // Reject malformed, duplicate, and already pending returns before changing
    // accounting or making physical memory available to another texture.
    fn valid_return(&self, index: usize, runs: &[(u32, u32)]) -> bool {
        self.valid_return_except(index, runs, None)
    }

    fn valid_return_except(&self, index: usize, runs: &[(u32, u32)], except: Option<usize>) -> bool {
        let Some(Some(heap)) = self.heaps.get(index) else { return false; };
        if runs.is_empty() { return false; }
        // One fixed-size scratch bitmap combines free and pending
        // ownership, avoiding a scan of all pending ranges for every
        // fragmented run. The actual ledger is untouched on refusal.
        let mut unavailable = heap.free.clone();
        for (at, pending) in self.pending.iter().enumerate() {
            if Some(at) == except || pending.index != index { continue; }
            for &(start, count) in &pending.runs {
                if !unavailable.claim_disjoint(start, count) { return false; }
            }
        }
        runs.iter().all(|&(start, count)| unavailable.claim_disjoint(start, count))
    }

    // Release only wholly free heaps, never heaps with outstanding returns.
    // Return the native owners so their destruction can run outside POOL.
    #[cfg(test)]
    fn trim_idle(&mut self) -> Vec<B> {
        self.trim_idle_limit(usize::MAX)
    }

    #[cfg(test)]
    fn trim_idle_limit(&mut self, limit: usize) -> Vec<B> {
        self.trim_idle_inner(limit, false)
    }

    #[cfg(test)]
    fn trim_idle_for_recovery(&mut self, limit: usize) -> Vec<B> {
        self.trim_idle_inner(limit, true)
    }

    #[cfg(test)]
    fn trim_idle_inner(&mut self, limit: usize, recovery: bool) -> Vec<B> {
        let mut released = Vec::new();
        while released.len() < limit {
            let mut slots: [Option<B>; 16] = std::array::from_fn(|_| None);
            let count = self.trim_idle_into(&mut slots, limit - released.len(), recovery);
            released.extend(slots.into_iter().flatten());
            self.finish_retirement(count);
            if count == 0 { break; }
        }
        released
    }

    // A bounded batch is sufficient for both periodic trim and the
    // two-heap mandatory relief allowance. Drop COM owners outside POOL.
    fn trim_idle_into<const N: usize>(&mut self, slots: &mut [Option<B>; N],
        limit: usize, recovery: bool) -> usize {
        self.trim_into(slots, limit, recovery, false)
    }

    fn trim_auto_into<const N: usize>(&mut self, slots: &mut [Option<B>; N]) -> usize {
        if !self.auto_retire_pending || self.optional_paused() { return 0; }
        let count = self.trim_into(slots, N, false, true);
        // Reuse and explicit trims can remove a marked owner. Avoid a
        // full heap scan on ordinary ticks without a deferred request.
        self.auto_retire_pending = self.heaps.iter().flatten().any(|h| h.auto_retire);
        count
    }

    fn trim_into<const N: usize>(&mut self, slots: &mut [Option<B>; N],
        limit: usize, recovery: bool, automatic: bool) -> usize {
        if (recovery && !self.recovery_active) || (!recovery && self.optional_paused()) {
            return 0;
        }
        let mut count = 0;
        let active = if automatic { self.heaps.iter().flatten().count() } else { 0 };
        let mut free_slots = slots.iter_mut().filter(|slot| slot.is_none());
        for (index, slot) in self.heaps.iter_mut().enumerate() {
            if count == limit.min(N) { break; }
            if automatic && active.saturating_sub(count) <= 1 { break; }
            if slot.as_ref().is_some_and(|h| h.free_tiles() == HEAP_TILES && (!automatic || h.auto_retire))
                && !self.pending.iter().any(|p| p.index == index)
                && !self.live.values().any(|lease| lease.index == index)
            {
                let Some(out) = free_slots.next() else { break; };
                *out = Some(slot.take().unwrap().heap);
                count += 1;
            }
        }
        self.retiring_heaps += count;
        count
    }

    fn finish_retirement(&mut self, count: usize) {
        self.retiring_heaps = self.retiring_heaps.checked_sub(count).expect("retiring heap ownership");
    }

    // Return (bytes reclaimed, empty heaps released).
    #[cfg(test)]
    fn return_runs(&mut self, index: usize, runs: Vec<(u32, u32)>, after: u64, finished: u64) -> (u64, u64) {
        if !self.valid_return(index, &runs) {
            tracing::warn!(index, "refusing invalid texture tile return");
            return (0, 0);
        }
        let bytes = runs.iter().map(|r| u64::from(r.1) * TILE).sum();
        let mut released = [None];
        let result = self.return_validated(index, runs, after, finished, bytes, &mut released);
        drop(released);
        self.finish_retirement(result.1 as usize);
        result
    }

    fn return_validated(&mut self, index: usize, runs: Vec<(u32, u32)>,
        after: u64, finished: u64, bytes: u64, released: &mut [Option<B>]) -> (u64, u64) {
        if after > finished {
            self.pending_bytes = self.pending_bytes.checked_add(bytes).expect("pending tile accounting");
            self.pending.push(PendingRuns { index, runs, after });
            return (0, 0);
        }
        (bytes, u64::from(self.free_now(index, &runs, released)))
    }

    #[cfg(test)]
    fn reclaim(&mut self, finished: u64) -> (u64, u64) {
        let mut released: [Option<B>; 16] = std::array::from_fn(|_| None);
        let result = self.reclaim_into(finished, &mut released);
        drop(released);
        self.finish_retirement(result.1 as usize);
        result
    }

    fn reclaim_into(&mut self, finished: u64, released: &mut [Option<B>]) -> (u64, u64) {
        let mut reclaimed = (0, 0);
        // Returns from different threads need not have ordered boundaries.
        let mut at = 0;
        while at < self.pending.len() {
            // Completion callers can flush a full stack batch and
            // resume. An allocator uses an empty slice intentionally:
            // reclaim every landed range for immediate reuse.
            if !released.is_empty() && released.last().is_some_and(Option::is_some) {
                break;
            }
            if self.pending[at].after > finished {
                at += 1;
                continue;
            }
            // A refused return must retain its charged pending owner.
            // Validate before removing it, ignoring only this exact slot.
            let pending = &self.pending[at];
            if !self.valid_return_except(pending.index, &pending.runs, Some(at)) {
                tracing::warn!(index = pending.index, "refusing inconsistent pending texture tile return");
                at += 1;
                continue;
            }
            let ready = self.pending.swap_remove(at);
            let bytes = ready.runs.iter().map(|r| u64::from(r.1) * TILE).sum::<u64>();
            self.pending_bytes = self.pending_bytes.checked_sub(bytes).expect("pending tile accounting");
            let (bytes, heaps) = self.return_validated(ready.index, ready.runs, ready.after, finished, bytes, released);
            reclaimed.0 += bytes;
            reclaimed.1 += heaps;
        }
        reclaimed
    }

    fn free_now(&mut self, index: usize, runs: &[(u32, u32)], released: &mut [Option<B>]) -> bool {
        let Some(Some(h)) = self.heaps.get_mut(index) else {
            return false;
        };
        for &(from, tiles) in runs { h.free.set(from, tiles, true); }
        let all_free = h.free_tiles() == HEAP_TILES;
        if all_free && !self.optional_paused() && self.heaps.iter().flatten().count() > 1
            && !self.pending.iter().any(|p| p.index == index)
            && !self.live.values().any(|lease| lease.index == index) {
            // Never drop a native owner under POOL, and never allocate
            // a retirement record after the exact tile return. If the
            // caller's bounded batch is full, leave real free capacity.
            if let Some(out) = released.iter_mut().find(|slot| slot.is_none()) {
                *out = Some(self.heaps[index].take().unwrap().heap);
                self.retiring_heaps += 1;
                return true;
            }
            self.heaps[index].as_mut().unwrap().auto_retire = true;
            self.auto_retire_pending = true;
        }
        false
    }
}

static POOL: std::sync::LazyLock<Mutex<TilePool<ID3D12Heap>>> =
    std::sync::LazyLock::new(|| Mutex::new(TilePool::new()));
static HEAP_RELEASED: std::sync::Condvar = std::sync::Condvar::new();

#[test]
fn cpu_b136_inconsistent_pending_return_stays_charged_and_fragmented_overlap_refuses() {
    let mut pool = TilePool::new();
    pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::full() }));
    let lease = pool.take_runs(0, 128).unwrap();
    assert_eq!(pool.return_lease(lease, 7, 6), (0, 0));
    // Fault-injection: a conflicting free bit must not cause the
    // pending owner to disappear or produce completion credit.
    pool.heaps[0].as_mut().unwrap().free.set(64, 1, true);
    assert_eq!(pool.reclaim(7), (0, 0));
    assert_eq!(pool.pending.len(), 1);
    assert_eq!(pool.pending_bytes, 128 * TILE);
    assert!(pool.memory_snapshot().is_none());
    pool.heaps[0].as_mut().unwrap().free.set(64, 1, false);
    assert_eq!(pool.reclaim(7), (128 * TILE, 0));
    assert_eq!(pool.memory_snapshot(), Some([1024*TILE, 0, 0, 1024*TILE]));

    let mut scratch = FreeTiles::from_runs(&[]);
    assert!(scratch.claim_disjoint(63, 66));
    assert!(!scratch.claim_disjoint(128, 2));
    assert!(!scratch.claim_disjoint(u32::MAX, 2));
    assert!(!scratch.claim_disjoint(0, 0));
    assert!(scratch.claim_disjoint(129, HEAP_TILES - 129));
    assert!(scratch.claim_disjoint(0, 63));
    assert_eq!(scratch, FreeTiles::full());
}

#[test]
fn cpu_b132_bitmap_preserves_exact_fragmented_lease_and_pending_ownership() {
    let mut bits = FreeTiles::full();
    assert_eq!(std::mem::size_of::<FreeTiles>(), 128);
    bits.set(63, 66, false);
    assert_eq!(bits.runs().collect::<Vec<_>>(), [(0, 63), (129, 895)]);
    assert!(!bits.overlaps(63, 66));
    assert!(bits.overlaps(62, 2));
    bits.set(64, 64, true);
    assert_eq!(bits.runs().collect::<Vec<_>>(), [(0, 63), (64, 64), (129, 895)]);
    bits.set(63, 66, true);
    assert_eq!(bits, FreeTiles::full());

    let mut pool = TilePool::new();
    pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::full() }));
    let leases: Vec<_> = (0..HEAP_TILES).map(|_| pool.take_runs(0, 1).unwrap()).collect();
    assert_eq!(pool.free_tiles(), 0);
    let capacity = pool.pending.capacity();
    assert!(capacity >= HEAP_TILES as usize);
    let mut odd = Vec::new();
    for (i, lease) in leases.into_iter().enumerate() {
        if i % 2 == 0 {
            assert_eq!(pool.return_lease(lease, 7, 6), (0, 0));
        } else {
            odd.push(lease);
        }
    }
    assert_eq!(pool.pending.capacity(), capacity);
    assert_eq!(pool.free_tiles(), 0);
    assert_eq!(pool.reclaim(6), (0, 0));
    assert_eq!(pool.reclaim(7), (512 * TILE, 0));
    assert_eq!(pool.heaps[0].as_ref().unwrap().free.runs().count(), 512);
    let fragmented = pool.take_runs(0, 512).unwrap();
    assert_eq!(fragmented.runs.len(), 512);
    assert!(fragmented.runs.iter().enumerate().all(|(i, &r)| r == (2 * i as u32, 1)));
    assert_eq!(pool.free_tiles(), 0);
    assert_eq!(pool.return_lease(fragmented, 0, 0), (512 * TILE, 0));
    for lease in odd {
        assert_eq!(pool.return_lease(lease, 0, 0), (TILE, 0));
    }
    assert_eq!(pool.heaps[0].as_ref().unwrap().free, FreeTiles::full());
    assert!(pool.ledger_matches());
    assert_eq!(pool.memory_snapshot(), Some([1024 * TILE, 0, 0, 1024 * TILE]));
}

/// Diagnostics must not wait behind a native heap allocation. Missing
/// or inconsistent samples are explicitly invalid, never assumed empty.
#[cfg(feature = "diagnostics")]
pub(crate) fn pool_memory_snapshot() -> Option<[u64; 4]> {
    POOL.try_lock().ok()?.memory_snapshot()
}

fn recovery_allocation_count(free: u64, count: u32, partial: bool, preserve: bool) -> Option<u32> {
    if count == 0 { return None; }
    if !preserve { return Some(count); }
    let usable = free.saturating_sub(u64::from(RECOVERY_TILES));
    let grant = u64::from(count).min(usable) as u32;
    (grant != 0 && (partial || grant == count)).then_some(grant)
}

#[test]
fn cpu_b95_optional_pool_capacity_preserves_landed_recovery_tiles() {
    let mut pool = TilePool::new();
    pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
    let (_, n) = pool.space_for(HEAP_TILES, true, true, true).unwrap();
    assert_eq!(n, HEAP_TILES - RECOVERY_TILES);
    assert!(pool.space_for(HEAP_TILES, false, true, true).is_none());
    let optional = pool.take_runs(0, n).unwrap();
    assert!(pool.space_for(1, true, true, true).is_none());
    let required = pool.take_runs(0, RECOVERY_TILES).unwrap();
    assert_eq!(pool.return_lease(optional, 5, 4), (0, 0));
    assert!(pool.space_for(1, true, true, true).is_none());
    assert_eq!(pool.reclaim(5).0, u64::from(n)*TILE);
    assert_eq!(pool.space_for(n, true, true, true), Some((0, n-RECOVERY_TILES)));
    assert_eq!(pool.space_for(n, false, true, false), Some((0,n)));
    assert_eq!(pool.return_lease(required, 0, 0).0, RECOVERY_BYTES);
    assert!(pool.ledger_matches());
}

#[test]
fn cpu_b196_heap_growth_revalidates_landed_runs_and_recovery_lane() {
    let mut pool = TilePool::new();
    pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::full() }));
    let prior = pool.take_runs(0, HEAP_TILES).unwrap();
    let prior_id = prior.id;
    assert_eq!(pool.return_lease(prior, 9, 8), (0, 0));
    // Before native growth, the unfinished return cannot fund this request.
    assert_eq!(pool.growth_grant(HEAP_TILES, true, true, true, false, None),
        Some(HeapGrant::Fresh(HEAP_TILES - RECOVERY_TILES)));
    assert_eq!(pool.growth_grant(HEAP_TILES, false, true, true, false, None), None);

    // While CreateHeap is outside POOL, recovery can acquire its lane
    // and the actual fence can return the exact physical runs.
    assert!(pool.begin_quiescent_recovery());
    assert!(pool.begin_recovery());
    assert_eq!(pool.reclaim(8), (0, 0));
    assert_eq!(pool.reclaim(9), (u64::from(HEAP_TILES) * TILE, 0));
    assert_eq!(pool.growth_grant(HEAP_TILES, true, true, true, false, None), None);
    assert_eq!(pool.growth_grant(HEAP_TILES, false, true, false, false,
        Some(RecoveryLane::Quiescent)), None);
    assert_eq!(pool.growth_grant(HEAP_TILES, false, true, false, false,
        Some(RecoveryLane::Settled)), Some(HeapGrant::Existing(0, HEAP_TILES)));
    assert_eq!(pool.growth_grant(HEAP_TILES, false, true, false, true, None),
        Some(HeapGrant::Existing(0, HEAP_TILES)));

    pool.end_recovery();
    pool.end_quiescent_recovery();
    let Some(HeapGrant::Existing(index, count)) =
        pool.growth_grant(HEAP_TILES, true, true, true, false, None) else {
        panic!("landed range should replace unnecessary heap creation");
    };
    let lease = pool.take_runs(index, count).unwrap();
    assert!(lease.id > prior_id);
    assert_eq!(pool.free_tiles(), u64::from(RECOVERY_TILES));
    assert!(pool.ledger_matches());
}

#[test]
fn cpu_b197_heap_retirement_retains_charge_and_releases_outside_pool() {
    struct NativeProbe {
        drops: Arc<AtomicU32>,
        pool: Option<std::sync::Weak<Mutex<TilePool<NativeProbe>>>>,
    }
    impl Drop for NativeProbe {
        fn drop(&mut self) {
            if let Some(pool) = self.pool.as_ref().and_then(std::sync::Weak::upgrade) {
                let pool = pool.try_lock().expect("native release must not hold POOL");
                assert_eq!(pool.retiring_heaps, 1);
                assert!(pool.heaps[0].is_none());
                assert!(pool.memory_snapshot().is_none());
            }
            self.drops.fetch_add(1, Ordering::Relaxed);
        }
    }
    let drops = Arc::new(AtomicU32::new(0));
    let pool = Arc::new(Mutex::new(TilePool::new()));
    let mut held = pool.lock().unwrap();
    for watch in [true, false] {
        held.heaps.push(Some(Heap { auto_retire: false,
            heap: NativeProbe { drops: drops.clone(), pool: watch.then(|| Arc::downgrade(&pool)) },
            free: FreeTiles::full(),
        }));
    }
    let returned = held.take_runs(0, HEAP_TILES).unwrap();
    let stale = returned.clone();
    let other = held.take_runs(1, HEAP_TILES).unwrap();
    let mut released = [None];
    assert_eq!(held.return_lease_into(returned, 9, 8, &mut released), (0, 0));
    assert_eq!(held.reclaim_into(8, &mut released), (0, 0));
    assert!(released[0].is_none());
    assert_eq!(held.retiring_heaps, 0);
    assert_eq!(held.reclaim_into(9, &mut released), (u64::from(HEAP_TILES)*TILE, 1));
    assert_eq!(held.retiring_heaps, 1);
    assert_eq!(drops.load(Ordering::Relaxed), 0);
    assert_eq!(held.free_tiles(), 0);
    assert_eq!(held.growth_grant(1, false, true, false, true, None), None);
    assert!(held.memory_snapshot().is_none());
    assert!(held.live.contains_key(&other.id));
    drop(held);
    drop(released);
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    let mut held = pool.lock().unwrap();
    // Even after the native drop, the pool must acknowledge this exact
    // detached owner before it can grant new native capacity.
    assert_eq!(held.growth_grant(1, false, true, false, true, None), None);
    held.finish_retirement(1);
    assert_eq!(held.growth_grant(1, false, true, false, true, None), Some(HeapGrant::Fresh(1)));
    held.heaps[0] = Some(Heap { auto_retire: false, heap: NativeProbe { drops: drops.clone(), pool: None }, free: FreeTiles::full() });
    let new = held.take_runs(0, HEAP_TILES).unwrap();
    assert_ne!(new.id, stale.id);
    let mut released = [None];
    assert_eq!(held.return_lease_into(stale, 9, 9, &mut released), (0, 0));
    assert!(released[0].is_none());
    assert!(held.live.contains_key(&new.id));
    assert!(held.ledger_matches());
}

#[test]
fn cpu_b197_recovery_reuses_landed_ranges_and_limits_native_retirement() {
    let mut pool = TilePool::new();
    for heap in 1u8..=4 {
        pool.heaps.push(Some(Heap { auto_retire: false, heap, free: FreeTiles::full() }));
    }
    let live = pool.take_runs(0, HEAP_TILES).unwrap();
    let pending = pool.take_runs(1, HEAP_TILES).unwrap();
    let landed = pool.take_runs(2, HEAP_TILES).unwrap();
    let mut released = [None; 2];
    assert!(pool.begin_recovery());
    assert_eq!(pool.return_lease_into(pending, 10, 8, &mut released), (0, 0));
    assert_eq!(pool.return_lease_into(landed, 9, 8, &mut released), (0, 0));
    assert_eq!(pool.reclaim_into(9, &mut released), (u64::from(HEAP_TILES)*TILE, 0));
    assert_eq!(released, [None, None]);
    assert_eq!(pool.trim_idle_into(&mut released, 2, false), 0);
    assert_eq!(pool.trim_idle_into(&mut released, 1, true), 1);
    assert_eq!(released, [Some(3), None]);
    assert_eq!(pool.retiring_heaps, 1);
    assert_eq!(pool.growth_grant(HEAP_TILES, false, true, false, false,
        Some(RecoveryLane::Settled)), Some(HeapGrant::Existing(3, HEAP_TILES)));
    let retry = pool.take_runs(3, HEAP_TILES).unwrap();
    assert_eq!(pool.growth_grant(1, false, true, false, false,
        Some(RecoveryLane::Settled)), None);
    assert_eq!(pool.trim_idle_into(&mut released, 1, true), 0);
    assert_eq!(released[0].take(), Some(3));
    pool.finish_retirement(1);
    assert_eq!(pool.reclaim_into(10, &mut released), (u64::from(HEAP_TILES)*TILE, 0));
    assert_eq!(pool.growth_grant(HEAP_TILES, false, true, false, false,
        Some(RecoveryLane::Settled)), Some(HeapGrant::Existing(1, HEAP_TILES)));
    assert!(pool.live.contains_key(&live.id));
    assert!(pool.live.contains_key(&retry.id));
    // Allocation-side reclaim can keep an exact landed heap for reuse;
    // if it is not reused, the next completion retires only that heap,
    // even without global pressure. Reuse cancels its deferred request.
    pool.end_recovery();
    assert_eq!(pool.return_lease_into(retry, 0, 0, &mut []), (u64::from(HEAP_TILES)*TILE, 0));
    assert!(pool.heaps[3].as_ref().unwrap().auto_retire);
    let reused = pool.take_runs(3, HEAP_TILES).unwrap();
    assert!(!pool.heaps[3].as_ref().unwrap().auto_retire);
    assert_eq!(pool.trim_auto_into(&mut released), 0);
    assert_eq!(pool.return_lease_into(reused, 0, 0, &mut []), (u64::from(HEAP_TILES)*TILE, 0));
    assert!(pool.begin_recovery());
    assert_eq!(pool.trim_auto_into(&mut released), 0);
    pool.end_recovery();
    assert_eq!(pool.trim_auto_into(&mut released), 1);
    assert_eq!(released[0].take(), Some(4));
    assert!(pool.heaps[1].is_some());
    pool.finish_retirement(1);
    assert!(pool.ledger_matches());
}

/// Exclusive optional-allocation priority, not a budget bypass or a
/// promise of available memory. No pool lock survives acquisition.
/// Settled recovery outranks recording-time quiescent recovery. Neither
/// can revoke a lease already reserved by the other.
pub(crate) struct RecoveryCapacity {
    lane: RecoveryLane,
}

// Mirror the authoritative pool lane for admission checks that must not
// acquire POOL while holding an unrelated staging/queue mutex. Already
// admitted optional work can finish; no new speculative allocation
// should be admitted while this occurrence prepares its required copy.
static RECOVERY_ACTIVE: AtomicBool = AtomicBool::new(false);

pub(crate) fn optional_allocation_paused() -> bool {
    RECOVERY_ACTIVE.load(Ordering::Acquire)
}

impl RecoveryCapacity {
    pub(crate) fn begin(_proof: &crate::host::SettledPrivateSubmission<'_>) -> Option<Self> {
        if !virtual_streaming() || !crate::descriptor::host::reserved_view_admission() {
            return None;
        }
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if !pool.begin_recovery() { return None; }
        RECOVERY_ACTIVE.store(true, Ordering::Release);
        Some(Self { lane: RecoveryLane::Settled })
    }

    pub(crate) fn begin_quiescent(permit: &RestorePermit) -> Option<Self> {
        if !permit.required_restore() || permit.submission_refresh()
            || !virtual_streaming() || !crate::descriptor::host::reserved_view_admission() {
            return None;
        }
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if !pool.begin_quiescent_recovery() { return None; }
        RECOVERY_ACTIVE.store(true, Ordering::Release);
        Some(Self { lane: RecoveryLane::Quiescent })
    }

    pub(crate) fn still_admitted(&self) -> bool {
        POOL.lock().unwrap_or_else(|e| e.into_inner())
            .admits_recovery_lane(false, Some(self.lane))
    }
}

impl Drop for RecoveryCapacity {
    fn drop(&mut self) {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        match self.lane {
            RecoveryLane::Settled => pool.end_recovery(),
            RecoveryLane::Quiescent => pool.end_quiescent_recovery(),
        }
        RECOVERY_ACTIVE.store(pool.optional_paused(), Ordering::Release);
    }
}

#[test]
fn cpu_b92_required_recovery_excludes_optional_allocators_without_bypassing_required() {
    let mut pool = TilePool::<u8>::new();
    assert!(pool.admits_recovery_lane(false, None));
    assert!(!pool.admits_recovery_lane(false, Some(RecoveryLane::Settled)));
    assert!(pool.begin_recovery());
    assert!(!pool.begin_recovery());
    assert!(!pool.admits_recovery_lane(false, None));
    assert!(pool.admits_recovery_lane(true, None));
    assert!(pool.admits_recovery_lane(false, Some(RecoveryLane::Settled)));
    // Ownership does not change the normal private texture cap.
    assert!(!within_texture_cap(Some(2*TILE), TILE, TILE, 1));
    pool.end_recovery();
    assert!(pool.admits_recovery_lane(false, None));
    assert!(!pool.admits_recovery_lane(false, Some(RecoveryLane::Settled)));
    assert!(pool.begin_recovery());
    pool.end_recovery();
}

#[test]
fn cpu_b117_settled_recovery_has_priority_over_quiescent_preparation() {
    let mut pool = TilePool::<u8>::new();
    let settled = Some(RecoveryLane::Settled);
    let quiescent = Some(RecoveryLane::Quiescent);
    assert!(pool.begin_quiescent_recovery());
    assert!(!pool.begin_quiescent_recovery());
    assert!(pool.optional_paused());
    assert!(pool.admits_recovery_lane(false, quiescent));
    assert!(!pool.admits_recovery_lane(false, None));
    assert!(pool.begin_recovery());
    assert!(!pool.admits_recovery_lane(false, quiescent));
    assert!(pool.admits_recovery_lane(false, settled));
    assert!(pool.admits_recovery_lane(true, None));
    pool.end_recovery();
    assert!(pool.optional_paused());
    assert!(pool.admits_recovery_lane(false, quiescent));
    pool.end_quiescent_recovery();
    assert!(!pool.optional_paused());
    assert!(pool.admits_recovery_lane(false, None));
    assert!(pool.begin_quiescent_recovery());
    assert!(pool.begin_recovery());
    pool.end_quiescent_recovery();
    assert!(pool.optional_paused());
    assert!(!pool.begin_quiescent_recovery());
    assert!(pool.admits_recovery_lane(false, settled));
    pool.end_recovery();
    assert!(!pool.optional_paused());
}

#[test]
fn cpu_b117_quiescent_lane_preserves_empty_heaps_through_settled_overlap() {
    let mut pool = TilePool::new();
    for heap in [1u8, 2] {
        pool.heaps.push(Some(Heap { auto_retire: false, heap, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
    }
    let keep = pool.take_runs(0, HEAP_TILES).unwrap();
    let retired = pool.take_runs(1, HEAP_TILES).unwrap();
    assert!(pool.begin_quiescent_recovery());
    assert_eq!(pool.return_lease(retired, 9, 8), (0, 0));
    assert!(pool.begin_recovery());
    assert_eq!(pool.reclaim(9), (u64::from(HEAP_TILES)*TILE, 0));
    assert!(pool.trim_idle().is_empty());
    pool.end_recovery();
    assert!(pool.trim_idle().is_empty());
    assert_eq!(pool.space(HEAP_TILES, false), Some((1, HEAP_TILES)));
    pool.end_quiescent_recovery();
    assert_eq!(pool.trim_idle(), vec![2]);
    assert!(pool.live.contains_key(&keep.id));
    assert!(pool.ledger_matches());
}

#[test]
fn cpu_b109_initial_required_group_rollback_preserves_reusable_heaps() {
    let mut pool = TilePool::new();
    for heap in [1u8, 2] {
        pool.heaps.push(Some(Heap { auto_retire: false, heap, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
    }
    let prior = pool.take_runs(0, HEAP_TILES).unwrap();
    assert!(pool.begin_recovery());
    // Initial required preparation reserves real storage, then a later
    // group refuses. All unissued reservations roll back in the lane.
    let first = pool.take_runs(1, HEAP_TILES / 2).unwrap();
    let second = pool.take_runs(1, HEAP_TILES / 2).unwrap();
    assert!(pool.space(1, false).is_none());
    assert!(!pool.admits_recovery_lane(false, None));
    assert!(pool.admits_recovery_lane(false, Some(RecoveryLane::Settled)));
    assert_eq!(pool.return_lease(first, 0, 0), (32 << 20, 0));
    assert_eq!(pool.return_lease(second, 0, 0), (32 << 20, 0));
    assert_eq!(pool.space(HEAP_TILES, false), Some((1, HEAP_TILES)));
    assert!(pool.trim_idle().is_empty());
    pool.end_recovery();
    assert_eq!(pool.trim_idle(), vec![2]);
    assert!(pool.live.contains_key(&prior.id));
    assert!(pool.ledger_matches());
}

#[test]
fn cpu_b92_recovery_preserves_landed_empty_heaps_until_retry_or_cancellation() {
    let mut pool = TilePool::new();
    for heap in [1u8, 2] {
        pool.heaps.push(Some(Heap { auto_retire: false, heap, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
    }
    let keep = pool.take_runs(0, HEAP_TILES).unwrap();
    let retired = pool.take_runs(1, HEAP_TILES).unwrap();
    assert!(pool.begin_recovery());
    assert_eq!(pool.return_lease(retired, 9, 8), (0, 0));
    assert_eq!(pool.space(1, false), None);
    assert!(pool.trim_idle().is_empty());
    assert_eq!(pool.reclaim(8), (0, 0));
    assert_eq!(pool.reclaim(9), (u64::from(HEAP_TILES)*TILE, 0));
    assert_eq!(pool.space(HEAP_TILES, false), Some((1, HEAP_TILES)));
    assert!(pool.trim_idle().is_empty());
    assert!(!pool.admits_recovery_lane(false, None));
    let retry = pool.take_runs(1, 8).unwrap();
    assert!(pool.ledger_matches());
    pool.end_recovery();
    assert!(pool.admits_recovery_lane(false, None));
    assert!(pool.trim_idle().is_empty());
    assert_eq!(pool.return_lease(retry, 0, 0), (8*TILE, 1));
    assert!(pool.heaps[1].is_none());
    assert!(pool.live.contains_key(&keep.id));
    assert!(pool.ledger_matches());
}

#[test]
fn cpu_b84_packed_heap_selection_leaves_large_free_regions_available() {
    let mut pool = TilePool::new();
    for (heap, free) in [(1u8, 32u32), (2, 8), (3, 16)] {
        pool.heaps.push(Some(Heap { auto_retire: false, heap, free: FreeTiles::from_runs(&[(0, free)]) }));
    }
    assert_eq!(pool.space_with_policy(6, true, false), Some((0, 6)));
    assert_eq!(pool.space_with_policy(6, true, true), Some((1, 6)));
    let lease = pool.take_runs(1, 6).unwrap();
    assert_eq!(pool.space_with_policy(2, true, true), Some((1, 2)));
    assert_eq!(pool.space_with_policy(12, true, true), Some((2, 12)));
    assert_eq!(pool.space_with_policy(40, true, true), Some((0, 32)));
    assert_eq!(pool.space_with_policy(40, false, true), None);
    assert_eq!(pool.return_lease(lease, 0, 0).0, 6*TILE);
    assert!(pool.ledger_matches());
}

#[test]
fn cpu_b84_budget_ledger_tracks_live_pending_and_stale_returns() {
    let mut pool = TilePool::new();
    pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
    let mut leases = Vec::new();
    for size in [3, 5, 1, 7, 2, 4] {
        leases.push(pool.take_runs(0, size).unwrap());
        assert!(pool.ledger_matches());
    }
    assert_eq!(pool.reserved_bytes(), 22*TILE);
    let first = leases.remove(0);
    let second = leases.remove(0);
    assert_eq!(pool.return_lease(first.clone(), 9, 0), (0, 0));
    assert_eq!(pool.return_lease(first, 10, 0), (0, 0));
    assert_eq!(pool.return_lease(second, 4, 0), (0, 0));
    assert!(pool.ledger_matches());
    assert_eq!(pool.reserved_bytes(), 22*TILE);
    assert_eq!(pool.reclaim(3).0, 0);
    assert_eq!(pool.reclaim(4).0, 5*TILE);
    assert_eq!(pool.reserved_bytes(), 17*TILE);
    assert_eq!(pool.reclaim(9).0, 3*TILE);
    for lease in leases { assert_ne!(pool.return_lease(lease, 0, 0).0, 0); }
    assert!(pool.ledger_matches());
    assert_eq!(pool.reserved_bytes(), 0);
}

#[test]
fn cpu_b112_pool_snapshot_partitions_reserved_pending_and_free() {
    let mut pool = TilePool::new();
    let capacity = u64::from(HEAP_TILES) * TILE;
    pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
    assert_eq!(pool.memory_snapshot(), Some([capacity, 0, 0, capacity]));
    let first = pool.take_runs(0, 3).unwrap();
    let second = pool.take_runs(0, 5).unwrap();
    assert_eq!(pool.memory_snapshot(), Some([capacity, 8*TILE, 0, capacity-8*TILE]));
    pool.return_lease(first.clone(), 9, 0);
    assert_eq!(pool.memory_snapshot(), Some([capacity, 5*TILE, 3*TILE, capacity-8*TILE]));
    pool.return_lease(first, 10, 0);
    pool.reclaim(8);
    assert_eq!(pool.memory_snapshot(), Some([capacity, 5*TILE, 3*TILE, capacity-8*TILE]));
    pool.reclaim(9);
    assert_eq!(pool.memory_snapshot(), Some([capacity, 5*TILE, 0, capacity-5*TILE]));
    pool.return_lease(second, 0, 0);
    assert_eq!(pool.memory_snapshot(), Some([capacity, 0, 0, capacity]));
    assert_eq!(pool.trim_idle(), vec![1]);
    assert_eq!(pool.memory_snapshot(), Some([0, 0, 0, 0]));
}
static TRIM_IDLE: AtomicBool = AtomicBool::new(false);
// Active eviction is bounded per existing pressure tick, not per texture.
// Mapping commands are issued only at the serialized renderer boundary.
const ACTIVE_EVICT_LIMIT: u64 = 128 << 20;
static ACTIVE_EVICT_BUDGET: Mutex<u64> = Mutex::new(0);
// Cumulative successful heap creations, never reduced by heap destruction.
// This is separate from the current live heap count used for diagnostics.
static HEAP_GROWTH: AtomicU64 = AtomicU64::new(0);
// Serialize native growth without holding the pool's ownership ledger.
static HEAP_CREATE: Mutex<()> = Mutex::new(());
static GROWTH_REFUSED: AtomicU64 = AtomicU64::new(0);
static GROUP_REFUSED: AtomicU64 = AtomicU64::new(0);
static MULTI_HEAP_GROUPS: AtomicU64 = AtomicU64::new(0);
static MAPPING_ISSUED: AtomicU64 = AtomicU64::new(0);
static MAPPING_LANDED: AtomicU64 = AtomicU64::new(0);
static MAPPING_UNCERTAIN: AtomicU64 = AtomicU64::new(0);
static MIP_RETIRE_ISSUED_BYTES: AtomicU64 = AtomicU64::new(0);
static MIP_RECLAIMED_BYTES: AtomicU64 = AtomicU64::new(0);

// UpdateTileMappings is a queue operation, not a recorded command list.
// Its resource must remain alive even when a recording is abandoned before
// any ordinary submission fence is assigned. Use a fence belonging to the
// actual queue which received the mapping, independently of list watermarks.
struct MappingFlight {
    after: u64,
    _texture: ID3D12Resource,
    // Unmapped leases remain charged until this exact queue fence lands.
    // The mip group tag is retained so a pre-submit refusal can restore it.
    retired: Vec<(u32, TileLease)>,
    // Exact retirement operation, not cumulative per-native/global credit.
    retirement: Option<RetirementReceipt>,
}

struct MappingQueue {
    queue: ID3D12CommandQueue,
    device: ID3D12Device,
    fence: ID3D12Fence,
    // Created before the first mapping of an epoch. Recovery never
    // needs to allocate ownership or replay UpdateTileMappings.
    drain_fence: ID3D12Fence,
    drain: MappingDrain,
    timeline: MappingTimeline,
    flights: Vec<MappingFlight>,
}

/// An independent one-shot same-queue signal may establish physical
/// retirement of a failed mapping suffix, never successful publication.
#[derive(Default)]
struct MappingDrain {
    after: Option<u64>,
    signalled: bool,
    landed: bool,
    invalid: bool,
}

impl MappingDrain {
    fn issue(&mut self, timeline: &MappingTimeline, after: u64,
        send: impl FnOnce() -> bool) {
        if self.after.is_some() || !timeline.closed || timeline.invalid
            || timeline.accepted.checked_add(1) != Some(after) || after == u64::MAX {
            return;
        }
        self.after = Some(after);
        self.signalled = send();
    }

    fn observe(&mut self, seen: u64, healthy: bool) {
        if !healthy || seen > 1 || (self.landed && seen != 1)
            || (!self.signalled && seen != 0) {
            self.invalid = true;
        }
        if !self.invalid && self.signalled && seen == 1 {
            self.landed = true;
        }
    }

    fn proves(&self, timeline: &MappingTimeline, after: u64) -> bool {
        !timeline.invalid && timeline.closed && !self.invalid && self.signalled
            && self.landed && self.after == Some(after)
    }

    fn can_rearm(&self, timeline: &MappingTimeline, empty: bool) -> bool {
        empty && self.after.is_some_and(|after| self.proves(timeline, after))
    }

    fn retirement_landed(&self, timeline: &MappingTimeline, after: u64) -> bool {
        timeline.progress(after) == MappingProgress::Landed || self.proves(timeline, after)
    }
}

impl MappingQueue {
    fn create_fences(device: &ID3D12Device) -> Option<(ID3D12Fence, ID3D12Fence)> {
        // Both fences belong only to this exact serialized queue epoch.
        let fence = unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok()? };
        let drain = unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok()? };
        (fence.as_raw() != drain.as_raw()).then_some((fence, drain))
    }

    fn observe_drain(&mut self) {
        if self.drain.after.is_none() { return; }
        // A device removal is not a successful drain. Keep the exact
        // native owners even if an earlier observation looked landed.
        let healthy = unsafe { self.device.GetDeviceRemovedReason().is_ok() };
        self.drain.observe(unsafe { self.drain_fence.GetCompletedValue() }, healthy);
    }
}

/// Only successfully accepted queue signals establish the retirement
/// prefix. A later failed signal closes issuance without poisoning earlier
/// accepted flights. A contradictory observation invalidates the whole
/// remaining timeline; never recycle owners from it.
#[derive(Default)]
struct MappingTimeline {
    accepted: u64,
    seen: u64,
    closed: bool,
    invalid: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MappingProgress {
    Pending,
    Landed,
    Uncertain,
}

impl MappingTimeline {
    fn next(&self) -> Option<u64> {
        if self.closed || self.invalid { return None; }
        self.accepted.checked_add(1).filter(|&after| after != u64::MAX)
    }

    fn signal(&mut self, after: u64, accepted: bool) {
        assert_eq!(self.next(), Some(after));
        if accepted { self.accepted = after; } else { self.closed = true; }
    }

    fn observe(&mut self, seen: u64) {
        if seen == u64::MAX || seen > self.accepted || seen < self.seen {
            self.invalid = true;
        } else {
            self.seen = seen;
        }
    }

    fn progress(&self, after: u64) -> MappingProgress {
        if self.invalid || after == 0 || after > self.accepted {
            MappingProgress::Uncertain
        } else if mapping_landed(self.seen, after) {
            MappingProgress::Landed
        } else {
            MappingProgress::Pending
        }
    }

    fn predecessor(&self, after: u64, same_queue: bool) -> MappingProgress {
        match self.progress(after) {
            MappingProgress::Pending if same_queue => MappingProgress::Landed,
            other => other,
        }
    }
}

// SAFETY: these D3D12 interfaces support free-threaded calls; the mapping
// fence's signals and flight records are serialized by MAPPING_QUEUES.
unsafe impl Send for MappingQueue {}
static MAPPING_QUEUES: Mutex<Vec<MappingQueue>> = Mutex::new(Vec::new());
static MAPPING_PENDING: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MappingResult {
    NotSubmitted,
    Queued,
    Uncertain,
}

/// Result of reserving every requested mip group before touching the queue.
/// Ready describes ordered mapping ownership, never completed initialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequiredMapping {
    Ready { mapped: u32, changed: bool },
    /// No mapping command was issued and the previous owner is unchanged.
    Refused,
    /// A mapping may have been issued without a usable fence. Never retry
    /// or substitute a resource that already names these uncertain tiles.
    Uncertain,
}

#[derive(Debug)]
pub(crate) enum ActiveEviction {
    Refused,
    Queued { mask: u32, bytes: u64, receipt: RetirementReceipt },
    Uncertain,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequiredPressureRelief {
    Reclaimed,
    Refused,
    Uncertain,
}

/// Completion belongs to one issued unmap and all of its exact leases.
/// 0 = pending; MAX = uncertain/refused return; expected bytes = landed.
/// A failed receipt is sticky even if later telemetry shows reclamation.
#[derive(Debug)]
struct ReceiptSlot {
    refs: AtomicUsize,
    native: AtomicUsize,
    expected: AtomicU64,
    returned: AtomicU64,
}

impl ReceiptSlot {
    const fn empty() -> Self {
        Self { refs: AtomicUsize::new(0), native: AtomicUsize::new(0),
            expected: AtomicU64::new(0), returned: AtomicU64::new(0) }
    }
}

// A pressure operation cannot depend on allocating a new Arc while
// attempting to recover from process commitment exhaustion. Each slot
// remains exclusively assigned until the last receipt handle is dropped.
// Failed native flights keep their handle and cannot donate stale credit.
static RETIREMENT_RECEIPTS: [ReceiptSlot; 128] = [const { ReceiptSlot::empty() }; 128];

#[derive(Debug)]
pub(crate) struct RetirementReceipt {
    slot: &'static ReceiptSlot,
}

impl Clone for RetirementReceipt {
    fn clone(&self) -> Self {
        // A borrowed handle keeps refs nonzero throughout this operation.
        self.slot.refs.fetch_update(Ordering::Relaxed, Ordering::Relaxed,
            |n| n.checked_add(1)).expect("retirement receipt reference overflow");
        Self { slot: self.slot }
    }
}

impl Drop for RetirementReceipt {
    fn drop(&mut self) {
        self.slot.refs.fetch_sub(1, Ordering::AcqRel);
    }
}

impl RetirementReceipt {
    fn try_new(native: usize, expected: u64) -> Option<Self> {
        Self::acquire_from(&RETIREMENT_RECEIPTS, native, expected)
    }

    fn acquire_from(slots: &'static [ReceiptSlot], native: usize, expected: u64) -> Option<Self> {
        if native == 0 || expected == 0 || expected == u64::MAX { return None; }
        for slot in slots {
            if slot.refs.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                // No observer can hold a handle from the previous use.
                // Initialization precedes publication of this first handle.
                slot.native.store(native, Ordering::Relaxed);
                slot.expected.store(expected, Ordering::Relaxed);
                slot.returned.store(0, Ordering::Relaxed);
                return Some(Self { slot });
            }
        }
        None
    }

    fn native(&self) -> usize {
        self.slot.native.load(Ordering::Relaxed)
    }

    fn finish(&self, accepted: u64) {
        let value = if accepted == self.slot.expected.load(Ordering::Relaxed) && accepted != 0 && accepted != u64::MAX {
            accepted
        } else { u64::MAX };
        let _ = self.slot.returned.compare_exchange(0, value, Ordering::Release, Ordering::Relaxed);
    }

    fn fail(&self) {
        let _ = self.slot.returned.compare_exchange(0, u64::MAX, Ordering::Release, Ordering::Relaxed);
    }

    fn status(&self) -> RequiredPressureRelief {
        match self.slot.returned.load(Ordering::Acquire) {
            0 => RequiredPressureRelief::Refused,
            u64::MAX => RequiredPressureRelief::Uncertain,
            n if n == self.slot.expected.load(Ordering::Relaxed) => RequiredPressureRelief::Reclaimed,
            _ => RequiredPressureRelief::Uncertain,
        }
    }
}

fn receipt_batch_status<'a>(receipts: impl IntoIterator<Item = &'a RetirementReceipt>) -> RequiredPressureRelief {
    use RequiredPressureRelief::*;
    let mut any = false;
    let mut ready = true;
    for receipt in receipts {
        any = true;
        match receipt.status() {
            Uncertain => return Uncertain,
            Refused => ready = false,
            Reclaimed => {}
        }
    }
    if any && ready { Reclaimed } else { Refused }
}

#[test]
fn cpu_b135_retirement_slots_preserve_identity_until_last_handle_and_reset() {
    use RequiredPressureRelief::*;
    static SLOTS: [ReceiptSlot; 2] = [const { ReceiptSlot::empty() }; 2];
    assert!(RetirementReceipt::acquire_from(&SLOTS, 0, TILE).is_none());
    assert!(RetirementReceipt::acquire_from(&SLOTS, 1, 0).is_none());
    let a = RetirementReceipt::acquire_from(&SLOTS, 1, TILE).unwrap();
    let b = RetirementReceipt::acquire_from(&SLOTS, 2, 2*TILE).unwrap();
    let pin = a.clone();
    a.fail();
    a.finish(TILE);
    assert_eq!(pin.status(), Uncertain);
    drop(a);
    assert!(RetirementReceipt::acquire_from(&SLOTS, 3, TILE).is_none());
    assert_eq!(pin.native(), 1);
    drop(pin);
    let fresh = RetirementReceipt::acquire_from(&SLOTS, 3, 3*TILE).unwrap();
    assert_eq!(fresh.native(), 3);
    assert_eq!(fresh.status(), Refused);
    assert_eq!(b.status(), Refused);
    fresh.finish(3*TILE);
    assert_eq!(fresh.status(), Reclaimed);
    assert!(RetirementReceipt::acquire_from(&SLOTS, 4, TILE).is_none());
}

fn receipt_slots_status(receipts: &[Option<RetirementReceipt>]) -> RequiredPressureRelief {
    // Only the populated prefix is passed. A missing expected receipt
    // must never be ignored to claim successful retirement.
    if receipts.iter().any(Option::is_none) {
        return RequiredPressureRelief::Uncertain;
    }
    receipt_batch_status(receipts.iter().flatten())
}

/// Called without resource or tile locks. Do not let unrelated returns,
/// or a partial return from the same flight, satisfy a required retry.
pub(crate) fn reclaim_required_receipts(receipts: &[Option<RetirementReceipt>],
    wait: std::time::Duration) -> RequiredPressureRelief {
    let start = std::time::Instant::now();
    let wait = wait.min(std::time::Duration::from_millis(16));
    loop {
        collect_mapping_flights();
        let status = receipt_slots_status(receipts);
        if status != RequiredPressureRelief::Refused || receipts.is_empty()
            || start.elapsed() >= wait { return status; }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

fn mapping_landed(seen: u64, wanted: u64) -> bool {
    seen != u64::MAX && wanted != 0 && wanted != u64::MAX && seen >= wanted
}

// Queue order only covers operations submitted to that very queue.
// A different queue must observe physical completion of every earlier
// mapping of this exact native resource before issuing another one.
fn mapping_predecessors_locked(queues: &mut [MappingQueue], native: usize, queue: Option<usize>) -> MappingProgress {
    // Query a fence only when this resource has an outstanding operation
    // on that queue; unrelated flights must not impose an extra driver call.
    let mut progress = MappingProgress::Landed;
    for owner in queues {
        let Some(after) = owner.flights.iter().filter(|flight|
            flight._texture.as_raw() as usize == native).map(|flight| flight.after).max() else { continue; };
        owner.timeline.observe(unsafe { owner.fence.GetCompletedValue() });
        match owner.timeline.predecessor(after, queue == Some(owner.queue.as_raw() as usize)) {
            MappingProgress::Uncertain => return MappingProgress::Uncertain,
            MappingProgress::Pending => progress = MappingProgress::Pending,
            _ => {}
        }
    }
    progress
}

fn native_mapping_idle(native: usize) -> bool {
    let mut queues = MAPPING_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    mapping_predecessors_locked(&mut queues, native, None) == MappingProgress::Landed
}

#[test]
fn cpu_b88_cross_queue_mapping_requires_exact_native_predecessor_completion() {
    use MappingProgress::*;
    let mut timeline = MappingTimeline::default();
    for after in 1..=4 { timeline.signal(after, true); }
    timeline.observe(3);
    assert_eq!(timeline.predecessor(4, true), Landed);
    assert_eq!(timeline.predecessor(4, false), Pending);
    timeline.observe(4);
    assert_eq!(timeline.predecessor(4, false), Landed);
    timeline.signal(5, false);
    assert_eq!(timeline.predecessor(5, true), Uncertain);
    assert_eq!(timeline.predecessor(5, false), Uncertain);
    assert_eq!(timeline.predecessor(4, false), Landed);
    timeline.observe(u64::MAX);
    assert_eq!(timeline.predecessor(4, false), Uncertain);
    assert_eq!(timeline.predecessor(4, true), Uncertain);
}

fn queue_mapping(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    texture: &ID3D12Resource,
    retirement: Option<RetirementReceipt>,
    take_retired: impl FnOnce() -> Vec<(u32, TileLease)>,
    record: impl FnOnce(),
) -> MappingResult {
    let mut queues = MAPPING_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    if mapping_predecessors_locked(&mut queues, texture.as_raw() as usize, Some(queue.as_raw() as usize)) != MappingProgress::Landed {
        return MappingResult::NotSubmitted;
    }
    let index = match queues.iter().position(|owner| owner.queue.as_raw() == queue.as_raw()) {
        Some(index) => index,
        None => {
            // Refuse before any native mapping if its ownership record
            // cannot be retained. This path also serves memory recovery.
            if queues.try_reserve(1).is_err() {
                return MappingResult::NotSubmitted;
            }
            let mut actual: Option<ID3D12Device> = None;
            if unsafe { queue.GetDevice(&mut actual).is_err() }
                || !actual.is_some_and(|actual| actual.as_raw() == device.as_raw()) {
                return MappingResult::NotSubmitted;
            }
            let Some((fence, drain_fence)) = MappingQueue::create_fences(device) else {
                return MappingResult::NotSubmitted;
            };
            queues.push(MappingQueue { queue: queue.clone(), device: device.clone(), fence, drain_fence,
                drain: MappingDrain::default(), timeline: MappingTimeline::default(), flights: Vec::new() });
            queues.len() - 1
        }
    };
    let owner = &mut queues[index];
    if owner.device.as_raw() != device.as_raw() { return MappingResult::NotSubmitted; }
    // A queue may have outstanding flights for unrelated native owners.
    // Check its own timeline before another mapping can touch the queue.
    owner.timeline.observe(unsafe { owner.fence.GetCompletedValue() });
    owner.observe_drain();
    if owner.drain.can_rearm(&owner.timeline, owner.flights.is_empty()) {
        // No issued mapping owner remains in this epoch. A fresh pair
        // of fences may serve other resources, never the failed native
        // generation (its Given.failed remains sticky).
        let Some((fence, drain_fence)) = MappingQueue::create_fences(device) else {
            return MappingResult::NotSubmitted;
        };
        owner.fence = fence;
        owner.drain_fence = drain_fence;
        owner.timeline = MappingTimeline::default();
        owner.drain = MappingDrain::default();
    }
    let Some(after) = owner.timeline.next() else { return MappingResult::NotSubmitted; };
    if owner.flights.try_reserve(1).is_err() {
        return MappingResult::NotSubmitted;
    }
    // Keep the native resource (and thus its COM tile lease notice) before
    // sending mappings. Even an uncertain signal retains that owner.
    owner.flights.push(MappingFlight { after, _texture: texture.clone(),
        retired: take_retired(), retirement });
    MAPPING_ISSUED.fetch_add(1, Ordering::Relaxed);
    MAPPING_PENDING.store(true, Ordering::Release);
    record();
    // SAFETY: this signal follows the mappings on the exact same queue.
    // A later, unrelated submission number cannot release this flight.
    match unsafe { queue.Signal(&owner.fence, after) } {
        Ok(()) => {
            owner.timeline.signal(after, true);
            MappingResult::Queued
        }
        Err(error) => {
            owner.timeline.signal(after, false);
            if let Some(receipt) = owner.flights.last().and_then(|flight| flight.retirement.as_ref()) {
                receipt.fail();
            }
            MAPPING_UNCERTAIN.fetch_add(1, Ordering::Relaxed);
            // A second signal to the original fence is not proof. Try
            // exactly one independent drain on the same queue, after
            // the issued mapping calls, and never replay those calls.
            let drain_fence = &owner.drain_fence;
            owner.drain.issue(&owner.timeline, after, || {
                (unsafe { device.GetDeviceRemovedReason().is_ok() })
                    && unsafe { queue.Signal(drain_fence, 1).is_ok() }
            });
            tracing::warn!(%error, "tile mapping signal failed; keeping native ownership quarantined");
            MappingResult::Uncertain
        }
    }
}

/// Detach completed owners into bounded stack storage. Pending and
/// overflow owners remain in the queue, including their exact receipts.
/// The caller releases detached owners outside the mapping mutex.
fn take_landed_flights<T, const N: usize>(
    flights: &mut Vec<T>, slots: &mut [Option<T>; N], count: &mut usize,
    mut landed: impl FnMut(&T) -> bool, mut pending: impl FnMut(&T),
) {
    let mut at = 0;
    while at < flights.len() {
        if landed(&flights[at]) {
            if *count < N {
                slots[*count] = Some(flights.swap_remove(at));
                *count += 1;
                continue;
            }
        } else {
            pending(&flights[at]);
        }
        at += 1;
    }
}

#[test]
fn cpu_b131_mapping_collection_keeps_pending_and_overflow_owners() {
    let mut flights = vec![1u64, 5, 2, 7, 3];
    let mut slots = [None; 2];
    let mut count = 0;
    let mut pending = 0;
    take_landed_flights(&mut flights, &mut slots, &mut count,
        |&fence| mapping_landed(3, fence), |_| pending += 1);
    assert_eq!(count, 2);
    assert_eq!(pending, 2);
    assert_eq!(flights.len(), 3);
    assert!(flights.contains(&5) && flights.contains(&7));
    assert_eq!(slots.iter().flatten().filter(|&&fence| fence <= 3).count(), 2);
    slots = [None; 2];
    count = 0;
    pending = 0;
    take_landed_flights(&mut flights, &mut slots, &mut count,
        |&fence| mapping_landed(3, fence), |_| pending += 1);
    assert_eq!(count, 1);
    assert_eq!(pending, 2);
    assert_eq!(flights.len(), 2);
    assert!(flights.contains(&5) && flights.contains(&7));
}

#[test]
fn cpu_b184_failed_mapping_signal_preserves_accepted_retirement_prefix() {
    use MappingProgress::*;
    use RequiredPressureRelief::*;
    static SLOTS: [ReceiptSlot; 3] = [const { ReceiptSlot::empty() }; 3];
    let first = RetirementReceipt::acquire_from(&SLOTS, 1, TILE).unwrap();
    let second = RetirementReceipt::acquire_from(&SLOTS, 2, 2*TILE).unwrap();
    let failed = RetirementReceipt::acquire_from(&SLOTS, 3, 3*TILE).unwrap();
    let mut timeline = MappingTimeline::default();
    timeline.signal(1, true);
    timeline.signal(2, true);
    timeline.signal(3, false);
    assert_eq!(timeline.next(), None);
    let mut flights = vec![(1, first.clone(), TILE), (2, second.clone(), 2*TILE),
        (3, failed.clone(), 3*TILE)];
    let mut sweep = |timeline: &MappingTimeline| {
        let mut slots = [None; 1];
        let mut count = 0;
        take_landed_flights(&mut flights, &mut slots, &mut count,
            |(after, _, _)| timeline.progress(*after) == Landed,
            |(after, receipt, _)| {
                if timeline.progress(*after) == MappingProgress::Uncertain {
                    receipt.fail();
                }
            });
        for (_, receipt, bytes) in slots.into_iter().flatten() { receipt.finish(bytes); }
        count
    };
    timeline.observe(0);
    assert_eq!(sweep(&timeline), 0);
    assert_eq!(first.status(), Refused);
    assert_eq!(second.status(), Refused);
    assert_eq!(failed.status(), RequiredPressureRelief::Uncertain);
    timeline.observe(2);
    assert_eq!(sweep(&timeline), 1);
    assert_eq!(sweep(&timeline), 1);
    assert_eq!(first.status(), Reclaimed);
    assert_eq!(second.status(), Reclaimed);
    // Even an apparent completion of the rejected signal cannot
    // certify its native mapping or donate physical retirement credit.
    timeline.observe(3);
    assert_eq!(sweep(&timeline), 0);
    assert_eq!(failed.status(), RequiredPressureRelief::Uncertain);
    assert_eq!(flights.len(), 1);
    assert_eq!(flights[0].0, 3);
}

#[test]
fn cpu_b184_mapping_timeline_rejects_impossible_or_regressed_completion() {
    use MappingProgress::*;
    for invalid in [0, 3, u64::MAX] {
        let mut timeline = MappingTimeline::default();
        timeline.signal(1, true);
        timeline.signal(2, true);
        timeline.observe(1);
        assert_eq!(timeline.progress(1), Landed);
        assert_eq!(timeline.progress(2), Pending);
        timeline.observe(invalid);
        assert_eq!(timeline.progress(1), Uncertain);
        assert_eq!(timeline.progress(2), Uncertain);
        assert_eq!(timeline.next(), None);
        timeline.observe(2);
        assert_eq!(timeline.progress(2), Uncertain);
    }
    let timeline = MappingTimeline { accepted: u64::MAX-1, seen: u64::MAX-1,
        ..Default::default() };
    assert_eq!(timeline.next(), None);
    assert_eq!(timeline.progress(u64::MAX-1), Landed);
    assert_eq!(timeline.progress(u64::MAX), Uncertain);
}

#[test]
fn cpu_b185_failed_suffix_drains_exact_physical_lease_without_reviving_receipt() {
    static SLOTS: [ReceiptSlot; 1] = [const { ReceiptSlot::empty() }; 1];
    let mut pool = TilePool::new();
    pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
    assert!(pool.begin_recovery());
    let retained = pool.take_runs(0, 1).unwrap();
    let failed = pool.take_runs(0, HEAP_TILES - 1).unwrap();
    let bytes = u64::from(HEAP_TILES - 1) * TILE;
    let receipt = RetirementReceipt::acquire_from(&SLOTS, 7, bytes).unwrap();
    receipt.fail();
    let mut timeline = MappingTimeline::default();
    timeline.signal(1, true);
    timeline.signal(2, false);
    let mut drain = MappingDrain::default();
    drain.issue(&timeline, 1, || panic!("wrong occurrence"));
    drain.issue(&timeline, 2, || true);
    drain.issue(&timeline, 2, || panic!("reissue"));
    let mut flights = vec![(2, failed, receipt.clone())];
    let mut sweep = |pool: &mut TilePool<u8>, drain: &MappingDrain, timeline: &MappingTimeline| {
        let mut slots = [None; 1];
        let mut count = 0;
        take_landed_flights(&mut flights, &mut slots, &mut count,
            |(after, _, _)| drain.retirement_landed(timeline, *after),
            |_| {});
        for (_, lease, receipt) in slots.into_iter().flatten() {
            let returned = pool.return_lease(lease, 0, 0);
            assert_eq!(returned.0, bytes);
            receipt.finish(returned.0);
        }
        count
    };
    timeline.observe(1);
    drain.observe(0, true);
    assert_eq!(sweep(&mut pool, &drain, &timeline), 0);
    assert!(pool.space(1, false).is_none());
    assert!(!drain.can_rearm(&timeline, false));
    drain.observe(1, true);
    assert_eq!(timeline.progress(2), MappingProgress::Uncertain);
    assert!(!drain.can_rearm(&timeline, false));
    assert_eq!(sweep(&mut pool, &drain, &timeline), 1);
    assert_eq!(sweep(&mut pool, &drain, &timeline), 0);
    assert_eq!(receipt.status(), RequiredPressureRelief::Uncertain);
    assert!(drain.can_rearm(&timeline, flights.is_empty()));
    assert_eq!(pool.space(HEAP_TILES - 1, false), Some((0, HEAP_TILES - 1)));
    assert!(pool.live.contains_key(&retained.id));
    assert!(pool.ledger_matches());
}

#[test]
fn cpu_b185_failed_drain_or_device_removal_never_rearms_or_retires() {
    for (accepted, seen, healthy) in [(false, 0, true), (false, 1, true),
        (true, 0, true), (true, 2, true), (true, u64::MAX, false), (true, 1, false)] {
        let mut timeline = MappingTimeline::default();
        timeline.signal(1, false);
        let mut drain = MappingDrain::default();
        drain.issue(&timeline, 1, || accepted);
        drain.observe(seen, healthy);
        assert!(!drain.retirement_landed(&timeline, 1));
        assert!(!drain.can_rearm(&timeline, true));
        drain.issue(&timeline, 1, || panic!("no repeat native signal"));
    }
    let mut timeline = MappingTimeline::default();
    timeline.signal(1, false);
    let mut drain = MappingDrain::default();
    drain.issue(&timeline, 1, || true);
    drain.observe(1, true);
    assert!(drain.proves(&timeline, 1));
    drain.observe(0, true);
    drain.observe(1, true);
    assert!(!drain.proves(&timeline, 1));
    assert!(!drain.can_rearm(&timeline, true));
    let mut fresh = MappingDrain::default();
    fresh.issue(&timeline, 1, || true);
    fresh.observe(1, true);
    timeline.observe(1); // numeric value of the failed original signal
    assert!(!fresh.proves(&timeline, 1));
    assert!(!fresh.can_rearm(&timeline, true));
}

fn collect_mapping_flights() {
    if !MAPPING_PENDING.load(Ordering::Acquire) { return; }
    let Ok(mut queues) = MAPPING_QUEUES.try_lock() else { return; };
    const BATCH: usize = 32;
    let mut landed: [Option<MappingFlight>; BATCH] = std::array::from_fn(|_| None);
    let mut count = 0;
    for owner in queues.iter_mut() {
        if owner.flights.is_empty() { continue; }
        // SAFETY: live fence belonging to the mapping queue.
        let seen = unsafe { owner.fence.GetCompletedValue() };
        owner.timeline.observe(seen);
        owner.observe_drain();
        let timeline = &owner.timeline;
        let drain = &owner.drain;
        take_landed_flights(&mut owner.flights, &mut landed, &mut count,
            |flight| drain.retirement_landed(timeline, flight.after),
            |flight| {
                if timeline.progress(flight.after) == MappingProgress::Uncertain {
                    if let Some(receipt) = &flight.retirement { receipt.fail(); }
                }
            });
    }
    MAPPING_PENDING.store(queues.iter().any(|owner| !owner.flights.is_empty()), Ordering::Release);
    drop(queues);
    MAPPING_LANDED.fetch_add(count as u64, Ordering::Relaxed);
    for mut flight in landed.into_iter().flatten() {
        if !flight.retired.is_empty() {
            let mut released: [Option<ID3D12Heap>; 16] = std::array::from_fn(|_| None);
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            let mut accepted = 0u64;
            for (_, lease) in flight.retired.drain(..) {
                // An unmap at rest and its exact same-queue fence prove
                // that this physical range has no remaining users.
                let returned = pool.return_lease_into(lease, 0, 0, &mut released);
                MIP_RECLAIMED_BYTES.fetch_add(returned.0, Ordering::Relaxed);
                accepted = accepted.saturating_add(returned.0);
                account_return((returned.0, 0));
                if returned.1 != 0 && released.last().is_some_and(Option::is_some) {
                    drop(pool);
                    release_heaps(std::mem::replace(&mut released, std::array::from_fn(|_| None)));
                    pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
                }
            }
            // Publish once, after every lease was processed, under POOL.
            if let Some(receipt) = &flight.retirement { receipt.finish(accepted); }
            drop(pool);
            release_heaps(released);
        }
        // The native lifetime notice may itself return other tiles.
        drop(flight);
    }
}

/// Only a physically landed unmap with an accepted live lease return
/// advances this credit. The value is a retry trigger, not a reservation.
pub(crate) fn retirement_credit() -> u64 {
    MIP_RECLAIMED_BYTES.load(Ordering::Acquire)
}

fn reclaimed_since(before: u64, now: u64) -> bool {
    now > before
}

/// Called without resource, tile, queue or pool locks. A concurrent
/// allocator may consume the reclaimed ranges; the required allocation
/// must run its full normal budget and ownership checks again.
pub(crate) fn reclaim_required_retirements(since: u64, wait: std::time::Duration) -> bool {
    let start = std::time::Instant::now();
    let wait = wait.min(std::time::Duration::from_millis(16));
    loop {
        collect_mapping_flights();
        if reclaimed_since(since, retirement_credit()) { return true; }
        if start.elapsed() >= wait { return false; }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[test]
fn cpu_b91_retirement_retry_requires_actual_completed_credit() {
    assert!(!reclaimed_since(32*TILE, 32*TILE));
    assert!(!reclaimed_since(32*TILE, 31*TILE));
    assert!(reclaimed_since(32*TILE, 33*TILE));
}

// The new policy is opt-in and requires fenced reclamation. The existing
// sparse texture capability switch remains separate until its full lifecycle
// has been validated.
pub(crate) fn virtual_streaming() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIRTUAL_TEXTURE_STREAMING")
        .is_some_and(|v| v == "1") && crate::pool::fence_reclaim())
}

fn trim_under_pressure(memory: Option<[u64; 4]>, reserve: u64, pressure: bool) -> bool {
    pressure || memory.is_some_and(|[budget, used, ..]| {
        budget != 0 && used.saturating_add(reserve) >= crate::resource::room_line(budget)
    })
}

fn active_eviction_budget(memory: Option<[u64; 4]>, reserve: u64, pressure: bool,
    cap: Option<u64>, charged: u64) -> u64 {
    let deficit = memory.filter(|m| m[0] != 0).map_or(0, |[budget, used, ..]|
        used.saturating_add(reserve).saturating_sub(crate::resource::room_line(budget)));
    let cap_deficit = cap.map_or(0, |cap| charged.saturating_sub(cap));
    let bytes = deficit.max(cap_deficit).max(if pressure { ACTIVE_EVICT_LIMIT } else { 0 });
    if bytes == 0 { 0 } else { bytes.max(TILE).min(ACTIVE_EVICT_LIMIT) }
}

// A heap is charged at its full physical size, not at the number of tiles
// requested. Do not spend the renderer's reserve for non-texture allocations.
// Additional heaps created since the sample are conservatively charged again
// if DXGI has already counted them. Never credit concurrent heap destruction.
fn growth_room(line: u64, used: u64, reserve: u64, extra: u64) -> bool {
    line.saturating_sub(used).saturating_sub(reserve).saturating_sub(extra)
        >= u64::from(HEAP_TILES) * TILE
}

fn within_texture_cap(limit: Option<u64>, committed: u64, reserved: u64, count: u32) -> bool {
    limit.is_none_or(|limit| {
        limit.saturating_sub(committed).saturating_sub(reserved) >= u64::from(count) * TILE
    })
}

/// Speculative duplicates must not consume the ordinary texture floor
/// or the reserve for render targets, buffers and other required work.
/// Unlike resource::room(), an unknown DXGI budget is not admission.
fn private_budget_headroom(memory: Option<[u64; 4]>, line: u64, reserve: u64,
    charged: u64, cap: Option<u64>, pressure: bool) -> u64 {
    let Some([budget, used, ..]) = memory else { return 0; };
    if pressure || budget == 0 { return 0; }
    line.min(budget).saturating_sub(used).saturating_sub(reserve)
        .min(cap.map_or(u64::MAX, |limit| limit.saturating_sub(charged)))
}

// Unlike the mapped-byte statistics, this includes every prepared lease
// and every return that has not reached its exact completion boundary.
fn private_texture_charge<B>(pool: &TilePool<B>, ordinary: u64) -> u64 {
    ordinary.saturating_add(pool.reserved_bytes())
}

pub(crate) fn private_candidate_limit() -> u64 {
    if optional_allocation_paused() { return 0; }
    let limit = private_candidate_budget();
    if optional_allocation_paused() { 0 } else { limit }
}

fn private_candidate_budget() -> u64 {
    if !sparse_policy_enabled() || active_pressure()
        || !crate::residency::allow_staging_growth(false) { return 0; }
    let before = HEAP_GROWTH.load(Ordering::Relaxed);
    let memory = crate::host::host_made().and_then(|host| host.video_memory());
    let (line, reserve) = memory.map_or((0, 0), |[budget, ..]| {
        (crate::resource::room_line(budget), crate::shadow::card_room_kept()
            .saturating_add(crate::resource::targets_room_kept(budget)))
    });
    // Admission must not wait for a concurrent CreateHeap, or assume
    // unissued reservations are free. Do not hold POOL during DXGI,
    // reserve queries or active-pressure checks.
    let charged = {
        let Ok(pool) = POOL.try_lock() else { return 0; };
        if pool.growth_in_flight || pool.retiring_heaps != 0
            || HEAP_GROWTH.load(Ordering::Relaxed) != before { return 0; }
        private_texture_charge(&pool, crate::resource::KINDS[1].load(Ordering::Relaxed))
    };
    private_budget_headroom(memory, line, reserve, charged,
        crate::resource::texture_budget_limit(), active_pressure()).saturating_sub(RECOVERY_BYTES)
}

/// Publication of a completed, already charged allocation does not
/// consume a new tile or staging slice. Keep the existing pressure and
/// budget checks, but do not discard a completed upload just because
/// another thread is preparing a mandatory restore.
pub(crate) fn private_candidate_publication_room() -> bool {
    private_candidate_budget() >= TILE
}

pub(crate) fn private_candidate_room() -> bool {
    private_candidate_limit() >= TILE
}

#[test]
fn cpu_b118_candidate_charge_includes_prepared_and_pending_leases() {
    let mut pool = TilePool::new();
    pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
    let ordinary = 4 * TILE;
    let prepared = pool.take_runs(0, 3).unwrap();
    let mapped = pool.take_runs(0, 2).unwrap();
    assert_eq!(private_texture_charge(&pool, ordinary), 9 * TILE);
    assert_eq!(private_budget_headroom(Some([16*TILE, 0, 0, 0]), 16*TILE,
        0, private_texture_charge(&pool, ordinary), Some(10*TILE), false), TILE);
    pool.return_lease(mapped, 9, 8);
    assert_eq!(private_texture_charge(&pool, ordinary), 9 * TILE);
    pool.reclaim(8);
    assert_eq!(private_texture_charge(&pool, ordinary), 9 * TILE);
    pool.reclaim(9);
    assert_eq!(private_texture_charge(&pool, ordinary), 7 * TILE);
    pool.return_lease(prepared, 0, 0);
    assert_eq!(private_texture_charge(&pool, ordinary), ordinary);
    assert!(pool.ledger_matches());
}

#[test]
fn cpu_b82_private_candidates_preserve_required_budget_at_all_card_sizes() {
    const GIB: u64 = 1 << 30;
    for size in [8, 12, 16, 24] {
        let budget = size * GIB;
        let line = crate::resource::room_line(budget);
        let reserve = 2 * GIB;
        let used = line - reserve - TILE;
        assert_eq!(private_budget_headroom(Some([budget, used, 0, 0]), line, reserve,
            0, None, false), TILE);
        assert_eq!(private_budget_headroom(Some([budget, used + TILE, 0, 0]), line, reserve,
            0, None, false), 0);
        assert_eq!(private_budget_headroom(Some([budget, used, 0, 0]), line, reserve,
            0, None, true), 0);
        assert_eq!(private_budget_headroom(Some([budget, used, 0, 0]), line, reserve,
            GIB, Some(GIB), false), 0);
        assert_eq!(private_budget_headroom(Some([budget, used, 0, 0]), line, reserve,
            GIB - TILE, Some(GIB), false), TILE);
    }
    assert_eq!(private_budget_headroom(None, 8 * GIB, 0, 0, None, false), 0);
    assert_eq!(private_budget_headroom(Some([0, 0, 0, 0]), 8 * GIB, 0, 0, None, false), 0);
    assert_eq!(private_budget_headroom(Some([8 * GIB, u64::MAX, 0, 0]), 8 * GIB,
        GIB, 0, None, false), 0);
}

fn cap_allows<B>(pool: &TilePool<B>, count: u32, required: bool, preserve: bool) -> bool {
    if required || !virtual_streaming() { return true; }
    let Some(limit) = crate::resource::texture_budget_limit() else { return true; };
    let limit = limit.saturating_sub(if preserve { RECOVERY_BYTES } else { 0 });
    within_texture_cap(Some(limit), crate::resource::KINDS[1].load(Ordering::Relaxed),
        pool.reserved_bytes(), count)
}

/// Follow the renderer's existing DXGI budget tick, including decreases.
/// Unknown budgets alone do not trigger trimming. No live mappings are removed.
pub(crate) fn budget_tick(memory: Option<[u64; 4]>, pressure: bool) {
    if virtual_streaming() {
        let reserve = memory.map_or(0, |[budget, ..]| {
            crate::shadow::card_room_kept().saturating_add(crate::resource::targets_room_kept(budget))
        });
        // When allocation holds POOL, use the already-issued lower
        // bound for advisory retirement, never for allocation admission.
        let ordinary = crate::resource::KINDS[1].load(Ordering::Relaxed);
        let charged = POOL.try_lock().map_or_else(
            |_| ordinary.saturating_add(given_total()),
            |pool| private_texture_charge(&pool, ordinary));
        let pending_retirement = MIP_RETIRE_ISSUED_BYTES.load(Ordering::Relaxed)
            .saturating_sub(MIP_RECLAIMED_BYTES.load(Ordering::Relaxed));
        // Pending unmaps remain fully charged to the allocation policy.
        // This only avoids asking for redundant *future* retirement.
        let credit = active_eviction_budget(memory, reserve, pressure,
            crate::resource::texture_budget_limit(), charged).saturating_sub(pending_retirement);
        TRIM_IDLE.store(trim_under_pressure(memory, reserve, pressure) || credit != 0, Ordering::Relaxed);
        *ACTIVE_EVICT_BUDGET.lock().unwrap_or_else(|e| e.into_inner()) = credit;
    }
}

pub(crate) fn active_pressure() -> bool {
    virtual_streaming() && *ACTIVE_EVICT_BUDGET.lock().unwrap_or_else(|e| e.into_inner()) != 0
}

fn account_return((bytes, heaps): (u64, u64)) {
    STATS[2].fetch_sub(bytes, Ordering::Relaxed);
    STATS[3].fetch_sub(heaps * u64::from(HEAP_TILES) * TILE, Ordering::Relaxed);
    STATS[8].fetch_add(heaps, Ordering::Relaxed);
}

// Caller transferred complete, unowned heaps while holding POOL and
// has since released that mutex. Keep their charge until Release has
// returned, then wake legacy required growth. DXGI remains the authority
// for actual physical residency; dropping our COM owner is not a GPU
// budget receipt.
fn release_heaps<const N: usize>(released: [Option<ID3D12Heap>; N]) {
    let count = released.iter().flatten().count();
    if count == 0 { return; }
    drop(released);
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.finish_retirement(count);
    account_return((0, count as u64));
    drop(pool);
    HEAP_RELEASED.notify_all();
}

// HEAP_CREATE still belongs to this caller. An unpublished native
// allocation must remain visible as in-flight until its owner drops.
fn discard_growth<T>(owner: T) {
    drop(owner);
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.growth_in_flight = false;
}

/// Called by the shared pool on completion and budget ticks. A busy
/// allocator reaps eligible runs itself before looking for a free range.
pub(crate) fn completed(finished: u64) {
    collect_mapping_flights();
    loop {
        let Ok(mut pool) = POOL.try_lock() else { break; };
        let mut released: [Option<ID3D12Heap>; 16] = std::array::from_fn(|_| None);
        let (bytes, automatic) = pool.reclaim_into(finished, &mut released);
        account_return((bytes, 0));
        let full = automatic as usize == released.len();
        if !full {
            if TRIM_IDLE.load(Ordering::Relaxed) {
                pool.trim_idle_into(&mut released, 16, false);
            } else {
                pool.trim_auto_into(&mut released);
            }
        }
        drop(pool);
        release_heaps(released);
        if !full { break; }
    }
}

/// An independently committed fallback cannot consume free tile runs.
/// Return only wholly idle native heaps, outside the pool mutex. This
/// is an opportunity to make room, not evidence that DXGI has credited
/// physical bytes or that a later committed allocation must succeed.
pub(crate) fn trim_for_required_committed(max_heaps: usize,
    proof: &crate::host::SettledPrivateSubmission<'_>, _lane: &RecoveryCapacity) -> u64 {
    if max_heaps == 0 || !sparse_policy_enabled() || _lane.lane != RecoveryLane::Settled { return 0; }
    collect_mapping_flights();
    let mut released: [Option<ID3D12Heap>; 2] = std::array::from_fn(|_| None);
    let count = {
        let Ok(mut pool) = POOL.try_lock() else { return 0; };
        if !pool.recovery_active { return 0; }
        account_return((pool.reclaim_into(crate::host::submissions().1, &mut []).0, 0));
        let count = pool.trim_idle_into(&mut released,
            max_heaps.min(proof.remaining_committed_heap_trim()), true);
        let charged = proof.claim_committed_heap_trim(count);
        debug_assert_eq!(charged, count);
        count
    };
    let bytes = count as u64 * u64::from(HEAP_TILES) * TILE;
    release_heaps(released);
    bytes
}

#[test]
fn cpu_b135_fixed_heap_trim_keeps_pending_live_and_excess_owners() {
    let mut pool = TilePool::new();
    for heap in 1u8..=5 {
        pool.heaps.push(Some(Heap { auto_retire: false, heap, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
    }
    let live = pool.take_runs(0, 1).unwrap();
    let pending = pool.take_runs(1, 1).unwrap();
    assert_eq!(pool.return_lease(pending, 5, 4), (0, 0));
    let mut slots = [None; 2];
    assert_eq!(pool.trim_idle_into(&mut slots, 2, true), 0);
    assert!(pool.begin_recovery());
    assert_eq!(pool.trim_idle_into(&mut slots, 2, false), 0);
    assert_eq!(pool.trim_idle_into(&mut slots, usize::MAX, true), 2);
    assert_eq!(slots, [Some(3), Some(4)]);
    assert!(pool.heaps[0].is_some() && pool.heaps[1].is_some() && pool.heaps[4].is_some());
    assert_eq!(pool.trim_idle_into(&mut slots, 2, true), 0);
    pool.end_recovery();
    slots = [None; 2];
    assert_eq!(pool.trim_idle_into(&mut slots, 1, false), 1);
    assert_eq!(slots, [Some(5), None]);
    assert!(pool.live.contains_key(&live.id));
    assert!(pool.ledger_matches());
}

#[test]
fn cpu_b96_committed_recovery_trims_only_whole_landed_heaps_and_respects_lane() {
    let mut pool = TilePool::new();
    for heap in 1u8..=4 {
        pool.heaps.push(Some(Heap { auto_retire: false, heap, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
    }
    let live = pool.take_runs(0, 1).unwrap();
    let pending = pool.take_runs(1, 1).unwrap();
    assert_eq!(pool.return_lease(pending, 5, 4), (0, 0));
    assert!(pool.begin_recovery());
    assert!(pool.trim_idle_limit(1).is_empty());
    assert_eq!(pool.trim_idle_for_recovery(1), vec![3]);
    pool.end_recovery();
    assert!(pool.trim_idle_for_recovery(1).is_empty());
    assert!(pool.heaps[0].is_some() && pool.heaps[1].is_some() && pool.heaps[3].is_some());
    assert_eq!(pool.reclaim(4), (0, 0));
    assert_eq!(pool.trim_idle_limit(1), vec![4]);
    assert!(pool.heaps[1].is_some());
    assert_eq!(pool.reclaim(5).0, TILE);
    assert!(pool.live.contains_key(&live.id));
    assert!(pool.ledger_matches());
}

/// `count` tiles of one heap, in as many runs as it takes, the lowest free
/// tiles first (single free tiles are used up before a long run is cut):
/// the heap, its place in the pool and the runs (first tile, tiles). A new
/// heap is made when no heap has that many free.
fn take(device: &ID3D12Device, count: u32, required: bool, partial: bool,
    recovery: Option<&RecoveryCapacity>, mandatory_restore: bool) -> Option<(ID3D12Heap, TileLease)> {
    if count == 0 || count > HEAP_TILES {
        return None;
    }
    // Required private restoration is still budget checked. Only its
    // allocation priority differs from speculative work.
    let preserve = !required && !mandatory_restore && sparse_policy_enabled();
    let pack = virtual_streaming();
    let lane = recovery.map(|owner| owner.lane);
    // Fast path: reuse already committed tiles without another DXGI query.
    let mut held = POOL.lock().unwrap_or_else(|e| e.into_inner());
    account_return((held.reclaim_into(crate::host::submissions().1, &mut []).0, 0));
    if !held.admits_recovery_lane(required, lane) || !cap_allows(&held, count, required, preserve) {
        GROWTH_REFUSED.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if let Some((index, count)) = held.space_for(count, partial, pack, preserve) {
        let heap = held.heaps[index].as_ref()?.heap.clone();
        let lease = held.take_runs(index, count)?;
        return Some((heap, lease));
    }
    // Query outside POOL and HEAP_CREATE: budget/reserve queries can
    // acquire other renderer locks. Recheck after growth serialization.
    drop(held);
    let budget = if pack && !required {
        let before = HEAP_GROWTH.load(Ordering::Relaxed);
        let memory = host().and_then(|h| h.video_memory());
        let terms = memory.map(|[budget, used, ..]| {
            let reserve = crate::shadow::card_room_kept().saturating_add(crate::resource::targets_room_kept(budget));
            (crate::resource::room_line(budget), used, reserve, before)
        });
        Some(terms)
    } else {
        None
    };
    // Legacy required writes keep their blocking growth behavior.
    // Budget-checked restoration/speculation can refuse and retry.
    // Neither waits for native creation while holding POOL.
    let _growth = if required {
        HEAP_CREATE.lock().unwrap_or_else(|e| e.into_inner())
    } else {
        match HEAP_CREATE.try_lock() {
            Ok(owner) => owner,
            Err(_) => {
                // A previous growth or retirement may already have
                // supplied usable ranges while the budget was sampled.
                let mut held = POOL.lock().unwrap_or_else(|e| e.into_inner());
                account_return((held.reclaim_into(crate::host::submissions().1, &mut []).0, 0));
                if held.admits_recovery_lane(required, lane) && cap_allows(&held, count, required, preserve) {
                    if let Some((index, grant)) = held.space_for(count, partial, pack, preserve) {
                        let heap = held.heaps[index].as_ref()?.heap.clone();
                        let lease = held.take_runs(index, grant)?;
                        return Some((heap, lease));
                    }
                }
                GROWTH_REFUSED.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        }
    };
    let mut held = POOL.lock().unwrap_or_else(|e| e.into_inner());
    account_return((held.reclaim_into(crate::host::submissions().1, &mut []).0, 0));
    // A legacy required write historically waited on POOL during native
    // Release. Wait only if a new heap is still needed, with POOL free
    // for returns/reuse. Private budget-checked growth refuses instead.
    while required && held.retiring_heaps != 0
        && held.space_for(count, partial, pack, preserve).is_none()
        && held.admits_recovery_lane(required, lane) {
        held = HEAP_RELEASED.wait(held).unwrap_or_else(|e| e.into_inner());
        account_return((held.reclaim_into(crate::host::submissions().1, &mut []).0, 0));
    }
    if !cap_allows(&held, count, required, preserve) {
        GROWTH_REFUSED.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let Some(grant) = held.growth_grant(count, partial, pack, preserve, required, lane) else {
        GROWTH_REFUSED.fetch_add(1, Ordering::Relaxed);
        return None;
    };
    if let HeapGrant::Existing(index, grant) = grant {
        let heap = held.heaps[index].as_ref()?.heap.clone();
        let lease = held.take_runs(index, grant)?;
        return Some((heap, lease));
    }
    let current = HEAP_GROWTH.load(Ordering::Relaxed);
    if let Some(terms) = budget {
        if !terms.is_some_and(|(line, used, reserve, before)|
            growth_room(line, used, reserve, current.saturating_sub(before))) {
            GROWTH_REFUSED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
    }
    // Only this growth owner can add heap slots. Existing return/trim
    // paths may remove slots but cannot consume this reserved capacity.
    if held.heaps.iter().all(Option::is_some) {
        held.heaps.try_reserve(1).ok()?;
    }
    held.growth_in_flight = true;
    drop(held);
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: u64::from(HEAP_TILES) * TILE,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    };
    let mut made: Option<ID3D12Heap> = None;
    // SAFETY: plain creation; the out pointer is ours. Physical returns
    // and recovery lane admission remain available throughout this call.
    let result = unsafe { device.CreateHeap::<ID3D12Heap>(&raw const desc, &raw mut made) };
    let mut held = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if let Err(e) = result {
        drop(held);
        discard_growth(made);
        if pack { crate::residency::allocation_error(&e); }
        tracing::warn!(error = %e, "no heap for texture levels given on demand: those levels stay empty");
        return None;
    }
    let Some(native) = made.take() else {
        held.growth_in_flight = false;
        return None;
    };
    // Record even a successful allocation which cannot be published
    // after a concurrent recovery or cap change.
    HEAP_GROWTH.fetch_add(u64::from(HEAP_TILES) * TILE, Ordering::Relaxed);
    account_return((held.reclaim_into(crate::host::submissions().1, &mut []).0, 0));
    if !cap_allows(&held, count, required, preserve) {
        GROWTH_REFUSED.fetch_add(1, Ordering::Relaxed);
        drop(held);
        discard_growth(native);
        return None;
    }
    let Some(grant) = held.growth_grant(count, partial, pack, preserve, required, lane) else {
        GROWTH_REFUSED.fetch_add(1, Ordering::Relaxed);
        drop(held);
        discard_growth(native);
        return None;
    };
    let (index, grant) = match grant {
        HeapGrant::Existing(index, grant) => {
            // A completed unmap may have supplied sufficient free runs.
            // Reuse them and discard the unnecessary native heap.
            let result = held.take_runs(index, grant)
                .map(|lease| (held.heaps[index].as_ref().unwrap().heap.clone(), lease));
            drop(held);
            discard_growth(native);
            return result;
        }
        HeapGrant::Fresh(grant) => {
            let fresh = Heap { auto_retire: false, heap: native, free: FreeTiles::full() };
            let index = match held.heaps.iter().position(Option::is_none) {
                Some(index) => {
                    held.heaps[index] = Some(fresh);
                    index
                }
                None => {
                    held.heaps.push(Some(fresh));
                    held.heaps.len() - 1
                }
            };
            (index, grant)
        }
    };
    let Some(lease) = held.take_runs(index, grant) else {
        // No free bits or lease identity changed on refusal. Remove
        // the unpublished heap and destroy it outside the ledger.
        let unused = held.heaps[index].take();
        drop(held);
        discard_growth(unused);
        return None;
    };
    held.growth_in_flight = false;
    STATS[3].fetch_add(u64::from(HEAP_TILES) * TILE, Ordering::Relaxed);
    let heap = held.heaps[index].as_ref()?.heap.clone();
    Some((heap, lease))
}

/// Return an allocation for which no mapping command was sent.
fn return_unmapped(lease: TileLease) {
    let mut released = [None];
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    // Test scratch runs were never counted as mapped tile bytes.
    pool.return_lease_into(lease, 0, 0, &mut released);
    drop(pool);
    release_heaps(released);
}

#[cfg(test)]
fn give_back(lease: TileLease) {
    return_unmapped(lease);
}

// Reserve an entire mip group before issuing any mapping. Packed tails
// are one group too. A failed later allocation rolls back every earlier
// reservation immediately because none has been sent to a queue.
fn group_parts<T>(
    tiles: u32,
    split: bool,
    mut allocate: impl FnMut(u32, bool) -> Option<(T, u32)>,
    mut rollback: impl FnMut(T),
) -> Option<Vec<T>> {
    if tiles == 0 || tiles > if split { MAX_GROUP_TILES } else { HEAP_TILES } { return None; }
    let mut parts = Vec::new();
    let mut left = tiles;
    while left != 0 {
        let request = left.min(HEAP_TILES);
        let partial = split && parts.len() + 1 < MAX_GROUP_PARTS;
        if (!partial && left > request) || parts.try_reserve(1).is_err() {
            for part in parts { rollback(part); }
            return None;
        }
        match allocate(request, partial) {
            Some((part, n)) if n != 0 && n <= request && (partial || n == request) => {
                parts.push(part);
                left -= n;
            }
            invalid => {
                if let Some((part, _)) = invalid { rollback(part); }
                for part in parts { rollback(part); }
                return None;
            }
        }
    }
    Some(parts)
}

fn return_part((heap, lease): (ID3D12Heap, TileLease)) {
    // The unissued reservation owns a native clone. Drop it before the
    // pool can transfer its last heap owner into a release batch.
    drop(heap);
    return_unmapped(lease);
}

// A mip's residency bit covers every array slice. Before issuing *any*
// mapping, reserve all slices of that mip (or every packed tile in each
// slice). Failure rolls back all earlier slices and leaves the bit clear.
fn reserve_slices<T>(
    layers: u32,
    mut allocate: impl FnMut(u32) -> Option<Vec<T>>,
    mut rollback: impl FnMut(T),
) -> Option<Vec<Vec<T>>> {
    if layers == 0 || layers > 64 { return None; }
    let mut groups = Vec::new();
    groups.try_reserve_exact(layers as usize).ok()?;
    for slice in 0..layers {
        match allocate(slice) {
            Some(parts) if !parts.is_empty() => groups.push(parts),
            _ => {
                for part in groups.into_iter().flatten() { rollback(part); }
                return None;
            }
        }
    }
    Some(groups)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RequiredGroup {
    mip: u32,
    mask: u32,
    tiles: u32,
    required: bool,
}

/// Existing groups are never reserved again, and a packed tail is one
/// indivisible group even when only one of its mips was requested.
fn required_groups(standard: &[u32], packed: u32, levels: u32, mapped: u32,
    requested: u32, required: u32, room: bool) -> Option<Vec<RequiredGroup>>
{
    if levels == 0 || levels > 16 || standard.len() > levels as usize {
        return None;
    }
    let all = (1u32 << levels) - 1;
    if requested == 0 || requested & !all != 0 || required & !requested != 0 || mapped & !all != 0 {
        return None;
    }
    let mut groups = Vec::new();
    groups.try_reserve_exact(levels as usize).ok()?;
    let mut add = |mip, mask, tiles| {
        // Reject malformed partial packed coverage even when it was not requested.
        if mapped & mask != 0 && mapped & mask != mask { return None; }
        if requested & mask == 0 || mapped & mask == mask { return Some(()); }
        let required = required & mask != 0;
        if tiles == 0 || (!room && !required) { return None; }
        groups.push(RequiredGroup { mip, mask, tiles, required });
        Some(())
    };
    for (mip, &tiles) in standard.iter().enumerate() {
        add(mip as u32, 1 << mip, tiles)?;
    }
    if standard.len() < levels as usize {
        add(standard.len() as u32, all & !((1u32 << standard.len()) - 1), packed)?;
    }
    // Preserve required-first / coarse-first allocation policy.
    groups.sort_unstable_by_key(|g| (!g.required, std::cmp::Reverse(g.mip)));
    Some(groups)
}

/// A private candidate maps only demanded whole groups, plus the coarsest
/// group. Include every slice and every packed sibling in the byte charge.
fn private_mip_plan(standard: &[u32], packed: u32, levels: u32, layers: u32,
    requested: u32) -> Option<(u32, u64)> {
    if !(1..=16).contains(&levels) || !(1..=64).contains(&layers)
        || requested == 0 || requested & !((1u32 << levels) - 1) != 0 {
        return None;
    }
    let demand = requested | (1u32 << (levels - 1));
    let groups = required_groups(standard, packed, levels, 0, demand, 0, true)?;
    let mut mask = 0;
    let mut bytes = 0u64;
    for group in groups {
        mask |= group.mask;
        bytes = bytes.checked_add(u64::from(group.tiles)
            .checked_mul(u64::from(layers))?.checked_mul(TILE)?)?;
    }
    (mask != 0 && bytes != 0).then_some((mask, bytes))
}

// Reinitialize the entire mapped union on the same native identity.
// Charge only newly mapped tiles, not the already retained backing.
fn restore_mip_plan(standard: &[u32], packed: u32, levels: u32, layers: u32,
    before: u32, requested: u32) -> Option<(u32, u64)> {
    let (old_mask, old_bytes) = private_mip_plan(standard, packed, levels, layers, before)?;
    if old_mask != before || requested == 0 || requested & !before == 0 { return None; }
    let (mask, bytes) = private_mip_plan(standard, packed, levels, layers, before | requested)?;
    let extra = bytes.checked_sub(old_bytes)?;
    (extra != 0).then_some((mask, extra))
}

// A stale source can require a refresh without any missing physical
// groups. Preserve the same native identity rather than allocating a
// second sparse texture for content changes alone.
fn refresh_or_restore_plan(standard: &[u32], packed: u32, levels: u32, layers: u32,
    before: u32, requested: u32) -> Option<(u32, u64)> {
    if requested != 0 && requested & !before == 0 {
        let (mask, _) = private_mip_plan(standard, packed, levels, layers, before)?;
        return (mask == before).then_some((mask, 0));
    }
    restore_mip_plan(standard, packed, levels, layers, before, requested)
}

#[test]
fn cpu_b85_refresh_keeps_existing_groups_without_allocating_tiles() {
    let standard = [12, 4, 1];
    assert_eq!(refresh_or_restore_plan(&standard, 2, 6, 4, 0b111010, 2),
        Some((0b111010, 0)));
    assert_eq!(refresh_or_restore_plan(&standard, 2, 6, 4, 0b111010, 1),
        Some((0b111011, 48*TILE)));
    assert_eq!(refresh_or_restore_plan(&standard, 2, 6, 4, 0b010010, 2), None);
    assert_eq!(refresh_or_restore_plan(&standard, 2, 6, 4, 0b111010, 0), None);
    assert_eq!(refresh_or_restore_plan(&standard, 2, 6, 4, 0b111010, 1<<6), None);
}

#[test]
fn cpu_b83_restore_only_charges_new_groups_and_preserves_packed_tail() {
    let standard = [12, 4, 1];
    assert_eq!(restore_mip_plan(&standard, 2, 6, 4, 0b111000, 1 << 1),
        Some((0b111010, 16 * TILE)));
    assert_eq!(restore_mip_plan(&standard, 2, 6, 4, 0b111010, 1),
        Some((0b111011, 48 * TILE)));
    assert_eq!(restore_mip_plan(&standard, 2, 6, 4, 0b111010, 1 << 1), None);
    assert_eq!(restore_mip_plan(&standard, 2, 6, 4, 0b010010, 1), None);
    assert_eq!(restore_mip_plan(&standard, 2, 6, 4, 0b111000, 1 << 6), None);
}

#[test]
fn cpu_b81_private_mip_plan_keeps_packed_siblings_and_all_slices() {
    let standard = [12, 4, 1];
    // Last three levels share one two-tile group per slice.
    assert_eq!(private_mip_plan(&standard, 2, 6, 4, 1 << 1),
        Some((0b111010, 24 * TILE)));
    assert_eq!(private_mip_plan(&standard, 2, 6, 4, 1 << 3),
        Some((0b111000, 8 * TILE)));
    assert_eq!(private_mip_plan(&standard, 2, 6, 4, 0b111111),
        Some((0b111111, 76 * TILE)));
    assert_eq!(private_mip_plan(&standard, 2, 6, 4, 0), None);
    assert_eq!(private_mip_plan(&standard, 2, 6, 4, 1 << 6), None);
    assert_eq!(private_mip_plan(&standard, 0, 6, 4, 1), None);
    assert_eq!(private_mip_plan(&standard, 2, 6, 0, 1), None);
}

/// A single transaction may cover many mip groups and array slices. A
/// group allocator owns its own rollback on failure; this outer layer
/// returns *all* successfully reserved earlier groups as well.
fn reserve_required_groups<T>(
    wanted: &[RequiredGroup],
    mut allocate: impl FnMut(RequiredGroup) -> Option<Vec<Vec<T>>>,
    mut rollback: impl FnMut(T),
) -> Option<Vec<(RequiredGroup, Vec<Vec<T>>)>> {
    let mut reserved = Vec::new();
    reserved.try_reserve_exact(wanted.len()).ok()?;
    for &group in wanted {
        match allocate(group) {
            Some(parts) => reserved.push((group, parts)),
            None => {
                for (_, slices) in reserved {
                    for part in slices.into_iter().flatten() { rollback(part); }
                }
                return None;
            }
        }
    }
    Some(reserved)
}

type RequiredReservations<T> = Vec<(RequiredGroup, Vec<Vec<T>>)>;

// The native identity must be able to retain every issued lease, even
// when Signal fails. Reserve the complete count before queue mutation.
fn reserve_mapping_owners<T>(owners: &mut Vec<T>, counts: impl IntoIterator<Item = usize>) -> bool {
    let Some(count) = counts.into_iter().try_fold(0usize, usize::checked_add) else { return false; };
    owners.try_reserve(count).is_ok()
}

#[test]
fn cpu_b133_mapping_owner_capacity_precedes_issue_and_covers_all_parts() {
    let mut owners = vec![17u64];
    let old = owners.clone();
    assert!(!reserve_mapping_owners(&mut owners, [usize::MAX, 1]));
    assert_eq!(owners, old);
    assert!(!reserve_mapping_owners(&mut owners, [usize::MAX]));
    assert_eq!(owners, old);
    assert!(reserve_mapping_owners(&mut owners, [2, 3, 1]));
    let capacity = owners.capacity();
    owners.extend(1..=6);
    assert_eq!(owners.capacity(), capacity);
    assert_eq!(owners, [17, 1, 2, 3, 4, 5, 6]);
}

// Each lease belongs to one 1024-tile heap. Even alternating free bits
// cannot create more than 512 runs; the full tile count is a safe bound.
// Keep reusable scratch on the recording stack, not the process heap.
struct MappingRanges {
    flags: [D3D12_TILE_RANGE_FLAGS; HEAP_TILES as usize],
    starts: [u32; HEAP_TILES as usize],
    counts: [u32; HEAP_TILES as usize],
}

impl MappingRanges {
    fn new() -> Self {
        Self {
            flags: [D3D12_TILE_RANGE_FLAG_NONE; HEAP_TILES as usize],
            starts: [0; HEAP_TILES as usize],
            counts: [0; HEAP_TILES as usize],
        }
    }

    fn prepare(&mut self, runs: &[(u32, u32)]) {
        for (i, &(start, count)) in runs.iter().enumerate() {
            self.starts[i] = start;
            self.counts[i] = count;
        }
    }
}

#[test]
fn cpu_b133_mapping_ranges_preserve_fragmented_order_and_reuse_prefix() {
    let mut bits = FreeTiles::full();
    for i in (1..HEAP_TILES).step_by(2) { bits.set(i, 1, false); }
    let runs: Vec<_> = bits.runs().collect();
    let mut scratch = MappingRanges::new();
    scratch.prepare(&runs);
    for (i, &(start, count)) in runs.iter().enumerate() {
        assert_eq!(scratch.starts[i], start);
        assert_eq!(scratch.counts[i], count);
        assert_eq!(scratch.flags[i], D3D12_TILE_RANGE_FLAG_NONE);
    }
    scratch.prepare(&[(63, 66)]);
    assert_eq!((scratch.starts[0], scratch.counts[0]), (63, 66));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReservationRefusal {
    Allocation,
    Queue,
}

/// Allocation failure and queue preflight refusal both return every new
/// lease before returning None. Once any queue operation is issued the
/// returned ownership is mandatory, even if its signal fails.
#[cfg(test)]
fn required_transaction<T>(
    wanted: &[RequiredGroup],
    allocate: impl FnMut(RequiredGroup) -> Option<Vec<Vec<T>>>,
    mut rollback: impl FnMut(T),
    submit: impl FnOnce(&RequiredReservations<T>) -> MappingResult,
) -> Option<(MappingResult, RequiredReservations<T>)> {
    required_transaction_report(wanted, allocate, &mut rollback, submit).ok()
}

fn required_transaction_report<T>(
    wanted: &[RequiredGroup],
    allocate: impl FnMut(RequiredGroup) -> Option<Vec<Vec<T>>>,
    mut rollback: impl FnMut(T),
    submit: impl FnOnce(&RequiredReservations<T>) -> MappingResult,
) -> Result<(MappingResult, RequiredReservations<T>), ReservationRefusal> {
    let reserved = reserve_required_groups(wanted, allocate, &mut rollback)
        .ok_or(ReservationRefusal::Allocation)?;
    submit_required_transaction(reserved, rollback, submit).ok_or(ReservationRefusal::Queue)
}

fn submit_required_transaction<T>(
    reserved: RequiredReservations<T>,
    mut rollback: impl FnMut(T),
    submit: impl FnOnce(&RequiredReservations<T>) -> MappingResult,
) -> Option<(MappingResult, RequiredReservations<T>)> {
    let result = submit(&reserved);
    if result == MappingResult::NotSubmitted {
        for (_, slices) in reserved {
            for part in slices.into_iter().flatten() { rollback(part); }
        }
        None
    } else {
        Some((result, reserved))
    }
}

// D3D12's linear regions traverse X then Y for a standard 2D mip.
// For a packed tail X instead indexes the flat packed tile range.
fn group_coordinate(subresource: u32, linear: u32, width: Option<u32>) -> D3D12_TILED_RESOURCE_COORDINATE {
    let (x, y) = width.map_or((linear, 0), |width| (linear % width, linear / width));
    D3D12_TILED_RESOURCE_COORDINATE { X: x, Y: y, Z: 0, Subresource: subresource }
}

fn idle_unused_groups(levels: u32, standard: u32, mapped: u32, needed: u32) -> Vec<(u32, u32)> {
    if levels == 0 || levels > 16 || standard > levels { return Vec::new(); }
    let mut groups = Vec::new();
    if groups.try_reserve_exact(levels as usize).is_err() { return groups; }
    for mip in 0..standard {
        let mask = 1 << mip;
        if mapped & mask == mask && needed & mask == 0 { groups.push((mip, mask)); }
    }
    if standard < levels {
        let mask = ((1u32 << levels) - 1) & !((1u32 << standard) - 1);
        if mapped & mask == mask && needed & mask == 0 { groups.push((standard, mask)); }
    }
    groups
}

/// Prefer fine detail, leaving the coarsest source-backed group in place.
/// Every physical group is indivisible across both packed siblings and
/// array slices. A caller may authorize only independently recoverable
/// mips, and any pin/claim on a sibling protects the entire group.
fn active_groups(standard: &[u32], packed: u32, levels: u32, layers: u32,
    mapped: u32, sampleable: u32, initialized: u32, recoverable: u32,
    protected: u32, max_bytes: u64) -> Vec<(u32, u32)> {
    if levels == 0 || levels > 16 || layers == 0 || layers > 64
        || standard.len() > levels as usize || sampleable == 0 { return Vec::new(); }
    let all = (1u32 << levels) - 1;
    if (mapped | sampleable | initialized | recoverable | protected) & !all != 0
        || sampleable & !(mapped & initialized) != 0 { return Vec::new(); }
    let coarsest = 31 - sampleable.leading_zeros();
    let mut result = Vec::new();
    if result.try_reserve_exact(levels as usize).is_err() { return result; }
    let mut left = max_bytes;
    for (mip, mask) in idle_unused_groups(levels, standard.len() as u32, mapped, protected) {
        if mask & (1 << coarsest) != 0 || mask & !(sampleable & initialized & recoverable) != 0 {
            continue;
        }
        let count = standard.get(mip as usize).copied().unwrap_or(packed);
        let bytes = u64::from(count) * u64::from(layers) * TILE;
        if bytes == 0 || bytes > left { continue; }
        left -= bytes;
        result.push((mip, mask));
    }
    result
}

fn retirement_tiles(leases: &[(u32, TileLease)], groups: &[(u32, u32)],
    mut tiles: impl FnMut(u32) -> u64) -> Option<u64> {
    let mut total = 0u64;
    let mut ids = std::collections::HashSet::new();
    ids.try_reserve(leases.len()).ok()?;
    for &(mip, _) in groups {
        let expected = tiles(mip);
        let mut actual = 0u64;
        for (_, lease) in leases.iter().filter(|(group, _)| *group == mip) {
            if !ids.insert(lease.id) { return None; }
            actual = actual.checked_add(lease.runs.iter().map(|&(_, n)| u64::from(n)).sum())?;
        }
        if expected == 0 || expected != actual { return None; }
        total = total.checked_add(actual)?;
    }
    (total != 0).then_some(total)
}

/// Select complete eligible groups which could empty one physical heap.
/// Free runs alone cannot fund a separately committed ordinary texture.
/// Include the full cost of each group even if it spans several heaps.
/// The snapshot is advisory: another required writer can consume its
/// free runs, so the caller must still trim an actually empty heap.
fn heap_release_groups<B>(pool: &TilePool<B>, leases: &[(u32, TileLease)],
    eligible: &[(u32, u32)], limit: u64) -> Vec<(u32, u32)> {
    let mut costs = [0u64; 16];
    let mut heaps = std::collections::HashMap::<usize, (u64, u32)>::new();
    let mut ids = std::collections::HashSet::new();
    if heaps.try_reserve(leases.len()).is_err() || ids.try_reserve(leases.len()).is_err() {
        return Vec::new();
    }
    for (group, lease) in leases {
        if *group >= 16 || !eligible.iter().any(|(mip, _)| mip == group) { continue; }
        if !ids.insert(lease.id) || pool.live.get(&lease.id) != Some(lease) {
            return Vec::new();
        }
        let tiles: u64 = lease.runs.iter().map(|&(_, n)| u64::from(n)).sum();
        costs[*group as usize] = costs[*group as usize].saturating_add(tiles.saturating_mul(TILE));
        let entry = heaps.entry(lease.index).or_default();
        entry.0 = entry.0.saturating_add(tiles);
        entry.1 |= 1 << group;
    }
    let mut best = None;
    for (index, (tiles, mask)) in heaps {
        let Some(Some(heap)) = pool.heaps.get(index) else { continue; };
        if tiles == 0 || tiles.saturating_add(u64::from(heap.free_tiles())) != u64::from(HEAP_TILES)
            || pool.pending.iter().any(|p| p.index == index) { continue; }
        let cost = costs.iter().enumerate().filter(|(i, _)| mask & (1 << i) != 0)
            .fold(0u64, |sum, (_, bytes)| sum.saturating_add(*bytes));
        if cost != 0 && cost <= limit && best.is_none_or(|(prior, prior_index, _)| (cost, index) < (prior, prior_index)) {
            best = Some((cost, index, mask));
        }
    }
    let Some((_, _, mask)) = best else { return Vec::new(); };
    let mut groups = Vec::new();
    if groups.try_reserve_exact(eligible.len()).is_err() { return groups; }
    groups.extend(eligible.iter().copied().filter(|(mip, _)| *mip < 16 && mask & (1 << mip) != 0));
    groups
}

// Separate fallible preparation from the irreversible queue boundary.
// No clones of the per-lease run buffers are needed.
fn prepare_retired<T>(owners: &[T], selected: impl Fn(&T) -> bool) -> Option<Vec<T>> {
    let count = owners.iter().filter(|owner| selected(owner)).count();
    let mut retired = Vec::new();
    retired.try_reserve_exact(count).ok()?;
    Some(retired)
}

fn transfer_retired<T>(owners: &mut Vec<T>, mut retired: Vec<T>,
    selected: impl Fn(&T) -> bool) -> Vec<T> {
    retired.extend(owners.extract_if(.., |owner| selected(owner)));
    retired
}

#[test]
fn cpu_b134_retirement_preparation_preserves_owner_and_moves_exact_runs() {
    let mut owners = vec![
        (0, TileLease { id: 1, index: 0, runs: vec![(1, 2)] }),
        (1, TileLease { id: 2, index: 0, runs: vec![(3, 2)] }),
        (0, TileLease { id: 3, index: 1, runs: vec![(7, 1)] }),
        (2, TileLease { id: 4, index: 0, runs: vec![(5, 1)] }),
    ];
    let selected = |owner: &(u32, TileLease)| owner.0 == 0;
    let expected = owners.clone();
    let first = owners[0].1.runs.as_ptr();
    let last = owners[2].1.runs.as_ptr();
    let refused = prepare_retired(&owners, selected).unwrap();
    drop(refused); // no queue admission
    assert_eq!(owners, expected);
    let prepared = prepare_retired(&owners, selected).unwrap();
    let capacity = prepared.capacity();
    let retired = transfer_retired(&mut owners, prepared, selected);
    assert_eq!(retired.capacity(), capacity);
    assert_eq!(retired.iter().map(|(_, lease)| lease.id).collect::<Vec<_>>(), [1, 3]);
    assert_eq!(owners.iter().map(|(_, lease)| lease.id).collect::<Vec<_>>(), [2, 4]);
    assert_eq!(retired[0].1.runs.as_ptr(), first);
    assert_eq!(retired[1].1.runs.as_ptr(), last);
}

#[test]
fn cpu_b119_committed_relief_selects_only_groups_that_could_empty_heap() {
    let mut pool = TilePool::new();
    for heap in [1u8, 2, 3] {
        pool.heaps.push(Some(Heap { auto_retire: false, heap, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
    }
    // The cheapest group alone shares a heap with a protected owner.
    let small = pool.take_runs(0, 2).unwrap();
    let protected = pool.take_runs(0, 1).unwrap();
    // Group 1 spans two heaps; heap 1 cannot empty without group 2.
    let split_a = pool.take_runs(1, 8).unwrap();
    let split_b = pool.take_runs(0, 4).unwrap();
    let last = pool.take_runs(1, 3).unwrap();
    let pending = pool.take_runs(2, 1).unwrap();
    let third = pool.take_runs(2, 1).unwrap();
    pool.return_lease(pending, 9, 8);
    let leases = vec![(0, small), (1, split_a), (1, split_b), (2, last), (3, third.clone())];
    let eligible = [(0, 1), (1, 2), (2, 4), (3, 8)];
    assert!(heap_release_groups(&pool, &leases, &eligible, 14*TILE).is_empty());
    assert_eq!(heap_release_groups(&pool, &leases, &eligible, 15*TILE), vec![(1, 2), (2, 4)]);
    pool.reclaim(9);
    assert_eq!(heap_release_groups(&pool, &leases, &eligible, TILE), vec![(3, 8)]);
    let mut stale = leases.clone();
    stale.last_mut().unwrap().1.id += 100;
    assert!(heap_release_groups(&pool, &stale, &eligible, 64*TILE).is_empty());
    assert!(pool.live.contains_key(&protected.id));
    assert!(pool.live.contains_key(&third.id));
}

/// What is given so far to one texture.
struct Given {
    /// Per level with tiles of its own: whether it has them.
    levels: Vec<bool>,
    /// Whether the small levels the card packs together have theirs.
    packed: bool,
    /// Exact leases held by the resource until its final native reference.
    leases: Vec<(u32, TileLease)>,
    /// A mapping may have been sent without a usable signal. Keep every
    /// issued lease; do not map over this uncertain resource again.
    failed: bool,
    // Only the ordinary queue's successful upload signal can establish
    // initialized coverage. Mapping fences alone cannot do so.
    initialized: MipInitialization,
    upload_fence: Option<ID3D12Fence>,
    // Only this completed private initialization may hand ownership to a
    // different ordinary fence. All subsequent fence identities are exact.
    initial_after: Option<u64>,
    // Every outstanding COPY occurrence retains its private predecessor
    // fences, even when a later ordinary upload replaces its snapshot.
    copy_completions: CopyCompletionLedger<crate::texture::ahead::ReservedCopyCompletion>,
    snapshot: Option<ResidentSnapshot>,
    // Per-source-mip proof from the exact private full capture. Only
    // the immutable sparse path can establish this extra evidence.
    private_levels: Option<Box<[crate::texture::Digest; 16]>>,
    gpu_written: bool,
    pins: MipPins,
    pending_pins: MipPins,
    // Short-lived source validation readers exclude even the settled
    // restore lane, which may otherwise refresh with recorded pins.
    private_readers: u32,
    refreshing: u32,
    restoring: bool,
    // Planned union from the exclusive restore permit, only when it
    // retains complete historical per-level lineage. This is a null
    // demand's source preflight scope, never initialized coverage.
    restore_selected_union: Option<u32>,
    restore_quarantined: bool,
    // Weak so the exact issued transfer (which retains this owner)
    // can be joined without creating a native lifetime cycle.
    background_restore: Option<std::sync::Weak<crate::texture::ahead::BackgroundRestore>>,
    // The unpublished native texture is retained by its initial flight.
    // Weak ownership prevents a cycle through the native tile notice.
    initial_receipt: Option<std::sync::Weak<crate::texture::ahead::InitialQueueReceipt>>,
    reservation: MappingSlot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MappingStamp {
    id: u64,
    requested: u32,
    upload_held: Option<u32>,
}

#[derive(Default)]
struct MappingSlot {
    next: u64,
    active: Option<MappingStamp>,
}

impl MappingSlot {
    fn claim(&mut self, requested: u32, upload_held: Option<u32>) -> Option<MappingStamp> {
        if self.active.is_some() { return None; }
        let id = self.next.checked_add(1)?;
        self.next = id;
        let stamp = MappingStamp { id, requested, upload_held };
        self.active = Some(stamp);
        Some(stamp)
    }

    fn release(&mut self, stamp: MappingStamp) -> bool {
        if self.active != Some(stamp) { return false; }
        self.active = None;
        true
    }

    fn permits_refresh(&self, held: u32) -> bool {
        self.active.is_none_or(|stamp| held & !stamp.requested == 0
            && stamp.upload_held.is_none_or(|expected| expected == held))
    }
}

struct MappingClaim {
    owner: Arc<Tiled>,
    stamp: MappingStamp,
}

impl Drop for MappingClaim {
    fn drop(&mut self) {
        let mut given = self.owner.given.lock().unwrap_or_else(|e| e.into_inner());
        assert!(given.reservation.release(self.stamp), "stale mapping reservation");
    }
}

/// Drop returns only reservations that have not crossed the queue boundary.
/// Taking the parts transfers that obligation to the submission code.
struct UnissuedReservations<T, R: FnMut(T)> {
    parts: Option<RequiredReservations<T>>,
    rollback: R,
}

impl<T, R: FnMut(T)> UnissuedReservations<T, R> {
    fn new(parts: RequiredReservations<T>, rollback: R) -> Self {
        Self { parts: Some(parts), rollback }
    }

    fn take(&mut self) -> RequiredReservations<T> {
        self.parts.take().expect("unissued mapping reservation")
    }
}

impl<T, R: FnMut(T)> Drop for UnissuedReservations<T, R> {
    fn drop(&mut self) {
        if let Some(reserved) = self.parts.take() {
            for (_, slices) in reserved {
                for part in slices.into_iter().flatten() { (self.rollback)(part); }
            }
        }
    }
}

/// Exclusive, unissued reservation for an exact native generation.
/// The native owner does not retain this object; the caller may store it
/// beside an unpublished HostTexture without a reference cycle.
pub(crate) struct MappingReservation {
    // Drop order matters: return unissued leases before unlocking the
    // mapping claim and allowing another owner to reserve.
    reserved: UnissuedReservations<(ID3D12Heap, TileLease), fn((ID3D12Heap, TileLease))>,
    claim: MappingClaim,
    texture: ID3D12Resource,
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    before: u32,
}

// SAFETY: the D3D12 objects are free-threaded, and the exclusive claim
// and its leases can only be consumed once.
unsafe impl Send for MappingReservation {}

impl MappingReservation {
    /// Only call at the serialized ordinary submission boundary.
    /// The token is consumed; failed preflight cannot later be retried.
    pub(crate) fn map_on(mut self, queue: &ID3D12CommandQueue) -> RequiredMapping {
        let owner = self.claim.owner.clone();
        let stamp = self.claim.stamp;
        let mut given = owner.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.failed { return RequiredMapping::Uncertain; }
        if given.private_readers != 0 || given.reservation.active != Some(stamp)
            || !owner.matches_native(&self.texture)
            || self.queue.as_raw() != queue.as_raw()
            || self.before != owner.every_level() & !owner.without_locked(&given, owner.every_level())
        {
            return RequiredMapping::Refused;
        }
        if let Some(held) = stamp.upload_held {
            if !refresh_allowed(held, given.pins.mask() | given.pending_pins.mask(), given.failed, given.gpu_written)
                || held | owner.card.load(Ordering::Relaxed) != stamp.requested
            {
                return RequiredMapping::Refused;
            }
        }
        let reserved = self.reserved.take();
        let result = owner.submit_required_leases(&mut given, queue, &self.device,
            &self.texture, self.before, stamp.requested, reserved);
        match result {
            RequiredMapping::Ready { mapped, changed } if stamp.upload_held.is_some() => {
                let held = stamp.upload_held.unwrap();
                owner.held.store(held, Ordering::Relaxed);
                let shown = owner.update_required_shown(stamp.requested, mapped);
                RequiredMapping::Ready { mapped, changed: changed || shown }
            }
            other => other,
        }
    }
}

#[derive(Default)]
struct MipPins([u32; 16]);

impl MipPins {
    fn acquire(&mut self, requested: u32, completed: u32) -> bool {
        if requested == 0 || requested & !completed != 0 || requested & !0xffff != 0
            || self.0.iter().enumerate().any(|(i, &n)| requested & (1 << i) != 0 && n == u32::MAX)
        { return false; }
        for (i, n) in self.0.iter_mut().enumerate() {
            if requested & (1 << i) != 0 { *n += 1; }
        }
        true
    }

    fn release(&mut self, mask: u32) {
        for (i, n) in self.0.iter_mut().enumerate() {
            if mask & (1 << i) != 0 {
                *n = n.checked_sub(1).expect("sampleable pin count");
            }
        }
    }

    fn mask(&self) -> u32 {
        self.0.iter().enumerate().fold(0, |mask, (i, &n)| if n != 0 { mask | (1 << i) } else { mask })
    }
}

fn refresh_allowed(held: u32, pinned: u32, failed: bool, gpu_written: bool) -> bool {
    // A descriptor pin is a snapshot lease, not merely a promise that the
    // mapping stays allocated. Rewriting any mip while a consumer may still
    // sample this native generation would race its reads. Refresh only after
    // every sampleable pin has retired behind its list's submission fence.
    held != 0 && pinned == 0 && !failed && !gpu_written
}

/// Exact native tile owner retained by a descriptor and its recorded users.
/// This protects mappings and prevents in-place refresh while the pin is
/// alive, but it cannot prevent the title from changing its source memory.
/// The consuming record must also retain its native HostTexture.
pub(crate) struct SampleablePin {
    owner: Arc<Tiled>,
    mask: u32,
}

impl SampleablePin {
    pub(crate) fn mask(&self) -> u32 { self.mask }
    pub(crate) fn belongs_to(&self, owner: &Arc<Tiled>) -> bool { Arc::ptr_eq(&self.owner, owner) }
}

impl Drop for SampleablePin {
    fn drop(&mut self) {
        self.owner.given.lock().unwrap_or_else(|e| e.into_inner()).pins.release(self.mask);
    }
}

/// Freeze the complete mapped union while the static reader validates
/// source bytes. The ordinary per-view pin survives this short guard;
/// the guard itself never authorizes a descriptor or a pending demand.
pub(crate) struct PrivateReadUnion {
    owner: Arc<Tiled>,
    mapped: u32,
    source: u32,
    snapshot: ResidentSnapshot,
    fence: ID3D12Fence,
}

impl PrivateReadUnion {
    pub(crate) fn source_mask(&self) -> u32 { self.source }

    pub(crate) fn current(&self, texture: &ID3D12Resource) -> bool {
        let given = self.owner.given.lock().unwrap_or_else(|e| e.into_inner());
        given.private_readers != 0
            && self.owner.private_read_coverage(&given, texture, self.source) == Some((self.mapped, self.source))
            && given.snapshot == Some(self.snapshot)
            && given.upload_fence.as_ref().is_some_and(|fence| fence.as_raw() == self.fence.as_raw())
    }
}

impl Drop for PrivateReadUnion {
    fn drop(&mut self) {
        let mut given = self.owner.given.lock().unwrap_or_else(|e| e.into_inner());
        given.release_private_reader(self.mapped);
    }
}

/// A sealed private slot's demand, NOT evidence of initialized native
/// data. The slot remains a null placeholder until the exact submission
/// restores and validates its range. It protects already mapped siblings
/// and excludes the start of a new non-submission refresh until the
/// reservation retires. An already admitted restore retains mutation
/// ownership; a demand acquired during it is still only a null slot.
pub(crate) struct DemandPin {
    owner: Arc<Tiled>,
    mask: u32,
}

/// Recording-time commitment requirement, not a source content or
/// physical sampling proof. An issued restore can temporarily erase
/// its snapshot, so retain the whole-source requirement in that case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PendingSourceScope {
    Whole,
    Selected(u32),
}

impl PendingSourceScope {
    pub(crate) fn covers(self, later: Self) -> bool {
        match (self, later) {
            (Self::Whole, _) => true,
            (Self::Selected(checked), Self::Selected(required)) =>
                required != 0 && required & !checked == 0,
            _ => false,
        }
    }
}

fn pending_restore_source_scope(standard: &[u32], packed: u32, levels: u32,
    layers: u32, before: u32, requested: u32, retained_levels: bool)
    -> Option<PendingSourceScope> {
    let (coverage, _) = refresh_or_restore_plan(standard, packed, levels, layers, before, requested)?;
    let all = (1u32 << levels) - 1;
    Some(if retained_levels && coverage != all {
        PendingSourceScope::Selected(coverage)
    } else { PendingSourceScope::Whole })
}

#[test]
fn cpu_b160_pending_scope_matches_restore_union_and_fallback() {
    use PendingSourceScope::*;
    let standard = [12, 4, 1];
    // Demand a single standard mip, but the existing packed siblings
    // and retained standard mip are also required for a restore.
    let scope = |before, requested, retained|
        pending_restore_source_scope(&standard, 2, 6, 4, before, requested, retained);
    assert_eq!(scope(0b111100, 2, true), Some(Selected(0b111110)));
    assert_eq!(scope(0b111100, 1, true), Some(Selected(0b111101)));
    assert_eq!(scope(0b111100, 0b010000, true), Some(Selected(0b111100)));
    assert_eq!(scope(0b111110, 1, true), Some(Whole));
    assert_eq!(scope(0b111100, 2, false), Some(Whole));
    assert_eq!(scope(0b010100, 2, true), None);
    assert_eq!(scope(0b111100, 0, true), None);
    assert_eq!(scope(0b111100, 1 << 6, true), None);
    // A concurrent expansion, legacy fallback or in-flight operation
    // must not be admitted by a now-incomplete selected check.
    let checked = Selected(0b111110);
    assert!(checked.covers(Selected(0b111100)));
    assert!(checked.covers(checked));
    assert!(!checked.covers(Selected(0b111101)));
    assert!(!checked.covers(Whole));
    assert!(!checked.covers(Selected(0)));
    assert!(Whole.covers(checked));
}

impl DemandPin {
    pub(crate) fn mask(&self) -> u32 { self.mask }
    pub(crate) fn belongs_to(&self, owner: &Arc<Tiled>) -> bool { Arc::ptr_eq(&self.owner, owner) }

    /// Recompute under the same owner lock as begin_submission_refresh.
    /// A null slot must never rely on an unqualified or stale union.
    /// Release the lock before checking guest pages; the caller checks
    /// the scope again afterwards. Actual submission revalidates anew.
    pub(crate) fn source_scope(&self) -> Option<PendingSourceScope> {
        let owner = &self.owner;
        let given = owner.given.lock().unwrap_or_else(|e| e.into_inner());
        let all = owner.every_level();
        if self.mask == 0 || self.mask & !all != 0
            || self.mask & !given.pending_pins.mask() != 0
            || given.failed || given.restore_quarantined || given.gpu_written
            || given.reservation.active.is_some() || !owner.native_attached.load(Ordering::Acquire)
            || owner.held.load(Ordering::Relaxed) != all
            || owner.card.load(Ordering::Relaxed) != 0 || owner.claimed.load(Ordering::Relaxed) != 0 {
            return None;
        }
        if given.restoring {
            if given.refreshing != 1 { return None; }
            return match given.restore_selected_union {
                Some(union) => pending_restore_source_scope(&owner.standard, owner.packed,
                    owner.levels, owner.layers, union, self.mask, true),
                None => Some(PendingSourceScope::Whole),
            };
        }
        if given.refreshing != 0 || given.snapshot?.source_held != all { return None; }
        let before = owner.sampleable_locked(&given);
        if before == 0 || before != all & !owner.without_locked(&given, all) { return None; }
        pending_restore_source_scope(&owner.standard, owner.packed, owner.levels,
            owner.layers, before, self.mask, given.private_levels.is_some())
    }
}

impl Drop for DemandPin {
    fn drop(&mut self) {
        self.owner.given.lock().unwrap_or_else(|e| e.into_inner()).pending_pins.release(self.mask);
    }
}

/// A captured full-mip source is allowed to overwrite the reserved native
/// identity only if all already-published mip pins have source coverage.
/// New publications are excluded during assembly and queue submission.
pub(crate) struct RefreshPermit {
    owner: Arc<Tiled>,
    held: u32,
}

impl RefreshPermit {
    pub(crate) fn matches(&self, owner: &Arc<Tiled>, held: u32) -> bool {
        Arc::ptr_eq(&self.owner, owner) && self.held == held
    }

    pub(crate) fn predecessors_valid(&self) -> bool {
        let given = self.owner.given.lock().unwrap_or_else(|e| e.into_inner());
        !given.failed && given.upload_predecessors_valid()
    }
}

impl Drop for RefreshPermit {
    fn drop(&mut self) {
        let mut given = self.owner.given.lock().unwrap_or_else(|e| e.into_inner());
        given.refreshing = given.refreshing.checked_sub(1).expect("reserved refresh count");
    }
}

/// Capacity for one private COPY witness, reserved before closed-list
/// assembly. An abandoned preparation returns its unused slot. Once
/// published, the native tile owner holds only the fence witness.
pub(crate) struct ReservedCopyClaim {
    owner: Arc<Tiled>,
    active: AtomicBool,
}

impl ReservedCopyClaim {
    pub(crate) fn matches(&self, owner: &Arc<Tiled>) -> bool {
        Arc::ptr_eq(&self.owner, owner) && self.active.load(Ordering::Acquire)
    }

    fn publish(&self, given: &mut Given,
        receipt: crate::texture::ahead::ReservedCopyCompletion) -> bool {
        if !self.active.swap(false, Ordering::AcqRel) { return false; }
        given.copy_completions.publish(receipt);
        true
    }
}

impl Drop for ReservedCopyClaim {
    fn drop(&mut self) {
        if self.active.load(Ordering::Acquire) {
            self.owner.given.lock().unwrap_or_else(|e| e.into_inner())
                .copy_completions.cancel();
        }
    }
}

/// Exclusive same-native restore, acquired while the Resource's made
/// identity is locked and every prior native/recorded use is retired.
/// New descriptor pins and pressure mappings are refused until Drop.
pub(crate) struct RestorePermit {
    owner: Arc<Tiled>,
    before: u32,
    coverage: u32,
    extra_bytes: u64,
    prior_digest: crate::texture::Digest,
    prior_digest_coherent: bool,
    prior_levels: Option<Box<[crate::texture::Digest; 16]>>,
    mapped: bool,
    receipt: Option<Arc<crate::texture::ahead::RestoreQueueReceipt>>,
    // Only the serialized, settled private submission may refresh
    // or expand mapped coverage while recorded descriptor leases survive.
    // A background restore always requires zero pins.
    submission: bool,
    required: bool,
}

/// Exact issue-time source evidence. Selected captures never invent a
/// whole-texture digest. The permit keeps the last actual full capture
/// separately from the per-level evidence for the current native bytes.
pub(crate) enum RestoreSourceProof {
    Full {
        digest: crate::texture::Digest,
        levels: Option<Box<[crate::texture::Digest; 16]>>,
    },
    Selected {
        coverage: u32,
        levels: Box<[crate::texture::Digest; 16]>,
    },
}

impl RestoreSourceProof {
    pub(crate) fn levels(&self) -> Option<&[crate::texture::Digest; 16]> {
        match self {
            Self::Full { levels, .. } => levels.as_deref(),
            Self::Selected { levels, .. } => Some(levels),
        }
    }
    pub(crate) fn full_digest(&self) -> Option<crate::texture::Digest> {
        match self {
            Self::Full { digest, .. } => Some(*digest),
            Self::Selected { .. } => None,
        }
    }
}

fn restore_pins_allowed(submission: bool, before: u32, coverage: u32, pinned: u32) -> bool {
    if submission {
        before & !coverage == 0 && pinned & !before == 0
    } else {
        pinned == 0
    }
}

impl RestorePermit {
    pub(crate) fn before(&self) -> u32 { self.before }
    pub(crate) fn coverage(&self) -> u32 { self.coverage }
    pub(crate) fn extra_bytes(&self) -> u64 { self.extra_bytes }
    pub(crate) fn changes_mapping(&self) -> bool { self.before != self.coverage }
    pub(crate) fn submission_refresh(&self) -> bool { self.submission }
    pub(crate) fn required_restore(&self) -> bool { self.required }
    pub(crate) fn register_background(&self,
        flight: &Arc<crate::texture::ahead::BackgroundRestore>) -> bool {
        let mut given = self.owner.given.lock().unwrap_or_else(|e| e.into_inner());
        if self.submission || self.required || !self.mapped || !given.restoring
            || given.refreshing != 1 || given.background_restore.is_some()
            || given.failed || given.restore_quarantined { return false; }
        given.background_restore = Some(Arc::downgrade(flight));
        true
    }
    /// Keep this issued permit unavailable while completion is unproved.
    /// A failed signal or removed device also invalidates the owner.
    pub(crate) fn quarantine_transfer(&self, failed: bool) {
        let mut given = self.owner.given.lock().unwrap_or_else(|e| e.into_inner());
        if self.mapped && given.restoring {
            given.restore_quarantined = true;
            if failed {
                given.failed = true;
                given.snapshot = None;
                given.private_levels = None;
                given.initialized = MipInitialization::default();
            }
        }
    }
    fn pins_allowed(&self, pinned: u32, _pending: u32) -> bool {
        // A demand lease is a null descriptor, not a native read.
        // Quiescent restore starts with no leases, but new demand may
        // arrive while this exact permit holds sampling exclusion. It
        // cannot expand the issued copy; its submission must restore
        // any additional groups independently.
        restore_pins_allowed(self.submission, self.before, self.coverage, pinned)
    }
    pub(crate) fn needs_copy(&self, digest: crate::texture::Digest) -> bool {
        self.changes_mapping() || !self.prior_digest_coherent || digest != self.prior_digest
    }

    /// A complete historical capture supplies lineage for all mips.
    /// Later selected transfers may update individual level proofs
    /// without claiming a new coherent full capture.
    pub(crate) fn has_retained_levels(&self) -> bool {
        self.prior_levels.is_some()
    }

    /// Remapping still reinitializes the entire union. With unchanged
    /// mapping, completed and unchanged source groups can stay resident.
    pub(crate) fn copy_mask(&self, digest: crate::texture::Digest,
        levels: Option<&[crate::texture::Digest; 16]>) -> u32 {
        if self.changes_mapping() { return self.coverage; }
        if self.prior_digest_coherent && digest == self.prior_digest { return 0; }
        let (Some(old), Some(new)) = (self.prior_levels.as_deref(), levels) else {
            return self.coverage;
        };
        changed_source_levels(old, new) & self.coverage
    }

    pub(crate) fn copy_mask_for(&self, proof: &RestoreSourceProof) -> Option<u32> {
        match proof {
            RestoreSourceProof::Full { digest, levels } =>
                Some(self.copy_mask(*digest, levels.as_deref())),
            RestoreSourceProof::Selected { coverage, levels } => {
                let old = self.prior_levels.as_deref()?;
                if *coverage != self.coverage || self.coverage == 0 || self.coverage == self.owner.every_level()
                    || self.coverage & !self.owner.every_level() != 0 { return None; }
                if self.changes_mapping() { return Some(self.coverage); }
                Some(changed_source_levels(old, levels) & self.coverage)
            }
        }
    }

    /// Publish only the actual copied level evidence, keeping the old
    /// real whole digest as historical lineage. A selected operation
    /// cannot reestablish coherent whole-digest equality once lost.
    fn completed_lineage(&self, proof: RestoreSourceProof)
        -> Option<(crate::texture::Digest, bool, Option<Box<[crate::texture::Digest; 16]>>)> {
        match proof {
            RestoreSourceProof::Full { digest, levels } => Some((digest, true, levels)),
            RestoreSourceProof::Selected { coverage, mut levels } => {
                if coverage != self.coverage { return None; }
                let old = self.prior_levels.as_deref()?;
                let changed = changed_source_levels(old, &levels) & self.coverage;
                for (mip, level) in levels.iter_mut().enumerate() {
                    if self.coverage & (1 << mip) == 0 { *level = old[mip]; }
                }
                Some((self.prior_digest, self.prior_digest_coherent && changed == 0, Some(levels)))
            }
        }
    }

    /// Only nonresident source groups changed. No native mutation or
    /// fabricated fence is needed: publish the updated full-source
    /// lineage against the exact still-completed resident proof.
    pub(crate) fn finish_unchanged(&self, digest: crate::texture::Digest,
        levels: Option<Box<[crate::texture::Digest; 16]>>) -> bool {
        if self.mapped || self.changes_mapping() || self.copy_mask(digest, levels.as_deref()) != 0 {
            return false;
        }
        let mut given = self.owner.given.lock().unwrap_or_else(|e| e.into_inner());
        if !given.restoring || given.refreshing != 1 || !self.pins_allowed(given.pins.mask(), given.pending_pins.mask())
            || given.gpu_written || given.failed || given.reservation.active.is_some()
            || self.owner.sampleable_locked(&given) != self.before
            || !given.snapshot.is_some_and(|proof| proof.digest == self.prior_digest
                && proof.digest_coherent == self.prior_digest_coherent) {
            return false;
        }
        let snapshot = given.snapshot.as_mut().expect("validated proof");
        snapshot.digest = digest;
        snapshot.digest_coherent = true;
        given.private_levels = levels;
        true
    }
    pub(crate) fn belongs_to(&self, owner: &Arc<Tiled>) -> bool {
        Arc::ptr_eq(&self.owner, owner)
    }

    pub(crate) fn map(&mut self, receipt: &Arc<crate::texture::ahead::RestoreQueueReceipt>,
        proof: &RestoreSourceProof, allocation_refused: &mut bool,
        recovery: Option<&RecoveryCapacity>) -> RequiredMapping {
        let texture = receipt.destination();
        let Some(copied) = self.copy_mask_for(proof) else { return RequiredMapping::Refused; };
        let mut given = self.owner.given.lock().unwrap_or_else(|e| e.into_inner());
        if recovery.is_some_and(|owner| !self.required
            || self.submission != (owner.lane == RecoveryLane::Settled)
            || !owner.still_admitted())
            || self.mapped || !given.restoring || given.refreshing != 1 || !self.pins_allowed(given.pins.mask(), given.pending_pins.mask())
            || given.gpu_written || given.failed || given.reservation.active.is_some()
            || !self.owner.matches_native(texture)
            || !receipt.matches_transfer(self.owner.native, self.before, self.coverage, copied)
            || self.owner.sampleable_locked(&given) != self.before
            || self.receipt.is_some() || !receipt.begin_mapping() {
            return RequiredMapping::Refused;
        }
        // Bind before the first possible native mapping, even if that
        // mapping refuses or its queue signal becomes uncertain.
        self.receipt = Some(receipt.clone());
        let result = if self.changes_mapping() {
            self.owner.map_required_locked_report(&mut given, receipt.mapping_queue(), receipt.device(), texture,
                self.coverage, 0, true, allocation_refused, recovery, self.required)
        } else {
            RequiredMapping::Ready { mapped: self.before, changed: false }
        };
        let result = observe_restore_mapping(&mut given, self.coverage, self.changes_mapping(), result);
        if matches!(result, RequiredMapping::Ready { .. }) {
            if !receipt.mark_mapped() {
                given.failed = true;
                return RequiredMapping::Uncertain;
            }
            self.mapped = true;
        }
        result
    }

    pub(crate) fn finish(&self, proof: RestoreSourceProof, copied: u32,
        receipt: &Arc<crate::texture::ahead::RestoreQueueReceipt>) -> bool {
        if !self.receipt.as_ref().is_some_and(|bound| Arc::ptr_eq(bound, receipt))
            || !receipt.matches_transfer(self.owner.native, self.before, self.coverage, copied) { return false; }
        let Some(fence) = receipt.completed_fence() else { return false; };
        let after = 1;
        let mut given = self.owner.given.lock().unwrap_or_else(|e| e.into_inner());
        let all = self.owner.every_level();
        if !self.mapped || !given.restoring || given.refreshing != 1 || given.failed || given.gpu_written
            || given.reservation.active.is_some() || !self.pins_allowed(given.pins.mask(), given.pending_pins.mask())
            || given.snapshot.is_some() || given.initialized.ordered() != 0
            || self.owner.held.load(Ordering::Relaxed) != all
            || self.owner.card.load(Ordering::Relaxed) != 0
            || self.owner.claimed.load(Ordering::Relaxed) != 0
            || !self.owner.native_attached.load(Ordering::Acquire)
            || all & !self.owner.without_locked(&given, all) != self.coverage
            || copied == 0 || copied & !self.coverage != 0
            || self.copy_mask_for(&proof) != Some(copied)
            || unsafe { fence.GetCompletedValue() } != 1 {
            return false;
        }
        let Some((digest, digest_coherent, levels)) = self.completed_lineage(proof) else { return false; };
        if !given.retire_copy_completions() { return false; }
        given.upload_fence = Some(fence.clone());
        given.initial_after = Some(after);
        given.initialized.note(self.coverage, after);
        given.snapshot = Some(ResidentSnapshot { held: self.coverage, source_held: all,
            mapped: self.coverage, digest, digest_coherent, after, reusable: self.coverage == all });
        given.private_levels = levels;
        self.owner.update_required_shown(self.coverage, self.coverage);
        true
    }
}

fn changed_source_levels(old: &[crate::texture::Digest; 16], new: &[crate::texture::Digest; 16]) -> u32 {
    old.iter().zip(new).enumerate().fold(0, |mask, (mip, (a, b))|
        if a != b { mask | (1 << mip) } else { mask })
}

impl Drop for RestorePermit {
    fn drop(&mut self) {
        let mut given = self.owner.given.lock().unwrap_or_else(|e| e.into_inner());
        assert!(given.restoring, "restore owner");
        given.background_restore = None;
        given.restoring = false;
        given.restore_selected_union = None;
        given.restore_quarantined = false;
        given.refreshing = given.refreshing.checked_sub(1).expect("restore permit");
    }
}

fn observe_restore_mapping(given: &mut Given, coverage: u32, changes_mapping: bool,
    result: RequiredMapping) -> RequiredMapping {
    if matches!(result, RequiredMapping::Uncertain) {
        // The mapping ledger retains the native texture and its possibly
        // mapped leases. No transfer command was issued, so do not publish
        // previous contents or treat those leases as unissued on refusal.
        given.failed = true;
        given.snapshot = None;
        given.private_levels = None;
        given.initialized = MipInitialization::default();
        return result;
    }
    let RequiredMapping::Ready { mapped, changed } = result else { return result; };
    // A ready result has reached the transfer boundary. Invalidate the
    // previous contents before accepting or rejecting its exact geometry.
    given.snapshot = None;
    given.private_levels = None;
    given.initialized = MipInitialization::default();
    if mapped != coverage || changed != changes_mapping {
        given.failed = true;
        return RequiredMapping::Uncertain;
    }
    result
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ResidentSnapshot {
    held: u32,
    source_held: u32,
    mapped: u32,
    digest: crate::texture::Digest,
    // This remains the last actual whole-source digest even when a
    // subsequent partial upload has made it historical-only.
    digest_coherent: bool,
    after: u64,
    // A surviving view may still use the completed source-backed mips,
    // but the digest of a pre-eviction full copy cannot justify reuse.
    reusable: bool,
}

/// Source bytes observed for one exact native identity. This is not
/// physical coverage or an eviction authorization until compared under
/// that owner's lock immediately before the retirement operation.
pub(crate) struct EvictionSource {
    native: usize,
    proof: RestoreSourceProof,
}

/// Capture only exact completed resident source groups when retained
/// level lineage is available. Otherwise preserve the original whole
/// chain capture, including the real full-source digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EvictionCaptureScope {
    Whole,
    Selected(u32),
}

impl EvictionCaptureScope {
    pub(crate) fn capture(self,
        selected: impl FnOnce(u32) -> Option<Box<[crate::texture::Digest; 16]>>,
        whole: impl FnOnce() -> Option<(crate::texture::Digest, Option<Box<[crate::texture::Digest; 16]>>)>)
        -> Option<RestoreSourceProof> {
        match self {
            Self::Selected(coverage) => Some(RestoreSourceProof::Selected {
                coverage, levels: selected(coverage)?,
            }),
            Self::Whole => {
                let (digest, levels) = whole()?;
                Some(RestoreSourceProof::Full { digest, levels })
            }
        }
    }
}

fn eviction_capture_scope(all: u32, sampleable: u32, retained_levels: bool)
    -> Option<EvictionCaptureScope> {
    if sampleable == 0 || sampleable & !all != 0 { return None; }
    Some(if retained_levels && sampleable != all {
        EvictionCaptureScope::Selected(sampleable)
    } else { EvictionCaptureScope::Whole })
}

impl EvictionSource {
    /// The locked owner may have refreshed or changed mapping while
    /// the capture was outside its lock. A selected proof must still
    /// cover the exact completed range and match the current lineage.
    fn recoverable(&self, snapshot: ResidentSnapshot, all: u32, sampleable: u32,
        prior: Option<&[crate::texture::Digest; 16]>) -> u32 {
        if snapshot.source_held != all || sampleable == 0 || sampleable & !all != 0 {
            return 0;
        }
        match &self.proof {
            RestoreSourceProof::Full { digest, levels } =>
                recoverable_source_groups(sampleable, snapshot.matches_digest(*digest),
                    prior, levels.as_deref()),
            RestoreSourceProof::Selected { coverage, levels } => {
                if *coverage != sampleable || *coverage == all { return 0; }
                // Selected bytes never authorize the full-digest fast
                // path, even when the owner's old digest is coherent.
                recoverable_source_groups(*coverage, false, prior, Some(levels))
            }
        }
    }
}

fn recoverable_source_groups(sampleable: u32, full_match: bool,
    prior: Option<&[crate::texture::Digest; 16]>,
    current: Option<&[crate::texture::Digest; 16]>) -> u32 {
    if full_match { return sampleable; }
    let (Some(prior), Some(current)) = (prior, current) else { return 0; };
    prior.iter().zip(current).enumerate().fold(0, |mask, (mip, (a, b))|
        if a == b { mask | (sampleable & (1 << mip)) } else { mask })
}

#[test]
fn cpu_b161_selected_eviction_requires_exact_current_coverage_and_lineage() {
    use EvictionCaptureScope::*;
    let all = 0b111111;
    let coverage = 0b111110;
    let old = crate::texture::digest(b"old");
    let new = crate::texture::digest(b"new");
    let mut levels = [old; 16];
    levels[1] = new;
    levels[4] = new;
    levels[5] = new;
    let scope = eviction_capture_scope(all, coverage, true).unwrap();
    assert_eq!(scope, Selected(coverage));
    assert_eq!(eviction_capture_scope(all, coverage, false), Some(Whole));
    assert_eq!(eviction_capture_scope(all, all, true), Some(Whole));
    assert_eq!(eviction_capture_scope(all, 0, true), None);
    assert_eq!(eviction_capture_scope(all, 1 << 6, true), None);
    let source = EvictionSource { native: 1, proof: scope.capture(|mask| {
        assert_eq!(mask, coverage);
        Some(Box::new(levels))
    }, || panic!("selected capture must not read whole source")).unwrap() };
    assert!(source.proof.full_digest().is_none());
    let snapshot = ResidentSnapshot { held: coverage, source_held: all, mapped: coverage,
        digest: old, digest_coherent: false, after: 1, reusable: false };
    let prior = [old; 16];
    assert_eq!(source.recoverable(snapshot, all, coverage, Some(&prior)), 0b001100);
    // The original whole digest cannot rescue changed selected groups,
    // even if the snapshot is still coherent with it.
    assert_eq!(source.recoverable(ResidentSnapshot { digest_coherent: true, ..snapshot },
        all, coverage, Some(&prior)), 0b001100);
    assert_eq!(source.recoverable(snapshot, all, coverage, None), 0);
    assert_eq!(source.recoverable(snapshot, all, all, Some(&prior)), 0);
    assert_eq!(source.recoverable(snapshot, all, 0b111100, Some(&prior)), 0);
    assert_eq!(source.recoverable(ResidentSnapshot { source_held: coverage, ..snapshot },
        all, coverage, Some(&prior)), 0);
    // A refresh during capture changes the comparison, not the
    // captured evidence. Only matching current groups can retire.
    let mut refreshed = prior;
    refreshed[2] = new;
    assert_eq!(source.recoverable(snapshot, all, coverage, Some(&refreshed)), 0b001000);
    assert_eq!(active_groups(&[12, 4, 2, 1], 2, 6, 4,
        coverage, coverage, coverage,
        source.recoverable(snapshot, all, coverage, Some(&refreshed)), 0, u64::MAX),
        vec![(3, 0b001000)]);
    assert!(scope.capture(|_| None, || panic!("failed selected read must refuse")).is_none());
    let legacy = EvictionSource { native: 1, proof: Whole.capture(|_| unreachable!(),
        || Some((old, None))).unwrap() };
    assert_eq!(legacy.recoverable(snapshot, all, coverage, None), 0);
    assert_eq!(legacy.recoverable(ResidentSnapshot { digest_coherent: true, ..snapshot },
        all, coverage, None), coverage);
}

#[test]
fn cpu_b113_eviction_source_only_authorizes_unchanged_completed_groups() {
    let original = [crate::texture::digest(b"old"); 16];
    let mut current = original;
    current[0] = crate::texture::digest(b"changed");
    current[3] = crate::texture::digest(b"changed tail");
    assert_eq!(recoverable_source_groups(0b11111, false, Some(&original), Some(&current)), 0b10110);
    assert_eq!(recoverable_source_groups(0b10110, true, None, None), 0b10110);
    assert_eq!(recoverable_source_groups(0b11111, false, Some(&original), None), 0);
    assert_eq!(recoverable_source_groups(0b11111, false, None, Some(&current)), 0);
    assert_eq!(recoverable_source_groups(0, false, Some(&original), Some(&current)), 0);
    // Fine group 0 changed, 1 is protected by a descriptor; native
    // packed group 3/4 is indivisible even if only one sibling changed.
    let groups = active_groups(&[8, 4, 2], 1, 5, 1,
        0b11111, 0b11111, 0b11111,
        recoverable_source_groups(0b11111, false, Some(&original), Some(&current)),
        0b00010, 16*TILE);
    assert_eq!(groups, vec![(2, 0b00100)]);
    // An old capture must not authorize a newly refreshed mip whose
    // current native content is different from the captured source.
    let mut newer = original;
    newer[2] = crate::texture::digest(b"new upload");
    assert_eq!(recoverable_source_groups(0b00100, false, Some(&newer), Some(&current)), 0);
}

impl ResidentSnapshot {
    fn matches_digest(self, digest: crate::texture::Digest) -> bool {
        self.digest_coherent && self.digest == digest
    }
    fn reusable(self, held: u32, mapped: u32, digest: crate::texture::Digest, initialized: u32, finished: u64, gpu_written: bool) -> bool {
        self.reusable && !gpu_written && held != 0 && held & !mapped == 0
            && self.held == held && self.mapped == mapped && self.matches_digest(digest)
            && initialized & mapped == mapped && mapping_landed(finished, self.after)
    }

    fn sampleable(self, mapped: u32, initialized: u32, finished: u64, gpu_written: bool) -> u32 {
        if gpu_written || self.mapped != mapped || !mapping_landed(finished, self.after) {
            return 0;
        }
        // A packed sibling may have been deliberately zero-filled. That
        // makes its storage initialized, but is not source-content proof.
        self.held & mapped & initialized
    }

    /// Full-source lineage and exact current completed coverage are
    /// different from full-upload reuse. A retired mip is never sampleable
    /// merely because its original source digest still matches.
    fn source_sampleable(self, all: u32, digest: crate::texture::Digest, mapped: u32,
        initialized: u32, finished: u64, gpu_written: bool) -> u32 {
        if all == 0 || self.source_held != all || !self.matches_digest(digest) { return 0; }
        self.sampleable(mapped, initialized, finished, gpu_written)
    }

    fn retire(self, mask: u32) -> Option<Self> {
        let held = self.held & !mask;
        (held != 0).then_some(Self { held, mapped: self.mapped & !mask,
            reusable: false, ..self })
    }

    fn replacement_digest(self, mapped: u32, initialized: u32, finished: u64,
        all: u32) -> Option<crate::texture::Digest> {
        (self.digest_coherent && all != 0 && self.source_held == all && self.held != 0
            && self.held == mapped && self.mapped == mapped
            && initialized & mapped == mapped && mapping_landed(finished, self.after))
            .then_some(self.digest)
    }
}

#[derive(Default)]
struct MipInitialization {
    first_after: [u64; 16],
    // Completed proof from the prior private fence, not a fabricated
    // value on the ordinary queue's fence.
    completed_prior: u32,
}

impl MipInitialization {
    fn note(&mut self, mask: u32, after: u64) -> bool {
        if after == 0 || after == u64::MAX { return false; }
        let mut changed = false;
        for (level, first) in self.first_after.iter_mut().enumerate() {
            if mask & !self.completed_prior & (1 << level) != 0 && (*first == 0 || after < *first) {
                *first = after;
                changed = true;
            }
        }
        changed
    }

    fn completed(&self, finished: u64) -> u32 {
        if finished == u64::MAX { return 0; }
        self.first_after.iter().enumerate().fold(self.completed_prior, |mask, (level, &after)| {
            if mapping_landed(finished, after) { mask | (1 << level) } else { mask }
        })
    }

    // These writes have been sent with a successful signal. They are
    // usable as predecessors ONLY by later commands on the same queue.
    // This is not completed/sampleable coverage.
    fn ordered(&self) -> u32 {
        self.first_after.iter().enumerate().fold(self.completed_prior, |mask, (level, &after)| {
            if after != 0 && after != u64::MAX { mask | (1 << level) } else { mask }
        })
    }

    fn clear(&mut self, mask: u32) {
        self.completed_prior &= !mask;
        for (level, first) in self.first_after.iter_mut().enumerate() {
            if mask & (1 << level) != 0 { *first = 0; }
        }
    }

    fn replace(&mut self, mask: u32, after: u64) {
        self.clear(mask);
        self.note(mask, after);
    }

    fn adopt_completed(&mut self, finished: u64) -> bool {
        if finished == u64::MAX || self.completed(finished) != self.ordered() { return false; }
        self.completed_prior = self.completed(finished);
        self.first_after = [0; 16];
        true
    }
}

/// A host texture made without memory, and the tiles its levels have been
/// given.
pub(crate) struct Tiled {
    // Exact attached native interface identity. The notice clears the
    // liveness bit before a later unrelated COM object can reuse the address.
    native: usize,
    native_attached: AtomicBool,
    /// Tiles of each level that has tiles of its own (level 0 first).
    standard: Vec<u32>,
    standard_widths: Vec<u32>,
    /// The tiles of the levels the card packs together (0: there are none);
    /// they are the levels from `standard.len()` on.
    packed: u32,
    /// Levels in all.
    levels: u32,
    /// Each array slice repeats the mip packing. Admission remains
    /// restricted until the upload and view paths support array residency.
    layers: u32,
    /// The bytes all its tiles would take.
    pub(crate) full: u64,
    given: Mutex<Given>,
    /// The first level a view of the texture may show: the first one that
    /// is held or was written by the card and has tiles (`u32::MAX`: none
    /// yet).
    shown: AtomicU32,
    /// The levels held at the last upload (a bit a level).
    held: AtomicU32,
    /// The levels the card itself wrote, in lists submitted so far.
    card: AtomicU32,
    /// The levels a recorded list of the card's own writes has already
    /// written with zeros first ([`Tiled::claim`]).
    claimed: AtomicU32,
}

impl Given {
    fn start_restore(&mut self, coverage: u32, all: u32, retained_levels: bool) {
        self.refreshing = 1;
        self.restoring = true;
        // The permit's actual capture uses selected source only with
        // retained lineage and a partial union. Keep the same condition
        // even after mapping invalidates the old resident snapshot.
        self.restore_selected_union = (retained_levels && coverage != all).then_some(coverage);
    }

    fn upload_predecessors_valid(&self) -> bool {
        !self.copy_completions.invalid.get()
            && match self.upload_fence {
                Some(_) => self.upload_seen().is_some(),
                None => self.copy_completions.receipts.is_empty(),
            }
    }

    fn upload_seen(&self) -> Option<u64> {
        let seen = unsafe { self.upload_fence.as_ref()?.GetCompletedValue() };
        qualify_upload_seen(self.initial_after, seen, None)?;
        if self.initial_after.is_some() && !self.copy_completions.receipts.is_empty() {
            return None;
        }
        self.copy_completions.qualify(seen, |copy| copy.observation())
    }

    /// A private queue may replace the ordinary lineage only when every
    /// prior COPY handoff and its transitive ordinary signal have landed.
    fn retire_copy_completions(&mut self) -> bool {
        if self.copy_completions.reserved != 0 || self.copy_completions.invalid.get() {
            return false;
        }
        if self.copy_completions.receipts.is_empty() { return true; }
        let Some(seen) = self.upload_seen() else { return false; };
        self.copy_completions.prune(seen, |copy| copy.observation())
            && self.copy_completions.receipts.is_empty()
    }

    fn acquire_private_reader(&mut self, mapped: u32) -> bool {
        let Some(readers) = self.private_readers.checked_add(1) else { return false; };
        if !self.pins.acquire(mapped, mapped) { return false; }
        self.private_readers = readers;
        true
    }

    fn release_private_reader(&mut self, mapped: u32) {
        self.private_readers = self.private_readers.checked_sub(1).expect("private source reader");
        self.pins.release(mapped);
    }

    fn adopt_upload_fence(&mut self, fence: &ID3D12Fence) -> bool {
        if let Some(old) = &self.upload_fence {
            if old.as_raw() == fence.as_raw() {
                return self.initial_after.is_none() && self.upload_seen().is_some();
            }
            let Some(after) = self.initial_after else { return false; };
            // SAFETY: this exact private fence is retained by the owner.
            let Some(finished) = self.upload_seen() else { return false; };
            if !mapping_landed(finished, after) || !self.initialized.adopt_completed(finished) {
                return false;
            }
        }
        self.upload_fence = Some(fence.clone());
        self.initial_after = None;
        true
    }

    #[cfg(test)]
    fn physical_runs(&self) -> Vec<(usize, u32, u32)> {
        self.leases.iter().flat_map(|(_, lease)| lease.runs.iter().map(|&(start, count)| (lease.index, start, count))).collect()
    }
}

const COPY_WITNESS_LIMIT: usize = 16;

/// Bounded outstanding predecessor ledger. Reserved capacity is counted
/// separately from published witnesses because multiple preludes are
/// prepared before any of their native commands are sent.
struct CopyCompletionLedger<T> {
    receipts: Vec<T>,
    reserved: usize,
    invalid: std::cell::Cell<bool>,
}

impl<T> Default for CopyCompletionLedger<T> {
    fn default() -> Self {
        Self { receipts: Vec::new(), reserved: 0, invalid: std::cell::Cell::new(false) }
    }
}

impl<T> CopyCompletionLedger<T> {
    fn qualify(&self, seen: u64, observe: impl Fn(&T) -> (u64, u64)) -> Option<u64> {
        if self.invalid.get() { return None; }
        if seen == u64::MAX || self.receipts.iter().any(|receipt|
            qualify_upload_seen(None, seen, Some(observe(receipt))).is_none()) {
            // Once a contradictory or impossible private receipt was
            // observed, a later upload cannot erase that evidence.
            self.invalid.set(true);
            return None;
        }
        Some(seen)
    }

    fn prune(&mut self, seen: u64, observe: impl Fn(&T) -> (u64, u64)) -> bool {
        if self.qualify(seen, &observe).is_none() { return false; }
        // Do not discard pending predecessors merely because a later
        // overwrite has a new digest or will signal the same timeline.
        let invalid = &self.invalid;
        self.receipts.retain(|receipt| {
            let (after, landed) = observe(receipt);
            if qualify_upload_seen(None, seen, Some((after, landed))).is_none() {
                invalid.set(true);
                return true;
            }
            !(after <= seen && landed == 1)
        });
        !self.invalid.get()
    }

    fn reserve(&mut self, seen: u64, observe: impl Fn(&T) -> (u64, u64)) -> bool {
        if !self.prune(seen, observe) { return false; }
        if self.receipts.len() + self.reserved >= COPY_WITNESS_LIMIT
            || self.receipts.try_reserve(self.reserved + 1).is_err() { return false; }
        self.reserved += 1;
        true
    }

    fn cancel(&mut self) {
        self.reserved = self.reserved.checked_sub(1).expect("reserved COPY witness slot");
    }

    fn publish(&mut self, receipt: T) {
        self.cancel();
        assert!(self.receipts.len() < self.receipts.capacity(), "preallocated COPY witness slot");
        self.receipts.push(receipt);
    }
}

// A private fence is single-use, not a monotonic ordinary timeline.
// A pending COPY is an ordered predecessor on its ordinary queue, but
// ordinary physical completion without both exact private signals is
// contradictory evidence and may not certify even previously held mips.
fn qualify_upload_seen(private_after: Option<u64>, seen: u64,
    copy: Option<(u64, u64)>) -> Option<u64> {
    if seen == u64::MAX { return None; }
    if let Some(after) = private_after {
        return (after == 1 && seen == 1 && copy.is_none()).then_some(seen);
    }
    if let Some((after, landed)) = copy {
        if after == 0 || after == u64::MAX || landed > 1
            || (seen >= after && landed != 1) { return None; }
    }
    Some(seen)
}

#[test]
fn cpu_b181_upload_completion_requires_exact_private_and_transitive_copy_receipts() {
    for seen in [0, 1, 2, u64::MAX] {
        assert_eq!(qualify_upload_seen(Some(1), seen, None), (seen == 1).then_some(1));
    }
    assert_eq!(qualify_upload_seen(Some(2), 2, None), None);
    assert_eq!(qualify_upload_seen(Some(1), 1, Some((1, 1))), None);
    for seen in [0, 8, 9, 10, u64::MAX] {
        for copied in [0, 1, 2, u64::MAX] {
            let admitted = seen != u64::MAX && copied <= 1 && (seen < 9 || copied == 1);
            assert_eq!(qualify_upload_seen(None, seen, Some((9, copied))), admitted.then_some(seen));
        }
    }
    assert_eq!(qualify_upload_seen(None, 10, None), Some(10));
    assert_eq!(qualify_upload_seen(None, u64::MAX, None), None);
    assert_eq!(qualify_upload_seen(None, 10, Some((0, 1))), None);
}

#[test]
fn cpu_b181_frozen_overwrite_does_not_reuse_old_initialized_fence() {
    let mut initialized = MipInitialization::default();
    initialized.note(0b111, 1);
    assert!(initialized.adopt_completed(1));
    initialized.replace(0b110, 9);
    let pending = qualify_upload_seen(None, 8, Some((9, 0))).unwrap();
    assert_eq!(initialized.completed(pending), 0b001);
    assert_eq!(initialized.ordered(), 0b111);
    assert!(qualify_upload_seen(None, 9, Some((9, 0))).is_none());
    let completed = qualify_upload_seen(None, 9, Some((9, 1))).unwrap();
    assert_eq!(initialized.completed(completed), 0b111);
}

#[test]
fn cpu_b182_copy_predecessors_survive_later_direct_and_copy_publications() {
    use std::cell::Cell;
    let observe = |receipt: &(u64, Cell<u64>)| (receipt.0, receipt.1.get());
    let mut ledger = CopyCompletionLedger::default();
    assert!(ledger.reserve(0, observe));
    assert!(ledger.reserve(0, observe));
    // Both COPY occurrences can precede the same ordinary batch signal.
    ledger.publish((9, Cell::new(0)));
    ledger.publish((9, Cell::new(1)));
    assert_eq!(ledger.qualify(8, observe), Some(8));
    // The ordinary DIRECT overwrite does not replace the ledger.
    let mut initialized = MipInitialization::default();
    initialized.replace(0b111, 10);
    assert_eq!(ledger.receipts.len(), 2);
    assert!(ledger.qualify(10, observe).is_none());
    ledger.receipts[0].1.set(1);
    // An impossible observation is sticky; even a later fence value
    // or positive private receipt cannot make the old proof valid.
    assert!(ledger.qualify(11, observe).is_none());
    assert!(!ledger.reserve(11, observe));
}

#[test]
fn cpu_b182_copy_witness_capacity_is_reserved_before_issue_and_prunes_only_landed() {
    let observe = |receipt: &(u64, u64)| *receipt;
    let mut ledger = CopyCompletionLedger::default();
    for _ in 0..COPY_WITNESS_LIMIT { assert!(ledger.reserve(0, observe)); }
    assert!(!ledger.reserve(0, observe));
    ledger.cancel(); // abandoned preflight, no native issue
    assert!(ledger.reserve(0, observe));
    let capacity = ledger.receipts.capacity();
    for after in 1..=COPY_WITNESS_LIMIT as u64 { ledger.publish((after, 1)); }
    assert_eq!(ledger.receipts.capacity(), capacity);
    assert_eq!(ledger.reserved, 0);
    assert!(!ledger.reserve(0, observe)); // COPY landed; ordinary not yet
    assert!(ledger.reserve(1, observe)); // exact first transitive predecessor
    assert_eq!(ledger.receipts.len(), COPY_WITNESS_LIMIT - 1);
    ledger.publish((20, 0));
    assert!(ledger.reserve(16, observe));
    assert_eq!(ledger.receipts, [(20, 0)]);
    ledger.cancel();
    assert_eq!(ledger.qualify(19, observe), Some(19));
    assert_eq!(ledger.qualify(20, observe), None);
}

// Validate one slice's 2D tile layout.
// GetResourceTiling returns offsets in the *whole resource*, not offsets
// relative to the requested subresource. Validate every physical interval
// before attaching the lifetime owner or making a mapping.
fn tile_layout(
    total: u32,
    levels: u32,
    packed: D3D12_PACKED_MIP_INFO,
    count: u32,
    tilings: &[D3D12_SUBRESOURCE_TILING],
) -> Option<(Vec<u32>, u32)> {
    let standard_levels = u32::from(packed.NumStandardMips);
    let packed_levels = u32::from(packed.NumPackedMips);
    if total == 0 || levels == 0 || levels > 16
        || standard_levels.checked_add(packed_levels)? != levels
        || standard_levels > count || count > levels
    {
        return None;
    }
    let mut standard = Vec::with_capacity(standard_levels as usize);
    let mut ranges = Vec::with_capacity(standard_levels as usize + 1);
    for tiling in tilings.get(..standard_levels as usize)? {
        let tiles = tiling.WidthInTiles.checked_mul(u32::from(tiling.HeightInTiles))?;
        let start = tiling.StartTileIndexInOverallResource;
        let end = start.checked_add(tiles)?;
        if tiling.DepthInTiles != 1 || tiles == 0 || tiles > MAX_GROUP_TILES
            || start == D3D12_PACKED_TILE || end > total
        {
            return None;
        }
        standard.push(tiles);
        ranges.push((start, end));
    }
    let packed_tiles = packed.NumTilesForPackedMips;
    if packed_levels == 0 {
        if packed_tiles != 0 { return None; }
    } else {
        let start = packed.StartTileIndexInOverallResource;
        let end = start.checked_add(packed_tiles)?;
        if packed_tiles == 0 || packed_tiles > MAX_GROUP_TILES
            || start == D3D12_PACKED_TILE || end > total
        {
            return None;
        }
        ranges.push((start, end));
    }
    // This recorder maps the complete linear extent of each mip group.
    // Refuse unexplained gaps or overlaps; an unsupported layout gets the
    // ordinary resource, not guessed mapping coordinates.
    ranges.sort_unstable();
    let mut next = 0;
    for (start, end) in ranges {
        if start != next { return None; }
        next = end;
    }
    (next == total).then_some((standard, packed_tiles))
}

// D3D12_PACKED_MIP_INFO describes one slice; offsets returned by
// GetResourceTiling for standard mips are resource-relative. Verify every
// slice, including the packed extent, rather than extrapolating from slice
// zero without checking the reported geometry.
fn array_tile_layout(
    total: u32,
    levels: u32,
    layers: u32,
    packed: D3D12_PACKED_MIP_INFO,
    count: u32,
    tilings: &[D3D12_SUBRESOURCE_TILING],
) -> Option<(Vec<u32>, Vec<u32>, u32)> {
    const MAX_LAYERS: u32 = 64;
    if layers == 0 || layers > MAX_LAYERS || levels == 0 || levels > 16
        || total == 0 || total % layers != 0
        || count > levels.checked_mul(layers)? || count as usize > tilings.len()
    {
        return None;
    }
    let stride = total / layers;
    let standard_count = u32::from(packed.NumStandardMips);
    if standard_count > levels { return None; }
    let mut expected = None;
    for slice in 0..layers {
        let first = slice.checked_mul(levels)?;
        let end = first.checked_add(standard_count)?;
        if standard_count != 0 && end > count { return None; }
        let mut normalized = Vec::with_capacity(standard_count as usize);
        if standard_count != 0 {
            for tiling in tilings.get(first as usize..end as usize)? {
                normalized.push(D3D12_SUBRESOURCE_TILING {
                    StartTileIndexInOverallResource: tiling.StartTileIndexInOverallResource
                        .checked_sub(slice.checked_mul(stride)?)?,
                    ..*tiling
                });
            }
        }
        let (standard, packed_tiles) = tile_layout(stride, levels, packed, standard_count, &normalized)?;
        let widths: Vec<_> = normalized.iter().map(|t| t.WidthInTiles).collect();
        let candidate = (standard, widths, packed_tiles);
        if let Some(ref prior) = expected {
            if prior != &candidate { return None; }
        } else {
            expected = Some(candidate);
        }
    }
    expected
}

impl Tiled {
    /// For `texture`, just made reserved with `levels` levels: how the
    /// card cuts it into tiles. `None` if the card will not
    /// say, or cuts it in a way this does not handle; the caller then makes
    /// the texture the old way.
    pub(crate) fn make(device: &ID3D12Device, texture: &ID3D12Resource, levels: u32) -> Option<Arc<Tiled>> {
        if levels == 0 || levels > 16 {
            return None;
        }
        // GetResourceTiling must never be queried for a committed/placed
        // resource accidentally returned by the ordinary allocation path.
        let desc = unsafe { texture.GetDesc() };
        if desc.Layout != D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE
            || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || desc.DepthOrArraySize == 0 || desc.DepthOrArraySize > 64 || desc.SampleDesc.Count != 1
            || u32::from(desc.MipLevels) != levels || desc.Flags.0 & 0x7 != 0
        {
            return None;
        }
        let mut format = D3D12_FEATURE_DATA_FORMAT_INFO { Format: desc.Format, PlaneCount: 0 };
        // SAFETY: the feature query receives a writable structure of the
        // required size. Multi-plane resources use the ordinary path.
        if unsafe { device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO,
            (&raw mut format).cast(), size_of_val(&format) as u32) }.is_err()
            || format.PlaneCount != 1 {
            return None;
        }
        let layers = u32::from(desc.DepthOrArraySize);
        let mut total = 0u32;
        let mut packed = D3D12_PACKED_MIP_INFO::default();
        let mut shape = D3D12_TILE_SHAPE::default();
        let mut count = levels.checked_mul(layers)?;
        let mut tilings = vec![D3D12_SUBRESOURCE_TILING::default(); count as usize];
        // SAFETY: outputs of our own, `count` tilings of them.
        unsafe {
            device.GetResourceTiling(
                texture,
                Some(&raw mut total),
                Some(&raw mut packed),
                Some(&raw mut shape),
                Some(&raw mut count),
                0,
                tilings.as_mut_ptr(),
            );
        }
        let (standard, standard_widths, packed_tiles) = array_tile_layout(total, levels, layers, packed, count, &tilings)?;
        if !virtual_streaming() && (layers != 1 || packed_tiles > HEAP_TILES
            || standard.iter().any(|&tiles| tiles > HEAP_TILES)) {
            return None;
        }
        let full = u64::from(total) * TILE;
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(full, Ordering::Relaxed);
        let tiled = retain_tiled(Tiled {
            native: texture.as_raw() as usize,
            native_attached: AtomicBool::new(false),
            given: Mutex::new(Given {
                levels: vec![false; standard.len()],
                packed: false,
                leases: Vec::new(),
                failed: false,
                initialized: MipInitialization::default(),
                upload_fence: None,
                initial_after: None,
                copy_completions: CopyCompletionLedger::default(),
                snapshot: None,
                private_levels: None,
                gpu_written: false,
                pins: MipPins::default(),
                pending_pins: MipPins::default(),
                private_readers: 0,
                refreshing: 0,
                restoring: false,
                restore_selected_union: None,
                restore_quarantined: false,
                background_restore: None,
                initial_receipt: None,
                reservation: MappingSlot::default(),
            }),
            standard,
            standard_widths,
            packed: packed_tiles,
            levels,
            layers,
            full,
            shown: AtomicU32::new(u32::MAX),
            held: AtomicU32::new(0),
            card: AtomicU32::new(0),
            claimed: AtomicU32::new(0),
        }, |notice| {
            // A distinct key from the placed-texture pool and diagnostics.
            const KEY: GUID = GUID::from_u128(0xa9c41b52_788d_4bf9_b7e0_1e9235d76d61);
            // SAFETY: the resource and notice are live; the resource takes
            // its own COM reference on success.
            match unsafe { texture.SetPrivateDataInterface(&KEY, notice) } {
                Ok(()) => true,
                Err(error) => {
                    tracing::warn!(%error, "could not attach tile ownership; using ordinary texture");
                    false
                }
            }
        })?;
        STATS[4].fetch_add(1, Ordering::Relaxed);
        Some(tiled)
    }

    /// At the submission of a list that uploads every level of `texture`
    /// from its staging buffer, of which `held` are the title's now (the
    /// others are zeros there): tiles for the held ones that have none.
    /// `room`: whether the card has room for more host copies
    /// (`resource.rs` `room`). Without room no held level gets tiles: the
    /// list still brings the levels that have theirs up to date (which
    /// takes none of the card's memory), and its copies into the others go
    /// nowhere. (An upload of a host copy that exists passes the full
    /// card's gate in `draw.rs` on the ground that it takes no memory;
    /// with tiles given here regardless, the line would not bound these
    /// textures.)
    /// Returns whether the first level a view may show changed, and
    /// whether a level named is still without tiles (no room, or no heap
    /// could be had): the caller has the upload recorded again later, or
    /// the level would stay empty until the title writes the texture.
    pub(crate) fn uploaded(&self, texture: &ID3D12Resource, held: u32, room: bool) -> (bool, bool) {
        match host() {
            Some(host) => self.uploaded_on(host.queue(), &host.device, texture, held, room),
            None => (false, false),
        }
    }

    /// [`Tiled::uploaded`] on a queue and a device.
    pub(crate) fn uploaded_on(
        &self,
        queue: &ID3D12CommandQueue,
        device: &ID3D12Device,
        texture: &ID3D12Resource,
        held: u32,
        room: bool,
    ) -> (bool, bool) {
        let held = held & self.every_level();
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.restoring || given.private_readers != 0 || given.reservation.active.is_some() || given.pending_pins.mask() != 0 { return (false, true); }
        self.held.store(held, Ordering::Relaxed);
        let card = self.card.load(Ordering::Relaxed);
        let named = held | card;
        // The levels the card itself writes are few and are not kept
        // waiting: a write of the card's into no memory is lost.
        let changed = self.give_locked(&mut given, queue, device, texture, named, if room { named } else { card }, card);
        let missing = self.without_locked(&given, named) != 0;
        (changed, missing)
    }

    /// Transactional counterpart of uploaded(). On refusal, neither the
    /// previous held mask nor the previously mapped groups are changed.
    pub(crate) fn uploaded_checked(&self, texture: &ID3D12Resource, held: u32, room: bool) -> RequiredMapping {
        let Some(host) = host() else { return self.unavailable_mapping(); };
        self.uploaded_checked_on(host.queue(), &host.device, texture, held, room)
    }

    pub(crate) fn uploaded_checked_on(&self, queue: &ID3D12CommandQueue, device: &ID3D12Device,
        texture: &ID3D12Resource, held: u32, room: bool) -> RequiredMapping {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.restoring || given.pending_pins.mask() != 0 { return RequiredMapping::Refused; }
        let card = self.card.load(Ordering::Relaxed);
        let named = held | card;
        match self.map_required_locked(&mut given, queue, device, texture, named, card, room) {
            RequiredMapping::Ready { mapped, changed } => {
                self.held.store(held, Ordering::Relaxed);
                let shown = self.update_required_shown(named, mapped);
                RequiredMapping::Ready { mapped, changed: changed || shown }
            }
            other => other,
        }
    }

    /// Mapping only: the caller must initialize and retain the exact
    /// native destination, and must not infer completion from Ready.
    /// required is the subset entitled to the existing write reserve.
    pub(crate) fn map_required_checked(&self, texture: &ID3D12Resource,
        requested: u32, required: u32, room: bool) -> RequiredMapping {
        let Some(host) = host() else { return self.unavailable_mapping(); };
        self.map_required_checked_on(host.queue(), &host.device, texture, requested, required, room)
    }

    pub(crate) fn map_required_checked_on(&self, queue: &ID3D12CommandQueue, device: &ID3D12Device,
        texture: &ID3D12Resource, requested: u32, required: u32, room: bool) -> RequiredMapping {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.restoring || given.pending_pins.mask() != 0 { return RequiredMapping::Refused; }
        self.map_required_locked(&mut given, queue, device, texture, requested, required, room)
    }

    /// A fresh unpublished native generation cannot inherit mapped or
    /// initialized contents. Bind its sole initial transfer before the
    /// first possible mapping; no bare queue or fence can certify it.
    pub(crate) fn map_initial_receipt(&self,
        receipt: &Arc<crate::texture::ahead::InitialQueueReceipt>, room: bool) -> RequiredMapping {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        let all = self.every_level();
        let held = receipt.coverage();
        if given.failed { return RequiredMapping::Uncertain; }
        if !self.matches_native(receipt.destination())
            || self.private_coverage(held).map(|(mask, _)| mask) != Some(held)
            || given.initial_receipt.is_some() || given.upload_fence.is_some()
            || given.initial_after.is_some() || given.snapshot.is_some()
            || given.private_levels.is_some() || given.initialized.ordered() != 0
            || given.gpu_written || given.refreshing != 0 || given.restoring
            || given.reservation.active.is_some() || given.pins.mask() != 0
            || given.pending_pins.mask() != 0 || self.card.load(Ordering::Relaxed) != 0
            || self.claimed.load(Ordering::Relaxed) != 0 || self.held.load(Ordering::Relaxed) != 0
            || !given.leases.is_empty() || self.without_locked(&given, all) != all
            || !native_mapping_idle(self.native) || !receipt.begin_mapping() {
            return RequiredMapping::Refused;
        }
        given.initial_receipt = Some(Arc::downgrade(receipt));
        let result = self.map_required_locked(&mut given, receipt.mapping_queue(), receipt.device(),
            receipt.destination(), held, 0, room);
        match result {
            RequiredMapping::Ready { mapped, changed: true } if mapped == held && receipt.mark_mapped(mapped) => result,
            RequiredMapping::Refused => {
                // The transaction returned all unissued leases.
                given.initial_receipt = None;
                result
            }
            _ => {
                // The mapping registry still owns any issued native
                // mapping and leases; no copy command may be issued.
                given.failed = true;
                given.initialized = MipInitialization::default();
                given.snapshot = None;
                given.private_levels = None;
                RequiredMapping::Uncertain
            }
        }
    }

    fn matches_native(&self, texture: &ID3D12Resource) -> bool {
        self.native != 0 && self.native == texture.as_raw() as usize
            && self.native_attached.load(Ordering::Acquire)
    }

    /// Reserve upload coverage without changing the queue or publication
    /// state. The frozen source's held mask is exact and the caller still
    /// owns any RefreshPermit needed through copy submission.
    pub(crate) fn reserve_upload(self: &Arc<Self>, texture: &ID3D12Resource,
        held: u32, room: bool) -> Result<MappingReservation, RequiredMapping> {
        self.reserve_mapping(texture, held, 0, room, Some(held))
    }

    /// Mapping-only reservation, e.g. full-chain prepublication admission.
    /// It does not claim source contents or GPU-write initialization.
    pub(crate) fn reserve_required(self: &Arc<Self>, texture: &ID3D12Resource,
        requested: u32, required: u32, room: bool) -> Result<MappingReservation, RequiredMapping> {
        self.reserve_mapping(texture, requested, required, room, None)
    }

    fn reserve_mapping(self: &Arc<Self>, texture: &ID3D12Resource,
        mut requested: u32, mut required: u32, room: bool,
        upload_held: Option<u32>) -> Result<MappingReservation, RequiredMapping> {
        let Some(host) = host() else { return Err(self.unavailable_mapping()); };
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.failed { return Err(RequiredMapping::Uncertain); }
        if given.restoring || given.private_readers != 0 || given.reservation.active.is_some() || given.pending_pins.mask() != 0 || !self.matches_native(texture) {
            return Err(RequiredMapping::Refused);
        }
        if let Some(held) = upload_held {
            if !refresh_allowed(held, given.pins.mask(), given.failed, given.gpu_written) {
                return Err(RequiredMapping::Refused);
            }
            required = self.card.load(Ordering::Relaxed);
            requested = held | required;
        }
        let before = self.every_level() & !self.without_locked(&given, self.every_level());
        let wanted = required_groups(&self.standard, self.packed, self.levels,
            before, requested, required, room).ok_or(RequiredMapping::Refused)?;
        // Do not make the claim visible until every allocation succeeded.
        // Given serializes competing mappings throughout the allocation.
        let reserved = reserve_required_groups(&wanted,
            |group| self.reserve_group(&host.device, group, None, false), return_part)
            .ok_or_else(|| {
                GROUP_REFUSED.fetch_add(1, Ordering::Relaxed);
                RequiredMapping::Refused
            })?;
        let Some(stamp) = given.reservation.claim(requested, upload_held) else {
            for (_, slices) in reserved {
                for part in slices.into_iter().flatten() { return_part(part); }
            }
            return Err(RequiredMapping::Refused);
        };
        drop(given);
        Ok(MappingReservation {
            reserved: UnissuedReservations::new(reserved, return_part),
            claim: MappingClaim { owner: self.clone(), stamp },
            texture: texture.clone(),
            device: host.device.clone(),
            queue: host.queue().clone(),
            before,
        })
    }

    fn unavailable_mapping(&self) -> RequiredMapping {
        if self.given.lock().unwrap_or_else(|e| e.into_inner()).failed {
            RequiredMapping::Uncertain
        } else {
            RequiredMapping::Refused
        }
    }

    /// Ordered GPU-write preparation. No card-written or shown bits are
    /// committed on allocation refusal; initialized content is still the
    /// caller's separate responsibility.
    pub(crate) fn card_wrote_checked(&self, texture: &ID3D12Resource, levels: u32) -> RequiredMapping {
        let Some(host) = host() else { return self.unavailable_mapping(); };
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.restoring || given.pending_pins.mask() != 0 { return RequiredMapping::Refused; }
        match self.map_required_locked(&mut given, host.queue(), &host.device, texture, levels, levels, true) {
            RequiredMapping::Ready { mapped, changed } => {
                let card = self.card.fetch_or(levels, Ordering::Relaxed) | levels;
                let shown = self.update_required_shown(card | self.held.load(Ordering::Relaxed), mapped);
                RequiredMapping::Ready { mapped, changed: changed || shown }
            }
            other => other,
        }
    }

    fn update_required_shown(&self, named: u32, mapped: u32) -> bool {
        let visible = named & mapped;
        let shown = visible.trailing_zeros();
        let shown = if visible == 0 { u32::MAX } else { shown };
        self.shown.swap(shown, Ordering::Relaxed) != shown
    }

    fn map_required_locked(&self, given: &mut Given, queue: &ID3D12CommandQueue,
        device: &ID3D12Device, texture: &ID3D12Resource,
        requested: u32, required: u32, room: bool) -> RequiredMapping {
        self.map_required_locked_report(given, queue, device, texture, requested, required, room, &mut false, None, false)
    }

    fn map_required_locked_report(&self, given: &mut Given, queue: &ID3D12CommandQueue,
        device: &ID3D12Device, texture: &ID3D12Resource,
        requested: u32, required: u32, room: bool, allocation_refused: &mut bool,
        recovery: Option<&RecoveryCapacity>, mandatory_restore: bool) -> RequiredMapping {
        *allocation_refused = false;
        if given.failed { return RequiredMapping::Uncertain; }
        if given.private_readers != 0 || given.reservation.active.is_some() || !self.matches_native(texture) {
            return RequiredMapping::Refused;
        }
        let before = self.every_level() & !self.without_locked(given, self.every_level());
        let Some(wanted) = required_groups(&self.standard, self.packed, self.levels,
            before, requested, required, room) else { return RequiredMapping::Refused; };
        if wanted.is_empty() {
            return RequiredMapping::Ready { mapped: before, changed: false };
        }
        // Reserve every group and every slice first. The same pool and
        // required/optional budget decisions as give_locked are used.
        let (result, reserved) = match required_transaction_report(&wanted,
            |group| self.reserve_group(device, group, recovery, mandatory_restore), return_part, |reserved| {
            // A single mapping flight covers the entire batch. The queue's
            // preflight (fence creation, available value) precedes every call.
            if !reserve_mapping_owners(&mut given.leases,
                reserved.iter().flat_map(|(_, slices)| slices.iter().map(Vec::len))) {
                return MappingResult::NotSubmitted;
            }
            queue_mapping(device, queue, texture, None, Vec::new, || {
                for (group, slices) in reserved {
                    self.record_required_group(queue, texture, *group, slices);
                }
            })
        }) {
            Ok(result) => result,
            Err(reason) => {
                // All unissued leases rolled back. Only actual allocation
                // refusal (not queue preflight) can justify pressure relief.
                *allocation_refused = reason == ReservationRefusal::Allocation;
                GROUP_REFUSED.fetch_add(1, Ordering::Relaxed);
                return RequiredMapping::Refused;
            }
        };
        self.commit_required_leases(given, result, before, requested, reserved)
    }

    fn reserve_group(&self, device: &ID3D12Device, group: RequiredGroup,
        recovery: Option<&RecoveryCapacity>, mandatory_restore: bool)
        -> Option<Vec<Vec<(ID3D12Heap, TileLease)>>> {
        reserve_slices(self.layers, |_| {
            group_parts(group.tiles, virtual_streaming(), |left, partial| {
                let part = take(device, left, group.required, partial, recovery, mandatory_restore)?;
                let n = part.1.runs.iter().map(|run| run.1).sum();
                Some((part, n))
            }, return_part)
        }, return_part)
    }

    fn submit_required_leases(&self, given: &mut Given, queue: &ID3D12CommandQueue,
        device: &ID3D12Device, texture: &ID3D12Resource, before: u32, requested: u32,
        reserved: RequiredReservations<(ID3D12Heap, TileLease)>) -> RequiredMapping {
        if reserved.is_empty() {
            return RequiredMapping::Ready { mapped: before, changed: false };
        }
        let Some((result, reserved)) = submit_required_transaction(reserved, return_part, |reserved| {
            if !reserve_mapping_owners(&mut given.leases,
                reserved.iter().flat_map(|(_, slices)| slices.iter().map(Vec::len))) {
                return MappingResult::NotSubmitted;
            }
            queue_mapping(device, queue, texture, None, Vec::new, || {
                for (group, slices) in reserved {
                    self.record_required_group(queue, texture, *group, slices);
                }
            })
        }) else {
            GROUP_REFUSED.fetch_add(1, Ordering::Relaxed);
            return RequiredMapping::Refused;
        };
        self.commit_required_leases(given, result, before, requested, reserved)
    }

    fn commit_required_leases(&self, given: &mut Given, result: MappingResult,
        before: u32, requested: u32, reserved: RequiredReservations<(ID3D12Heap, TileLease)>)
        -> RequiredMapping {
        // After any queue mutation the leases must stay with this exact
        // native owner, even on failed Signal. Do not publish mapped bits
        // for an uncertain flight and do not return possibly mapped tiles.
        let mut mapped = before;
        for (group, slices) in reserved {
            let multi_heap = slices.iter().any(|parts| parts.len() > 1);
            given.leases.extend(slices.into_iter().flatten().map(|(_, lease)| (group.mip, lease)));
            STATS[2].fetch_add(u64::from(group.tiles) * u64::from(self.layers) * TILE, Ordering::Relaxed);
            if result == MappingResult::Queued {
                if let Some(level) = given.levels.get_mut(group.mip as usize) {
                    *level = true;
                } else {
                    given.packed = true;
                }
                mapped |= group.mask;
                STATS[5].fetch_add(1, Ordering::Relaxed);
                if multi_heap { MULTI_HEAP_GROUPS.fetch_add(1, Ordering::Relaxed); }
            }
        }
        given.snapshot = None;
        given.private_levels = None;
        if result == MappingResult::Uncertain {
            given.failed = true;
            RequiredMapping::Uncertain
        } else {
            debug_assert_eq!(mapped & requested, requested);
            RequiredMapping::Ready { mapped, changed: mapped != before }
        }
    }

    fn record_required_group(&self, queue: &ID3D12CommandQueue, texture: &ID3D12Resource,
        group: RequiredGroup, slices: &[Vec<(ID3D12Heap, TileLease)>]) {
        let width = self.standard_widths.get(group.mip as usize).copied();
        let mut ranges = MappingRanges::new();
        for (slice, parts) in slices.iter().enumerate() {
            let subresource = group.mip + slice as u32 * self.levels;
            let mut linear = 0;
            for (heap, lease) in parts {
                let runs = &lease.runs;
                let at = group_coordinate(subresource, linear, width);
                let n = runs.iter().map(|run| run.1).sum::<u32>();
                let size = D3D12_TILE_REGION_SIZE { NumTiles: n, ..Default::default() };
                ranges.prepare(runs);
                let began = std::time::Instant::now();
                // SAFETY: every exact physical lease is reserved before
                // the transaction's first queue operation. The mapping
                // flight owns the resource until its exact fence lands.
                unsafe {
                    queue.UpdateTileMappings(texture, 1, Some(&raw const at), Some(&raw const size),
                        heap, runs.len() as u32, Some(ranges.flags.as_ptr()), Some(ranges.starts.as_ptr()),
                        Some(ranges.counts.as_ptr()), D3D12_TILE_MAPPING_FLAG_NONE);
                }
                STATS[6].fetch_add(1, Ordering::Relaxed);
                STATS[7].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
                crate::host::tiles_mapped_on(queue);
                linear += n;
            }
            debug_assert_eq!(linear, group.tiles);
        }
    }

    /// At the submission of a list in which the card itself writes the
    /// levels `levels` of `texture` (after zeros, if they were new:
    /// [`Tiled::claim`]): tiles for those that have none. Returns whether
    /// the first level a view may show changed.
    /// Only the levels this list writes get tiles here: a held level that
    /// is waiting for room is written by no copy of this list, and tiles
    /// hold what their last owner left.
    pub(crate) fn card_wrote(&self, texture: &ID3D12Resource, levels: u32) -> bool {
        match host() {
            Some(host) => self.card_wrote_on(host.queue(), &host.device, texture, levels),
            None => false,
        }
    }

    /// [`Tiled::card_wrote`] on a queue and a device.
    pub(crate) fn card_wrote_on(
        &self,
        queue: &ID3D12CommandQueue,
        device: &ID3D12Device,
        texture: &ID3D12Resource,
        levels: u32,
    ) -> bool {
        let levels = levels & self.every_level();
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.restoring || given.private_readers != 0 || given.reservation.active.is_some() || given.pending_pins.mask() != 0 { return false; }
        let prev = self.card.load(Ordering::Relaxed);
        let changed = self.give_locked(
            &mut given,
            queue,
            device,
            texture,
            prev | levels | self.held.load(Ordering::Relaxed),
            levels,
            levels,
        );
        // Only levels that actually received tiles (or already had them) saw
        // the card's write; a level that got no tiles saw its zeros and write
        // dropped, so neither `card` nor `claimed` should keep it.
        let without = self.without_locked(&given, levels);
        let backed = levels & !without;
        if backed != 0 {
            self.card.fetch_or(backed, Ordering::Relaxed);
        }
        if without != 0 {
            self.unclaim(without);
        }
        changed
    }

    /// The bits of the levels that get their tiles with level `level`:
    /// itself, or every level the card packs together if it is one of them.
    pub(crate) fn with_level(&self, level: u32) -> u32 {
        let first_packed = self.standard.len() as u32;
        if level < first_packed {
            1 << level
        } else if level < self.levels {
            self.every_level() & !((1u32 << first_packed) - 1)
        } else {
            0
        }
    }

    /// Of `levels`, the ones that have no tiles now and that no list
    /// recorded before has claimed: the caller's list writes them with
    /// zeros before the card's own write, so that what the write does not
    /// cover is not what the tiles' last owner left.
    pub(crate) fn claim(&self, levels: u32) -> u32 {
        // Claim and active unmapping must see each other's exact mask.
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        let fresh = self.without_locked(&given, levels);
        fresh & !self.claimed.fetch_or(fresh, Ordering::Relaxed)
    }

    /// Gives up the claim on `levels` ([`Tiled::claim`]): the zeros of the
    /// list that claimed them never reached tiles of theirs (the list was
    /// reset without being submitted, the zeros could not be recorded, or
    /// no tiles could be had), so the next list that writes them sends its
    /// own.
    /// shortcut: a second list recorded between the claim and this sends
    /// no zeros; if it is the first whose write gets tiles, what that
    /// write does not cover is what the tiles' last owner left.
    pub(crate) fn unclaim(&self, levels: u32) {
        self.claimed.fetch_and(!levels, Ordering::Relaxed);
    }

    /// Of `levels` (a bit a level), the ones that have no tiles now.
    pub(crate) fn without(&self, levels: u32) -> u32 {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        self.without_locked(&given, levels)
    }

    fn without_locked(&self, given: &Given, levels: u32) -> u32 {
        let first_packed = self.standard.len() as u32;
        let mut without = 0;
        for level in 0..self.levels.min(32) {
            let has = if level < first_packed { given.levels[level as usize] } else { given.packed };
            if !has {
                without |= 1 << level;
            }
        }
        levels & without
    }

    /// Mapping ownership is not initialization. Used only to capture the
    /// exact coverage of the full immutable copy at its queue boundary.
    pub(crate) fn mapped_mask(&self) -> u32 {
        self.mapped_mask_checked().unwrap_or(0)
    }

    /// Distinguish an empty/partial mapping (safe direct fallback) from
    /// uncertain queue ownership (no subsequent copy can be admitted).
    pub(crate) fn mapped_mask_checked(&self) -> Option<u32> {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.failed { None } else { Some(self.every_level() & !self.without_locked(&given, self.every_level())) }
    }

    pub(crate) fn write_group(&self, subresource: Option<u32>) -> Option<u32> {
        match subresource {
            None => Some(self.every_level()),
            Some(sub) if self.levels != 0 && sub < self.levels.checked_mul(self.layers)? =>
                Some(self.with_level(sub % self.levels)),
            _ => None,
        }
    }

    /// Same ordinary queue's ordered predecessor, not CPU-side physical
    /// completion. Other queues must have their own wait/proof.
    pub(crate) fn ordered_initialized_mask(&self, fence: &ID3D12Fence) -> u32 {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.failed || unsafe { fence.GetCompletedValue() } == u64::MAX { return 0; }
        let Some(old) = &given.upload_fence else { return 0; };
        let Some(finished) = given.upload_seen() else { return 0; };
        let initialized = if old.as_raw() == fence.as_raw() {
            given.initialized.ordered()
        } else {
            let Some(after) = given.initial_after else { return 0; };
            if !mapping_landed(finished, after) { return 0; }
            // A private initialization has already completed physically;
            // it is not merely a predecessor on an unrelated queue.
            given.initialized.completed(finished)
        };
        initialized & !self.without_locked(&given, self.every_level())
    }

    /// The digest covers the complete source, but only the mapped and
    /// copied groups qualify as readable native contents. Only the
    /// receipt bound before initial mapping can establish publication.
    pub(crate) fn accept_private_snapshot_levels(&self, held: u32, digest: crate::texture::Digest,
        levels: Option<Box<[crate::texture::Digest; 16]>>,
        receipt: &Arc<crate::texture::ahead::InitialQueueReceipt>) -> bool {
        let Some(fence) = receipt.completed_fence(self.native, held) else { return false; };
        let after = 1;
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        let all = self.every_level();
        if !self.matches_native(receipt.destination())
            || !initial_receipt_matches(given.initial_receipt.as_ref(), receipt)
            || self.private_coverage(held).map(|(mask, _)| mask) != Some(held)
            || given.failed || given.upload_fence.is_some() || given.initial_after.is_some()
            || given.copy_completions.reserved != 0 || !given.copy_completions.receipts.is_empty()
            || given.copy_completions.invalid.get()
            || given.snapshot.is_some() || given.initialized.ordered() != 0
            || given.gpu_written || given.refreshing != 0 || given.reservation.active.is_some()
            || given.pins.mask() != 0 || given.pending_pins.mask() != 0 || self.card.load(Ordering::Relaxed) != 0
            || self.claimed.load(Ordering::Relaxed) != 0 || self.held.load(Ordering::Relaxed) != 0
            || all & !self.without_locked(&given, all) != held
            || !native_mapping_idle(self.native) || unsafe { fence.GetCompletedValue() } != 1
        {
            return false;
        }
        given.upload_fence = Some(fence.clone());
        given.initial_after = Some(after);
        given.initialized.note(held, after);
        given.snapshot = Some(ResidentSnapshot { held, source_held: all, mapped: held, digest,
            digest_coherent: true, after, reusable: held == all });
        given.private_levels = levels;
        given.initial_receipt = None;
        self.held.store(all, Ordering::Relaxed);
        self.update_required_shown(held, held);
        true
    }

    /// A GPU-written group had its missing storage initialized in the
    /// ordered prelude before the actual write. Record only a successful
    /// signal, and do not make it a title-source snapshot.
    pub(crate) fn note_written_initialized(&self, mask: u32, fence: &ID3D12Fence, after: u64) -> bool {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.private_readers != 0 {
            // An already-issued native write cannot be undone. Never
            // leave the reader with the previous source proof.
            given.gpu_written = true;
            given.snapshot = None;
            given.private_levels = None;
            return false;
        }
        if given.failed || given.restoring || mask == 0 || mask & !self.every_level() != 0
            || self.without_locked(&given, mask) != 0 || after == 0 || after == u64::MAX
        { return false; }
        if !given.adopt_upload_fence(fence) { return false; }
        given.gpu_written = true;
        given.snapshot = None;
        given.private_levels = None;
        given.initialized.note(mask, after);
        true
    }

    /// Called after the same ordinary queue has received the full copy
    /// and signalled this fence value. Other queue values cannot establish
    /// coverage, even if their numeric value happens to be higher.
    pub(crate) fn note_initialized(self: &Arc<Self>, native: &ID3D12Resource,
        permit: &RefreshPermit, mask: u32, held: u32, digest: crate::texture::Digest,
        fence: &ID3D12Fence, after: u64,
        copy_completion: Option<(&ReservedCopyClaim, crate::texture::ahead::ReservedCopyCompletion)>) -> bool {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.private_readers != 0 {
            // A foreign completion cannot replace the private proof
            // underneath source validation, even for the same mask.
            given.snapshot = None;
            given.private_levels = None;
            return false;
        }
        if !self.matches_native(native) || !permit.matches(self, held) || given.refreshing == 0
            || given.failed || given.restoring || mask == 0 || mask & !self.every_level() != 0
            || held & !mask != 0
            || self.without_locked(&given, mask) != 0 || after == 0 || after == u64::MAX
        {
            return false;
        }
        let seen = unsafe { fence.GetCompletedValue() };
        if seen == u64::MAX || copy_completion.as_ref().is_some_and(|(claim, copy)| {
            let observation = copy.observation();
            !claim.matches(self) || observation.0 != after || mask != self.every_level() || held != mask
                || qualify_upload_seen(None, seen, Some(observation)).is_none()
        }) { return false; }
        if !given.adopt_upload_fence(fence) { return false; }
        if let Some((claim, completion)) = copy_completion {
            if !claim.publish(&mut given, completion) { return false; }
        }
        // This frozen copy overwrites every mapped mip in its receipt.
        // The earlier initialization is not a completion proof for the
        // new content. Same-queue ordered readers may still use it.
        given.initialized.replace(mask, after);
        let current = self.every_level() & !self.without_locked(&given, self.every_level());
        given.snapshot = (!given.gpu_written && held != 0 && held & !mask == 0
            && mask == current).then_some(ResidentSnapshot { held, source_held: held, mapped: mask, digest,
                digest_coherent: true, after, reusable: true });
        given.private_levels = None;
        // A newly read source level may already have initialized zero
        // storage in a packed group. Its new coverage still requires a
        // completion-qualified descriptor remake.
        true
    }

    /// A digest alone is not residency evidence. Check exact native
    /// ownership, all currently mapped mips, and the actual upload fence.
    pub(crate) fn unchanged(&self, held: u32, digest: crate::texture::Digest) -> bool {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.failed || given.gpu_written { return false; }
        let Some(proof) = given.snapshot else { return false; };
        // SAFETY: this native owner retains the exact ordinary fence.
        let Some(finished) = given.upload_seen() else { return false; };
        let mapped = self.every_level() & !self.without_locked(&given, self.every_level());
        proof.reusable(held, mapped, digest, given.initialized.completed(finished), finished, given.gpu_written)
    }

    /// The retained digest names a real full capture. Replacement may
    /// independently capture it only while the completed native
    /// contents still agree with that lineage; mixed proof refuses.
    pub(crate) fn replacement_source_digest(&self) -> Option<crate::texture::Digest> {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.failed || given.gpu_written || given.refreshing != 0
            || given.reservation.active.is_some()
            || !self.native_attached.load(Ordering::Acquire)
            || self.held.load(Ordering::Relaxed) != self.every_level()
            || self.card.load(Ordering::Relaxed) != 0
            || self.claimed.load(Ordering::Relaxed) != 0
        { return None; }
        let proof = given.snapshot?;
        let finished = given.upload_seen()?;
        let mapped = self.every_level() & !self.without_locked(&given, self.every_level());
        let initialized = given.initialized.completed(finished);
        proof.replacement_digest(mapped, initialized, finished, self.every_level())
    }

    /// Conservatively disable reuse for this entire native identity as
    /// soon as any GPU write is recorded, even if that list is abandoned.
    pub(crate) fn note_gpu_written(&self) {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        given.gpu_written = true;
        given.snapshot = None;
        given.private_levels = None;
    }

    /// A closed copy is about to be sent. Even if its mapping or signal
    /// fails, the old content digest is no longer safe to reuse.
    pub(crate) fn invalidate_snapshot(&self) {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        given.snapshot = None;
        given.private_levels = None;
    }

    /// Completed, physically initialized mip coverage, not a statement
    /// that a later source change is already uploaded. No unmapping of a
    /// live resource may be added without invalidating this evidence.
    pub(crate) fn completed_sampleable_mask(&self) -> u32 {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.restoring { return 0; }
        self.sampleable_locked(&given)
    }

    /// Revalidate the exact immutable source and the current mapped,
    /// initialized range together under the physical owner lock.
    pub(crate) fn source_sampleable_mask(&self, digest: crate::texture::Digest) -> u32 {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.failed || given.refreshing != 0 || given.reservation.active.is_some() {
            return 0;
        }
        let (Some(proof), Some(finished)) = (given.snapshot, given.upload_seen()) else { return 0; };
        let all = self.every_level();
        let mapped = all & !self.without_locked(&given, all);
        proof.source_sampleable(all, digest, mapped, given.initialized.completed(finished),
            finished, given.gpu_written)
    }

    /// Observe completed resident coverage under the same owner lock
    /// used for retirement. Do not hold that lock while reading title
    /// memory. The returned scope is only a capture requirement.
    pub(crate) fn eviction_capture_scope(&self) -> Option<EvictionCaptureScope> {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        let all = self.every_level();
        if given.failed || given.gpu_written || given.refreshing != 0
            || given.restoring || given.restore_quarantined || given.reservation.active.is_some()
            || !self.native_attached.load(Ordering::Acquire)
            || given.snapshot?.source_held != all {
            return None;
        }
        eviction_capture_scope(all, self.sampleable_locked(&given), given.private_levels.is_some())
    }

    pub(crate) fn eviction_source(&self, proof: RestoreSourceProof) -> EvictionSource {
        EvictionSource { native: self.native, proof }
    }

    pub(crate) fn has_private_level_proof(&self) -> bool {
        self.given.lock().unwrap_or_else(|e| e.into_inner()).private_levels.is_some()
    }

    /// Only completed native coverage and exact source blocks belonging
    /// to this private snapshot may authorize a selected SRV range.
    pub(crate) fn private_level_current(&self, requested: u32,
        levels: &[crate::texture::Digest; 16]) -> bool {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if requested == 0 || requested & !self.every_level() != 0 || given.failed
            || given.gpu_written || given.refreshing != 0 || given.reservation.active.is_some()
            || !self.native_attached.load(Ordering::Acquire)
            || !given.snapshot.is_some_and(|proof| proof.source_held == self.every_level())
            || self.sampleable_locked(&given) & requested != requested {
            return false;
        }
        given.private_levels.as_deref().is_some_and(|old|
            old.iter().zip(levels).enumerate().all(|(mip, (a, b))|
                requested & (1 << mip) == 0 || a == b))
    }

    fn sampleable_locked(&self, given: &Given) -> u32 {
        if given.failed { return 0; }
        let (Some(proof), Some(finished)) = (given.snapshot, given.upload_seen()) else { return 0; };
        // SAFETY: the fence is retained by this native texture owner.
        let mapped = self.every_level() & !self.without_locked(&given, self.every_level());
        proof.sampleable(mapped, given.initialized.completed(finished), finished, given.gpu_written)
    }

    fn private_read_coverage(&self, given: &Given, texture: &ID3D12Resource, requested: u32)
        -> Option<(u32, u32)> {
        let all = self.every_level();
        if !self.matches_native(texture) || given.failed || given.gpu_written
            || given.refreshing != 0 || given.restoring || given.restore_quarantined
            || given.initial_receipt.is_some() || given.reservation.active.is_some()
            || self.held.load(Ordering::Relaxed) != all
            || self.card.load(Ordering::Relaxed) != 0 || self.claimed.load(Ordering::Relaxed) != 0 {
            return None;
        }
        let snapshot = given.snapshot?;
        let fence = given.upload_fence.as_ref()?;
        if given.initial_after != Some(1) || snapshot.after != 1 || snapshot.source_held != all
            || unsafe { fence.GetCompletedValue() } != 1 || !native_mapping_idle(self.native) {
            return None;
        }
        let mapped = all & !self.without_locked(given, all);
        let completed = self.sampleable_locked(given);
        let source = private_reader_source_mask(all, self.standard.len() as u32,
            requested, mapped, completed, given.pins.mask() | given.pending_pins.mask())?;
        // Every mapped group must be wholly initialized, including all
        // native packed siblings. Never infer this from a single SRV.
        if self.private_coverage(mapped).map(|(mask, _)| mask) != Some(mapped) {
            return None;
        }
        Some((mapped, source))
    }

    pub(crate) fn pin_private_read_union(self: &Arc<Self>, texture: &ID3D12Resource,
        requested: u32) -> Option<PrivateReadUnion> {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        let (mapped, source) = self.private_read_coverage(&given, texture, requested)?;
        let snapshot = given.snapshot?;
        let fence = given.upload_fence.as_ref()?.clone();
        if !given.acquire_private_reader(mapped) { return None; }
        Some(PrivateReadUnion { owner: self.clone(), mapped, source, snapshot, fence })
    }

    /// Acquire coverage and a mapping lifetime pin atomically under Given.
    /// No refcount or mask may be fabricated for incomplete upload proof.
    pub(crate) fn pin_sampleable(self: &Arc<Self>, requested: u32) -> Option<SampleablePin> {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.refreshing != 0 || given.reservation.active.is_some() { return None; }
        let completed = self.sampleable_locked(&given);
        if !given.pins.acquire(requested, completed) { return None; }
        SAMPLEABLE_PINS.fetch_add(1, Ordering::Relaxed);
        Some(SampleablePin { owner: self.clone(), mask: requested })
    }

    /// Only a proven sole-native private descriptor may retain this
    /// demand. A physical snapshot must exist, but its coverage need not
    /// include the requested range. No sampleable count is incremented.
    pub(crate) fn pin_pending(self: &Arc<Self>, requested: u32) -> Option<DemandPin> {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        let all = self.every_level();
        if given.failed || given.restore_quarantined || given.gpu_written
            || given.reservation.active.is_some() || !self.native_attached.load(Ordering::Acquire)
            || self.held.load(Ordering::Relaxed) != all
            || self.card.load(Ordering::Relaxed) != 0 || self.claimed.load(Ordering::Relaxed) != 0
        { return None; }
        // A live RestorePermit was admitted from a completed full-source
        // snapshot. It exclusively owns native mutation even when that
        // snapshot is temporarily invalidated by mapping. A new demand
        // can retain the same identity, but never sample it in flight.
        if given.restoring {
            if given.refreshing != 1 { return None; }
        } else if given.refreshing != 0
            || !given.snapshot.is_some_and(|proof| proof.source_held == all)
            || self.sampleable_locked(&given) == 0 { return None; }
        if !given.pending_pins.acquire(requested, all) { return None; }
        Some(DemandPin { owner: self.clone(), mask: requested })
    }

    /// Observe only this native generation's mutation. A settled consumer
    /// can join its actual restore without waiting on unrelated work.
    pub(crate) fn restore_in_progress(&self) -> bool {
        self.given.lock().unwrap_or_else(|e| e.into_inner()).restoring
    }

    /// Acquire a temporary handle to the exact issued sole restore.
    /// Release Given before observing or retiring its native fence.
    pub(crate) fn background_restore(&self) -> Option<Arc<crate::texture::ahead::BackgroundRestore>> {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if !given.restoring || given.failed || given.restore_quarantined { return None; }
        given.background_restore.as_ref()?.upgrade()
    }

    pub(crate) fn has_pending_demand(&self) -> bool {
        self.given.lock().unwrap_or_else(|e| e.into_inner()).pending_pins.mask() != 0
    }

    /// Required read demand must still be owned by the sealed occurrence.
    /// Physical completion and source currency are checked separately.
    pub(crate) fn submission_demand_held(&self, requested: u32) -> bool {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        requested != 0 && requested & !self.every_level() == 0
            && !given.failed && !given.restore_quarantined && !given.restoring
            && given.refreshing == 0 && given.reservation.active.is_none()
            && requested & !(given.pins.mask() | given.pending_pins.mask()) == 0
    }

    /// Quarantined work and failed mappings cannot use the fallback path
    /// for simple preparation refusal.
    pub(crate) fn restore_uncertain(&self) -> bool {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        given.failed || given.restore_quarantined
    }

    pub(crate) fn permits_ordinary_recovery(&self) -> bool {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        !given.failed && !given.restoring
    }

    pub(crate) fn begin_refresh(self: &Arc<Self>, held: u32) -> Option<RefreshPermit> {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.restoring || !given.upload_predecessors_valid() || held & !self.every_level() != 0 ||
            !given.reservation.permits_refresh(held) ||
            !refresh_allowed(held, given.pins.mask() | given.pending_pins.mask(), given.failed, given.gpu_written)
        { return None; }
        given.refreshing = given.refreshing.checked_add(1)?;
        Some(RefreshPermit { owner: self.clone(), held })
    }

    /// Allocate receipt capacity before choosing COPY over ordinary DIRECT.
    /// Refusal here leaves the immutable upload and ordinary fallback intact.
    pub(crate) fn reserve_copy_completion(self: &Arc<Self>) -> Option<ReservedCopyClaim> {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.failed || given.restoring || given.refreshing == 0 { return None; }
        let seen = match given.upload_fence {
            Some(_) => given.upload_seen()?,
            None => 0,
        };
        if !given.copy_completions.reserve(seen, |copy| copy.observation()) { return None; }
        Some(ReservedCopyClaim { owner: self.clone(), active: AtomicBool::new(true) })
    }

    pub(crate) fn begin_restore(self: &Arc<Self>, requested: u32) -> Option<RestorePermit> {
        self.begin_quiescent_restore(requested, false)
    }

    pub(crate) fn begin_required_restore(self: &Arc<Self>, requested: u32) -> Option<RestorePermit> {
        self.begin_quiescent_restore(requested, true)
    }

    fn begin_quiescent_restore(self: &Arc<Self>, requested: u32, required: bool) -> Option<RestorePermit> {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.refreshing != 0 || given.reservation.active.is_some()
            || !refresh_allowed(requested, given.pins.mask() | given.pending_pins.mask(), given.failed, given.gpu_written)
            || !self.native_attached.load(Ordering::Acquire)
            || self.held.load(Ordering::Relaxed) != self.every_level()
            || self.card.load(Ordering::Relaxed) != 0 || self.claimed.load(Ordering::Relaxed) != 0
            || !native_mapping_idle(self.native) {
            return None;
        }
        let before = self.sampleable_locked(&given);
        if given.snapshot?.source_held != self.every_level()
            || before != self.every_level() & !self.without_locked(&given, self.every_level()) {
            return None;
        }
        let prior = given.snapshot?;
        let prior_digest = prior.digest;
        let prior_levels = given.private_levels.clone();
        let (coverage, extra_bytes) = refresh_or_restore_plan(&self.standard, self.packed,
            self.levels, self.layers, before, requested)?;
        if !given.retire_copy_completions() { return None; }
        given.start_restore(coverage, self.every_level(), prior_levels.is_some());
        Some(RestorePermit { owner: self.clone(), before, coverage, extra_bytes, prior_digest,
            prior_digest_coherent: prior.digest_coherent, prior_levels,
            mapped: false, receipt: None, submission: false, required })
    }

    /// A private read-only recording is about to execute after every
    /// older ordinary submission has landed, under the submission lock.
    /// Other sealed recordings may retain pins but cannot execute until
    /// they independently revalidate their source at their own occurrence.
    /// Keep all existing mapped groups while adding demanded groups.
    /// Reinitialize the union after alias activation. No recording can
    /// execute until its own sealed demand is independently validated.
    pub(crate) fn begin_submission_refresh(self: &Arc<Self>, requested: u32,
        _proof: &crate::host::SettledPrivateSubmission<'_>) -> Option<RestorePermit> {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if requested == 0 || requested & !self.every_level() != 0
            || given.refreshing != 0 || given.private_readers != 0 || given.reservation.active.is_some()
            || given.failed || given.gpu_written || !self.native_attached.load(Ordering::Acquire)
            || self.held.load(Ordering::Relaxed) != self.every_level()
            || self.card.load(Ordering::Relaxed) != 0 || self.claimed.load(Ordering::Relaxed) != 0
            || !native_mapping_idle(self.native) { return None; }
        let before = self.sampleable_locked(&given);
        let proof = given.snapshot?;
        let pinned = given.pins.mask();
        let pending = given.pending_pins.mask();
        if proof.source_held != self.every_level()
            || before != self.every_level() & !self.without_locked(&given, self.every_level())
            || requested & !(pinned | pending) != 0
            || requested & !before & !pending != 0 { return None; }
        let (coverage, extra_bytes) = refresh_or_restore_plan(&self.standard, self.packed,
            self.levels, self.layers, before, requested)?;
        if !restore_pins_allowed(true, before, coverage, pinned) { return None; }
        if !given.retire_copy_completions() { return None; }
        let prior_levels = given.private_levels.clone();
        given.start_restore(coverage, self.every_level(), prior_levels.is_some());
        Some(RestorePermit { owner: self.clone(), before, coverage, extra_bytes,
            prior_digest: proof.digest, prior_digest_coherent: proof.digest_coherent,
            prior_levels, mapped: false, receipt: None, submission: true, required: true })
    }

    /// At the renderer's existing idle sweep boundary only. The caller
    /// holds the resource's identity lock, and has verified that no
    /// recording, descriptor or other native reference holds this copy.
    /// No new queue drain is introduced. Reclaim no held or GPU-written
    /// mip, and never split the packed group.
    pub(crate) fn evict_unused(&self, texture: &ID3D12Resource) -> u64 {
        if !virtual_streaming() { return 0; }
        let Some(host) = host() else { return 0; };
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.failed || given.refreshing != 0 || given.reservation.active.is_some() { return 0; }
        let needed = self.held.load(Ordering::Relaxed) | self.card.load(Ordering::Relaxed)
            | self.claimed.load(Ordering::Relaxed) | given.pins.mask() | given.pending_pins.mask();
        let mapped = self.every_level() & !self.without_locked(&given, self.every_level());
        let groups = idle_unused_groups(self.levels, self.standard.len() as u32, mapped, needed);
        match self.retire_groups_locked(&mut given, host.queue(), &host.device, texture, &groups, false) {
            ActiveEviction::Queued { bytes, .. } => bytes,
            _ => 0,
        }
    }

    /// At a serialized ordinary queue boundary, with the exact native
    /// owner locked against replacement. Caller must prove that every
    /// possible consumer of this identity either owns a per-range pin
    /// or is excluded; and that recoverable mips can be restored from
    /// the actual source before a new consumer is recorded. Do not call
    /// this merely because the resource has a low Arc reference count.
    pub(crate) fn evict_active(&self, texture: &ID3D12Resource,
        source: EvictionSource, max_bytes: u64) -> ActiveEviction {
        if !virtual_streaming() || !crate::descriptor::host::reserved_view_admission() {
            return ActiveEviction::Refused;
        }
        let mut budget = ACTIVE_EVICT_BUDGET.lock().unwrap_or_else(|e| e.into_inner());
        let max_bytes = max_bytes.min(*budget);
        let result = self.evict_active_inner(texture, source, max_bytes, 0, false, false);
        match &result {
            ActiveEviction::Queued { bytes, .. } => *budget -= *bytes,
            ActiveEviction::Uncertain => *budget = 0,
            ActiveEviction::Refused => {}
        }
        result
    }

    /// Periodic sole-owner reclamation uses the same bounded pressure
    /// budget as paired retirement, but only at a settled private
    /// occurrence and with all source and future restore proofs.
    pub(crate) fn evict_active_sole(&self, texture: &ID3D12Resource,
        source: EvictionSource, coarsest: u32, max_bytes: u64,
        _proof: &crate::host::SettledPrivateSubmission<'_>) -> ActiveEviction {
        if coarsest.count_ones() != 1 || coarsest & !self.every_level() != 0
            || !sparse_policy_enabled() || !native_mapping_idle(self.native) {
            return ActiveEviction::Refused;
        }
        let mut budget = ACTIVE_EVICT_BUDGET.lock().unwrap_or_else(|e| e.into_inner());
        let result = self.evict_active_inner(texture, source,
            max_bytes.min(*budget), coarsest, true, false);
        match &result {
            ActiveEviction::Queued { bytes, .. } => *budget = budget.saturating_sub(*bytes),
            ActiveEviction::Uncertain => *budget = 0,
            ActiveEviction::Refused => {}
        }
        result
    }

    /// A bounded mandatory allocation retry can reclaim recoverable
    /// paired texture groups even if the last periodic budget tick did
    /// not request eviction. Caller owns the settled submission proof
    /// and spends its separate pressure-relief allowance.
    pub(crate) fn evict_required_pressure(&self, texture: &ID3D12Resource,
        source: EvictionSource, max_bytes: u64, whole_heap: bool,
        _proof: &crate::host::SettledPrivateSubmission<'_>) -> ActiveEviction {
        if !virtual_streaming() || !crate::descriptor::host::reserved_view_admission() {
            return ActiveEviction::Refused;
        }
        let mut budget = ACTIVE_EVICT_BUDGET.lock().unwrap_or_else(|e| e.into_inner());
        let result = self.evict_active_inner(texture, source, max_bytes.min(ACTIVE_EVICT_LIMIT), 0, false, whole_heap);
        match &result {
            ActiveEviction::Queued { bytes, .. } => *budget = budget.saturating_sub(*bytes),
            ActiveEviction::Uncertain => *budget = 0,
            ActiveEviction::Refused => {}
        }
        result
    }

    /// A settled mandatory expansion may exchange unused groups on
    /// its own source-backed sole allocation. Keep every current and
    /// future read lease and the coarsest group; never evict a group
    /// needed by this occurrence, even if the request is still pending.
    pub(crate) fn evict_required_self(&self, texture: &ID3D12Resource,
        source: EvictionSource, requested: u32, max_bytes: u64, whole_heap: bool,
        _proof: &crate::host::SettledPrivateSubmission<'_>) -> ActiveEviction {
        if requested == 0 || requested & !self.every_level() != 0
            || !virtual_streaming() || !crate::descriptor::host::reserved_view_admission()
            || !native_mapping_idle(self.native) { return ActiveEviction::Refused; }
        let mut budget = ACTIVE_EVICT_BUDGET.lock().unwrap_or_else(|e| e.into_inner());
        let result = self.evict_active_inner(texture, source, max_bytes.min(ACTIVE_EVICT_LIMIT), requested, false, whole_heap);
        match &result {
            ActiveEviction::Queued { bytes, .. } => *budget = budget.saturating_sub(*bytes),
            ActiveEviction::Uncertain => *budget = 0,
            ActiveEviction::Refused => {}
        }
        result
    }

    /// Wait only for the complete return from this exact unmap operation.
    /// Its previous mapped range is not reusable until the unmap's
    /// fence lands and its leases actually return to the shared pool.
    pub(crate) fn reclaim_required_self(&self, receipt: &RetirementReceipt,
        wait: std::time::Duration) -> RequiredPressureRelief {
        if receipt.native() != self.native { return RequiredPressureRelief::Refused; }
        let start = std::time::Instant::now();
        let wait = wait.min(std::time::Duration::from_millis(16));
        loop {
            collect_mapping_flights();
            if self.restore_uncertain() { return RequiredPressureRelief::Uncertain; }
            let progress = {
                let mut queues = MAPPING_QUEUES.lock().unwrap_or_else(|e| e.into_inner());
                mapping_predecessors_locked(&mut queues, self.native, None)
            };
            if progress == MappingProgress::Uncertain { return RequiredPressureRelief::Uncertain; }
            let status = receipt.status();
            if status == RequiredPressureRelief::Uncertain { return status; }
            if progress == MappingProgress::Landed && status == RequiredPressureRelief::Reclaimed {
                return RequiredPressureRelief::Reclaimed;
            }
            if start.elapsed() >= wait { return RequiredPressureRelief::Refused; }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn evict_active_inner(&self, texture: &ID3D12Resource,
        source: EvictionSource, max_bytes: u64, protected_extra: u32, idle_only: bool,
        whole_heap: bool) -> ActiveEviction {
        if max_bytes == 0 || source.native != self.native { return ActiveEviction::Refused; }
        let Some(host) = crate::host::host_made() else { return ActiveEviction::Refused; };
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        if given.failed { return ActiveEviction::Uncertain; }
        if idle_only && (given.pins.mask() != 0 || given.pending_pins.mask() != 0) {
            return ActiveEviction::Refused;
        }
        if !self.matches_native(texture) || given.gpu_written || given.refreshing != 0
            || given.reservation.active.is_some() { return ActiveEviction::Refused; }
        let (Some(snapshot), Some(finished)) = (given.snapshot, given.upload_seen()) else {
            return ActiveEviction::Refused;
        };
        if snapshot.source_held != self.every_level() { return ActiveEviction::Refused; }
        if !mapping_landed(finished, snapshot.after) { return ActiveEviction::Refused; }
        let initialized = given.initialized.completed(finished);
        let mapped = self.every_level() & !self.without_locked(&given, self.every_level());
        let sampleable = snapshot.sampleable(mapped, initialized, finished, given.gpu_written);
        let recoverable = source.recoverable(snapshot, self.every_level(), sampleable,
            given.private_levels.as_deref());
        let protected = self.card.load(Ordering::Relaxed) | self.claimed.load(Ordering::Relaxed)
            | given.pins.mask() | given.pending_pins.mask() | protected_extra;
        let mut groups = active_groups(&self.standard, self.packed, self.levels, self.layers,
            mapped, sampleable, initialized, recoverable, protected,
            if whole_heap { u64::MAX } else { max_bytes });
        if whole_heap {
            let Ok(pool) = POOL.try_lock() else { return ActiveEviction::Refused; };
            groups = heap_release_groups(&pool, &given.leases, &groups, max_bytes);
        }
        self.retire_groups_locked(&mut given, host.queue(), &host.device, texture, &groups, true)
    }

    fn retire_groups_locked(&self, given: &mut Given, queue: &ID3D12CommandQueue,
        device: &ID3D12Device, texture: &ID3D12Resource, groups: &[(u32, u32)],
        preserve_source: bool) -> ActiveEviction {
        if given.private_readers != 0 || groups.is_empty() || !self.matches_native(texture) { return ActiveEviction::Refused; }
        let group_tiles = |mip| self.standard.get(mip as usize).copied().unwrap_or(self.packed);
        let Some(actual) = retirement_tiles(&given.leases, groups,
            |mip| u64::from(group_tiles(mip)) * u64::from(self.layers)) else {
            return ActiveEviction::Refused;
        };
        let selected = |(mip, _): &(u32, TileLease)| groups.iter().any(|(group, _)| group == mip);
        let Some(retired) = prepare_retired(&given.leases, selected) else { return ActiveEviction::Refused; };
        {
            let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            if given.leases.iter().filter(|owner| selected(owner))
                .any(|(_, lease)| pool.live.get(&lease.id) != Some(lease)) {
                return ActiveEviction::Refused;
            }
        }
        // Until the queue's preflight succeeds, the original ordered
        // lease vector and all logical coverage remain untouched.
        let bytes = actual * TILE;
        let Some(receipt) = RetirementReceipt::try_new(self.native, bytes) else {
            return ActiveEviction::Refused;
        };
        let result = queue_mapping(device, queue, texture, Some(receipt.clone()),
            || transfer_retired(&mut given.leases, retired, selected), || {
            for &(mip, _) in groups {
                let count = group_tiles(mip);
                for slice in 0..self.layers {
                    let at = group_coordinate(mip + slice * self.levels, 0,
                        self.standard_widths.get(mip as usize).copied());
                    let size = D3D12_TILE_REGION_SIZE { NumTiles: count, ..Default::default() };
                    let flag = D3D12_TILE_RANGE_FLAG_NULL;
                    // SAFETY: full group, excluded/pinned consumers were
                    // checked at the serialized boundary. The mapping
                    // flight retains old leases until its exact signal.
                    unsafe {
                        queue.UpdateTileMappings(texture, 1, Some(&raw const at), Some(&raw const size),
                            None::<&ID3D12Heap>, 1, Some(&raw const flag), None, Some(&raw const count),
                            D3D12_TILE_MAPPING_FLAG_NONE);
                    }
                    STATS[6].fetch_add(1, Ordering::Relaxed);
                    crate::host::tiles_mapped_on(queue);
                }
            }
        });
        if result == MappingResult::NotSubmitted {
            return ActiveEviction::Refused;
        }
        let mut removed = 0;
        for &(mip, mask) in groups {
            if let Some(level) = given.levels.get_mut(mip as usize) { *level = false; }
            else { given.packed = false; }
            given.initialized.clear(mask);
            removed |= mask;
        }
        MIP_RETIRE_ISSUED_BYTES.fetch_add(bytes, Ordering::Relaxed);
        if result == MappingResult::Uncertain {
            given.snapshot = None;
            given.private_levels = None;
            given.failed = true;
            return ActiveEviction::Uncertain;
        }
        given.snapshot = if preserve_source { given.snapshot.and_then(|proof| proof.retire(removed)) } else { None };
        if given.snapshot.is_none() { given.private_levels = None; }
        let mapped = self.every_level() & !self.without_locked(given, self.every_level());
        self.update_required_shown(self.held.load(Ordering::Relaxed) | self.card.load(Ordering::Relaxed), mapped);
        ActiveEviction::Queued { mask: removed, bytes, receipt }
    }

    /// Gives tiles to the levels of `texture` that both `named` and `may`
    /// name (a bit a level, level 0 the lowest) and that have none yet;
    /// the levels the card packs together get theirs when any of them is
    /// so named. `named`: the levels that are the title's or the card's
    /// own, by which the first level a view may show is told; `may`: the
    /// ones of them that may get tiles in this call. To be called only
    /// from a submission-time step of a list that writes every level of
    /// `may`, whole: the call is ahead of that list on `queue`, and tiles
    /// hold what their last owner left.
    /// Returns whether the first level a view may show changed
    /// ([`Tiled::first_shown`]): the caller has the texture's slots made
    /// again.
    #[cfg(test)]
    pub(crate) fn give_on(
        &self,
        queue: &ID3D12CommandQueue,
        device: &ID3D12Device,
        texture: &ID3D12Resource,
        named: u32,
        may: u32,
    ) -> bool {
        let mut given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        self.give_locked(&mut given, queue, device, texture, named, may, may)
    }

    fn give_locked(
        &self,
        given: &mut Given,
        queue: &ID3D12CommandQueue,
        device: &ID3D12Device,
        texture: &ID3D12Resource,
        named: u32,
        may: u32,
        required: u32,
    ) -> bool {
        if given.failed || given.restoring || given.private_readers != 0 || given.reservation.active.is_some() || given.pending_pins.mask() != 0 { return false; }
        let has = |level: u32| level < 32 && named & (1 << level) != 0;
        let now = |level: u32| level < 32 && named & may & (1 << level) != 0;
        let first_packed = self.standard.len() as u32;
        // (subresource, tiles, the level if it has tiles of its own) to map now.
        let mut wanted: Vec<(u32, u32, Option<usize>)> = Vec::new();
        if wanted.try_reserve_exact(self.levels as usize).is_err() { return false; }
        for level in 0..first_packed {
            if !given.levels[level as usize] && now(level) {
                wanted.push((level, self.standard[level as usize], Some(level as usize)));
            }
        }
        if self.packed > 0 && !given.packed && (first_packed..self.levels).any(now) {
            wanted.push((first_packed, self.packed, None));
        }
        if virtual_streaming() {
            // Required GPU writes first; then coarse levels first, so new
            // detail cannot exhaust the pool before the small mip tail.
            wanted.sort_unstable_by_key(|&(subresource, _, _)| {
                (required & self.with_level(subresource) == 0, std::cmp::Reverse(subresource))
            });
        }
        for (subresource, tiles, level) in wanted {
            let split = virtual_streaming();
            let Some(groups) = reserve_slices(self.layers, |_| {
                group_parts(tiles, split, |left, partial| {
                    let part = take(device, left, required & self.with_level(subresource) != 0, partial, None, false)?;
                    let n = part.1.runs.iter().map(|run| run.1).sum();
                    Some((part, n))
                }, return_part)
            }, return_part) else {
                GROUP_REFUSED.fetch_add(1, Ordering::Relaxed);
                continue;
            };
            let multi_heap = groups.iter().any(|parts| parts.len() > 1);
            if !reserve_mapping_owners(&mut given.leases, groups.iter().map(Vec::len)) {
                for part in groups.into_iter().flatten() { return_part(part); }
                GROUP_REFUSED.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let record = || {
                self.record_required_group(queue, texture, RequiredGroup {
                    mip: subresource, mask: self.with_level(subresource), tiles,
                    required: required & self.with_level(subresource) != 0,
                }, &groups);
            };
            let result = if virtual_streaming() {
                queue_mapping(device, queue, texture, None, Vec::new, record)
            } else {
                record();
                MappingResult::Queued
            };
            if result == MappingResult::NotSubmitted {
                for part in groups.into_iter().flatten() { return_part(part); }
                GROUP_REFUSED.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            given.leases.extend(groups.into_iter().flatten().map(|(_, lease)| (subresource, lease)));
            given.snapshot = None;
            given.private_levels = None;
            STATS[2].fetch_add(u64::from(tiles) * u64::from(self.layers) * TILE, Ordering::Relaxed);
            if result == MappingResult::Uncertain {
                given.failed = true;
                break;
            }
            match level {
                Some(level) => given.levels[level] = true,
                None => given.packed = true,
            }
            STATS[5].fetch_add(1, Ordering::Relaxed);
            if multi_heap {
                MULTI_HEAP_GROUPS.fetch_add(1, Ordering::Relaxed);
            }
        }
        let with_tiles = |level: u32| {
            if level < first_packed {
                given.levels[level as usize]
            } else {
                given.packed
            }
        };
        let shown = (0..self.levels).find(|&level| has(level) && with_tiles(level)).unwrap_or(u32::MAX);
        self.shown.swap(shown, Ordering::Relaxed) != shown
    }

    /// The first level a view of the texture may show; `None` while no
    /// level is both held and given (the views are then as the title made
    /// them, and read zeros).
    pub(crate) fn first_shown(&self) -> Option<u32> {
        let shown = self.shown.load(Ordering::Relaxed);
        (shown != u32::MAX).then_some(shown)
    }

    /// Whether level `level` has tiles.
    #[cfg(test)]
    fn has_tiles(&self, level: u32) -> bool {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        match given.levels.get(level as usize) {
            Some(&has) => has,
            None => level < self.levels && given.packed,
        }
    }

    /// Whether every level has tiles.
    #[cfg(test)]
    fn whole(&self) -> bool {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        given.levels.iter().all(|&has| has) && (self.packed == 0 || given.packed)
    }

    /// A bit for every level of the texture.
    pub(crate) fn every_level(&self) -> u32 {
        if self.levels >= 32 { u32::MAX } else { (1 << self.levels) - 1 }
    }

    pub(crate) fn layers(&self) -> u32 { self.layers }

    pub(crate) fn private_coverage(&self, requested: u32) -> Option<(u32, u64)> {
        private_mip_plan(&self.standard, self.packed, self.levels, self.layers, requested)
    }

    /// The bytes of the tiles it has now.
    pub(crate) fn given_bytes(&self) -> u64 {
        let given = self.given.lock().unwrap_or_else(|e| e.into_inner());
        given.leases.iter().flat_map(|(_, lease)| &lease.runs).map(|run| u64::from(run.1) * TILE).sum()
    }
}

fn initial_receipt_matches<T>(bound: Option<&std::sync::Weak<T>>, receipt: &Arc<T>) -> bool {
    bound.is_some_and(|bound| std::sync::Weak::ptr_eq(bound, &Arc::downgrade(receipt)))
}

// Only the exact SRV demand needs a fresh source capture, but native
// packed siblings share one physical mapping and must be captured as a
// group. The complete mapped union must already have landed.
fn private_reader_source_mask(all: u32, first_packed: u32, requested: u32,
    mapped: u32, completed: u32, leased: u32) -> Option<u32> {
    if all == 0 || first_packed > 16 || requested == 0 || requested & !all != 0
        || mapped == 0 || mapped & !all != 0 || completed != mapped
        || requested & !(leased & mapped) != 0 { return None; }
    let packed = all & !((1u32 << first_packed) - 1);
    if mapped & packed != 0 && mapped & packed != packed { return None; }
    Some(if requested & packed != 0 { requested | packed } else { requested })
}

#[test]
fn cpu_b167_private_reader_requires_complete_mapped_union_and_packed_source() {
    let all = 0b11111;
    assert_eq!(private_reader_source_mask(all, 2, 0b00100, 0b11110, 0b11110, 0b00100), Some(0b11100));
    assert_eq!(private_reader_source_mask(all, 2, 0b00010, 0b11110, 0b11110, 0b00010), Some(0b00010));
    assert_eq!(private_reader_source_mask(all, 2, 0b00110, 0b11110, 0b11110, 0b00110), Some(0b11110));
    assert_eq!(private_reader_source_mask(all, 2, 0b00100, 0b01100, 0b01100, 0b00100), None);
    assert_eq!(private_reader_source_mask(all, 2, 0b00100, 0b11110, 0b11100, 0b00100), None);
    assert_eq!(private_reader_source_mask(all, 2, 0b00100, 0b11110, 0b11110, 0b00010), None);
    assert_eq!(private_reader_source_mask(all, 2, 0b00001, 0b11110, 0b11110, 0b00001), None);
    assert_eq!(private_reader_source_mask(all, 5, 0b00010, 0b10010, 0b10010, 0b00010), Some(0b00010));
}

#[test]
fn cpu_b166_initial_receipt_requires_the_bound_occurrence() {
    let first = Arc::new(7u32);
    let other = Arc::new(7u32);
    let bound = Arc::downgrade(&first);
    assert!(initial_receipt_matches(Some(&bound), &first.clone()));
    assert!(!initial_receipt_matches(Some(&bound), &other));
    assert!(!initial_receipt_matches(None, &first));
    drop(first);
    assert!(bound.upgrade().is_none());
    assert!(!initial_receipt_matches(Some(&bound), &other));
}

impl Drop for Tiled {
    fn drop(&mut self) {
        let given = self.given.get_mut().unwrap_or_else(|e| e.into_inner());
        if !given.leases.is_empty() {
            // Same opt-in boundary as staging and placed texture returns.
            // Sample before locking the pool, and check completion under
            // its lock so a racing completion cannot strand a ready return.
            let after = crate::pool::return_after();
            let mut released: [Option<ID3D12Heap>; 16] = std::array::from_fn(|_| None);
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            let mut finished = crate::host::submissions().1;
            for (_, lease) in given.leases.drain(..) {
                let (bytes, detached) = pool.return_lease_into(lease, after, finished, &mut released);
                account_return((bytes, 0));
                if detached != 0 && released.last().is_some_and(Option::is_some) {
                    drop(pool);
                    release_heaps(std::mem::replace(&mut released, std::array::from_fn(|_| None)));
                    pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
                    // Completion may have advanced during native
                    // Release; resample at the new ownership boundary.
                    finished = crate::host::submissions().1;
                }
            }
            drop(pool);
            release_heaps(released);
        }
        STATS[0].fetch_sub(1, Ordering::Relaxed);
        STATS[1].fetch_sub(self.full, Ordering::Relaxed);
    }
}

/// The native texture may outlive HostTexture (for example, a caller may
/// clone its ID3D12Resource). Retain the tile owner until both are gone.
/// The notice must not hold the resource itself: that would create a cycle.
#[repr(C)]
struct TileNotice {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    _tiles: Arc<Tiled>,
}

struct NoticeMethods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for NoticeMethods {}
static NOTICE: NoticeMethods = NoticeMethods([notice_query as *const (), notice_add_ref as *const (), notice_release as *const ()]);

unsafe extern "system" fn notice_query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        *out = std::ptr::null_mut();
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            notice_add_ref(this);
            *out = this;
            return HRESULT(0);
        }
    }
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn notice_add_ref(this: *mut c_void) -> u32 {
    // SAFETY: a live reference to one of our notices.
    unsafe { (*this.cast::<TileNotice>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn notice_release(this: *mut c_void) -> u32 {
    // SAFETY: a live reference; the final release owns the original box.
    unsafe {
        let left = (*this.cast::<TileNotice>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let notice = Box::from_raw(this.cast::<TileNotice>());
            notice._tiles.native_attached.store(false, Ordering::Release);
            drop(notice);
        }
        left
    }
}

fn retain_tiled(tiled: Tiled, attach: impl FnOnce(&IUnknown) -> bool) -> Option<Arc<Tiled>> {
    let tiled = Arc::new(tiled);
    let raw = Box::into_raw(Box::new(TileNotice {
        methods: &NOTICE.0,
        references: AtomicU32::new(1),
        _tiles: tiled.clone(),
    }));
    // SAFETY: the box is a COM object of ours with one owned reference.
    let notice = unsafe { IUnknown::from_raw(raw.cast()) };
    // No tile mappings exist yet. If attachment fails, refuse this reserved
    // texture and let the existing committed-texture fallback run.
    if !attach(&notice) { return None; }
    tiled.native_attached.store(true, Ordering::Release);
    Some(tiled)
}

/// Keeps a two-dimensional shader view (2D or 2D array) from the levels
/// before `first` of a texture of `levels` levels: it starts at `first` if
/// it started before it, shows as many levels fewer (clamped to the
/// remaining levels), and reduces `ResourceMinLODClamp` by the same shift so
/// the effective minimum LOD stays at the same resource level.
pub(crate) fn show_from(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, first: u32, levels: u32) {
    if first >= levels {
        return;
    }
    let clamp = |most: &mut u32, mips: &mut u32, min_lod: &mut f32| {
        if first <= *most {
            return;
        }
        let fewer = first - *most;
        *most = first;
        if *mips != u32::MAX {
            *mips = mips.saturating_sub(fewer).clamp(1, levels - first);
        }
        if *min_lod > 0.0 {
            *min_lod = (*min_lod - fewer as f32).max(0.0);
        }
    };
    match desc.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: `ViewDimension` selects `Texture2D`.
            let view = unsafe { &mut desc.Anonymous.Texture2D };
            clamp(&mut view.MostDetailedMip, &mut view.MipLevels, &mut view.ResourceMinLODClamp);
        }
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            // SAFETY: `ViewDimension` selects `Texture2DArray`.
            let view = unsafe { &mut desc.Anonymous.Texture2DArray };
            clamp(&mut view.MostDetailedMip, &mut view.MipLevels, &mut view.ResourceMinLODClamp);
        }
        _ => {}
    }
}

/// For the log, with the texture queue's line: what this saves, and what
/// the mapping calls cost since the line before.
pub(crate) fn status() {
    static BEFORE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    if virtual_streaming() {
        let issued = MAPPING_ISSUED.load(Ordering::Relaxed);
        let landed = MAPPING_LANDED.load(Ordering::Relaxed);
        tracing::info!(
            target: "victory_gpu::virtual_texture",
            heap_bytes = s[3],
            leased_or_retiring_bytes = s[2],
            heap_created_bytes_total = HEAP_GROWTH.load(Ordering::Relaxed),
            budget_refusals_total = GROWTH_REFUSED.load(Ordering::Relaxed),
            group_refusals_total = GROUP_REFUSED.load(Ordering::Relaxed),
            multi_heap_groups_total = MULTI_HEAP_GROUPS.load(Ordering::Relaxed),
            mapping_issued_total = issued,
            mapping_landed_total = landed,
            mapping_pending = issued.saturating_sub(landed),
            mapping_uncertain_total = MAPPING_UNCERTAIN.load(Ordering::Relaxed),
            mip_retire_issued_bytes_total = MIP_RETIRE_ISSUED_BYTES.load(Ordering::Relaxed),
            mip_reclaimed_bytes_total = MIP_RECLAIMED_BYTES.load(Ordering::Relaxed),
            "virtual texture pool"
        );
    }
    if s[4] == 0 {
        return;
    }
    let calls = s[6] - BEFORE[0].swap(s[6], Ordering::Relaxed);
    let micros = s[7] - BEFORE[1].swap(s[7], Ordering::Relaxed);
    tracing::info!(
        "textures with levels on demand: {} alive ({} made so far), {} MB of the card given to {} levels in all, \
         {} MB of the card not allocated for levels the title does not hold ({} MB if every level had memory); \
         the pool's heaps {} MB ({} given back to the card so far); since the line before: {} calls of \
         UpdateTileMappings in {} microseconds; in all {} calls, {} microseconds; {} uploads left a held \
         level without memory (no room on the card, or no heap), {} uploads were recorded again for one",
        s[0],
        s[4],
        s[2] >> 20,
        s[5],
        s[1].saturating_sub(s[2]) >> 20,
        s[1] >> 20,
        s[3] >> 20,
        s[8],
        calls,
        micros,
        s[6],
        s[7],
        s[9],
        s[10],
    );
}

/// On the card, without the title: what levels on demand relies on, with
/// the pool and the mapping call of this module on a device of the test's
/// own. One test, one device: the pool is one for the process, and its
/// heaps belong to the device that made them.
///
/// Run by name, alone, no game needed:
/// `cargo test -p victory-gpu --release -- --ignored levels_on_demand --nocapture`
///
/// It runs on the SOFTWARE adapter unless `VICTORY_TILES_TEST_CARD=1`: on
/// that adapter nothing reaches the card or its driver, so nothing it does
/// can reset the driver or touch the screen. Wherever it runs, the debug
/// layer is switched on if Windows has it (the optional feature "Graphics
/// Tools"), its messages are printed after every step, and the test stops
/// at the first error or lost device with the step's name, before
/// anything else is sent. On the card it does not run without the layer,
/// and no wait is longer than 1.5 s.
#[cfg(test)]
mod tests {
    use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    use windows::core::{Interface, s};

    use super::*;
    use crate::host::{compile, transition, warp_adapter};

    const SIDE: u32 = 1024;
    const LEVELS: u16 = 11;

    /// Two views of one texture read at the same place and level: the
    /// first as the layer makes it for a texture whose level 0 has no
    /// memory, the second as the title asked.
    const LOOK: &str = r#"
#define RS "DescriptorTable(SRV(t0, numDescriptors = 2)), UAV(u0), StaticSampler(s0, filter = FILTER_MIN_MAG_MIP_POINT)"
Texture2D<float4> clamped : register(t0);
Texture2D<float4> whole : register(t1);
SamplerState nearest : register(s0);
RWByteAddressBuffer words : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void look() {
    float4 a = clamped.SampleLevel(nearest, float2(0.3, 0.3), 0);
    float4 b = whole.SampleLevel(nearest, float2(0.3, 0.3), 0);
    words.Store(0, (uint)(a.x * 255.0 + 0.5));
    words.Store(4, (uint)(b.x * 255.0 + 0.5));
}
"#;

    /// Where each level of a texture lies in a buffer of all of them: its
    /// place, its rows, the bytes of a row that are the level's own, and
    /// the buffer's bytes.
    struct Laid {
        footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
        rows: Vec<u32>,
        wide: Vec<u64>,
        total: u64,
    }

    struct Rig {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        event: HANDLE,
        submitted: u64,
        /// The debug layer's messages, if Windows has the layer.
        messages: Option<ID3D12InfoQueue>,
        /// What the test is doing, for the message when it stops.
        step: &'static str,
        /// On the card, not on the software adapter.
        card: bool,
    }

    impl Rig {
        /// The software adapter, or the default one with
        /// `VICTORY_TILES_TEST_CARD=1`; `None` without one, without tiled
        /// resources of tier 2, or on the card without the debug layer.
        fn new() -> Option<Rig> {
            // SAFETY: plain object creation on a device of our own.
            unsafe {
                let card = std::env::var_os("VICTORY_TILES_TEST_CARD").is_some_and(|v| v == "1");
                // The debug layer, before the device is made: a call that
                // is not well formed is then refused and named by the
                // runtime, not handed to the driver.
                let mut layer: Option<ID3D12Debug> = None;
                let layered = D3D12GetDebugInterface(&mut layer).is_ok() && layer.is_some();
                layer.iter().for_each(|l| l.EnableDebugLayer());
                if card && !layered {
                    eprintln!("no D3D12 debug layer (Windows optional feature \"Graphics Tools\"): not run on the card without it");
                    return None;
                }
                let mut device: Option<ID3D12Device> = None;
                if card {
                    D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                } else {
                    let adapter = warp_adapter().ok()?;
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                }
                let device = device?;
                let messages = device.cast::<ID3D12InfoQueue>().ok();
                let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
                device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .ok()?;
                eprintln!(
                    "levels on demand, {}: tiled resources tier {}, debug layer {}",
                    if card { "ON THE CARD" } else { "on the software adapter" },
                    options.TiledResourcesTier.0,
                    if messages.is_some() { "on" } else { "not installed" }
                );
                if options.TiledResourcesTier.0 < 2 {
                    return None;
                }
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .ok()?;
                let allocator: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                Some(Rig {
                    device,
                    queue,
                    allocator,
                    list,
                    fence,
                    event,
                    submitted: 0,
                    messages,
                    step: "making the device",
                    card,
                })
            }
        }

        /// Prints what the debug layer said since the last call; the first
        /// error among it (as `host.rs` `log_messages` reads them).
        fn said(&self) -> Option<String> {
            let queue = self.messages.as_ref()?;
            let mut first_error = None;
            // SAFETY: each message is read into a buffer of the size the
            // queue reports, then the queue is emptied.
            unsafe {
                for i in 0..queue.GetNumStoredMessages() {
                    let mut size = 0;
                    if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                        continue;
                    }
                    let mut buffer = vec![0u64; size.div_ceil(8)];
                    let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                        let m = &*message;
                        let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                        let text = String::from_utf8_lossy(text);
                        let text = text.trim_end_matches('\0');
                        eprintln!("D3D12 says (severity {}, id {}): {text}", m.Severity.0, m.ID.0);
                        if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                            first_error = Some(text.to_owned());
                        }
                    }
                }
                queue.ClearStoredMessages();
            }
            first_error
        }

        /// Stops the test, naming the step, if the device is lost or the
        /// debug layer reported an error: nothing more is sent after it.
        fn check(&self, what: &str) {
            let error = self.said();
            // SAFETY: a plain query.
            let removed = unsafe { self.device.GetDeviceRemovedReason() };
            assert!(removed.is_ok(), "{}, {what}: the device is lost: {removed:?}", self.step);
            assert!(error.is_none(), "{}, {what}: the debug layer reports an error: {}", self.step, error.unwrap_or_default());
        }

        /// Gives tiles as a submission would, and stops if the mapping
        /// call was refused.
        fn give(&self, tiled: &Tiled, texture: &ID3D12Resource, levels: u32) {
            tiled.give_on(&self.queue, &self.device, texture, levels, levels);
            self.check("tiles given");
        }

        /// Records with `record`, runs the list behind what is already on
        /// the queue (tile mappings among it), waits for the card and
        /// opens the list again.
        fn run(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
            record(&self.list);
            self.submitted += 1;
            // SAFETY: our list, queue and fence; the allocator is reset
            // only after the card finished everything recorded from it.
            unsafe {
                self.list.Close().unwrap();
                let run: ID3D12CommandList = self.list.cast().unwrap();
                self.queue.ExecuteCommandLists(&[Some(run)]);
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                self.fence.SetEventOnCompletion(self.submitted, self.event).unwrap();
                // Never without end: a step is a few copies of a few
                // megabytes. On the card the limit stays under Windows' own
                // two seconds; the software adapter, which compiles its
                // shader on first use and resets nothing, gets longer.
                let limit = if self.card { 1500 } else { 20_000 };
                let waited = WaitForSingleObject(self.event, limit);
                self.check("a submission");
                assert!(
                    waited == WAIT_OBJECT_0,
                    "{}: a submission did not finish within {limit} ms; stopped before another is sent",
                    self.step
                );
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
            }
        }

        fn buffer(&self, kind: D3D12_HEAP_TYPE, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES, bytes: u64) -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: plain buffer creation.
            unsafe {
                self.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                    .unwrap();
            }
            out.unwrap()
        }

        /// A square texture description of `side` texels and `levels`
        /// levels; `reserved`: in the layout a texture without memory of
        /// its own must have.
        fn desc(format: DXGI_FORMAT, side: u32, levels: u16, reserved: bool) -> D3D12_RESOURCE_DESC {
            D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(side),
                Height: side,
                DepthOrArraySize: 1,
                MipLevels: levels,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: if reserved { D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE } else { D3D12_TEXTURE_LAYOUT_UNKNOWN },
                ..Default::default()
            }
        }

        /// A texture without memory, in the state copies into it need, and
        /// how the card cuts it.
        fn reserved(&self, desc: &D3D12_RESOURCE_DESC) -> (ID3D12Resource, Arc<Tiled>) {
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation; a texture that is no target has no clear value.
            let asked = unsafe {
                self.device
                    .CreateReservedResource(desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made)
            };
            // The layer's reason first, if it refused.
            self.check("a texture without memory made");
            asked.expect("a reserved texture");
            let texture = made.expect("a reserved texture");
            let tiled = Tiled::make(&self.device, &texture, u32::from(desc.MipLevels)).expect("the card says how it cuts the texture");
            (texture, tiled)
        }

        fn footprints(&self, desc: &D3D12_RESOURCE_DESC) -> Laid {
            let levels = usize::from(desc.MipLevels);
            let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); levels];
            let mut rows = vec![0u32; levels];
            let mut wide = vec![0u64; levels];
            let mut total = 0u64;
            // SAFETY: outputs for `levels` subresources.
            unsafe {
                self.device.GetCopyableFootprints(
                    desc,
                    0,
                    levels as u32,
                    0,
                    Some(footprints.as_mut_ptr()),
                    Some(rows.as_mut_ptr()),
                    Some(wide.as_mut_ptr()),
                    Some(&mut total),
                );
            }
            Laid {
                footprints,
                rows,
                wide,
                total,
            }
        }

        /// An upload buffer of `total` bytes in which the bytes of each
        /// level are `byte(level)`.
        fn filled(&self, layout: &Laid, byte: impl Fn(usize) -> u8) -> ID3D12Resource {
            let (footprints, rows) = (&layout.footprints, &layout.rows);
            let upload = self.buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, layout.total);
            // SAFETY: the buffer is `total` bytes; each level's rows lie inside it.
            unsafe {
                let mut data = std::ptr::null_mut();
                upload.Map(0, None, Some(&mut data)).unwrap();
                for (level, f) in footprints.iter().enumerate() {
                    let len = rows[level] as usize * f.Footprint.RowPitch as usize;
                    std::slice::from_raw_parts_mut(data.cast::<u8>().add(f.Offset as usize), len).fill(byte(level));
                }
                upload.Unmap(0, None);
            }
            upload
        }

        /// Copies every level of `texture` from `upload`, then every level
        /// back, and gives for each level the first sixteen bytes read of
        /// its first row and of the row and column half way (another tile
        /// of a level of several).
        fn round_trip(
            &mut self,
            texture: &ID3D12Resource,
            layout: &Laid,
            upload: Option<&ID3D12Resource>,
        ) -> Vec<[Vec<u8>; 2]> {
            let (footprints, rows) = (&layout.footprints, &layout.rows);
            let back = self.buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, layout.total);
            self.run(|list| {
                // SAFETY: an open list; the texture and buffers outlive the run.
                unsafe {
                    if let Some(upload) = upload {
                        for (level, f) in footprints.iter().enumerate() {
                            list.CopyTextureRegion(&sub(texture, level as u32), 0, 0, 0, &placed(upload, *f), None);
                        }
                    }
                    list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    for (level, f) in footprints.iter().enumerate() {
                        list.CopyTextureRegion(&placed(&back, *f), 0, 0, 0, &sub(texture, level as u32), None);
                    }
                    list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                }
            });
            let mut read = Vec::new();
            // SAFETY: a read-back buffer of `total` bytes the finished list copied into.
            unsafe {
                let mut data = std::ptr::null_mut();
                back.Map(0, None, Some(&mut data)).unwrap();
                for (level, f) in footprints.iter().enumerate() {
                    let pitch = f.Footprint.RowPitch as usize;
                    let len = rows[level] as usize * pitch;
                    let bytes = std::slice::from_raw_parts(data.cast::<u8>().cast_const().add(f.Offset as usize), len);
                    // The bytes of a row that are the level's own (its
                    // blocks or texels; the rest of the pitch is padding).
                    let own = layout.wide[level] as usize;
                    let wide = own.min(len).min(16);
                    let first = bytes[..wide].to_vec();
                    let middle = (rows[level] as usize / 2) * pitch + ((own / 2) & !15);
                    let far = if rows[level] >= 2 && own >= 32 && middle + wide <= len {
                        bytes[middle..middle + wide].to_vec()
                    } else {
                        first.clone()
                    };
                    read.push([first, far]);
                }
                back.Unmap(0, None);
            }
            read
        }
    }

    fn sub(texture: &ID3D12Resource, index: u32) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
        }
    }

    fn placed(buffer: &ID3D12Resource, footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        }
    }

    fn all(bytes: &[Vec<u8>; 2], want: u8) -> bool {
        bytes.iter().all(|part| part.iter().all(|&b| b == want))
    }

    /// The levels from `first` on, a bit a level.
    fn from_level(first: u32) -> u32 {
        (u32::MAX << first) & ((1 << u32::from(LEVELS)) - 1)
    }

    /// (i) Levels arrive one by one: after each step every level with
    /// tiles reads back its own bytes and every level without reads zeros.
    fn levels_arrive(rig: &mut Rig, format: DXGI_FORMAT) {
        rig.step = if format == DXGI_FORMAT_BC7_UNORM { "step 1, levels arrive (BC7)" } else { "step 1, levels arrive (BC3)" };
        let desc = Rig::desc(format, SIDE, LEVELS, true);
        let (texture, tiled) = rig.reserved(&desc);
        // (The card packs the levels smaller than a tile into shared
        // tiles; the software adapter may give each its own.)
        eprintln!(
            "format {}: {} levels with tiles of their own ({:?} tiles), {} tiles for the packed ones",
            format.0,
            tiled.standard.len(),
            tiled.standard,
            tiled.packed
        );
        assert!(!rig.card || tiled.packed > 0, "on the card a 1024 texture has levels smaller than a tile");
        let layout = rig.footprints(&desc);
        let upload = rig.filled(&layout, |level| level as u8 + 1);
        for first in [3u32, 1, 0] {
            // Ahead of the list on the queue, as at a submission.
            rig.give(&tiled, &texture, from_level(first));
            let read = rig.round_trip(&texture, &layout, Some(&upload));
            for (level, bytes) in read.iter().enumerate() {
                let want = if tiled.has_tiles(level as u32) { level as u8 + 1 } else { 0 };
                assert!(all(bytes, want), "format {} from level {first}: level {level} reads {bytes:?}, wanted {want}", format.0);
            }
        }
        assert!(tiled.whole());
        assert_eq!(tiled.first_shown(), Some(0));
    }

    /// (ii) A copy on the card into a level without tiles is dropped; the
    /// same copy in a list that runs after the level was given lands.
    fn a_card_copy_lands_after_the_give(rig: &mut Rig) {
        rig.step = "step 2, a copy on the card into a level without tiles";
        let format = DXGI_FORMAT_BC7_UNORM;
        let desc = Rig::desc(format, SIDE, LEVELS, true);
        let (texture, tiled) = rig.reserved(&desc);
        let layout = rig.footprints(&desc);
        // The last level with tiles of its own, and a texture of its size
        // with every byte 0x5a to copy from.
        let level = tiled.standard.len() as u32 - 1;
        let source_desc = Rig::desc(format, SIDE >> level, 1, false);
        let source_layout = rig.footprints(&source_desc);
        let source_bytes = rig.filled(&source_layout, |_| 0x5a);
        let mut made: Option<ID3D12Resource> = None;
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        // SAFETY: plain texture creation.
        unsafe {
            rig.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &source_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made)
                .unwrap();
        }
        let source = made.unwrap();
        rig.run(|list| {
            // SAFETY: an open list and live resources.
            unsafe {
                list.CopyTextureRegion(&sub(&source, 0), 0, 0, 0, &placed(&source_bytes, source_layout.footprints[0]), None);
                list.ResourceBarrier(&[transition(&source, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                // No tiles yet: this copy goes nowhere.
                list.CopyTextureRegion(&sub(&texture, level), 0, 0, 0, &sub(&source, 0), None);
            }
        });
        let before = rig.round_trip(&texture, &layout, None);
        assert!(all(&before[level as usize], 0), "a copy into a level without tiles left {:?}", before[level as usize]);
        // As `texture.rs` `card_writes` has it: the give at the list's
        // submission, the copy in the list.
        assert_ne!(tiled.claim(tiled.with_level(level)), 0, "the level is new");
        rig.give(&tiled, &texture, tiled.with_level(level));
        rig.run(|list| {
            // SAFETY: as above.
            unsafe { list.CopyTextureRegion(&sub(&texture, level), 0, 0, 0, &sub(&source, 0), None) };
        });
        let after = rig.round_trip(&texture, &layout, None);
        assert!(all(&after[level as usize], 0x5a), "the copy after the give left {:?}", after[level as usize]);
        assert_eq!(tiled.claim(tiled.with_level(level)), 0, "claimed once");
    }

    /// (iii) Tiles a texture gave back go to the next one, which reads
    /// what was written into it and zeros where it has no tiles; what a
    /// level given and not written reads is printed (the reason no level
    /// is given outside a list that writes it).
    fn a_reused_tile_reads_as_written(rig: &mut Rig) {
        rig.step = "step 3, a reused tile";
        let desc = Rig::desc(DXGI_FORMAT_BC7_UNORM, SIDE, LEVELS, true);
        let layout = rig.footprints(&desc);
        let (first, first_tiles) = rig.reserved(&desc);
        let level = first_tiles.standard.len() as u32 - 1;
        rig.give(&first_tiles, &first, 1 << level);
        let upload = rig.filled(&layout, |_| 0xa5);
        let read = rig.round_trip(&first, &layout, Some(&upload));
        assert!(all(&read[level as usize], 0xa5));
        let runs = first_tiles.given.lock().unwrap().physical_runs();
        drop(first_tiles);
        drop(first);
        let (second, second_tiles) = rig.reserved(&desc);
        rig.give(&second_tiles, &second, 1 << level);
        let reused = second_tiles.given.lock().unwrap().physical_runs() == runs;
        let unwritten = rig.round_trip(&second, &layout, None);
        eprintln!(
            "a level given tiles and not written reads {:?} (its tiles are the first texture's: {reused})",
            &unwritten[level as usize][0][..4]
        );
        let upload = rig.filled(&layout, |_| 0x3c);
        let read = rig.round_trip(&second, &layout, Some(&upload));
        assert!(all(&read[level as usize], 0x3c), "the reused level reads {:?}", read[level as usize]);
        assert!(all(&read[0], 0), "level 0 has no tiles and reads {:?}", read[0]);
    }

    /// Run alone on the prime's device under its GPU lock. The rig waits
    /// after each upload/readback, so this exercises native reference
    /// lifetime independently of submission-watermark simulation.
    #[test]
    #[ignore = "on the card: run by exact name alone"]
    fn native_clone_keeps_mapped_tiles_until_final_release() {
        let Some(mut rig) = Rig::new() else {
            eprintln!("SKIPPED: no supported adapter or required debug layer");
            return;
        };
        rig.step = "native clone lifetime";
        let desc = Rig::desc(DXGI_FORMAT_BC7_UNORM, SIDE, LEVELS, true);
        let layout = rig.footprints(&desc);
        let (first, first_tiles) = rig.reserved(&desc);
        let level = first_tiles.standard.len() as u32 - 1;
        rig.give(&first_tiles, &first, 1 << level);
        let upload = rig.filled(&layout, |_| 0xa5);
        assert!(all(&rig.round_trip(&first, &layout, Some(&upload))[level as usize], 0xa5));
        let runs = first_tiles.given.lock().unwrap().physical_runs();
        let owner = Arc::downgrade(&first_tiles);
        let native = first.clone();
        drop(first_tiles);
        drop(first);
        assert!(owner.upgrade().is_some(), "native clone retains tile owner");
        let (second, second_tiles) = rig.reserved(&desc);
        rig.give(&second_tiles, &second, 1 << level);
        let other = second_tiles.given.lock().unwrap().physical_runs();
        assert!(!runs.iter().any(|&(h, a, n)| other.iter().any(|&(j, b, m)| h == j && a < b + m && b < a + n)),
            "live native mappings must not overlap a new allocation");
        let upload = rig.filled(&layout, |_| 0x3c);
        assert!(all(&rig.round_trip(&second, &layout, Some(&upload))[level as usize], 0x3c));
        assert!(all(&rig.round_trip(&native, &layout, None)[level as usize], 0xa5),
            "native clone retains original bytes after another allocation");
        drop(native);
        assert!(owner.upgrade().is_none(), "last native reference releases tile owner");
        let (third, third_tiles) = rig.reserved(&desc);
        rig.give(&third_tiles, &third, 1 << level);
        assert_eq!(third_tiles.given.lock().unwrap().physical_runs(), runs, "finished runs reusable after native release");
        let upload = rig.filled(&layout, |_| 0x7e);
        assert!(all(&rig.round_trip(&third, &layout, Some(&upload))[level as usize], 0x7e));
        rig.check("native clone lifetime complete");
        eprintln!("native clone lifetime passed {}", if rig.card { "ON THE CARD" } else { "on software adapter" });
    }

    /// (iv) A level whose tiles come from several runs of the heap (single
    /// free tiles between taken ones) reads as written in every tile.
    fn a_level_on_several_ranges(rig: &mut Rig) {
        rig.step = "step 4, a level on several ranges of the heap";
        // Three single tiles; the first and the last go back, the middle
        // one stays taken.
        let singles: Vec<_> = (0..3).map(|_| take(&rig.device, 1, true, false, None, false).expect("a tile")).collect();
        give_back(singles[0].1.clone());
        give_back(singles[2].1.clone());
        let desc = Rig::desc(DXGI_FORMAT_BC7_UNORM, SIDE, LEVELS, true);
        let layout = rig.footprints(&desc);
        let (texture, tiled) = rig.reserved(&desc);
        // Level 1 of a 1024 texture: four tiles.
        assert!(tiled.standard.len() > 1 && tiled.standard[1] >= 2);
        rig.give(&tiled, &texture, 1 << 1);
        let runs = tiled.given.lock().unwrap().physical_runs().len();
        eprintln!("level 1 ({} tiles) was mapped on {runs} ranges", tiled.standard[1]);
        assert!(runs >= 2, "the single free tiles were not used first");
        let upload = rig.filled(&layout, |_| 0x77);
        let read = rig.round_trip(&texture, &layout, Some(&upload));
        assert!(all(&read[1], 0x77), "level 1 reads {:?}", read[1]);
        give_back(singles[1].1.clone());
    }

    /// (v) A view made by [`show_from`] of a texture whose level 0 has no
    /// tiles returns level 1's colour for a sample at level 0; the view as
    /// the title asked returns zero.
    fn the_view_starts_at_the_first_level_with_tiles(rig: &mut Rig) -> Option<()> {
        rig.step = "step 5, the view from the first level with tiles";
        let cs = compile(LOOK, s!("look"), s!("cs_5_1")).ok()?;
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let desc = Rig::desc(format, SIDE, LEVELS, true);
        let layout = rig.footprints(&desc);
        let (texture, tiled) = rig.reserved(&desc);
        // Every level but the largest; each level's bytes are sixteen
        // times its number plus one.
        rig.give(&tiled, &texture, from_level(1));
        assert_eq!(tiled.first_shown(), Some(1));
        let upload = rig.filled(&layout, |level| (level as u8 + 1) * 16);
        rig.round_trip(&texture, &layout, Some(&upload));
        // SAFETY: plain object creation; the views are made in a heap
        // that lives to the end of the function, of a live texture.
        let (root, pipeline, views, words, back) = unsafe {
            let root: ID3D12RootSignature = rig.device.CreateRootSignature(0, &cs[..]).ok()?;
            let pipeline: ID3D12PipelineState = rig
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: cs.as_ptr().cast(),
                        BytecodeLength: cs.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            let views: ID3D12DescriptorHeap = rig
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            let as_asked = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: 5768,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: u32::MAX,
                        PlaneSlice: 0,
                        ResourceMinLODClamp: 0.0,
                    },
                },
            };
            let mut shown = as_asked;
            show_from(&mut shown, tiled.first_shown()?, u32::from(LEVELS));
            assert_eq!(shown.Anonymous.Texture2D.MostDetailedMip, 1);
            let step = rig.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let mut at = views.GetCPUDescriptorHandleForHeapStart();
            rig.device.CreateShaderResourceView(&texture, Some(&raw const shown), at);
            at.ptr += step;
            rig.device.CreateShaderResourceView(&texture, Some(&raw const as_asked), at);
            let words = rig.buffer(
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                256,
            );
            let back = rig.buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, 256);
            (root, pipeline, views, words, back)
        };
        // Before the one dispatch: the pipeline and both views are sound.
        rig.check("the pipeline and the views made");
        rig.run(|list| {
            // SAFETY: an open list and live objects.
            unsafe {
                list.ResourceBarrier(&[transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                list.SetDescriptorHeaps(&[Some(views.clone())]);
                list.SetComputeRootSignature(&root);
                list.SetPipelineState(&pipeline);
                list.SetComputeRootDescriptorTable(0, views.GetGPUDescriptorHandleForHeapStart());
                list.SetComputeRootUnorderedAccessView(1, words.GetGPUVirtualAddress());
                list.Dispatch(1, 1, 1);
                list.ResourceBarrier(&[transition(&words, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyBufferRegion(&back, 0, &words, 0, 16);
            }
        });
        // SAFETY: a read-back buffer the finished list copied sixteen bytes into.
        let read = unsafe {
            let mut data = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: 16 };
            back.Map(0, Some(&range), Some(&mut data)).unwrap();
            let read = std::slice::from_raw_parts(data.cast::<u32>(), 2).to_vec();
            back.Unmap(0, None);
            read
        };
        eprintln!("a sample at level 0: {} through the view from level 1, {} through the view as asked", read[0], read[1]);
        assert_eq!(read[0], 32, "the view from the first level with tiles reads level 1");
        assert_eq!(read[1], 0, "the view from level 0 reads a level without tiles");
        Some(())
    }

    fn a_full_card_keeps_new_levels_waiting(rig: &mut Rig) {
        rig.step = "step 6, no room on the card: held levels wait, and get their tiles when asked again";
        let desc = Rig::desc(DXGI_FORMAT_BC7_UNORM, SIDE, LEVELS, true);
        let (texture, tiled) = rig.reserved(&desc);
        let layout = rig.footprints(&desc);
        let upload = rig.filled(&layout, |level| level as u8 + 1);
        let read_as_given = |rig: &mut Rig, what: &str| {
            let read = rig.round_trip(&texture, &layout, Some(&upload));
            for (level, bytes) in read.iter().enumerate() {
                let want = if tiled.has_tiles(level as u32) { level as u8 + 1 } else { 0 };
                assert!(all(bytes, want), "{what}: level {level} reads {bytes:?}, wanted {want}");
            }
        };
        // No room: nothing is given, the held levels are said to wait,
        // nothing is shown, every level reads zeros.
        let (changed, waiting) = tiled.uploaded_on(&rig.queue, &rig.device, &texture, from_level(3), false);
        rig.check("an upload without room");
        assert!(!changed && waiting, "without room: changed {changed}, waiting {waiting}");
        assert_eq!(tiled.given_bytes(), 0, "without room no tile is given");
        assert_eq!(tiled.first_shown(), None);
        read_as_given(rig, "without room");
        // Asked again with room: the same levels get theirs.
        let (changed, waiting) = tiled.uploaded_on(&rig.queue, &rig.device, &texture, from_level(3), true);
        rig.check("the upload again, with room");
        assert!(changed && !waiting, "with room: changed {changed}, waiting {waiting}");
        assert!(tiled.has_tiles(3) && !tiled.has_tiles(2));
        assert_eq!(tiled.first_shown(), Some(3));
        read_as_given(rig, "with room");
        // More levels held and no room again: the ones that have tiles
        // are brought up to date, the new ones wait, the view stays.
        let before = tiled.given_bytes();
        let (changed, waiting) = tiled.uploaded_on(&rig.queue, &rig.device, &texture, from_level(1), false);
        rig.check("more levels held, without room");
        assert!(!changed && waiting, "more levels without room: changed {changed}, waiting {waiting}");
        assert_eq!(tiled.given_bytes(), before);
        assert_eq!(tiled.first_shown(), Some(3));
        read_as_given(rig, "more levels without room");
        // The card's own write is not kept waiting, and brings only its
        // own level: level 1 still waits although it is held.
        assert_eq!(tiled.claim(1 << 0), 1 << 0);
        let changed = tiled.card_wrote_on(&rig.queue, &rig.device, &texture, 1 << 0);
        rig.check("the card's own write, without room");
        assert!(changed && tiled.has_tiles(0) && !tiled.has_tiles(1) && !tiled.has_tiles(2));
        assert_eq!(tiled.first_shown(), Some(0));
        assert_eq!(tiled.claim(1 << 0), 0, "a level with tiles is not claimed again");
        // With room everything held gets its tiles.
        let (_, waiting) = tiled.uploaded_on(&rig.queue, &rig.device, &texture, from_level(1), true);
        rig.check("the last upload, with room");
        assert!(!waiting && tiled.whole());
        read_as_given(rig, "everything given");
    }

    fn a_claim_given_up_is_made_again(rig: &mut Rig) {
        rig.step = "step 7, a claim whose zeros never landed is given up";
        let desc = Rig::desc(DXGI_FORMAT_BC7_UNORM, SIDE, LEVELS, true);
        let (_texture, tiled) = rig.reserved(&desc);
        let level = tiled.with_level(2);
        assert_eq!(tiled.claim(level), level, "the level is new");
        assert_eq!(tiled.claim(level), 0, "claimed once");
        // The list that claimed it was reset without being submitted.
        tiled.unclaim(level);
        assert_eq!(tiled.claim(level), level, "claimed again after it was given up");
        // The small levels the card packs together are claimed together.
        let small = tiled.with_level(u32::from(LEVELS) - 1);
        assert!(!rig.card || small.count_ones() > 1, "on the card a 1024 texture has several levels in one tile");
        assert_eq!(tiled.claim(1 << (u32::from(LEVELS) - 1)), 1 << (u32::from(LEVELS) - 1));
        tiled.unclaim(small);
        assert_eq!(tiled.claim(small), small);
    }

    /// On the software adapter unless `VICTORY_TILES_TEST_CARD=1`.
    #[test]
    #[ignore = "on the card: run it by name with --ignored --nocapture"]
    fn levels_on_demand_on_the_card() {
        let Some(mut rig) = Rig::new() else {
            eprintln!("no adapter with tiled resources of tier 2, or no debug layer for a run on the card; skipped");
            return;
        };
        rig.check("the device made");
        levels_arrive(&mut rig, DXGI_FORMAT_BC7_UNORM);
        levels_arrive(&mut rig, DXGI_FORMAT_BC3_UNORM);
        a_card_copy_lands_after_the_give(&mut rig);
        a_reused_tile_reads_as_written(&mut rig);
        a_level_on_several_ranges(&mut rig);
        a_full_card_keeps_new_levels_waiting(&mut rig);
        a_claim_given_up_is_made_again(&mut rig);
        if the_view_starts_at_the_first_level_with_tiles(&mut rig).is_none() {
            eprintln!("the view test's shader or objects could not be made; that part was skipped");
        }
        rig.step = "the end";
        rig.check("every step done");
        eprintln!(
            "all steps passed {}",
            if rig.card { "ON THE CARD" } else { "on the software adapter; VICTORY_TILES_TEST_CARD=1 is the run on the card" }
        );
        let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
        eprintln!(
            "{} calls of UpdateTileMappings took {} microseconds in all ({} a call); the pool's heaps {} MB, {} given back",
            s[6],
            s[7],
            s[7] / s[6].max(1),
            s[3] >> 20,
            s[8]
        );
    }

    #[test]
    fn floor_saturates_instead_of_wrapping() {
        assert_eq!(parse_floor(None), 1 << 20);
        assert_eq!(parse_floor(Some("0")), 64 << 10);
        assert_eq!(parse_floor(Some("2048")), 2048 << 10);
        assert_eq!(parse_floor(Some(&(1u64 << 54).to_string())), u64::MAX);
        assert_eq!(parse_floor(Some(&u64::MAX.to_string())), u64::MAX);
    }

    fn ownership_fixture() -> Tiled {
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(TILE, Ordering::Relaxed);
        Tiled {
            native: 0, native_attached: AtomicBool::new(false),
            standard: vec![1], standard_widths: vec![1], packed: 0, levels: 1, layers: 1, full: TILE,
            given: Mutex::new(Given { levels: vec![false], packed: false, leases: Vec::new(), failed: false,
                initialized: MipInitialization::default(), upload_fence: None, initial_after: None, copy_completions: CopyCompletionLedger::default(), snapshot: None, private_levels: None, gpu_written: false,
                pins: MipPins::default(), pending_pins: MipPins::default(), private_readers: 0, refreshing: 0, restoring: false,
                restore_selected_union: None, restore_quarantined: false, background_restore: None, initial_receipt: None, reservation: MappingSlot::default() }),
            shown: AtomicU32::new(u32::MAX), held: AtomicU32::new(0),
            card: AtomicU32::new(0), claimed: AtomicU32::new(0),
        }
    }

    #[test]
    fn cpu_b182_copy_claim_drop_returns_exact_unissued_capacity() {
        let owner = Arc::new(ownership_fixture());
        // This fixture has no native resource or queue. The existing
        // refresh counter represents a preparation, not native issue.
        owner.given.lock().unwrap().refreshing = 1;
        let first = owner.reserve_copy_completion().unwrap();
        let second = owner.reserve_copy_completion().unwrap();
        assert!(first.matches(&owner));
        {
            let mut given = owner.given.lock().unwrap();
            assert_eq!(given.copy_completions.reserved, 2);
            assert!(!given.retire_copy_completions());
        }
        drop(first);
        assert_eq!(owner.given.lock().unwrap().copy_completions.reserved, 1);
        drop(second);
        let mut given = owner.given.lock().unwrap();
        assert_eq!(given.copy_completions.reserved, 0);
        assert!(given.retire_copy_completions());
        given.refreshing = 0;
    }

    #[test]
    fn cpu_b167_private_reader_pins_are_transactional_and_keep_recorded_lease() {
        let owner = ownership_fixture();
        let mut given = owner.given.lock().unwrap();
        assert!(given.pins.acquire(0b0010, 0b0010));
        assert!(given.acquire_private_reader(0b1110));
        assert!(given.acquire_private_reader(0b1110));
        assert_eq!(given.private_readers, 2);
        assert_eq!(given.pins.mask(), 0b1110);
        given.release_private_reader(0b1110);
        assert_eq!(given.private_readers, 1);
        assert_eq!(given.pins.mask(), 0b1110);
        given.release_private_reader(0b1110);
        assert_eq!(given.private_readers, 0);
        assert_eq!(given.pins.mask(), 0b0010);
        assert!(!given.acquire_private_reader(0));
        assert_eq!(given.private_readers, 0);
        given.pins.0[2] = u32::MAX;
        assert!(!given.acquire_private_reader(0b1110));
        assert_eq!(given.private_readers, 0);
        assert_eq!(given.pins.0[1], 1);
        assert_eq!(given.pins.0[2], u32::MAX);
        assert_eq!(given.pins.0[3], 0);
    }

    #[test]
    fn cpu_b83_restore_exclusion_releases_only_its_own_claim() {
        let owner = Arc::new(ownership_fixture());
        // This synthetic owner has no native proof, so the production
        // entry point must not create a restoration flight.
        assert!(owner.begin_restore(1).is_none());
        // Exercise exclusion/drop without manufacturing a GPU fence.
        {
            let mut given = owner.given.lock().unwrap();
            given.restoring = true;
            given.refreshing = 1;
        }
        let permit = RestorePermit { owner: owner.clone(), before: 1, coverage: 3,
            extra_bytes: TILE, prior_digest: crate::texture::digest(b"prior"), prior_digest_coherent: true, prior_levels: None, mapped: false, receipt: None, submission: false, required: false };
        assert!(owner.begin_refresh(1).is_none());
        assert!(owner.begin_restore(1).is_none());
        assert!(owner.pin_sampleable(1).is_none());
        assert_eq!(owner.completed_sampleable_mask(), 0);
        drop(permit);
        assert!(!owner.given.lock().unwrap().restoring);
        assert_eq!(owner.given.lock().unwrap().refreshing, 0);
        assert!(owner.begin_refresh(1).is_some());
    }

    #[test]
    fn cpu_b99_failed_issued_restore_keeps_ownership_and_refuses_new_consumers() {
        let owner = Arc::new(ownership_fixture());
        {
            let mut given = owner.given.lock().unwrap();
            given.restoring = true;
            given.refreshing = 1;
            assert!(given.pins.acquire(1, 1));
            assert!(given.pending_pins.acquire(1, 1));
        }
        let mut permit = RestorePermit { owner: owner.clone(), before: 1, coverage: 1,
            extra_bytes: 0, prior_digest: crate::texture::digest(b"prior"),
            prior_digest_coherent: true, prior_levels: None, mapped: false, receipt: None, submission: true, required: true };
        // Preissue refusal can use the ordinary DIRECT preparation.
        permit.quarantine_transfer(true);
        assert!(!owner.restore_uncertain());
        // Model an issued mapping/transfer without constructing a device.
        permit.mapped = true;
        permit.quarantine_transfer(true);
        assert!(owner.restore_uncertain());
        assert!(!owner.permits_ordinary_recovery());
        assert!(owner.pin_sampleable(1).is_none());
        assert!(owner.pin_pending(1).is_none());
        {
            let given = owner.given.lock().unwrap();
            assert!(given.restoring);
            assert_eq!(given.refreshing, 1);
            assert_eq!(given.pins.mask(), 1);
            assert_eq!(given.pending_pins.mask(), 1);
            assert!(given.snapshot.is_none());
        }
        drop(permit);
        assert!(owner.restore_uncertain());
        assert!(!owner.permits_ordinary_recovery());
        assert!(owner.begin_refresh(1).is_none());
        let mut given = owner.given.lock().unwrap();
        assert!(!given.restoring);
        assert_eq!(given.refreshing, 0);
        given.pins.release(1);
        given.pending_pins.release(1);
    }

    #[test]
    fn cpu_b122_quarantined_restore_blocks_fallback_until_permit_retires() {
        let owner = Arc::new(ownership_fixture());
        assert!(owner.permits_ordinary_recovery());
        {
            let mut given = owner.given.lock().unwrap();
            given.restoring = true;
            given.refreshing = 1;
        }
        let permit = RestorePermit { owner: owner.clone(), before: 1, coverage: 1,
            extra_bytes: 0, prior_digest: crate::texture::digest(b"prior"), prior_digest_coherent: true, prior_levels: None,
            mapped: true, receipt: None, submission: true, required: true };
        assert!(!owner.restore_uncertain());
        assert!(!owner.permits_ordinary_recovery());
        permit.quarantine_transfer(false);
        assert!(owner.restore_uncertain());
        assert!(!owner.permits_ordinary_recovery());
        assert!(owner.begin_refresh(1).is_none());
        // The flight retains the permit while pending. This models its
        // release after the quarantine collector saw exact completion.
        drop(permit);
        assert!(!owner.restore_uncertain());
        assert!(owner.permits_ordinary_recovery());
        assert_eq!(owner.completed_sampleable_mask(), 0);
    }

    #[test]
    fn cpu_b125_mismatched_restore_mapping_invalidates_previous_contents() {
        let owner = ownership_fixture();
        {
            let mut given = owner.given.lock().unwrap();
            given.initialized.note(1, 1);
            let refused = observe_restore_mapping(&mut given, 1, false, RequiredMapping::Refused);
            assert!(matches!(refused, RequiredMapping::Refused));
            assert_eq!(given.initialized.ordered(), 1);
            let mismatch = observe_restore_mapping(&mut given, 1, false,
                RequiredMapping::Ready { mapped: 1, changed: true });
            assert!(matches!(mismatch, RequiredMapping::Uncertain));
            assert_eq!(given.initialized.ordered(), 0);
        }
        assert!(owner.restore_uncertain());
        assert!(!owner.permits_ordinary_recovery());
        let uncertain = ownership_fixture();
        {
            let mut given = uncertain.given.lock().unwrap();
            given.initialized.note(1, 1);
            assert!(matches!(observe_restore_mapping(&mut given, 1, true,
                RequiredMapping::Uncertain), RequiredMapping::Uncertain));
            assert_eq!(given.initialized.ordered(), 0);
            assert!(given.failed);
        }
        assert!(uncertain.restore_uncertain());
        assert!(!uncertain.permits_ordinary_recovery());
    }

    #[test]
    fn cpu_b85_refresh_skips_unchanged_source_but_restoration_still_copies() {
        let owner = Arc::new(ownership_fixture());
        {
            let mut given = owner.given.lock().unwrap();
            given.restoring = true;
            given.refreshing = 1;
        }
        let prior_digest = crate::texture::digest(b"prior");
        let mut permit = RestorePermit { owner: owner.clone(), before: 1, coverage: 1,
            extra_bytes: 0, prior_digest, prior_digest_coherent: true, prior_levels: None, mapped: false, receipt: None, submission: false, required: false };
        assert!(!permit.changes_mapping());
        assert!(!permit.needs_copy(prior_digest));
        assert!(permit.needs_copy(crate::texture::digest(b"changed")));
        permit.coverage = 3;
        assert!(permit.changes_mapping());
        assert!(permit.needs_copy(prior_digest));
    }

    #[test]
    fn cpu_b86_refresh_copies_only_changed_resident_mips_without_remapping() {
        let owner = Arc::new(ownership_fixture());
        {
            let mut given = owner.given.lock().unwrap();
            given.restoring = true;
            given.refreshing = 1;
        }
        let old = crate::texture::digest(b"old");
        let new = crate::texture::digest(b"new");
        let mut permit = RestorePermit { owner: owner.clone(), before: 0b1110, coverage: 0b1110,
            extra_bytes: 0, prior_digest: old, prior_digest_coherent: true, prior_levels: Some(Box::new([old;16])), mapped: false, receipt: None, submission: false, required: false };
        let mut levels = [old;16];
        levels[0] = new;
        assert_eq!(permit.copy_mask(new, Some(&levels)), 0);
        levels[2] = new;
        assert_eq!(permit.copy_mask(new, Some(&levels)), 0b0100);
        assert_eq!(permit.copy_mask(new, None), 0b1110);
        assert_eq!(permit.copy_mask(old, Some(&levels)), 0);
        permit.coverage = 0b1111;
        assert_eq!(permit.copy_mask(new, Some(&levels)), 0b1111);
        assert_eq!(permit.copy_mask(old, Some(&levels)), 0b1111);
    }

    #[test]
    fn cpu_b159_selected_restore_preserves_historical_digest_not_full_reuse() {
        let mut fixture = ownership_fixture();
        fixture.levels = 5;
        let owner = Arc::new(fixture);
        {
            let mut given = owner.given.lock().unwrap();
            given.restoring = true;
            given.refreshing = 1;
        }
        let digest = crate::texture::digest(b"real full capture");
        let old = crate::texture::digest(b"old level");
        let changed = crate::texture::digest(b"new level");
        let mut permit = RestorePermit { owner: owner.clone(), before: 0b11100, coverage: 0b11100,
            extra_bytes: 0, prior_digest: digest, prior_digest_coherent: true,
            prior_levels: Some(Box::new([old; 16])), mapped: false, receipt: None, submission: false, required: false };
        let coverage = permit.coverage;
        let mut levels = [crate::texture::digest(&[]); 16];
        levels[2] = old;
        // These siblings share a packed source block.
        levels[3] = changed;
        levels[4] = changed;
        let selected = || RestoreSourceProof::Selected { coverage, levels: Box::new(levels) };
        assert_eq!(selected().full_digest(), None);
        assert_eq!(permit.copy_mask_for(&selected()), Some(0b11000));
        assert_eq!(permit.copy_mask_for(&RestoreSourceProof::Selected {
            coverage: 0b01100, levels: Box::new(levels)
        }), None);
        let (historical, coherent, merged) = permit.completed_lineage(selected()).unwrap();
        let merged = merged.unwrap();
        assert_eq!(historical, digest);
        assert!(!coherent);
        assert_eq!(&merged[..5], &[old, old, old, changed, changed]);
        let snapshot = ResidentSnapshot { held: coverage, source_held: 0b11111,
            mapped: coverage, digest: historical, digest_coherent: coherent, after: 1, reusable: true };
        assert_eq!(snapshot.sampleable(coverage, coverage, 1, false), coverage);
        assert!(!snapshot.matches_digest(digest));
        assert!(!snapshot.reusable(coverage, coverage, digest, coverage, 1, false));
        assert_eq!(snapshot.source_sampleable(0b11111, digest, coverage, coverage, 1, false), 0);
        assert_eq!(snapshot.replacement_digest(coverage, coverage, 1, 0b11111), None);
        assert_eq!(recoverable_source_groups(coverage, snapshot.matches_digest(digest),
            Some(&merged), Some(&[old; 16])), 0b00100);
        // Even after retiring changed siblings, whole digest proof
        // remains historical-only until a real full capture.
        assert!(!snapshot.retire(0b11000).unwrap().matches_digest(digest));
        permit.prior_digest_coherent = coherent;
        permit.prior_levels = Some(merged);
        assert_eq!(permit.copy_mask_for(&selected()), Some(0));
        // A full capture of the original content must restore changed
        // mips instead of skipping because its digest equals history.
        let full = || RestoreSourceProof::Full { digest, levels: Some(Box::new([old; 16])) };
        assert_eq!(permit.copy_mask_for(&full()), Some(0b11000));
        assert_eq!(permit.copy_mask(digest, None), coverage);
        assert!(!permit.completed_lineage(selected()).unwrap().1);
        assert!(permit.completed_lineage(full()).unwrap().1);
        permit.before = 0b11000;
        assert_eq!(permit.copy_mask_for(&selected()), Some(coverage));
        permit.prior_levels = None;
        assert_eq!(permit.copy_mask_for(&selected()), None);
    }

    #[test]
    fn cpu_b89_only_settled_submission_can_refresh_pinned_resident_groups() {
        assert!(restore_pins_allowed(false, 0b1110, 0b1110, 0));
        assert!(!restore_pins_allowed(false, 0b1110, 0b1110, 0b0100));
        assert!(restore_pins_allowed(true, 0b1110, 0b1110, 0b0110));
        assert!(!restore_pins_allowed(true, 0b1110, 0b1110, 0b0001));
        assert!(restore_pins_allowed(true, 0b1110, 0b1111, 0b0100));
        assert!(!restore_pins_allowed(true, 0b1110, 0b1010, 0b0100));
        let owner = Arc::new(ownership_fixture());
        let mut given = owner.given.lock().unwrap();
        given.restoring = true;
        given.refreshing = 1;
        assert!(given.pins.acquire(0b0010, 0b1110));
        drop(given);
        let permit = RestorePermit { owner: owner.clone(), before: 0b1110, coverage: 0b1110,
            extra_bytes: 0, prior_digest: crate::texture::digest(b"old"), prior_digest_coherent: true, prior_levels: None,
            mapped: false, receipt: None, submission: true, required: true };
        assert!(permit.pins_allowed(0b0010, 0b0001));
        assert!(owner.pin_sampleable(0b0100).is_none());
        assert!(owner.begin_restore(0b0001).is_none());
        drop(permit);
        let mut given = owner.given.lock().unwrap();
        assert_eq!(given.pins.mask(), 0b0010);
        assert!(!given.restoring);
        given.pins.release(0b0010);
    }

    #[test]
    fn cpu_b90_pending_demand_does_not_fabricate_sampleable_coverage() {
        let owner = Arc::new(ownership_fixture());
        assert!(owner.pin_pending(1).is_none());
        {
            let mut given = owner.given.lock().unwrap();
            assert!(given.pending_pins.acquire(1, 3));
            assert_eq!(given.pins.mask(), 0);
            assert_eq!(given.pending_pins.mask(), 1);
        }
        let pending = DemandPin { owner: owner.clone(), mask: 1 };
        assert_eq!(pending.mask(), 1);
        assert!(pending.belongs_to(&owner));
        assert_eq!(owner.completed_sampleable_mask(), 0);
        assert!(owner.pin_sampleable(1).is_none());
        assert!(owner.begin_refresh(1).is_none());
        assert!(owner.begin_required_restore(1).is_none());
        drop(pending);
        assert_eq!(owner.given.lock().unwrap().pending_pins.mask(), 0);
        assert!(owner.begin_refresh(1).is_some());

        // Simulate a real admitted restore's exclusion, after mapping
        // has invalidated its prior snapshot. No device or fence is
        // created here. A new demand may retain it, never sample it.
        owner.native_attached.store(true, Ordering::Release);
        owner.held.store(1, Ordering::Relaxed);
        {
            let mut given = owner.given.lock().unwrap();
            given.restoring = true;
            given.refreshing = 1;
        }
        let mut permit = RestorePermit { owner: owner.clone(), before: 1, coverage: 1,
            extra_bytes: 0, prior_digest: crate::texture::digest(b"prior"),
            prior_digest_coherent: true, prior_levels: None, mapped: true, receipt: None, submission: false, required: false };
        let demand = owner.pin_pending(1).expect("existing restore accepts null demand");
        assert_eq!(demand.source_scope(), Some(PendingSourceScope::Whole));
        assert!(owner.restore_in_progress());
        assert!(permit.pins_allowed(0, demand.mask()));
        assert!(!permit.pins_allowed(1, demand.mask()));
        assert!(!owner.submission_demand_held(1));
        assert!(owner.pin_sampleable(1).is_none());
        assert!(!owner.permits_ordinary_recovery());
        assert!(owner.pin_pending(2).is_none());
        permit.quarantine_transfer(false);
        assert!(owner.restore_uncertain());
        assert_eq!(demand.source_scope(), None);
        assert!(owner.pin_pending(1).is_none());
        // Model retirement after an exact completion. This is not a
        // sampleability proof: the separate snapshot check still fails.
        permit.mapped = false;
        drop(permit);
        assert!(!owner.restore_in_progress());
        assert_eq!(demand.source_scope(), None);
        assert!(owner.submission_demand_held(1));
        assert!(owner.pin_sampleable(1).is_none());
        assert!(owner.begin_required_restore(1).is_none());
        drop(demand);
        assert!(!owner.submission_demand_held(1));
    }

    #[test]
    fn cpu_b206_inflight_partial_restore_retains_pending_source_union() {
        use PendingSourceScope::*;
        let mut fixture = ownership_fixture();
        fixture.standard = vec![12, 4, 1];
        fixture.standard_widths = vec![4, 2, 1];
        fixture.packed = 2;
        fixture.levels = 6;
        fixture.layers = 4;
        fixture.given.get_mut().unwrap().levels = vec![false; 3];
        let owner = Arc::new(fixture);
        let all = owner.every_level();
        owner.native_attached.store(true, Ordering::Release);
        owner.held.store(all, Ordering::Relaxed);
        let old = crate::texture::digest(b"prior");
        let before = 0b111000;
        let coverage = 0b111010;
        let make_permit = |retained: bool| RestorePermit {
            owner: owner.clone(), before, coverage, extra_bytes: 16 * TILE,
            prior_digest: old, prior_digest_coherent: true,
            prior_levels: retained.then(|| Box::new([old; 16])),
            mapped: true, receipt: None, submission: false, required: false,
        };
        // Model the active permit after mapping has invalidated the old
        // initialized proof. No synthetic GPU completion is created.
        owner.given.lock().unwrap().start_restore(coverage, all, true);
        let permit = make_permit(true);
        let demand = owner.pin_pending(0b000100).unwrap();
        assert_eq!(demand.source_scope(), Some(Selected(0b111110)));
        let covered = owner.pin_pending(0b010000).unwrap();
        assert_eq!(covered.source_scope(), Some(Selected(coverage)));
        let full = owner.pin_pending(0b000101).unwrap();
        assert_eq!(full.source_scope(), Some(Whole));
        assert!(!Selected(coverage).covers(demand.source_scope().unwrap()));
        assert_eq!(owner.completed_sampleable_mask(), 0);
        assert!(owner.pin_sampleable(0b010000).is_none());
        assert!(!owner.submission_demand_held(demand.mask()));

        // Uncertain mapping/transfer must refuse even a null demand.
        permit.quarantine_transfer(false);
        assert_eq!(demand.source_scope(), None);
        assert!(owner.pin_pending(1).is_none());
        drop(permit);
        assert_eq!(owner.given.lock().unwrap().restore_selected_union, None);
        assert_eq!(demand.source_scope(), None);

        // Without retained per-level lineage the active permit still
        // demands a whole-source preflight, not an invented selected proof.
        owner.given.lock().unwrap().start_restore(coverage, all, false);
        let legacy = make_permit(false);
        assert_eq!(demand.source_scope(), Some(Whole));
        drop(legacy);
        assert_eq!(demand.source_scope(), None);
    }

    #[test]
    fn cpu_b90_settled_expansion_preserves_every_previous_mapped_group() {
        assert!(restore_pins_allowed(true, 0b111000, 0b111010, 0b100000));
        assert!(!restore_pins_allowed(false, 0b111000, 0b111010, 0b100000));
        assert!(!restore_pins_allowed(true, 0b111000, 0b110010, 0b100000));
        assert!(!restore_pins_allowed(true, 0b111000, 0b110010, 0));
        assert!(!restore_pins_allowed(true, 0b111000, 0b111010, 0b000010));
        assert_eq!(refresh_or_restore_plan(&[12, 4, 1], 2, 6, 4, 0b111000, 2),
            Some((0b111010, 16*TILE)));
    }

    #[test]
    fn cpu_reserved_copy21_mapping_refusal_distinguishes_empty_from_uncertain() {
        let tiled = ownership_fixture();
        assert_eq!(tiled.mapped_mask_checked(), Some(0));
        {
            let mut given = tiled.given.lock().unwrap();
            given.levels[0] = true;
        }
        assert_eq!(tiled.mapped_mask_checked(), Some(1));
        {
            let mut given = tiled.given.lock().unwrap();
            given.failed = true;
        }
        assert_eq!(tiled.mapped_mask_checked(), None);
        assert_eq!(tiled.mapped_mask(), 0);
    }

    #[test]
    fn cpu_b73_active21_pressure_credit_respects_budget_and_cap() {
        let gib = 1u64 << 30;
        assert_eq!(active_eviction_budget(None, 0, false, None, 0), 0);
        assert_eq!(active_eviction_budget(Some([0, 9*gib, 0, 0]), 0, false, None, 0), 0);
        assert_eq!(active_eviction_budget(None, 0, true, None, 0), ACTIVE_EVICT_LIMIT);
        assert_eq!(active_eviction_budget(None, 0, false, Some(4*TILE), 5*TILE), TILE);
        assert_eq!(active_eviction_budget(None, 0, false, Some(4*TILE), 4*TILE), 0);
        let line = crate::resource::room_line(8*gib);
        assert_eq!(active_eviction_budget(Some([8*gib, line - TILE, 0, 0]), 0, false, None, 0), 0);
        assert_eq!(active_eviction_budget(Some([8*gib, line - TILE, 0, 0]), 2*TILE, false, None, 0), TILE);
        assert_eq!(active_eviction_budget(Some([8*gib, u64::MAX, 0, 0]), u64::MAX, true, Some(0), u64::MAX), ACTIVE_EVICT_LIMIT);
    }

    #[test]
    fn cpu_b73_active21_groups_respect_pins_arrays_packed_and_recovery() {
        let all = 0b11111;
        // Two array slices. Mips 3 and 4 are one packed tail;
        // neither half of it can be selected independently.
        let select = |recoverable, protected, budget| active_groups(&[4, 2, 1], 1, 5, 2,
            all, all, all, recoverable, protected, budget);
        assert_eq!(select(all, 0, 14*TILE), [(0, 1), (1, 2), (2, 4)]);
        assert_eq!(select(all, 0b00010, 14*TILE), [(0, 1), (2, 4)]);
        assert_eq!(select(0b00110, 0, 14*TILE), [(1, 2), (2, 4)]);
        assert_eq!(select(all, 0, 7*TILE), [(1, 2), (2, 4)]);
        assert!(select(all, 0, TILE).is_empty());
        assert!(select(0b01000, 0, 100*TILE).is_empty());
        assert!(active_groups(&[4, 2, 1], 1, 5, 2,
            all, all, 0b11110, all, 0, 100*TILE).is_empty());
        assert!(active_groups(&[4, 2, 1], 1, 5, 2,
            all, all, all, all, 1 << 6, 100*TILE).is_empty());
        // A physically present but zero-filled packed sibling is not
        // source-backed proof and cannot be reclaimed as recoverable data.
        assert!(active_groups(&[4, 2, 1], 1, 5, 2,
            all, 0b01000, all, all, 0, 100*TILE).is_empty());
    }

    #[test]
    fn cpu_b73_active21_retirement_preserves_other_exact_leases() {
        let mut pool = TilePool::new();
        pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(0, 16)]) }));
        let first = pool.take_runs(0, 4).unwrap();
        let second = pool.take_runs(0, 4).unwrap();
        let keep = pool.take_runs(0, 2).unwrap();
        let leases = vec![(0, first.clone()), (0, second.clone()), (1, keep.clone())];
        assert_eq!(retirement_tiles(&leases, &[(0, 1)], |_| 8), Some(8));
        assert_eq!(retirement_tiles(&leases, &[(0, 1)], |_| 4), None);
        assert_eq!(retirement_tiles(&[(0, first.clone()), (0, first.clone())], &[(0, 1)], |_| 8), None);
        assert_eq!(retirement_tiles(&leases, &[(0, 1), (0, 1)], |_| 8), None);
        // Model exact unmap fence retirement: no reclaim while its value
        // is incomplete, or if the device reports removal.
        assert!(!mapping_landed(8, 9));
        assert!(!mapping_landed(u64::MAX, 9));
        assert!(mapping_landed(9, 9));
        assert_eq!(pool.reserved_bytes(), 10*TILE);
        assert_eq!(pool.return_lease(first, 0, 0).0, 4*TILE);
        assert_eq!(pool.return_lease(second, 0, 0).0, 4*TILE);
        assert_eq!(pool.reserved_bytes(), 2*TILE);
        assert_eq!(pool.live.get(&keep.id), Some(&keep));
    }

    #[test]
    fn cpu_b91_full_pool_self_exchange_waits_for_retirement_and_new_upload() {
        use std::cell::RefCell;
        let pool = RefCell::new(TilePool::new());
        pool.borrow_mut().heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(0, 6)]) }));
        let old = pool.borrow_mut().take_runs(0, 4).unwrap();
        let keep = pool.borrow_mut().take_runs(0, 1).unwrap();
        let tail = pool.borrow_mut().take_runs(0, 1).unwrap();
        let standard = [4, 4, 1];
        let before = 0b11101;
        let requested = 0b00010;
        let protected = requested | 0b00100;
        let all = 0b11111;
        let cap = 6*TILE;
        let attempt = |mapped, outcome| {
            let (coverage, _) = refresh_or_restore_plan(&standard, 1, 5, 1, mapped, requested).unwrap();
            let groups = required_groups(&standard, 1, 5, mapped, coverage, 0, true).unwrap();
            required_transaction_report(&groups, |group| {
                let mut p = pool.borrow_mut();
                if !within_texture_cap(Some(cap), 0, p.reserved_bytes(), group.tiles) { return None; }
                Some(vec![vec![p.take_runs(0, group.tiles)?]])
            }, |lease| { pool.borrow_mut().return_lease(lease, 0, 0); }, |_| outcome)
        };
        assert!(matches!(attempt(before, MappingResult::Queued), Err(ReservationRefusal::Allocation)));
        let groups = active_groups(&standard, 1, 5, 1, before, before, before,
            before, protected, 4*TILE);
        assert_eq!(groups, [(0, 1)]);
        assert!(active_groups(&standard, 1, 5, 1, before, before, before,
            before, protected | 1, 4*TILE).is_empty());
        let digest = crate::texture::digest(b"complete source");
        let snapshot = ResidentSnapshot { held: before, source_held: all, mapped: before,
            digest, digest_coherent: true, after: 7, reusable: false };
        let reduced = snapshot.retire(1).unwrap();
        let mapped = before & !1;
        // Model the exact unmap flight. No early pool credit, even though
        // the logical coverage already excludes the retired group.
        assert_eq!(pool.borrow_mut().return_lease(old, 9, 8), (0, 0));
        assert!(matches!(attempt(mapped, MappingResult::Queued), Err(ReservationRefusal::Allocation)));
        assert!(!mapping_landed(8, 9));
        assert!(!mapping_landed(u64::MAX, 9));
        assert_eq!(pool.borrow_mut().reclaim(8), (0, 0));
        assert!(mapping_landed(9, 9));
        assert_eq!(pool.borrow_mut().reclaim(9).0, 4*TILE);
        // A queue preflight refusal is distinct from allocation refusal;
        // it rolls back without consuming the reclaimed capacity.
        assert!(matches!(attempt(mapped, MappingResult::NotSubmitted), Err(ReservationRefusal::Queue)));
        let (status, leases) = attempt(mapped, MappingResult::Queued).unwrap();
        assert_eq!(status, MappingResult::Queued);
        assert_eq!(leases[0].0.mask, requested);
        assert_eq!(pool.borrow().reserved_bytes(), cap);
        assert_eq!(pool.borrow().live.get(&keep.id), Some(&keep));
        assert_eq!(pool.borrow().live.get(&tail.id), Some(&tail));
        assert_eq!(reduced.sampleable(mapped, mapped, 9, false), mapped);
        let restored_mask = mapped | requested;
        let restored = ResidentSnapshot { held: restored_mask, mapped: restored_mask, after: 11, ..reduced };
        // Mapping is not initialization. After alias activation the
        // entire mapped union receives a new upload proof.
        assert_eq!(restored.sampleable(restored_mask, mapped, 10, false), 0);
        assert_eq!(restored.sampleable(restored_mask, restored_mask, 11, false), restored_mask);
        assert_eq!(restored_mask & 1, 0);
        assert!(pool.borrow().ledger_matches());
    }

    #[test]
    fn cpu_b91_exact_native_retirement_credit_rejects_unrelated_progress() {
        let mut target = ownership_fixture();
        // An exact receipt always identifies a non-null native owner.
        // This synthetic identity is never dereferenced or submitted.
        target.native = 1;
        let receipt = RetirementReceipt::try_new(target.native, TILE).unwrap();
        let earlier = RetirementReceipt::try_new(target.native, 4*TILE).unwrap();
        earlier.finish(4*TILE);
        assert_eq!(target.reclaim_required_self(&receipt, std::time::Duration::ZERO),
            RequiredPressureRelief::Refused);
        receipt.finish(TILE);
        assert_eq!(target.reclaim_required_self(&receipt, std::time::Duration::ZERO),
            RequiredPressureRelief::Reclaimed);
        target.given.lock().unwrap().failed = true;
        assert_eq!(target.reclaim_required_self(&receipt, std::time::Duration::ZERO),
            RequiredPressureRelief::Uncertain);
    }

    #[test]
    fn cpu_b93_receipt_batch_requires_all_exact_completed_returns_and_sticky_failure() {
        use RequiredPressureRelief::*;
        let a = RetirementReceipt::try_new(1, 2*TILE).unwrap();
        let b = RetirementReceipt::try_new(2, TILE).unwrap();
        let receipts = [a.clone(), b.clone()];
        assert_eq!(receipt_batch_status(&[]), Refused);
        assert_eq!(receipt_batch_status(&receipts), Refused);
        a.finish(2*TILE);
        assert_eq!(receipt_batch_status(&receipts), Refused);
        b.finish(TILE);
        assert_eq!(receipt_batch_status(&receipts), Reclaimed);
        let partial = RetirementReceipt::try_new(1, 2*TILE).unwrap();
        partial.finish(TILE);
        partial.finish(2*TILE);
        assert_eq!(receipt_batch_status(&[a, partial]), Uncertain);
        let failed = RetirementReceipt::try_new(2, TILE).unwrap();
        failed.fail();
        failed.finish(TILE);
        assert_eq!(receipt_batch_status(&[b, failed]), Uncertain);
    }

    #[test]
    fn cpu_b130_fixed_receipt_prefix_never_ignores_missing_or_pending_owner() {
        use RequiredPressureRelief::*;
        let a = RetirementReceipt::try_new(1, TILE).unwrap();
        let b = RetirementReceipt::try_new(2, 2*TILE).unwrap();
        let mut slots = [Some(a.clone()), Some(b.clone()), None, None];
        assert_eq!(receipt_slots_status(&slots[..0]), Refused);
        assert_eq!(receipt_slots_status(&slots[..2]), Refused);
        a.finish(TILE);
        assert_eq!(receipt_slots_status(&slots[..2]), Refused);
        b.finish(2*TILE);
        assert_eq!(receipt_slots_status(&slots[..2]), Reclaimed);
        assert_eq!(receipt_slots_status(&slots), Uncertain);
        slots[0] = None;
        assert_eq!(receipt_slots_status(&slots[..2]), Uncertain);
        let failed = RetirementReceipt::try_new(3, TILE).unwrap();
        failed.fail();
        slots[0] = Some(failed);
        assert_eq!(receipt_slots_status(&slots[..2]), Uncertain);
    }

    #[test]
    fn cpu_b73_active21_eviction_retains_survivor_proof_and_forces_new_upload() {
        let digest = crate::texture::digest(b"authored full source");
        let proof = ResidentSnapshot { held: 0b111, source_held: 0b111, mapped: 0b111, digest, digest_coherent: true, after: 9, reusable: true };
        let mut initialized = MipInitialization::default();
        assert!(initialized.note(0b111, 9));
        assert_eq!(proof.sampleable(0b111, initialized.completed(8), 8, false), 0);
        assert_eq!(proof.sampleable(0b111, initialized.completed(9), 9, false), 0b111);
        let reduced = proof.retire(1).unwrap();
        initialized.clear(1);
        assert_eq!(reduced.sampleable(0b110, initialized.completed(9), 9, false), 0b110);
        assert!(!reduced.reusable(0b110, 0b110, digest, initialized.completed(9), 9, false));
        assert!(!reduced.reusable(0b111, 0b111, digest, initialized.completed(9), 9, false));
        assert_eq!(reduced.sampleable(0b111, initialized.completed(9), 9, false), 0);
        // Mapping again supplies storage only. Initialization follows
        // the new actual upload fence, never the retired fence value.
        assert_eq!(initialized.completed(9), 0b110);
        assert!(initialized.note(0b001, 11));
        assert_eq!(initialized.completed(10), 0b110);
        let restored = ResidentSnapshot { after: 11, ..proof };
        assert_eq!(restored.sampleable(0b111, initialized.completed(10), 10, false), 0);
        assert_eq!(restored.sampleable(0b111, initialized.completed(11), 11, false), 0b111);
        assert!(restored.reusable(0b111, 0b111, digest, initialized.completed(11), 11, false));
        assert!(proof.retire(0b111).is_none());
    }

    #[test]
    fn cpu_b74_restore21_partial_retirement_preserves_full_source_lineage_not_reuse() {
        let digest = crate::texture::digest(b"authored original whole source");
        let full = ResidentSnapshot { held: 0b1111, source_held: 0b1111,
            mapped: 0b1111, digest, digest_coherent: true, after: 9, reusable: true };
        assert_eq!(full.replacement_digest(0b1111, 0b1111, 9, 0b1111), Some(digest));
        let reduced = full.retire(0b0011).unwrap();
        assert_eq!(reduced.replacement_digest(0b1100, 0b1100, 9, 0b1111), Some(digest));
        assert!(!reduced.reusable(0b1100, 0b1100, digest, 0b1100, 9, false));
        assert_eq!(reduced.replacement_digest(0b1100, 0b1000, 9, 0b1111), None);
        assert_eq!(reduced.replacement_digest(0b1111, 0b1100, 9, 0b1111), None);
        assert_eq!(reduced.replacement_digest(0b1100, 0b1100, 8, 0b1111), None);
        assert_eq!(reduced.replacement_digest(0b1100, 0b1100, u64::MAX, 0b1111), None);
        let partial = ResidentSnapshot { source_held: 0b1100, ..reduced };
        assert_eq!(partial.replacement_digest(0b1100, 0b1100, 9, 0b1111), None);
    }

    #[test]
    fn cpu_b80_source_sampleable_requires_exact_digest_and_current_completed_range() {
        let digest = crate::texture::digest(b"original full source");
        let changed = crate::texture::digest(b"changed full source");
        let full = ResidentSnapshot { held: 0b1111, source_held: 0b1111,
            mapped: 0b1111, digest, digest_coherent: true, after: 9, reusable: true };
        assert_eq!(full.source_sampleable(0b1111, digest, 0b1111, 0b1111, 9, false), 0b1111);
        let reduced = full.retire(0b0011).unwrap();
        assert_eq!(reduced.source_sampleable(0b1111, digest, 0b1100, 0b1100, 9, false), 0b1100);
        assert_eq!(reduced.source_sampleable(0b1111, changed, 0b1100, 0b1100, 9, false), 0);
        assert_eq!(reduced.source_sampleable(0b1111, digest, 0b1100, 0b1000, 9, false), 0b1000);
        assert_eq!(reduced.source_sampleable(0b1111, digest, 0b1111, 0b1100, 9, false), 0);
        assert_eq!(reduced.source_sampleable(0b1111, digest, 0b1100, 0b1100, 8, false), 0);
        assert_eq!(reduced.source_sampleable(0b1111, digest, 0b1100, 0b1100, u64::MAX, false), 0);
        assert_eq!(reduced.source_sampleable(0b1111, digest, 0b1100, 0b1100, 9, true), 0);
        let partial = ResidentSnapshot { source_held: 0b1100, ..reduced };
        assert_eq!(partial.source_sampleable(0b1111, digest, 0b1100, 0b1100, 9, false), 0);
    }

    #[test]
    fn cpu_b73_active21_private_completed_fence_adoption_never_fabricates_values() {
        let mut initialized = MipInitialization::default();
        assert!(initialized.note(0b111, 43));
        assert!(!initialized.adopt_completed(42));
        assert!(!initialized.adopt_completed(u64::MAX));
        assert_eq!(initialized.first_after[..3], [43, 43, 43]);
        assert!(initialized.adopt_completed(43));
        assert_eq!(initialized.first_after, [0; 16]);
        assert_eq!(initialized.completed_prior, 0b111);
        assert_eq!(initialized.ordered(), 0b111);
        assert_eq!(initialized.completed(0), 0b111);
        assert_eq!(initialized.completed(u64::MAX), 0);
        // Unmapping clears both kinds of proof. A restored mip on the
        // ordinary queue may have a lower numeric fence than the private one.
        initialized.clear(1);
        assert_eq!(initialized.completed(0), 0b110);
        assert!(initialized.note(1, 2));
        assert_eq!(initialized.completed(1), 0b110);
        assert_eq!(initialized.completed(2), 0b111);
        assert!(!initialized.note(0b010, 5));
    }

    #[test]
    fn cpu_required_transaction21_groups_keep_existing_and_expand_packed() {
        let standard = [4, 3, 2];
        // Request one packed mip and two standard mips, one already mapped.
        let groups = required_groups(&standard, 1, 6, 0b000010, 0b010111,
            0b010000, true).unwrap();
        assert_eq!(groups, [
            RequiredGroup { mip: 3, mask: 0b111000, tiles: 1, required: true },
            RequiredGroup { mip: 2, mask: 0b000100, tiles: 2, required: false },
            RequiredGroup { mip: 0, mask: 0b000001, tiles: 4, required: false },
        ]);
        assert!(required_groups(&standard, 1, 6, 0b000010, 0b010111, 0b010000, false).is_none());
        assert_eq!(required_groups(&standard, 1, 6, 0b000010, 0b000010, 0, false), Some(vec![]));
        assert!(required_groups(&standard, 1, 6, 0b010000, 1, 1, true).is_none());
        assert!(required_groups(&standard, 1, 6, 0, 1, 2, true).is_none());
    }

    #[test]
    fn cpu_required_reservation21_claim_excludes_duplicate_and_stale_release() {
        let owner = Arc::new(ownership_fixture());
        let stamp = owner.given.lock().unwrap().reservation.claim(1, Some(1)).unwrap();
        let claim = MappingClaim { owner: owner.clone(), stamp };
        {
            let mut given = owner.given.lock().unwrap();
            assert!(given.reservation.claim(1, None).is_none());
            assert!(!given.reservation.permits_refresh(2));
            assert!(given.reservation.permits_refresh(1));
            assert!(!given.reservation.release(MappingStamp { id: stamp.id + 1, ..stamp }));
        }
        // Matching refresh can be frozen while the reservation owns the
        // future mapping; its normal permit is still independently owned.
        let refresh = owner.begin_refresh(1).unwrap();
        assert!(refresh.matches(&owner, 1));
        assert!(owner.begin_refresh(2).is_none());
        assert!(owner.pin_sampleable(1).is_none());
        drop(refresh);
        drop(claim);
        let mut given = owner.given.lock().unwrap();
        let next = given.reservation.claim(1, None).unwrap();
        assert_ne!(stamp.id, next.id);
        assert!(!given.reservation.release(stamp));
        assert!(given.reservation.release(next));
    }

    #[test]
    fn cpu_required_reservation21_native_notice_clears_liveness() {
        let mut notice = None;
        let owner = retain_tiled(ownership_fixture(), |value| {
            notice = Some(value.clone());
            true
        }).unwrap();
        assert!(owner.native_attached.load(Ordering::Acquire));
        drop(notice);
        // A separately retained Rust tile owner cannot admit a new native
        // mapping after the original native attachment has been released.
        assert!(!owner.native_attached.load(Ordering::Acquire));
    }

    #[test]
    fn cpu_required_reservation21_drop_returns_only_unissued_leases() {
        use std::cell::RefCell;
        let pool = RefCell::new(TilePool::new());
        pool.borrow_mut().heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(0, 12)]) }));
        let prior = pool.borrow_mut().take_runs(0, 2).unwrap();
        let wanted = required_groups(&[2, 1], 1, 4, 0, 0b1011, 0b1011, true).unwrap();
        let reserve = || reserve_required_groups(&wanted, |group| {
            reserve_slices(2, |_| group_parts(group.tiles, true, |left, partial| {
                let mut p = pool.borrow_mut();
                let (index, count) = p.space(left, partial)?;
                Some((p.take_runs(index, count)?, count))
            }, |lease| { pool.borrow_mut().return_lease(lease, 0, 0); }),
            |lease| { pool.borrow_mut().return_lease(lease, 0, 0); })
        }, |lease| { pool.borrow_mut().return_lease(lease, 0, 0); }).unwrap();
        let rollback = |lease| { pool.borrow_mut().return_lease(lease, 0, 0); };
        let first = UnissuedReservations::new(reserve(), rollback);
        assert_eq!(pool.borrow().reserved_bytes(), 10 * TILE);
        drop(first);
        assert_eq!(pool.borrow().reserved_bytes(), 2 * TILE);
        assert_eq!(pool.borrow().live.get(&prior.id), Some(&prior));
        let mut next = UnissuedReservations::new(reserve(), rollback);
        let submitted = next.take();
        drop(next);
        // Transfer ownership to the queue path before submission. An
        // uncertain outcome must retain these exact leases, not drop them.
        let (_, submitted) = submit_required_transaction(submitted, rollback, |_| MappingResult::Uncertain).unwrap();
        assert_eq!(pool.borrow().reserved_bytes(), 10 * TILE);
        assert_eq!(submitted.iter().flat_map(|(_, slices)| slices).flatten().count(), 6);
        for (_, slices) in submitted {
            for part in slices.into_iter().flatten() { rollback(part); }
        }
        assert_eq!(pool.borrow().reserved_bytes(), 2 * TILE);
    }

    #[test]
    fn cpu_required_transaction21_exhaustion_restores_pool_and_never_sends() {
        use std::cell::{Cell, RefCell};
        let pool = RefCell::new(TilePool::new());
        pool.borrow_mut().heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(0, 12)]) }));
        let existing = pool.borrow_mut().take_runs(0, 2).unwrap();
        let pending = pool.borrow_mut().take_runs(0, 1).unwrap();
        assert_eq!(pool.borrow_mut().return_lease(pending, 9, 8), (0, 0));
        let free_before = pool.borrow().heaps[0].as_ref().unwrap().free.clone();
        let charged_before = pool.borrow().reserved_bytes();
        let groups = required_groups(&[3, 2, 1], 1, 5, 0b00100, 0b10011, 0b10011, true).unwrap();
        let sent = Cell::new(false);
        let allocated = required_transaction(&groups, |group| {
            reserve_slices(2, |_| group_parts(group.tiles, true, |left, partial| {
                let mut p = pool.borrow_mut();
                let (index, count) = p.space(left, partial)?;
                Some((p.take_runs(index, count)?, count))
            }, |lease| { pool.borrow_mut().return_lease(lease, 0, 0); }),
            |lease| { pool.borrow_mut().return_lease(lease, 0, 0); })
        }, |lease| { pool.borrow_mut().return_lease(lease, 0, 0); }, |_| {
            sent.set(true);
            MappingResult::Queued
        });
        assert!(allocated.is_none());
        assert!(!sent.get());
        let p = pool.borrow();
        assert_eq!(p.heaps[0].as_ref().unwrap().free, free_before);
        assert_eq!(p.reserved_bytes(), charged_before);
        assert_eq!(p.live.len(), 1);
        assert_eq!(p.live.get(&existing.id), Some(&existing));
        assert_eq!(p.pending.len(), 1);
        assert_eq!(p.pending[0].after, 9);
    }

    #[test]
    fn cpu_required_transaction21_preflight_rollback_and_uncertain_keep_every_slice() {
        use std::cell::RefCell;
        let groups = required_groups(&[2, 1], 1, 4, 0, 0b1011, 0b1011, true).unwrap();
        for outcome in [MappingResult::NotSubmitted, MappingResult::Queued, MappingResult::Uncertain] {
            let pool = RefCell::new(TilePool::new());
            pool.borrow_mut().heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(0, 12)]) }));
            let prior = pool.borrow_mut().take_runs(0, 1).unwrap();
            let result = required_transaction(&groups, |group| {
                reserve_slices(2, |_| group_parts(group.tiles, true, |left, partial| {
                    let mut p = pool.borrow_mut();
                    let (index, count) = p.space(left, partial)?;
                    Some((p.take_runs(index, count)?, count))
                }, |lease| { pool.borrow_mut().return_lease(lease, 0, 0); }),
                |lease| { pool.borrow_mut().return_lease(lease, 0, 0); })
            }, |lease| { pool.borrow_mut().return_lease(lease, 0, 0); }, |reserved| {
                assert_eq!(reserved.len(), 3);
                assert!(reserved.iter().all(|(_, slices)| slices.len() == 2));
                assert_eq!(pool.borrow().reserved_bytes(), 9 * TILE);
                outcome
            });
            let p = pool.borrow();
            assert_eq!(p.live.get(&prior.id), Some(&prior));
            if outcome == MappingResult::NotSubmitted {
                assert!(result.is_none());
                assert_eq!(p.reserved_bytes(), TILE);
                assert_eq!(p.heaps[0].as_ref().unwrap().free, FreeTiles::from_runs(&[(1, 11)]));
            } else {
                let (status, leases) = result.unwrap();
                assert_eq!(status, outcome);
                assert_eq!(p.reserved_bytes(), 9 * TILE);
                assert_eq!(leases.iter().flat_map(|(_, slices)| slices).flatten().count(), 6);
                assert_eq!(p.live.len(), 7);
            }
        }
    }

    #[test]
    fn native_ownership_retains_tiles_past_wrapper() {
        // Simulate SetPrivateDataInterface retaining its own IUnknown.
        let mut private = None;
        let tiled = retain_tiled(ownership_fixture(), |notice| {
            private = Some(notice.clone());
            true
        }).unwrap();
        let weak = Arc::downgrade(&tiled);
        drop(tiled);
        assert!(weak.upgrade().is_some(), "native reference must keep tile ownership alive");
        let extra = private.as_ref().unwrap().clone();
        drop(private);
        assert!(weak.upgrade().is_some());
        drop(extra);
        assert!(weak.upgrade().is_none(), "last native notice reference returns ownership");
    }

    #[test]
    fn native_ownership_refuses_missing_attachment() {
        assert!(retain_tiled(ownership_fixture(), |_| false).is_none(),
            "cannot publish a tiled resource without its native lifetime attachment");
    }

    #[test]
    fn tile_reclaim_waits_for_completion_and_keeps_heap() {
        let mut pool = TilePool::new();
        pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(4, HEAP_TILES - 4)]) }));
        pool.heaps.push(Some(Heap { auto_retire: false, heap: 2u8, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
        assert_eq!(pool.return_runs(0, vec![(0, 4)], 9, 3), (0, 0));
        assert_eq!(pool.heaps[0].as_ref().unwrap().free_tiles(), HEAP_TILES - 4);
        assert_eq!(pool.reclaim(8), (0, 0));
        assert!(pool.heaps[0].is_some());
        assert_eq!(pool.reclaim(9), (4 * TILE, 1));
        assert!(pool.heaps[0].is_none());
        assert_eq!(pool.reclaim(10), (0, 0), "return exactly once");
    }

    #[test]
    fn virtual_tile_budget_tracks_real_budget_changes() {
        let gib = 1u64 << 30;
        assert!(!trim_under_pressure(Some([12*gib, 6*gib, 0, 0]), 0, false));
        assert!(trim_under_pressure(Some([8*gib, 8*gib, 0, 0]), 0, false));
        assert!(!trim_under_pressure(Some([16*gib, 8*gib, 0, 0]), 0, false));
        assert!(trim_under_pressure(Some([12*gib, 9*gib, 0, 0]), 3*gib, false));
        assert!(!trim_under_pressure(None, 0, false));
        assert!(trim_under_pressure(None, 0, true));
        assert!(!trim_under_pressure(Some([0, 8*gib, 0, 0]), 0, false));
    }

    #[test]
    fn virtual_tile_admission_requires_every_dependency_and_tier() {
        assert!(sparse_capable(true, true, true, Some(2)));
        assert!(sparse_capable(true, true, true, Some(3)));
        assert!(!sparse_capable(false, true, true, Some(2)));
        assert!(!sparse_capable(true, false, true, Some(2)));
        assert!(!sparse_capable(true, true, false, Some(2)));
        assert!(!sparse_capable(true, true, true, Some(1)));
        assert!(!sparse_capable(true, true, true, None));
    }

    #[test]
    fn virtual_tile_mapping_completion_rejects_unsignalled_and_removed_device() {
        assert!(!mapping_landed(0, 1));
        assert!(!mapping_landed(6, 7));
        assert!(mapping_landed(7, 7));
        assert!(mapping_landed(8, 7));
        assert!(!mapping_landed(u64::MAX, 7));
        assert!(!mapping_landed(8, 0));
        assert!(!mapping_landed(u64::MAX, u64::MAX));
    }

    #[test]
    fn virtual_tile_initialization_requires_actual_upload_fence() {
        let mut proof = MipInitialization::default();
        assert_eq!(proof.completed(99), 0);
        assert!(!proof.note(0b100, 0));
        assert!(!proof.note(0b100, u64::MAX));
        assert!(proof.note(0b1100, 9));
        assert_eq!(proof.ordered(), 0b1100);
        assert_eq!(proof.completed(8), 0);
        assert_eq!(proof.completed(9), 0b1100);
        assert!(proof.note(0b0010, 12));
        assert_eq!(proof.completed(11), 0b1100);
        assert_eq!(proof.completed(12), 0b1110);
        assert!(!proof.note(0b1100, 15));
        assert_eq!(proof.completed(u64::MAX), 0);
        assert_eq!(proof.completed(100), 0b1110);
        proof.clear(0b0100);
        assert_eq!(proof.completed(100), 0b1010);
        assert!(proof.note(0b0100, 101));
        assert_eq!(proof.completed(100), 0b1010);
        assert_eq!(proof.completed(101), 0b1110);
    }

    #[test]
    fn virtual_tile_idle_eviction_preserves_needed_and_packed_siblings() {
        assert_eq!(idle_unused_groups(5, 2, 0b11111, 0b01010), vec![(0, 1)]);
        assert_eq!(idle_unused_groups(5, 2, 0b11111, 0b00010), vec![(0, 1), (2, 0b11100)]);
        assert_eq!(idle_unused_groups(5, 2, 0b01111, 0b00011), vec![]);
        assert_eq!(idle_unused_groups(3, 3, 0b111, 0b101), vec![(1, 2)]);
        assert!(idle_unused_groups(5, 2, 0b11111, 0b11111).is_empty());
    }

    #[test]
    fn virtual_tile_descriptor_pins_are_transactional_and_protect_packed_groups() {
        let mut pins = MipPins::default();
        assert!(!pins.acquire(0, 0xffff));
        assert!(!pins.acquire(0b11, 0b01));
        assert!(!pins.acquire(1 << 16, u32::MAX));
        assert_eq!(pins.mask(), 0);
        assert!(pins.acquire(0b101, 0b111));
        assert!(pins.acquire(0b100, 0b111));
        assert_eq!(idle_unused_groups(4, 2, 0b1111, pins.mask()), vec![(1, 2)]);
        pins.release(0b101);
        assert_eq!(pins.mask(), 0b100);
        pins.release(0b100);
        assert_eq!(pins.mask(), 0);
        pins.0[2] = u32::MAX;
        assert!(!pins.acquire(0b101, 0b111));
        assert_eq!(pins.0[0], 0);
    }

    #[test]
    fn virtual_tile_write_groups_preserve_array_mip_and_packed_siblings() {
        let mut tiled = ownership_fixture();
        tiled.levels = 5;
        tiled.layers = 3;
        tiled.standard = vec![1, 1];
        tiled.standard_widths = vec![1, 1];
        tiled.packed = 1;
        assert_eq!(tiled.write_group(None), Some(0b11111));
        assert_eq!(tiled.write_group(Some(0)), Some(1));
        assert_eq!(tiled.write_group(Some(6)), Some(2));
        assert_eq!(tiled.write_group(Some(12)), Some(0b11100));
        assert_eq!(tiled.write_group(Some(14)), Some(0b11100));
        assert_eq!(tiled.write_group(Some(15)), None);
        assert_eq!(tiled.write_group(Some(u32::MAX)), None);
    }

    #[test]
    fn virtual_tile_refresh_permit_refuses_live_pins_and_gpu_written_content() {
        assert!(!refresh_allowed(0b111, 0b101, false, false));
        assert!(!refresh_allowed(0b011, 0b100, false, false));
        assert!(refresh_allowed(0b011, 0, false, false));
        assert!(!refresh_allowed(0b111, 0b100, true, false));
        assert!(!refresh_allowed(0b111, 0b100, false, true));
        assert!(!refresh_allowed(0, 0, false, false));
        let owner = Arc::new(ownership_fixture());
        let other = Arc::new(ownership_fixture());
        let permit = owner.begin_refresh(1).unwrap();
        assert!(permit.matches(&owner, 1));
        assert!(!permit.matches(&other, 1));
        assert!(!permit.matches(&owner, 0));
        assert!(owner.pin_sampleable(1).is_none());
        assert_eq!(owner.given.lock().unwrap().refreshing, 1);
        let second = owner.begin_refresh(1).unwrap();
        assert_eq!(owner.given.lock().unwrap().refreshing, 2);
        drop(permit);
        assert_eq!(owner.given.lock().unwrap().refreshing, 1);
        drop(second);
        assert_eq!(owner.given.lock().unwrap().refreshing, 0);
        owner.note_gpu_written();
        assert!(owner.begin_refresh(1).is_none());
    }

    #[test]
    fn virtual_tile_snapshot_reuse_requires_same_content_and_completed_residency() {
        let hash = crate::texture::digest(b"authored texture bytes");
        let changed = crate::texture::digest(b"different authored bytes");
        let proof = ResidentSnapshot { held: 0b110, source_held: 0b110, mapped: 0b111, digest: hash, digest_coherent: true, after: 5, reusable: true };
        assert!(proof.reusable(0b110, 0b111, hash, 0b111, 5, false));
        assert!(!proof.reusable(0b110, 0b111, changed, 0b111, 5, false));
        assert!(!proof.reusable(0b100, 0b111, hash, 0b111, 5, false));
        assert!(!proof.reusable(0b110, 0b110, hash, 0b111, 5, false));
        assert!(!proof.reusable(0b110, 0b111, hash, 0b110, 5, false));
        assert!(!proof.reusable(0b110, 0b111, hash, 0b111, 4, false));
        assert!(!proof.reusable(0b110, 0b111, hash, 0b111, u64::MAX, false));
        assert!(!proof.reusable(0b110, 0b111, hash, 0b111, 5, true));
        assert_eq!(proof.sampleable(0b111, 0b111, 5, false), 0b110);
        assert_eq!(proof.sampleable(0b111, 0b111, 4, false), 0);
        assert_eq!(proof.sampleable(0b111, 0b111, u64::MAX, false), 0);
        assert_eq!(proof.sampleable(0b110, 0b111, 5, false), 0);
        assert_eq!(proof.sampleable(0b111, 0b111, 5, true), 0);
    }

    #[test]
    fn virtual_tile_group_rolls_back_all_parts_on_failure() {
        use std::cell::RefCell;
        let pool = RefCell::new(TilePool::new());
        pool.borrow_mut().heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(0, 3)]) }));
        pool.borrow_mut().heaps.push(Some(Heap { auto_retire: false, heap: 2u8, free: FreeTiles::from_runs(&[(8, 2)]) }));
        let allocate = |left, partial| {
            let mut pool = pool.borrow_mut();
            let (index, count) = pool.space(left, partial)?;
            Some((pool.take_runs(index, count)?, count))
        };
        let rollback = |lease| { pool.borrow_mut().return_lease(lease, 0, 0); };
        assert!(group_parts(6, true, allocate, rollback).is_none());
        assert!(pool.borrow().live.is_empty());
        assert_eq!(pool.borrow().heaps[0].as_ref().unwrap().free, FreeTiles::from_runs(&[(0, 3)]));
        assert_eq!(pool.borrow().heaps[1].as_ref().unwrap().free, FreeTiles::from_runs(&[(8, 2)]));
        let parts = group_parts(5, true, allocate, rollback).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].runs, vec![(0, 3)]);
        assert_eq!(parts[1].runs, vec![(8, 2)]);
        assert_eq!(pool.borrow().live.len(), 2);
        for part in parts { rollback(part); }
        assert!(pool.borrow().live.is_empty());
    }

    #[test]
    fn virtual_tile_group_coordinates_keep_standard_and_packed_offsets() {
        let standard = group_coordinate(2, 11, Some(4));
        assert_eq!((standard.X, standard.Y, standard.Z, standard.Subresource), (3, 2, 0, 2));
        let packed = group_coordinate(5, 11, None);
        assert_eq!((packed.X, packed.Y, packed.Z, packed.Subresource), (11, 0, 0, 5));
    }

    #[test]
    fn virtual_tile_large_group_spans_heaps_without_partial_publication() {
        use std::cell::RefCell;
        let requests = RefCell::new(Vec::new());
        let returned = RefCell::new(Vec::new());
        let allocate = |n, _| { requests.borrow_mut().push(n); Some((n, n)) };
        assert_eq!(group_parts(HEAP_TILES * 2 + 5, true, allocate, |n| returned.borrow_mut().push(n)),
            Some(vec![HEAP_TILES, HEAP_TILES, 5]));
        assert_eq!(*requests.borrow(), [HEAP_TILES, HEAP_TILES, 5]);
        assert!(returned.borrow().is_empty());
        assert!(group_parts(HEAP_TILES + 1, false, allocate, |_| {}).is_none());
        // A fragmented pool cannot take unlimited chunks. Return every
        // reservation if the bounded transaction cannot cover the group.
        assert!(group_parts(MAX_GROUP_TILES, true, |n, partial| {
            let n = if partial { n - 1 } else { n };
            Some((n, n))
        }, |n| returned.borrow_mut().push(n)).is_none());
        assert_eq!(returned.borrow().len(), MAX_GROUP_PARTS - 1);
    }

    #[test]
    fn virtual_tile_array_layout_validates_each_slice_and_packed_tail() {
        let mip = |start| D3D12_SUBRESOURCE_TILING {
            WidthInTiles: 4, HeightInTiles: 2, DepthInTiles: 1, StartTileIndexInOverallResource: start,
        };
        let sentinel = D3D12_SUBRESOURCE_TILING {
            StartTileIndexInOverallResource: D3D12_PACKED_TILE,
            ..Default::default()
        };
        let packed = D3D12_PACKED_MIP_INFO {
            NumStandardMips: 1, NumPackedMips: 2, NumTilesForPackedMips: 2,
            StartTileIndexInOverallResource: 8,
        };
        let mut tilings = [mip(0), sentinel, sentinel, mip(10), sentinel, sentinel, mip(20)];
        assert_eq!(array_tile_layout(30, 3, 3, packed, 7, &tilings),
            Some((vec![8], vec![4], 2)));
        assert!(array_tile_layout(31, 3, 3, packed, 7, &tilings).is_none());
        assert!(array_tile_layout(30, 3, 3, packed, 6, &tilings).is_none());
        assert!(array_tile_layout(30, 3, 3, packed, 10, &tilings).is_none());
        tilings[3] = mip(9);
        assert!(array_tile_layout(30, 3, 3, packed, 7, &tilings).is_none());
        tilings[3] = D3D12_SUBRESOURCE_TILING { WidthInTiles: 2, HeightInTiles: 4, ..mip(10) };
        assert!(array_tile_layout(30, 3, 3, packed, 7, &tilings).is_none());
        let all_tail = D3D12_PACKED_MIP_INFO {
            NumStandardMips: 0, NumPackedMips: 3, NumTilesForPackedMips: 2,
            StartTileIndexInOverallResource: 0,
        };
        assert_eq!(array_tile_layout(6, 3, 3, all_tail, 0, &[]), Some((vec![], vec![], 2)));
    }

    #[test]
    fn virtual_tile_array_reservation_rolls_back_every_previous_slice() {
        use std::cell::RefCell;
        let returned = RefCell::new(Vec::new());
        assert!(reserve_slices(3, |slice| if slice == 2 { None } else { Some(vec![slice*2, slice*2+1]) },
            |part| returned.borrow_mut().push(part)).is_none());
        assert_eq!(*returned.borrow(), [0, 1, 2, 3]);
        assert_eq!(reserve_slices(3, |slice| Some(vec![slice]), |_| unreachable!()), Some(vec![vec![0], vec![1], vec![2]]));
    }

    #[test]
    fn virtual_tile_growth_accounts_for_full_heap_and_reserve() {
        let gib = 1u64 << 30;
        let heap = u64::from(HEAP_TILES) * TILE;
        for budget in [8*gib, 12*gib, 16*gib, 24*gib] {
            let line = crate::resource::room_line(budget);
            let reserve = gib;
            let used = line - reserve - heap;
            assert!(growth_room(line, used, reserve, 0));
            assert!(!growth_room(line, used+1, reserve, 0));
            assert!(!growth_room(line, used, reserve, heap));
            assert!(!growth_room(line, budget, reserve, 0));
        }
        assert!(!growth_room(0, 0, 0, 0));
        assert!(!growth_room(u64::MAX, u64::MAX, u64::MAX, u64::MAX));
    }

    #[test]
    fn virtual_tile_cap_counts_reserved_and_pending_before_mapping() {
        let mut pool = TilePool::new();
        pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
        let first = pool.take_runs(0, 2).unwrap();
        let second = pool.take_runs(0, 3).unwrap();
        assert_eq!(pool.reserved_bytes(), 5 * TILE);
        assert!(within_texture_cap(Some(10*TILE), 4*TILE, pool.reserved_bytes(), 1));
        assert!(!within_texture_cap(Some(10*TILE), 4*TILE, pool.reserved_bytes(), 2));
        assert_eq!(pool.return_lease(first, 8, 7), (0, 0));
        assert_eq!(pool.reserved_bytes(), 5*TILE);
        assert_eq!(pool.reclaim(8).0, 2*TILE);
        assert_eq!(pool.reserved_bytes(), 3*TILE);
        assert!(within_texture_cap(Some(10*TILE), 4*TILE, pool.reserved_bytes(), 3));
        assert_eq!(pool.return_lease(second, 0, 8).0, 3*TILE);
        assert_eq!(pool.reserved_bytes(), 0);
        assert!(!within_texture_cap(Some(0), u64::MAX, u64::MAX, 1));
        assert!(within_texture_cap(None, u64::MAX, u64::MAX, 1));
    }

    #[test]
    fn virtual_tile_layout_validates_packed_tail_and_rejects_bad_geometry() {
        let normal = D3D12_SUBRESOURCE_TILING {
            WidthInTiles: 4, HeightInTiles: 2, DepthInTiles: 1,
            StartTileIndexInOverallResource: 0,
        };
        let next = D3D12_SUBRESOURCE_TILING {
            WidthInTiles: 2, HeightInTiles: 1, DepthInTiles: 1,
            StartTileIndexInOverallResource: 8,
        };
        let packed = D3D12_PACKED_MIP_INFO {
            NumStandardMips: 2, NumPackedMips: 3,
            NumTilesForPackedMips: 1, StartTileIndexInOverallResource: 10,
        };
        assert_eq!(tile_layout(11, 5, packed, 2, &[normal, next]), Some((vec![8, 2], 1)));
        assert!(tile_layout(10, 5, packed, 2, &[normal, next]).is_none());
        assert!(tile_layout(11, 5, packed, 1, &[normal, next]).is_none());
        assert!(tile_layout(11, 5, packed, 6, &[normal, next]).is_none());
        assert!(tile_layout(12, 5, packed, 2, &[normal, next]).is_none());
        let overlaps = D3D12_SUBRESOURCE_TILING { StartTileIndexInOverallResource: 7, ..next };
        assert!(tile_layout(11, 5, packed, 2, &[normal, overlaps]).is_none());
        let no_tail = D3D12_PACKED_MIP_INFO { NumTilesForPackedMips: 0, ..packed };
        assert!(tile_layout(10, 5, no_tail, 2, &[normal, next]).is_none());
        let overflow = D3D12_SUBRESOURCE_TILING { WidthInTiles: u32::MAX, ..normal };
        assert!(tile_layout(11, 5, packed, 2, &[overflow, next]).is_none());
        let array = D3D12_SUBRESOURCE_TILING { DepthInTiles: 2, ..normal };
        assert!(tile_layout(11, 5, packed, 2, &[array, next]).is_none());
        let all_tail = D3D12_PACKED_MIP_INFO {
            NumStandardMips: 0, NumPackedMips: 5,
            NumTilesForPackedMips: 2, StartTileIndexInOverallResource: 0,
        };
        assert_eq!(tile_layout(2, 5, all_tail, 0, &[]), Some((vec![], 2)));
    }

    #[test]
    fn virtual_tile_trim_keeps_pending_and_live_heaps() {
        let mut pool = TilePool::new();
        pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
        pool.heaps.push(Some(Heap { auto_retire: false, heap: 2u8, free: FreeTiles::from_runs(&[(4, HEAP_TILES - 4)]) }));
        pool.heaps.push(Some(Heap { auto_retire: false, heap: 3u8, free: FreeTiles::from_runs(&[(1, HEAP_TILES - 1)]) }));
        assert_eq!(pool.return_runs(1, vec![(0, 4)], 9, 3), (0, 0));
        assert_eq!(pool.trim_idle(), vec![1]);
        assert_eq!(pool.reclaim(8), (0, 0));
        assert!(pool.trim_idle().is_empty());
        assert!(pool.heaps[1].is_some());
        assert_eq!(pool.reclaim(9), (4*TILE, 1));
        assert!(pool.heaps[2].is_some());
        assert_eq!(pool.return_runs(2, vec![(0, 1)], 10, 10), (TILE, 0));
        assert_eq!(pool.trim_idle(), vec![3]);
        assert!(pool.trim_idle().is_empty());
    }

    #[test]
    fn virtual_tile_lease_rejects_stale_generation_after_reuse() {
        let mut pool = TilePool::new();
        pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) }));
        let first = pool.take_runs(0, 4).unwrap();
        let old = first.clone();
        assert_eq!(pool.return_lease(first, 8, 0), (0, 0));
        assert_eq!(pool.reclaim(7), (0, 0));
        let second = pool.take_runs(0, 4).unwrap();
        assert_ne!(old.runs, second.runs);
        assert_eq!(pool.reclaim(8), (4*TILE, 0));
        let reused = pool.take_runs(0, 4).unwrap();
        assert_eq!(old.runs, reused.runs);
        assert_ne!(old.id, reused.id);
        assert_eq!(pool.return_lease(old, 8, 8), (0, 0));
        let mut wrong = reused.clone();
        wrong.runs = second.runs.clone();
        assert_eq!(pool.return_lease(wrong, 8, 8), (0, 0));
        assert!(pool.trim_idle().is_empty());
        assert_eq!(pool.return_lease(second, 8, 8), (4*TILE, 0));
        assert_eq!(pool.return_lease(reused, 8, 8), (4*TILE, 0));
        assert_eq!(pool.trim_idle(), vec![1]);
        pool.heaps[0] = Some(Heap { auto_retire: false, heap: 2u8, free: FreeTiles::from_runs(&[(0, HEAP_TILES)]) });
        let next = pool.take_runs(0, 4).unwrap();
        assert_eq!(next.id, 4);
    }

    #[test]
    fn virtual_tile_return_refuses_overlapping_or_invalid_runs() {
        let mut pool = TilePool::new();
        pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(8, HEAP_TILES - 8)]) }));
        assert_eq!(pool.return_runs(0, vec![(0, 4)], 8, 0), (0, 0));
        for runs in [vec![(2, 4)], vec![(4, 2), (5, 1)], vec![(7, 2)],
                     vec![(HEAP_TILES, 1)], vec![(u32::MAX, 2)], vec![(4, 0)], vec![]] {
            assert_eq!(pool.return_runs(0, runs, 9, 0), (0, 0));
        }
        assert_eq!(pool.pending.len(), 1);
        assert_eq!(pool.return_runs(0, vec![(4, 4)], 0, 0), (4*TILE, 0));
        assert_eq!(pool.return_runs(0, vec![(4, 4)], 0, 0), (0, 0));
        assert_eq!(pool.reclaim(8), (4*TILE, 0));
        assert_eq!(pool.heaps[0].as_ref().unwrap().free, FreeTiles::from_runs(&[(0, HEAP_TILES)]));
        assert_eq!(pool.return_runs(0, vec![(0, 4)], 0, 0), (0, 0));
    }

    #[test]
    fn tile_reclaim_out_of_order_and_default_return() {
        let mut pool = TilePool::new();
        pool.heaps.push(Some(Heap { auto_retire: false, heap: 1u8, free: FreeTiles::from_runs(&[(6, HEAP_TILES - 6)]) }));
        assert_eq!(pool.return_runs(0, vec![(0, 2)], 10, 0), (0, 0));
        assert_eq!(pool.return_runs(0, vec![(2, 2)], 5, 0), (0, 0));
        assert_eq!(pool.return_runs(0, vec![(4, 2)], 0, 0), (2 * TILE, 0));
        assert_eq!(pool.reclaim(5), (2 * TILE, 0));
        assert_eq!(pool.heaps[0].as_ref().unwrap().free, FreeTiles::from_runs(&[(2, HEAP_TILES - 2)]));
        assert_eq!(pool.reclaim(10), (2 * TILE, 0));
        assert_eq!(pool.heaps[0].as_ref().unwrap().free, FreeTiles::from_runs(&[(0, HEAP_TILES)]));
    }

    #[test]
    fn native_ownership_wrapper_survives_notice_release() {
        let mut private = None;
        let tiled = retain_tiled(ownership_fixture(), |notice| {
            // Exercise QueryInterface, not just AddRef via clone.
            private = Some(notice.cast::<IUnknown>().unwrap());
            true
        }).unwrap();
        let weak = Arc::downgrade(&tiled);
        drop(private);
        assert!(weak.upgrade().is_some(), "the wrapper still owns the tiles");
        drop(tiled);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn show_from_clamps_2d_and_2d_array_and_adjusts_min_lod() {
        let mut srv2d = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 12,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 3.5,
                },
            },
        };
        show_from(&mut srv2d, 3, 11);
        // SAFETY: `ViewDimension` is `TEXTURE2D`.
        let v2d = unsafe { srv2d.Anonymous.Texture2D };
        assert_eq!(v2d.MostDetailedMip, 3);
        // Clamped to remaining levels (11 - 3 = 8), not 12 - 3 = 9.
        assert_eq!(v2d.MipLevels, 8);
        assert_eq!(v2d.ResourceMinLODClamp, 0.5);

        let mut srv_arr = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: 5768,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 6,
                    FirstArraySlice: 0,
                    ArraySize: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 1.5,
                },
            },
        };
        show_from(&mut srv_arr, 2, 11);
        // SAFETY: `ViewDimension` is `TEXTURE2DARRAY`.
        let varr = unsafe { srv_arr.Anonymous.Texture2DArray };
        assert_eq!(varr.MostDetailedMip, 2);
        assert_eq!(varr.MipLevels, 4);
        assert_eq!(varr.ResourceMinLODClamp, 0.0);
    }

    #[test]
    fn card_wrote_failure_does_not_poison_card_mask() {
        let Some(host) = host() else {
            return;
        };
        // A dummy live resource (never mapped because `take()` rejects `HEAP_TILES + 1`).
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = Rig::desc(DXGI_FORMAT_R8G8B8A8_UNORM, 64, 2, false);
        let mut tex: Option<ID3D12Resource> = None;
        // SAFETY: plain texture creation on the host device.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut tex,
                )
                .unwrap();
        }
        let tex = tex.unwrap();
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(TILE, Ordering::Relaxed);
        let mut tiled = Tiled {
            native: 0, native_attached: AtomicBool::new(false),
            // Level 0 demands > HEAP_TILES so `take()` fails deterministically.
            standard: vec![HEAP_TILES + 1, 1],
            standard_widths: vec![HEAP_TILES + 1, 1],
            packed: 0,
            levels: 2,
            layers: 1,
            full: TILE,
            given: Mutex::new(Given {
                levels: vec![false, false],
                packed: false,
                leases: Vec::new(),
                failed: false,
                initialized: MipInitialization::default(),
                upload_fence: None,
                initial_after: None,
                copy_completions: CopyCompletionLedger::default(),
                snapshot: None,
                private_levels: None,
                gpu_written: false,
                pins: MipPins::default(),
                pending_pins: MipPins::default(),
                private_readers: 0,
                refreshing: 0,
                restoring: false,
                restore_selected_union: None,
                restore_quarantined: false,
                background_restore: None,
                initial_receipt: None,
                reservation: MappingSlot::default(),
            }),
            shown: AtomicU32::new(u32::MAX),
            held: AtomicU32::new(0),
            card: AtomicU32::new(0),
            claimed: AtomicU32::new(0),
        };
        assert_eq!(tiled.claim(1 << 0), 1 << 0);
        let changed = tiled.card_wrote_on(host.queue(), &host.device, &tex, 1 << 0);
        assert!(!changed);
        assert_eq!(tiled.card.load(Ordering::Relaxed), 0, "failed tile allocation must not poison `card`");
        assert_eq!(tiled.first_shown(), None);
        assert_eq!(tiled.claim(1 << 0), 1 << 0, "failed level must be unclaimed");
        // Even if level 0 later becomes allocatable, an upload with `room == false`
        // that does not hold level 0 must not treat level 0 as card-owned.
        tiled.standard[0] = 1;
        let (changed, waiting) = tiled.uploaded_on(host.queue(), &host.device, &tex, 1 << 1, false);
        assert!(!changed && waiting);
        assert!(!tiled.has_tiles(0));
        assert_eq!(tiled.given_bytes(), 0);
    }
}
