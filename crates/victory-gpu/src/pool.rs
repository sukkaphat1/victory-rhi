//! Host memory for the textures the title fills, and for their staging
//! buffers, cut from blocks made once.
//!
//! Each such texture had an allocation of its own and its staging buffer
//! another. On an RX 7900 XTX an allocation takes about 310 microseconds
//! whatever its size, on one thread (`texture::allocation_costs`), and a
//! texture cut from a block 6: the pass that makes the textures shaders
//! pick by index (`draw.rs` `heap_textures`) got through 350-500 of the
//! 24,000 queued when the world loads in each of its 250 ms turns, some
//! forty seconds of a world without its textures.
//! `VICTORY_TEXTURE_POOL=0` makes every one an allocation of its own again.
//!
//! A piece given back is used again only two seconds later (nothing the card
//! was told before that is still running: Windows resets a card that takes
//! that long over one submission), and by then no list names it (the owners' rule, as for allocations of their own): a
//! texture's piece comes back when the last reference to the host texture
//! goes (an object of ours the texture holds says so), a staging buffer's
//! when the last list that recorded its copy is reset.
//! With VICTORY_POOL_FENCED_RECLAIM=1, the existing rest time is also
//! gated by the host's completed submission watermark. A slow or blocked
//! submission cannot make a returned range available merely by aging it.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Bytes of a block; pieces of more than half of one are not pooled (with
/// blocks made ahead, [`ahead`]: of more than one).
const BLOCK: u64 = 64 << 20;
/// Blocks with nothing in them that are kept.
const SPARE: usize = 2;
/// The same while the card has room ([`room`]): 4 GiB of them.
const SPARE_KEPT: usize = 64;
/// The same of blocks of staging buffers, which are the PC's memory: run
/// crash-1 held 5.2 GB of them.
const STAGING_KEPT: usize = 8;
/// How many are kept now.
static SPARES: AtomicUsize = AtomicUsize::new(SPARE);
// A CPU-visible staging cache must not regain the texture pool's much
// larger spare allowance merely because room() could not take its lock.
static STAGING_SPARES: AtomicUsize = AtomicUsize::new(SPARE);

/// Sets how many empty blocks stay, by the card's memory (budget and use):
/// [`SPARE_KEPT`] below 85 % ([`crate::host::keep_freed`]), else [`SPARE`].
/// Asked once a second.
pub(crate) fn room(memory: Option<[u64; 4]>) {
    let pressure = crate::residency::pressured();
    let limit = spares(memory, crate::host::keep_freed() && !pressure);
    SPARES.store(limit, Ordering::Relaxed);
    let staging_limit = staging_spares(limit, staging_kept(), pressure, crate::residency::critical_commit());
    STAGING_SPARES.store(staging_limit, Ordering::Relaxed);
    let tick = now();
    let finished = crate::host::submissions().1;
    // A full pool can become idle while another subsystem needs the VRAM.
    // A busy allocator observes the new limit on its next allocation or tick.
    try_sweep_pool(&TEXTURES, tick, finished, Some(limit), false);
    try_sweep_pool(&STAGING, tick, finished, Some(staging_limit), true);
    if fence_reclaim() {
        crate::tiles::budget_tick(memory, pressure);
        crate::tiles::completed(finished);
    }
    if native_uploads_on() {
        try_sweep_pool(&NATIVE_UPLOADS, tick, finished, Some(0), true);
    }
    if native_locals_on() {
        try_sweep_pool(&NATIVE_LOCALS, tick, finished, Some(0), false);
    }
    if native_title_on() {
        try_sweep_pool(&NATIVE_TITLE, tick, finished, Some(0), true);
    }
    if native_window_on() {
        try_sweep_pool(&NATIVE_WINDOWS, tick, finished, Some(0), true);
    }
}

fn staging_spares(texture_limit: usize, configured: usize, pressure: bool, critical: bool) -> usize {
    if critical { 0 }
    else if pressure { configured.min(1) }
    else { texture_limit.min(configured) }
}

/// A completion can make a resting piece reusable even while the allocator
/// is idle. Follow the last budget limits, without waiting behind resource
/// creation on the submission thread. A missed try-lock is harmless: the
/// next completion, allocation or budget tick tries again.
pub(crate) fn completed(finished: u64) {
    if !fence_reclaim() {
        return;
    }
    let now = now();
    try_sweep_pool(&TEXTURES, now, finished, None, false);
    try_sweep_pool(&STAGING, now, finished, None, true);
    crate::tiles::completed(finished);
    if native_uploads_on() {
        try_sweep_pool(&NATIVE_UPLOADS, now, finished, None, true);
    }
    if native_locals_on() {
        try_sweep_pool(&NATIVE_LOCALS, now, finished, None, false);
    }
    if native_title_on() {
        try_sweep_pool(&NATIVE_TITLE, now, finished, None, true);
    }
    if native_window_on() {
        try_sweep_pool(&NATIVE_WINDOWS, now, finished, None, true);
    }
}

/// Empty blocks of staging buffers kept: [`STAGING_KEPT`] (8 blocks, 512 MB of the PC's memory),
/// 2 (128 MB) on a [`crate::residency::small_machine`] (`VICTORY_STAGING_KEPT=<n>`). A block that
/// holds a piece is never given back, only empty ones.
fn staging_kept() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_STAGING_KEPT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(if crate::residency::small_machine() { 2 } else { STAGING_KEPT })
    })
}

fn spares(memory: Option<[u64; 4]>, keep: bool) -> usize {
    match memory {
        Some([budget, used, ..]) if keep && u128::from(used) * 100 < u128::from(budget) * 85 => SPARE_KEPT,
        _ => SPARE,
    }
}

/// Milliseconds until a piece given back is used again. (It was three
/// frames, a tenth of a second while the title shows a loading screen at 30
/// a second, with up to 18 submissions in the air.)
const REST: u64 = 2500;

pub(crate) fn fence_reclaim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| fence_switch_enabled(std::env::var_os("VICTORY_POOL_FENCED_RECLAIM")))
}

fn fence_switch_enabled(value: Option<std::ffi::OsString>) -> bool {
    value.is_some_and(|v| v == "1")
}

#[cfg(test)]
pub(crate) fn fence_switch_enabled_for_test(value: Option<std::ffi::OsString>) -> bool {
    fence_switch_enabled(value)
}

/// Same conservative submission boundary used by host retirement: include
/// work queued by the title that has not started on the host yet. The
/// normal reference/recording ownership rules still have to be met first.
pub(crate) fn return_after() -> u64 {
    if !fence_reclaim() {
        return 0;
    }
    crate::host::retirement_after()
}

#[cfg(test)]
fn return_after_watermark(fenced: bool, started: u64, queued: u64) -> u64 {
    if fenced { started.saturating_add(queued) } else { 0 }
}

#[cfg(test)]
pub(crate) fn return_after_watermark_for_test(fenced: bool, started: u64, queued: u64) -> u64 {
    return_after_watermark(fenced, started, queued)
}

fn now() -> u64 {
    crate::host::now_ms()
}

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_POOL").is_none_or(|v| v != "0"))
}

/// How many blocks of textures are made ahead, so that one has been there
/// for a while when its first piece is taken (`VICTORY_RIPE_BLOCKS`, 12;
/// 0: none, and new blocks are used at once, as before).
///
/// A page fault of lists already on the card, in a texture made the same
/// tenth of a second as the first piece of a block made for it, lost the
/// device in runs n08 and n11 (2026-11-25): the title gives a slot that
/// those lists read by index a new texture. Why the card does not have the
/// new block's addresses yet is not known (n11 waited for `MakeResident`;
/// `indirect::tests::new_blocks_under_readers` never loses it). A block that
/// every submission begun before its making has left behind ([`Ripe`]) has
/// no such lists: pieces are cut from those first.
fn ahead() -> usize {
    static AHEAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *AHEAD.get_or_init(|| std::env::var("VICTORY_RIPE_BLOCKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// Submissions begun and finished ([`crate::host::submissions`]), and how
/// many blocks to make ahead (0: every block is ripe at once).
#[derive(Clone, Copy)]
struct Ripe {
    started: u64,
    finished: u64,
    ahead: usize,
}

impl Ripe {
    #[cfg(test)]
    const ALL: Ripe = Ripe { started: 0, finished: 0, ahead: 0 };

    fn now() -> Ripe {
        let (started, finished) = crate::host::submissions();
        // Not more than are kept ([`room`]): they would go and be made again.
        Ripe { started, finished, ahead: ahead().min(SPARES.load(Ordering::Relaxed)) }
    }

    fn is<B>(self, block: &Block<B>) -> bool {
        self.ahead == 0 || block.made <= self.finished
    }
}

/// Pieces cut from blocks that were not ripe, for want of a ripe one.
static UNRIPE: AtomicU64 = AtomicU64::new(0);

/// The free ranges of a block: start and length, never two that touch.
struct Ranges {
    spans: BTreeMap<u64, u64>,
    // Sum of spans, maintained by the same cut/merge operations. Budget
    // queries scan blocks, not every fragmented range or COM reference.
    bytes: u64,
}

impl Ranges {
    fn new(size: u64) -> Ranges {
        Ranges { spans: BTreeMap::from([(0, size)]), bytes: size }
    }

    /// The lowest place for `len` bytes at a multiple of `align`.
    fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        self.take_from(len, align, 0)
    }

    fn take_from(&mut self, len: u64, align: u64, floor: u64) -> Option<u64> {
        let (start, size, at) = self.spans.iter().find_map(|(&start, &size)| {
            let at = start.max(floor).checked_next_multiple_of(align)?;
            (at + len <= start + size).then_some((start, size, at))
        })?;
        self.spans.remove(&start);
        if at > start {
            self.spans.insert(start, at - start);
        }
        if at + len < start + size {
            self.spans.insert(at + len, start + size - at - len);
        }
        self.bytes -= len;
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        self.bytes += len;
        if let Some((&before, &size)) = self.spans.range(..start).next_back()
            && before + size == start
        {
            self.spans.remove(&before);
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.spans.remove(&(start + len)) {
            len += size;
        }
        self.spans.insert(start, len);
    }

    fn whole(&self, size: u64) -> bool {
        self.spans.get(&0) == Some(&size)
    }

    // Authoritative currently reusable bytes, but only for blocks with
    // an aligned contiguous fit. Resting ranges are not in this map.
    fn fitting_free(&self, len: u64, align: u64) -> Option<u64> {
        self.spans.iter().any(|(&start, &size)| start.checked_next_multiple_of(align)
            .is_some_and(|at| at + len <= start + size)).then_some(self.bytes)
    }
}

/// A part of a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Piece {
    block: usize,
    start: u64,
    len: u64,
}

struct Block<B> {
    memory: B,
    free: Ranges,
    /// The end of the highest piece ever taken: above it the memory is as
    /// it was made (zeros).
    used_to: u64,
    /// The newest submission begun when it was made ([`Ripe`]).
    made: u64,
    /// When that was (ms).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    since: u64,
}

struct Pool<B> {
    /// `None`: a block let go, its place to be used again.
    blocks: Vec<Option<Block<B>>>,
    // Changes whenever a backing enters or leaves the pool. A free-byte
    // observation from an earlier topology cannot credit a later one.
    backing_revision: u64,
    /// Pieces given back, and when each may be used again.
    resting: VecDeque<(u64, u64, Piece)>,
    /// Next return to inspect during a bounded commitment recovery scan.
    recovery_cursor: usize,
    /// The empty blocks it was last told to keep, and the most it keeps.
    spare: usize,
    most: usize,
    retry_growth_at: u64,
    staging: bool,
    // A bounded sweep or a return without a sweep left idle owners to
    // reconsider under the current spare policy.
    trim_pending: bool,
    // Capped native heap classes count detached owners and reserved
    // in-flight creations until release or insertion into blocks.
    // The shared counter lives outside the mutex.
    retiring: Option<&'static AtomicUsize>,
}

/// A policy refusal did not ask the driver for backing. It must not
/// start a native allocation failure cooldown for the whole pool.
pub(crate) enum Growth<B> {
    Made(B),
    Deferred,
    Failed,
}

impl<B> From<Option<B>> for Growth<B> {
    fn from(value: Option<B>) -> Self {
        value.map_or(Self::Failed, Self::Made)
    }
}

impl<B: Clone> Pool<B> {
    const fn new(most: usize) -> Pool<B> {
        Self::with_kind(most, false)
    }

    const fn with_kind(most: usize, staging: bool) -> Self {
        Pool { blocks: Vec::new(), backing_revision: 0, resting: VecDeque::new(), recovery_cursor: 0,
            spare: 0, most, retry_growth_at: 0, staging, trim_pending: false, retiring: None }
    }

    const fn new_native(retiring: &'static AtomicUsize) -> Self {
        let mut pool = Self::new(0);
        pool.retiring = Some(retiring);
        pool
    }

    const fn new_staging() -> Self {
        Self::with_kind(STAGING_KEPT, true)
    }

    fn published_spares(&self) -> usize {
        if self.staging { STAGING_SPARES.load(Ordering::Relaxed) }
        else { SPARES.load(Ordering::Relaxed) }
    }

    /// A piece of `len` bytes and the memory it lies in, and whether that
    /// part was ever used before; `make` makes a block when none has room.
    #[cfg(test)]
    fn take(&mut self, len: u64, align: u64, now: u64, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_ripe(len, align, now, Ripe::ALL, make)
    }

    /// Reuse only a fence/age-qualified existing block. An intentional
    /// refusal to grow must not start the ordinary pool's OOM cooldown.
    fn take_existing(&mut self, len: u64, align: u64, now: u64, finished: u64) -> Option<(Piece, B, bool)> {
        // A reuse-only staging request may occupy a whole existing
        // block. The ordinary growth path retains its half-block limit.
        let max = if self.staging { BLOCK } else { BLOCK / 2 };
        if len == 0 || len > max || !align.is_power_of_two() || align > BLOCK {
            return None;
        }
        // Apply return watermarks before taking a piece. Trimming here
        // could release the only suitable block just before this handout.
        if self.mature_returns(now, finished) {
            self.trim_pending = true;
        }
        self.cut_existing(len, align)
    }

    fn cut_existing(&mut self, len: u64, align: u64) -> Option<(Piece, B, bool)> {
        if self.staging {
            // Adapt Hydra's fullest-fitting block policy (GPL-3.0,
            // ToLIManl/VIctory-Hydra @ 60d36c72792e60643b6905947444af4ea98c0c58,
            // pool.rs Pool::cut). Derive fullness from the exact free map,
            // not a duplicate held-byte ledger or an allocated sort.
            // Preserve larger contiguous ranges for required reuse-only
            // uploads, and leave whole owners available for retirement.
            let mut best: Option<(usize, u64)> = None;
            for (i, block) in self.blocks.iter().enumerate() {
                let Some(block) = block else { continue; };
                let Some(free) = block.free.fitting_free(len, align) else { continue; };
                if best.is_none_or(|(_, previous)| free < previous) {
                    best = Some((i, free));
                    // No fitting block can have fewer than len free bytes.
                    if free == len { break; }
                }
            }
            let (i, _) = best?;
            return Self::cut_block(i, self.blocks[i].as_mut()?, len, align);
        }
        self.blocks.iter_mut().enumerate().find_map(|(i, slot)|
            Self::cut_block(i, slot.as_mut()?, len, align))
    }

    fn cut_block(i: usize, block: &mut Block<B>, len: u64, align: u64) -> Option<(Piece, B, bool)> {
        let start = block.free.take(len, align)?;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    /// Placed buffers must not alias an older resource without a barrier.
    /// Use only never-issued bytes, and retire whole empty blocks.
    #[cfg(test)]
    fn take_fresh(&mut self, len: u64, align: u64, now: u64, limit: usize, mut make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        self.take_fresh_with(len, align, now, limit, || make().into())
    }

    #[cfg(test)]
    fn take_fresh_with(&mut self, len: u64, align: u64, now: u64, limit: usize, make: impl FnMut() -> Growth<B>) -> Option<(Piece, B, bool)> {
        if !fresh_args_valid(len, align) { return None; }
        self.mature_returns(now, crate::host::submissions().1);
        let found = self.cut_fresh(len, align);
        self.trim_empty(0, true);
        if found.is_some() { return found; }
        self.take_fresh_reclaimed(len, align, now, limit, make)
    }

    #[cfg(test)]
    fn take_fresh_reclaimed(&mut self, len: u64, align: u64, now: u64, limit: usize, mut make: impl FnMut() -> Growth<B>) -> Option<(Piece, B, bool)> {
        if !fresh_args_valid(len, align) { return None; }
        if let Some(found) = self.cut_fresh(len, align) { return Some(found); }
        if self.charged_blocks() >= limit { return None; }
        let memory = self.grow(now, &mut make)?;
        Some(self.add_fresh(memory, len, align))
    }

    fn cut_fresh(&mut self, len: u64, align: u64) -> Option<(Piece, B, bool)> {
        // Use an already live/resting backing before keeping a wholly
        // idle one alive. In either case the floor excludes every byte
        // previously offered to CreatePlacedResource.
        let (i, start) = self.cut_fresh_pass(len, align, true)
            .or_else(|| self.cut_fresh_pass(len, align, false))?;
        let b = self.blocks[i].as_mut()?;
        b.used_to = start + len;
        Some((Piece { block: i, start, len }, b.memory.clone(), false))
    }

    fn cut_fresh_pass(&mut self, len: u64, align: u64, live_only: bool) -> Option<(usize, u64)> {
        self.blocks.iter_mut().enumerate().find_map(|(i, b)| {
            let b = b.as_mut()?;
            if live_only && b.free.whole(BLOCK) { return None; }
            Some((i, b.free.take_from(len, align, b.used_to)?))
        })
    }

    fn add_fresh(&mut self, memory: B, len: u64, align: u64) -> (Piece, B, bool) {
        let i = self.add(memory, crate::host::submissions().0);
        let b = self.blocks[i].as_mut().expect("new native heap");
        let start = b.free.take(len, align).expect("validated native footprint");
        b.used_to = start + len;
        (Piece { block: i, start, len }, b.memory.clone(), false)
    }
    /// A cheap lower-bound admission check before asking the driver for the
    /// exact footprint. Released holes cannot be used in a live native heap.
    fn fresh_room(&self, width: u64, now: u64, limit: usize) -> bool {
        if width == 0 || width > BLOCK / 2 { return false; }
        self.blocks.iter().flatten().any(|b| BLOCK.saturating_sub(b.used_to) >= width)
            || (self.charged_blocks() < limit && now >= self.retry_growth_at)
    }

    #[cfg(test)]
    fn may_take_fresh(&mut self, width: u64, now: u64, limit: usize) -> bool {
        if width == 0 || width > BLOCK / 2 { return false; }
        if self.fresh_room(width, now, limit) { return true; }
        self.reclaim(now, 0, true);
        self.fresh_room(width, now, limit)
    }

    #[cfg(test)]
    fn take_fresh_query(&mut self, width: u64, now: u64, limit: usize, query: impl FnOnce() -> Option<(u64, u64)>, make: impl FnMut() -> Option<B>) -> Option<(Piece, B, bool)> {
        if !self.may_take_fresh(width, now, limit) { return None; }
        let (len, align) = query()?;
        self.take_fresh(len, align, now, limit, make)
    }

    /// The same from a block that is ripe, if one has room; `make` makes one
    /// ahead too, when few are empty.
    #[cfg(test)]
    fn take_ripe(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        self.take_ripe_with(len, align, now, ripe, || make().into())
    }

    #[cfg(test)]
    fn take_ripe_with(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        make: impl FnMut() -> Growth<B>,
    ) -> Option<(Piece, B, bool)> {
        // With blocks made ahead, what would be an allocation of its own (and
        // new when the card first reads it) lies in one of those too.
        if len == 0 || len > if ripe.ahead > 0 { BLOCK } else { BLOCK / 2 } {
            return None;
        }
        // At zero spare budget a staging allocation must still be able
        // to take a completed idle block rather than drop it and grow
        // a new one. Collect returns first; trim after the handout has
        // made that block live. Texture ripening keeps its old policy.
        if self.staging {
            let matured = self.mature_returns(now, crate::host::submissions().1);
            let found = self.take_ripe_reclaimed(len, align, now, ripe, make);
            self.trim_empty(self.published_spares(), matured);
            found
        } else {
            self.rested(now);
            self.take_ripe_reclaimed(len, align, now, ripe, make)
        }
    }

    fn take_ripe_reclaimed(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        ripe: Ripe,
        mut make: impl FnMut() -> Growth<B>,
    ) -> Option<(Piece, B, bool)> {
        if len == 0 || len > if ripe.ahead > 0 { BLOCK } else { BLOCK / 2 } {
            return None;
        }
        let mut found = None;
        for (i, block) in self.blocks.iter_mut().enumerate() {
            if let Some(block) = block
                && ripe.is(block)
                && let Some(start) = block.free.take(len, align)
            {
                found = Some((i, start));
                break;
            }
        }
        if found.is_none() && ripe.ahead > 0 {
            // The one that has been there the longest.
            let mut unripe: Vec<(u64, usize)> =
                self.blocks.iter().enumerate().filter_map(|(i, b)| Some((b.as_ref()?.made, i))).collect();
            unripe.sort_unstable();
            found = unripe.into_iter().find_map(|(_, i)| Some((i, self.blocks[i].as_mut()?.free.take(len, align)?)));
        }
        // A failed 64 MiB block must not trigger another driver call for each
        // small texture. Existing free ranges remain usable during backoff.
        let (i, start) = match found {
            Some(found) => found,
            None => {
                let memory = self.grow(now, &mut make)?;
                let i = self.add(memory, ripe.started);
                (i, self.blocks[i].as_mut()?.free.take(len, align)?)
            }
        };
        if ripe.ahead > 0 {
            if !ripe.is(self.blocks[i].as_ref()?) {
                let n = UNRIPE.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::info!("textures cut from blocks made while lists ran that still run: {n}");
                }
            }
            let empty = self.blocks.iter().flatten().filter(|b| b.free.whole(BLOCK)).count();
            if empty < ripe.ahead
                && let Some(memory) = self.grow(now, &mut make)
            {
                self.add(memory, ripe.started);
            }
        }
        let block = self.blocks[i].as_mut()?;
        let again = start < block.used_to;
        block.used_to = block.used_to.max(start + len);
        Some((Piece { block: i, start, len }, block.memory.clone(), again))
    }

    fn grow(&mut self, now: u64, make: &mut impl FnMut() -> Growth<B>) -> Option<B> {
        if now < self.retry_growth_at {
            return None;
        }
        match make() {
            Growth::Made(block) => Some(block),
            Growth::Deferred => None,
            Growth::Failed => {
                self.retry_growth_at = now.saturating_add(500);
                None
            }
        }
    }

    fn add(&mut self, memory: B, made: u64) -> usize {
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[i] = Some(Block { memory, free: Ranges::new(BLOCK), used_to: 0, made, since: crate::host::now_ms() });
        self.backing_revision = self.backing_revision.wrapping_add(1);
        i
    }

    #[cfg(test)]
    fn give(&mut self, piece: Piece, now: u64) {
        self.give_after(piece, now, 0);
    }

    fn give_after(&mut self, piece: Piece, now: u64, submission: u64) {
        self.resting.push_back((now.saturating_add(REST), submission, piece));
    }

    // The caller owns this exact private upload range and has observed
    // its last native reader complete. No ordinary submission can name
    // it, so neither an unrelated watermark nor the resting delay is
    // needed. Keep the block's used_to history for the next handout.
    fn give_completed_private(&mut self, piece: Piece) {
        let block = self.blocks[piece.block].as_mut().expect("live private staging block");
        block.free.give(piece.start, piece.len);
        // A private completion bypasses the ordinary resting queue.
        // Preserve the whole-idle sweep trigger for the next allocator
        // or completion tick, without retiring backing from this return.
        self.trim_pending |= block.free.whole(BLOCK);
    }

    /// Makes the pieces that rested long enough free, and lets go of empty
    /// blocks past [`SPARE`].
    #[cfg(test)]
    fn rested(&mut self, now: u64) {
        self.reclaim(now, self.published_spares(), false);
    }

    #[cfg(test)]
    fn reclaim(&mut self, now: u64, limit: usize, sweep: bool) {
        self.reclaim_at(now, crate::host::submissions().1, limit, sweep);
    }

    fn completion_limit(&self, now: u64) -> Option<usize> {
        let limit = if self.staging { self.published_spares() } else { self.spare };
        (limit < self.spare || self.trim_pending
            || self.resting.front().is_some_and(|&(ready, _, _)| ready <= now))
            .then_some(limit)
    }

    #[cfg(test)]
    fn completed_at(&mut self, now: u64, finished: u64) {
        if let Some(limit) = self.completion_limit(now) {
            self.reclaim_at(now, finished, limit, false);
        }
    }

    #[cfg(test)]
    fn reclaim_at(&mut self, now: u64, finished: u64, limit: usize, sweep: bool) {
        let any = self.mature_returns(now, finished);
        self.trim_empty(limit, sweep || any);
    }

    #[cfg(test)]
    fn trim_empty(&mut self, limit: usize, sweep: bool) {
        self.detach_excess(limit, sweep).release(self.staging);
        while self.trim_pending {
            self.detach_excess(limit, false).release(self.staging);
        }
    }

    // Detach only whole idle owners. Keep the remainder in the
    // pool if the stack batch is full; the next allocation/completion/
    // budget sweep observes pending even with no newly matured returns.
    fn detach_excess(&mut self, limit: usize, sweep: bool) -> PoolRetirement<B> {
        let mut retired = PoolRetirement::new();
        let most = limit.min(self.most);
        let previous = std::mem::replace(&mut self.spare, most);
        if !(sweep || most < previous || self.trim_pending) {
            return retired;
        }
        self.trim_pending = false;
        let mut spare = 0;
        for slot in &mut self.blocks {
            if !slot.as_ref().is_some_and(|b| b.free.whole(BLOCK)) { continue; }
            if spare < most {
                spare += 1;
            } else if retired.len == retired.owners.len() {
                self.trim_pending = true;
                break;
            } else {
                retired.owners[retired.len] = Some(slot.take().expect("whole idle block").memory);
                retired.len += 1;
            }
        }
        if retired.len != 0 {
            self.backing_revision = self.backing_revision.wrapping_add(1);
        }
        retired.charge(self.retiring);
        retired
    }

    fn mature_returns(&mut self, now: u64, finished: u64) -> bool {
        self.recovery_cursor = 0;
        let mut any = false;
        // Returns can have different submission watermarks. A not-yet-safe
        // older range must not prevent an independent ready range being used.
        // Time is sampled under the pool lock on return, so the unaged
        // suffix is ordered. Move pending returns behind the original
        // entries without a temporary allocation, then restore their order.
        let mut pending = 0;
        for _ in 0..self.resting.len() {
            let Some(&(ready, _, _)) = self.resting.front() else { break; };
            if ready > now { break; }
            let (ready, submission, piece) = self.resting.pop_front().expect("examined return");
            if submission > finished {
                self.resting.push_back((ready, submission, piece));
                pending += 1;
                continue;
            }
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                any |= block.free.whole(BLOCK);
            }
        }
        self.resting.rotate_right(pending);
        any
    }

    // No forced fence progress or growth. Return one exact whole owner
    // to be destroyed outside the allocator mutex.
    fn take_idle_for_recovery(&mut self, now: u64, finished: u64) -> Option<B> {
        // Avoid allocating a temporary pending vector while recovering
        // from commitment exhaustion. Preserve the age order and resume
        // past a prefix whose submissions have yet to finish.
        let mut index = self.recovery_cursor;
        for _ in 0..256 {
            let Some(&(_, submission, _)) = self.resting.get(index).filter(|entry| entry.0 <= now) else {
                index = 0;
                break;
            };
            if submission > finished {
                index += 1;
                continue;
            }
            let (_, _, piece) = self.resting.remove(index).expect("examined return");
            if let Some(block) = self.blocks[piece.block].as_mut() {
                block.free.give(piece.start, piece.len);
                // Recovery detaches at most one owner. If this scan
                // matures several whole blocks, the ordinary completion
                // sweep must still see the remainder even with no
                // resting entries left to trigger it.
                self.trim_pending |= block.free.whole(BLOCK);
            }
        }
        self.recovery_cursor = if index < self.resting.len() { index } else { 0 };
        let slot = self.blocks.iter_mut().find(|b| b.as_ref().is_some_and(|b| b.free.whole(BLOCK)))?;
        let owner = slot.take()?.memory;
        self.backing_revision = self.backing_revision.wrapping_add(1);
        Some(owner)
    }

    fn blocks(&self) -> usize {
        self.blocks.iter().flatten().count()
    }

    fn reusable_bytes(&self) -> u64 {
        self.blocks.iter().flatten().map(|b| b.free.bytes).sum()
    }

    fn budget_credit_before_sample(&self) -> TextureCredit {
        TextureCredit { backing_revision: self.backing_revision, bytes: self.reusable_bytes() }
    }

    fn budget_credit_after_sample(&self, before: TextureCredit) -> u64 {
        // No new backing can be credited against a pre-growth DXGI
        // sample; equal counts of blocks do not prove equal identities.
        if before.backing_revision != self.backing_revision { return 0; }
        // Also exclude any free bytes consumed since the sample began.
        // A newly returned range can be counted in the next observation.
        before.bytes.min(self.reusable_bytes())
    }

    fn charged_blocks(&self) -> usize {
        self.blocks() + self.retiring.map_or(0, |n| n.load(Ordering::Acquire))
    }
}

// Only owner handles, no new backing or scratch heap allocation. The
// detached buffers cannot be handed out by the allocator. OS commitment
// admission is invalidated after native release, never credited by size.
struct PoolRetirement<B> {
    owners: [Option<B>; 8],
    len: usize,
    charged: Option<&'static AtomicUsize>,
}

impl<B> PoolRetirement<B> {
    fn new() -> Self {
        Self { owners: std::array::from_fn(|_| None), len: 0, charged: None }
    }

    // Called while the owning pool mutex is held, before exposing the
    // vacant logical slots. Count only the pool's own native references.
    fn charge(&mut self, counter: Option<&'static AtomicUsize>) {
        if self.len == 0 { return; }
        if let Some(counter) = counter {
            counter.fetch_add(self.len, Ordering::AcqRel);
            self.charged = Some(counter);
        }
    }

    fn one(owner: B, counter: Option<&'static AtomicUsize>) -> Self {
        let mut batch = Self::new();
        batch.owners[0] = Some(owner);
        batch.len = 1;
        batch.charge(counter);
        batch
    }

    fn release(self, nonlocal: bool) -> usize {
        let removed = self.len;
        let charged = self.charged;
        drop(self);
        if nonlocal && removed != 0 { crate::residency::note_host_commit_changed(); }
        if let Some(counter) = charged { counter.fetch_sub(removed, Ordering::AcqRel); }
        removed
    }
}

fn fresh_args_valid(len: u64, align: u64) -> bool {
    len != 0 && len <= BLOCK / 2 && align.is_power_of_two() && align <= BLOCK
}

/// Apply the ordinary return and spare policy before an allocation. If
/// there is backing to retire, release it before this caller may grow a
/// replacement. Reacquire the lock and let the caller inspect current
/// ranges/capacity; no pre-unlock piece or growth decision is retained.
fn reclaim_for_allocation<'a, B: Clone>(pool: &'a Mutex<Pool<B>>,
    clock: impl FnOnce() -> (u64, u64), budget: Option<usize>, nonlocal: bool,
    skip: impl FnOnce(&Pool<B>, u64) -> bool) -> std::sync::MutexGuard<'a, Pool<B>> {
    let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
    let (tick, finished) = clock();
    if skip(&p, tick) { return p; }
    let matured = p.mature_returns(tick, finished);
    let limit = budget.unwrap_or_else(|| p.published_spares());
    let retired = p.detach_excess(limit, budget.is_some() || matured);
    if retired.len == 0 { return p; }
    drop(p);
    retired.release(nonlocal);
    pool.lock().unwrap_or_else(|e| e.into_inner())
}

fn may_take_fresh_from<B: Clone>(pool: &Mutex<Pool<B>>, width: u64, limit: usize,
    clock: impl Fn() -> (u64, u64), nonlocal: bool) -> bool {
    if width == 0 || width > BLOCK / 2 { return false; }
    let p = reclaim_for_allocation(pool, &clock, Some(0), nonlocal,
        |p, tick| p.fresh_room(width, tick, limit));
    p.fresh_room(width, clock().0, limit)
}

fn take_fresh_from<B: Clone>(pool: &Mutex<Pool<B>>, len: u64, align: u64, limit: usize,
    clock: impl Fn() -> (u64, u64), nonlocal: bool, make: impl FnOnce() -> Growth<B>) -> Option<(Piece, B, bool)> {
    if !fresh_args_valid(len, align) { return None; }
    let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
    let (tick, finished) = clock();
    p.mature_returns(tick, finished);
    // Reserve a never-issued tail before the zero-spare sweep. An idle
    // heap may have an untouched tail that requires no alias barrier;
    // destroying it before this handout needlessly commits a new heap.
    // The reserved piece prevents detachment of its exact backing.
    let found = p.cut_fresh(len, align);
    let retired = p.detach_excess(0, true);
    if retired.len != 0 {
        drop(p);
        retired.release(nonlocal);
        if found.is_some() { return found; }
        // Other callers may have supplied a tail while Release ran.
        p = pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(found) = p.cut_fresh(len, align) { return Some(found); }
    } else if found.is_some() {
        return found;
    }
    if p.charged_blocks() >= limit || clock().0 < p.retry_growth_at { return None; }

    // Adapt the unlock-before-native-growth policy from
    // ToLIManl/VIctory-Hydra (GPL-3.0) @ 60d36c72792e60643b6905947444af4ea98c0c58,
    // crates/victory-gpu/src/pool.rs take_from_with_growth. Unlike that
    // uncapped allocator, reserve a slot in the existing unlinked-owner
    // counter before unlock. No range or heap identity is promised yet.
    let slot = NativeGrowthSlot::reserve(p.retiring);
    drop(p);
    let mut growth = make();
    let taken = {
        let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(&growth, Growth::Failed) {
            p.retry_growth_at = p.retry_growth_at.max(clock().0.saturating_add(500));
        }
        // A concurrent creator may have supplied a never-issued tail.
        // Use it even after refusal/failure; no old hole is eligible.
        if let Some(found) = p.cut_fresh(len, align) {
            Some(found)
        } else if let Growth::Made(memory) = std::mem::replace(&mut growth, Growth::Deferred) {
            let found = p.add_fresh(memory, len, align);
            // Transfer the reserved slot to the linked owner while
            // still serialized with every other growth decision.
            drop(slot);
            return Some(found);
        } else {
            None
        }
    };
    if let Growth::Made(memory) = growth {
        // Keep the slot charged until the redundant owner is released.
        drop(memory);
        if nonlocal { crate::residency::note_host_commit_changed(); }
    }
    drop(slot);
    taken
}

// Shares the existing per-class detached-owner counter; the caller
// reserves while holding the pool lock, and either transfers it under
// that lock or releases the native owner before dropping the slot.
struct NativeGrowthSlot(Option<&'static AtomicUsize>);

impl NativeGrowthSlot {
    fn reserve(counter: Option<&'static AtomicUsize>) -> Self {
        if let Some(counter) = counter { counter.fetch_add(1, Ordering::AcqRel); }
        Self(counter)
    }
}

impl Drop for NativeGrowthSlot {
    fn drop(&mut self) {
        if let Some(counter) = self.0 { counter.fetch_sub(1, Ordering::AcqRel); }
    }
}

/// Staging is one permanently mapped buffer per block, so its fence/age
/// qualified slices may be reused without placed-resource alias barriers.
/// Do not hold the pool mutex across native upload creation or mapping.
fn take_staging<B: Clone>(pool: &Mutex<Pool<B>>, len: u64,
    clock: impl Fn() -> (u64, u64), make: impl FnOnce() -> Growth<B>) -> Option<(Piece, B, bool)> {
    const ALIGN: u64 = 512;
    if len == 0 || len > BLOCK / 2 { return None; }
    let (found, backoff, retired) = {
        let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
        let (tick, finished) = clock();
        let matured = p.mature_returns(tick, finished);
        let found = p.cut_existing(len, ALIGN);
        let limit = p.published_spares();
        let retired = p.detach_excess(limit, matured);
        (found, tick < p.retry_growth_at, retired)
    };
    retired.release(true);
    if found.is_some() { return found; }
    if backoff { return None; }
    // Actual commit reservation remains at the native allocation boundary.
    // Concurrent callers may grow independently; no capacity is promised
    // until a block or an existing completed slice is handed out.
    let mut growth = make();
    let (taken, retired) = {
        let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
        let (tick, finished) = clock();
        if matches!(&growth, Growth::Failed) {
            p.retry_growth_at = p.retry_growth_at.max(tick.saturating_add(500));
        }
        let matured = p.mature_returns(tick, finished);
        // A return or another growth may have supplied room while the
        // driver ran. Reuse it, rather than retain redundant 64 MiB
        // backing. The unused new owner is dropped after releasing p.
        let mut found = p.cut_existing(len, ALIGN);
        if found.is_none() && let Growth::Made(memory) = std::mem::replace(&mut growth, Growth::Deferred) {
            let i = p.add(memory, crate::host::submissions().0);
            let block = p.blocks[i].as_mut().expect("new staging block");
            let start = block.free.take(len, ALIGN).expect("validated staging range");
            block.used_to = start + len;
            found = Some((Piece { block: i, start, len }, block.memory.clone(), false));
        }
        let limit = p.published_spares();
        let retired = p.detach_excess(limit, matured);
        (found, retired)
    };
    retired.release(true);
    if let Growth::Made(memory) = growth {
        drop(memory);
        crate::residency::note_host_commit_changed();
    }
    taken
}

#[test]
fn cpu_b196_staging_growth_rechecks_completed_ranges_without_pool_lock() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    #[derive(Clone)]
    struct Owner(u8, Option<Arc<AtomicUsize>>);
    impl Drop for Owner {
        fn drop(&mut self) {
            if let Some(count) = &self.1 { count.fetch_add(1, Ordering::Relaxed); }
        }
    }
    let pool = Mutex::new(Pool::new_staging());
    let len = BLOCK / 2;
    let (first, _, _) = take_staging(&pool, len, || (0, 0),
        || Growth::Made(Owner(1, None))).unwrap();
    let (second, _, _) = take_staging(&pool, len, || (0, 0),
        || panic!("existing staging must be used")).unwrap();
    let dropped = Arc::new(AtomicUsize::new(0));
    let (reused, owner, again) = take_staging(&pool, len, || (REST, 7), || {
        let mut locked = pool.try_lock().expect("native growth must not own the allocator lock");
        locked.give_after(first, 0, 7);
        locked.give_after(second, 0, 8);
        Growth::Made(Owner(2, Some(dropped.clone())))
    }).unwrap();
    assert_eq!((reused, owner.0, again), (first, 1, true));
    assert_eq!(dropped.load(Ordering::Relaxed), 1);
    assert_eq!(pool.lock().unwrap().blocks(), 1);
    assert!(take_staging(&pool, len, || (REST, 7), || Growth::Deferred).is_none());
    assert_eq!(pool.lock().unwrap().retry_growth_at, 0);
    let (ready, owner, _) = take_staging(&pool, len, || (REST, 8),
        || panic!("completed slice must be reused")).unwrap();
    assert_eq!((ready, owner.0), (second, 1));
}

#[test]
fn cpu_b203_staging_fullest_fit_preserves_large_required_source() {
    const MIB: u64 = 1 << 20;
    let pool = Mutex::new(Pool::<u8>::new_staging());
    {
        let mut p = pool.lock().unwrap();
        p.add(1, 0);
        let (_, owner, _) = p.take_existing(24 * MIB, 512, 0, 0).unwrap();
        assert_eq!(owner, 1); // 40 MiB free in earlier block.
        p.add(2, 0);
        let (busy, owner, _) = p.take_existing(54 * MIB, 512, 0, 0).unwrap();
        assert_eq!(owner, 2); // 10 MiB free in later block.
        p.give_after(busy, 0, 7);
        // Resting bytes must count as unavailable until both proofs land.
    }
    let (small, owner, again) = take_staging(&pool, 8 * MIB, || (REST, 6),
        || panic!("completed range fits")).unwrap();
    assert_eq!((small.block, small.start, owner, again), (1, 54 * MIB, 2, false));
    // Old first-partial-fit spent 8 MiB of the earlier block, leaving
    // just 32 MiB there and forcing a 33 MiB exact committed fallback.
    let mut p = pool.lock().unwrap();
    let (large, owner, again) = p.take_existing(33 * MIB, 512, REST, 6).unwrap();
    assert_eq!((large.block, large.start, owner, again), (0, 24 * MIB, 1, false));
    assert_eq!(p.blocks(), 2);
    // After exact completion, the old 54 MiB range becomes reusable.
    let (landed, owner, again) = p.take_existing(54 * MIB, 512, REST, 7).unwrap();
    assert_eq!((landed.block, landed.start, owner, again), (1, 0, 2, true));
    assert_eq!(p.blocks(), 2);
}

#[test]
fn cpu_b203_staging_fullest_fit_requires_contiguous_alignment() {
    let mut p = Pool::new_staging();
    p.add(1u8, 0);
    p.add(2u8, 0);
    p.add(3u8, 0);
    // The fullest block has enough total free bytes, but neither range
    // fits the alignment/length. Never combine noncontiguous bytes.
    p.blocks[0].as_mut().unwrap().free = Ranges { spans: BTreeMap::from([(512, 4096), (8192, 2048)]), bytes: 6144 };
    p.blocks[0].as_mut().unwrap().used_to = BLOCK;
    for i in 1..=2 {
        let b = p.blocks[i].as_mut().unwrap();
        b.free = Ranges { spans: BTreeMap::from([(4096, 8192)]), bytes: 8192 };
        b.used_to = BLOCK;
    }
    let (piece, owner, again) = p.take_existing(4096, 4096, 0, 0).unwrap();
    assert_eq!((piece.block, piece.start, owner, again), (1, 4096, 2, true));
    // Equal qualifying fullness retains stable index order, and the
    // next exact-size fit consumes the remainder in the same block.
    let (piece, owner, again) = p.take_existing(4096, 4096, 0, 0).unwrap();
    assert_eq!((piece.block, piece.start, owner, again), (1, 8192, 2, true));
    let (piece, owner, _) = p.take_existing(4096, 4096, 0, 0).unwrap();
    assert_eq!((piece.block, owner), (2, 3));
}

#[test]
fn cpu_b196_staging_packs_live_block_before_empty_backing() {
    let mut p = Pool::new_staging();
    p.add(1u8, 0);
    p.add(2u8, 0);
    // Keep a live second block with a valid half remaining. No range
    // from the first block has ever been handed out.
    let block = p.blocks[1].as_mut().unwrap();
    let len = BLOCK / 2;
    assert_eq!(block.free.take(len, 512), Some(0));
    block.used_to = len;
    let pool = Mutex::new(p);
    let (piece, backing, again) = take_staging(&pool, len, || (0, 0),
        || panic!("existing capacity")).unwrap();
    assert_eq!((piece.block, piece.start, backing, again), (1, len, 2, false));
    assert_eq!(try_retire_idle_backing(&pool, 0, 0), BLOCK);
    assert_eq!(pool.lock().unwrap().blocks(), 1);
}

#[test]
fn cpu_b199_staging_trim_releases_outside_lock_and_resumes() {
    use std::sync::Arc;
    // Tests are selected serially; restore the production policy on exit.
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) { STAGING_SPARES.store(self.0, Ordering::Relaxed); }
    }
    let _restore = Restore(STAGING_SPARES.swap(0, Ordering::Relaxed));
    #[derive(Clone)]
    struct Owner(usize, Option<Arc<dyn Fn()>>);
    impl Drop for Owner {
        fn drop(&mut self) {
            if let Some(release) = &self.1 { release(); }
        }
    }
    let pool = Arc::new(Mutex::new(Pool::<Owner>::new_staging()));
    let released = Arc::new(AtomicUsize::new(0));
    let probe = |id| {
        let weak = Arc::downgrade(&pool);
        let released = released.clone();
        Owner(id, Some(Arc::new(move || {
            let Some(pool) = weak.upgrade() else { return; };
            let locked = pool.try_lock().expect("staging release must not own the pool lock");
            assert!(!locked.blocks.iter().flatten().any(|b| b.memory.0 == id));
            assert_eq!(released.fetch_or(1 << id, Ordering::Relaxed) & (1 << id), 0);
        })))
    };
    {
        let mut p = pool.lock().unwrap();
        p.spare = 8;
        p.add(Owner(0, None), 0);
        let live = p.blocks[0].as_mut().unwrap();
        assert_eq!(live.free.take(BLOCK / 2, 512), Some(0));
        live.used_to = BLOCK / 2;
        p.add(probe(1), 0);
        let pending = p.blocks[1].as_mut().unwrap();
        assert_eq!(pending.free.take(512, 512), Some(0));
        p.give_after(Piece { block: 1, start: 0, len: 512 }, 0, 7);
        for id in 2..=10 { p.add(probe(id), 0); }
    }
    let (piece, owner, _) = take_staging(&pool, BLOCK / 2, || (REST, 6),
        || panic!("live staging has room")).unwrap();
    assert_eq!((piece.block, piece.start, owner.0), (0, BLOCK / 2, 0));
    assert_eq!(released.load(Ordering::Relaxed), 0b11_1111_1100);
    assert!(pool.lock().unwrap().trim_pending);
    assert_eq!(try_sweep_pool(&pool, REST, 6, None, true), 1);
    assert_eq!(released.load(Ordering::Relaxed), 0b111_1111_1100);
    assert!(!pool.lock().unwrap().trim_pending);
    assert_eq!(try_sweep_pool(&pool, REST, 7, None, true), 1);
    assert_eq!(released.load(Ordering::Relaxed), 0b111_1111_1110);
    assert_eq!(pool.lock().unwrap().blocks(), 1);

    // Exercise the second allocation pass: another caller supplies
    // completed backing during native growth. Drop both the surplus idle
    // owner and the redundant new native owner outside the lock.
    let (piece, owner, _) = take_staging(&pool, BLOCK / 2, || (REST, 7), || {
        let mut p = pool.try_lock().expect("growth must not own the pool lock");
        p.spare = 8;
        p.add(Owner(11, None), 0);
        p.add(probe(12), 0);
        Growth::Made(probe(13))
    }).unwrap();
    assert_eq!(owner.0, 11);
    assert_eq!(piece.start, 0);
    assert_eq!(released.load(Ordering::Relaxed), 0b11_0111_1111_1110);
    assert_eq!(pool.lock().unwrap().blocks(), 2);
}

/// A mapped upload buffer's memory.
#[derive(Clone)]
struct Upload(ID3D12Resource, *mut u8);
// SAFETY: the mapping is written by the owners of its pieces, each its own.
unsafe impl Send for Upload {}

static TEXTURES: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new(SPARE_KEPT));
static STAGING: Mutex<Pool<Upload>> = Mutex::new(Pool::new_staging());
// Dedicated heap class, same allocator and completed-return mechanism.
static NATIVE_UPLOAD_RETIRING: AtomicUsize = AtomicUsize::new(0);
static NATIVE_LOCAL_RETIRING: AtomicUsize = AtomicUsize::new(0);
static NATIVE_TITLE_RETIRING: AtomicUsize = AtomicUsize::new(0);
static NATIVE_WINDOW_RETIRING: AtomicUsize = AtomicUsize::new(0);
static NATIVE_UPLOADS: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new_native(&NATIVE_UPLOAD_RETIRING));
static NATIVE_LOCALS: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new_native(&NATIVE_LOCAL_RETIRING));
static NATIVE_TITLE: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new_native(&NATIVE_TITLE_RETIRING));
// Unregistered windows and exact views must not starve registered buffers.
static NATIVE_WINDOWS: Mutex<Pool<ID3D12Heap>> = Mutex::new(Pool::new_native(&NATIVE_WINDOW_RETIRING));
// Per-class bound on pool-owned 64 MiB heaps, including reserved growth
// and detached owners until native Release returns. Not an OS residency bound
// on external COM references, committed fallback or driver retention.
const NATIVE_BUFFER_BLOCKS: usize = 2;

/// Detach only complete idle owners under the pool lock. Normal driver
/// destruction happens after unlock, so an allocator can proceed even
/// when heap teardown stalls. No asynchronous backlog or credit is
/// created. Every pool uses the same bounded stack batch.
fn try_sweep_pool<B: Clone>(pool: &Mutex<Pool<B>>, now: u64, finished: u64,
    budget: Option<usize>, nonlocal: bool) -> usize {
    let retired = {
        let Ok(mut pool) = pool.try_lock() else { return 0; };
        let Some(limit) = budget.or_else(|| pool.completion_limit(now)) else { return 0; };
        let matured = pool.mature_returns(now, finished);
        pool.detach_excess(limit, budget.is_some() || matured)
    };
    retired.release(nonlocal)
}

#[test]
fn cpu_b159_budget_sweep_drops_exact_idle_owner_outside_pool_lock() {
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
    #[derive(Clone)]
    struct Probe(Arc<dyn Fn()>);
    impl Drop for Probe { fn drop(&mut self) { (self.0)(); } }
    let pool = Arc::new(Mutex::new(Pool::<Probe>::new(0)));
    let drops = Arc::new(AtomicUsize::new(0));
    let probe = || {
        let weak = Arc::downgrade(&pool);
        let drops = drops.clone();
        Probe(Arc::new(move || {
            assert!(weak.upgrade().unwrap().try_lock().is_ok());
            drops.fetch_add(1, Ordering::Relaxed);
        }))
    };
    {
        let mut locked = pool.lock().unwrap();
        locked.add(probe(), 0);
        locked.add(probe(), 0);
        // Leave the first block with one returned, unlanded piece. Do
        // not clone its owner merely to synthesize a CPU test handout.
        let start = locked.blocks[0].as_mut().unwrap().free.take(512, 512).unwrap();
        locked.give_after(Piece { block: 0, start, len: 512 }, 0, 7);
        assert_eq!(try_sweep_pool(&pool, REST, 7, Some(0), false), 0);
    }
    assert_eq!(try_sweep_pool(&pool, REST, 6, Some(0), false), 1);
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    assert_eq!(pool.lock().unwrap().blocks(), 1);
    assert_eq!(try_sweep_pool(&pool, REST, 7, None, false), 1);
    assert_eq!(drops.load(Ordering::Relaxed), 2);
    assert_eq!(pool.lock().unwrap().blocks(), 0);
}

#[test]
fn cpu_b200_native_retirement_rechecks_capacity_and_releases_before_growth() {
    use std::sync::Arc;
    struct Backing {
        id: usize,
        on_release: Option<Box<dyn Fn()>>,
    }
    impl Drop for Backing {
        fn drop(&mut self) {
            if let Some(release) = &self.on_release { release(); }
        }
    }
    let pool = Arc::new(Mutex::new(Pool::<Arc<Backing>>::new(0)));
    let released = Arc::new(AtomicUsize::new(0));
    let weak = Arc::downgrade(&pool);
    let releases = released.clone();
    let first = Arc::new(Backing { id: 1, on_release: Some(Box::new(move || {
        let p = weak.upgrade().unwrap();
        let mut p = p.try_lock().expect("preflight release must not own the pool lock");
        assert_eq!(p.blocks(), 0);
        releases.fetch_or(1, Ordering::Relaxed);
        // Model another allocation consuming the vacated logical slot
        // during release; preflight must not reuse its earlier decision.
        let weak = weak.clone();
        let releases = releases.clone();
        let i = p.add(Arc::new(Backing { id: 2, on_release: Some(Box::new(move || {
            let p = weak.upgrade().unwrap();
            let p = p.try_lock().expect("allocation release must not own the pool lock");
            assert_eq!(p.blocks(), 0);
            releases.fetch_or(2, Ordering::Relaxed);
        })) }), 0);
        let b = p.blocks[i].as_mut().unwrap();
        assert_eq!(b.free.take(BLOCK, 512), Some(0));
        b.used_to = BLOCK;
        p.give_after(Piece { block: i, start: 0, len: BLOCK }, REST, 8);
    })) });
    {
        let mut p = pool.lock().unwrap();
        let i = p.add(first, 0);
        let b = p.blocks[i].as_mut().unwrap();
        assert_eq!(b.free.take(BLOCK, 512), Some(0));
        b.used_to = BLOCK;
        p.give_after(Piece { block: i, start: 0, len: BLOCK / 2 }, 0, 6);
        p.give_after(Piece { block: i, start: BLOCK / 2, len: BLOCK / 2 }, 0, 7);
    }
    let len = 65536;
    assert!(!may_take_fresh_from(&pool, len, 1, || (REST - 1, 7), true));
    assert!(!may_take_fresh_from(&pool, len, 1, || (REST, 6), true));
    assert_eq!(released.load(Ordering::Relaxed), 0);
    assert!(take_fresh_from(&pool, len, len, 1, || (REST, 6), true,
        || panic!("completed hole in live heap cannot be reused")).is_none());
    assert!(!may_take_fresh_from(&pool, len, 1, || (REST, 7), true));
    assert_eq!(released.load(Ordering::Relaxed), 1);
    assert!(take_fresh_from(&pool, len, len, 1, || (REST * 2, 7), true,
        || panic!("second heap still has an unfinished return")).is_none());
    let (piece, owner, again) = take_fresh_from(&pool, len, len, 1, || (REST * 2, 8), true, || {
        assert_eq!(released.load(Ordering::Relaxed), 3, "old owner must be released before growth");
        Growth::Made(Arc::new(Backing { id: 3, on_release: None }))
    }).unwrap();
    assert_eq!((piece.block, piece.start, owner.id, again), (0, 0, 3, false));
}

#[test]
fn cpu_b200_native_cap_counts_detached_owners_until_release() {
    use std::sync::Arc;
    static RETIRING: AtomicUsize = AtomicUsize::new(0);
    struct Backing(usize, Option<Box<dyn Fn()>>);
    impl Drop for Backing {
        fn drop(&mut self) {
            if let Some(release) = &self.1 { release(); }
        }
    }
    // Exercise allocation trim, periodic/completion trim, old emergency
    // trim, and failed native creation, against the actual two-block cap.
    for path in 0..4 {
        assert_eq!(RETIRING.load(Ordering::Acquire), 0);
        let pool = Arc::new(Mutex::new(Pool::<Arc<Backing>>::new_native(&RETIRING)));
        let weak = Arc::downgrade(&pool);
        let observed = Arc::new(AtomicUsize::new(0));
        let calls = observed.clone();
        let idle = Arc::new(Backing(1, Some(Box::new(move || {
            let p = weak.upgrade().unwrap();
            {
                let locked = p.try_lock().expect("native release must not hold pool mutex");
                assert_eq!(locked.blocks(), 1);
                assert_eq!(locked.charged_blocks(), NATIVE_BUFFER_BLOCKS);
                assert_eq!(RETIRING.load(Ordering::Acquire), 1);
            }
            // A genuinely unused tail can still be allocated even at cap.
            let (piece, owner, again) = take_fresh_from(&p, BLOCK / 2, 512, NATIVE_BUFFER_BLOCKS,
                || (REST, 7), true, || panic!("existing tail must remain usable")).unwrap();
            assert_eq!((piece.start, owner.0, again), (BLOCK / 2, 2, false));
            // With no remaining tail, neither preflight nor actual take
            // may grow while the detached owner is releasing.
            assert!(!may_take_fresh_from(&p, 512, NATIVE_BUFFER_BLOCKS, || (REST, 7), true));
            assert!(take_fresh_from(&p, 512, 512, NATIVE_BUFFER_BLOCKS,
                || (REST, 7), true, || panic!("native owner cap")).is_none());
            calls.fetch_add(1, Ordering::Relaxed);
        }))));
        let mut failed = None;
        {
            let mut p = pool.lock().unwrap();
            let i = p.add(Arc::new(Backing(2, None)), 0);
            let b = p.blocks[i].as_mut().unwrap();
            assert_eq!(b.free.take(BLOCK / 2, 512), Some(0));
            b.used_to = BLOCK / 2;
            if path == 3 {
                // Charge a failed, never-published heap while the
                // allocator still holds its native creation lock.
                failed = Some(PoolRetirement::one(idle, p.retiring));
            } else {
                p.add(idle, 0);
            }
        }
        match path {
            0 => drop(reclaim_for_allocation(&pool, || (REST, 7), Some(0), true, |_, _| false)),
            1 => assert_eq!(try_sweep_pool(&pool, REST, 7, Some(0), true), 1),
            2 => assert_eq!(try_retire_idle_backing(&pool, REST, 7), BLOCK),
            3 => assert_eq!(failed.take().unwrap().release(true), 1),
            _ => unreachable!(),
        }
        assert_eq!(observed.load(Ordering::Relaxed), 1);
        assert_eq!(RETIRING.load(Ordering::Acquire), 0);
        assert!(may_take_fresh_from(&pool, 512, NATIVE_BUFFER_BLOCKS, || (REST, 7), true));
        let (_, owner, _) = take_fresh_from(&pool, 512, 512, NATIVE_BUFFER_BLOCKS,
            || (REST, 7), true, || Growth::Made(Arc::new(Backing(3, None)))).unwrap();
        assert_eq!(owner.0, 3);
        assert_eq!(pool.lock().unwrap().charged_blocks(), NATIVE_BUFFER_BLOCKS);
    }
}

#[test]
fn cpu_b206_native_untouched_tail_survives_allocation_sweep() {
    use std::sync::Arc;
    static UNLINKED: AtomicUsize = AtomicUsize::new(0);
    struct Owner(u8, Option<Box<dyn Fn()>>);
    impl Drop for Owner {
        fn drop(&mut self) {
            if let Some(release) = &self.1 { release(); }
        }
    }
    let pool = Arc::new(Mutex::new(Pool::<Arc<Owner>>::new_native(&UNLINKED)));
    let releases = Arc::new(AtomicUsize::new(0));
    let weak = Arc::downgrade(&pool);
    let count = releases.clone();
    let len = BLOCK / 4;
    let failed = {
        let mut p = pool.lock().unwrap();
        p.add(Arc::new(Owner(1, None)), 0);
        let (failed, _, _) = p.cut_fresh(len, 512).unwrap();
        // B205's failed placement has returned after native teardown.
        // Its historical range remains ineligible even after aging.
        p.give_after(failed, 0, 7);
        let i = p.add(Arc::new(Owner(2, Some(Box::new(move || {
            let pool = weak.upgrade().unwrap();
            let p = pool.try_lock().expect("surplus retirement runs unlocked");
            assert_eq!((p.blocks(), p.charged_blocks()), (1, 2));
            let b = p.blocks[0].as_ref().expect("selected backing survives");
            assert_eq!(b.used_to, 2 * len);
            assert!(!b.free.whole(BLOCK));
            count.fetch_add(1, Ordering::Relaxed);
        })))), 0);
        let b = p.blocks[i].as_mut().unwrap();
        assert_eq!(b.free.take(BLOCK, 512), Some(0));
        b.used_to = BLOCK;
        p.give_after(Piece { block: i, start: 0, len: BLOCK }, 0, 7);
        p.retry_growth_at = u64::MAX;
        failed
    };
    // Preflight allows the exact untouched tail. The previous actual
    // allocation sweep detached both aged heaps and then refused growth
    // during backoff, forcing the exact committed fallback.
    assert!(may_take_fresh_from(&pool, len, 2, || (REST, 7), true));
    let (next, owner, again) = take_fresh_from(&pool, len, 512, 2, || (REST, 7), true,
        || panic!("untouched tail must not require a new heap")).unwrap();
    assert_eq!((next.block, next.start, owner.0, again), (failed.block, len, 1, false));
    assert_eq!(releases.load(Ordering::Relaxed), 1);
    assert_eq!(UNLINKED.load(Ordering::Acquire), 0);
    {
        let mut p = pool.lock().unwrap();
        let b = p.blocks[next.block].as_ref().unwrap();
        assert_eq!(b.free.spans.get(&0), Some(&len));
        assert_eq!(p.retry_growth_at, u64::MAX);
        let (tail, _, _) = p.cut_fresh(BLOCK / 2, 512).unwrap();
        assert_eq!(tail.start, 2 * len);
        assert!(p.cut_fresh(512, 512).is_none(), "old failed hole is not a fresh tail");
        p.give_after(next, REST, 8);
        p.give_after(tail, REST, 9);
    }
    assert_eq!(try_sweep_pool(&pool, 2 * REST, 8, Some(0), true), 0);
    drop(owner);
    assert_eq!(try_sweep_pool(&pool, 2 * REST, 9, Some(0), true), 1);
    assert_eq!(pool.lock().unwrap().charged_blocks(), 0);
    // A normal completed sweep still retains zero native idle spares.
}

#[test]
fn cpu_b206_native_live_tail_precedes_idle_backing() {
    let pool = Mutex::new(Pool::new(0));
    let len = BLOCK / 4;
    {
        let mut p = pool.lock().unwrap();
        let i = p.add(1u8, 0);
        let b = p.blocks[i].as_mut().unwrap();
        assert_eq!(b.free.take(len, 512), Some(0));
        b.used_to = len;
        p.give_after(Piece { block: i, start: 0, len }, 0, 7);
        let i = p.add(2u8, 0);
        let b = p.blocks[i].as_mut().unwrap();
        assert_eq!(b.free.take(len, 512), Some(0));
        b.used_to = len;
        // Second block's prior owner remains live.
    }
    let (piece, owner, again) = take_fresh_from(&pool, len, 512, 2, || (REST, 7), false,
        || panic!("live tail fits")).unwrap();
    assert_eq!((piece.block, piece.start, owner, again), (1, len, 2, false));
    let p = pool.lock().unwrap();
    assert!(p.blocks[0].is_none());
    assert_eq!(p.blocks(), 1);
}

#[test]
fn cpu_b204_native_growth_unlocked_reserved_and_rechecks_tail() {
    use std::sync::Arc;
    static UNLINKED: AtomicUsize = AtomicUsize::new(0);
    struct Owner(usize, Option<Box<dyn Fn()>>);
    impl Drop for Owner {
        fn drop(&mut self) {
            if let Some(release) = &self.1 { release(); }
        }
    }
    assert_eq!(UNLINKED.load(Ordering::Acquire), 0);
    let pool = Arc::new(Mutex::new(Pool::<Arc<Owner>>::new_native(&UNLINKED)));
    let released = Arc::new(AtomicUsize::new(0));
    let len = BLOCK / 4;
    let (outer, owner, again) = take_fresh_from(&pool, len, 512, 2, || (REST, 7), true, || {
        {
            let p = pool.try_lock().expect("native creation must run unlocked");
            assert_eq!((p.blocks(), p.charged_blocks()), (0, 1));
        }
        // Simulate a racing creator while the first native call runs.
        let (inner, owner, again) = take_fresh_from(&pool, len, 512, 2, || (REST, 7), true, || {
            let p = pool.try_lock().expect("second native creation must run unlocked");
            assert_eq!((p.blocks(), p.charged_blocks()), (0, 2));
            drop(p);
            assert!(!may_take_fresh_from(&pool, len, 2, || (REST, 7), true));
            assert!(take_fresh_from(&pool, len, 512, 2, || (REST, 7), true,
                || panic!("third creation exceeds cap")).is_none());
            Growth::Made(Arc::new(Owner(1, None)))
        }).unwrap();
        assert_eq!((inner.start, owner.0, again), (0, 1, false));
        assert_eq!(UNLINKED.load(Ordering::Acquire), 1);
        let weak = Arc::downgrade(&pool);
        let released = released.clone();
        Growth::Made(Arc::new(Owner(2, Some(Box::new(move || {
            let pool = weak.upgrade().unwrap();
            let p = pool.try_lock().expect("redundant release must run unlocked");
            assert_eq!((p.blocks(), p.charged_blocks()), (1, 2));
            assert_eq!(p.blocks[0].as_ref().unwrap().used_to, len * 2);
            assert_eq!(UNLINKED.load(Ordering::Acquire), 1);
            released.fetch_add(1, Ordering::Relaxed);
        })))))
    }).unwrap();
    assert_eq!((outer.start, owner.0, again), (len, 1, false));
    assert_eq!(released.load(Ordering::Relaxed), 1);
    assert_eq!(UNLINKED.load(Ordering::Acquire), 0);
    assert_eq!(pool.lock().unwrap().charged_blocks(), 1);

    // Never-issued tails are usable despite a pending older return.
    // Fill the rest, then require new growth; a policy refusal spends
    // no slot and starts no cooldown, but an actual failure does.
    let (tail, _, _) = take_fresh_from(&pool, BLOCK / 2, 512, 2, || (REST, 7), true,
        || panic!("fresh tail")).unwrap();
    assert_eq!(tail.start, len * 2);
    pool.lock().unwrap().give_after(outer, REST, 8);
    assert!(take_fresh_from(&pool, len, 512, 2, || (REST * 2, 8), true, || {
        let p = pool.try_lock().unwrap();
        assert_eq!(p.charged_blocks(), 2);
        Growth::Deferred
    }).is_none());
    assert_eq!(pool.lock().unwrap().retry_growth_at, 0);
    assert_eq!(UNLINKED.load(Ordering::Acquire), 0);
    assert!(take_fresh_from(&pool, len, 512, 2, || (REST * 2, 8), true, || {
        let p = pool.try_lock().unwrap();
        assert_eq!(p.charged_blocks(), 2);
        Growth::Failed
    }).is_none());
    assert_eq!(pool.lock().unwrap().retry_growth_at, REST * 2 + 500);
    assert_eq!(UNLINKED.load(Ordering::Acquire), 0);
    assert!(take_fresh_from(&pool, len, 512, 2, || (REST * 2 + 499, 8), true,
        || panic!("driver failure cooldown")).is_none());
    let (next, owner, again) = take_fresh_from(&pool, len, 512, 2, || (REST * 2 + 500, 8), true,
        || Growth::Made(Arc::new(Owner(3, None)))).unwrap();
    assert_ne!(next.block, outer.block);
    assert_eq!((next.start, owner.0, again), (0, 3, false));
    assert_eq!(pool.lock().unwrap().charged_blocks(), 2);
}

#[test]
fn cpu_b200_texture_retirement_preserves_ripe_selection_and_resumes_sweep() {
    use std::sync::Arc;
    struct Backing(usize, Option<Box<dyn Fn()>>);
    impl Drop for Backing {
        fn drop(&mut self) {
            if let Some(release) = &self.1 { release(); }
        }
    }
    let pool = Arc::new(Mutex::new(Pool::<Arc<Backing>>::new(1)));
    let released = Arc::new(AtomicUsize::new(0));
    {
        let mut p = pool.lock().unwrap();
        p.spare = 1;
        // First heap is retained as the spare but is not ripe; the live
        // second heap is ripe and has half its range still available.
        p.add(Arc::new(Backing(0, None)), 10);
        let i = p.add(Arc::new(Backing(1, None)), 1);
        let b = p.blocks[i].as_mut().unwrap();
        assert_eq!(b.free.take(BLOCK / 2, 512), Some(0));
        b.used_to = BLOCK / 2;
        for id in 2..=10 {
            let weak = Arc::downgrade(&pool);
            let released = released.clone();
            p.add(Arc::new(Backing(id, Some(Box::new(move || {
                let p = weak.upgrade().unwrap();
                let p = p.try_lock().expect("texture retirement must release outside mutex");
                assert!(!p.blocks.iter().flatten().any(|b| b.memory.0 == id));
                assert_eq!(released.fetch_or(1 << id, Ordering::Relaxed) & (1 << id), 0);
            })))), 1);
        }
    }
    // First exercise the budget path, which must leave a bounded remainder.
    assert_eq!(try_sweep_pool(&pool, 0, 5, Some(1), false), 8);
    assert_eq!(released.load(Ordering::Relaxed), 0b11_1111_1100);
    assert!(pool.lock().unwrap().trim_pending);
    // The actual texture allocation's pre-reclaim must continue pending
    // retirement even without another completion or budget tick.
    let (piece, owner, again) = {
        let mut p = reclaim_for_allocation(&pool, || (0, 5), None, false, |_, _| false);
        p.take_ripe_reclaimed(BLOCK / 2, 512, 0, Ripe { started: 10, finished: 5, ahead: 1 },
            || panic!("ripe existing range and retained spare suffice")).unwrap()
    };
    assert_eq!((piece.block, piece.start, owner.0, again), (1, BLOCK / 2, 1, false));
    assert_eq!(released.load(Ordering::Relaxed), 0b111_1111_1100);
    assert!(!pool.lock().unwrap().trim_pending);
    assert_eq!(pool.lock().unwrap().blocks(), 2);
}

fn try_retire_idle_backing<B: Clone>(pool: &Mutex<Pool<B>>, tick: u64, finished: u64) -> u64 {
    let retired = pool.try_lock().ok().and_then(|mut p| {
        let owner = p.take_idle_for_recovery(tick, finished)?;
        Some(PoolRetirement::one(owner, p.retiring))
    });
    // Destroy the owner outside the pool lock. Report logical backing,
    // not claimed OS headroom: another native reference can still exist.
    retired.map_or(0, |batch| batch.release(true) as u64 * BLOCK)
}

/// Bounded host commitment relief; never trim a partial block or an
/// allocation whose last reference is still in a private transfer.
/// The registered and window L0 pools also own CPU-visible backing.
/// Retire at most one complete block per class, never local VRAM.
pub(crate) fn trim_idle_nonlocal_for_recovery() -> u64 {
    let tick = now();
    let finished = crate::host::submissions().1;
    let bytes = try_retire_idle_backing(&STAGING, tick, finished)
        + try_retire_idle_backing(&NATIVE_UPLOADS, tick, finished)
        + try_retire_idle_backing(&NATIVE_TITLE, tick, finished)
        + try_retire_idle_backing(&NATIVE_WINDOWS, tick, finished);
    bytes
}

#[test]
fn cpu_b157_nonlocal_recovery_skips_busy_and_inflight_backing() {
    let idle = Mutex::new(Pool::new(1));
    let pending = Mutex::new(Pool::new(1));
    idle.lock().unwrap().add(1u8, 0);
    let pieces = {
        let mut pool = pending.lock().unwrap();
        pool.add(2u8, 0);
        [pool.take_existing(BLOCK / 2, 512, 0, 0).unwrap().0,
         pool.take_existing(BLOCK / 2, 512, 0, 0).unwrap().0]
    };
    for piece in pieces { pending.lock().unwrap().give_after(piece, 0, 7); }
    let locked = idle.lock().unwrap();
    assert_eq!(try_retire_idle_backing(&idle, REST, 7), 0);
    drop(locked);
    assert_eq!(try_retire_idle_backing(&idle, REST, 6), BLOCK);
    assert_eq!(try_retire_idle_backing(&pending, REST, 6), 0);
    assert_eq!(try_retire_idle_backing(&pending, REST-1, 7), 0);
    assert_eq!(try_retire_idle_backing(&pending, REST, 7), BLOCK);
    assert_eq!(try_retire_idle_backing(&pending, REST, 7), 0);
}

#[test]
fn cpu_b157_policy_refusal_does_not_poison_required_pool_growth() {
    let mut staging = Pool::new(1);
    assert!(staging.take_ripe_with(512, 512, 1, Ripe::ALL, || Growth::<u8>::Deferred).is_none());
    assert_eq!(staging.retry_growth_at, 0);
    assert!(staging.take(512, 512, 2, || Some(1)).is_some());

    let mut native = Pool::new(1);
    assert!(native.take_fresh_with(65536, 65536, 1, 1, || Growth::<u8>::Deferred).is_none());
    assert_eq!(native.retry_growth_at, 0);
    assert!(native.take_fresh_with(65536, 65536, 2, 1, || Growth::Failed).is_none());
    assert_eq!(native.retry_growth_at, 502);
    assert!(native.take_fresh_with(65536, 65536, 501, 1,
        || panic!("real driver failure cooldown")).is_none());
    assert!(native.take_fresh_with(65536, 65536, 502, 1, || Growth::Made(2)).is_some());

    // Production lock/reclaim path: the optional native growth policy
    // can refuse a new heap without poisoning a later allocation.
    let pool = Mutex::new(Pool::<u8>::new(0));
    let len = 65536;
    assert!(take_fresh_from(&pool, len, len, NATIVE_BUFFER_BLOCKS,
        || (1, 0), true, || Growth::Deferred).is_none());
    assert_eq!(pool.lock().unwrap().retry_growth_at, 0);
    let (first, _, _) = take_fresh_from(&pool, len, len, NATIVE_BUFFER_BLOCKS,
        || (2, 0), true, || Growth::Made(1)).unwrap();
    let (second, owner, again) = take_fresh_from(&pool, len, len, NATIVE_BUFFER_BLOCKS,
        || (3, 0), true, || panic!("existing tail needs no growth admission")).unwrap();
    assert_eq!((second.block, second.start, owner, again), (first.block, len, 1, false));
    assert_eq!(pool.lock().unwrap().retry_growth_at, 0);
}

#[test]
fn cpu_b158_staging_pressure_limit_survives_allocation_and_completion() {
    // The exact CPU suite serializes tests. Restore the published policy
    // even on panic; no GPU or device is created.
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) { STAGING_SPARES.store(self.0, Ordering::Relaxed); }
    }
    let _restore = Restore(STAGING_SPARES.swap(8, Ordering::Relaxed));
    assert_eq!(staging_spares(64, 2, false, false), 2);
    assert_eq!(staging_spares(64, 8, true, false), 1);
    assert_eq!(staging_spares(64, 0, true, false), 0);
    assert_eq!(staging_spares(64, 8, false, true), 0);
    let mut pool = Pool::new_staging();
    for id in 1u8..=4 { pool.add(id, 0); }
    pool.reclaim_at(0, 0, 8, true);
    // Simulate a budget tick unable to take the staging lock.
    STAGING_SPARES.store(0, Ordering::Relaxed);
    let (piece, backing, _) = pool.take(512, 512, 1, || panic!("idle block must be reused")).unwrap();
    assert_eq!(backing, 1);
    assert_eq!(pool.blocks(), 1);
    assert_eq!(pool.spare, 0);
    pool.give_after(piece, 1, 7);
    pool.completed_at(REST + 1, 6);
    assert_eq!(pool.blocks(), 1);
    pool.completed_at(REST + 1, 7);
    assert_eq!(pool.blocks(), 0);
    // A missed tick with no pending returns still applies on completion.
    STAGING_SPARES.store(8, Ordering::Relaxed);
    pool.add(9, 0);
    pool.reclaim_at(0, 0, 8, true);
    STAGING_SPARES.store(0, Ordering::Relaxed);
    pool.completed_at(0, 0);
    assert_eq!(pool.blocks(), 0);
}

#[test]
fn cpu_b107_emergency_trim_never_takes_live_or_unlanded_blocks() {
    let mut p = Pool::new(8);
    for n in 1u8..=3 { p.add(n, 0); }
    let (live, _, _) = p.take_existing(BLOCK/2, 512, 0, 0).unwrap();
    let (returned, _, _) = p.take_existing(BLOCK/2, 512, 0, 0).unwrap();
    let (pending, _, _) = p.take_existing(BLOCK/2, 512, 0, 0).unwrap();
    p.give_after(returned, 0, 7);
    p.give_after(pending, 0, 9);
    assert_eq!(p.take_idle_for_recovery(REST, 8), Some(3));
    assert_eq!(p.take_idle_for_recovery(REST-1, 9), None);
    assert_eq!(p.take_idle_for_recovery(REST, 8), None);
    assert_eq!(p.take_idle_for_recovery(REST, 9), Some(2));
    assert_eq!(p.blocks(), 1);
    p.give_after(live, REST, 10);
    assert_eq!(p.take_idle_for_recovery(2*REST, 10), Some(1));
}

#[test]
fn cpu_b120_emergency_trim_resumes_past_a_long_unlanded_prefix() {
    let mut pool = Pool::new(2);
    pool.add(1u8, 0);
    pool.add(2u8, 0);
    for _ in 0..256 {
        let (piece, owner, _) = pool.take_existing(BLOCK / 256, 512, 0, 0).unwrap();
        assert_eq!(owner, 1);
        pool.give_after(piece, 0, 9);
    }
    for _ in 0..2 {
        let (piece, owner, _) = pool.take_existing(BLOCK / 2, 512, 0, 0).unwrap();
        assert_eq!(owner, 2);
        pool.give_after(piece, 0, 8);
    }
    assert_eq!(pool.take_idle_for_recovery(REST, 8), None);
    assert_eq!(pool.take_idle_for_recovery(REST, 8), Some(2));
    assert_eq!(pool.resting.len(), 256);
    assert_eq!(pool.take_idle_for_recovery(REST, 9), Some(1));
    assert!(pool.resting.is_empty());
}

#[test]
fn cpu_b207_native_recovery_preserves_completed_sweep() {
    use std::sync::Arc;
    static UNLINKED: AtomicUsize = AtomicUsize::new(0);
    struct Owner(u8, Box<dyn Fn()>);
    impl Drop for Owner {
        fn drop(&mut self) { (self.1)(); }
    }
    let pool = Arc::new(Mutex::new(Pool::<Arc<Owner>>::new_native(&UNLINKED)));
    let released = Arc::new(AtomicUsize::new(0));
    {
        let mut p = pool.lock().unwrap();
        for id in 1..=2u8 {
            let weak = Arc::downgrade(&pool);
            let count = released.clone();
            let i = p.add(Arc::new(Owner(id, Box::new(move || {
                let Some(pool) = weak.upgrade() else { return; };
                let p = pool.try_lock().expect("native retirement must run unlocked");
                assert!(!p.blocks.iter().flatten().any(|b| b.memory.0 == id));
                assert_eq!(UNLINKED.load(Ordering::Acquire), 1);
                assert_eq!(p.charged_blocks(), 3 - usize::from(id));
                assert_eq!(count.fetch_or(1 << id, Ordering::Relaxed) & (1 << id), 0);
            }))), 0);
            let b = p.blocks[i].as_mut().unwrap();
            assert_eq!(b.free.take(BLOCK / 2, 512), Some(0));
            b.used_to = BLOCK / 2;
            p.give_after(Piece { block: i, start: 0, len: BLOCK / 2 }, 0, 7);
        }
    }
    assert_eq!(try_retire_idle_backing(&pool, REST, 6), 0);
    assert_eq!(released.load(Ordering::Relaxed), 0);
    assert_eq!(try_retire_idle_backing(&pool, REST, 7), BLOCK);
    assert_eq!(released.load(Ordering::Relaxed), 2);
    {
        let p = pool.lock().unwrap();
        assert!(p.resting.is_empty());
        assert_eq!(p.charged_blocks(), 1);
        assert!(p.trim_pending);
    }
    // No budget tick or additional return is needed to release the
    // second matured native owner under the existing zero-spare policy.
    assert_eq!(try_sweep_pool(&pool, REST, 7, None, true), 1);
    assert_eq!(released.load(Ordering::Relaxed), 6);
    assert_eq!(pool.lock().unwrap().charged_blocks(), 0);
    assert_eq!(try_sweep_pool(&pool, REST, 7, None, true), 0);
}

#[test]
fn cpu_b208_texture_budget_counts_only_reusable_ranges() {
    let pool = Mutex::new(Pool::new(2));
    let quarter = BLOCK / 4;
    let assert_room = |expected| {
        let p = pool.lock().unwrap();
        assert_eq!(p.reusable_bytes(), expected);
        assert_eq!(p.reusable_bytes(), p.blocks.iter().flatten()
            .flat_map(|b| b.free.spans.values()).copied().sum::<u64>());
    };
    let (first, second) = {
        let mut p = pool.lock().unwrap();
        let first = p.take_ripe_reclaimed(quarter, 512, 0, Ripe::ALL,
            || Growth::Made(1u8)).unwrap().0;
        let second = p.take_ripe_reclaimed(quarter, 512, 0, Ripe::ALL,
            || panic!("existing range fits")).unwrap().0;
        (first, second)
    };
    // Both reservations are excluded before any placed resource exists.
    assert_room(2 * quarter);
    // Native creation fails before a notice can be attached.
    let result = finish_placement((), false, Some(()), || (),
        |_, _| panic!("failed placement cannot attach"),
        || pool.lock().unwrap().give_after(first, 0, 7));
    assert!(result.is_none());
    // A published texture also goes through the ordinary return queue.
    pool.lock().unwrap().give_after(second, 0, 8);
    assert_room(2 * quarter);
    assert_eq!(try_sweep_pool(&pool, REST - 1, 8, Some(2), false), 0);
    assert_room(2 * quarter);
    assert_eq!(try_sweep_pool(&pool, REST, 6, Some(2), false), 0);
    assert_room(2 * quarter);
    assert_eq!(try_sweep_pool(&pool, REST, 7, Some(2), false), 0);
    assert_room(3 * quarter);
    let reused = pool.lock().unwrap().take_existing(quarter, 512, REST, 7).unwrap().0;
    assert_eq!(reused, first);
    assert_room(2 * quarter);
    pool.lock().unwrap().give_after(reused, REST, 9);
    assert_eq!(try_sweep_pool(&pool, 2 * REST, 8, Some(2), false), 0);
    assert_room(3 * quarter);
    assert_eq!(try_sweep_pool(&pool, 2 * REST, 9, Some(2), false), 0);
    assert_room(BLOCK);
    assert_eq!(try_sweep_pool(&pool, 2 * REST, 9, Some(0), false), 1);
    assert_room(0);
}

#[test]
fn cpu_b209_texture_budget_sample_rejects_new_and_replaced_backing() {
    let pool = Mutex::new(Pool::new(2));
    let quarter = BLOCK / 4;
    {
        let mut p = pool.lock().unwrap();
        p.add(1u8, 0);
        for _ in 0..2 {
            p.cut_existing(BLOCK / 2, 512).unwrap();
        }
    }
    let memory = [4 * BLOCK, 3 * BLOCK, 0, 0];
    // The real call order is pool stamp, DXGI query, then room/eviction
    // credit. Simulate a worker growing after DXGI read CurrentUsage.
    let sample = sample_texture_budget_from(&pool, || {
        let mut p = pool.try_lock().expect("DXGI query must run unlocked");
        p.add(2, 0);
        p.cut_existing(quarter, 512).unwrap();
        Some(memory)
    }).unwrap();
    assert_eq!(sample.memory, memory);
    let raw = pool.lock().unwrap().reusable_bytes();
    assert_eq!(raw, 3 * quarter);
    assert!(memory[1].saturating_sub(raw) < 3 * BLOCK);
    assert_eq!(sample.free_credit_from(&pool), 0);
    assert_eq!(memory[1].saturating_sub(sample.free_credit_from(&pool)), 3 * BLOCK);

    // A stable sample can credit existing bytes, but a subsequent
    // reservation must reduce the credit and a later return must not
    // grow it above the pre-query amount.
    let stable = sample_texture_budget_from(&pool, || Some(memory)).unwrap();
    let piece = pool.lock().unwrap().cut_existing(quarter, 512).unwrap().0;
    assert_eq!(stable.free_credit_from(&pool), 2 * quarter);
    pool.lock().unwrap().give_after(piece, 0, 7);
    let waiting = sample_texture_budget_from(&pool, || Some(memory)).unwrap();
    assert_eq!(try_sweep_pool(&pool, REST, 7, Some(2), false), 0);
    assert_eq!(waiting.free_credit_from(&pool), 2 * quarter);
    assert_eq!(stable.free_credit_from(&pool), 3 * quarter);

    // Replacing a detached block in the very same logical slot does
    // not preserve the identity of the backing covered by the sample.
    let other = Mutex::new(Pool::new(2));
    other.lock().unwrap().add(3u8, 0);
    let retired = sample_texture_budget_from(&other, || Some(memory)).unwrap();
    assert_eq!(retired.free_credit_from(&other), BLOCK);
    assert_eq!(try_sweep_pool(&other, REST, 7, Some(0), false), 1);
    assert_eq!(retired.free_credit_from(&other), 0);
    assert_eq!(other.lock().unwrap().add(4, 0), 0);
    assert_eq!(retired.free_credit_from(&other), 0);
    let recovery = sample_texture_budget_from(&other, || Some(memory)).unwrap();
    assert_eq!(other.lock().unwrap().take_idle_for_recovery(REST, 7), Some(4));
    assert_eq!(other.lock().unwrap().add(5, 0), 0);
    assert_eq!(recovery.free_credit_from(&other), 0);
    assert!(sample_texture_budget_from(&other, || None).is_none());
}

#[test]
fn cpu_b123_return_collection_preserves_pending_order_and_age() {
    let mut pool = Pool::new(1);
    pool.add(3u8, 0);
    let size = BLOCK / 4;
    let [first, ready, last, young] =
        std::array::from_fn(|_| pool.take_existing(size, 512, 0, 0).unwrap().0);
    pool.give_after(first, 0, 8);
    pool.give_after(ready, 0, 2);
    pool.give_after(last, 0, 7);
    pool.give_after(young, 1, 1);
    let capacity = pool.resting.capacity();
    assert!(!pool.mature_returns(REST, 2));
    assert!(pool.resting.iter().map(|&(_, _, piece)| piece).eq([first, last, young]));
    assert_eq!(pool.resting.capacity(), capacity);
    assert_eq!(pool.take_existing(size, 512, REST, 2).unwrap().0, ready);
    assert_eq!(pool.take_existing(size, 512, REST + 1, 2).unwrap().0, young);
}

fn native_uploads_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let requested = *ON.get_or_init(|| {
        native_switch_enabled(std::env::var_os("VICTORY_NATIVE_UPLOAD_POOL"))
    });
    requested && native_uploads_enabled(true, fence_reclaim())
}

fn native_locals_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let requested = *ON.get_or_init(|| {
        native_switch_enabled(std::env::var_os("VICTORY_NATIVE_LOCAL_POOL"))
    });
    requested && native_locals_enabled(true, fence_reclaim())
}

fn native_switch_enabled(value: Option<std::ffi::OsString>) -> bool {
    value.is_some_and(|v| v == "1")
}

fn native_pool_enabled(requested: bool, fenced: bool) -> bool {
    requested && fenced
}

fn native_uploads_enabled(requested: bool, fenced: bool) -> bool {
    native_pool_enabled(requested, fenced)
}

fn native_locals_enabled(requested: bool, fenced: bool) -> bool {
    native_pool_enabled(requested, fenced)
}

#[cfg(test)]
pub(crate) fn native_uploads_enabled_for_test(requested: bool, fenced: bool) -> bool {
    native_uploads_enabled(requested, fenced)
}

#[cfg(test)]
pub(crate) fn native_locals_enabled_for_test(requested: bool, fenced: bool) -> bool {
    native_locals_enabled(requested, fenced)
}

#[cfg(test)]
pub(crate) fn native_switch_enabled_for_test(value: Option<std::ffi::OsString>) -> bool {
    native_switch_enabled(value)
}

/// CPU-only model of the production staging allocator used by plane uploads.
/// The backing handle is a number; range allocation, 512-byte alignment,
/// rest time and list completion cadence are the production implementations.
#[cfg(test)]
pub(crate) fn synthetic_plane_pool_workload(
    sizes: &[u64],
    submissions: usize,
    in_flight: usize,
) -> crate::perf_switch_bench::Metrics {
    use crate::perf_switch_bench::Metrics;
    use std::collections::VecDeque;
    use std::time::Instant;

    let started = Instant::now();
    let mut metrics = Metrics::default();
    let mut pool: Pool<usize> = Pool::new(STAGING_KEPT);
    let mut next = 0usize;
    let mut live_bytes = 0u64;
    let mut live_allocations = 0u64;
    let mut lists: VecDeque<Vec<Piece>> = VecDeque::new();

    for submission in 0..submissions {
        let now = (submission as u64 + 1) * crate::perf_switch_bench::SUBMISSION_MS;
        let mut pieces = Vec::with_capacity(sizes.len());
        for &requested in sizes {
            let bytes = requested.max(1).next_multiple_of(512);
            let (piece, _, again) = pool
                .take(bytes, 512, now, || {
                    next += 1;
                    Some(next)
                })
                .expect("synthetic plane allocation fits the staging pool");
            metrics.requests += 1;
            metrics.requested_bytes += requested;
            metrics.reuses += u64::from(again);
            live_bytes += piece.len;
            live_allocations += 1;
            pieces.push(piece);
            metrics.peak_live_bytes = metrics.peak_live_bytes.max(live_bytes);
            metrics.peak_live_allocations = metrics.peak_live_allocations.max(live_allocations);
        }
        lists.push_back(pieces);
        if lists.len() > in_flight {
            for piece in lists.pop_front().unwrap() {
                live_bytes -= piece.len;
                live_allocations -= 1;
                pool.give_after(piece, now, 0);
            }
        }
        pool.reclaim_at(now, 0, SPARE, false);
        metrics.peak_pending = metrics.peak_pending.max(pool.resting.len() as u64);
        metrics.peak_pending_allocations = metrics.peak_pending;
        let pending_bytes = pool.resting.iter().map(|(_, _, piece)| piece.len).sum();
        metrics.peak_pending_bytes = metrics.peak_pending_bytes.max(pending_bytes);
    }

    let final_now = (submissions as u64
        + REST / crate::perf_switch_bench::SUBMISSION_MS
        + 1)
        * crate::perf_switch_bench::SUBMISSION_MS;
    while let Some(pieces) = lists.pop_front() {
        for piece in pieces {
            pool.give_after(piece, final_now, 0);
        }
    }
    pool.reclaim_at(final_now + REST, u64::MAX, SPARE, true);
    metrics.backing_allocations = next as u64;
    metrics.backing_bytes = metrics.backing_allocations * BLOCK;
    metrics.elapsed_us = started.elapsed().as_micros();
    metrics
}

/// Same synthetic allocation/submit schedule, returning each resource as
/// soon as its recording is submitted. Only the completion watermark differs.
#[cfg(test)]
pub(crate) fn synthetic_fenced_pool_workload(
    fenced: bool,
    sizes: &[u64],
    submissions: usize,
) -> crate::perf_switch_bench::Metrics {
    use crate::perf_switch_bench::{IN_FLIGHT, Metrics, SUBMISSION_MS, completed};
    use std::time::Instant;

    let started = Instant::now();
    let mut metrics = Metrics::default();
    let mut pool: Pool<usize> = Pool::new(SPARE);
    let mut next = 0usize;

    for index in 0..submissions {
        let submitted = index as u64 + 1;
        let now = submitted * SUBMISSION_MS;
        let finished = completed(submitted);
        pool.reclaim_at(now, finished, SPARE, true);
        for &requested in sizes {
            let bytes = requested.max(1).next_multiple_of(512);
            let (piece, _, again) = pool
                .take_ripe(bytes, 512, now, Ripe::ALL, || {
                    next += 1;
                    Some(next)
                })
                .expect("synthetic fenced allocation fits the generic pool");
            metrics.requests += 1;
            metrics.requested_bytes += requested;
            metrics.reuses += u64::from(again);
            let after = return_after_watermark(fenced, submitted, IN_FLIGHT as u64);
            pool.give_after(piece, now, after);
        }
        let pending = pool.resting.len() as u64;
        metrics.peak_pending = metrics.peak_pending.max(pending);
        metrics.peak_pending_allocations = metrics.peak_pending_allocations.max(pending);
        let pending_bytes = pool.resting.iter().map(|(_, _, piece)| piece.len).sum();
        metrics.peak_pending_bytes = metrics.peak_pending_bytes.max(pending_bytes);
    }
    let final_now = (submissions as u64 + 4) * SUBMISSION_MS + REST;
    pool.reclaim_at(final_now, u64::MAX, SPARE, true);
    metrics.backing_allocations = next as u64;
    metrics.backing_bytes = metrics.backing_allocations * BLOCK;
    metrics.elapsed_us = started.elapsed().as_micros();
    metrics
}

pub(crate) fn native_title_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NATIVE_TITLE_POOL").is_some_and(|v| v == "1"))
        && fence_reclaim()
}

pub(crate) fn native_window_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NATIVE_WINDOW_POOL").is_some_and(|v| v == "1"))
        && fence_reclaim()
}

/// The host copy's ownership class, not the title's virtual address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShadowBacking {
    Registered,
    Window,
}

impl ShadowBacking {
    pub(crate) fn enabled(self) -> bool {
        match self {
            Self::Registered => native_title_on(),
            Self::Window => native_window_on(),
        }
    }

    fn kind(self) -> NativeKind {
        match self {
            Self::Registered => NativeKind::Title,
            Self::Window => NativeKind::Window,
        }
    }
}

fn local_eligible(desc: &D3D12_RESOURCE_DESC, list_owned: bool, enabled: bool, pressure: bool) -> bool {
    list_owned && enabled && !pressure
        && desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        && (1..=BLOCK / 2).contains(&desc.Width)
        && desc.Alignment == 0
        && desc.Height == 1 && desc.DepthOrArraySize == 1 && desc.MipLevels == 1
        && desc.Format.0 == 0 && desc.SampleDesc.Count == 1 && desc.SampleDesc.Quality == 0
        && desc.Layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR
        && desc.Flags == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
}

/// A fresh native buffer may use at most half of one 64 MiB pool block.
pub(crate) const fn native_title_max_width() -> u64 {
    BLOCK / 2
}

#[derive(Clone, Copy)]
enum NativeKind {
    Upload,
    Local,
    Title,
    Window,
}

// Cumulative actual-use counters. The existing host report reads these
// without taking a pool lock or adding per-allocation logging.
const PLACED: usize = 0;
const PLACED_BYTES: usize = 1;
const COMMITTED: usize = 2;
const COMMITTED_BYTES: usize = 3;
const FAILED: usize = 4;
const QUERIES: usize = 5;
const SKIPPED: usize = 6;
const HEAPS: usize = 7;
const MAP_WAITS: usize = 8;
static NATIVE_STATS: [[AtomicU64; 9]; 4] = [const { [const { AtomicU64::new(0) }; 9] }; 4];

pub(crate) fn native_committed(local: bool, width: u64, success: bool) {
    let kind = if local { NativeKind::Local } else { NativeKind::Upload };
    native_fallback(kind, width, success);
}

pub(crate) fn native_title_fallback(width: u64, success: bool, backing: ShadowBacking) {
    if backing.enabled() {
        native_fallback(backing.kind(), width, success);
    }
}

fn native_fallback(kind: NativeKind, width: u64, success: bool) {
    if success {
        kind.count(COMMITTED, 1);
        kind.count(COMMITTED_BYTES, width);
    } else {
        kind.count(FAILED, 1);
    }
}

pub(crate) fn native_report() {
    for (name, kind, enabled) in [
        ("upload", NativeKind::Upload, native_uploads_on()),
        ("list-local", NativeKind::Local, native_locals_on()),
        ("title-shared", NativeKind::Title, native_title_on()),
        ("title-window", NativeKind::Window, native_window_on()),
    ] {
        let [placed, placed_bytes, committed, committed_bytes, failed, queries, skipped, heaps, mapping_waits] = kind.snapshot();
        if placed == 0 && committed == 0 && failed == 0 && queries == 0 && skipped == 0 { continue; }
        tracing::info!(
            "native buffer pool {name} since the start (enabled {enabled}): {placed} placed successes ({placed_bytes} bytes), {committed} committed fallback successes ({committed_bytes} bytes), {failed} failed requests; {queries} native allocation-info queries, {skipped} skipped by capacity/backoff, {heaps} native heaps created, {mapping_waits} placed-resource mapping-wait requests"
        );
    }
}

impl NativeKind {
    fn stats(self) -> &'static [AtomicU64; 9] {
        &NATIVE_STATS[match self { Self::Upload => 0, Self::Local => 1, Self::Title => 2, Self::Window => 3 }]
    }

    fn count(self, index: usize, n: u64) {
        self.stats()[index].fetch_add(n, Ordering::Relaxed);
    }

    fn snapshot(self) -> [u64; 9] {
        self.stats().each_ref().map(|n| n.load(Ordering::Relaxed))
    }

    fn placed(self, width: u64) {
        self.count(PLACED, 1);
        self.count(PLACED_BYTES, width);
    }

    fn pool(self) -> &'static Mutex<Pool<ID3D12Heap>> {
        match self {
            Self::Upload => &NATIVE_UPLOADS,
            Self::Local => &NATIVE_LOCALS,
            Self::Title => &NATIVE_TITLE,
            Self::Window => &NATIVE_WINDOWS,
        }
    }

    fn heap_type(self) -> D3D12_HEAP_TYPE {
        match self {
            Self::Upload => D3D12_HEAP_TYPE_UPLOAD,
            Self::Local => D3D12_HEAP_TYPE_DEFAULT,
            Self::Title | Self::Window => D3D12_HEAP_TYPE_CUSTOM,
        }
    }

    fn heap_properties(self) -> D3D12_HEAP_PROPERTIES {
        if matches!(self, Self::Title | Self::Window) {
            D3D12_HEAP_PROPERTIES {
                Type: self.heap_type(),
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            }
        } else {
            D3D12_HEAP_PROPERTIES { Type: self.heap_type(), ..Default::default() }
        }
    }

    fn state(self) -> D3D12_RESOURCE_STATES {
        match self {
            Self::Upload => D3D12_RESOURCE_STATE_GENERIC_READ,
            Self::Local => D3D12_RESOURCE_STATE_COMMON,
            Self::Title | Self::Window => D3D12_RESOURCE_STATE_COMMON,
        }
    }
}

fn lock<T>(m: &'static Mutex<T>) -> std::sync::MutexGuard<'static, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Reusable bytes in retained texture blocks, as used by the VRAM budget.
/// Adapted from Hydra's exact free-range accounting (GPL-3.0,
/// ToLIManl/VIctory-Hydra @ 60d36c72792e60643b6905947444af4ea98c0c58,
/// pool.rs texture_room). A range is charged from reservation until its
/// return matures, including failed native placement and unlanded work.
/// Keep the range totals under the same lock as the allocator.
pub(crate) fn texture_room() -> u64 {
    lock(&TEXTURES).reusable_bytes()
}

#[derive(Clone, Copy)]
struct TextureCredit {
    backing_revision: u64,
    bytes: u64,
}

/// A DXGI budget observation paired with pool credit from before the
/// query. Keep the two together until a budget decision actually uses it.
#[derive(Clone, Copy)]
pub(crate) struct TextureBudgetSample {
    pub(crate) memory: [u64; 4],
    before: TextureCredit,
}

impl TextureBudgetSample {
    pub(crate) fn free_credit(self) -> u64 {
        self.free_credit_from(&TEXTURES)
    }

    fn free_credit_from<B: Clone>(self, pool: &Mutex<Pool<B>>) -> u64 {
        pool.lock().unwrap_or_else(|e| e.into_inner()).budget_credit_after_sample(self.before)
    }
}

/// The driver query runs without the pool mutex. A topology mutation
/// during the query or before its consumer evaluates room invalidates
/// the credit, without inventing additional DXGI usage or capacity.
pub(crate) fn sample_texture_budget(query: impl FnOnce() -> Option<[u64; 4]>) -> Option<TextureBudgetSample> {
    sample_texture_budget_from(&TEXTURES, query)
}

fn sample_texture_budget_from<B: Clone>(pool: &Mutex<Pool<B>>, query: impl FnOnce() -> Option<[u64; 4]>) -> Option<TextureBudgetSample> {
    let before = pool.lock().unwrap_or_else(|e| e.into_inner()).budget_credit_before_sample();
    let memory = query()?;
    Some(TextureBudgetSample { memory, before })
}

/// For the memory line: blocks of textures and of staging buffers, in MiB.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 2] {
    [lock(&TEXTURES).blocks() as u64 * (BLOCK >> 20), lock(&STAGING).blocks() as u64 * (BLOCK >> 20)]
}

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(Piece);

impl StagingPiece {
    /// SAFETY: the caller must prove completion of every native reader
    /// of this exclusive slice; no ordinary recording may retain it.
    pub(crate) unsafe fn return_private_completed(self) {
        let piece = std::mem::ManuallyDrop::new(self).0;
        lock(&STAGING).give_completed_private(piece);
    }
}

impl Drop for StagingPiece {
    fn drop(&mut self) {
        let after = return_after();
        lock(&STAGING).give_after(self.0, now(), after);
    }
}

/// `bytes` of upload memory, all zeros: the buffer it lies in, where in
/// that buffer, and its mapping. `None`: not pooled.
pub(crate) fn staging(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    staging_inner(host, bytes, false)
}

pub(crate) fn staging_reuse_only(host: &crate::host::Host, bytes: u64) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    staging_inner(host, bytes, true)
}

fn staging_inner(host: &crate::host::Host, bytes: u64, reuse_only: bool) -> Option<(StagingPiece, ID3D12Resource, u64, *mut u8)> {
    if !on() {
        return None;
    }
    // Copies from a buffer begin at multiples of 512.
    let bytes = bytes.checked_next_multiple_of(512)?;
    let speculative = !reuse_only && crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get();
    let (piece, memory, again) = if reuse_only {
        lock(&STAGING).take_existing(bytes, 512, now(), crate::host::submissions().1)?
    } else {
        if speculative && crate::tiles::optional_allocation_paused() { return None; }
        crate::residency::staging_attempt(|| take_staging(&STAGING, bytes, || (now(), crate::host::submissions().1), || {
            // Only gate speculative bindless prefetch on staging-pool growth
            // headroom; table-bound textures and decoration bakes are sampled
            // immediately and would otherwise read uninitialized/reused VRAM.
            if speculative && (crate::tiles::optional_allocation_paused()
                || !crate::residency::allow_staging_growth(false)) {
                return Growth::Deferred;
            }
            match host.upload_buffer_for_staging(BLOCK) {
                Growth::Made((buffer, data)) => {
                    crate::host::name(&buffer, || "staging of textures (a block)".into());
                    Growth::Made(Upload(buffer, data))
                }
                Growth::Deferred => Growth::Deferred,
                Growth::Failed => Growth::Failed,
            }
        }))?
    };
    let owned = StagingPiece(piece);
    // SAFETY: the piece lies in the block's mapping.
    let data = unsafe { memory.1.add(piece.start as usize) };
    if again {
        // What is not detiled into it (an unmapped texture) uploads zeros,
        // as from a buffer of its own.
        // SAFETY: the piece is ours alone.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
    }
    Some((owned, memory.0, piece.start, data))
}

#[test]
fn cpu_b96_staging_reuse_never_grows_or_changes_backoff() {
    let mut pool = Pool::new(2);
    pool.retry_growth_at = 500;
    assert!(pool.take_existing(512, 512, 1, 0).is_none());
    assert_eq!(pool.retry_growth_at, 500);
    pool.add(7u8, 0);
    let (piece, memory, again) = pool.take_existing(512, 512, 2, 0).unwrap();
    assert_eq!(memory, 7);
    assert!(!again);
    pool.give_after(piece, 2, u64::MAX);
    let (other, _, _) = pool.take_existing(512, 512, 3, 0).unwrap();
    assert_eq!(other.start, 512);
    assert_eq!(pool.retry_growth_at, 500);
    assert_eq!(pool.blocks(), 1);
}

#[test]
fn cpu_b178_private_completed_slice_reuses_without_ordinary_watermark() {
    let mut pool = Pool::new(0);
    pool.add(7u8, 0);
    let len = BLOCK / 2;
    let (private, _, _) = pool.take_existing(len, 512, 0, 0).unwrap();
    let (ordinary, _, _) = pool.take_existing(len, 512, 0, 0).unwrap();
    pool.give_after(ordinary, 0, 10);
    assert!(pool.take_existing(len, 512, 0, 0).is_none());
    pool.give_completed_private(private);
    let (reused, owner, again) = pool.take_existing(len, 512, 0, 0).unwrap();
    assert_eq!(reused, private);
    assert_eq!(owner, 7);
    assert!(again);
    assert!(pool.take_existing(len, 512, REST, 9).is_none());
    assert_eq!(pool.take_existing(len, 512, REST, 10).unwrap().0, ordinary);
}

#[test]
fn cpu_b202_large_staging_reuse_requires_exact_completed_capacity() {
    let pool = Mutex::new(Pool::<u8>::new_staging());
    let half = BLOCK / 2;
    {
        let mut p = pool.lock().unwrap();
        p.add(7, 0);
        p.retry_growth_at = u64::MAX;
        let (private, _, _) = p.take_existing(half, 512, 0, 0).unwrap();
        let (ordinary, _, _) = p.take_existing(half, 512, 0, 0).unwrap();
        p.give_after(ordinary, 0, 7);
        // Exact private completion does not authorize the adjacent
        // ordinary range, even if both belong to the same backing.
        p.give_completed_private(private);
        assert!(p.take_existing(half + 512, 512, REST, 6).is_none());
        assert!(p.take_existing(BLOCK, 512, REST - 1, 7).is_none());
        let (whole, owner, again) = p.take_existing(BLOCK, 512, REST, 7).unwrap();
        assert_eq!((whole.block, whole.start, whole.len, owner, again), (0, 0, BLOCK, 7, true));
        assert!(p.take_existing(512, 512, REST, 7).is_none());
        // An exact private completion permits immediate whole-block
        // reuse with the same owner, even under native growth backoff.
        p.give_completed_private(whole);
        let (large, owner, again) = p.take_existing(half + 512, 512, REST, 7).unwrap();
        assert_eq!((large.block, large.start, owner, again), (0, 0, 7, true));
        let (tail, _, _) = p.take_existing(half - 512, 512, REST, 7).unwrap();
        assert_eq!(tail.start, large.len);
        p.give_completed_private(large);
        p.give_completed_private(tail);
        assert!(p.take_existing(BLOCK + 512, 512, REST, 7).is_none());
        assert!(p.take_existing(BLOCK, 3, REST, 7).is_none());
        assert_eq!(p.blocks(), 1);
        assert_eq!(p.retry_growth_at, u64::MAX);
    }
    // The ordinary growable staging path still rejects oversized
    // requests; neither path grows to satisfy a whole-block reuse.
    assert!(take_staging(&pool, half + 512, || (REST, 7),
        || panic!("ordinary half-block limit must remain")).is_none());
    assert_eq!(pool.lock().unwrap().take_existing(BLOCK, 512, REST, 7).unwrap().1, 7);
    let mut other = Pool::new(0);
    other.add(9u8, 0);
    assert!(other.take_existing(half + 512, 512, REST, 7).is_none());
}

#[test]
fn cpu_b202_private_and_reuse_only_returns_preserve_idle_sweep() {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) { STAGING_SPARES.store(self.0, Ordering::Relaxed); }
    }
    let _restore = Restore(STAGING_SPARES.swap(0, Ordering::Relaxed));
    let pool = Mutex::new(Pool::<u8>::new_staging());
    let half = BLOCK / 2;
    {
        let mut p = pool.lock().unwrap();
        p.add(1, 0);
        p.add(2, 0);
        let (a, _, _) = p.take_existing(half, 512, 0, 0).unwrap();
        let (b, _, _) = p.take_existing(half, 512, 0, 0).unwrap();
        let (c, _, _) = p.take_existing(half, 512, 0, 0).unwrap();
        let (d, _, _) = p.take_existing(half, 512, 0, 0).unwrap();
        p.give_completed_private(a);
        assert!(!p.trim_pending, "partially live block is not idle");
        p.give_completed_private(b);
        assert!(p.trim_pending);
        assert_eq!(p.blocks(), 2, "return must not retire inline");
        p.give_after(c, 0, 8);
        p.give_after(d, 0, 8);
    }
    // No ordinary completion at this watermark: the private return
    // alone requests the normal outside-lock retirement.
    assert_eq!(try_sweep_pool(&pool, 0, 0, None, true), 1);
    {
        let mut p = pool.lock().unwrap();
        assert_eq!(p.blocks(), 1);
        assert!(!p.trim_pending);
        assert!(p.take_existing(half, 512, REST, 7).is_none());
        let (piece, owner, again) = p.take_existing(half, 512, REST, 8).unwrap();
        assert_eq!((owner, again), (2, true));
        assert!(p.resting.is_empty());
        assert!(p.trim_pending, "reuse-only collection preserves sweep notification");
        assert_eq!(p.blocks(), 1);
        // Collection did not make the newly handed-out range idle.
        assert_eq!(p.blocks[piece.block].as_ref().unwrap().free.whole(BLOCK), false);
        p.give_completed_private(piece);
    }
    assert_eq!(try_sweep_pool(&pool, REST, 8, None, true), 1);
    assert_eq!(pool.lock().unwrap().blocks(), 0);
    assert!(!pool.lock().unwrap().trim_pending);
}

#[test]
fn cpu_b120_required_staging_takes_matured_block_before_spare_trim() {
    let mut pool = Pool::new(0);
    pool.add(7u8, 0);
    let len = BLOCK / 2;
    let (first, _, _) = pool.take_existing(len, 512, 0, 0).unwrap();
    let (second, _, _) = pool.take_existing(len, 512, 0, 0).unwrap();
    pool.give_after(first, 0, 2);
    pool.give_after(second, 0, 2);
    assert!(pool.take_existing(len, 512, REST - 1, 2).is_none());
    assert!(pool.take_existing(len, 512, REST, 1).is_none());
    let (piece, owner, again) = pool.take_existing(len, 512, REST, 2).unwrap();
    assert_eq!(piece, first);
    assert_eq!(owner, 7);
    assert!(again);
    pool.reclaim_at(REST, 2, 0, true);
    assert_eq!(pool.blocks(), 1);
    pool.give_after(piece, REST, 3);
    pool.reclaim_at(2 * REST, 3, 0, true);
    assert_eq!(pool.blocks(), 0);
}

/// An object the host texture holds and releases when it goes: its piece
/// is free then.
#[repr(C)]
struct Reclaim {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    piece: Piece,
    native: Option<NativeKind>,
    private_landed: std::sync::atomic::AtomicBool,
    #[cfg(test)]
    test_return: Option<Box<dyn FnOnce(Piece, bool) + Send>>,
}

/// A private-only return token for the exact placed upload notice. Its
/// own COM reference keeps the notice alive through local resource
/// teardown, even if the driver's private-data reference goes first.
/// Dropping the token without proof leaves ordinary retirement intact.
pub(crate) struct PrivateNativeUpload(IUnknown);

impl PrivateNativeUpload {
    /// SAFETY: the source has never been issued, or its exact last native
    /// reader has completed. No ordinary recording or future reader owns
    /// the source. The caller's resource reference must already be dropped.
    pub(crate) unsafe fn release_landed(self) {
        // Only native_placed constructs this token, from its own exact
        // Reclaim interface. Our COM reference prevents destruction here.
        let notice = unsafe { &*self.0.as_raw().cast::<Reclaim>() };
        notice.private_landed.store(true, Ordering::Release);
        drop(self);
    }
}

fn reclaim_boundary(private_landed: bool, ordinary: impl FnOnce() -> u64) -> u64 {
    if private_landed { 0 } else { ordinary() }
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RECLAIM: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    const E_NOINTERFACE: HRESULT = HRESULT(0x8000_4002_u32 as i32);
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Reclaim>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Reclaim>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            #[allow(unused_mut)]
            let mut gone = Box::from_raw(this.cast::<Reclaim>());
            let proved = gone.private_landed.load(Ordering::Acquire);
            #[cfg(test)]
            if let Some(test_return) = gone.test_return.take() {
                test_return(gone.piece, proved);
                return left;
            }
            // Exact private completion removes only the unrelated
            // ordinary watermark. Keep the normal rest/teardown delay
            // and fresh-tail restriction; this is not alias permission.
            let after = reclaim_boundary(proved, return_after);
            if let Some(kind) = gone.native {
                lock(kind.pool()).give_after(gone.piece, now(), after);
            } else {
                lock(&TEXTURES).give_after(gone.piece, now(), after);
            }
        }
        left
    }
}

/// Whether textures of 64 KiB and less are placed at multiples of 4 KiB in
/// their block, where the host allows it (as before; `VICTORY_POOL_SMALL=0`:
/// at multiples of 64 KiB, as every other texture).
///
/// Ported from Belobug/VIctory-Belobug-AMD c278f0d, where 64 KiB multiples
/// are the default: the two device losses of the night of 2026-11-25 with
/// the pool in that fork's report (runs steps-ab2 and start-3) faulted in
/// the same kind of texture: 256x256, block-compressed, 7 levels, placed at
/// a 4 KiB multiple that is no 64 KiB one (offsets 0x406000 and 0x3fe6000 of
/// their blocks), never used before, read by the card the moment its slot
/// was made; the descriptor's base of both lies 0xa000 into the piece, on a
/// 64 KiB multiple, and its first level of 32 KiB from there ends 0x2000
/// past the piece. Why the card faulted there is not proven; textures at
/// 64 KiB multiples have none of that, for some memory (at most 60 KiB a
/// small texture).
fn small_placement() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_POOL_SMALL") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_POOL_SMALL").is_none_or(|v| v != "0"))
}

/// Diagnostics: whether the card reads a pooled texture inside the piece it
/// was placed in. A block's address is taken as the lowest of its textures'
/// descriptor bases less their pieces' starts (a texture's first level may
/// lie past its piece's start, never before it); a texture whose first level
/// the card would read from past its piece's end is said loudly. (Ported
/// from Belobug/VIctory-Belobug-AMD c278f0d.)
#[cfg(feature = "diagnostics")]
fn where_the_card_reads(heap: &ID3D12Heap, texture: &ID3D12Resource, piece: Piece) {
    static BLOCKS: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
    static SAID: AtomicU64 = AtomicU64::new(0);
    let Some(base) = crate::book::address(texture) else { return };
    let Some(seen) = base.checked_sub(piece.start) else { return };
    let raw = heap.as_raw() as usize;
    let block = {
        let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
        match blocks.iter_mut().find(|b| b.0 == raw) {
            Some(b) => {
                b.1 = b.1.min(seen);
                b.1
            }
            None => {
                if blocks.len() >= 4096 {
                    blocks.remove(0);
                }
                blocks.push((raw, seen));
                seen
            }
        }
    };
    let into = base - block - piece.start;
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    // The first level's bytes, as a copy would have them.
    let mut level = 0u64;
    if let Some(host) = crate::host::made_host() {
        // SAFETY: plain query of a valid description.
        unsafe { host.device.GetCopyableFootprints(&desc, 0, 1, 0, None, None, None, Some(&raw mut level)) };
    }
    if into + level > piece.len {
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 50 || n.is_power_of_two() {
            tracing::error!(
                times = n,
                base = format_args!("{base:#x}"),
                piece_start = format_args!("{:#x}", piece.start),
                piece_len = format_args!("{:#x}", piece.len),
                into = format_args!("{into:#x}"),
                first_level_bytes = format_args!("{level:#x}"),
                width = desc.Width,
                height = desc.Height,
                levels = desc.MipLevels,
                format = desc.Format.0,
                "POOL: the card reads a pooled texture's first level past the end of the piece it was placed in"
            );
        }
    }
    // Every placement offset and where the first level lies, a few of them.
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    if into > 0 && SHOWN.fetch_add(1, Ordering::Relaxed) < 40 {
        tracing::info!(
            into = format_args!("{into:#x}"),
            piece_start = format_args!("{:#x}", piece.start),
            piece_len = format_args!("{:#x}", piece.len),
            width = desc.Width,
            height = desc.Height,
            levels = desc.MipLevels,
            format = desc.Format.0,
            alignment = desc.Alignment,
            "pool: a texture's first level lies past its piece's start"
        );
    }
}

/// Textures made in the last second ([`fresh`]), and when.
static RECENT: Mutex<VecDeque<(usize, u64)>> = Mutex::new(VecDeque::new());

/// Whether `texture` was made in a block in the last second.
pub(crate) fn fresh(texture: &ID3D12Resource) -> bool {
    let raw = texture.as_raw() as usize;
    let since = now().saturating_sub(1000);
    RECENT.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().take_while(|r| r.1 >= since).any(|r| r.0 == raw)
}

fn made_now(texture: &ID3D12Resource) {
    let now = now();
    let raw = texture.as_raw() as usize;
    {
        let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
        while recent.front().is_some_and(|r| r.1 + 1000 < now) {
            recent.pop_front();
        }
        recent.push_back((raw, now));
    }
    if !crate::descriptor::host::show_new_later() {
        return;
    }
    let begun = crate::host::submissions().0;
    NEWEST_BEGUN.fetch_max(begun, Ordering::Relaxed);
    let mut unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    let finished = crate::host::submissions().1;
    // Those every submission begun before them has left behind are no
    // one's concern any more (and a raw pointer may come again).
    unseen.retain(|_, b| *b > finished);
    unseen.insert(raw, begun);
}

/// Pooled textures made while submissions begun before them may still run:
/// the submissions begun when each was made (with
/// `crate::descriptor::host::show_new_later` only). Ported from
/// Belobug/VIctory-Belobug-AMD 4cd2d13.
static UNSEEN: std::sync::LazyLock<Mutex<std::collections::HashMap<usize, u64>>> = std::sync::LazyLock::new(Default::default);
/// The newest of those numbers (nothing to look up once it has finished).
static NEWEST_BEGUN: AtomicU64 = AtomicU64::new(0);

/// Whether a texture was made in a block while a submission begun before
/// it may still run ([`begun_before`]).
fn any_unseen() -> bool {
    NEWEST_BEGUN.load(Ordering::Relaxed) > crate::host::submissions().1
}

/// The submissions begun when `texture` was made in a block, if one of
/// those may still be on the card: lists already sent then must not find it
/// in a slot they read by index (`crate::descriptor::host::show_new_later`).
/// Every device loss with the pool in the report of
/// Belobug/VIctory-Belobug-AMD (runs n08, n11, n15, steps-ab2, start-3 and a
/// user's play-1125-2107) was a page fault at the first byte of a texture
/// made that very millisecond, its title slot changed "at once" while lists
/// sent before it read that slot by index.
pub(crate) fn begun_before(texture: &ID3D12Resource) -> Option<u64> {
    if !any_unseen() {
        return None;
    }
    let finished = crate::host::submissions().1;
    let raw = texture.as_raw() as usize;
    let unseen = UNSEEN.lock().unwrap_or_else(|e| e.into_inner());
    unseen.get(&raw).copied().filter(|&begun| begun > finished)
}

/// Complete an unpublished placed allocation. On failure keep its piece
/// unavailable until both local native references have been released.
/// After notice creation only the notice owns the return obligation;
/// even a failed attachment might have retained a reference to it.
fn finish_placement<B, R, N>(heap: B, created: bool, buffer: Option<R>,
    notice: impl FnOnce() -> N, attach: impl FnOnce(&R, &N) -> bool,
    return_failed: impl FnOnce()) -> Option<(B, R)> {
    let buffer = match (created, buffer) {
        (true, Some(buffer)) => buffer,
        (_, partial) => {
            drop(partial);
            drop(heap);
            return_failed();
            return None;
        }
    };
    let notice = notice();
    if !attach(&buffer, &notice) {
        // No recording has seen this resource. Do not publish a resource
        // without a return hook or release our notice before native
        // teardown. A retained notice may delay the return further.
        drop(buffer);
        drop(heap);
        drop(notice);
        return None;
    }
    drop(notice);
    Some((heap, buffer))
}

fn placed_reclaim_notice(piece: Piece, native: Option<NativeKind>) -> IUnknown {
    let raw = Box::into_raw(Box::new(Reclaim { methods: &RECLAIM.0, references: AtomicU32::new(1), piece, native,
        private_landed: std::sync::atomic::AtomicBool::new(false),
        #[cfg(test)]
        test_return: None,
    }));
    // SAFETY: our COM notice starts with exactly one owned reference.
    unsafe { IUnknown::from_raw(raw.cast()) }
}

fn return_failed_placement(piece: Piece, native: Option<NativeKind>) {
    // Failed creation is not proof that the driver never touched these
    // bytes. Preserve the ordinary age/fence boundary and used_to.
    let after = return_after();
    let pool = native.map_or(&TEXTURES, NativeKind::pool);
    lock(pool).give_after(piece, now(), after);
}

#[test]
fn cpu_b210_private_native_notice_requires_exact_proof_and_last_reference() {
    use std::sync::Arc;
    let pool = Arc::new(Mutex::new(Pool::new(0)));
    let (proved, uncertain, ordinary) = {
        let mut p = pool.lock().unwrap();
        p.add(1u8, 0);
        (p.cut_fresh(BLOCK / 4, 512).unwrap().0,
         p.cut_fresh(BLOCK / 4, 512).unwrap().0,
         p.cut_fresh(BLOCK / 2, 512).unwrap().0)
    };
    // Exercise the real COM notice's AddRef/Release and proof bit, but
    // route its final return to a local CPU-only allocator. A fake
    // ordinary boundary of 8 never lands when the last host start is 7.
    let make = |piece| {
        let pool = pool.clone();
        let notice = placed_reclaim_notice(piece, Some(NativeKind::Upload));
        // SAFETY: this is our exact notice with its sole initial reference.
        unsafe { (*notice.as_raw().cast::<Reclaim>()).test_return = Some(Box::new(move |piece, proof| {
            let after = reclaim_boundary(proof, || 8);
            pool.lock().unwrap().give_after(piece, 0, after);
        })); }
        notice
    };
    let notice = make(proved);
    let resource_ref = notice.clone();
    let retained = notice.clone();
    let token = PrivateNativeUpload(notice);
    drop(resource_ref);
    assert!(pool.lock().unwrap().resting.is_empty());
    // The owner's exact private fence (or never-issued ownership)
    // licenses this token only, not another notice or a surviving ref.
    unsafe { token.release_landed(); }
    assert!(pool.lock().unwrap().resting.is_empty());
    drop(retained);
    assert_eq!(pool.lock().unwrap().resting.front(), Some(&(REST, 0, proved)));

    let notice = make(uncertain);
    let resource_ref = notice.clone();
    let token = PrivateNativeUpload(notice);
    drop(resource_ref);
    drop(token); // no receipt: no special retirement
    drop(make(ordinary));
    {
        let p = pool.lock().unwrap();
        assert_eq!(p.resting.iter().copied().collect::<Vec<_>>(),
            [(REST, 0, proved), (REST, 8, uncertain), (REST, 8, ordinary)]);
        assert_eq!(p.reusable_bytes(), 0);
    }
    assert_eq!(try_sweep_pool(&pool, REST - 1, 7, Some(0), true), 0);
    assert_eq!(try_sweep_pool(&pool, REST, 7, Some(0), true), 0);
    {
        let mut p = pool.lock().unwrap();
        assert_eq!(p.reusable_bytes(), proved.len);
        assert!(p.cut_fresh(512, 512).is_none(), "proof is not placed-resource alias permission");
        assert_eq!(p.resting.len(), 2);
    }
    assert_eq!(try_sweep_pool(&pool, REST, 8, Some(0), true), 1);
    assert_eq!(pool.lock().unwrap().blocks(), 0);
}

#[test]
fn cpu_b205_placement_failure_retains_piece_until_native_teardown() {
    use std::cell::RefCell;
    use std::rc::Rc;
    type Events = RefCell<Vec<&'static str>>;
    struct Probe<'a> {
        name: &'static str,
        events: &'a Events,
        pool: &'a Mutex<Pool<u8>>,
    }
    impl Drop for Probe<'_> {
        fn drop(&mut self) {
            let pool = self.pool.try_lock().expect("native teardown is unlocked");
            assert!(pool.resting.is_empty(), "piece returned before native teardown");
            assert!(pool.blocks[0].as_ref().unwrap().free.spans.is_empty());
            self.events.borrow_mut().push(self.name);
        }
    }
    struct Notice<'a> {
        events: &'a Events,
        pool: &'a Mutex<Pool<u8>>,
        piece: Piece,
    }
    impl Drop for Notice<'_> {
        fn drop(&mut self) {
            self.events.borrow_mut().push("notice");
            self.pool.lock().unwrap().give_after(self.piece, 0, 7);
        }
    }
    struct Resource<'a> {
        _probe: Probe<'a>,
        notice: RefCell<Option<Rc<Notice<'a>>>>,
    }

    // Partial failed output, successful HRESULT without output, failed
    // attachment with and without retained refs, and actual publication.
    for mode in 0..5 {
        let pool = Mutex::new(Pool::new(0));
        let (piece, other) = {
            let mut p = pool.lock().unwrap();
            p.add(1u8, 0);
            let piece = p.cut_fresh(BLOCK / 2, 512).unwrap().0;
            let other = p.cut_fresh(BLOCK / 2, 512).unwrap().0;
            (piece, other)
        };
        let events = Events::new(Vec::new());
        let external = RefCell::new(None);
        let probe = |name| Probe { name, events: &events, pool: &pool };
        let buffer = (mode != 1).then(|| Resource {
            _probe: probe("resource"), notice: RefCell::new(None),
        });
        let published = finish_placement(probe("heap"), mode != 0, buffer, || {
            assert!(mode >= 2);
            Rc::new(Notice { events: &events, pool: &pool, piece })
        }, |resource, notice| {
            if mode >= 3 {
                *resource.notice.borrow_mut() = Some(notice.clone());
            }
            if mode == 3 {
                *external.borrow_mut() = Some(notice.clone());
            }
            mode == 4
        }, || {
            events.borrow_mut().push("return");
            pool.lock().unwrap().give_after(piece, 0, 7);
        });
        if mode == 4 {
            let (heap, buffer) = published.expect("successful attachment publishes");
            assert!(pool.lock().unwrap().resting.is_empty());
            assert_eq!(pool.lock().unwrap().reusable_bytes(), 0);
            drop(heap);
            drop(buffer);
            assert_eq!(*events.borrow(), ["heap", "resource", "notice"]);
        } else {
            assert!(published.is_none());
            if mode == 3 {
                assert_eq!(*events.borrow(), ["resource", "heap"]);
                assert!(pool.lock().unwrap().resting.is_empty());
                assert_eq!(pool.lock().unwrap().reusable_bytes(), 0);
                drop(external.borrow_mut().take());
            }
            let expected: &[&str] = match mode {
                0 => &["resource", "heap", "return"],
                1 => &["heap", "return"],
                _ => &["resource", "heap", "notice"],
            };
            assert_eq!(&*events.borrow(), expected);
        }
        let mut p = pool.lock().unwrap();
        assert_eq!(p.reusable_bytes(), 0);
        assert_eq!(p.resting.len(), 1, "one exact return obligation");
        assert_eq!(p.resting.front(), Some(&(REST, 7, piece)));
        assert!(!p.mature_returns(REST - 1, 7));
        assert!(!p.mature_returns(REST, 6));
        assert_eq!(p.resting.len(), 1);
        p.mature_returns(REST, 7);
        assert!(p.resting.is_empty());
        assert_eq!(p.reusable_bytes(), piece.len);
        assert!(p.cut_fresh(512, 512).is_none(), "failed placed range is not a fresh tail");
        p.give_after(other, 0, 8);
        assert!(p.mature_returns(REST, 8));
        assert_eq!(p.detach_excess(0, true).release(false), 1);
    }
}

/// Independently mapped native upload resource (offset zero to callers).
/// No resource aliasing in a live block; unsupported or failed placements
/// return None so Host::upload_buffer retains its committed fallback.
pub(crate) fn native_upload(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC,
    policy: crate::residency::UploadGrowth) -> Option<(ID3D12Resource, *mut u8)> {
    native_upload_inner(device, desc, policy, false).map(|(buffer, data, _)| (buffer, data))
}

pub(crate) fn native_upload_private(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC)
    -> Option<(ID3D12Resource, *mut u8, PrivateNativeUpload)> {
    let (buffer, data, token) = native_upload_inner(device, desc,
        crate::residency::UploadGrowth::Speculative, true)?;
    Some((buffer, data, token.expect("private native upload must own its notice")))
}

fn native_upload_inner(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC,
    policy: crate::residency::UploadGrowth, private: bool)
    -> Option<(ID3D12Resource, *mut u8, Option<PrivateNativeUpload>)> {
    if !native_uploads_on() || desc.Width > BLOCK / 2 || crate::residency::critical_commit() {
        return None;
    }
    let (buffer, token) = native_placed(device, desc, NativeKind::Upload, policy, private)?;
    let mut data = std::ptr::null_mut();
    unsafe { buffer.Map(0, None, Some(&mut data)) }.ok()?;
    if data.is_null() {
        // SAFETY: Map succeeded, but did not provide a usable pointer.
        unsafe { buffer.Unmap(0, None) };
        return None;
    }
    // Committed upload callers expect fresh zeroed storage.
    unsafe { std::ptr::write_bytes(data.cast::<u8>(), 0, desc.Width as usize) };
    #[cfg(feature = "diagnostics")]
    crate::book::made(&buffer, || "a native upload buffer in a block".into());
    NativeKind::Upload.placed(desc.Width);
    Some((buffer, data.cast(), token))
}

/// Only callers with list-owned, written-before-read scratch resources opt
/// in. Other device-local callers keep their committed allocation path.
pub(crate) fn native_local(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC, list_owned: bool) -> Option<ID3D12Resource> {
    if !list_owned || !native_locals_on()
        || !local_eligible(desc, true, true, false)
        || crate::residency::pressured() || crate::residency::critical_commit()
    {
        return None;
    }
    let (buffer, _) = native_placed(device, desc, NativeKind::Local, crate::residency::UploadGrowth::ExistingRequired, false)?;
    // Preserve the committed UAV path's wait for the GPU mapping.
    NativeKind::Local.count(MAP_WAITS, 1);
    crate::host::mapped(device).ok()?;
    #[cfg(feature = "diagnostics")]
    crate::book::made(&buffer, || "a native local buffer in a block".into());
    NativeKind::Local.placed(desc.Width);
    Some(buffer)
}

/// Native host backing for a title buffer or window. Unlike upload heaps,
/// custom write-back L0 memory permits the CPU and shaders to write, which
/// preserves Shadow's existing refresh and copy-back contract. This is a
/// different physical allocation from title memory and from every other
/// live resource. The ordinary committed path remains the fallback.
pub(crate) fn native_title_shared(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC, backing: ShadowBacking) -> Option<(ID3D12Resource, *mut u8)> {
    if !backing.enabled()
        || !local_eligible(desc, true, true, false)
        || crate::residency::pressured() || crate::residency::critical_commit()
    {
        return None;
    }
    let kind = backing.kind();
    let (buffer, _) = native_placed(device, desc, kind, crate::residency::upload_growth_policy(), false)?;
    kind.count(MAP_WAITS, 1);
    crate::host::mapped(device).ok()?;
    let mut data = std::ptr::null_mut();
    unsafe { buffer.Map(0, None, Some(&mut data)) }.ok()?;
    if data.is_null() {
        // SAFETY: Map succeeded but did not return a usable pointer.
        unsafe { buffer.Unmap(0, None) };
        return None;
    }
    // Shadow refreshes only the ranges used; preserve zero initial bytes
    // for the untouched ranges, including padding at the end of a view.
    unsafe { std::ptr::write_bytes(data.cast::<u8>(), 0, desc.Width as usize) };
    #[cfg(feature = "diagnostics")]
    crate::book::made(&buffer, || if backing == ShadowBacking::Window { "a native title window in a block" } else { "a native registered title buffer in a block" }.into());
    kind.placed(desc.Width);
    Some((buffer, data.cast()))
}

fn native_footprint_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NATIVE_BUFFER_FOOTPRINT").is_some_and(|v| v == "1"))
}

/// Standard, non-tight-aligned D3D12 buffers have 64 KiB allocation
/// alignment and their allocation size is Width rounded up to that alignment.
/// https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-getresourceallocationinfo
/// Do not extrapolate this rule to textures, unusual flags or explicit
/// alignment. Keep the driver's query for anything outside the exact
/// native buffer descriptors that our own callers construct.
fn native_allocation_info(desc: &D3D12_RESOURCE_DESC, on: bool, query: impl FnOnce() -> D3D12_RESOURCE_ALLOCATION_INFO) -> D3D12_RESOURCE_ALLOCATION_INFO {
    if on
        && (desc.Flags == D3D12_RESOURCE_FLAG_NONE || desc.Flags == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        && local_eligible(&D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..*desc }, true, true, false)
    {
        let alignment = u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
        return D3D12_RESOURCE_ALLOCATION_INFO { SizeInBytes: desc.Width.next_multiple_of(alignment), Alignment: alignment };
    }
    query()
}

/// Common allocation and native final-release path for all heap classes.
/// Fresh, disjoint physical ranges never alias earlier resources in a heap.
fn native_placed(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC, kind: NativeKind,
    policy: crate::residency::UploadGrowth, private: bool) -> Option<(ID3D12Resource, Option<PrivateNativeUpload>)> {
    // Do not hold the pool lock across the driver query. The actual take
    // rechecks capacity and exact size/alignment after a racing allocation.
    let clock = || (now(), crate::host::submissions().1);
    let nonlocal = !matches!(kind, NativeKind::Local);
    if !may_take_fresh_from(kind.pool(), desc.Width, NATIVE_BUFFER_BLOCKS, clock, nonlocal) {
        kind.count(SKIPPED, 1);
        return None;
    }
    let info = native_allocation_info(desc, native_footprint_on(), || {
        kind.count(QUERIES, 1);
        unsafe { device.GetResourceAllocationInfo(0, &[*desc]) }
    });
    if info.SizeInBytes == u64::MAX || info.SizeInBytes < desc.Width {
        return None;
    }
    let taken = take_fresh_from(kind.pool(), info.SizeInBytes, info.Alignment, NATIVE_BUFFER_BLOCKS, clock, nonlocal, || {
        // Account for fresh CPU-mapped backing, not every placed
        // suballocation. The actual upload allocation may be a whole
        // 64 MiB block, even when the requested resource is small.
        let _growth = match kind {
            NativeKind::Local => None,
            // This optional placed alternative can fall back to the
            // caller's exact committed resource. Do not spend required
            // allocation priority on a fresh, full-sized pool heap.
            _ => match crate::residency::begin_placed_upload_growth(BLOCK, policy) {
                Some(growth) => Some(growth),
                None => return Growth::Deferred,
            },
        };
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: BLOCK,
            Properties: kind.heap_properties(),
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        if let Err(error) = unsafe { device.CreateHeap(&heap_desc, &mut heap) } {
            crate::residency::allocation_error(&error);
            // Native growth runs unlocked. Keep both the cap slot and
            // OS permit live through release of any partial result.
            drop(heap);
            return Growth::Failed;
        }
        let Some(heap) = heap else { return Growth::Failed; };
        kind.count(HEAPS, 1);
        if let Err(error) = crate::host::resident(device, &heap) {
            crate::residency::allocation_error(&error);
            drop(heap);
            return Growth::Failed;
        }
        Growth::Made(heap)
    });
    let (piece, heap, _) = taken?;
    let mut buffer: Option<ID3D12Resource> = None;
    let made = unsafe {
        device.CreatePlacedResource(&heap, piece.start, desc, kind.state(), None, &mut buffer)
    };
    if let Err(error) = &made {
        crate::residency::allocation_error(error);
    }
    const KEY: GUID = GUID::from_u128(0x4ad534bf_99c0_4f5b_8e77_77b2100976ae);
    let mut token = None;
    let (heap, buffer) = finish_placement(heap, made.is_ok(), buffer,
        || placed_reclaim_notice(piece, Some(kind)),
        |buffer, notice| {
            let attached = unsafe { buffer.SetPrivateDataInterface(&KEY, notice) }.is_ok();
            if attached && private {
                // Only the private upload API requests this exact notice.
                token = Some(PrivateNativeUpload(notice.clone()));
            }
            attached
        },
        || return_failed_placement(piece, Some(kind)))?;
    drop(heap);
    Some((buffer, token))
}

/// A texture of `desc` (no target, depth or unordered access) in a block;
/// `None`: not pooled, or the host refused.
///
/// # Safety
/// `desc` is a valid description.
pub(crate) unsafe fn texture(
    device: &ID3D12Device,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    if !on() {
        return None;
    }
    // Small textures lie at multiples of 4 KiB where the host allows it
    // (the top mip is 64 KiB at most) and [`small_placement`] says so: 64 KiB
    // each otherwise.
    // SAFETY: the caller's description.
    let mut d = unsafe { *desc };
    d.Alignment = if small_placement() { u64::from(D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) } else { 0 };
    // SAFETY: plain queries.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    if info.SizeInBytes == u64::MAX || info.Alignment != d.Alignment {
        d.Alignment = 0;
        info = unsafe { device.GetResourceAllocationInfo(0, &[d]) };
    }
    if info.SizeInBytes == u64::MAX {
        return None;
    }
    let ripe = Ripe::now();
    if info.SizeInBytes == 0 || info.SizeInBytes > if ripe.ahead > 0 { BLOCK } else { BLOCK / 2 } {
        return None;
    }
    let mut failed_heap = None;
    let taken = {
        let mut p = reclaim_for_allocation(&TEXTURES, || (now(), crate::host::submissions().1),
            None, false, |_, _| false);
        p.take_ripe_reclaimed(info.SizeInBytes, info.Alignment.max(1), now(), Ripe::now(), || {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: BLOCK,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
            };
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: plain creation.
            if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, "no block of texture memory");
                failed_heap = heap;
                return Growth::Failed;
            }
            if let Some(h) = &heap
                && let Err(e) = crate::host::resident(device, h).and_then(|()| crate::host::mapped(device))
            {
                tracing::warn!(error = %e, "a block of texture memory is not resident");
                failed_heap = heap;
                return Growth::Failed;
            }
            heap.into()
        })
    };
    drop(failed_heap);
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (piece, heap, again) = taken?;
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: the piece is no one else's; the heap lives while a piece of
    // it is taken.
    let result = unsafe { device.CreatePlacedResource(&heap, piece.start, &d, state, None, &mut made) };
    if let Err(error) = &result {
        crate::residency::allocation_error(error);
    }
    const KEY: GUID = GUID::from_u128(0x6f0e2f0c_5a59_4b1e_9a3f_7f4d2c9be713);
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    let (heap, made) = finish_placement(heap, result.is_ok(), made,
        || placed_reclaim_notice(piece, None),
        |buffer, notice| unsafe { buffer.SetPrivateDataInterface(&KEY, notice) }.is_ok(),
        || return_failed_placement(piece, None))?;
    made_now(&made);
    #[cfg(feature = "diagnostics")]
    {
        crate::book::made(&made, || "a texture in a block".into());
        where_the_card_reads(&heap, &made, piece);
        crate::book::block(&heap, &made, piece.start, BLOCK);
        crate::book::note(made.as_raw() as usize, || {
            let block = lock(&TEXTURES).blocks.get(piece.block).and_then(Option::as_ref).map(|b| (b.made, b.since));
            let (submission, since) = block.unwrap_or_default();
            format!(
                "; piece {:#x}+{:#x} of block {} {:#x} made {:.1} s before it at submission {submission}, used before: {again}, made at submissions {:?}",
                piece.start,
                piece.len,
                piece.block,
                heap.as_raw() as usize,
                now().saturating_sub(since) as f64 / 1e3,
                crate::host::submissions()
            )
        });
    }
    Some(made)
}

#[cfg(test)]
mod native_title_test;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_native_buffer_footprint_eliminates_driver_query() {
        let calls = std::cell::Cell::new(0);
        for flags in [D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS] {
            for (width, size) in [(1, 65536), (65535, 65536), (65536, 65536), (65537, 131072), (BLOCK / 2, BLOCK / 2)] {
                let desc = D3D12_RESOURCE_DESC { Flags: flags, ..local_desc(width) };
                let query = || {
                    calls.set(calls.get() + 1);
                    D3D12_RESOURCE_ALLOCATION_INFO { SizeInBytes: size, Alignment: 65536 }
                };
                let info = native_allocation_info(&desc, true, query);
                assert_eq!((info.SizeInBytes, info.Alignment), (size, 65536));
                assert_eq!(calls.get(), 0, "standard buffers must not ask the driver");
            }
        }
        let d = local_desc(65537);
        for (desc, on) in [
            (d, false),
            (D3D12_RESOURCE_DESC { Alignment: 4096, ..d }, true),
            (D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, ..d }, true),
            (D3D12_RESOURCE_DESC { Width: 0, ..d }, true),
            (D3D12_RESOURCE_DESC { Width: BLOCK / 2 + 1, ..d }, true),
            (D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, ..d }, true),
            (D3D12_RESOURCE_DESC { Height: 2, ..d }, true),
        ] {
            let info = native_allocation_info(&desc, on, || {
                calls.set(calls.get() + 1);
                D3D12_RESOURCE_ALLOCATION_INFO { SizeInBytes: 987654, Alignment: 4096 }
            });
            assert_eq!((info.SizeInBytes, info.Alignment), (987654, 4096));
        }
        assert_eq!(calls.get(), 7);
    }

    #[test]
    #[ignore = "physical allocation-info comparison and scratch readback; run alone on GPU"]
    fn native_buffer_footprint_matches_driver_and_scratch_skips_queries() {
        let expected = std::env::var_os("VICTORY_EXPECT_NATIVE_FOOTPRINT").is_some_and(|v| v == "1");
        let host = crate::host::host().expect("native device");
        for flags in [D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS] {
            for width in [1, 256, 65535, 65536, 65537, 4 << 20, BLOCK / 2] {
                let desc = D3D12_RESOURCE_DESC { Flags: flags, ..local_desc(width) };
                let info = unsafe { host.device.GetResourceAllocationInfo(0, &[desc]) };
                assert_eq!((info.SizeInBytes, info.Alignment), (width.next_multiple_of(65536), 65536));
            }
        }
        let before = NativeKind::Local.snapshot();
        native_local_indirect_growth_copy_and_lifetime();
        let after = NativeKind::Local.snapshot();
        assert_eq!(after[PLACED] - before[PLACED], 2, "both scratch allocations must be native");
        assert_eq!(after[QUERIES] - before[QUERIES], if expected { 0 } else { 2 });
        assert_eq!(after[MAP_WAITS] - before[MAP_WAITS], 2, "residency protection is unchanged");
        eprintln!("two scratch placements, {} allocation-info queries, two mapping waits", after[QUERIES] - before[QUERIES]);
    }

    #[test]
    fn native_window_backing_has_its_own_bounded_writeback_pool() {
        let window = ShadowBacking::Window.kind();
        let title = ShadowBacking::Registered.kind();
        assert!(!std::ptr::eq(window.pool(), title.pool()));
        assert!(!std::ptr::eq(window.pool(), NativeKind::Local.pool()));
        assert!(!std::ptr::eq(window.pool(), NativeKind::Upload.pool()));
        let heap = window.heap_properties();
        assert_eq!(heap.Type, D3D12_HEAP_TYPE_CUSTOM);
        assert_eq!(heap.CPUPageProperty, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK);
        assert_eq!(heap.MemoryPoolPreference, D3D12_MEMORY_POOL_L0);
        assert_eq!(window.state(), D3D12_RESOURCE_STATE_COMMON);
        // Window backing is bounded independently, with fresh ranges
        // only. A failed admission leaves the original allocation path.
        let mut pool = Pool::new(0);
        let mut makes = 0;
        for _ in 0..4 {
            assert!(pool.take_fresh(BLOCK / 2, 64 << 10, 0, NATIVE_BUFFER_BLOCKS, || {
                makes += 1;
                Some(())
            }).is_some());
        }
        assert_eq!(makes, 2);
        assert!(!pool.may_take_fresh(1, 0, NATIVE_BUFFER_BLOCKS));
        assert!(local_eligible(&local_desc(256), true, true, false));
        assert!(!local_eligible(&local_desc(BLOCK / 2 + 1), true, true, false));
        assert!(!local_eligible(&local_desc(256), true, true, true));
    }

    #[test]
    fn native_title_class_has_independent_writeback_heap_and_bounds() {
        let title = NativeKind::Title;
        assert!(!std::ptr::eq(title.pool(), NativeKind::Local.pool()));
        assert!(!std::ptr::eq(title.pool(), NativeKind::Upload.pool()));
        let properties = title.heap_properties();
        assert_eq!(properties.Type, D3D12_HEAP_TYPE_CUSTOM);
        assert_eq!(properties.CPUPageProperty, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK);
        assert_eq!(properties.MemoryPoolPreference, D3D12_MEMORY_POOL_L0);
        assert_eq!(title.state(), D3D12_RESOURCE_STATE_COMMON);
        let desc = local_desc(BLOCK / 2);
        assert!(local_eligible(&desc, true, true, false));
        assert!(!local_eligible(&local_desc(BLOCK / 2 + 1), true, true, false));
        assert!(!local_eligible(&desc, true, false, false));
        assert!(!local_eligible(&desc, true, true, true));
    }

    #[test]
    fn native_churn_skips_driver_query_when_no_fresh_capacity() {
        let mut pool = Pool::new(0);
        let (a, _, _) = pool.take_fresh(BLOCK / 2, 65536, 0, 1, || Some(1)).unwrap();
        let (b, _, _) = pool.take_fresh(BLOCK / 2, 65536, 0, 1, || Some(1)).unwrap();
        pool.give_after(a, 0, 0);
        let queries = std::cell::Cell::new(0);
        let query = || { queries.set(queries.get() + 1); Some((65536, 65536)) };
        assert!(pool.take_fresh_query(4096, REST, 1, query, || panic!("at cap")).is_none());
        assert_eq!(queries.get(), 0, "released hole cannot be placed again in live heap");
        pool.give_after(b, REST, 0);
        assert!(pool.take_fresh_query(4096, REST * 2, 1, query, || Some(2)).is_some());
        assert_eq!(queries.get(), 1, "whole heap retirement allows new allocation");
    }

    #[test]
    fn native_churn_skips_query_during_growth_backoff() {
        let mut pool: Pool<u32> = Pool::new(0);
        assert!(pool.take_fresh(65536, 65536, 0, 2, || None).is_none());
        let queries = std::cell::Cell::new(0);
        let query = || { queries.set(queries.get() + 1); Some((65536, 65536)) };
        assert!(pool.take_fresh_query(4096, 499, 2, query, || panic!("backoff")).is_none());
        assert_eq!(queries.get(), 0);
        assert!(pool.take_fresh_query(4096, 500, 2, query, || Some(1)).is_some());
        assert_eq!(queries.get(), 1);
    }

    #[test]
    #[ignore = "native heap saturation, GPU copy/readback; run alone on the card"]
    fn native_churn_gpu_saturated_upload_falls_back_without_query() {
        assert!(native_uploads_on(), "set VICTORY_NATIVE_UPLOAD_POOL=1 and VICTORY_POOL_FENCED_RECLAIM=1");
        let host = crate::host::host().expect("native device");
        let kind = NativeKind::Upload;
        let before = kind.snapshot();
        let uploads: Vec<_> = (0..4).map(|_| host.upload_buffer(BLOCK / 2).expect("native upload")).collect();
        let saturated = kind.snapshot();
        assert_eq!(saturated[PLACED] - before[PLACED], 4, "all four must actually be placed");
        assert_eq!(saturated[PLACED_BYTES] - before[PLACED_BYTES], 2 * BLOCK);
        assert_eq!(saturated[HEAPS] - before[HEAPS], 2);
        assert_eq!(saturated[QUERIES] - before[QUERIES], 4);
        let bytes = 4096;
        let (fallback, data) = host.upload_buffer(bytes).expect("committed fallback");
        let after = kind.snapshot();
        assert_eq!(after[PLACED], saturated[PLACED]);
        assert_eq!(after[QUERIES], saturated[QUERIES]);
        assert_eq!(after[SKIPPED] - saturated[SKIPPED], 1);
        assert_eq!(after[COMMITTED] - saturated[COMMITTED], 1);
        assert_eq!(after[COMMITTED_BYTES] - saturated[COMMITTED_BYTES], bytes);
        assert_eq!(after[HEAPS], saturated[HEAPS]);
        let (pooled, pooled_data) = &uploads[3];
        unsafe {
            std::ptr::write_bytes(*pooled_data, 0xA5, bytes as usize);
            std::ptr::write_bytes(data, 0x3C, bytes as usize);
        }
        let readback = host.read_back_buffer(bytes * 2).expect("readback");
        let list = host.new_list().expect("list");
        unsafe {
            list.list.CopyBufferRegion(&readback, 0, pooled, 0, bytes);
            list.list.CopyBufferRegion(&readback, bytes, &fallback, 0, bytes);
        }
        list.close();
        host.execute_sync_internal(&list);
        let mut mapped = std::ptr::null_mut();
        unsafe {
            readback.Map(0, None, Some(&mut mapped)).expect("readback map");
            let read = std::slice::from_raw_parts(mapped.cast::<u8>(), (bytes * 2) as usize);
            assert!(read[..bytes as usize].iter().all(|&b| b == 0xA5));
            assert!(read[bytes as usize..].iter().all(|&b| b == 0x3C));
            readback.Unmap(0, None);
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
        eprintln!("native saturated upload fallback passed: four placements, two heaps, one skipped query, one committed fallback");
    }

    fn local_desc(width: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        }
    }

    #[test]
    fn native_local_accepts_only_bounded_list_owned_uav_buffers() {
        let d = local_desc(256);
        assert!(local_eligible(&d, true, true, false));
        assert!(local_eligible(&local_desc(BLOCK / 2), true, true, false));
        assert!(!local_eligible(&d, false, true, false));
        assert!(!local_eligible(&d, true, false, false));
        assert!(!local_eligible(&d, true, true, true));
        assert!(!local_eligible(&local_desc(0), true, true, false));
        assert!(!local_eligible(&local_desc(BLOCK / 2 + 1), true, true, false));
        assert!(!local_eligible(&D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..d }, true, true, false));
        assert!(!local_eligible(&D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, ..d }, true, true, false));
        assert!(!local_eligible(&D3D12_RESOURCE_DESC { Alignment: 4096, ..d }, true, true, false));
    }

    #[test]
    fn native_local_and_upload_have_distinct_heap_and_release_classes() {
        let upload = NativeKind::Upload;
        let local = NativeKind::Local;
        assert!(!std::ptr::eq(upload.pool(), local.pool()));
        assert_eq!(upload.heap_type(), D3D12_HEAP_TYPE_UPLOAD);
        assert_eq!(local.heap_type(), D3D12_HEAP_TYPE_DEFAULT);
        assert_eq!(upload.state(), D3D12_RESOURCE_STATE_GENERIC_READ);
        assert_eq!(local.state(), D3D12_RESOURCE_STATE_COMMON);
    }

    #[test]
    #[ignore = "native GPU copy and list lifetime; run alone on the GPU"]
    fn native_local_indirect_growth_copy_and_lifetime() {
        use crate::host::transition;
        assert!(native_locals_on(), "set VICTORY_NATIVE_LOCAL_POOL=1 and VICTORY_POOL_FENCED_RECLAIM=1");
        let host = crate::host::host().expect("native device");
        let _ = host.log_messages();
        let list = host.new_list().expect("list");
        let bytes = 4096u64;
        let (upload, data) = host.upload_buffer(bytes * 2).expect("upload");
        unsafe {
            std::ptr::write_bytes(data, 0xA5, bytes as usize);
            std::ptr::write_bytes(data.add(bytes as usize), 0x3C, bytes as usize);
        }
        let first = list.indirect_scratch(bytes).expect("first scratch");
        assert_eq!(list.indirect_state(&first), D3D12_RESOURCE_STATE_COMMON);
        unsafe {
            list.list.ResourceBarrier(&[transition(&first, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.list.CopyBufferRegion(&first, 0, &upload, 0, bytes);
            list.list.ResourceBarrier(&[transition(&first, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.list.ResourceBarrier(&[transition(&first, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)]);
        }
        list.indirect_readable(&first);
        let retained = first.clone();
        let second = list.indirect_scratch(128 << 10).expect("grown scratch");
        assert_eq!(list.indirect_state(&retained), D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(list.indirect_state(&second), D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(lock(&NATIVE_LOCALS).blocks(), 1);
        assert_eq!(lock(&NATIVE_LOCALS).blocks.iter().flatten().map(|b| b.used_to).sum::<u64>(), 192 << 10);
        let ordinary = host.uav_buffer(bytes).expect("ordinary fallback");
        assert_eq!(lock(&NATIVE_LOCALS).blocks.iter().flatten().map(|b| b.used_to).sum::<u64>(), 192 << 10);
        drop(ordinary);
        drop(first);
        assert!(lock(&NATIVE_LOCALS).resting.is_empty());
        let readback = host.read_back_buffer(bytes * 2).expect("readback");
        unsafe {
            assert_ne!(retained.GetGPUVirtualAddress(), second.GetGPUVirtualAddress());
            list.list.ResourceBarrier(&[transition(&second, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.list.CopyBufferRegion(&second, 0, &upload, bytes, bytes);
            list.list.ResourceBarrier(&[
                transition(&second, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&retained, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
            list.list.CopyBufferRegion(&readback, 0, &retained, 0, bytes);
            list.list.CopyBufferRegion(&readback, bytes, &second, 0, bytes);
            list.list.ResourceBarrier(&[
                transition(&retained, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
                transition(&second, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
            ]);
        }
        list.close();
        assert_eq!(host.log_messages(), None, "debug layer reported a recording error");
        host.execute_sync_internal(&list);
        let mut mapped = std::ptr::null_mut();
        unsafe {
            readback.Map(0, None, Some(&mut mapped)).expect("readback map");
            let read = std::slice::from_raw_parts(mapped.cast::<u8>(), (bytes * 2) as usize);
            assert!(read[..bytes as usize].iter().all(|&b| b == 0xA5));
            assert!(read[bytes as usize..].iter().all(|&b| b == 0x3C));
            readback.Unmap(0, None);
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
        // The replaced buffer has a list reference until reset; the native
        // clone still holds it afterwards. The new one remains list-owned.
        assert!(lock(&NATIVE_LOCALS).resting.is_empty());
        list.reset();
        assert!(lock(&NATIVE_LOCALS).resting.is_empty());
        drop(retained);
        assert_eq!(lock(&NATIVE_LOCALS).resting.len(), 1);
        drop(list);
        assert_eq!(lock(&NATIVE_LOCALS).resting.len(), 1);
        drop(second);
        assert_eq!(lock(&NATIVE_LOCALS).resting.len(), 2);
        let finished = crate::host::submissions().1;
        lock(&NATIVE_LOCALS).reclaim_at(u64::MAX, finished, 0, true);
        assert_eq!(lock(&NATIVE_LOCALS).blocks(), 0);
        eprintln!("native local indirect growth copy and lifetime passed");
    }

    #[test]
    fn native_buffer_fresh_ranges_do_not_alias_released_pieces() {
        let mut pool = Pool::new(0);
        let (first, _, _) = pool.take_fresh(65536, 65536, 0, 2, || Some(1)).unwrap();
        let (live, _, _) = pool.take_fresh(65536, 65536, 0, 2, || Some(1)).unwrap();
        pool.give_after(first, 0, 0);
        pool.reclaim_at(REST, 0, 0, true);
        let (next, _, again) = pool.take_fresh(65536, 65536, REST, 2, || Some(2)).unwrap();
        assert_eq!(next.block, live.block);
        assert_eq!(next.start, live.start + live.len);
        assert!(!again, "never alias a previous placed resource in a live block");
    }

    #[test]
    fn native_buffer_fresh_ranges_bound_growth_and_wait_for_completion() {
        let mut pool = Pool::new(0);
        let (first, _, _) = pool.take_fresh(BLOCK / 2, 65536, 0, 1, || Some(1)).unwrap();
        let (second, _, _) = pool.take_fresh(BLOCK / 2, 65536, 0, 1, || Some(1)).unwrap();
        assert_eq!(first.block, second.block);
        assert!(pool.take_fresh(65536, 65536, 0, 1, || Some(2)).is_none(), "bounded pool must fall back");
        pool.give_after(first, 0, 9);
        pool.give_after(second, 0, 9);
        pool.reclaim_at(REST, 8, 0, true);
        assert_eq!(pool.blocks(), 1);
        pool.reclaim_at(REST, 9, 0, true);
        assert_eq!(pool.blocks(), 0);
        let (third, backing, again) = pool.take_fresh(65536, 65536, REST, 1, || Some(2)).unwrap();
        assert_eq!((third.start, backing, again), (0, 2, false));
    }

    #[test]
    #[ignore = "native GPU copy and lifetime; run alone on the GPU"]
    fn native_buffer_upload_copy_and_clone_lifetime() {
        assert!(native_uploads_on(), "set VICTORY_NATIVE_UPLOAD_POOL=1 and VICTORY_POOL_FENCED_RECLAIM=1");
        let host = crate::host::host().expect("native device");
        let size = 4096;
        let (first, data) = host.upload_buffer(size).expect("first upload");
        let (second, other) = host.upload_buffer(size).expect("second upload");
        assert_eq!(lock(&NATIVE_UPLOADS).blocks(), 1, "both must be pooled");
        assert!(lock(&NATIVE_UPLOADS).resting.is_empty());
        unsafe {
            assert_ne!(first.GetGPUVirtualAddress(), second.GetGPUVirtualAddress());
            assert!((0..size as usize).all(|i| *data.add(i) == 0 && *other.add(i) == 0));
            std::ptr::write_bytes(data, 0xA5, size as usize);
            std::ptr::write_bytes(other, 0x3C, size as usize);
        }
        let clone = first.clone();
        drop(first);
        assert!(lock(&NATIVE_UPLOADS).resting.is_empty(), "clone retains native allocation");
        let readback = host.read_back_buffer(size * 2).expect("readback");
        let list = host.new_list().expect("list");
        unsafe {
            list.list.CopyBufferRegion(&readback, 0, &clone, 0, size);
            list.list.CopyBufferRegion(&readback, size, &second, 0, size);
        }
        list.close();
        host.execute_sync_internal(&list);
        let mut mapped = std::ptr::null_mut();
        unsafe {
            readback.Map(0, None, Some(&mut mapped)).expect("readback map");
            let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), (size * 2) as usize);
            assert!(bytes[..size as usize].iter().all(|&b| b == 0xA5));
            assert!(bytes[size as usize..].iter().all(|&b| b == 0x3C));
            readback.Unmap(0, None);
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
        drop(list);
        drop(clone);
        assert_eq!(lock(&NATIVE_UPLOADS).resting.len(), 1);
        drop(second);
        assert_eq!(lock(&NATIVE_UPLOADS).resting.len(), 2);
        let finished = crate::host::submissions().1;
        lock(&NATIVE_UPLOADS).reclaim_at(u64::MAX, finished, 0, true);
        assert_eq!(lock(&NATIVE_UPLOADS).blocks(), 0);
        eprintln!("native upload pool copy and clone lifetime passed");
    }

    #[test]
    fn completion_reclaims_idle_blocks_without_another_allocation_or_budget_tick() {
        let mut pool = Pool::new(2);
        let (a, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (b, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        pool.give_after(a, 0, 4);
        pool.give_after(b, 0, 6);
        // The budget already asked for zero spare blocks, but both are
        // still resting on the same block.
        pool.reclaim_at(REST, 3, 0, true);
        assert_eq!(pool.blocks(), 1);
        pool.completed_at(REST, 4);
        assert_eq!(pool.blocks(), 1);
        assert_eq!(pool.resting.len(), 1);
        pool.completed_at(REST, 5);
        assert_eq!(pool.blocks(), 1);
        pool.completed_at(REST, 6);
        assert_eq!(pool.blocks(), 0);
        assert!(pool.resting.is_empty());
    }

    #[test]
    fn completion_preserves_budget_spares_and_unaged_ranges() {
        let mut pool = Pool::new(2);
        let (piece, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        pool.give_after(piece, 10, 2);
        pool.reclaim_at(0, 0, 1, true);
        pool.completed_at(10 + REST - 1, 2);
        assert_eq!(pool.resting.len(), 1);
        pool.completed_at(10 + REST, 2);
        assert!(pool.resting.is_empty());
        assert_eq!(pool.blocks(), 1);
        assert_eq!(pool.spare, 1);
    }

    #[test]
    fn reclamation_needs_both_age_and_completed_submission() {
        let mut pool = Pool::new(2);
        let (a, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (b, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        pool.give_after(a, 0, 10);
        pool.give_after(b, 0, 5);
        // Neither a completed but young piece nor an old in-flight piece is free.
        pool.reclaim_at(REST - 1, 10, 0, true);
        assert_eq!(pool.resting.len(), 2);
        pool.reclaim_at(REST, 4, 0, true);
        assert_eq!(pool.resting.len(), 2);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.blocks[a.block].as_mut().unwrap().free.take(1, 1).is_none());
        // The later return is independently eligible.
        pool.reclaim_at(REST, 5, 0, true);
        assert_eq!(pool.resting.len(), 1);
        let block = pool.blocks[a.block].as_mut().unwrap();
        assert_eq!(block.free.take(b.len, 1), Some(b.start));
        block.free.give(b.start, b.len);
        assert!(!block.free.whole(BLOCK));
        pool.reclaim_at(REST, 10, 0, true);
        assert_eq!(pool.blocks(), 0);
        assert!(pool.resting.is_empty());
    }

    #[test]
    fn never_submitted_piece_keeps_original_rest_policy() {
        let mut pool = Pool::new(2);
        let (a, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        pool.give(a, 0);
        pool.reclaim_at(REST - 1, u64::MAX, 0, true);
        assert_eq!(pool.blocks(), 1);
        pool.reclaim_at(REST, 0, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn ranges_are_cut_aligned_and_join_again() {
        let mut r = Ranges::new(1024);
        assert_eq!(r.take(100, 64), Some(0));
        assert_eq!(r.take(100, 64), Some(128));
        assert_eq!(r.take(28, 4), Some(100));
        assert_eq!(r.take(2000, 4), None);
        r.give(128, 100);
        r.give(0, 100);
        assert!(!r.whole(1024));
        r.give(100, 28);
        assert!(r.whole(1024));
    }

    #[test]
    fn empty_blocks_stay_while_the_card_has_room() {
        assert_eq!(spares(Some([100, 84, 0, 0]), true), SPARE_KEPT);
        assert_eq!(spares(Some([100, 85, 0, 0]), true), SPARE);
        assert_eq!(spares(Some([100, 10, 0, 0]), false), SPARE);
        assert_eq!(spares(None, true), SPARE);
    }

    #[test]
    fn a_failed_block_is_not_retried_for_each_small_upload() {
        let mut pool: Pool<u32> = Pool::new(2);
        let calls = std::cell::Cell::new(0);
        let refuse = || { calls.set(calls.get() + 1); None };
        for size in [704008, 179720, 179720, 24080, 48648, 524288, 89616, 351760] {
            assert!(pool.take(size, 512, 12, refuse).is_none());
        }
        assert_eq!(calls.get(), 1);
        assert!(pool.take(24080, 512, 1012, || Some(1)).is_some());
    }

    #[test]
    fn budget_tick_reclaims_idle_blocks_without_reusing_live_or_resting_pieces() {
        let mut pool = Pool::new(STAGING_KEPT);
        let (held, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(1)).unwrap();
        let (resting, _, _) = pool.take(BLOCK / 2, 1, 0, || Some(2)).unwrap();
        pool.give(resting, 0);
        for i in 0..12 {
            pool.add(i, 0);
        }
        pool.reclaim(0, SPARE_KEPT, true);
        assert_eq!(pool.blocks(), STAGING_KEPT + 1);
        pool.reclaim(REST - 1, SPARE, true);
        assert_eq!(pool.blocks(), SPARE + 1);
        assert_eq!(pool.resting.len(), 1);
        pool.reclaim(REST, 0, true);
        assert_eq!(pool.blocks(), 1);
        assert!(pool.resting.is_empty());
        pool.give(held, REST);
        pool.reclaim(2 * REST, 0, true);
        assert_eq!(pool.blocks(), 0);
    }

    #[test]
    fn pieces_never_overlap_and_rest_before_they_are_used_again() {
        let mut pool: Pool<u32> = Pool::new(SPARE);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let mut taken: Vec<Piece> = Vec::new();
        for i in 0..500u64 {
            let (p, _, again) = pool.take(65536 * (1 + i % 7), 65536, 0, make).unwrap();
            assert!(!again);
            assert!(taken.iter().all(|q| q.block != p.block || p.start + p.len <= q.start || q.start + q.len <= p.start));
            taken.push(p);
        }
        let blocks = pool.blocks();
        assert!(blocks >= 2);
        // Given back at 10: not used again before 10 + REST.
        let first = taken[0];
        pool.give(first, 10);
        let (p, _, _) = pool.take(first.len, 65536, 10 + REST - 1, make).unwrap();
        assert_ne!((p.block, p.start), (first.block, first.start));
        let (q, _, again) = pool.take(first.len, 65536, 10 + REST, make).unwrap();
        assert_eq!((q.block, q.start, again), (first.block, first.start, true));
        // Everything back: the empty blocks past the spare ones go.
        for p in taken.drain(1..).chain([p, q]) {
            pool.give(p, 20);
        }
        pool.rested(20 + REST);
        assert_eq!(pool.blocks(), blocks.min(SPARE));
        // Too big for a block, and a block that cannot be made.
        assert!(pool.take(BLOCK, 65536, 30, make).is_none());
        let mut none: Pool<u32> = Pool::new(SPARE);
        assert!(none.take(65536, 65536, 0, || None).is_none());
    }

    #[test]
    fn pieces_come_from_blocks_older_than_the_lists_that_run() {
        let mut pool: Pool<u64> = Pool::new(SPARE_KEPT);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Some(made.get())
        };
        let at = |started, finished| Ripe { started, finished, ahead: 2 };
        let take = |pool: &mut Pool<u64>, ripe| pool.take_ripe(BLOCK / 2, 65536, 0, ripe, make).unwrap().1;
        // Nothing runs: at once, and two are made ahead, one a time.
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 2);
        assert_eq!(take(&mut pool, at(0, 0)), 1);
        assert_eq!(made.get(), 3);
        // 4 is made while submission 5 runs.
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(made.get(), 4);
        assert_eq!(take(&mut pool, at(5, 4)), 2);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        assert_eq!(take(&mut pool, at(6, 4)), 3);
        // None is ripe: the oldest; it is ripe once 5 has finished.
        assert_eq!(take(&mut pool, at(7, 4)), 4);
        assert_eq!(take(&mut pool, at(7, 5)), 4);
        // A whole block's worth too.
        assert_eq!(pool.take_ripe(BLOCK, 65536, 0, at(8, 7), make).unwrap().1, 5);
        // Off: the first with room, whatever its age, none ahead.
        let n = made.get();
        assert_eq!(pool.take(BLOCK / 2, 65536, 0, make).unwrap().1, 6);
        assert_eq!(made.get(), n);
        assert!(pool.take(BLOCK, 65536, 0, make).is_none());
    }

    /// A pooled texture's piece comes back when its last reference goes, not
    /// before; its staging piece begins as zeros.
    #[test]
    fn a_texture_gives_its_piece_back_when_it_goes() {
        let Some(host) = crate::host::host() else { return };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        // SAFETY: a valid description.
        let Some(t) = (unsafe { texture(&host.device, &desc, D3D12_RESOURCE_STATE_COMMON) }) else { return };
        assert_eq!(crate::host::references(&t), 1, "what the texture holds is no reference to it");
        let resting = || lock(&TEXTURES).resting.len();
        let before = resting();
        let other = t.clone();
        drop(t);
        assert_eq!(resting(), before);
        drop(other);
        assert_eq!(resting(), before + 1);
        // SAFETY: the piece's mapping, 4096 bytes of it ours.
        unsafe {
            let (piece, _, at, data) = staging(host, 4096).unwrap();
            assert!(at.is_multiple_of(512));
            std::ptr::write_bytes(data, 0xAB, 4096);
            drop(piece);
            lock(&STAGING).rested(u64::MAX);
            let (_piece, _, _, data) = staging(host, 4096).unwrap();
            assert!((0..4096).all(|i| *data.add(i) == 0));
            // SAFETY: plain query.
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }
}
