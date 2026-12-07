//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both, which is what boats float on; it read memory
//! nothing had written (run rw1, `VICTORY_READ_WATCH=1`: about 30 places in
//! the title read those two kinds), and boats sank.
//!
//! For textures of the kinds in `VICTORY_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; unset or `1`: the four water formats found by
//! the upstream trace; `0`: none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::object::This;

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
        let list = match std::env::var("VICTORY_TEXTURE_BACK").as_deref() {
            Ok("1") | Err(_) => DEFAULT.to_owned(),
            Ok(spec) => spec.to_owned(),
        };
        let kinds: Vec<(u64, u32, u32)> = list
            .split(',')
            .filter_map(|k| {
                let (size, format) = k.trim().split_once('f')?;
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
            })
            .collect();
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (VICTORY_TEXTURE_BACK)");
        }
        kinds
    })
}

/// Whether title texture `resource` is of a kind copied back.
pub(crate) fn wanted(resource: This) -> bool {
    let kinds = kinds();
    !kinds.is_empty()
        && crate::resource::texture_kind(resource).is_some_and(|k| kinds.contains(&k))
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
pub(crate) struct Ticket {
    owner: usize,
    base: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
}

static TICKETS: Mutex<Vec<Weak<Ticket>>> = Mutex::new(Vec::new());
static TRACKING: AtomicBool = AtomicBool::new(false);

fn track(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    track_range(owner, at, at, end)
}

pub(crate) fn track_range(owner: usize, base: usize, at: usize, end: usize) -> Arc<Ticket> {
    let ticket = Arc::new(Ticket { owner, base, at, end, valid: AtomicBool::new(true) });
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Relaxed);
    ticket
}

impl Ticket {
    /// The caller holds the title mapping lease. No materialization,
    /// resource release or blocking mapping acquisition inside this leaf.
    pub(crate) fn while_valid(&self, f: impl FnOnce() -> bool) -> bool {
        let Ok(_tickets) = TICKETS.try_lock() else { return false; };
        self.valid.load(Ordering::Acquire) && f()
    }
}

#[cfg(test)]
pub(crate) fn test_ticket_validity(owner: usize, at: usize, end: usize) -> impl Fn() -> bool {
    let ticket = track(owner, at, end);
    move || ticket.valid.load(Ordering::Acquire)
}

fn invalidate(matches: impl Fn(&Ticket) -> bool) {
    if !TRACKING.load(Ordering::Relaxed) {
        return;
    }
    TICKETS.lock().unwrap_or_else(|e| e.into_inner()).retain(|weak| {
        let Some(ticket) = weak.upgrade() else { return false };
        if matches(&ticket) {
            ticket.valid.store(false, Ordering::Release);
        }
        true
    });
}

pub(crate) fn released(owner: usize) {
    invalidate(|ticket| ticket.owner == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|ticket| ticket.base == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|ticket| at < ticket.end && ticket.at < end);
}

mod buffer;
pub(crate) use buffer::{BufferBack, BufferDestination};
pub(crate) use buffer::native_destination;

pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
    exact: Option<(ExactDestination, buffer::ResourceOwner)>,
}

impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        // Texture back is a UAV write/readback path (ALLOW_UNORDERED_ACCESS),
        // which is excluded from ahead eligibility. Refuse an anomalous
        // deferred identity rather than copying its unfinished contents.
        if crate::resource::ahead_publication_deferred(resource) {
            return None;
        }
        // Keep the host copy independently of the title's resource lifetime.
        let strict = crate::queue::strict_wait_evidence();
        let owner = if strict { Some(buffer::ResourceOwner::pin(resource)?) } else { None };
        let copy = crate::resource::host_copy(resource)?;
        let mapping = if strict { crate::watch::title_memory_reading_now()? }
            else { crate::watch::title_memory_reading() };
        let (layout, at, size) = crate::resource::title_texture(resource)?;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        let destination = if strict {
            Some(ExactDestination::capture(at, size, &mapping)?)
        } else { None };
        let ticket = track(resource as usize, at, end);
        drop(mapping);
        let exact = destination.zip(owner);
        Some(Self { copy, layout, ticket, exact })
    }

    pub(crate) fn owner(&self) -> usize { self.ticket.owner }
}

/// The readback resources and the allocation the pixels belong to.
pub(crate) struct Back {
    buffer: ID3D12Resource,
    device: Option<ID3D12Device>,
    width: u64,
    plan: ReadbackPlan,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
    exact: Option<(ExactDestination, buffer::ResourceOwner)>,
    // The native copy source survives independently of the title's object.
    _source: Option<Arc<crate::resource::HostTexture>>,
}

struct FootprintPlan {
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    width: u64,
}

enum ReadbackPlan {
    Owned(FootprintPlan),
    Shared(Arc<FootprintPlan>),
}

impl std::ops::Deref for ReadbackPlan {
    type Target = FootprintPlan;
    fn deref(&self) -> &FootprintPlan {
        match self {
            Self::Owned(plan) => plan,
            Self::Shared(plan) => plan,
        }
    }
}

// Include every native descriptor field, not just dimensions/format.
// In particular do not alias linear and tiled, multisampled and
// single-sampled, or differently aligned native descriptions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FootprintKey([u64; 10]);

impl FootprintKey {
    fn of(d: &D3D12_RESOURCE_DESC) -> Self {
        Self([d.Dimension.0 as u64, d.Alignment, d.Width, u64::from(d.Height),
            u64::from(d.DepthOrArraySize), u64::from(d.MipLevels), d.Format.0 as u64,
            (u64::from(d.SampleDesc.Count) << 32) | u64::from(d.SampleDesc.Quality),
            d.Layout.0 as u64, d.Flags.0 as u64])
    }
}

const FOOTPRINT_CACHE_ENTRIES: usize = 64;
const FOOTPRINT_CACHE_SUBRESOURCES: usize = 256;

struct FootprintCache<T> {
    entries: Vec<(usize, FootprintKey, T)>,
}

impl<T> FootprintCache<T> {
    const fn new() -> Self { Self { entries: Vec::new() } }
    fn get(&self, device: usize, key: FootprintKey) -> Option<&T> {
        self.entries.iter().find(|(d, k, _)| *d == device && *k == key)
            .map(|(_, _, value)| value)
    }
    // Do not evict live plans: only remove this cache's reference.
    // Return all displaced owners for destruction outside the lock.
    fn insert(&mut self, device: usize, key: FootprintKey, value: T,
        limit: usize) -> Option<T> {
        if limit == 0 || self.get(device, key).is_some() { return Some(value); }
        let retired = if self.entries.len() >= limit {
            Some(self.entries.remove(0).2)
        } else {
            if self.entries.try_reserve(1).is_err() { return Some(value); }
            None
        };
        self.entries.push((device, key, value));
        retired
    }
    fn detach(&mut self) -> Vec<(usize, FootprintKey, T)> {
        std::mem::take(&mut self.entries)
    }
}

type CachedFootprint = (ID3D12Device, Arc<FootprintPlan>);
static FOOTPRINT_CACHE: Mutex<FootprintCache<CachedFootprint>> =
    Mutex::new(FootprintCache::new());

#[cfg(feature = "diagnostics")]
static FOOTPRINT_HITS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static FOOTPRINT_QUERIES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn cache_footprints() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HYDRA_READBACK_FOOTPRINTS")
        .is_some_and(|v| v == "1"))
}

#[cfg(feature = "diagnostics")]
pub(crate) fn footprint_stats() -> [u64; 4] {
    let retained = FOOTPRINT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    // Array payload capacity only; shared active plans and process
    // commitment overlap this accounting and must not be added to it.
    let bytes = retained.entries.iter().map(|(_, _, (_, plan))|
        plan.footprints.capacity() as u64 * std::mem::size_of::<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>() as u64
        + plan.rows.capacity() as u64 * std::mem::size_of::<u32>() as u64).sum();
    [retained.entries.len() as u64, bytes, FOOTPRINT_HITS.load(Ordering::Relaxed),
        FOOTPRINT_QUERIES.load(Ordering::Relaxed)]
}

fn trim_footprints() {
    if !cache_footprints() { return; }
    let retired = FOOTPRINT_CACHE.lock().unwrap_or_else(|e| e.into_inner()).detach();
    let had_entries = !retired.is_empty();
    drop(retired);
    if had_entries { crate::residency::note_host_commit_changed(); }
}

fn footprint_plan(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<ReadbackPlan> {
    let mips = u32::from(desc.MipLevels.max(1));
    let count = mips.checked_mul(u32::from(desc.DepthOrArraySize.max(1)))?;
    // Preserve the ordinary path's subresource selection; only cache
    // exact single-sample 2D descriptions in this initial adaptation.
    let enabled = cache_footprints();
    if enabled && idle_blocked() { trim_footprints(); }
    let cache = enabled && !idle_blocked()
        && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.SampleDesc.Count == 1 && desc.MipLevels != 0 && desc.DepthOrArraySize != 0
        && count as usize <= FOOTPRINT_CACHE_SUBRESOURCES;
    let identity = device.as_raw() as usize;
    let key = FootprintKey::of(desc);
    if cache {
        let found = FOOTPRINT_CACHE.lock().unwrap_or_else(|e| e.into_inner())
            .get(identity, key).map(|(_, plan)| plan.clone());
        if let Some(found) = found {
            #[cfg(feature = "diagnostics")]
            FOOTPRINT_HITS.fetch_add(1, Ordering::Relaxed);
            return Some(ReadbackPlan::Shared(found));
        }
    }
    let n = count as usize;
    let mut footprints = Vec::new();
    let mut rows = Vec::new();
    footprints.try_reserve_exact(n).ok()?;
    rows.try_reserve_exact(n).ok()?;
    footprints.resize(n, D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default());
    rows.resize(n, 0u32);
    let mut total = 0u64;
    // A racing duplicate which already made a native query is not a hit.
    #[cfg(feature = "diagnostics")]
    FOOTPRINT_QUERIES.fetch_add(1, Ordering::Relaxed);
    // SAFETY: both output arrays hold exactly count elements.
    unsafe { device.GetCopyableFootprints(desc, 0, count, 0,
        Some(footprints.as_mut_ptr()), Some(rows.as_mut_ptr()), None, Some(&mut total)) };
    if total == u64::MAX { return None; }
    // Include the last row's padding, as the original tiler requires.
    for (footprint, &rows) in footprints.iter().zip(&rows) {
        let f = footprint.Footprint;
        if f.RowPitch == 0 || rows == 0 || f.Depth == 0 { return None; }
        let pitched = u64::from(f.RowPitch).checked_mul(u64::from(rows))?
            .checked_mul(u64::from(f.Depth))?;
        total = total.max(footprint.Offset.checked_add(pitched)?);
    }
    let plan = FootprintPlan { footprints, rows, mips, width: total.max(1) };
    if !cache || idle_blocked() { return Some(ReadbackPlan::Owned(plan)); }
    let built = Arc::new(plan);
    let (selected, retired) = {
        let mut retained = FOOTPRINT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, found)) = retained.get(identity, key) {
            (found.clone(), None)
        } else if idle_blocked() {
            (built.clone(), None)
        } else {
            let retired = retained.insert(identity, key, (device.clone(), built.clone()),
                FOOTPRINT_CACHE_ENTRIES);
            (built.clone(), retired)
        }
    };
    drop(retired);
    Some(ReadbackPlan::Shared(selected))
}

// Adapt Hydra's bounded idle readback reuse, but do not recycle on Drop:
// a closed recording may still be submitted again. Only a successful
// HostList reset can hand a buffer back. Keep Map/Unmap per landing.
pub(crate) fn reuse_readbacks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HYDRA_READBACK_REUSE").is_some_and(|v| v == "1"))
}

const READBACK_ALIGN: u64 = 64 << 10;

fn idle_charge(width: u64) -> Option<u64> {
    width.max(1).checked_add(READBACK_ALIGN - 1)
        .map(|n| n & !(READBACK_ALIGN - 1))
}

struct IdleReadbacks<T> {
    kept: Vec<(usize, u64, T)>,
    charged: u64,
}

impl<T> IdleReadbacks<T> {
    const fn new() -> Self { Self { kept: Vec::new(), charged: 0 } }

    fn take(&mut self, device: usize, width: u64) -> Option<T> {
        let i = self.kept.iter().rposition(|&(d, w, _)| d == device && w == width)?;
        let charge = idle_charge(width)?;
        let charged = self.charged.checked_sub(charge)?;
        let (_, _, item) = self.kept.swap_remove(i);
        self.charged = charged;
        Some(item)
    }

    fn give(&mut self, device: usize, width: u64, item: T, cap: u64) -> Option<T> {
        let Some(charged) = idle_charge(width).and_then(|n| self.charged.checked_add(n))
            .filter(|&n| n <= cap) else { return Some(item); };
        if self.kept.try_reserve(1).is_err() { return Some(item); }
        self.kept.push((device, width, item));
        self.charged = charged;
        None
    }

    fn detach(&mut self) -> (Vec<(usize, u64, T)>, u64) {
        (std::mem::take(&mut self.kept), std::mem::take(&mut self.charged))
    }
}

// A strong device reference prevents pointer reuse while idle. Exact
// resource widths avoid growing the allocation merely to fit a bucket.
type IdleBuffer = (ID3D12Device, ID3D12Resource);
static IDLE_READBACKS: Mutex<IdleReadbacks<IdleBuffer>> = Mutex::new(IdleReadbacks::new());
static REUSE_HITS: AtomicU64 = AtomicU64::new(0);
static NATIVE_ALLOCATIONS: AtomicU64 = AtomicU64::new(0);
static TRIMMED_CHARGE: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
pub(crate) fn reuse_stats() -> [u64; 4] {
    let idle = IDLE_READBACKS.lock().unwrap_or_else(|e| e.into_inner()).charged;
    [idle, REUSE_HITS.load(Ordering::Relaxed), NATIVE_ALLOCATIONS.load(Ordering::Relaxed),
        TRIMMED_CHARGE.load(Ordering::Relaxed)]
}

fn idle_blocked() -> bool {
    crate::residency::pressured() || crate::tiles::optional_allocation_paused()
}

fn idle_cap() -> u64 {
    if !reuse_readbacks() || idle_blocked() { 0 }
    else if crate::residency::limited_host_ram() { 32 << 20 }
    else { 64 << 20 }
}

pub(crate) fn trim_idle_readbacks() -> u64 {
    trim_footprints();
    if !reuse_readbacks() { return 0; }
    let (retired, charge) = IDLE_READBACKS.lock().unwrap_or_else(|e| e.into_inner()).detach();
    drop(retired);
    if charge != 0 {
        TRIMMED_CHARGE.fetch_add(charge, Ordering::Relaxed);
        crate::residency::note_host_commit_changed();
    }
    charge
}

fn take_readback(host: &crate::host::Host, width: u64) -> Option<ID3D12Resource> {
    if reuse_readbacks() {
        // Claim a matching required buffer before pressure trims the rest:
        // reusing it needs no fresh native allocation or commit admission.
        let reused = IDLE_READBACKS.lock().unwrap_or_else(|e| e.into_inner())
            .take(host.device.as_raw() as usize, width);
        if idle_blocked() { trim_idle_readbacks(); }
        if let Some((_device, buffer)) = reused {
            REUSE_HITS.fetch_add(1, Ordering::Relaxed);
            return Some(buffer);
        }
    }
    let buffer = host.read_back_buffer(width)?;
    NATIVE_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// Called only once the owning recording has successfully reset and can
/// no longer execute commands naming these readback allocations.
pub(crate) fn recycle_reset_readbacks(backs: Vec<Back>) {
    if backs.is_empty() { return; }
    let cap = idle_cap();
    if cap == 0 { trim_idle_readbacks(); }
    for Back { buffer, device, width, .. } in backs {
        let Some(device) = device else { continue; };
        let key = device.as_raw() as usize;
        let rejected = {
            let mut idle = IDLE_READBACKS.lock().unwrap_or_else(|e| e.into_inner());
            // Both queries are atomic; do not query the OS or destroy
            // driver objects while the pool is locked.
            idle.give(key, width, (device, buffer), if idle_blocked() { 0 } else { cap })
        };
        if rejected.is_some() {
            drop(rejected);
            crate::residency::note_host_commit_changed();
        }
    }
}

impl Back {
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }

    pub(crate) fn exact_preflight(&self) -> bool {
        let Some((destination, _)) = &self.exact else { return false; };
        let Some(mapping) = crate::watch::title_memory_reading_now() else { return false; };
        let Ok(_tickets) = TICKETS.try_lock() else { return false; };
        destination.current(&self.ticket, &mapping)
    }

    pub(crate) fn private_readback(&self) -> bool {
        self.exact.as_ref().is_some_and(|(destination, _)| destination.spans.is_empty())
    }
}

/// Records a host copy from a texture already in COPY_SOURCE.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, target: Target) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    if let Some((destination, _)) = &target.exact {
        let mapping = crate::watch::title_memory_reading_now()?;
        let _tickets = TICKETS.try_lock().ok()?;
        if !destination.current(&target.ticket, &mapping) { return None; }
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture kept through the command list's state tracking.
    let desc = unsafe { texture.GetDesc() };
    let plan = footprint_plan(&host.device, &desc)?;
    let width = plan.width;
    let buffer = take_readback(host, width)?;
    for (i, footprint) in plan.footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    let source = target.exact.is_some().then_some(target.copy);
    Some(Back { buffer, device: reuse_readbacks().then(|| host.device.clone()), width, plan, layout: target.layout,
        ticket: target.ticket, exact: target.exact, _source: source })
}

/// Once the list has run, tile its texels back into the same title allocation.
pub(crate) fn land(back: &Back) -> bool {
    static COPIED: AtomicU64 = AtomicU64::new(0);
    static STALE: AtomicU64 = AtomicU64::new(0);
    if !back.ticket.valid.load(Ordering::Acquire) {
        let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
        if skipped.is_power_of_two() {
            tracing::info!(skipped, "skipping texture readbacks whose title allocation changed");
        }
        return back.exact.is_none();
    }
    let (at, end) = back.range();
    let size = end - at;
    // Allocate before taking either ownership lock. Unlike Hydra's
    // split-lock full-buffer writeback, keep the original read/modify/
    // write transaction: uncovered padding is still read from title
    // memory and must not be published from a stale allocation.
    if !crate::texture::with_readback_scratch(size, |tiled| {
        if let Some((destination, _)) = &back.exact {
            exact_land(&back.ticket, destination, tiled, crate::watch::kernel_writing,
                |tiled| tile_readback(back, tiled))
        } else if dense_readback_enabled() && dense_plan(&back.layout, &back.plan, size)
            && land_dense(back, tiled) {
            DENSE_LANDED.fetch_add(1, Ordering::Relaxed);
            DENSE_READ_OMITTED.fetch_add(size as u64, Ordering::Relaxed);
            true
        } else {
            land_into(back, tiled)
        }
    }) {
        return back.exact.is_none();
    }
    let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
    if copied == 1 || copied.is_multiple_of(128) {
        tracing::info!(copied, bytes = size, "texture readback landed");
    }
    true
}

struct ExactDestination {
    epoch: u64,
    spans: Vec<crate::inplace::SectionBytes>,
}

impl ExactDestination {
    fn capture(at: usize, len: usize, mapping: &crate::watch::Reading) -> Option<Self> {
        let epoch = crate::watch::changes();
        if !epoch.is_multiple_of(2) || !native_destination(at, len) { return None; }
        let spans = crate::inplace::capture_section_spans_now(at, len, mapping)?;
        Some(Self { epoch, spans })
    }

    // The caller holds a mapping lease and ticket lock. Compare the exact
    // physical section generations and offsets, not just current residency.
    fn current(&self, ticket: &Ticket, mapping: &crate::watch::Reading) -> bool {
        let len = ticket.end - ticket.at;
        ticket.valid.load(Ordering::Acquire)
            && crate::watch::private_changes_disjoint(self.epoch, ticket.at, len)
            && native_destination(ticket.at, len)
            && crate::inplace::capture_section_spans_now(ticket.at, len, mapping)
                .is_some_and(|spans| spans == self.spans)
    }
}

// One guarded read/modify/write preserves uncovered padding in the original
// destination. The guard may change mappings, so revalidate after acquiring
// it. Neither partial transformation nor a failed kernel write is success.
fn exact_land<G>(ticket: &Ticket, destination: &ExactDestination, tiled: &mut [u8],
    prepare: impl FnOnce(usize, usize) -> G, tile: impl FnOnce(&mut [u8]) -> bool) -> bool {
    let at = ticket.at;
    if ticket.end.checked_sub(at) != Some(tiled.len()) || tiled.is_empty() { return false; }
    {
        let Some(mapping) = crate::watch::title_memory_reading_now() else { return false; };
        let Ok(_tickets) = TICKETS.try_lock() else { return false; };
        if !destination.current(ticket, &mapping) { return false; }
    }
    let guard = prepare(at, tiled.len());
    let landed = {
        let Some(mapping) = crate::watch::title_memory_reading_now() else { return false; };
        let Ok(_tickets) = TICKETS.try_lock() else { return false; };
        destination.current(ticket, &mapping)
            && crate::host::read_private_landing(&mapping, at, tiled)
            && tile(tiled)
            && crate::host::write_private_landing(&mapping, at, tiled)
    };
    drop(guard);
    landed
}

static DENSE_LANDED: AtomicU64 = AtomicU64::new(0);
static DENSE_READ_OMITTED: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
pub(crate) fn dense_stats() -> [u64; 2] {
    [DENSE_LANDED.load(Ordering::Relaxed), DENSE_READ_OMITTED.load(Ordering::Relaxed)]
}

pub(crate) fn dense_readback_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HYDRA_DENSE_READBACK").is_some_and(|v| v == "1"))
}

fn dense_plan(layout: &victory_formats::texture::Layout, plan: &FootprintPlan, size: usize) -> bool {
    if !layout.dense_2d_overwrite() || layout.size != size as u64
        || plan.mips != 1 || plan.footprints.len() != layout.slices as usize
        || plan.rows.len() != plan.footprints.len() {
        return false;
    }
    let m = &layout.mips[0];
    let Some(row_bytes) = m.width.checked_mul(layout.desc.element_bytes) else { return false; };
    let Ok(capacity) = usize::try_from(plan.width) else { return false; };
    let mut last = 0;
    for (footprint, &rows) in plan.footprints.iter().zip(&plan.rows) {
        let f = footprint.Footprint;
        if f.Width != m.width || f.Height != m.height || f.Depth != 1
            || rows != m.height || f.RowPitch < row_bytes {
            return false;
        }
        let Some((range, _)) = footprint_bytes(footprint.Offset, f.RowPitch as usize,
            rows as usize, 1, capacity) else { return false; };
        if range.start < last { return false; }
        last = range.end;
    }
    true
}

/// Only the fully overwritten layout can be tiled without taking a
/// snapshot of the destination's old padding. The readback source is
/// fence-owned by the caller; no title mapping or ticket lock is needed
/// while transforming it. Revalidate the ticket and plain destination
/// after guard publication, then write under both ownership locks.
fn land_dense(back: &Back, tiled: &mut [u8]) -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::copystat::mode() != 0 { return false; }
    if !crate::host::direct_writes() || crate::watch::soft().is_some() {
        return false;
    }
    let (at, end) = back.range();
    {
        let Some(_mapping) = crate::watch::title_memory_reading_now() else { return false; };
        let Ok(_tickets) = TICKETS.try_lock() else { return false; };
        if !back.ticket.valid.load(Ordering::Acquire)
            || !crate::watch::committed_private(at, end - at) {
            return false;
        }
    }
    if !tile_readback(back, tiled) { return false; }
    publish_dense(&back.ticket, tiled, crate::watch::kernel_writing)
}

fn publish_dense<G>(ticket: &Ticket, tiled: &[u8], prepare: impl FnOnce(usize, usize) -> G) -> bool {
    let (at, end) = (ticket.at, ticket.end);
    if end.checked_sub(at) != Some(tiled.len()) || tiled.is_empty() { return false; }
    // Check again after the potentially long CPU transform, before any
    // publication callback. No title bytes are touched before the final
    // identity check below, even if the callback races a new allocation.
    {
        let Some(_mapping) = crate::watch::title_memory_reading_now() else { return false; };
        let Ok(_tickets) = TICKETS.try_lock() else { return false; };
        if !ticket.valid.load(Ordering::Acquire)
            || !crate::watch::committed_private(at, tiled.len()) {
            return false;
        }
    }
    // This guard may invoke materialization or acquire the guard lock.
    // It must be created and destroyed outside the mapping/ticket lease.
    let write = prepare(at, tiled.len());
    let landed = {
        let Some(mapping) = crate::watch::title_memory_reading_now() else { return false; };
        let Ok(_tickets) = TICKETS.try_lock() else { return false; };
        ticket.valid.load(Ordering::Acquire)
            && crate::watch::committed_private(at, end - at)
            && crate::host::write_private_landing(&mapping, at, tiled)
    };
    drop(write);
    landed
}

fn footprint_bytes(offset: u64, pitch: usize, rows: usize, depth: usize, capacity: usize)
    -> Option<(std::ops::Range<usize>, usize)> {
    if pitch == 0 || rows == 0 || depth == 0 { return None; }
    let start = usize::try_from(offset).ok()?;
    let slice = pitch.checked_mul(rows)?;
    let end = start.checked_add(slice.checked_mul(depth)?)?;
    (end <= capacity && end <= isize::MAX as usize).then_some((start..end, slice))
}

struct ReadbackMap<'a> {
    buffer: &'a ID3D12Resource,
    data: *mut std::ffi::c_void,
    capacity: usize,
}

impl Drop for ReadbackMap<'_> {
    fn drop(&mut self) {
        // SAFETY: this owner exists only after successful Map.
        unsafe { self.buffer.Unmap(0, None) };
    }
}

fn land_into(back: &Back, tiled: &mut [u8]) -> bool {
    let _mapping = crate::watch::title_memory_reading();
    let _ticket_guard = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    if !back.ticket.valid.load(Ordering::Acquire) { return false; }
    let (at, end) = back.range();
    if tiled.len() != end - at || back.plan.mips == 0 || back.plan.footprints.len() != back.plan.rows.len() {
        return false;
    }
    // Keep title bytes the subresources do not cover.
    if !crate::host::read_into(at as *const u8, tiled) {
        return false;
    }
    if !tile_readback(back, tiled) { return false; }
    crate::host::copy_mapped(at as *mut u8, tiled.as_ptr(), tiled.len(), true);
    true
}

fn tile_readback(back: &Back, tiled: &mut [u8]) -> bool {
    if back.plan.mips == 0 || back.plan.footprints.len() != back.plan.rows.len() { return false; }
    let Ok(capacity) = usize::try_from(unsafe { back.buffer.GetDesc() }.Width) else { return false; };
    // Validate all mapped extents before exposing any linear pointer.
    if back.plan.footprints.iter().zip(&back.plan.rows).any(|(footprint, &rows)| {
        let f = footprint.Footprint;
        footprint_bytes(footprint.Offset, f.RowPitch as usize, rows as usize, f.Depth as usize,
            capacity).is_none()
    }) { return false; }
    let mut data = std::ptr::null_mut();
    // SAFETY: our read-back buffer, written by the list that has run.
    unsafe {
        if back.buffer.Map(0, None, Some(&mut data)).is_err() {
            return false;
        }
    }
    let mapped = ReadbackMap { buffer: &back.buffer, data, capacity };
    if mapped.data.is_null() || mapped.data.addr().checked_add(mapped.capacity).is_none() {
        return false;
    }
    for (i, (footprint, &rows)) in back.plan.footprints.iter().zip(&back.plan.rows).enumerate() {
        let (mip, slice) = (i as u32 % back.plan.mips, i as u32 / back.plan.mips);
        let f = footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let Some((range, slice_pitch)) = footprint_bytes(footprint.Offset, pitch,
            rows as usize, f.Depth as usize, mapped.capacity) else { return false; };
        // SAFETY: the subresource's part of the mapped buffer.
        let linear = unsafe { std::slice::from_raw_parts(mapped.data.cast::<u8>().add(range.start), range.len()) };
        if let Err(e) = back.layout.tile(tiled, mip, slice, linear, pitch, slice_pitch) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(?e, mip, slice, "a texture copied back could not be tiled"));
            return false;
        }
    }
    drop(mapped);
    true
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_b193_texture_exact_landing_preserves_padding_and_refuses_failed_or_replaced_output() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let len = 4096;
        let raw = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!raw.is_null());
        let at = raw as usize;
        unsafe { raw.cast::<u8>().write_bytes(0x91, len); }
        let mapping = crate::watch::title_memory_reading_now().unwrap();
        let destination = ExactDestination::capture(at, len, &mapping).unwrap();
        let ticket = track(193, at, at + len);
        drop(mapping);
        let mut scratch = vec![0; len];
        assert!(exact_land(&ticket, &destination, &mut scratch, crate::watch::kernel_writing,
            |bytes| { bytes[8..16].fill(0x42); true }));
        let actual = || unsafe { std::slice::from_raw_parts(raw.cast::<u8>(), len) };
        assert_eq!(&actual()[8..16], &[0x42; 8]);
        assert_eq!(&actual()[..8], &[0x91; 8]);
        assert!(actual()[16..].iter().all(|&b| b == 0x91));
        assert!(!exact_land(&ticket, &destination, &mut scratch, crate::watch::kernel_writing,
            |bytes| { bytes.fill(0x73); false }));
        assert_eq!(&actual()[8..16], &[0x42; 8]);
        assert!(actual()[16..].iter().all(|&b| b == 0x91));
        assert!(!exact_land(&ticket, &destination, &mut scratch, |at, len| {
            let guard = crate::watch::kernel_writing(at, len);
            let mut free = crate::watch::title_memory_preparing_free(at, len, MEM_DECOMMIT);
            assert_ne!(unsafe { VirtualFree(raw, len, MEM_DECOMMIT) }, 0);
            free.certify_private_free();
            drop(free);
            assert_eq!(unsafe { VirtualAlloc(raw, len, MEM_COMMIT, PAGE_READWRITE) }, raw);
            unsafe { raw.cast::<u8>().write_bytes(0x55, len); }
            guard
        }, |_| unreachable!()));
        assert!(actual().iter().all(|&b| b == 0x55));
        assert!(!exact_land(&ticket, &destination, &mut scratch, |_, _| unreachable!(),
            |_| unreachable!()));
        let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
        assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
        drop(free);
    }

    #[test]
    fn cpu_b193_texture_exact_landing_rejects_changed_section_generation() {
        use crate::inplace::{title_memory_section, title_memory_section_gone, title_memory_view, views_gone};
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
            PAGE_READWRITE, UnmapViewOfFile};
        let len = 65536;
        let section = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE,
            0, len as u32, std::ptr::null()) };
        assert!(!section.is_null());
        let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len) };
        assert!(!view.Value.is_null());
        let at = view.Value as usize;
        title_memory_section(section as usize, len as u64, true);
        title_memory_view(at, len, section as usize, 0);
        let mapping = crate::watch::title_memory_reading_now().unwrap();
        let destination = ExactDestination::capture(at, len, &mapping).unwrap();
        let ticket = track(194, at, at + len);
        assert_eq!(destination.spans.len(), 1);
        assert!(destination.current(&ticket, &mapping));
        drop(mapping);
        // Replace only registry generation; the address remains committed
        // and readable, so a raw VA or protection check cannot detect this.
        views_gone(at, len);
        title_memory_section_gone(section as usize);
        title_memory_section(section as usize, len as u64, true);
        title_memory_view(at, len, section as usize, 0);
        let mapping = crate::watch::title_memory_reading_now().unwrap();
        assert!(ticket.valid.load(Ordering::Acquire));
        assert!(native_destination(at, len));
        assert!(!destination.current(&ticket, &mapping));
        drop(mapping);
        let mut scratch = vec![0; len];
        assert!(!exact_land(&ticket, &destination, &mut scratch, |_, _| unreachable!(),
            |_| unreachable!()));
        views_gone(at, len);
        title_memory_section_gone(section as usize);
        assert_ne!(unsafe { UnmapViewOfFile(view) }, 0);
        assert_ne!(unsafe { CloseHandle(section) }, 0);
    }

    #[test]
    fn cpu_b172_dense_readback_proves_all_bytes_and_native_extents() {
        use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_FLOAT;
        for swizzle in [Swizzle::LINEAR, Swizzle::SW_256B_S, Swizzle::SW_256B_D,
            Swizzle::SW_4KB_S, Swizzle::SW_4KB_D, Swizzle::SW_64KB_S, Swizzle::SW_64KB_D] {
            let desc = Desc { dimension: Dimension::Tex2d, width: 256, height: 256,
                depth: 2, mips: 1, element_bytes: 4, block: 1, samples: 1, swizzle };
            let layout = Layout::new(&desc).unwrap();
            let size = layout.size as usize;
            let pitch = 1280usize; // native row padding is not title data
            let bytes = pitch * 256;
            let plan = FootprintPlan { footprints: (0..2).map(|i| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: (i * bytes) as u64, Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT_R32_FLOAT, Width: 256, Height: 256, Depth: 1, RowPitch: pitch as u32 },
            }).collect(), rows: vec![256, 256], mips: 1, width: (2 * bytes) as u64 };
            assert!(dense_plan(&layout, &plan, size), "{swizzle:?}");
            assert!(!dense_plan(&layout, &plan, size + 1));
            let mut tiled = vec![0x11; size];
            let mut linear = vec![0x99; bytes];
            for slice in 0..2 {
                for y in 0..256 { linear[y*pitch..y*pitch+1024].fill(0x42 + slice as u8); }
                layout.tile(&mut tiled, 0, slice, &linear, pitch, bytes).unwrap();
            }
            assert!(tiled[..size/2].iter().all(|&b| b == 0x42));
            assert!(tiled[size/2..].iter().all(|&b| b == 0x43));
            for changed in [
                Desc { width: 255, ..desc },
                Desc { mips: 2, ..desc },
                Desc { dimension: Dimension::Tex3d, depth: 2, ..desc },
            ] {
                assert!(!Layout::new(&changed).is_ok_and(|layout| layout.dense_2d_overwrite()));
            }
            let mut plan = plan;
            plan.footprints[1].Offset = 0;
            assert!(!dense_plan(&layout, &plan, size));
            plan.footprints[1].Offset = bytes as u64;
            plan.rows[1] = 255;
            assert!(!dense_plan(&layout, &plan, size));
            plan.rows[1] = 256;
            plan.width -= 1;
            assert!(!dense_plan(&layout, &plan, size));
        }
    }

    #[test]
    fn cpu_b172_dense_publish_rechecks_ticket_after_guard_publication() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let len = 4096;
        let raw = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!raw.is_null());
        let at = raw as usize;
        let first = track(172, at, at + len);
        let bytes = vec![0x73; len];
        assert!(publish_dense(&first, &bytes, crate::watch::kernel_writing));
        assert!(unsafe { std::slice::from_raw_parts(raw.cast::<u8>(), len) }.iter().all(|&b| b == 0x73));
        assert!(!publish_dense(&first, &bytes, |at, len| {
            let guard = crate::watch::kernel_writing(at, len);
            let mut free = crate::watch::title_memory_preparing_free(at, len, MEM_DECOMMIT);
            assert_ne!(unsafe { VirtualFree(raw, len, MEM_DECOMMIT) }, 0);
            free.certify_private_free();
            drop(free);
            assert_eq!(unsafe { VirtualAlloc(raw, len, MEM_COMMIT, PAGE_READWRITE) }, raw);
            unsafe { raw.cast::<u8>().write_bytes(0x91, len) };
            guard
        }));
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(unsafe { std::slice::from_raw_parts(raw.cast::<u8>(), len) }.iter().all(|&b| b == 0x91));
        let next = track(173, at, at + len);
        assert!(publish_dense(&next, &bytes, crate::watch::kernel_writing));
        let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
        assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
        drop(free);
    }

    #[test]
    fn cpu_b170_readback_footprint_cache_exact_keys_and_live_plan_retention() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let base = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0, Width: 256, Height: 256, DepthOrArraySize: 1,
            MipLevels: 1, Format: DXGI_FORMAT_R32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let key = FootprintKey::of(&base);
        for changed in [
            D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..base },
            D3D12_RESOURCE_DESC { Alignment: 65536, ..base },
            D3D12_RESOURCE_DESC { Width: 257, ..base },
            D3D12_RESOURCE_DESC { Height: 257, ..base },
            D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..base },
            D3D12_RESOURCE_DESC { MipLevels: 2, ..base },
            D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R32_UINT, ..base },
            D3D12_RESOURCE_DESC { SampleDesc: DXGI_SAMPLE_DESC { Count: 2, Quality: 0 }, ..base },
            D3D12_RESOURCE_DESC { SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 1 }, ..base },
            D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..base },
            D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..base },
        ] { assert_ne!(FootprintKey::of(&changed), key); }
        let mut cache = FootprintCache::new();
        let plan = Arc::new(FootprintPlan { footprints: Vec::new(), rows: Vec::new(),
            mips: 1, width: 65536 });
        assert!(cache.insert(1, key, plan.clone(), 2).is_none());
        let in_flight = cache.get(1, key).unwrap().clone();
        assert!(Arc::ptr_eq(&plan, &in_flight));
        assert!(cache.get(2, key).is_none());
        let other = Arc::new(FootprintPlan { footprints: Vec::new(), rows: Vec::new(),
            mips: 1, width: 131072 });
        assert!(cache.insert(1, key, other.clone(), 2).is_some());
        assert_eq!(cache.get(1, key).unwrap().width, 65536);
        assert!(cache.insert(2, key, other.clone(), 2).is_none());
        assert!(cache.insert(3, key, other.clone(), 2).is_some());
        assert!(cache.get(1, key).is_none());
        assert_eq!(cache.entries.len(), 2);
        drop(cache.detach());
        assert!(cache.entries.is_empty());
        assert_eq!(in_flight.width, 65536);
        assert!(cache.insert(1, key, plan, 0).is_some());
    }

    #[test]
    fn cpu_b168_readback_reuse_exact_device_width_and_bounded_idle_charge() {
        let mut idle = IdleReadbacks::new();
        assert_eq!(idle.give(1, 100, 11, READBACK_ALIGN * 2), None);
        assert_eq!(idle.give(2, 100, 22, READBACK_ALIGN * 2), None);
        assert_eq!(idle.give(1, 101, 33, READBACK_ALIGN * 2), Some(33));
        assert_eq!(idle.take(1, 101), None);
        assert_eq!(idle.take(3, 100), None);
        assert_eq!(idle.take(1, 100), Some(11));
        assert_eq!(idle.charged, READBACK_ALIGN);
        assert_eq!(idle.give(1, u64::MAX, 44, u64::MAX), Some(44));
        assert_eq!(idle.give(1, 100, 55, 0), Some(55));
        let (retired, charge) = idle.detach();
        assert_eq!(retired, vec![(2, 100, 22)]);
        assert_eq!(charge, READBACK_ALIGN);
        assert_eq!(idle.charged, 0);
        assert!(idle.kept.is_empty());
    }

    #[test]
    fn cpu_b167_readback_extent_requires_full_pitched_subresource() {
        assert_eq!(footprint_bytes(512, 256, 3, 2, 2048), Some((512..2048, 768)));
        assert!(footprint_bytes(512, 256, 3, 2, 2047).is_none());
        assert!(footprint_bytes(0, 0, 3, 2, 2048).is_none());
        assert!(footprint_bytes(0, usize::MAX, 2, 1, usize::MAX).is_none());
        assert!(footprint_bytes(u64::MAX, 4, 1, 1, usize::MAX).is_none());
    }

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(91, 0x1000, 0x2000);
        let next = track(92, 0x2000, 0x3000);
        let far = track(93, 0x4000, 0x5000);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        assert!(track(94, 0x2000, 0x3000).valid.load(Ordering::Acquire));
    }
}
