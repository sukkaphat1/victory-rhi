//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

/// Bound dynamic raw views to their host buffer. Set VICTORY_RAW_VIEW_CLAMP=0
/// to use the requested range without querying the host width. From
/// fxceless/victory-fork pull request 1266 by lichenlang89 (dd5e8c9e), as
/// carried in CuteBooty/victory-8gb.
fn raw_view_clamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEW_CLAMP").is_none_or(|v| v != "0"))
}

/// A set of a heap's slots, a bit for each: no lock (a pass that went through
/// a set of 70,000 under its lock kept everyone who writes slots waiting for
/// 5 ms of a frame, timeline thin-6).
struct Slots(Vec<std::sync::atomic::AtomicU64>);

impl Slots {
    fn new(count: usize) -> Self {
        let mut bits = Vec::new();
        bits.resize_with(count.div_ceil(64), Default::default);
        Slots(bits)
    }

    fn put(&self, slot: u32) {
        if let Some(bits) = self.0.get(slot as usize / 64) {
            bits.fetch_or(1 << (slot % 64), std::sync::atomic::Ordering::AcqRel);
        }
    }

    /// Whether it was there.
    fn remove(&self, slot: u32) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let bit = 1 << (slot % 64);
        self.0.get(slot as usize / 64).is_some_and(|bits| {
            bits.load(Acquire) & bit != 0 && bits.fetch_and(!bit, AcqRel) & bit != 0
        })
    }

    fn of(n: usize, mut bits: u64, out: &mut Vec<u32>, which: &impl Fn(u32) -> bool) {
        while bits != 0 {
            let slot = n as u32 * 64 + bits.trailing_zeros();
            bits &= bits - 1;
            if which(slot) {
                out.push(slot);
            }
        }
    }

    /// Those that `which` says, in order.
    fn all(&self, which: impl Fn(u32) -> bool) -> Vec<u32> {
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            Self::of(n, bits.load(std::sync::atomic::Ordering::Acquire), &mut out, &which);
        }
        out
    }

    /// All of them, and none is left.
    fn take(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let mut out = Vec::new();
        for (n, bits) in self.0.iter().enumerate() {
            if bits.load(Acquire) != 0 {
                Self::of(n, bits.swap(0, AcqRel), &mut out, &|_| true);
            }
        }
        out
    }
}

/// The record each slot of a heap was last made from, and a lock for every
/// few hundredth of the slots: whoever makes a slot holds its lock, and no
/// other.
///
/// One lock for the heap was what everything of a frame waited for once the
/// lists were translated by threads of ours: half of what those did, two
/// thirds of the heaps' records and half of the pass over the buffer views
/// (profile thin-2).
struct Made {
    keys: Vec<std::sync::atomic::AtomicU64>,
    /// The native host-copy serial actually held by each made texture slot.
    /// Record keys alone survive host-resource replacement at the same title
    /// descriptor address.
    serials: Vec<std::sync::atomic::AtomicU64>,
    locks: [Mutex<()>; Self::LOCKS],
}

/// Ownership follows the descriptor, not the guest pointer or a mutable
/// staging entry. A sparse range also needs a lease in its tile owner.
pub(crate) struct TextureDescriptorPin {
    copy: std::sync::Arc<crate::resource::HostTexture>,
    /// Guest resource identity needed to rebuild this private descriptor as
    /// an ordinary SRV if its sparse refresh cannot be prepared.
    resource: usize,
    /// Sparse source validation may run after the title releases its own
    /// reference. This lease is acquired under the texture registry lock and
    /// keeps the guest Resource registered until the descriptor owner retires.
    _identity: Option<crate::resource::TextureIdentityPin>,
    desc: Option<[u32; 10]>,
    range: Option<crate::tiles::SampleablePin>,
    // A sealed private recording may demand missing mips, but this
    // reservation is NOT evidence that the native resource is sampleable.
    pending: Option<crate::tiles::DemandPin>,
    // The exact visible SRV range, independently checked against its lease.
    requested: u32,
    single_native: bool,
}

fn grouped_promotion_sources<T>(pins: &mut [T], serial: impl Fn(&T) -> u64,
    mut current: impl FnMut(&[T]) -> bool) -> bool {
    pins.sort_unstable_by_key(|pin| serial(pin));
    pins.chunk_by(|a, b| serial(a) == serial(b)).all(|group| current(group))
}

#[test]
fn cpu_b212_promotion_checks_all_source_groups_once_before_rewrite() {
    // Model distinct physical slots sharing an exact source owner.
    // The actual validator also checks resource, Arc and range identity.
    let mut pins = [(9u64, 4u32), (4, 1), (9, 2), (4, 8), (9, 4)];
    let mut seen = Vec::new();
    assert!(grouped_promotion_sources(&mut pins, |pin| pin.0, |group| {
        seen.push((group[0].0, group.iter().fold(0, |mask, pin| mask | pin.1)));
        true
    }));
    assert_eq!(seen, [(4, 9), (9, 6)]);
    let mut seen = Vec::new();
    assert!(!grouped_promotion_sources(&mut pins, |pin| pin.0, |group| {
        seen.push(group[0].0);
        group[0].0 != 9
    }));
    assert_eq!(seen, [4, 9]);
    assert!(grouped_promotion_sources::<(u64, u32)>(&mut [], |pin| pin.0, |_| unreachable!()));
}

impl TextureDescriptorPin {
    pub(crate) fn serial(&self) -> u64 { self.copy.serial }

    pub(crate) fn copy(&self) -> std::sync::Arc<crate::resource::HostTexture> { self.copy.clone() }

    pub(crate) fn sparse(&self) -> bool { self.range.is_some() || self.pending.is_some() }

    pub(crate) fn pending(&self) -> bool { self.pending.is_some() }

    pub(crate) fn single_native(&self) -> bool { self.single_native }

    pub(crate) fn resource(&self) -> crate::object::This { self.resource as crate::object::This }

    pub(crate) fn range_mask(&self) -> u32 { self.requested }

    /// Describe the very same SRV on the exact paired full ordinary
    /// allocation. This is geometry/format proof, not content readiness:
    /// a stale sparse source is precisely why this path is needed.
    fn ordinary_fallback_desc(&self, ordinary: &crate::resource::HostTexture)
        -> Option<Option<D3D12_SHADER_RESOURCE_VIEW_DESC>>
    {
        if !self.sparse() || self._identity.is_none() || ordinary.tiled.is_some() || ordinary.base != 0 {
            return None;
        }
        // SAFETY: both exact native owners are retained by the recording.
        let sparse = unsafe { self.copy.texture.GetDesc() };
        let full = unsafe { ordinary.texture.GetDesc() };
        let mut desc = self.desc.as_ref().map(srv_desc);
        if !fallback_srv_geometry(&sparse, &full, desc.as_ref(), self.range_mask())
            || !fits(&ordinary.texture, desc.as_mut().map(|d| &mut d.Format), false) {
            return None;
        }
        Some(desc)
    }

    pub(crate) fn ordinary_fallback_compatible(&self, ordinary: &crate::resource::HostTexture) -> bool {
        self.ordinary_fallback_desc(ordinary).is_some()
    }

    /// Recheck the source snapshot independently of the tile mapping lease.
    /// A SampleablePin protects physical tile reuse, not title-memory writes
    /// that occur after this descriptor was recorded.
    pub(crate) fn source_current(&self) -> bool {
        self.exact_read_lease() && self.read_source_union(self.requested).is_some()
    }

    fn exact_read_lease(&self) -> bool {
        let Some(tiled) = self.copy.tiled.as_ref() else { return false; };
        if self._identity.is_none() { return false; }
        // Re-derive the visible range from the actual native shape, not
        // just the cached requested mask in the recording metadata.
        let own = unsafe { self.copy.texture.GetDesc() };
        let mut desc = self.desc.as_ref().map(srv_desc);
        if u32::from(own.MipLevels) == 0
            || u32::from(own.DepthOrArraySize) != tiled.layers()
            || sparse_srv_range(&own, None) != Some(tiled.every_level())
            || !fits(&self.copy.texture, desc.as_mut().map(|d| &mut d.Format), false)
            || sparse_srv_range(&own, desc.as_ref()) != Some(self.requested) {
            return false;
        }
        if self.pending() {
            self.pending_owner_current()
        } else {
            self.range.as_ref().is_some_and(|range|
                range.belongs_to(tiled) && private_srv_lease(self.requested, range.mask(), tiled.every_level()))
        }
    }

    fn native_read_ready(&self) -> bool {
        self.copy.aliasing_done.load(Ordering::Acquire)
            && !self.copy.host_written.load(Ordering::Acquire)
            && matches!(self.copy.state.load(Ordering::Acquire), 0 | 0x40 | 0x80 | 0xc0)
    }

    fn read_source_union(&self, requested: u32) -> Option<crate::tiles::PrivateReadUnion> {
        let guard = self.pin_source_union(requested)?;
        self.source_union_current(&guard).then_some(guard)
    }

    fn pin_source_union(&self, requested: u32) -> Option<crate::tiles::PrivateReadUnion> {
        let tiled = self.copy.tiled.as_ref()?;
        if !self.native_read_ready() { return None; }
        // Pin the entire mapped physical union across the source check.
        // Only the exact requested groups (expanded for native packed
        // siblings) need fresh source bytes. No new native read is
        // admitted while a mapping/alias/restore occurrence is pending.
        tiled.pin_private_read_union(&self.copy.texture, requested)
    }

    fn source_union_current(&self, guard: &crate::tiles::PrivateReadUnion) -> bool {
        let current = if self.single_native {
            crate::resource::single_native_source_current(self.resource(), &self.copy, guard.source_mask())
        } else {
            crate::resource::sparse_source_current(self.resource(), &self.copy, guard.source_mask())
        };
        current && self.native_read_ready() && guard.current(&self.copy.texture)
    }

    /// One validation for the union of exact pinned ranges of a single
    /// native identity. This is occurrence-local, never a cache across
    /// submissions or across separate validation boundaries.
    pub(crate) fn source_group_current(pins: &[std::sync::Arc<Self>]) -> bool {
        Self::source_group_union(pins).is_some()
    }

    /// The settled promotion plan has already acquired each new exact
    /// sampleable lease. Check source bytes once per native identity,
    /// across all planned spans, before any descriptor is rewritten.
    pub(crate) fn promotion_sources_current(pins: &mut [std::sync::Arc<Self>]) -> bool {
        !pins.iter().any(|pin| pin.pending() || !pin.single_native())
            && grouped_promotion_sources(pins, |pin| pin.serial(), Self::source_group_current)
    }

    fn source_group_union(pins: &[std::sync::Arc<Self>]) -> Option<crate::tiles::PrivateReadUnion> {
        pins.first()?.read_source_union(Self::source_group_requested(pins)?)
    }

    fn source_group_requested(pins: &[std::sync::Arc<Self>]) -> Option<u32> {
        let first = pins.first()?;
        let mut requested = 0;
        for pin in pins {
            if pin.resource != first.resource || pin.single_native != first.single_native
                || !std::sync::Arc::ptr_eq(&pin.copy, &first.copy)
                || !pin.exact_read_lease() { return None; }
            requested |= pin.requested;
        }
        Some(requested)
    }

    /// Final static-reader validation returns its actual physical owner.
    /// Keep every exact descriptor and the entire mapped union, rather
    /// than dropping the union at the CPU validation boundary.
    pub(crate) fn acquire_read_group(pins: Vec<std::sync::Arc<Self>>,
        paired: Option<std::sync::Arc<crate::resource::HostTexture>>) -> Option<PrivateReadGroup> {
        if pins.iter().any(|pin| pin.pending()) { return None; }
        let first = pins.first()?;
        if first.single_native != paired.is_none() { return None; }
        let alias_receipt = crate::resource::private_span_receipt(first.resource())?;
        let stamp = ReadSourceStamp::observe(&first.copy, paired.as_deref());
        if !stamp.epoch.is_multiple_of(2) { return None; }
        let producer = first.copy.sparse_source.as_ref()?.producer_receipt()?;
        let union = first.pin_source_union(Self::source_group_requested(&pins)?)?;
        let protection = first.copy.sparse_source.as_ref()?.readonly_source(union.source_mask())?;
        // Protection is observed before the digest; the earlier producer
        // receipt detects even transient known writable transitions.
        if !first.source_union_current(&union) { return None; }
        let group = PrivateReadGroup { pins, union, paired, stamp, alias_receipt, producer, protection };
        group.current().then_some(group)
    }

    fn pending_owner_current(&self) -> bool {
        self.single_native && self.range.is_none() && self._identity.is_some()
            && self.pending.as_ref().zip(self.copy.tiled.as_ref()).is_some_and(|(range, tiled)|
                range.belongs_to(tiled) && private_srv_lease(self.requested, range.mask(), tiled.every_level()))
            && crate::resource::single_native_refresh_owner(self.resource(), &self.copy)
    }

    /// Only the fresh private-table seal path may use this weaker proof.
    /// A pending owner is deliberately never returned by generic current().
    pub(crate) fn private_recording_eligible(&self) -> bool {
        if self.pending() { self.pending_owner_current() } else { self.source_current() }
    }

    pub(crate) fn private_recording_current(&self, view: &View) -> bool {
        if !self.pending() { return self.current(view); }
        matches!(view, View::Shader(resource, desc) if *resource == self.resource && *desc == self.desc)
            && self.pending_owner_current()
    }

    pub(crate) fn current(&self, view: &View) -> bool {
        if self.pending() { return false; }
        let desc = match view {
            View::Shader(_, desc) => *desc,
            View::Placed(false, resource, desc) if resource[0] != 1 => desc[..10].try_into().ok(),
            _ => return false,
        };
        let Some(resource) = ahead_view_resource(view) else { return false; };
        if resource as usize != self.resource { return false; }
        if self.sparse() && self._identity.is_none() { return false; }
        desc == self.desc
            && crate::resource::descriptor_copy_current(resource, &self.copy)
            && match (&self.copy.tiled, &self.range) {
                (None, None) => true,
                (Some(tiled), Some(range)) => range.belongs_to(tiled)
                    && private_srv_lease(self.requested, range.mask(), tiled.every_level())
                    && tiled.completed_sampleable_mask() & range.mask() == range.mask()
                    && self.source_current(),
                _ => false,
            }
    }
}

pub(crate) struct PrivateReadGroup {
    pins: Vec<std::sync::Arc<TextureDescriptorPin>>,
    union: crate::tiles::PrivateReadUnion,
    paired: Option<std::sync::Arc<crate::resource::HostTexture>>,
    stamp: ReadSourceStamp,
    alias_receipt: crate::resource::alias_ownership::SpanReceipt,
    producer: crate::inplace::PhysicalSourceReadReceipt,
    protection: crate::watch::ReadOnlySource,
}

/// This receipt excludes registered remaps; the separate producer and
/// protection receipts qualify the selected source bytes.
/// Keep the exact paired identity and both write-invalidation generations
/// instead of trusting a still-mapped sparse allocation alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReadSourceStamp {
    epoch: u64,
    sparse_generation: u64,
    paired_generation: Option<u64>,
}

impl ReadSourceStamp {
    fn observe(sparse: &crate::resource::HostTexture, paired: Option<&crate::resource::HostTexture>) -> Self {
        Self { epoch: crate::watch::changes(),
            sparse_generation: sparse.host_written_generation.load(Ordering::Acquire),
            paired_generation: paired.map(|copy| copy.host_written_generation.load(Ordering::Acquire)) }
    }

    fn matches(self, actual: Self) -> bool {
        self.epoch.is_multiple_of(2) && self == actual
    }

    fn lease(self, section_epoch: Option<u64>) -> Option<crate::watch::Reading> {
        if section_epoch.is_some_and(|epoch| epoch != self.epoch) { return None; }
        crate::watch::title_memory_reading_at_epoch(self.epoch)
    }
}

impl PrivateReadGroup {
    fn unchanged(&self) -> bool {
        let first = &self.pins[0];
        first.native_read_ready()
            && self.paired.as_ref().is_none_or(|copy| !copy.host_written.load(Ordering::Acquire))
            && self.stamp.matches(ReadSourceStamp::observe(&first.copy, self.paired.as_deref()))
    }

    fn current(&self) -> bool {
        let first = &self.pins[0];
        self.unchanged()
            && self.producer.current()
            && self.protection.current()
            && crate::resource::private_read_identity_current(first.resource(), &first.copy, self.paired.as_ref())
            && crate::resource::private_span_current(first.resource(), self.alias_receipt)
            && self.union.current(&first.copy.texture)
            && self.unchanged()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadIssuePhase {
    Prepared,
    Issued(u64),
    Signalled(u64),
    Landed(u64),
}

struct ReadIssueState {
    queue: usize,
    fence: usize,
    phase: ReadIssuePhase,
}

impl ReadIssueState {
    fn begin(&mut self, queue: usize, fence: usize, target: u64, seen: u64) -> bool {
        let previous = match self.phase {
            ReadIssuePhase::Prepared => 0,
            ReadIssuePhase::Landed(previous) => previous,
            _ => return false,
        };
        if self.queue == 0 || self.fence == 0 || self.queue != queue || self.fence != fence
            || target == u64::MAX || seen == u64::MAX || target <= seen || target <= previous {
            return false;
        }
        self.phase = ReadIssuePhase::Issued(target);
        true
    }

    fn signal(&mut self, queue: usize, fence: usize, target: u64) -> bool {
        if self.queue != queue || self.fence != fence || self.phase != ReadIssuePhase::Issued(target) {
            return false;
        }
        self.phase = ReadIssuePhase::Signalled(target);
        true
    }

    fn land(&mut self, fence: usize, target: u64, seen: u64) -> bool {
        if self.fence != fence || self.phase != ReadIssuePhase::Signalled(target)
            || seen == u64::MAX || seen < target {
            return false;
        }
        self.phase = ReadIssuePhase::Landed(target);
        true
    }

    fn releasable(&self, seen: u64) -> bool {
        match self.phase {
            ReadIssuePhase::Prepared | ReadIssuePhase::Landed(_) => true,
            ReadIssuePhase::Signalled(target) => seen != u64::MAX && seen >= target,
            ReadIssuePhase::Issued(_) => false,
        }
    }

    // Only a successful Signal on this occurrence's exact queue makes
    // its numeric target meaningful. Never reap an unconfirmed issue.
    fn quarantine_target(&self) -> u64 {
        match self.phase {
            ReadIssuePhase::Signalled(target) => target,
            _ => 0,
        }
    }
}

struct PrivateReadOwnership {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    groups: Vec<PrivateReadGroup>,
    observation: Mutex<ReadFenceObservation>,
}

/// Unlike a one-shot private upload fence, the host fence is shared
/// across ordered submissions. A later value may prove an accepted
/// earlier target, but a regression or device loss must not resurrect
/// an uncertain read owner.
#[derive(Default)]
struct ReadFenceObservation {
    last: u64,
    invalid: bool,
}

impl ReadFenceObservation {
    fn observe(&mut self, read: impl FnOnce() -> (u64, bool)) -> u64 {
        if self.invalid { return u64::MAX; }
        let (seen, healthy) = read();
        if !healthy || seen == u64::MAX || seen < self.last {
            self.invalid = true;
            return u64::MAX;
        }
        self.last = seen;
        seen
    }
}

impl PrivateReadOwnership {
    fn completion_seen(&self) -> u64 {
        self.observation.lock().unwrap_or_else(|e| e.into_inner()).observe(|| unsafe {
            (self.fence.GetCompletedValue(), self.device.GetDeviceRemovedReason().is_ok())
        })
    }
}

struct RetiredPrivateReads {
    owner: PrivateReadOwnership,
    target: u64,
}

// SAFETY: the same move-only retained COM objects and synchronized tile
// pins as PrivateSubmissionReads, released only after native completion.
unsafe impl Send for RetiredPrivateReads {}

use crate::texture::ahead::{FlightQuarantine, QuarantineSlot};
const PRIVATE_READ_RETENTION_LIMIT: usize = 256;
static PRIVATE_READ_QUARANTINE: Mutex<FlightQuarantine<RetiredPrivateReads>> =
    Mutex::new(FlightQuarantine::new());

pub(crate) fn collect_private_read_quarantine() {
    let completed = {
        let mut pending = PRIVATE_READ_QUARANTINE.lock().unwrap_or_else(|e| e.into_inner());
        pending.landed_exact::<8>(|entry| (
            entry.owner.completion_seen(), entry.target))
    };
    // Releasing descriptor pins may take resource and tile locks.
    // Never destroy them while holding the quarantine mutex.
    drop(completed);
}

/// One actual host submission owns these already-validated readers.
/// A synchronous timed submission may send successive groups on its
/// same queue; an asynchronous submission moves this exact owner into
/// its flight. Neither recording reuse nor a numeric unrelated fence
/// can release the mapped union before native completion.
pub(crate) struct PrivateSubmissionReads {
    owner: Option<PrivateReadOwnership>,
    issue: ReadIssueState,
    retention: Option<QuarantineSlot<RetiredPrivateReads>>,
}

/// All exclusions are short-lived, only through actual native issue and
/// Signal. Drop leaf indices first; do not hold them across a wait.
pub(crate) struct PrivateIssueLease {
    _alias: Option<crate::resource::alias_ownership::IssueLease>,
    _producer: Option<crate::inplace::PrivateProducerIssue>,
    _mapping: crate::watch::Reading,
}

impl PrivateIssueLease {
    pub(crate) fn section(mapping: crate::watch::Reading) -> Self {
        Self { _alias: None, _producer: None, _mapping: mapping }
    }
}

// SAFETY: retained D3D12 objects are free-threaded. This move-only
// owner is transferred to the landing thread after successful signal;
// its tile pin release uses the same Given lock as every other reader.
unsafe impl Send for PrivateSubmissionReads {}

impl PrivateSubmissionReads {
    pub(crate) fn new(device: &ID3D12Device, queue: &ID3D12CommandQueue, fence: &ID3D12Fence,
        groups: Vec<PrivateReadGroup>) -> Option<Self> {
        use windows::core::Interface;
        let mut parent: Option<ID3D12Device> = None;
        if groups.is_empty()
            || !crate::texture::ahead::queue_on_device(queue, device, D3D12_COMMAND_LIST_TYPE_DIRECT)
            || unsafe { fence.GetDevice(&mut parent) }.is_err()
            || !parent.is_some_and(|parent| parent.as_raw() == device.as_raw())
            || groups.iter().any(|group| !crate::texture::ahead::resource_on_device(
                &group.pins[0].copy.texture, device)
                || group.paired.as_ref().is_some_and(|paired|
                    !crate::texture::ahead::resource_on_device(&paired.texture, device))
                || group.stamp.epoch != groups[0].stamp.epoch) {
            return None;
        }
        let issue = ReadIssueState { queue: queue.as_raw() as usize, fence: fence.as_raw() as usize,
            phase: ReadIssuePhase::Prepared };
        // Reserve before any native issue; the failure path cannot
        // allocate a new retention entry. Reap settled entries before
        // admission, including when optional sweeps are disabled.
        collect_private_read_quarantine();
        let retention = QuarantineSlot::reserve_bounded(
            &PRIVATE_READ_QUARANTINE, PRIVATE_READ_RETENTION_LIMIT)?;
        Some(Self { owner: Some(PrivateReadOwnership { device: device.clone(), queue: queue.clone(),
            fence: fence.clone(), groups, observation: Mutex::default() }), issue, retention: Some(retention) })
    }

    pub(crate) fn conflicts(&self, copy: &crate::resource::HostTexture) -> bool {
        use windows::core::Interface;
        self.owner.as_ref().is_some_and(|owner| owner.groups.iter().any(|group|
            group.pins[0].copy.texture.as_raw() == copy.texture.as_raw()
                || group.paired.as_ref().is_some_and(|pair| pair.texture.as_raw() == copy.texture.as_raw())))
    }

    pub(crate) fn conflicts_serial(&self, serial: u64) -> bool {
        self.owner.as_ref().is_some_and(|owner| owner.groups.iter().any(|group|
            group.pins[0].copy.serial == serial
                || group.paired.as_ref().is_some_and(|pair| pair.serial == serial)))
    }

    pub(crate) fn conflicts_state(&self, key: usize) -> bool {
        self.owner.as_ref().is_some_and(|owner| owner.groups.iter().any(|group|
            std::sync::Arc::as_ptr(&group.pins[0].copy) as usize == key
                || group.paired.as_ref().is_some_and(|pair| std::sync::Arc::as_ptr(pair) as usize == key)))
    }

    /// Check identities before taking the nonblocking mapping read lease.
    /// The caller holds that lease only through native issue and Signal,
    /// never through callbacks or a GPU wait. A section uses this same
    /// lease, not a second recursive acquisition.
    pub(crate) fn begin(&mut self, queue: &ID3D12CommandQueue, fence: &ID3D12Fence, target: u64,
        section_epoch: Option<u64>, section_current: impl FnOnce() -> bool) -> Option<PrivateIssueLease> {
        use windows::core::Interface;
        let owner = self.owner.as_ref()?;
        if owner.queue.as_raw() != queue.as_raw() || owner.fence.as_raw() != fence.as_raw()
            || owner.groups.iter().any(|group| !group.current()) { return None; }
        let reading = owner.groups.first()?.stamp.lease(section_epoch)?;
        // Section validation may inspect its own registries. Complete it
        // before taking the leaf alias lock, never while holding both.
        if !section_current() { return None; }
        let producer = crate::inplace::private_producer_issue(
            owner.groups.iter().map(|group| &group.producer), &reading)?;
        // Under the producer leaf lease, no registered protection
        // transition can open these exact private source pages.
        if owner.groups.iter().any(|group| !group.protection.current()) { return None; }
        let alias = crate::resource::alias_ownership::issue_for_receipts(
            owner.groups.iter().map(|group| group.alias_receipt))?;
        // Only atomics here: no resource registry/tile locks beneath the
        // mapping lease. The retained union excludes native remapping.
        if owner.groups.iter().any(|group| !group.unchanged()) { return None; }
        self.issue.begin(queue.as_raw() as usize, fence.as_raw() as usize, target,
            owner.completion_seen())
            .then_some(PrivateIssueLease { _alias: Some(alias), _producer: Some(producer), _mapping: reading })
    }

    /// Called only after the actual queue's Signal returned success.
    pub(crate) fn signal(&mut self, queue: &ID3D12CommandQueue, fence: &ID3D12Fence, target: u64) -> bool {
        use windows::core::Interface;
        self.issue.signal(queue.as_raw() as usize, fence.as_raw() as usize, target)
    }

    /// Native completion, not CPU copyback or an unrelated logical
    /// submission number, retires this reader's physical exclusion.
    pub(crate) fn land(&mut self, fence: &ID3D12Fence, target: u64) -> bool {
        use windows::core::Interface;
        let Some(owner) = &self.owner else { return false; };
        if owner.fence.as_raw() != fence.as_raw() { return false; }
        self.issue.land(fence.as_raw() as usize, target, owner.completion_seen())
    }
}

impl Drop for PrivateSubmissionReads {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.take() {
            // Preserve the exact owners if an unexpected drop occurs
            // before a proven landing. Only a confirmed signal may be
            // reaped by the collector; unconfirmed issue stays retained.
            let seen = if matches!(self.issue.phase, ReadIssuePhase::Signalled(_)) {
                owner.completion_seen()
            } else { 0 };
            if !self.issue.releasable(seen) {
                self.retention.take().expect("preissued reader retention slot")
                    .park(RetiredPrivateReads { owner, target: self.issue.quarantine_target() });
            }
        }
    }
}

#[test]
fn cpu_b193_static_reader_retains_owner_on_regressed_or_removed_fence() {
    use std::sync::Arc;
    struct Retained {
        owner: Arc<()>,
        observation: Mutex<ReadFenceObservation>,
        target: u64,
    }
    let mut issue = ReadIssueState { queue: 7, fence: 9, phase: ReadIssuePhase::Prepared };
    let mut observation = ReadFenceObservation::default();
    assert!(issue.begin(7, 9, 11, observation.observe(|| (10, true))));
    assert!(issue.signal(7, 9, 11));
    assert!(!issue.releasable(observation.observe(|| (10, true))));
    // A later numeric completion on the same shared host fence is
    // legitimate only for an accepted occurrence and healthy device.
    assert!(issue.releasable(observation.observe(|| (15, true))));
    assert!(!issue.releasable(observation.observe(|| (14, true))));
    assert!(!issue.releasable(observation.observe(|| panic!("sticky invalid"))));
    let owner = Arc::new(());
    static PENDING: Mutex<FlightQuarantine<Retained>> = Mutex::new(FlightQuarantine::new());
    QuarantineSlot::reserve_bounded(&PENDING, 2).unwrap()
        .park(Retained { owner: owner.clone(), observation: Mutex::new(observation), target: 11 });
    assert!(PENDING.lock().unwrap().landed_exact::<1>(|entry| (
        entry.observation.lock().unwrap().observe(|| panic!("never revive invalid owner")), entry.target))[0].is_none());
    assert_eq!(Arc::strong_count(&owner), 2);
    // An unconfirmed issue has no accepted target, even with a large
    // numeric fence. A healthy accepted owner can retire separately.
    QuarantineSlot::reserve_bounded(&PENDING, 2).unwrap()
        .park(Retained { owner: owner.clone(), observation: Mutex::default(), target: 19 });
    let done = PENDING.lock().unwrap().landed_exact::<2>(|entry| (
        entry.observation.lock().unwrap().observe(|| (20, true)), entry.target));
    assert_eq!(done.iter().flatten().count(), 1);
    assert!(Arc::ptr_eq(&done[0].as_ref().unwrap().owner, &owner));
    drop(done);
    assert_eq!(Arc::strong_count(&owner), 2);
    let mut removed = ReadFenceObservation::default();
    assert_eq!(removed.observe(|| (11, false)), u64::MAX);
    assert_eq!(removed.observe(|| panic!("removed device is terminal")), u64::MAX);
    let mut unconfirmed = ReadIssueState { queue: 7, fence: 9, phase: ReadIssuePhase::Prepared };
    assert!(unconfirmed.begin(7, 9, 11, 10));
    assert_eq!(unconfirmed.quarantine_target(), 0);
    assert!(!unconfirmed.releasable(20));
}

#[test]
fn cpu_b171_sparse_source_receipt_requires_exact_completed_mapping_epoch() {
    use std::sync::mpsc;
    let stamp = ReadSourceStamp { epoch: crate::watch::changes(),
        sparse_generation: 7, paired_generation: Some(11) };
    assert!(stamp.matches(stamp));
    assert!(!stamp.matches(ReadSourceStamp { sparse_generation: 8, ..stamp }));
    assert!(!stamp.matches(ReadSourceStamp { paired_generation: Some(12), ..stamp }));
    assert!(!stamp.matches(ReadSourceStamp { paired_generation: None, ..stamp }));
    let odd = ReadSourceStamp { epoch: stamp.epoch | 1, ..stamp };
    assert!(!odd.matches(odd));
    assert!(stamp.lease(Some(stamp.epoch.wrapping_add(2))).is_none());
    let lease = stamp.lease(Some(stamp.epoch)).expect("one shared mapping lease");
    // A real mapping writer must not acquire the lease until issue ends.
    let (start, started) = mpsc::channel();
    let (done, completed) = mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            start.send(()).unwrap();
            let _write = crate::watch::title_memory_remapping();
            done.send(()).unwrap();
        });
        started.recv().unwrap();
        assert!(completed.try_recv().is_err());
        assert_eq!(crate::watch::changes(), stamp.epoch);
        drop(lease);
        completed.recv().unwrap();
    });
    assert!(stamp.lease(None).is_none());
    let next = ReadSourceStamp { epoch: crate::watch::changes(), ..stamp };
    assert!(next.lease(None).is_some());
}

#[test]
fn cpu_b168_static_reader_retirement_requires_exact_native_issue_and_signal() {
    let mut issue = ReadIssueState { queue: 7, fence: 9, phase: ReadIssuePhase::Prepared };
    assert!(issue.releasable(0));
    assert!(!issue.begin(8, 9, 11, 10));
    assert!(!issue.begin(7, 8, 11, 10));
    assert!(!issue.begin(7, 9, 10, 10));
    assert!(!issue.begin(7, 9, 11, u64::MAX));
    assert!(!issue.begin(7, 9, u64::MAX, 10));
    assert!(issue.begin(7, 9, 11, 10));
    assert_eq!(issue.quarantine_target(), 0);
    assert!(!issue.releasable(11));
    assert!(!issue.begin(7, 9, 12, 10));
    assert!(!issue.land(9, 11, 11));
    assert!(!issue.signal(8, 9, 11));
    assert!(!issue.signal(7, 9, 12));
    assert!(issue.signal(7, 9, 11));
    assert_eq!(issue.quarantine_target(), 11);
    assert!(!issue.signal(7, 9, 11));
    assert!(!issue.land(8, 11, 11));
    assert!(!issue.land(9, 12, 12));
    assert!(!issue.land(9, 11, 10));
    assert!(!issue.land(9, 11, u64::MAX));
    assert!(!issue.releasable(u64::MAX));
    assert!(!issue.releasable(10));
    assert!(issue.releasable(11));
    assert!(issue.land(9, 11, 11));
    assert_eq!(issue.quarantine_target(), 0);
    assert!(!issue.begin(7, 9, 11, 10));
    assert!(issue.begin(7, 9, 12, 11));
    assert!(!issue.releasable(12));
}

#[derive(Default)]
struct SlotOwner {
    resource: Option<ID3D12Resource>,
    texture: Option<std::sync::Arc<TextureDescriptorPin>>,
}

/// Read-only replacement plan for one slot of an exclusively retained
/// private span. Holding the original pin makes identity comparison exact
/// even if the source is no longer sampleable.
pub(crate) struct OrdinarySpanSlot {
    index: u32,
    pub(crate) old: std::sync::Arc<TextureDescriptorPin>,
    new: std::sync::Arc<TextureDescriptorPin>,
    desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC>,
}

pub(crate) struct PendingSpanSlot {
    pub(crate) index: u32,
    pub(crate) old: std::sync::Arc<TextureDescriptorPin>,
    pub(crate) new: std::sync::Arc<TextureDescriptorPin>,
    desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC>,
}

/// A private descriptor span acquires an immutable version only after
/// construction completes. Its reservation belongs to the recording;
/// releasing a different or partial span cannot unseal it.
#[derive(Default)]
struct PrivateVersions {
    next: u64,
    spans: std::collections::BTreeMap<u32, (u32, u64)>,
}

impl PrivateVersions {
    fn overlaps(&self, first: u32, end: u32) -> bool {
        self.spans.range(..end).next_back().is_some_and(|(_, &(stop, _))| stop > first)
    }

    fn seal(&mut self, first: u32, count: u32) -> Option<u64> {
        let end = first.checked_add(count)?;
        if count == 0 || self.overlaps(first, end) { return None; }
        self.next = self.next.checked_add(1)?;
        self.spans.insert(first, (end, self.next));
        Some(self.next)
    }

    fn current(&self, first: u32, count: u32, version: u64) -> bool {
        first.checked_add(count).is_some_and(|end| self.spans.get(&first) == Some(&(end, version)))
    }

    fn release(&mut self, first: u32, count: u32, version: Option<u64>) -> bool {
        let Some(end) = first.checked_add(count) else { return false; };
        if !self.overlaps(first, end) { return version.is_none(); }
        if !version.is_some_and(|version| self.current(first, count, version)) { return false; }
        self.spans.remove(&first);
        true
    }
}

#[cfg(test)]
mod private_version74_tests {
    use super::PrivateVersions;

    #[test]
    fn cpu_private74_seal_is_exact_and_reuse_changes_version() {
        let mut v = PrivateVersions::default();
        let a = v.seal(20, 4).unwrap();
        assert!(v.current(20, 4, a));
        assert!(v.overlaps(21, 22));
        assert!(!v.overlaps(24, 25));
        assert!(v.seal(21, 1).is_none());
        assert!(!v.release(20, 3, Some(a)));
        assert!(!v.release(19, 6, Some(a)));
        assert!(!v.release(20, 4, None));
        assert!(v.current(20, 4, a));
        assert!(v.release(20, 4, Some(a)));
        let b = v.seal(20, 4).unwrap();
        assert_ne!(a, b);
        assert!(!v.release(20, 4, Some(a)));
        assert!(!v.current(20, 4, a));
        assert!(v.current(20, 4, b));
    }

    #[test]
    fn cpu_private74_invalid_spans_do_not_publish_versions() {
        let mut v = PrivateVersions::default();
        assert!(v.seal(0, 0).is_none());
        assert!(v.seal(u32::MAX, 1).is_none());
        assert_eq!(v.seal(0, 2), Some(1));
        assert_eq!(v.seal(2, 2), Some(2));
        assert!(!v.release(0, 4, Some(1)));
        assert!(v.current(0, 2, 1));
        assert!(v.current(2, 2, 2));
    }
}

/// A shared descriptor may be read by index, including a value not known
/// until the GPU executes. Retain every displaced owner that a recording
/// could have observed, even if the recording has not been submitted.
/// Epochs belong to one heap instance, never to a recycled guest address.
struct SharedUses<T> {
    state: Mutex<SharedUseState<T>>,
}

struct SharedUseState<T> {
    latest: u64,
    active: std::collections::BTreeSet<u64>,
    retired: std::collections::VecDeque<(u64, std::sync::Arc<T>)>,
}

impl<T> Default for SharedUses<T> {
    fn default() -> Self {
        Self { state: Mutex::new(SharedUseState {
            latest: 0, active: Default::default(), retired: Default::default(),
        }) }
    }
}

struct SharedUse<T> {
    owner: std::sync::Arc<SharedUses<T>>,
    epoch: u64,
}

impl<T> SharedUses<T> {
    fn begin(self: &std::sync::Arc<Self>) -> std::sync::Arc<SharedUse<T>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.latest = state.latest.checked_add(1).expect("descriptor heap recording epoch exhausted");
        let epoch = state.latest;
        state.active.insert(epoch);
        std::sync::Arc::new(SharedUse { owner: self.clone(), epoch })
    }

    fn displace(&self, owner: std::sync::Arc<T>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.active.is_empty() {
            let epoch = state.latest;
            state.retired.push_back((epoch, owner));
        }
    }

    fn finish(&self, epoch: u64) {
        // Release outside the lock: an owner's destruction may enter
        // resource or tile accounting, and may itself retire objects.
        let released = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.active.remove(&epoch);
            let oldest = state.active.first().copied();
            let mut released = Vec::new();
            while state.retired.front().is_some_and(|(after, _)|
                oldest.is_none_or(|oldest| oldest > *after))
            {
                released.push(state.retired.pop_front().unwrap().1);
            }
            released
        };
        drop(released);
    }
}

impl<T> Drop for SharedUse<T> {
    fn drop(&mut self) { self.owner.finish(self.epoch); }
}

#[cfg(test)]
mod shared_use71_tests {
    use super::SharedUses;
    use std::sync::Arc;

    #[test]
    fn cpu_static71_rewrite_before_submission_retains_original_owner() {
        let heap = Arc::new(SharedUses::default());
        let list = heap.begin();
        let replay = list.clone();
        let first = Arc::new(1);
        let weak = Arc::downgrade(&first);
        heap.displace(first);
        assert!(weak.upgrade().is_some());
        drop(list);
        assert!(weak.upgrade().is_some(), "another execution retains the recording");
        drop(replay);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn cpu_static71_overlapping_recordings_release_only_eligible_epochs() {
        let heap = Arc::new(SharedUses::default());
        let early = heap.begin();
        let first = Arc::new(1);
        let first_weak = Arc::downgrade(&first);
        heap.displace(first);
        let late = heap.begin();
        let second = Arc::new(2);
        let second_weak = Arc::downgrade(&second);
        heap.displace(second);
        drop(early);
        assert!(first_weak.upgrade().is_none());
        assert!(second_weak.upgrade().is_some());
        drop(late);
        assert!(second_weak.upgrade().is_none());
    }

    #[test]
    fn cpu_static71_heap_destruction_and_replacement_are_independent() {
        let old = Arc::new(SharedUses::default());
        let first_list = old.begin();
        let owner = Arc::new(7);
        let weak = Arc::downgrade(&owner);
        // Same operation used to displace live owners at heap destruction.
        old.displace(owner);
        drop(old);
        let replacement = Arc::new(SharedUses::<i32>::default());
        let replacement_list = replacement.begin();
        drop(replacement_list);
        assert!(weak.upgrade().is_some());
        drop(first_list);
        assert!(weak.upgrade().is_none());
        let unreferenced = Arc::new(8);
        let weak = Arc::downgrade(&unreferenced);
        replacement.displace(unreferenced);
        assert!(weak.upgrade().is_none());
    }
}

/// A displaced static view may own a suballocation as well as a resource.
/// Retaining the COM resource alone is not sufficient for either case.
struct SharedSlotOwner {
    _resource: Option<ID3D12Resource>,
    _upload: Option<std::sync::Arc<crate::host::UploadReservation>>,
    _texture: Option<std::sync::Arc<TextureDescriptorPin>>,
}

impl Made {
    const LOCKS: usize = 512;

    fn new(count: usize) -> Self {
        let mut keys = Vec::new();
        keys.resize_with(count, Default::default);
        let mut serials = Vec::new();
        serials.resize_with(count, Default::default);
        Made { keys, serials, locks: [const { Mutex::new(()) }; Self::LOCKS] }
    }

    /// The lock slot `index` is made under. Neighbours have different ones.
    fn lock(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        self.locks[index as usize % Self::LOCKS].lock().unwrap_or_else(|e| e.into_inner())
    }

    fn get(&self, index: u32) -> Option<u64> {
        Some(self.keys.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Under the slot's lock.
    fn set(&self, index: u32, key: u64) {
        if let Some(k) = self.keys.get(index as usize) {
            k.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    fn get_serial(&self, index: u32) -> Option<u64> {
        Some(self.serials.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Under the slot's lock.
    fn set_serial(&self, index: u32, serial: u64) {
        if let Some(s) = self.serials.get(index as usize) {
            s.store(serial, std::sync::atomic::Ordering::Release);
        }
    }
}

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Exact recording-owned constant descriptor, not just a heap address
/// and a recycled dynamic index. Retain the old binding for restoration
/// before returning the intermediate GPU buffer to its pool.
pub(crate) struct CardConstantSlot {
    pub(crate) heap: usize,
    heap_id: u64,
    pub(crate) index: u32,
    pub(crate) size: u32,
    original: ID3D12Resource,
    gpu: u64,
    upload: Option<std::sync::Arc<crate::host::UploadReservation>>,
}

struct CardSlotClaims<T>(std::collections::BTreeMap<u32, (std::sync::Weak<T>, bool)>);

impl<T> Default for CardSlotClaims<T> {
    fn default() -> Self { Self(Default::default()) }
}

impl<T> CardSlotClaims<T> {
    fn current(&self, index: u32, slot: &std::sync::Arc<T>, patched: bool) -> bool {
        self.0.get(&index).is_some_and(|(claim, state)|
            *state == patched && claim.ptr_eq(&std::sync::Arc::downgrade(slot)))
    }
    fn set(&mut self, index: u32, slot: &std::sync::Arc<T>, patched: bool) {
        self.0.insert(index, (std::sync::Arc::downgrade(slot), patched));
    }
    fn remove(&mut self, index: u32) {
        self.0.remove(&index);
    }
}

#[test]
fn cpu_b195_card_constant_claim_rejects_recycled_slot_and_wrong_phase() {
    let mut claims = CardSlotClaims::default();
    let original = std::sync::Arc::new(());
    let replacement = std::sync::Arc::new(());
    claims.set(3, &original, false);
    assert!(claims.current(3, &original, false));
    assert!(!claims.current(3, &replacement, false));
    assert!(!claims.current(3, &original, true));
    claims.set(3, &original, true);
    assert!(claims.current(3, &original, true));
    assert!(!claims.current(3, &original, false));
    claims.remove(3);
    claims.set(3, &replacement, false);
    assert!(!claims.current(3, &original, true));
    assert!(claims.current(3, &replacement, false));
    assert!(!claims.current(4, &replacement, false));
}

/// The primary and raw-twin namespaces have the same allocation
/// extent. Padding and the permanent null slot are not allocations.
fn allocatable_descriptor(count: u32, dynamic: u32, raw: u32, index: u32) -> bool {
    let Some(end) = count.checked_add(dynamic) else { return false; };
    index < end || (raw != 0 && index.checked_sub(raw).is_some_and(|at| at < end))
}

fn guarded_static_count(initialized: bool, sampler: bool, count: u32, dynamic: u32,
    null: u32, raw: u32, expected_raw: u32) -> Option<u32> {
    (initialized && !sampler && count != 0 && null != 0
        && null < victory_shader::emit::SLOT_STRIDES_COUNT
        && raw == expected_raw && (raw == 0 || (raw.is_power_of_two() && raw.checked_sub(1) == Some(null)))
        && count.checked_add(dynamic).is_some_and(|end| end <= null))
        .then_some(count)
}

#[test]
fn cpu_b196_static_heap_bound_excludes_dynamic_padding_and_null_writes() {
    assert_eq!(guarded_static_count(true, false, 64, 16, 127, 128, 128), Some(64));
    assert_eq!(guarded_static_count(true, false, 64, 16, 999, 0, 0), Some(64));
    assert_eq!(guarded_static_count(false, false, 64, 16, 127, 128, 128), None);
    assert_eq!(guarded_static_count(true, true, 64, 16, 127, 128, 128), None);
    assert_eq!(guarded_static_count(true, false, 64, 64, 127, 128, 128), None);
    assert_eq!(guarded_static_count(true, false, 64, 16, 127, 0, 128), None);
    assert_eq!(guarded_static_count(true, false, u32::MAX, 16, 127, 128, 128), None);
    for index in [0, 63, 64, 79, 128, 191, 192, 207] {
        assert!(allocatable_descriptor(64, 16, 128, index));
    }
    for index in [80, 126, 127, 208, 254, 255, 256, u32::MAX] {
        assert!(!allocatable_descriptor(64, 16, 128, index));
    }
}

pub(crate) struct HostHeap {
    /// Identity of this host heap instance, checked by [`release`] so a stale
    /// list resetting after a title heap was replaced at the same address does
    /// not free slots belonging to the new heap.
    id: u64,
    // Worker callbacks may outlive the title heap. They own this token,
    // never a pointer to the heap or a reference to its descriptor memory.
    flip_alive: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub(crate) buffer_sweep: Mutex<crate::draw::BufferSweep>,
    pub(crate) buffer_frame: std::sync::atomic::AtomicU64,
    // Only actual static buffer descriptors need this metadata. Keep a
    // weak link to the exact shadow, not another resident mirror owner.
    buffer_bindings: std::sync::OnceLock<Mutex<std::collections::HashMap<u32, StaticBufferBinding<crate::shadow::Shadow>>>>,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    null_initialized: bool,
    /// Where the raw twins of the title's slots start
    /// (`victory_shader::emit::raw_views`; 0: there are none), and which of
    /// them are not null.
    raw: u32,
    twins: Vec<std::sync::atomic::AtomicBool>,
    /// When each slot was written last (with `crate::book`; else empty).
    #[cfg(feature = "diagnostics")]
    written: Vec<std::sync::atomic::AtomicU32>,
    /// The record (view index and generation) each slot was last made from.
    made: Made,
    /// The same for a slot whose descriptor is made and stays (else 0): what
    /// [`HostHeap::mirror`] asks first, without the lock. Changed under it.
    quick: Vec<std::sync::atomic::AtomicU64>,
    /// The records of the title's heap as the pass over records copied in
    /// as bytes last saw them ([`Copied::changes`]). Made on first
    /// use.
    copied: Mutex<Vec<u8>>,
    /// New ones of them that wait for a draw ([`HostHeap::copied_wait`]),
    /// by the frame they were found in.
    waiting: Mutex<std::collections::VecDeque<(u64, Vec<u32>)>>,
    /// The slots made from a texture whose memory was found away, with what
    /// they were made from and when that was
    /// ([`HostHeap::texture_slot_gone`]).
    away: Mutex<std::collections::HashMap<u32, (u64, u64)>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    ///
    /// A lock for each slot: one for the heap was what the recording threads
    /// waited for most (5.6 % of their time, profile waits-1: each descriptor
    /// made for a draw takes it, and lets go of what the slot held under it).
    kept: Box<[Mutex<SlotOwner>]>,
    shared_uses: std::sync::Arc<SharedUses<SharedSlotOwner>>,
    private_versions: Mutex<PrivateVersions>,
    /// A static slot whose reserved source could not be exposed as an
    /// ordinary descriptor. Do not bind this heap to a new consumer until
    /// its exact replacement record is safely mirrored.
    blocked_static: Mutex<std::collections::BTreeSet<u32>>,
    /// Only opt-in ring-backed constant slots have a range owner. Keep it
    /// even after the recording resets: the old slot may still be read.
    upload_ranges: std::sync::OnceLock<Mutex<std::collections::BTreeMap<u32, std::sync::Arc<crate::host::UploadReservation>>>>,
    /// Dynamic GPU constant slots own their private resource even when
    /// VICTORY_SLOT_HOLDS is disabled. The slot and raw twin are retired
    /// together before the dynamic range can be reused.
    native_constant_slots: Mutex<std::collections::BTreeSet<u32>>,
    card_constant_slots: std::sync::OnceLock<Mutex<CardSlotClaims<CardConstantSlot>>>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<(u32, Vec<bool>)>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need. (A free run that lies across
    /// the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Slots,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Slots,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: Mutex<TextureQueue>,
    /// What `textures` holds, read without its lock ([`QueueMarks`]).
    marks: std::sync::Arc<QueueMarks>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
    // An independent watermark for the optional shared remap journal.
    // The cursor is held until this heap has queued all affected slots.
    remap_seen: Mutex<u64>,
    /// The slots that may be in `placed` (a slot noted there is put here
    /// under its lock, and taken out when it is forgotten there; a slot
    /// another's view made stale stays, which says only "may"): a write of
    /// any other view needs nothing of `placed` ([`spans_quick`]).
    spanned: Slots,
}

/// Since the last frame line: writes that left `placed` alone
/// ([`spans_quick`]), writes that took its lock.
pub(crate) static SPANS_QUICK: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a slot's write of no placed texture view leaves `placed` alone
/// when the slot is not in it ([`HostHeap::spanned`]; `VICTORY_SPANS_QUICK=1`;
/// off by default: its lock is taken for every write, as before).
///
/// Ported from Belobug/VIctory-Belobug-AMD a284ca7 (on by default there).
/// Every record the pass over records copied as bytes mirrors went by that
/// one lock of the heap, from six threads, with the title's own threads and
/// the texture passes: 4 of the 16 ms a frame the submitting thread waited
/// for that pass were its threads waiting there (their run city4, timeline
/// 113). What is done is the same: forgetting a slot that is not there does
/// nothing.
fn spans_quick() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SPANS_QUICK") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPANS_QUICK").is_some_and(|v| v != "0"))
}

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`next_start`],
/// [`first_viewed`]).
static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// Where the next texture placed inside `[start, end)` starts, past the
/// first bytes of the one at `start` ([`HEAD`]): what is there of the
/// texture at `start` ends there, whatever its full size. `None`: no view
/// in a slot shaders pick by index describes memory in that range.
pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).next_start(start, end))
        .min()
}

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose first level with memory changed since a texture pass last took
/// them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The first level with memory of the placed texture at `start` changed:
/// its slots are made again at the next texture pass.
pub(crate) fn levels_changed(start: u64) {
    RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(start);
}

/// [`levels_changed`] once the submissions begun so far (that of the list
/// whose step calls this among them) have run.
pub(crate) fn levels_changed_after(start: u64) {
    let after = crate::host::submissions().0;
    RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner()).push((after, start));
}

static RESHOWN_AFTER: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Slots that show a placed texture from another level than the title's view
/// in them says now, and are made from that view when the upload it needs
/// has run ([`HostHeap::texture_slot_flip`]).
#[derive(Clone, Copy)]
struct Flip {
    /// The submission to wait for.
    after: u64,
    /// The heap (its unique instance id), the slot, where its record is and which
    /// record it was.
    heap: u64,
    index: u32,
    handle: u64,
    key: u64,
    /// Only an ahead flip is tied to a particular worker-owned native
    /// texture. An older completion must not publish a replacement.
    ahead_serial: Option<(u64, bool)>,
    /// The frame it was asked in, of a slot that shows nothing of the
    /// texture until then ([`HostHeap::texture_slot_show_after`]).
    late: Option<u64>,
}

/// Whether a title slot shows a texture that is new to it only once the
/// submission with its upload has finished (`VICTORY_SHOW_AFTER=1`; off).
/// Shown at once, the lists already on the card read it by index while it is
/// made: all three losses whose report had the address book (n08, n11, n15)
/// were page faults in a texture made and shown in the last tenth of a
/// second.
pub(crate) fn show_after() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_AFTER").is_some_and(|v| v != "0"))
}

/// Whether a title slot that would show a texture made while submissions
/// begun before it may still run shows it only once those have finished
/// (`VICTORY_SHOW_NEW_LATER=1`; off: at once, as before). Also an A/B switch
/// in diag builds (`VICTORY_AB`).
///
/// Ported from Belobug/VIctory-Belobug-AMD 4cd2d13 and 91018a5, where it is
/// on by default: [`show_after`] leaves out slots made "at once" from a
/// draw's table, the texture pass's paths that are no upload of theirs, and
/// the heap's own look at buffer views; that fork's device losses with the
/// texture pool (steps-ab2, start-3, a user's play-1125-2107 without ray
/// tracing) were all page faults at the first byte of a texture in a block
/// made that millisecond, its slot changed "at once" while lists sent before
/// read that slot by index. `HostHeap::mirror` then holds such a slot on what
/// it showed (or the neutral texture) and flips it when every submission
/// begun before the texture was made has finished.
pub(crate) fn show_new_later() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SHOW_NEW_LATER") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHOW_NEW_LATER").is_some_and(|v| v == "1"))
}

/// Slots [`show_new_later`] holds back now: heap, slot, record. (A slot
/// held back is held once, not again at each draw that reads it.)
static NEW_PENDING: std::sync::LazyLock<Mutex<std::collections::HashSet<(u64, u32, u64)>>> =
    std::sync::LazyLock::new(Default::default);

/// Slots held back by [`show_new_later`] since the start.
pub(crate) static NEW_LATER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The submissions begun when the host texture `view` shows was made, if
/// one begun before that may still run (`crate::pool::begun_before`). The
/// host texture is made here if it is not yet, as [`make`] would.
fn begun_before(view: &View) -> Option<u64> {
    // (Resolved first: the texture made here, a moment ago, is the case.)
    let shader = match view {
        View::Placed(false, resource, _) if resource[0] != 1 => placed_texture(view)?,
        View::Shader(..) => view.clone(),
        _ => return None,
    };
    let View::Shader(resource, _) = shader else {
        return None;
    };
    let copy = crate::resource::static_copy(resource as crate::object::This)?;
    crate::pool::begun_before(&copy.texture)
}

/// Slots shown late ([`show_after`]), the frames they waited, the longest;
/// those that were given the neutral texture meanwhile; those not shown any
/// more when their time came.
static LATE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a texture slot showed before its last write: its record (0: null or
/// the neutral texture), when (ms), and the submissions begun and finished.
#[cfg(feature = "diagnostics")]
static BEFORE: Mutex<std::collections::BTreeMap<u32, (u64, u64, (u64, u64), &'static str)>> =
    Mutex::new(std::collections::BTreeMap::new());

#[cfg(feature = "diagnostics")]
fn note_before(index: u32, was: u64, by: &'static str) {
    if crate::book::on() {
        let entry = (was, crate::host::now_ms(), crate::host::submissions(), by);
        BEFORE.lock().unwrap_or_else(|e| e.into_inner()).insert(index, entry);
    }
}

/// A 1x1 gray texture, in the place of one that is not there yet.
fn neutral() -> Option<&'static ID3D12Resource> {
    static TEXTURE: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    TEXTURE
        .get_or_init(|| {
            let host = host()?;
            let device = &host.device;
            let (from, data) = host.upload_buffer(256)?;
            // SAFETY: the buffer's mapping; plain creation and recording,
            // waited for before what it names goes.
            unsafe {
                std::ptr::write_bytes(data, 0x80, 256);
                let mut made: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 1,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut made,
                    )
                    .ok()?;
                let made = made?;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
                    .ok()?;
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None).ok()?;
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&made),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                };
                let source = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&from),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
                list.Close().ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).ok()?)]);
                queue.Signal(&fence, 1).ok()?;
                // (Without an event: this waits.)
                fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).ok()?;
                Some(made)
            }
        })
        .as_ref()
}

/// Makes the descriptor of [`neutral`] for a slot of `view` at `at`, if the
/// view is a 2D texture's or an array's; else a null one of its kind.
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    const TEXTURE2D: u32 = 4;
    const TEXTURE2D_ARRAY: u32 = 5;
    let dimension = match view {
        View::Shader(_, Some(desc)) => desc[1],
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        _ => 0,
    };
    let desc = match dimension {
        TEXTURE2D => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        },
        TEXTURE2D_ARRAY => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() },
            },
        },
        _ => {
            null_for(view, at);
            return None;
        }
    };
    let (Some(texture), Some(host)) = (neutral(), host()) else {
        null_for(view, at);
        return None;
    };
    // SAFETY: a slot of our heap, a live texture.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    Some(texture.clone())
}

static FLIPS: Mutex<Vec<Flip>> = Mutex::new(Vec::new());

/// Deferred slot flips recorded into an open or not-yet-submitted command
/// list (`HostHeap::flip`), tracked so a one-shot decoration bake draw can
/// promote them out of the `neutral()` gray stand-in before sampling them.
pub(crate) struct PendingListFlip {
    id: u64,
    origin: (usize, u64),
    flip: Flip,
    loaned: bool,
}

/// A bake may inspect/promote a pending flip while its original list is
/// submitted or abandoned on another thread. Keep the registry entry until
/// the loan is resolved; a failed bake must never reinsert a dead list's flip.
pub(crate) struct PendingListFlipLoan {
    id: Option<u64>,
    pub(crate) origin: (usize, u64),
    flip: Flip,
}

impl PendingListFlipLoan {
    pub(crate) fn index(&self) -> u32 {
        self.flip.index
    }

    pub(crate) fn handle(&self) -> u64 {
        self.flip.handle
    }

    pub(crate) fn key(&self) -> u64 {
        self.flip.key
    }

    fn restore(mut self) {
        let Some(id) = self.id.take() else { return };
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pos) = pending.iter().position(|p| p.id == id && p.loaned) else {
            return; // original list was abandoned while the bake held the loan
        };
        if pending[pos].flip.after == 0 {
            pending[pos].loaned = false;
        } else {
            // The original submitted during the bake. Transfer its exact
            // fence-qualified flip, rather than restoring an unsubmitted one.
            let entry = pending.swap_remove(pos);
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(entry.flip);
        }
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    }
}

impl Drop for PendingListFlipLoan {
    fn drop(&mut self) {
        if let Some(id) = self.id.take() {
            // Successful promotion or a stale slot consumes the old request.
            remove_pending_list_flip(id);
        }
    }
}

static NEXT_PENDING_FLIP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static PENDING_LIST_FLIPS: Mutex<Vec<PendingListFlip>> = Mutex::new(Vec::new());
static PENDING_LIST_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn take_pending_list_flip(id: u64) -> Option<Flip> {
    if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return None;
    }
    let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
    let pos = pending.iter().position(|p| p.id == id)?;
    let entry = pending.swap_remove(pos);
    PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    Some(entry.flip)
}

fn remove_pending_list_flip(id: u64) {
    let _ = take_pending_list_flip(id);
}

fn loan_pending_list_flips(heap: u64) -> Vec<PendingListFlipLoan> {
    if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
    pending.iter_mut().filter_map(|p| {
        if p.flip.heap != heap || p.loaned { return None; }
        p.loaned = true;
        Some(PendingListFlipLoan { id: Some(p.id), origin: p.origin, flip: p.flip })
    }).collect()
}

struct PendingFlipGuard(std::sync::atomic::AtomicU64);

impl PendingFlipGuard {
    fn submitted(&self, submission: u64) {
        let id = self.0.swap(0, std::sync::atomic::Ordering::AcqRel);
        if id == 0 { return; }
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pos) = pending.iter().position(|p| p.id == id) else { return };
        if submission == 0 {
            pending.swap_remove(pos);
        } else if pending[pos].loaned {
            // The bake will either consume this request or restore it with
            // the actual submission serial, never the old zero placeholder.
            pending[pos].flip.after = submission;
        } else {
            let mut entry = pending.swap_remove(pos);
            entry.flip.after = submission;
            FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(entry.flip);
        }
        PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    }
}

impl Drop for PendingFlipGuard {
    fn drop(&mut self) {
        let id = *self.0.get_mut();
        if id != 0 {
            remove_pending_list_flip(id);
        }
    }
}

// Serialize late worker completion with destruction of the exact heap.
// Failed jobs still enqueue a retry request for a live heap; the existing
// serial-qualified publication gate refuses their unproved texture.
fn enqueue_worker_flip(alive: &std::sync::atomic::AtomicBool, flip: Flip) {
    let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
    if alive.load(std::sync::atomic::Ordering::Acquire) {
        flips.push(flip);
    }
}

fn retire_flip_heap(heap: u64, alive: &std::sync::atomic::AtomicBool) {
    // Same lock order as submission and loan restoration. A pending
    // callback cannot promote an entry once this heap has retired.
    let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
    pending.retain(|p| p.flip.heap != heap);
    PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
    {
        let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        alive.store(false, std::sync::atomic::Ordering::Release);
        flips.retain(|f| f.heap != heap);
    }
    drop(pending);
    NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner())
        .retain(|&(id, _, _)| id != heap);
}

/// Makes the slots whose new texture's upload has run
/// ([`HostHeap::texture_slots_flip`]); on any thread. Not if the heap is at
/// something else: the next texture pass does.
pub(crate) fn flip_now() {
    let _ = super::with_view_heap(HostHeap::texture_slots_flip);
}

/// Since the start: slots made from their new view after its upload had run,
/// and those the title had written again by then.
pub(crate) static FLIPPED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The key of the record at `handle`, a view's descriptor slot; 0: none.
fn record_key(handle: u64) -> u64 {
    // SAFETY: the handle is a descriptor slot in title memory.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose last upload left a held level without tiles (the card had no
/// room, or no heap could be had), and when (`crate::host::moment`). A
/// texture pass makes their slots due again once the card has room
/// ([`HostHeap::texture_slots_waiting`]).
static WAITING: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// The last upload of the placed texture at `start` left a held level
/// without tiles. A texture picked by index is uploaded once and then
/// only when its memory is found changed, and its staging buffer goes
/// with the upload: without this the level stayed empty (the texture
/// blurred, or black if no level had tiles) for as long as the title left
/// its memory alone, where a texture refused for want of room is tried
/// again.
pub(crate) fn levels_waiting(start: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::host::moment());
}

/// Placed textures (by the start of their memory) filled while the runtime
/// was remapping with less than was mapped of them
/// (`crate::texture::fill_unlocked`), whose slots the next texture pass
/// makes due again; and how often in a row that was, which ends it: memory
/// that is shown and cannot be read would be uploaded again every frame.
static SHORT: Mutex<(std::collections::BTreeSet<u64>, std::collections::BTreeMap<u64, u32>)> =
    Mutex::new((std::collections::BTreeSet::new(), std::collections::BTreeMap::new()));

/// Fillings in a row of one texture that got less than was mapped, after
/// which its slots wait for the next notice of its memory.
const SHORT_IN_A_ROW: u32 = 8;

/// The placed texture at `start` was filled with less than was mapped.
pub(crate) fn read_short(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    let times = short.1.entry(start).or_insert(0);
    *times += 1;
    if *times <= SHORT_IN_A_ROW {
        short.0.insert(start);
    }
}

/// The placed texture at `start` was filled with all that was mapped.
pub(crate) fn read_all(start: u64) {
    let mut short = SHORT.lock().unwrap_or_else(|e| e.into_inner());
    if !short.1.is_empty() {
        short.1.remove(&start);
    }
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: std::collections::HashMap<u32, u64>,
    /// The level each slot's view starts at, and where what it is read from
    /// ends ([`Spans::shows`]).
    first: std::collections::HashMap<u32, (u32, u64)>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        if end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        // The spans the view cannot be there with.
        let clashing: Vec<u64> = match rule {
            Rule::Start => self
                .by_start
                .range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD))
                .map(|(at, _)| *at)
                .collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start.entry(start).or_insert_with(|| (end, Default::default())).1.insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture; the
    /// memory of that and the smaller levels ends at `end`.
    fn shows(&mut self, index: u32, first: u32, end: u64) {
        self.first.insert(index, (first, end));
    }

    /// Whether slot `index`'s view is read from memory at or past `start`.
    fn reaches(&self, index: u32, start: u64) -> bool {
        self.first.get(&index).is_none_or(|&(_, end)| end > start)
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start.get(&start)?.1.iter().filter_map(|slot| self.first.get(slot)).map(|&(first, _)| first).min()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// [`HEAD`] bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        self.by_start.range(start.saturating_add(HEAD)..end).next().map(|(at, _)| *at)
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start.get(&start).map(|span| span.1.iter().copied().collect()).unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        if end <= start {
            return Vec::new();
        }
        let before = if self.by_start.contains_key(&start) {
            None
        } else {
            self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start).map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(_, span)| span))
            .flat_map(|span| span.1.iter().copied())
            .filter(|&slot| self.reaches(slot, start))
            .collect()
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Physical-page writes retained specifically for one-shot decoration/ped
/// texture bakes when `VICTORY_PAGE_WRITES` bit 2 is off (the default): normal
/// frames stay free of queue flooding while every bake still sees freshly
/// DirectStorage-streamed texture bytes immediately instead of waiting on
/// `RECHECK_FRAMES`.
static BAKE_PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `VICTORY_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

// Hydra stage18 identifies a real problem in the old one-consumer,
// lossy remap queue. Use a bounded, independently implemented journal
// without changing descriptor ownership or the title's mapped bytes.
const REMAP_HISTORY_LIMIT: usize = 1 << 18;
static REMAP_HISTORY: Mutex<RemapHistory> = Mutex::new(RemapHistory::new());

fn remap_history_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HYDRA_REMAP_HISTORY").is_some_and(|v| v == "1"))
}

#[derive(Clone, Copy)]
struct RemapEvent {
    seq: u64,
    start: u64,
    end: u64,
}

struct RemapHistory {
    events: std::collections::VecDeque<RemapEvent>,
    latest: u64,
    observed: u64,
    lost_through: u64,
    exhausted: bool,
}

impl RemapHistory {
    const fn new() -> Self {
        Self { events: std::collections::VecDeque::new(), latest: 0,
            observed: 0, lost_through: 0, exhausted: false }
    }

    /// Returns how many entries were lost. Coalesce only the suffix no
    /// reader has observed; otherwise a reader could miss the extension.
    fn record(&mut self, mut start: u64, mut end: u64, limit: usize) -> u64 {
        if start >= end { return 0; }
        let Some(seq) = self.latest.checked_add(1) else {
            self.exhausted = true;
            return 1;
        };
        self.latest = seq;
        if limit == 0 {
            self.lost_through = seq;
            return 1;
        }
        // Mapping notifications from multiple producers can interleave.
        // Search only a short unpublished tail; do not sort the entire
        // journal while the runtime holds its own memory locks.
        let floor = self.events.len().saturating_sub(8);
        for i in (floor..self.events.len()).rev() {
            let prior = self.events[i];
            if prior.seq <= self.observed { break; }
            if prior.start <= end && start <= prior.end {
                start = start.min(prior.start);
                end = end.max(prior.end);
                self.events.remove(i);
            }
        }
        let mut lost = 0;
        while self.events.len() >= limit {
            let first = self.events.pop_front().expect("nonempty bounded remap journal");
            self.lost_through = self.lost_through.max(first.seq);
            lost += 1;
        }
        if self.events.try_reserve(1).is_err() {
            self.lost_through = seq;
            return lost + 1;
        }
        self.events.push_back(RemapEvent { seq, start, end });
        lost
    }

    fn pending(&self, cursor: u64) -> bool {
        self.exhausted || cursor != self.latest
    }

    /// None is an explicit full-rescan obligation, never "no changes".
    /// Capture a watermark under the producer lock; commit the reader's
    /// cursor only after its own placed texture slots are made due.
    fn snapshot(&mut self, cursor: u64) -> (u64, Option<Vec<(u64, u64)>>) {
        self.observed = self.latest;
        let end = self.latest;
        if self.exhausted || cursor < self.lost_through || cursor > end {
            return (end, None);
        }
        let first = self.events.partition_point(|event| event.seq <= cursor);
        let mut ranges = Vec::new();
        if ranges.try_reserve(self.events.len() - first).is_err() {
            return (end, None);
        }
        ranges.extend(self.events.iter().skip(first).map(|e| (e.start, e.end)));
        (end, Some(ranges))
    }
}

#[test]
fn cpu_b97_remap_journal_independent_readers_do_not_lose_extensions() {
    let mut history = RemapHistory::new();
    assert_eq!(history.record(10, 20, 4), 0);
    assert_eq!(history.record(0, 10, 4), 0);
    let (first, ranges) = history.snapshot(0);
    assert_eq!(ranges, Some(vec![(0, 20)]));
    assert_eq!(history.record(20, 30, 4), 0);
    assert!(history.pending(first));
    let (second, ranges) = history.snapshot(first);
    assert_eq!(ranges, Some(vec![(20, 30)]));
    assert!(!history.pending(second));
    assert_eq!(history.snapshot(0), (second, Some(vec![(0, 20), (20, 30)])));
    assert_eq!(history.snapshot(second), (second, Some(vec![])));
}

#[test]
fn cpu_b97_remap_journal_overflow_requires_laggard_rescan() {
    let mut history = RemapHistory::new();
    assert_eq!(history.record(1, 2, 2), 0);
    let (first, _) = history.snapshot(0);
    assert_eq!(history.record(4, 5, 2), 0);
    assert_eq!(history.record(7, 8, 2), 1);
    assert_eq!(history.snapshot(0), (3, None));
    assert_eq!(history.snapshot(first), (3, Some(vec![(4, 5), (7, 8)])));
    assert_eq!(history.record(12, 12, 2), 0);
    assert_eq!(history.latest, 3);
    history.latest = u64::MAX;
    assert_eq!(history.record(1, 2, 2), 1);
    assert!(history.pending(u64::MAX));
    assert_eq!(history.snapshot(u64::MAX), (u64::MAX, None));
}

#[test]
fn cpu_b97_interleaved_unpublished_ranges_compact_without_losing_coverage() {
    let mut history = RemapHistory::new();
    for n in 0..128 {
        assert_eq!(history.record(n*16, (n+1)*16, 2), 0);
        assert_eq!(history.record(8192+n*16, 8192+(n+1)*16, 2), 0);
    }
    let (seen, ranges) = history.snapshot(0);
    assert_eq!(seen, 256);
    assert_eq!(ranges, Some(vec![(0, 2048), (8192, 10240)]));
    assert_eq!(history.record(2048, 2064, 2), 1);
    assert_eq!(history.snapshot(seen).1, Some(vec![(2048, 2064)]));
    assert_eq!(history.snapshot(0).1, None);
}

fn remap_slots(placed: &Spans, ranges: Option<&[(u64, u64)]>) -> Vec<u32> {
    match ranges {
        Some(ranges) => ranges.iter().flat_map(|&(start,end)| placed.slots_in(start,end)).collect(),
        // A lost journal range could overlap any existing placed slot.
        // Requeue rather than assuming stale content is still valid.
        None => placed.by_slot.keys().copied().collect(),
    }
}

#[test]
fn cpu_b97_remap_overflow_rescan_covers_every_current_placed_slot() {
    let mut spans = Spans::default();
    spans.note(3, 0x1000, 0x2000, true);
    spans.note(8, 0x5000, 0x7000, true);
    assert_eq!(remap_slots(&spans, Some(&[(0x5000, 0x5100)])), vec![8]);
    let mut full = remap_slots(&spans, None);
    full.sort_unstable();
    assert_eq!(full, vec![3, 8]);
    spans.forget(3);
    assert_eq!(remap_slots(&spans, None), vec![8]);
}

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never, as before;
/// `VICTORY_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    if remap_history_on() {
        let mut history = REMAP_HISTORY.lock().unwrap_or_else(|e| e.into_inner());
        STALE[1].fetch_add(1, Relaxed);
        let lost = history.record(start, end, REMAP_HISTORY_LIMIT);
        STALE[2].fetch_add(lost, Relaxed);
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    // Pages are mapped one after the other.
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        // No pass runs (no shader that picks textures by index is bound):
        // the slots there are looked at when they are due, as before.
        STALE[2].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Ranges of memory, those that touch made one (DexNom/VIctory 921d8d3b:
/// several threads map and write, some 5,000 ranges a frame, the same
/// textures' over and over, and each was looked up).
fn join(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// Frames for which a record copied into a slot a draw read through a
/// table is left to such a draw ([`HostHeap::copied_tabled`]).
const COPIED_FRAMES: u32 = 8;

/// Frames a record copied into any other slot waits for one, before it is
/// taken for one shaders pick by index ([`HostHeap::copied_wait`]).
const COPIED_GRACE: u64 = 4;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table; of the latter, those a draw read again in the
/// frame of their first read ([`tabled_reread`]).
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// Whether a table read of a slot the queue holds leaves it out also when
/// the slot was read through a table before in the same frame
/// (`VICTORY_TABLED_REREAD=1`; off: once a frame, as before).
///
/// A slot leaves the queue at its first table read of a frame only. The
/// title rewrites tables' slots while it records (a table per draw), so a
/// slot written after that read waits in the queue `TABLED_GRACE` frames
/// for a draw, and the draws that read it in the same frame do not take it
/// out: the pass takes it 8 frames later and finds it uploaded by those
/// draws, or nothing to do (17,000-58,000 slots in 5 s of a cutscene,
/// coolfox-20261126-223059; analysis 6.6). On, such a read takes it out
/// (asked by the queue's marks: needs `VICTORY_QUEUE_MARKS` on), and the
/// draw's gate for records it told of already (`Listed::tabled`) lets a
/// slot the queue holds through. Off by default: what a shader that picks
/// such a slot by index sees then comes from the draw's making of it, not
/// the pass's 8 frames later (a candidate of the flicker at scene loads,
/// analysis 6.12).
pub(crate) fn tabled_reread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_REREAD").is_some_and(|v| v == "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    checked: (u64, u64, u64, u8, u64),
    /// Exact record generation of a fresh write after observed table use.
    /// Zero means no speculative demand. Remaps create a new write without it.
    prefetch_key: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PredictedTexture {
    pub(crate) index: u32,
    pub(crate) write: u64,
    pub(crate) key: u64,
}

// A table's slot was actually read, not merely included in a table.
// Only the immediately following few frames supply predictive evidence.
fn predicted_write_key(stamp: u32, now: u32, key: u64, seen: bool) -> u64 {
    let at = stamp & !TABLED_READ;
    if !seen && at != 0 && stamp & TABLED_READ != 0 && now.wrapping_sub(at) <= 2 {
        key
    } else {
        0
    }
}

/// Which title slots the queue of textures picked by index holds, readable
/// without its lock: for each slot the write number of its entry (0: none).
/// Changed only by the queue itself, under its lock; read without it by the
/// places that would change nothing if they took it: a slot's record noted
/// that takes out a slot the queue does not hold, or keeps one it holds
/// (`seen`); a table read or a stale view that takes out a slot it does not
/// hold. Whoever reads a mark while the queue changes it sees the slot as
/// it was just before or just after: as if it had taken the lock a moment
/// earlier or later, which it may always have done.
///
/// The recording threads, the heaps' records thread and the draws note
/// every slot record they make here: the line split by place (18ff932) says
/// how many of the lock's takings changed nothing, and how long everyone
/// waited for it (33-44 s of other threads in a run of 150 s before, against
/// 3.8-5.2 s of the pass: coolfox-20261126-232343, -233017).
/// `VICTORY_QUEUE_MARKS=0`: the lock is taken every time, as before.
#[derive(Default)]
pub(crate) struct QueueMarks(Box<[std::sync::atomic::AtomicU64]>);

impl QueueMarks {
    fn new(count: usize) -> Self {
        QueueMarks((0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect())
    }

    /// Under the queue's lock: slot `index` holds the entry of write
    /// `write` (0: none).
    fn set(&self, index: u32, write: u64) {
        if let Some(mark) = self.0.get(index as usize) {
            mark.store(write, std::sync::atomic::Ordering::Release);
        }
    }

    /// The write of slot `index`'s entry (0: none); `None`: not known here
    /// (past the marks), the queue knows.
    fn get(&self, index: u32) -> Option<u64> {
        Some(self.0.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire))
    }
}

/// Whether the queue's marks ([`QueueMarks`]) spare its lock
/// (`VICTORY_QUEUE_MARKS=0`: not).
fn queue_marks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_MARKS").is_none_or(|v| v != "0"))
}

/// The queue's lock was not taken at place `site` (`super::queue_site`), as
/// nothing would have changed: counted in `super::QUEUE_LOCK`, by the
/// thread in batches (these happen hundreds of thousands of times in five
/// seconds, on many threads at once).
fn not_taken(site: usize) {
    use super::queue_site::COUNT;
    const BATCH: u32 = 64;
    thread_local! {
        static NOT_TAKEN: std::cell::Cell<[u32; COUNT]> = const { std::cell::Cell::new([0; COUNT]) };
    }
    NOT_TAKEN.with(|n| {
        let mut counts = n.get();
        counts[site] += 1;
        if counts[site] >= BATCH {
            super::QUEUE_LOCK[3][site].fetch_add(u64::from(counts[site]), std::sync::atomic::Ordering::Relaxed);
            counts[site] = 0;
        }
        n.set(counts);
    });
}

/// Whether a slot's record of a texture object the host renders to or writes
/// (a target, depth or unordered access texture: not `resource::title_fills`)
/// is queued for the pass over textures picked by index, as any texture
/// (`VICTORY_QUEUE_HOST_TEXTURES=0`: it is not; the slot leaves the queue as
/// a buffer view's would).
///
/// The pass takes such a slot and finds nothing to bring up to date: it
/// neither makes nor uploads anything for it, and takes it out
/// (`draw.rs` `heap_textures`, the first of its "nothing to bring up to
/// date"). The title writes such views into its tables' slots every frame,
/// so they are queued again and again, take the queue's lock, and stand
/// among the slots due (58,978 of 90,699 slots the pass took in 5 s of a
/// cutscene found nothing to do, coolfox-20261126-233017 18:02:23; the line
/// of 18ff932 says how many of those were such views). Off by default: the
/// slots due are fewer, so a pass reaches others sooner, the catch-up budget
/// (`VICTORY_TEXTURE_CATCHUP`, by the count due) starts less often, and a
/// bake's pass is asked less often (the queue's write count).
pub(crate) fn queue_host_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_HOST_TEXTURES").is_none_or(|v| v != "0"))
}

/// Records of textures the host writes left out of the queue
/// ([`queue_host_textures`]) since the start, counted by each thread in
/// batches.
pub(crate) static HOST_TEXTURES_LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn host_texture_left_out() {
    const BATCH: u32 = 64;
    thread_local! {
        static N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    N.with(|n| {
        let now = n.get() + 1;
        if now >= BATCH {
            HOST_TEXTURES_LEFT_OUT.fetch_add(u64::from(now), std::sync::atomic::Ordering::Relaxed);
            n.set(0);
        } else {
            n.set(now);
        }
    });
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    slots: std::collections::BTreeMap<u32, Waiting>,
    writes: u64,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: std::collections::BTreeMap<u32, u64>,
    /// What `slots` holds, for reading without the lock (the host heap
    /// keeps the same; none in tests made without a heap).
    marks: std::sync::Arc<QueueMarks>,
}

impl TextureQueue {
    /// An empty queue whose marks are `marks`.
    fn with_marks(marks: std::sync::Arc<QueueMarks>) -> Self {
        TextureQueue { marks, ..Default::default() }
    }

    /// Slot `index` holds `waiting` now.
    fn put(&mut self, index: u32, waiting: Waiting) {
        self.marks.set(index, waiting.write);
        self.slots.insert(index, waiting);
    }

    /// Slot `index` leaves the queue; whether it was there.
    fn take_out(&mut self, index: u32) -> bool {
        let was = self.slots.remove(&index).is_some();
        if was {
            self.marks.set(index, 0);
        }
        was
    }

    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        self.written_with_prediction(index, frame, due, seen, 0);
    }

    fn written_with_prediction(&mut self, index: u32, frame: u64, due: u64, seen: bool, prefetch_key: u64) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        self.writes += 1;
        let write = self.writes;
        self.put(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0), prefetch_key });
    }

    fn remove(&mut self, index: u32) {
        self.take_out(index);
    }

    /// One imminent, actually observed table-demand candidate. Never
    /// promote held/backed-off/recheck/partial entries, nor compete with
    /// any due slot (even one beyond the pass's count limit).
    fn predicted(&self, frame: u64) -> Option<PredictedTexture> {
        // Don't scan a large future-due backlog just to find a speculative
        // candidate. The original pass's count/time limits take precedence.
        if self.slots.len() > 4096 {
            return None;
        }
        let mut best = None;
        for (&index, w) in &self.slots {
            if w.due <= frame {
                return None;
            }
            if w.prefetch_key == 0 || w.due.saturating_sub(frame) > 2
                || w.due != w.written.saturating_add(TABLED_GRACE)
                || w.looks != 0 || w.mapped != 0 || w.checked.2 != 0
                || self.held.get(&index) == Some(&w.write)
            {
                continue;
            }
            let rank = (w.due, std::cmp::Reverse(w.write));
            if best.as_ref().is_none_or(|(old, _)| rank < *old) {
                best = Some((rank, PredictedTexture { index, write: w.write, key: w.prefetch_key }));
            }
        }
        best.map(|(_, candidate)| candidate)
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - first the ones looked at before (their memory was not mapped, or
    ///   only part of it): the look is a query, and memory that has
    ///   arrived since is what the title streamed in last;
    /// - then the others, the newest write first and the oldest next, in
    ///   turns: slot order served the low slots of a backlog of
    ///   25,000-40,000 while the textures of the shot on screen waited
    ///   (run 52: 98% of the drawn pixels had no colour texture in the
    ///   first 3D frames).
    #[cfg(test)]
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        let (due, _) = self.due_and_census(frame);
        due.order(max)
    }

    /// [`TextureQueue::due`]'s slots, not in order yet, and
    /// [`TextureQueue::census`], in one look at every slot: what the queue's
    /// lock is held for. The order is made after it is let go
    /// ([`Due::order`]). Ordered under the lock, the queue of some 40,000
    /// slots in the first gameplay area kept it 1-5 ms a pass, and the
    /// title's recording threads, whose every descriptor copy notes its slot
    /// here, waited that long behind it (run timeline, 2026-11-26).
    fn due_and_census(&self, frame: u64) -> (Due, [u64; 6]) {
        let mut due = Due::default();
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0, 0];
        for (&index, w) in &self.slots {
            let again = w.checked.2 != 0;
            if w.mapped > 0 {
                c[3] += 1;
            } else if again {
                c[5] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                if !again {
                    c[4] = c[4].max(frame.saturating_sub(w.written));
                }
                if w.looks > 0 || w.mapped > 0 {
                    // (Only these can wait for a look again: `recheck`
                    // leaves a look, `partly` some bytes mapped.)
                    due.again.push((w.written, index, w.write, Some(w.checked).filter(|c| c.2 != 0)));
                } else {
                    due.fresh.push((w.written, index, w.write));
                }
            }
        }
        (due, c)
    }
}

/// What [`TextureQueue::recheck`] noted of a slot uploaded whole: where its
/// memory is (address, bytes), its fingerprint, the looks that found it
/// unchanged, the frame of the upload.
pub(crate) type Checked = (u64, u64, u64, u8, u64);

/// What the pass over textures picked by index found of a slot it took, as
/// told to the queue ([`HostHeap::texture_slots_told`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Told {
    /// Up to date ([`HostHeap::texture_slot_done`]): due again from frame
    /// `.0` with `.1` bytes of its memory there, or not until written.
    Done(Option<(u64, u64)>),
    /// Uploaded whole, looked at again ([`HostHeap::texture_slot_recheck`]):
    /// from frame, memory (address, bytes), fingerprint, looks, upload frame.
    Recheck(u64, (u64, u64), u64, u8, u64),
    /// Nothing to upload now ([`HostHeap::texture_slot_later`]): frame, most.
    Later(u64, u64),
    /// No room on the card ([`HostHeap::texture_slot_held`]): until frame.
    Held(u64),
}

/// The slots due, taken from the queue ([`TextureQueue::due_and_census`]):
/// (frame written, slot, write number) of those looked at before, with what
/// [`TextureQueue::checked`] says of them, and of the others.
#[derive(Default)]
struct Due {
    again: Vec<(u64, u32, u64, Option<Checked>)>,
    fresh: Vec<(u64, u32, u64)>,
}

impl Due {
    /// Up to `max` of them, in the order [`TextureQueue::due`] serves them.
    #[cfg(test)]
    fn order(self, max: usize) -> Vec<(u32, u64)> {
        self.ordered(max).0
    }

    /// [`Due::order`], and beside it what [`TextureQueue::checked`] said of
    /// each when they were taken.
    fn ordered(self, max: usize) -> (Vec<(u32, u64)>, Vec<Option<Checked>>) {
        let Due { mut again, mut fresh } = self;
        // By the number of the write, counted over the run.
        again.sort_unstable_by(|a, b| b.2.cmp(&a.2));
        fresh.sort_unstable_by(|a, b| b.2.cmp(&a.2));
        let mut order: Vec<(u32, u64)> = again.iter().map(|&(_, index, write, _)| (index, write)).collect();
        let mut known: Vec<Option<Checked>> = again.iter().map(|a| a.3).collect();
        let (mut new, mut old) = (0, fresh.len());
        while new < old && order.len() < max {
            order.push((fresh[new].1, fresh[new].2));
            new += 1;
            if new < old && order.len() < max {
                old -= 1;
                order.push((fresh[old].1, fresh[old].2));
            }
        }
        order.truncate(max);
        known.resize(order.len(), None);
        (order, known)
    }

    /// Prefer textures that still need their first/full upload to periodic
    /// verification of already-uploaded textures. No new demand is invented:
    /// every candidate was due, with its exact queue write and checked data.
    /// Give maintenance a rotating one-in-eight opportunity even when a
    /// tight pass can only start its first candidate. The original order
    /// within the demand class (including fresh newest/oldest turns) stays.
    fn prioritized(self, frame: u64, max: usize) -> (Vec<(u32, u64)>, Vec<Option<Checked>>) {
        let Due { again, fresh } = self;
        let (maintenance, demand): (Vec<_>, Vec<_>) = again.into_iter()
            .partition(|entry| entry.3.is_some());
        if maintenance.is_empty() || (demand.is_empty() && fresh.is_empty()) {
            return Due { again: if maintenance.is_empty() { demand } else { maintenance }, fresh }.ordered(max);
        }
        let (wanted, wanted_known) = Due { again: demand, fresh }.ordered(max);
        // Oldest verification first; don't let a steady stream of new
        // uploads continually replace the same few maintenance candidates.
        let mut maintenance = maintenance;
        maintenance.sort_unstable_by_key(|entry| entry.2);
        let mut wanted = wanted.into_iter().zip(wanted_known);
        let mut checks = maintenance.into_iter().map(|(_, index, write, checked)| ((index, write), checked));
        let mut order = Vec::with_capacity(max.min(wanted.len() + checks.len()));
        let mut known = Vec::with_capacity(order.capacity());
        while order.len() < max {
            let check_first = (frame.wrapping_add(order.len() as u64) & 7) == 7;
            let next = if check_first {
                checks.next().or_else(|| wanted.next())
            } else {
                wanted.next().or_else(|| checks.next())
            };
            let Some((slot, checked)) = next else { break };
            order.push(slot);
            known.push(checked);
        }
        (order, known)
    }
}

impl TextureQueue {
    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        self.slots.get_mut(&index).filter(|w| w.write == write)
    }

    /// Slot `index` is up to date: out of the queue until written again.
    fn done(&mut self, index: u32, write: u64) {
        if self.same(index, write).is_some() {
            self.take_out(index);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
        }
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    fn hold(&mut self, index: u32, write: u64, due: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = w.due.max(due);
            self.held.insert(index, write);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        let mut back = 0;
        for (index, write) in held {
            if let Some(w) = self.same(index, write) {
                w.due = w.due.min(frame);
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 0, mapped.max(1));
        }
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped) = (due, 1, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
        }
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.slots.get(&index).map(|w| w.checked).filter(|c| c.2 != 0)
    }

    fn checked_for_write(&self, index: u32, write: u64) -> Option<Option<Checked>> {
        self.slots.get(&index).filter(|w| w.write == write)
            .map(|w| Some(w.checked).filter(|c| c.2 != 0))
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        self.writes += 1;
        let write = self.writes;
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        self.put(index, Waiting { due, written: frame, write, looks: 0, mapped: 0, checked: (0, 0, 0, 0, 0), prefetch_key: 0 });
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// For the frame line (made with the slots due, by
    /// [`TextureQueue::due_and_census`]): slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; the frames the oldest due one not uploaded yet has waited
    /// since its write; and the slots uploaded whole that wait for a look
    /// again ([`TextureQueue::recheck`]). (Those were counted as waiting
    /// for their memory, and their writes as the oldest: 19,023 of a
    /// cutscene's 19,277 "waiting for their memory" were such slots,
    /// coolfox-20261126-223059 17:02:04, where 1,700 looks in all had found
    /// memory not there.)
    #[cfg(test)]
    fn census(&self, frame: u64) -> [u64; 6] {
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0, 0];
        for w in self.slots.values() {
            let again = w.checked.2 != 0;
            if w.mapped > 0 {
                c[3] += 1;
            } else if again {
                c[5] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                if !again {
                    c[4] = c[4].max(frame.saturating_sub(w.written));
                }
            }
        }
        c
    }

    /// The pass serves slot `index` (as handed out with `write`) in
    /// `frame`: if it was not served before (not uploaded in part, not
    /// waiting for a look again), counted in [`SERVED`]: at its first look,
    /// by the frames it was due and not taken; after looks that found its
    /// memory not there, by the frames since its write.
    fn note_served(&self, index: u32, write: u64, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(w) = self.slots.get(&index).filter(|w| w.write == write) else {
            return;
        };
        if w.mapped > 0 || w.checked.2 != 0 {
            return;
        }
        let (which, frames) = if w.looks == 0 {
            (0, frame.saturating_sub(w.due.max(w.written)))
        } else {
            (3, frame.saturating_sub(w.written))
        };
        SERVED[which].fetch_add(1, Relaxed);
        SERVED[which + 1].fetch_add(frames, Relaxed);
        SERVED[which + 2].fetch_max(frames, Relaxed);
    }
}

#[cfg(test)]
#[test]
fn cpu_cross_consumer_flip_retry_has_new_generation() {
    let mut queue = TextureQueue::default();
    queue.written(7, 10, 10, false);
    let old = queue.due(10, 1)[0].1;
    queue.done(7, old);
    queue.written(7, 11, 12, false);
    assert!(queue.due(11, 1).is_empty());
    let new = queue.due(12, 1)[0].1;
    assert_ne!(old, new);
    queue.done(7, old);
    assert_eq!(queue.due(12, 1), vec![(7, new)]);
    queue.done(7, new);
    assert!(queue.due(12, 1).is_empty());
}

/// Slots of textures picked by index the pass served for the first time,
/// since the last 5-second line: at their first look, with the frames they
/// had been due before the pass took them (in all, and the most); after
/// looks that found their memory not there, with the frames since their
/// write (in all, and the most). ([`TextureQueue::note_served`].)
pub(crate) static SERVED: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::is_live_texture(*r as crate::object::This),
        _ => false,
    }
}

/// FirstElement is a 64-bit dword index. Only NumElements can be shortened.
#[derive(Clone, Copy)]
struct RawRange {
    first: u64,
    elements: u32,
}

/// Why a request lost part of its range, for the counters below.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    /// The start is at a position with no complete dword left.
    Past,
    /// The buffer width or the 32-bit element count shortened the view.
    Length,
    /// The title named less than a dword: one element, as before this guard.
    Short,
    /// The start is not on the 16 bytes a raw view needs.
    Unaligned,
}

fn raw_range(size: u64, offset: u64, len: u64) -> (Option<RawRange>, Option<Cut>) {
    let words = size / 4;
    if !offset.is_multiple_of(16) {
        return (None, Some(Cut::Unaligned));
    }
    let asked = offset / 4;
    if asked >= words {
        return (None, Some(Cut::Past));
    }
    let avail = words - asked;
    // A length under a dword made one element before this guard. The floor is
    // kept because nothing was gathered about why the title would ask for less
    // than a dword; the buffer's end still caps it.
    let want = (len / 4).max(1);
    let elements = want.min(avail).min(u64::from(u32::MAX));
    let cut = if elements < want {
        Some(Cut::Length)
    } else if len < 4 {
        Some(Cut::Short)
    } else {
        None
    };
    (
        Some(RawRange {
            first: asked,
            elements: elements as u32,
        }),
        cut,
    )
}

// Since launch, in Cut order: past the end, shortened, sub-dword, unaligned.
static RAW_SRV_CUTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static RAW_UAV_CUTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn raw_view_counts() -> [[u64; 4]; 2] {
    [&RAW_SRV_CUTS, &RAW_UAV_CUTS].map(|cuts| cuts.each_ref().map(|n| n.load(Ordering::Relaxed)))
}

fn raw_view_range(
    buffer: &ID3D12Resource,
    offset: u64,
    len: u64,
    counts: &[AtomicU64; 4],
) -> Option<RawRange> {
    if !raw_view_clamp() {
        return Some(RawRange {
            first: offset / 4,
            elements: (len / 4).clamp(1, u64::from(u32::MAX)) as u32,
        });
    }
    // SAFETY: buffer is a live resource.
    let size = unsafe { buffer.GetDesc() }.Width;
    let (range, cut) = raw_range(size, offset, len);
    if let Some(cut) = cut {
        counts[cut as usize].fetch_add(1, Ordering::Relaxed);
    }
    range
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element and typed integer format bits of a buffer view, decoded
/// in a single pass over the view descriptor; `(None, 0)` if not a buffer view.
fn view_stride_and_kind(view: &View) -> (Option<u32>, u32) {
    use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let Some((stride, raw, format)) = view_elements(view) else {
        return (None, 0);
    };
    let bytes = if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    };
    let kind = if stride == 0 && !raw {
        match format {
            3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
            4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
            _ => 0,
        }
    } else {
        0
    };
    (Some(bytes), kind)
}

/// Packed [`victory_shader::emit::SLOT_STRIDES`] word for `view`.
fn view_stride_word(view: &View) -> u32 {
    let (stride, kind) = view_stride_and_kind(view);
    stride.unwrap_or(0) | kind
}

#[cfg(test)]
fn view_stride(view: &View) -> Option<u32> {
    view_stride_and_kind(view).0
}

#[cfg(test)]
fn view_kind(view: &View) -> u32 {
    view_stride_and_kind(view).1
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        }
    })
}

/// Whether a buffer view that begins `offset` bytes into its host copy begins
/// where no host view can: raw views begin on 16 bytes, others on a multiple
/// of their elements (`stride` of a structured one, which is made raw where it
/// can be, `element` of a typed one). The console's begin on any dword, and
/// the title puts parameter blocks at ring positions: a raw view of 128 bytes
/// at 8 (the colour table bakes'), structured ones of elements that are no
/// divisor of their place (the culling's 456-byte constants). Such a view gets
/// a copy of its own bytes ([`crate::shadow::exact`]). (A typed view of
/// 12-byte elements at a multiple of 16 that is none of 12 is one of them: it
/// was passed over, and stayed null.)
fn off_elements(offset: u64, stride: u32, raw: bool, element: u64) -> bool {
    if raw {
        !offset.is_multiple_of(16)
    } else if stride > 0 {
        !offset.is_multiple_of(16) && !offset.is_multiple_of(u64::from(stride))
    } else {
        element > 0 && !offset.is_multiple_of(element)
    }
}

/// Whether `view` has a raw twin when its host slot is made ([`raw_twins`]):
/// a buffer view or a constant buffer's.
fn twinned(view: &View) -> bool {
    matches!(view, View::Constant(..)) || view_elements(view).is_some()
}

/// Whether views off their copy's elements get a copy of their own bytes. On by
/// default; `VICTORY_VIEW_BYTES=0` leaves them null, as before.
fn view_bytes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_BYTES").is_none_or(|v| v != "0"))
}

/// The copy the buffer view of `[start, start + len)` is made on: `shadow`, the one
/// its buffer has, or one of the view's own bytes ([`off_elements`]).
fn view_home(
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    start: u64,
    len: u64,
    (stride, raw, format): (u32, bool, u32),
) -> std::sync::Arc<crate::shadow::Shadow> {
    let Some(offset) = shadow.offset_in(start).map(|_| shadow.offset(start)) else {
        return shadow;
    };
    if !view_bytes() || shadow.ordered_section() {
        return shadow;
    }
    let element = crate::resource::element(format).map_or(0, |(bytes, _)| bytes);
    if !off_elements(offset, stride, raw, element) {
        return shadow;
    }
    crate::shadow::exact(start, len).unwrap_or(shadow)
}

/// For device-removed reports: what the slots of the title's view heap that
/// the words of user data may name hold now ([`crate::host::indirects`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_slots(words: &[u32]) -> Vec<(usize, u32, String)> {
    super::with_view_heap(|host| {
        crate::host::indirects::slots(words, host.count, 6)
            .into_iter()
            .take(24)
            .map(|(word, slot)| (word, slot, host.describe_slot(slot).unwrap_or_default()))
            .collect()
    })
    .unwrap_or_default()
}

/// For `crate::book`: the bytes of up to `n` descriptors of the view heap from
/// slot `at` on (from the first twin on, where `at` lies before it and past
/// the others), as the card's heap has them: the first slot, the bytes, and
/// the slot behind the last one worth reading.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_bytes(at: u32, n: u32) -> Option<(u32, Vec<u8>, u32)> {
    super::with_view_heap(|host| {
        let own = host.count + host.dynamic;
        let end = if host.raw == 0 { own } else { host.raw + own };
        let at = if at >= own && at < host.raw { host.raw } else { at };
        let stop = if at < own { own } else { end };
        let n = n.min(stop.saturating_sub(at));
        if n == 0 || host.step != 32 {
            return None;
        }
        let mut bytes = vec![0u8; n as usize * 32];
        crate::host::read_into(host.cpu(at).ptr as *const u8, &mut bytes).then_some((at, bytes, end))
    })?
}

/// For `crate::book`: what our books say of a slot of the view heap.
#[cfg(feature = "diagnostics")]
pub(crate) fn slot_story(slot: u32) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::core::Interface;
    super::with_view_heap(|host| {
        let (index, twin) = if host.raw != 0 && slot >= host.raw { (slot - host.raw, true) } else { (slot, false) };
        let mut text = if index < host.count {
            format!("title slot {index}, made from {}", host.describe_slot(index).unwrap_or_default())
        } else {
            let taken = host.next.lock().unwrap_or_else(|e| e.into_inner()).1.get((index - host.count) as usize).copied();
            format!("dynamic slot {} (taken {taken:?})", index - host.count)
        };
        if twin {
            let made = host.twins.get(index as usize).map(|t| t.load(Relaxed));
            text.push_str(&format!(", its raw twin (made {made:?})"));
        }
        if let Some(at) = host.written.get(slot as usize) {
            text.push_str(&format!(", written last at {:.1} s", f64::from(at.load(Relaxed)) / 1e3));
        }
        let before = BEFORE.lock().unwrap_or_else(|e| e.into_inner()).get(&index).copied();
        if let Some((was, at, (started, finished), by)) = before {
            let what = match view_at(was as u32, (was >> 32) as u32) {
                _ if was == 0 => "nothing (or the neutral texture)".into(),
                None => "a view that is gone".into(),
                Some(view) => format!("{view:?}").chars().take(160).collect::<String>(),
            };
            text.push_str(&format!(
                ", changed ({by}) at {:.3} s with submissions {started} begun and {finished} finished, showed before: {what}",
                at as f64 / 1e3
            ));
        }
        let kept = host.kept_in(index);
        match kept {
            None => text.push_str(", holds nothing"),
            Some(resource) => {
                // SAFETY: a resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let gpu = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    // SAFETY: as above.
                    unsafe { resource.GetGPUVirtualAddress() }
                } else {
                    0
                };
                text.push_str(&format!(
                    ", holds {:#x}: dimension {} {}x{}x{} levels {} f{} at {gpu:#x}, {} references",
                    resource.as_raw() as usize,
                    d.Dimension.0,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.MipLevels,
                    d.Format.0,
                    crate::host::references(&resource)
                ));
            }
        }
        text
    })
    .unwrap_or_default()
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Where the raw twins of the title's slots start in a heap that has them
/// ([`raw_twins`]): past every slot a title's heap and the dynamic ones take.
const RAW_TWINS: u32 = 1 << 21;

/// Whether view heaps keep a raw twin of every buffer view of the title's
/// slots, which shaders read that pick buffers by an index they compute
/// (`victory_shader::emit::raw_views` says why; `VICTORY_RAW_VIEWS=0`: they
/// read the title's slots themselves, as before). Needs a host that takes
/// heaps of 2^22 views.
fn raw_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RAW_VIEWS").is_none_or(|v| v != "0"))
}

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let twins = raw_twins() && fits(2 * RAW_TWINS);
        if twins {
            victory_shader::emit::set_raw_views(RAW_TWINS);
        }
        // (The twins lie past the null slot.)
        let views = if twins {
            RAW_TWINS
        } else if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            raw_twins = twins,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// [`DYNAMIC`] for a heap of `count` title slots whose null slot is `null`
/// (0: none): up to four times as many where the host heap has the room (a
/// host that takes more than [`PORTABLE_VIEWS`]; `VICTORY_DYNAMIC_SLOTS`
/// sets the most). 2^18 ran out in the title's bigger places (session
/// play-1125-0127: 27,000 to 35,000 tables a frame, up to 3,285 of them
/// refused, with 2,639 indirect draws and dispatches).
fn dynamic_slots(count: u32, null: u32) -> u32 {
    static MOST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_DYNAMIC_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DYNAMIC << 2)
    });
    if null < PORTABLE_VIEWS {
        return DYNAMIC;
    }
    null.saturating_sub(count).min(most).max(DYNAMIC)
}

impl Drop for HostHeap {
    fn drop(&mut self) {
        retire_flip_heap(self.id, &self.flip_alive);
        let mut ranges = self.upload_ranges.get_mut()
            .map(|ranges| std::mem::take(ranges.get_mut().unwrap_or_else(|e| e.into_inner())))
            .unwrap_or_default();
        let mut owners = Vec::new();
        for (index, slot) in self.kept.iter_mut().enumerate() {
            let slot = std::mem::take(slot.get_mut().unwrap_or_else(|e| e.into_inner()));
            let upload = ranges.remove(&(index as u32));
            if slot.resource.is_some() || slot.texture.is_some() || upload.is_some() {
                let owner = std::sync::Arc::new(SharedSlotOwner {
                    _resource: slot.resource, _texture: slot.texture, _upload: upload,
                });
                // A heap wrapper can disappear before its recorded list
                // executes. The list holds the COM heap and this ledger.
                self.shared_uses.displace(owner.clone());
                owners.push(owner);
            }
        }
        if !owners.is_empty() || !ranges.is_empty() {
            crate::host::retire((owners, ranges));
        }
    }
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let raw = if sampler { 0 } else { victory_shader::emit::raw_views() };
        let bank = (!sampler).then(victory_shader::emit::static_bound_bank_start).flatten();
        let limit = bank.unwrap_or(null);
        let extra = if sampler { 0 } else { dynamic_slots(count, limit) };
        let (heap, count, size) = if null == 0 {
            let total = count.checked_add(extra)?;
            match make(total) {
                Ok(heap) => (heap, count, total),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = if raw == 0 { null.checked_add(1)? } else { raw.checked_mul(2)? };
            let fitted = if count.checked_add(extra).is_some_and(|end| end <= limit) {
                count
            } else {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                tracing::warn!(count, "host view heap capped at {size}; views past it read a null slot");
                limit.checked_sub(extra)?
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * 4;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        let marks = std::sync::Arc::new(QueueMarks::new(if sampler { 0 } else { count as usize }));
        let mut h = HostHeap {
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            flip_alive: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
            buffer_sweep: Mutex::default(),
            buffer_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            buffer_bindings: Default::default(),
            heap,
            cpu,
            step,
            count,
            dynamic: extra,
            sampler,
            null_initialized: false,
            raw,
            twins: (0..if raw == 0 { 0 } else { count + extra }).map(|_| std::sync::atomic::AtomicBool::new(false)).collect(),
            #[cfg(feature = "diagnostics")]
            written: (0..if sampler || !crate::book::on() { 0 } else { size })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            made: Made::new(count as usize),
            quick: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            copied: Mutex::new(Vec::new()),
            waiting: Mutex::default(),
            away: Mutex::default(),
            kept: (0..count + extra).map(|_| Mutex::new(SlotOwner::default())).collect(),
            shared_uses: Default::default(),
            private_versions: Default::default(),
            blocked_static: Default::default(),
            upload_ranges: Default::default(),
            native_constant_slots: Default::default(),
            card_constant_slots: Default::default(),
            next: Mutex::new((0, vec![false; extra as usize])),
            free: std::sync::atomic::AtomicU32::new(extra),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides,
            buffers: Slots::new(count as usize),
            changed: Slots::new(count as usize),
            textures: Mutex::new(TextureQueue::with_marks(marks.clone())),
            marks,
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
            spanned: Slots::new((count + extra) as usize),
            remap_seen: Mutex::new(if remap_history_on() {
                REMAP_HISTORY.lock().unwrap_or_else(|e| e.into_inner()).latest
            } else { 0 }),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        } else {
            h.null_initialized = bank.is_none_or(|start| h.fill_guard_nulls(start));
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        Some(h)
    }

    /// All slots are outside allocatable primary and twin extents.
    /// These are native null views, not allocations of texture payload.
    fn fill_guard_nulls(&self, start: u32) -> bool {
        use victory_shader::emit::{GUARD_NULL_COUNT, guard_null_spec};
        let Some(host) = host() else { return false; };
        if self.sampler || self.count.checked_add(self.dynamic).is_none_or(|end| end > start)
            || start.checked_add(GUARD_NULL_COUNT) != Some(victory_shader::emit::view_heap_limit()) {
            return false;
        }
        for i in 0..GUARD_NULL_COUNT {
            let Some(desc) = guard_null_spec(i).and_then(guard_native_null) else { return false; };
            let at = self.cpu(start + i);
            // SAFETY: the immutable bank is inside this live view heap;
            // explicit descriptions construct native null descriptors.
            unsafe {
                match desc {
                    GuardNativeNull::Srv(d) => host.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&d), at),
                    GuardNativeNull::Uav(d) => host.device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&d), at),
                    GuardNativeNull::Cbv(d) => host.device.CreateConstantBufferView(Some(&d), at),
                }
            }
        }
        true
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            // (The twins are null buffer views.)
            let ends = if self.raw == 0 { [total, total] } else { [self.raw.min(total), total] };
            let mut done = 0;
            for (twin, end) in ends.into_iter().enumerate() {
                if done == end {
                    continue;
                }
                if self.sampler {
                    null_sampler(start);
                } else if twin == 1 {
                    null_buffer_view(start);
                } else {
                    null_view(start);
                }
                let mut filled = 1;
                while filled < BLOCK {
                    let n = filled.min(BLOCK - filled);
                    host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                    filled += n;
                }
                while done < end {
                    let n = BLOCK.min(end - done);
                    host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                    done += n;
                }
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.at(index));
        self.put(index);
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

/// The queue of textures picked by index, locked by place `site`
/// (`super::queue_site`): for the places that hold it for many slots at a
/// time, how long it was held is counted when it is let go.
struct QueueGuard<'a> {
    queue: std::sync::MutexGuard<'a, TextureQueue>,
    held: Option<(usize, std::time::Instant)>,
}

impl std::ops::Deref for QueueGuard<'_> {
    type Target = TextureQueue;
    fn deref(&self) -> &TextureQueue {
        &self.queue
    }
}

impl std::ops::DerefMut for QueueGuard<'_> {
    fn deref_mut(&mut self) -> &mut TextureQueue {
        &mut self.queue
    }
}

impl Drop for QueueGuard<'_> {
    fn drop(&mut self) {
        if let Some((site, since)) = self.held {
            super::QUEUE_LOCK[2][site].fetch_add(since.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl HostHeap {
    /// The queue of textures picked by index, locked by place `site`
    /// (`super::queue_site`); the lock taken, a wait for it, and how long
    /// the places that hold it for many slots held it are counted
    /// (`super::LOCK_WAITS`, `super::QUEUE_LOCK`).
    fn queue(&self, site: usize) -> QueueGuard<'_> {
        use super::queue_site::{DUE, MADE_DUE, STALE};
        use std::sync::atomic::Ordering::Relaxed;
        let queue = match self.textures.try_lock() {
            Ok(queue) => queue,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                let started = std::time::Instant::now();
                let queue = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                super::QUEUE_LOCK[1][site].fetch_add(super::waited(0, started), Relaxed);
                queue
            }
        };
        super::QUEUE_LOCK[0][site].fetch_add(1, Relaxed);
        let held = matches!(site, DUE | MADE_DUE | STALE).then(|| (site, std::time::Instant::now()));
        QueueGuard { queue, held }
    }

    /// Whether the queue holds title slot `index`, by its marks
    /// ([`QueueMarks`]), without its lock; `None`: ask the queue (the marks
    /// are not used, or do not reach the slot).
    fn queued(&self, index: u32) -> Option<bool> {
        if !queue_marks() {
            return None;
        }
        self.marks.get(index).map(|write| write != 0)
    }

    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n = n as usize;
        // Search from `next` on, then from the start (extending past cursor by
        // n - 1 so contiguous runs crossing the cursor are not missed).
        let cursor = *next as usize;
        let end = self.dynamic as usize;
        let second_end = cursor.saturating_add(n.saturating_sub(1)).min(end);
        let starts = (cursor..end).chain(0..second_end);
        let mut run = 0;
        let mut found = None;
        let mut last = usize::MAX;
        for at in starts.take(if enough { usize::MAX } else { 0 }) {
            // A run cannot wrap past the end.
            if at != last.wrapping_add(1) {
                run = 0;
            }
            last = at;
            run = if taken[at] { 0 } else { run + 1 };
            if run == n {
                found = Some(at + 1 - n);
                break;
            }
        }
        let Some(first) = found else {
            if enough {
                self.too_long.fetch_min(n as u32, std::sync::atomic::Ordering::Relaxed);
            }
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, "no free dynamic descriptor slots: a table is not made"));
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        taken[first..first + n].fill(true);
        self.free.fetch_sub(n as u32, std::sync::atomic::Ordering::Relaxed);
        *next = ((first + n) % end) as u32;
        Some(self.count + first as u32)
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The permanent null slot and (if present) its raw twin are outside
    /// every allocatable slot. The shader's bound count cannot use the
    /// larger guest wrapper count after a hardware cap.
    pub(crate) fn static_bound_count(&self) -> Option<u32> {
        let null = victory_shader::emit::view_heap_limit();
        let raw = victory_shader::emit::raw_views();
        let bank = victory_shader::emit::static_bound_bank_start()?;
        if self.count.checked_add(self.dynamic)? > bank { return None; }
        guarded_static_count(self.null_initialized, self.sampler, self.count, self.dynamic,
            null, self.raw, raw)
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    #[cfg(test)]
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 6]) {
        let (due, census) = self.queue(super::queue_site::DUE).due_and_census(frame);
        (if max == 0 { Vec::new() } else { due.order(max) }, census)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]); beside each slot what
    /// [`TextureQueue::checked`] said of it then, read in the same take of
    /// the lock (the pass asked it slot by slot, under the lock each time);
    /// and the queue's counts ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due_known(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, Vec<Option<Checked>>, [u64; 6]) {
        self.texture_slots_due_ordered(frame, max, false)
    }

    pub(crate) fn predicted_texture(&self, frame: u64) -> Option<PredictedTexture> {
        self.queue(super::queue_site::DUE).predicted(frame)
    }

    pub(crate) fn texture_slots_due_ordered(&self, frame: u64, max: usize, prioritized: bool) -> (Vec<(u32, u64)>, Vec<Option<Checked>>, [u64; 6]) {
        let (due, census) = self.queue(super::queue_site::DUE).due_and_census(frame);
        let (order, known) = if max == 0 {
            (Vec::new(), Vec::new())
        } else if prioritized {
            due.prioritized(frame, max)
        } else {
            due.ordered(max)
        };
        (order, known, census)
    }

    /// Revalidate the exact scheduled generation before a prioritized pass
    /// uses its snapshot. With queue marks disabled, check under the queue
    /// lock instead. This is an admission check, not a lock on title memory.
    pub(crate) fn texture_slot_scheduled_check(&self, index: u32, write: u64, knew: Option<Checked>, batch: bool) -> Option<Option<Checked>> {
        if batch && let Some(current) = self.texture_slot_write(index) {
            return (current == write).then_some(knew);
        }
        self.queue(super::queue_site::DUE).checked_for_write(index, write)
    }

    /// The write of the entry the queue holds for title slot `index`, by its
    /// marks (0: none; [`QueueMarks`]); `None`: not known so (ask the queue).
    pub(crate) fn texture_slot_write(&self, index: u32) -> Option<u64> {
        if !queue_marks() {
            return None;
        }
        self.marks.get(index)
    }

    /// What the pass found of slots it took, each with the write it was
    /// handed and the frame it was found in, told under one take of the
    /// lock, as [`HostHeap::texture_slot_done`], `_recheck`, `_later` and
    /// `_held` tell it one at a time. Leaves `told` empty.
    pub(crate) fn texture_slots_told(&self, told: &mut Vec<(u32, u64, u64, Told)>) {
        if told.is_empty() {
            return;
        }
        let mut textures = self.queue(super::queue_site::TELL);
        for (index, write, frame, what) in told.drain(..) {
            match what {
                Told::Done(again) => {
                    textures.note_served(index, write, frame);
                    match again {
                        Some((due, mapped)) => textures.partly(index, write, due, mapped),
                        None => textures.done(index, write),
                    }
                }
                Told::Recheck(due, at, print, looks, uploaded) => {
                    textures.note_served(index, write, frame);
                    textures.recheck(index, write, due, at, print, looks, uploaded);
                }
                Told::Later(at, most) => textures.later(index, write, at, most),
                Told::Held(due) => textures.hold(index, write, due),
            }
        }
    }

    /// A number that changes when a slot is written or made due anew, and
    /// whether memory was noted since a pass last took the notes.
    pub(crate) fn texture_news(&self) -> (u64, bool) {
        let writes = self.queue(super::queue_site::OTHER).writes;
        let noted = |ranges: &Mutex<Vec<(u64, u64)>>| !ranges.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        let remaps = if self.sampler { false } else if remap_history_on() {
            let seen = self.remap_seen.lock().unwrap_or_else(|e| e.into_inner());
            REMAP_HISTORY.lock().unwrap_or_else(|e| e.into_inner()).pending(*seen)
        } else { noted(&REMAPPED) };
        (writes, remaps || noted(&PAGE_WRITTEN) || noted(&BAKE_PAGE_WRITTEN))
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let textures = self.queue(super::queue_site::OTHER);
        textures
            .slots
            .iter()
            .filter(|(_, w)| w.due <= frame)
            .map(|(&index, w)| (index, w.mapped > 0 || w.checked.2 != 0))
            .collect()
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        let mut textures = self.queue(super::queue_site::TELL);
        textures.note_served(index, write, crate::frame::current());
        match again {
            Some((frame, mapped)) => textures.partly(index, write, frame, mapped),
            None => textures.done(index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.queue(super::queue_site::TELL);
        textures.note_served(index, write, crate::frame::current());
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.queue(super::queue_site::TELL).checked(index)
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.queue(super::queue_site::TELL);
        textures.later(index, write, frame, most);
    }

    /// See [`TextureQueue::hold`].
    pub(crate) fn texture_slot_held(&self, index: u32, write: u64, due: u64) {
        self.queue(super::queue_site::TELL).hold(index, write, due);
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        self.queue(super::queue_site::MADE_DUE).room(frame)
    }

    /// Bytes of title slot `index`'s memory that were mapped when it was
    /// last uploaded in part (0: not uploaded, or whole).
    pub(crate) fn texture_slot_mapped(&self, index: u32) -> u64 {
        self.queue(super::queue_site::TELL).mapped(index)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        self.texture_slots_page_written(frame);
        if remap_history_on() {
            if self.sampler { return 0; }
            let mut seen = self.remap_seen.lock().unwrap_or_else(|e| e.into_inner());
            let (watermark, mut ranges) = {
                let mut history = REMAP_HISTORY.lock().unwrap_or_else(|e| e.into_inner());
                if !history.pending(*seen) { return 0; }
                history.snapshot(*seen)
            };
            if let Some(ranges) = ranges.as_mut() { join(ranges); }
            let mut slots = {
                let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
                remap_slots(&placed, ranges.as_deref())
            };
            slots.sort_unstable();
            slots.dedup();
            slots.retain(|&slot| !self.tabled_lately(slot, frame));
            let mut textures = self.queue(super::queue_site::MADE_DUE);
            for &slot in &slots { textures.changed(slot, frame, frame + 1); }
            *seen = watermark;
            STALE[3].fetch_add(slots.len() as u64, Relaxed);
            return slots.len();
        }
        let mut ranges = std::mem::take(&mut *REMAPPED.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.queue(super::queue_site::MADE_DUE);
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Makes the slots of the textures filled with less than was mapped
    /// ([`read_short`]) due from the next frame on. Returns how many.
    pub(crate) fn texture_slots_short(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut SHORT.lock().unwrap_or_else(|e| e.into_inner()).0);
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.queue(super::queue_site::MADE_DUE);
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = std::mem::take(&mut *PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        let due = crate::watch::page_writes() & 2 != 0;
        let made_due = self.slots_written_under(&ranges, frame, due)[2];
        if !due {
            let mut kept = BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
            kept.extend(ranges);
            if kept.len() > 256 {
                join(&mut kept);
                const MOST: usize = 1 << 14;
                if kept.len() > MOST {
                    let drop_n = kept.len() - MOST;
                    kept.drain(..drop_n);
                }
            }
        }
        made_due
    }

    /// Wakes uploaded placed-texture slots touched by recent physical-page
    /// writes (DirectStorage completions) immediately (`due = frame`) right
    /// before a one-shot ped/decoration bake draw.
    pub(crate) fn texture_slots_bake_written(&self, frame: u64) -> usize {
        let mut ranges = std::mem::take(&mut *BAKE_PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner()));
        if ranges.is_empty() {
            return 0;
        }
        join(&mut ranges);
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        if slots.is_empty() {
            return 0;
        }
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.queue(super::queue_site::MADE_DUE);
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0));
        for &slot in &slots {
            textures.changed(slot, frame, frame);
        }
        slots.len()
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        let mut textures = self.queue(super::queue_site::MADE_DUE);
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again).
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0));
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        for &slot in &slots {
            textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
        }
        [held, slots.len(), slots.len()]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full.
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        let expected = view_at(i, generation).and_then(|view| descriptor_candidate_serial(&view)).unwrap_or(0);
        let _made = self.made.lock(index);
        self.made.get(index) == Some(key)
            && self.made.get_serial(index) == Some(expected)
            && self.kept_in(index).is_some()
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.queue(super::queue_site::MADE_DUE);
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        {
            let mut after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
            if !after.is_empty() {
                let finished = crate::host::submissions().1;
                let mut now = RESHOWN.lock().unwrap_or_else(|e| e.into_inner());
                after.retain(|&(at, start)| {
                    if at <= finished {
                        now.push(start);
                    }
                    at > finished
                });
            }
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        let mut remade = 0;
        for slot in slots {
            let mut identity = None;
            let _made = self.made.lock(slot);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
                if let Some((kept, serial, pin)) = make_twinned_capture_for(&view, self.at(slot), None, None, true, false, &mut identity) {
                self.put(slot);
                self.keep_texture(slot, kept, pin);
                self.made.set_serial(slot, serial.unwrap_or(0));
                remade += 1;
            }
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    ///
    /// Not at the first look: a title that moves a texture in its streaming
    /// memory unmaps it before it maps it again, and what was shown went
    /// black for the pictures in between (session play-1125-0127: faces,
    /// books, posters and sleeves for 0.3 to 2 s). Only when it is still
    /// away `AWAY_MS` after it was first found away
    /// (`VICTORY_TEXTURE_AWAY_MS`; 0: at once, as before).
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        const AWAY_MS: u64 = 3000;
        static WAIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let wait = *WAIT.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_AWAY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(AWAY_MS)
        });
        let _made = self.made.lock(index);
        let Some(key) = self.made.get(index).filter(|&key| key != 0) else {
            return false;
        };
        let now = crate::host::now_ms();
        {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            match away.get(&index) {
                Some(&(was, since)) if was == key && now.saturating_sub(since) < wait => return false,
                Some(&(was, _)) if was == key => {
                    away.remove(&index);
                }
                _ if wait == 0 => {}
                _ => {
                    away.insert(index, (key, now));
                    return false;
                }
            }
        }
        self.unmake(index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Whether host slot `index` shows the placed texture the title's record
    /// at `handle` views, by an earlier view of it.
    pub(crate) fn texture_slot_shows_other(&self, index: u32, handle: u64) -> bool {
        let key = record_key(handle);
        let Some(shown) = self.made.get(index) else {
            return false;
        };
        if key == 0 || shown == 0 || shown == key {
            return false;
        }
        let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
        matches!((view(shown), view(key)), (Some(a), Some(b)) if same_placed_texture(&a, &b))
    }

    /// Slot `index` is made from the record at `handle` (what it is now)
    /// when `list`, which holds the upload of what that view shows, has run:
    /// until then it shows what it showed. (Made at once, the frames on the
    /// card read the new view before its levels were filled.)
    pub(crate) fn texture_slot_flip(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        self.flip(list, index, handle, record_key(handle), None);
    }

    /// The same of a slot that shows nothing of the texture the record at
    /// `handle` views, or something else: until then it shows the neutral
    /// texture ([`show_after`]).
    pub(crate) fn texture_slot_show_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        let key = record_key(handle);
        let serial = view_at(key as u32, (key >> 32) as u32).and_then(|view| descriptor_candidate_serial(&view));
        if self.show_later(index, handle, key, serial) {
            self.flip(list, index, handle, key, Some(crate::frame::current()));
        }
    }

    /// What slot `index` shows until the texture the record at `handle` views
    /// is shown. False: it shows it, or there is none.
    fn show_later(&self, index: u32, handle: u64, key: u64, expected_serial: Option<u64>) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let view = view_at(key as u32, (key >> 32) as u32);
        let (true, Some(view)) = (key != 0, view) else {
            return false;
        };
        if reserved_view_refused(&view) {
            self.block_static(index);
            return false;
        }
        let stale = {
            let _made = self.made.lock(index);
            if record_key(handle) != key {
                return false;
            }
            let Some(shown) = self.made.get(index) else {
                return false;
            };
            if self.static_blocked(index) {
                // Preserve the preceding ordinary descriptor until the
                // exact replacement is published, not a neutral texture.
                return true;
            }
            if descriptor_identity_matches(shown, key, self.made.get_serial(index), expected_serial) {
                return false;
            }
            // (As `mirror`.)
            let stale = self.note_buffer(index, Some(&view), true);
            let old = view_at(shown as u32, (shown >> 32) as u32);
            let kept = old.is_some_and(|old| match kin(&old, &view) {
                Kin::Same => true,
                kin => kin.kept(keep_shown()),
            });
            if shown == 0 || !kept {
                #[cfg(feature = "diagnostics")]
                note_before(index, shown, "neutral");
                self.quick_is(index, 0);
                self.made.set(index, 0);
                self.made.set_serial(index, 0);
                let kept = neutral_for(&view, self.at(index));
                self.put(index);
                self.clear_twin(index);
                LATE[3].fetch_add(u64::from(kept.is_some()), Relaxed);
                self.keep(index, kept);
            }
            stale
        };
        self.unmake_stale(index, stale);
        true
    }

    /// [`HostHeap::texture_slot_show_after`] of a texture whose upload `job`
    /// makes: shown when that has run.
    pub(crate) fn texture_slot_show_ahead(&self, job: &crate::texture::ahead::Job, index: u32, handle: u64, key: u64) {
        if !self.show_later(index, handle, key, Some(job.serial())) {
            return;
        }
        let heap = self.id;
        let late = Some(crate::frame::current());
        let serial = job.serial();
        let alive = self.flip_alive.clone();
        job.then_for(Some((heap, index, key)), move |_success| {
            let flip = Flip { after: 0, heap, index, handle, key, late, ahead_serial: Some((serial, true)) };
            enqueue_worker_flip(&alive, flip);
        });
    }

    /// [`HostHeap::mirror`] of a slot whose table a draw read: a texture made
    /// a moment ago is shown after the draw's list ([`show_after`]; the draw
    /// reads the table's dynamic slots).
    pub(crate) fn mirror_after(&self, list: &crate::host::HostList, index: u32, handle: u64) {
        if let Some(view) = super::view(handle)
            && (deferred_ahead_view(&view) || full_fallback_view(&view))
        {
            return self.texture_slot_show_after(list, index, handle);
        }
        if show_after()
            && !crate::texture::BAKING.get()
            && index < self.count
            && !self.texture_slot_made_from(index, handle)
            && let Some(view) = super::view(handle)
            && let Some(View::Shader(resource, _)) = placed_texture(&view).or(Some(view))
            && crate::resource::buffer_bytes(resource as crate::object::This).is_none()
            && crate::resource::host_resource(resource as crate::object::This).is_some_and(crate::pool::fresh)
            && !crate::texture::ahead::there(resource as crate::object::This)
        {
            return self.texture_slot_show_after(list, index, handle);
        }
        self.mirror(index, handle, true);
    }

    fn flip(&self, list: &crate::host::HostList, index: u32, handle: u64, key: u64, late: Option<u64>) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let heap = self.id;
        if key == 0 || record_key(handle) != key {
            return;
        }
        let publication = view_at(key as u32, (key >> 32) as u32).and_then(|view| {
            let first = if full_fallback_view(&view) { 0 } else { view_first_mip(&view) };
            let View::Shader(resource, _) = placed_texture(&view).unwrap_or(view) else { return None };
            let copy = crate::resource::existing_ordinary_copy(resource as crate::object::This)?;
            (list.texture_prepared(copy.serial, first) || (crate::tiles::ordinary_full_fallback()
                && (list.has_whole_texture_write(copy.serial)
                    || crate::texture::host_wrote_exact(resource, &copy)))).then_some((copy.serial, false))
        });
        if publication.is_none() && view_at(key as u32, (key >> 32) as u32)
            .is_some_and(|v| deferred_ahead_view(&v) || full_fallback_view(&v))
        {
            self.retry_publication(index, handle, key);
            return;
        }
        let id = NEXT_PENDING_FLIP.fetch_add(1, Relaxed);
        let origin = (std::ptr::from_ref(list) as usize, list.epoch());
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.push(PendingListFlip {
                id,
                origin,
                flip: Flip { after: 0, heap, index, handle, key, late, ahead_serial: publication },
                loaned: false,
            });
            PENDING_LIST_COUNT.store(pending.len(), Release);
        }
        let guard = PendingFlipGuard(std::sync::atomic::AtomicU64::new(id));
        list.defer_after_submit(move |submission| guard.submitted(submission));
    }

    /// Whether any deferred slot flip or view remake for this heap requires
    /// settling in-flight GPU submissions before exposing real textures to a
    /// one-shot decoration bake draw.
    pub(crate) fn needs_gpu_settle_for_bake(&self) -> bool {
        let own = self.id;
        let finished = crate::host::submissions().1;
        if PENDING_LIST_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0 {
            let pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if pending.iter().any(|p| p.flip.heap == own) {
                return true;
            }
        }
        {
            let flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.iter().any(|f| f.heap == own && f.after > finished) {
                return true;
            }
        }
        let after = RESHOWN_AFTER.lock().unwrap_or_else(|e| e.into_inner());
        after.iter().any(|&(at, _)| at > finished)
    }

    /// Borrows deferred flips still sitting in unsubmitted command lists for
    /// this heap so a decoration bake can mirror them out of `neutral()`.
    /// Entries that cannot be promoted yet (unmapped memory or deferred
    /// staging) must be returned via [`HostHeap::restore_pending_list_flip`].
    pub(crate) fn take_pending_list_flips(&self) -> Vec<PendingListFlipLoan> {
        loan_pending_list_flips(self.id)
    }

    /// Re-queues an unpromoted deferred flip drained by
    /// [`HostHeap::take_pending_list_flips`] so its originating command list
    /// still flips it out of `neutral()` once submitted.
    pub(crate) fn restore_pending_list_flip(&self, item: PendingListFlipLoan) {
        item.restore();
    }

    /// Whether title descriptor slot `handle` still holds record `key`.
    pub(crate) fn slot_still_at(&self, handle: u64, key: u64) -> bool {
        key != 0 && record_key(handle) == key
    }

    /// Looks up `(view, key)` for slot `index` prior to a synchronous bake
    /// upload without replacing its current host descriptor with `neutral()`;
    /// [`HostHeap::publish_uploaded_slot`] exposes the real descriptor and
    /// updates `Spans`/stride tracking once the GPU copy finishes.
    pub(crate) fn prepare_bake_slot(&self, index: u32, handle: u64) -> Option<(View, u64)> {
        if index >= self.count {
            return None;
        }
        let key = record_key(handle);
        let view = (key != 0).then(|| view_at(key as u32, (key >> 32) as u32)).flatten()?;
        Some((view, key))
    }

    /// Exposes the real host descriptor for slot `index` after its synchronous
    /// bake upload has completed on the GPU, updating `Spans`/stride tracking
    /// without re-queuing the slot in `TextureQueue`.
    pub(crate) fn publish_uploaded_slot(&self, index: u32, handle: u64, key: u64, serial: Option<u64>) -> bool {
        if index >= self.count || key == 0 {
            return false;
        }
        let mut identity = None;
        let (published, stale) = {
            let _made = self.made.lock(index);
            if record_key(handle) != key {
                return false;
            }
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                return false;
            };
            if full_fallback_view(&view) && serial.is_none() {
                self.retry_publication(index, handle, key);
                return false;
            }
            let expected_serial = serial.or_else(|| descriptor_candidate_serial(&view));
            if descriptor_identity_matches(
                self.made.get(index).unwrap_or(0), key, self.made.get_serial(index), expected_serial,
            ) {
                return false;
            }
            let stale = self.note_buffer(index, Some(&view), true);
                if let Some((kept, made_serial, pin)) = make_twinned_capture_for(&view, self.at(index), None, serial.map(|s| (s, false)), true, false, &mut identity) {
                self.put(index);
                self.quick_is(index, 0);
                self.clear_twin(index);
                self.made.set(index, key);
                self.made.set_serial(index, made_serial.unwrap_or(0));
                self.keep_texture(index, kept, pin);
                self.unblock_static(index);
                (true, stale)
            } else {
                (false, stale)
            }
        };
        self.unmake_stale(index, stale);
        if !published {
            self.retry_publication(index, handle, key);
        }
        published
    }

    /// A failed or stale serial is never retried with its old proof.
    /// Return the current descriptor record to the original texture pass
    /// for a new admission, snapshot and completion.
    fn retry_publication(&self, index: u32, handle: u64, key: u64) {
        if record_key(handle) == key && key != 0 {
            let frame = crate::frame::current();
            self.queue(super::queue_site::WRITE).written(index, frame, frame + 1, false);
        }
    }

    /// Makes the slots whose new view's upload has run
    /// ([`HostHeap::texture_slot_flip`]); returns how many.
    pub(crate) fn texture_slots_flip(&self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let finished = crate::host::submissions().1;
        let ready: Vec<Flip> = {
            let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            if flips.is_empty() {
                return 0;
            }
            let own = self.id;
            let (ready, wait): (Vec<Flip>, Vec<Flip>) =
                flips.drain(..).partition(|f| f.after <= finished && f.heap == own);
            *flips = wait;
            ready
        };
        // Held back by `show_new_later`: no longer once flipped.
        {
            let mut pending = NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if !pending.is_empty() {
                for f in &ready {
                    pending.remove(&(f.heap, f.index, f.key));
                }
            }
        }
        let mut flipped = 0;
        let mut late_flipped = 0;
        for f in ready {
            if f.index >= self.count {
                continue;
            }
            let mut identity = None;
            let _made = self.made.lock(f.index);
            let Some(shown) = self.made.get(f.index) else {
                continue;
            };
            // Written again since, or made null: that write is in the queue.
            // (A slot shown late is null until now.)
            let view = view_at(f.key as u32, (f.key >> 32) as u32);
            let there = shown != 0 || f.late.is_some();
            let (true, true, Some(view)) = (f.key != 0 && record_key(f.handle) == f.key, there, view) else {
                FLIPPED[1].fetch_add(1, Relaxed);
                LATE[4].fetch_add(u64::from(f.late.is_some()), Relaxed);
                continue;
            };
            let expected_serial = f.ahead_serial.map(|(serial, _)| serial)
                .or_else(|| descriptor_candidate_serial(&view));
            if full_fallback_view(&view) && f.ahead_serial.is_none() {
                self.retry_publication(f.index, f.handle, f.key);
                continue;
            }
            if descriptor_identity_matches(shown, f.key, self.made.get_serial(f.index), expected_serial) {
                continue;
            }
            // Its memory went meanwhile: the texture pass finds that.
            if f.late.is_some()
                && let View::Placed(_, resource, desc) = &view
            {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    LATE[4].fetch_add(1, Relaxed);
                    self.retry_publication(f.index, f.handle, f.key);
                    continue;
                }
            }
                if let Some((kept, serial, pin)) = make_twinned_capture_for(&view, self.at(f.index), None, f.ahead_serial, true, false, &mut identity) {
                #[cfg(feature = "diagnostics")]
                note_before(f.index, shown, if f.late.is_some() { "shown after its upload" } else { "flip" });
                self.put(f.index);
                #[cfg(feature = "diagnostics")]
                let was = shown;
                self.quick_is(f.index, 0);
                self.made.set(f.index, f.key);
                self.made.set_serial(f.index, serial.unwrap_or(0));
                self.keep_texture(f.index, kept, pin);
                self.unblock_static(f.index);
                #[cfg(feature = "diagnostics")]
                if f.late.is_some() && was != 0 {
                    same_bytes(was, f.key);
                }
                if let Some(since) = f.late {
                    late_flipped += 1;
                    let frames = crate::frame::current().saturating_sub(since);
                    let n = LATE[0].fetch_add(1, Relaxed) + 1;
                    let all = LATE[1].fetch_add(frames, Relaxed) + frames;
                    let most = LATE[2].fetch_max(frames, Relaxed).max(frames);
                    if n == 1 || n.is_multiple_of(5000) {
                        tracing::info!(
                            "slots shown after their texture's upload (VICTORY_SHOW_AFTER=1), since the start: {n}, {:.2} frames after they were asked for, the longest {most}; the neutral texture meanwhile in {}; {} not shown any more by then",
                            all as f64 / n as f64,
                            LATE[3].load(Relaxed),
                            LATE[4].load(Relaxed)
                        );
                    }
                } else {
                    flipped += 1;
                }
            } else {
                self.retry_publication(f.index, f.handle, f.key);
            }
        }
        FLIPPED[0].fetch_add(flipped as u64, Relaxed);
        flipped + late_flipped
    }

    /// The memory of the texture title slot `index` views is there (again):
    /// see [`HostHeap::texture_slot_gone`].
    pub(crate) fn texture_slot_here(&self, index: u32) {
        let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
        if !away.is_empty() {
            away.remove(&index);
        }
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held. Under its lock ([`Made`]).
    fn unmake(&self, index: u32) {
        self.quick_is(index, 0);
        let Some(key) = self.made.get(index) else {
            return;
        };
        self.made.set(index, 0);
        self.made.set_serial(index, 0);
        if key == 0 {
            return;
        }
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => null_for(&view, self.at(index)),
            None => null_view(self.at(index)),
        }
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// The slots [`HostHeap::note_buffer`] found stale for slot `index`, with
    /// what they were made from then, become null. None of their locks is
    /// held here; one made from another record meanwhile is left as it is.
    fn unmake_stale(&self, index: u32, stale: Vec<(u32, u64)>) {
        for (slot, key) in stale {
            if slot == index || key == 0 {
                continue;
            }
            let _made = self.made.lock(slot);
            if self.made.get(slot) == Some(key) {
                self.unmake(slot);
            }
        }
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        self.tabled_in_as(index, read, frame, tabled_reread());
    }

    /// [`HostHeap::tabled_in`], with [`tabled_reread`] as `reread` says.
    fn tabled_in_as(&self, index: u32, read: bool, frame: u64, reread: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() {
                // Not in the queue: nothing to take out.
                if self.queued(index) == Some(false) {
                    not_taken(super::queue_site::TABLE);
                    return;
                }
                let mut textures = self.queue(super::queue_site::TABLE);
                if textures.take_out(index) {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
            }
        } else if tabled_out() && reread && self.queued(index) == Some(true) {
            // Read again in the frame of its first read, and queued since
            // that read (the title wrote it again, due `TABLED_GRACE` frames
            // on): this draw brought it up to date too. Asked by the marks
            // alone (without them, every read would take the lock).
            let mut textures = self.queue(super::queue_site::TABLE);
            if textures.take_out(index) {
                TABLED_WRITES[1].fetch_add(1, Relaxed);
                TABLED_WRITES[2].fetch_add(1, Relaxed);
            }
        }
    }

    /// Whether title slot `index` is in the queue of textures picked by
    /// index, by its marks ([`QueueMarks`]; false if they are not used).
    pub(crate) fn texture_slot_queued(&self, index: u32) -> bool {
        self.queued(index) == Some(true)
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    #[cfg(test)]
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        self.queue_texture_key(index, texture, seen, frame, 0);
    }

    fn queue_texture_key(&self, index: u32, texture: bool, seen: bool, frame: u64, key: u64) {
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        let keeps = texture && !read_now;
        // Nothing changes when a slot made (not written) is one the queue
        // holds: it stays as it is (`TextureQueue::written`); or when the
        // slot is to leave a queue that does not hold it. (A write always
        // changes the queue.)
        let unchanged_if_queued = match (keeps, seen) {
            (true, true) => Some(true),
            (true, false) => None,
            (false, _) => Some(false),
        };
        if unchanged_if_queued.is_some() && self.queued(index) == unchanged_if_queued {
            not_taken(super::queue_site::WRITE);
            return;
        }
        let mut textures = self.queue(super::queue_site::WRITE);
        if keeps {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            // Record the key in the same queue transaction as its write.
            // A draw observing an existing entry must not relabel it.
            let prediction = if lately && !seen && key != 0
                && crate::tiles::virtual_streaming()
            {
                predicted_write_key(stamp, now, key, seen)
            } else { 0 };
            textures.written_with_prediction(index, frame, due, seen, prediction);
        } else {
            textures.remove(index);
        }
    }

    /// Title slot `index` lies in a table a draw reads or had made afresh:
    /// what it holds is the draw's to make ([`HostHeap::copied_tabled`]).
    pub(crate) fn slot_tabled(&self, index: u32) {
        self.tabled_in(index, false, crate::frame::current());
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.all(|_| true)
    }

    /// Of [`HostHeap::buffer_slots`], those of one of `parts` parts: every
    /// slot is in the same part each time.
    pub(crate) fn buffer_slots_of(&self, part: u32, parts: u32) -> Vec<u32> {
        self.buffers.all(|slot| slot % parts == part)
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        self.changed.take()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]), each with the record its host slot is made from:
    /// out of the queue of textures already, their host slots are the
    /// caller's to make null when it has let go of its own slot's lock
    /// ([`HostHeap::unmake_stale`]).
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<(u32, u64)> {
        self.note_buffer_key(index, view, seen, 0)
    }

    fn note_buffer_key(&self, index: u32, view: Option<&View>, seen: bool, key: u64) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // A texture the host renders to or writes: nothing for the
                // pass to bring up to date ([`queue_host_textures`]).
                queue_host_textures() || crate::resource::title_fills(*r as crate::object::This) || {
                    host_texture_left_out();
                    false
                }
            }
            _ => false,
        };
        // Only the normal placed, level-zero SRV path is predicted. The
        // resource's stricter worker admission still applies later.
        let prefetch_key = match view {
            Some(View::Placed(false, resource, desc)) if resource[0] == 3
                && crate::resource::first_mip(desc) == 0 => key,
            _ => 0,
        };
        self.queue_texture_key(index, texture, seen, crate::frame::current(), prefetch_key);
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, crate::frame::current()) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let held = crate::resource::placed_bytes_from(resource, crate::resource::first_mip(desc));
                Some((resource, at, desc[4], held.map_or(u64::MAX, |held| at.saturating_add(held))))
            }
            _ => None,
        };
        // (Under the slot's lock, as every write of it: whether it is in
        // `spanned` changes only here.)
        let in_spans = |index: u32| {
            let bit = 1u64 << (index % 64);
            self.spanned.0.get(index as usize / 64).is_none_or(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
        };
        let stale = if placed_view.is_none() && !in_spans(index) && spans_quick() {
            SPANS_QUICK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Vec::new()
        } else {
            use std::sync::atomic::Ordering::Relaxed;
            SPANS_QUICK[1].fetch_add(1, Relaxed);
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view.and_then(|(resource, start, first, held)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), first, held))
            });
            match span {
                Some((start, end, first, held)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    self.spanned.put(index);
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first, held);
                    // (Under the lock of `placed`: a later write of one of
                    // them comes by here before it makes the slot.)
                    stale.into_iter().map(|slot| (slot, self.made.get(slot).unwrap_or(0))).collect()
                }
                None => {
                    placed.forget(index);
                    self.spanned.remove(index);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            // Only the ones the queue may hold.
            let queued: Vec<u32> = stale.iter().map(|&(slot, _)| slot).filter(|&slot| self.queued(slot) != Some(false)).collect();
            if queued.is_empty() {
                not_taken(super::queue_site::STALE);
            } else {
                let mut textures = self.queue(super::queue_site::STALE);
                for slot in queued {
                    textures.remove(slot);
                }
            }
        }
        let (stride, kind) = view.map_or((None, 0), view_stride_and_kind);
        self.write_stride(index, stride.unwrap_or(0) | kind);
        let was = if stride.is_some() {
            self.buffers.put(index);
            true
        } else {
            self.buffers.remove(index)
        };
        if was {
            self.changed.put(index);
        }
        stale
    }

    /// Writes `word` (stride | format kind) for view-heap slot `index` into
    /// the host's [`victory_shader::emit::SLOT_STRIDES`] table.
    #[inline]
    fn write_stride(&self, index: u32, word: u32) {
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: inside the mapping; shaders read it while we write (a
            // single aligned dword: either value is one the slot had, and
            // dynamic slots are exclusively owned until submission finishes).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(word) };
        }
    }

    /// Identity of this host heap instance (see [`release`]).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Register at actual heap binding, before any consuming command is
    /// recorded. The deferred recording owns the token through repeated
    /// execution, abandonment or the final detached flight.
    pub(crate) fn keep_shared_views(&self, list: &crate::host::HostList) {
        if !self.sampler {
            list.keep_descriptor_pin(self.shared_uses.begin());
        }
    }

    pub(crate) fn seal_private_span(&self, first: u32, count: u32) -> Option<u64> {
        let at = first.checked_sub(self.count)? as usize;
        let end = at.checked_add(count as usize)?;
        let slots = self.next.lock().unwrap_or_else(|e| e.into_inner());
        if !slots.1.get(at..end)?.iter().all(|&taken| taken) { return None; }
        self.private_versions.lock().unwrap_or_else(|e| e.into_inner()).seal(first, count)
    }

    pub(crate) fn private_span_current(&self, first: u32, count: u32, version: u64) -> bool {
        self.private_versions.lock().unwrap_or_else(|e| e.into_inner()).current(first, count, version)
    }

    fn writable_slot(&self, index: u32) -> bool {
        if !allocatable_descriptor(self.count, self.dynamic, 0, index) { return false; }
        index < self.count || index.checked_add(1).is_some_and(|end|
            !self.private_versions.lock().unwrap_or_else(|e| e.into_inner()).overlaps(index, end))
    }

    pub(crate) fn has_blocked_static(&self) -> bool {
        !self.blocked_static.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    fn static_blocked(&self, index: u32) -> bool {
        crate::tiles::requested() && self.blocked_static.lock().unwrap_or_else(|e| e.into_inner()).contains(&index)
    }

    /// The current translator does not provide exhaustive GPU-generated
    /// heap-index bounds. Shared static consumers are ordinary-only.
    /// In a future enabled sparse policy, inspect even raw-copied guest
    /// records that have not yet reached the mirror. A failed local
    /// replacement refuses the heap, not unrelated ordinary heaps.
    pub(crate) fn ordinary_static_ready(&self, heap: &super::Heap) -> bool {
        if self.sampler { return true; }
        if !crate::tiles::sparse_policy_enabled() && !self.has_blocked_static() { return true; }
        let candidates: Vec<u32> = if crate::tiles::sparse_policy_enabled() {
            (0..heap.desc.count).collect()
        } else {
            self.blocked_static.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().collect()
        };
        for index in candidates {
            let Some(handle) = heap.handle(index) else { return false; };
            // A placed heap can be only partly mapped. Never walk its
            // raw guest address range with unchecked pointer reads.
            let mut bytes = [0u8; 12];
            if !crate::host::read_into(handle as *const u8, &mut bytes) { return false; }
            let words = std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()));
            let Some(view) = super::view_record(words) else {
                if self.static_blocked(index) { self.mirror_snapshot(index, handle, words); }
                continue;
            };
            // A raw-copied record may already have an ordinary partner
            // and therefore never enter blocked_static. That does not
            // prove the host slot was mirrored from this exact record.
            // Require an ordinary native SRV for every sparse-related
            // texture record even when the old slot was not blocked.
            let sparse_related = reserved_view_resource(&view).is_some_and(|resource|
                crate::resource::descriptor_generations(resource).1.is_some());
            if reserved_view_refused(&view) {
                if index >= self.count { return false; }
                self.block_static(index);
                if !ordinary_view_available(&view) { return false; }
            }
            if sparse_related {
                if index >= self.count || !required_texture_view(&view) { return false; }
                if !self.static_sparse_ordinary_current(index, handle, words, &view) {
                    self.mirror_snapshot(index, handle, words);
                    if !self.static_sparse_ordinary_current(index, handle, words, &view) { return false; }
                }
            } else if self.static_blocked(index) {
                self.mirror_snapshot(index, handle, words);
                if self.static_blocked(index) { return false; }
            }
        }
        !self.has_blocked_static()
    }

    fn static_sparse_ordinary_current(&self, index: u32, handle: u64,
        words: [u32; 3], view: &View) -> bool {
        use windows::core::Interface;
        if self.static_blocked(index) || words[0] != VIEW_TAG { return false; }
        let key = u64::from(words[2]) << 32 | u64::from(words[1]);
        let _held = self.made.lock(index);
        let Some(slot) = self.kept.get(index as usize) else { return false; };
        let pin = {
            let owner = slot.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pin) = owner.texture.as_ref() else { return false; };
            if pin.sparse() || pin.copy.tiled.is_some() || pin.copy.base != 0
                || !owner.resource.as_ref().is_some_and(|native| native.as_raw() == pin.copy.texture.as_raw()) {
                return false;
            }
            pin.clone()
        };
        if !descriptor_identity_matches(self.made.get(index).unwrap_or(0), key,
            self.made.get_serial(index), Some(pin.serial()))
            || !pin.current(view)
            || (pin.copy.single_native_recovery() && !crate::texture::ahead::external_recovery_ready(&pin.copy)) {
            return false;
        }
        let mut bytes = [0u8; 12];
        crate::host::read_into(handle as *const u8, &mut bytes)
            && words == std::array::from_fn(|i| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
    }

    fn block_static(&self, index: u32) {
        if index < self.count {
            self.blocked_static.lock().unwrap_or_else(|e| e.into_inner()).insert(index);
        }
    }

    fn unblock_static(&self, index: u32) {
        self.blocked_static.lock().unwrap_or_else(|e| e.into_inner()).remove(&index);
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned), only if `id` matches this host heap.
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, id: u64, first: u32, n: u32) {
        self.release_versioned(id, first, n, None);
    }

    pub(crate) fn release_versioned(&self, id: u64, first: u32, n: u32, version: Option<u64>) {
        if id != self.id {
            return;
        }
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let end = at.saturating_add(n).min(self.dynamic) as usize;
        if !self.private_versions.lock().unwrap_or_else(|e| e.into_inner()).release(first, n, version) {
            return;
        }
        let mut released = Vec::new();
        let mut native_released = Vec::new();
        let mut texture_released = Vec::new();
        if let Some(slots) = guard.1.get_mut(at as usize..end) {
            if let Some(claims) = self.card_constant_slots.get() {
                let mut claims = claims.lock().unwrap_or_else(|e| e.into_inner());
                for (offset, taken) in slots.iter().enumerate() {
                    if *taken { claims.remove(first + offset as u32); }
                }
            }
            // Dynamic table ownership ends here (completed or abandoned
            // recording). The slot's old ring range must not occupy upload
            // memory until the allocator eventually cycles back to it.
            // Keep the allocation lock until the old descriptors are gone.
            if let Some(ranges) = self.upload_ranges.get() {
                let keys: Vec<_> = ranges.lock().unwrap_or_else(|e| e.into_inner())
                    .range(first..self.count + end as u32)
                    .map(|(&index, _)| index).collect();
                for index in keys {
                    if !slots[(index - first) as usize] {
                        continue;
                    }
                    let mut kept = self.kept[index as usize].lock().unwrap_or_else(|e| e.into_inner());
                    let range = ranges.lock().unwrap_or_else(|e| e.into_inner()).remove(&index);
                    if let Some(range) = range {
                        // A freed dynamic slot has no valid consumer. Clear
                        // both views before making it available to a writer.
                        null_view(self.at(index));
                        self.put(index);
                        self.clear_twin(index);
                        self.write_stride(index, 0);
                        released.push((kept.resource.take(), range));
                    }
                }
            }
            {
                let mut native = self.native_constant_slots.lock().unwrap_or_else(|e| e.into_inner());
                let keys: Vec<_> = native.range(first..self.count + end as u32).copied().collect();
                for index in keys {
                    if !slots[(index - first) as usize] { continue; }
                    native.remove(&index);
                    let mut kept = self.kept[index as usize].lock().unwrap_or_else(|e| e.into_inner());
                    null_view(self.at(index));
                    self.put(index);
                    self.clear_twin(index);
                    self.write_stride(index, 0);
                    if let Some(resource) = kept.resource.take() {
                        native_released.push(resource);
                    }
                }
            }
            // Clear owned texture slots before the range is reusable. The
            // recording owns a separate pin until its completion/reset.
            for (offset, taken) in slots.iter().enumerate() {
                if !*taken { continue; }
                let index = first + offset as u32;
                let mut kept = self.kept[index as usize].lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pin) = kept.texture.take() {
                    null_view(self.at(index));
                    self.put(index);
                    self.clear_twin(index);
                    self.write_stride(index, 0);
                    self.made.set_serial(index, 0);
                    // This slot is no longer referenced by its recording.
                    // Still defer release at the existing completion boundary.
                    texture_released.push((kept.resource.take(), pin));
                }
            }
            let given = slots.iter().filter(|taken| **taken).count() as u32;
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            slots.fill(false);
        }
        drop(guard);
        // Retire outside the allocator lock; keep the host's conservative
        // completion boundary in addition to the list's own range reference.
        if !released.is_empty() {
            crate::host::retire(released);
        }
        if !native_released.is_empty() {
            crate::host::retire(native_released);
        }
        if !texture_released.is_empty() {
            crate::host::retire(texture_released);
        }
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) -> Result<Option<u64>, ()> {
        if !self.writable_slot(index) || !ordinary_view_available(view) { return Err(()); }
        let made = make_twinned_capture(view, self.at(index), self.twin(index));
        if reserved_view_refused(view) { return Err(()); }
        let (kept, serial, pin) = match made {
            Some((kept, serial, pin)) => (Some(kept), serial, pin),
            None => (None, None, None),
        };
        if kept.is_none() {
            null_for(view, self.at(index));
        }
        self.put(index);
        self.twin_made(index, kept.is_some() && twinned(view));
        self.write_stride(index, if kept.is_some() { view_stride_word(view) } else { 0 });
        self.keep_texture(index, kept.flatten(), pin);
        Ok(serial)
    }

    /// Build and retain the exact buffer that the private slot actually
    /// names. Never refresh or publish via a second address lookup.
    pub(crate) fn make_ordered_buffer_at(
        &self, index: u32, view: &View, words: [u32; 3],
        expected: Option<&std::sync::Arc<crate::resource::NativeTitleBuffer>>,
    ) -> Option<std::sync::Arc<OrderedBufferBinding>> {
        if !self.writable_slot(index) { return None; }
        let (base, width) = ordered_buffer_extent(view)?;
        let explicit = match view {
            View::Shader(resource, _) | View::Unordered(resource, _, _) => Some(*resource),
            _ => None,
        };
        let (shadow, owner) = if let Some(resource) = explicit {
            let shadow = explicit_buffer_shadow(resource, base, width)?;
            if !crate::shadow::pin_copy_endpoint(resource, base, base, width, &shadow) { return None; }
            (shadow, BufferResourceOwner(resource))
        } else {
            let (key, owner) = pin_placed_buffer_owner(base, width)?;
            let shadow = crate::shadow::find_bound(Some(key), base, width, false)?;
            (shadow, owner)
        };
        // Taking the reference must not silently acquire a replacement
        // Resource at the old pointer, or a newer direct allocation.
        if !ordered_buffer_record_current(view, words, expected)
            || expected.is_some_and(|expected| !shadow.native_owner_matches(expected))
            || explicit.is_none() && expected.is_none() && shadow.direct_title()
        {
            return None;
        }
        match crate::resource::native_title_lease(base, width) {
            crate::resource::NativeRange::Owned(owner, _) if shadow.native_owner_matches(&owner) => (),
            crate::resource::NativeRange::Unknown if !shadow.direct_title() => (),
            _ => return None,
        }
        if shadow.in_place() && !shadow.ordered_shared() { return None; }
        let at = self.at(index);
        let twin = self.twin(index);
        let binding = match view {
            View::Shader(_, Some(desc)) =>
                buffer_srv_bound(base, width, srv_desc(desc), at, twin, shadow, true, true)?,
            View::Unordered(_, 0, Some(desc)) =>
                buffer_uav_bound(base, width, uav_desc(desc), at, twin, shadow, true, true)?,
            View::Placed(unordered, _, desc) => {
                let desc = desc[..10].try_into().ok()?;
                if *unordered {
                    buffer_uav_bound(base, width, uav_desc(desc), at, twin, shadow, true, true)?
                } else {
                    buffer_srv_bound(base, width, srv_desc(desc), at, twin, shadow, true, true)?
                }
            }
            _ => return None,
        };
        self.put(index);
        self.twin_made(index, twinned(view));
        self.write_stride(index, view_stride_word(view));
        self.keep_texture(index, Some(binding.shadow.buffer.clone()), None);
        Some(std::sync::Arc::new(OrderedBufferBinding { binding, _owner: owner }))
    }

    /// Inspect and validate every replacement before touching any slot.
    /// The already-paired ordinary generation is sufficient; do not invoke
    /// generic host_copy admission or drop sparse ownership to request it.
    pub(crate) fn plan_ordinary_in_span(
        &self,
        first: u32,
        count: u32,
        version: u64,
        serial: u64,
        resource: usize,
        ordinary: &std::sync::Arc<crate::resource::HostTexture>,
    ) -> Result<Vec<OrdinarySpanSlot>, ()> {
        if !self.private_span_current(first, count, version) {
            return Err(());
        }
        let end = first.checked_add(count).ok_or(())?;
        let mut slots = Vec::new();
        for index in first..end {
            let owner = self.kept.get(index as usize).ok_or(())?
                .lock().unwrap_or_else(|e| e.into_inner());
            if !owner.texture.as_ref().is_some_and(|pin| pin.sparse() && pin.serial() == serial) {
                continue;
            }
            let pin = owner.texture.as_ref().expect("matching sparse pin").clone();
            use windows::core::Interface;
            if pin.resource != resource
                || !owner.resource.as_ref().is_some_and(|native| native.as_raw() == pin.copy.texture.as_raw()) {
                return Err(());
            }
            drop(owner);
            let desc = pin.ordinary_fallback_desc(ordinary).ok_or(())?;
            slots.try_reserve(1).map_err(|_| ())?;
            let new = std::sync::Arc::new(TextureDescriptorPin {
                copy: ordinary.clone(), resource: pin.resource, _identity: None,
                desc: pin.desc, range: None, pending: None, requested: 0, single_native: false,
            });
            slots.push(OrdinarySpanSlot { index, old: pin, new, desc });
        }
        Ok(slots)
    }

    /// Inspect every sparse slot in the sealed occurrence, not merely
    /// pending placeholders. Native identity and slot ownership must
    /// match the recording ledger even when no rewrite was necessary.
    pub(crate) fn sparse_slots_in_span(&self, first: u32, count: u32, version: u64)
        -> Option<Vec<(u32, std::sync::Arc<TextureDescriptorPin>)>> {
        use windows::core::Interface;
        if !self.private_span_current(first, count, version) { return None; }
        let mut slots = Vec::new();
        for index in first..first.checked_add(count)? {
            let owner = self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pin) = owner.texture.as_ref().filter(|pin| pin.sparse()) {
                if pin.pending() || !owner.resource.as_ref().is_some_and(|native| native.as_raw() == pin.copy.texture.as_raw()) {
                    return None;
                }
                slots.try_reserve(1).ok()?;
                slots.push((index, pin.clone()));
            }
        }
        Some(slots)
    }

    /// Acquire all replacement sampleable leases before any null
    /// placeholder becomes a real SRV. The old demand remains held.
    pub(crate) fn plan_pending_in_span(&self, first: u32, count: u32, version: u64)
        -> Option<Vec<PendingSpanSlot>> {
        use windows::core::Interface;
        if !self.private_span_current(first, count, version) { return None; }
        let mut slots = Vec::new();
        for index in first..first.checked_add(count)? {
            let old = {
                let owner = self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner());
                let Some(pin) = owner.texture.as_ref().filter(|pin| pin.pending()) else { continue; };
                if !owner.resource.as_ref().is_some_and(|native| native.as_raw() == pin.copy.texture.as_raw()) {
                    return None;
                }
                pin.clone()
            };
            // Source validation happens on the complete plan's new
            // sampleable groups. The old demand still has to name this
            // exact native owner and view before acquiring a new lease.
            if !old.exact_read_lease() { return None; }
            let copy = old.copy();
            let tiled = copy.tiled.as_ref()?;
            let range = tiled.pin_sampleable(old.requested)?;
            let identity = crate::resource::pin_texture_identity_live(old.resource())?;
            let mut desc = old.desc.as_ref().map(srv_desc);
            let shape = crate::resource::single_native_view_shape(old.resource())?;
            let own = unsafe { copy.texture.GetDesc() };
            if !fits(&copy.texture, desc.as_mut().map(|d| &mut d.Format), false)
                || !fallback_srv_geometry(&shape, &own, desc.as_ref(), old.requested)
                || !range.belongs_to(tiled)
                || !private_srv_lease(old.requested, range.mask(), tiled.every_level()) { return None; }
            let new = std::sync::Arc::new(TextureDescriptorPin {
                copy, resource: old.resource, _identity: Some(identity), desc: old.desc,
                range: Some(range), pending: None, requested: old.requested, single_native: true,
            });
            if !new.exact_read_lease() { return None; }
            slots.try_reserve(1).ok()?;
            slots.push(PendingSpanSlot { index, old, new, desc });
        }
        Some(slots)
    }

    /// Structural preflight for an entire sealed occurrence. Source
    /// currency is checked separately across all new leases before any
    /// descriptor is written and again at the actual send boundary.
    pub(crate) fn validate_pending_in_span(&self, first: u32, count: u32, version: u64,
        slots: &[PendingSpanSlot]) -> bool {
        use windows::core::Interface;
        let Some(end) = first.checked_add(count) else { return false; };
        if !self.private_span_current(first, count, version) { return false; }
        slots.iter().all(|slot| slot.index >= first && slot.index < end
            && slot.old.pending() && !slot.new.pending() && slot.new.single_native()
            && slot.old.resource == slot.new.resource && slot.old.desc == slot.new.desc
            && slot.old.requested == slot.new.requested
            && std::sync::Arc::ptr_eq(&slot.old.copy, &slot.new.copy)
            && self.kept.get(slot.index as usize).is_some_and(|owner| {
                let owner = owner.lock().unwrap_or_else(|e| e.into_inner());
                owner.texture.as_ref().is_some_and(|pin| std::sync::Arc::ptr_eq(pin, &slot.old))
                    && owner.resource.as_ref().is_some_and(|native|
                        native.as_raw() == slot.old.copy.texture.as_raw())
            }))
    }

    pub(crate) fn promote_pending_in_span(&self, first: u32, count: u32, version: u64,
        slots: &[PendingSpanSlot]) -> bool {
        if !self.validate_pending_in_span(first, count, version, slots) { return false; }
        let Some(host) = host() else { return false; };
        for slot in slots {
            let mut owner = self.kept[slot.index as usize].lock().unwrap_or_else(|e| e.into_inner());
            // The exact private span is exclusively owned by this
            // settled recording; no prior occurrence is in flight.
            unsafe { host.device.CreateShaderResourceView(&slot.new.copy.texture,
                slot.desc.as_ref().map(std::ptr::from_ref), self.at(slot.index)); }
            self.put(slot.index);
            self.twin_made(slot.index, false);
            self.write_stride(slot.index, view_stride_word(&View::Shader(slot.new.resource, slot.new.desc)));
            owner.texture = Some(slot.new.clone());
        }
        true
    }

    /// Validate every planned slot without modifying its native descriptor.
    /// The caller retains the sealed recording and all old/new owners.
    pub(crate) fn validate_ordinary_in_span(
        &self,
        first: u32,
        count: u32,
        version: u64,
        slots: &[OrdinarySpanSlot],
        ordinary: &std::sync::Arc<crate::resource::HostTexture>,
    ) -> Result<(), ()> {
        if !self.private_span_current(first, count, version) {
            return Err(());
        }
        let end = first.checked_add(count).ok_or(())?;
        use windows::core::Interface;
        // All slots were inspected while this recording owned their
        // immutable reservation. Recheck exact slot ownership before
        // changing any descriptor in this span.
        for slot in slots {
            if slot.index < first || slot.index >= end || !std::sync::Arc::ptr_eq(&slot.new.copy, ordinary) {
                return Err(());
            }
            let owner = self.kept.get(slot.index as usize).ok_or(())?
                .lock().unwrap_or_else(|e| e.into_inner());
            if !owner.texture.as_ref().is_some_and(|pin| std::sync::Arc::ptr_eq(pin, &slot.old))
                || !owner.resource.as_ref().is_some_and(|native| native.as_raw() == slot.old.copy.texture.as_raw()) {
                return Err(());
            }
        }
        Ok(())
    }

    pub(crate) fn rewrite_ordinary_in_span(
        &self, first: u32, count: u32, version: u64,
        slots: &[OrdinarySpanSlot], ordinary: &std::sync::Arc<crate::resource::HostTexture>,
    ) -> Result<(), ()> {
        self.validate_ordinary_in_span(first, count, version, slots, ordinary)?;
        let device = &host().ok_or(())?.device;
        for OrdinarySpanSlot { index, old, new, desc } in slots {
            let index = *index;
            let view = View::Shader(old.resource, old.desc);
            // The paired guest lease belongs to the owning recording's
            // required prelude. Previous occurrences have landed before
            // this rewrite; no other recording can use this private slot.
            let retired = {
                let mut owner = self.kept[index as usize].lock().unwrap_or_else(|e| e.into_inner());
                // SAFETY: exact full native resource and a validated SRV in
                // this recording's sealed dynamic span.
                unsafe { device.CreateShaderResourceView(&ordinary.texture,
                    desc.as_ref().map(std::ptr::from_ref), self.at(index)); }
                self.put(index);
                self.twin_made(index, false);
                self.write_stride(index, view_stride_word(&view));
                std::mem::replace(&mut *owner, SlotOwner {
                    resource: Some(ordinary.texture.clone()), texture: Some(new.clone()),
                })
            };
            drop(retired);
        }
        Ok(())
    }

    /// Makes a dynamic SRV slot from a sparse texture only when the shader
    /// supplied a complete static-table read proof. The gate remains closed
    /// until required-refresh failure and ordinary-generation fallback are
    /// fully handled by list submission.
    pub(crate) fn make_sparse_at(&self, index: u32, view: &View) -> Result<Option<u64>, ()> {
        if !reserved_view_admission()
            || !crate::tiles::sparse_policy_enabled()
            || index < self.count
            || !self.writable_slot(index)
            || !matches!(view, View::Shader(..))
            || twinned(view)
        {
            return Err(());
        }
        let Some((kept, serial, pin)) = make_single_native_capture_for(view, self.at(index))
            .or_else(|| make_sparse_capture_for(view, self.at(index))) else {
            return Err(());
        };
        let resource = Some(kept);
        self.put(index);
        self.twin_made(index, false);
        self.write_stride(index, view_stride_word(view));
        self.keep_texture(index, resource.flatten(), pin);
        Ok(serial)
    }

    /// Abandon a sparse descriptor constructed for a private table which
    /// has never been bound or sealed. Unlike replacing a published slot,
    /// this owner has no GPU consumer and needs no retirement delay.
    pub(crate) fn clear_unbound_sparse_at(&self, index: u32) {
        if index < self.count || !self.writable_slot(index) {
            return;
        }
        let Some(slot) = self.kept.get(index as usize) else { return; };
        let old = {
            let mut owner = slot.lock().unwrap_or_else(|e| e.into_inner());
            if !owner.texture.as_ref().is_some_and(|pin| pin.sparse()) {
                return;
            }
            null_view(self.at(index));
            self.put(index);
            self.clear_twin(index);
            self.write_stride(index, 0);
            self.made.set_serial(index, 0);
            std::mem::take(&mut *owner)
        };
        // The pin's final guest Release may invalidate descriptor records.
        drop(old);
    }

    /// Makes slot `index` (a dynamic one) the view the record `words` names,
    /// from this thread's descriptor of it if the recording `recording` has
    /// made one, else as [`HostHeap::make_at`] does, and keeps that
    /// ([`ListViews`]). What is known of the record in this recording;
    /// `None` (the slot is not made): not a view kept so.
    pub(crate) fn make_listed(&self, recording: u64, words: [u32; 3], index: u32) -> Option<Listed> {
        if self.sampler || !self.writable_slot(index) {
            return None;
        }
        LIST_VIEWS.with(|views| {
            let mut views = views.borrow_mut();
            if views.is_none() {
                *views = Some(ListViews::new()?);
            }
            let views = views.as_mut()?;
            if views.recording != recording {
                views.recording = recording;
                views.made.clear();
            }
            let twins = self.twins.get(index as usize).is_some();
            // The cached record is a copy, not a lease on the guest
            // resource registry. A freed object can recycle its entry
            // and address while this thread's CPU descriptor still exists.
            let current = super::view_record(words)?;
            if !ordinary_view_available(&current) { return None; }
            if !views.made.contains_key(&words) {
                let view = current.clone();
                let at = 2 * views.made.len() as u32;
                // (A constant buffer's bytes are copied for each draw.)
                if at >= ListViews::SLOTS || matches!(view, View::Constant(..)) {
                    return None;
                }
                let twin = twinned(&view);
                let (kept, serial, pin) = make_twinned_capture(&view, views.slot(at), Some(views.slot(at + 1)))?;
                if !list_local_descriptor_matches(serial, descriptor_serial(&view)) {
                    return None;
                }
                let stride_word = view_stride_word(&view);
                let listed = Listed {
                    kind: crate::draw::view_kind(&view),
                    texture: is_texture_view(&view),
                    serial,
                    ready: (0, 0, false),
                    tabled: None,
                };
                views.made.insert(words, ListView { view, at, twin, stride_word, kept, pin, listed });
            }
            let made = &views.made[&words];
            if made.view != current
                || !list_local_descriptor_matches(made.listed.serial, descriptor_serial(&current))
                || !cached_view_owner_matches(&current, made.kept.as_ref(), made.pin.as_deref())
            {
                // The native resource was replaced after this list-local
                // descriptor was cached. Let the caller make a fresh
                // dynamic descriptor instead of copying the stale one.
                return None;
            }
            self.copy_from(index, views.slot(made.at));
            if made.twin && twins {
                self.copy_from(self.raw + index, views.slot(made.at + 1));
                self.twins[index as usize].store(true, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.clear_twin(index);
            }
            self.write_stride(index, made.stride_word);
            self.keep_texture(index, made.kept.clone(), made.pin.clone());
            Some(made.listed)
        })
    }

    /// As [`HostHeap::copy_to`], from the slot `from`, which the card does not
    /// see.
    fn copy_from(&self, to: u32, from: D3D12_CPU_DESCRIPTOR_HANDLE) {
        if !allocatable_descriptor(self.count, self.dynamic, self.raw, to) { return; }
        self.forget_buffer_binding(to);
        self.forget_card_constant(to);
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let Some(host) = host() else { return };
        // SAFETY: a slot of our heap, and one of this thread's heap.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if !self.writable_slot(index) { return; }
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.at(index));
            self.put(index);
            self.write_stride(index, 0);
        }
        self.made.set_serial(index, 0);
        self.clear_twin(index);
        self.keep(index, None);
    }

    pub(crate) fn make_null_like(&self, index: u32, view: &View) {
        if !self.writable_slot(index) { return; }
        null_for(view, self.at(index));
        self.put(index);
        self.write_stride(index, 0);
        self.clear_twin(index);
        self.keep(index, None);
        self.made.set_serial(index, 0);
    }

    /// Where the raw twin of slot `index` is made.
    fn twin(&self, index: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        (index < self.twins.len() as u32).then(|| staged(self.sampler, 1).unwrap_or_else(|| self.cpu(self.raw + index)))
    }

    /// The raw twin of slot `index` was made by this thread ([`make_twinned`]),
    /// or is a null view if it was not.
    fn twin_made(&self, index: u32, made: bool) {
        if !made {
            return self.clear_twin(index);
        }
        if let Some(shown) = self.twins.get(index as usize) {
            self.put_twin(index);
            shown.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The raw twin of slot `index` is a null view again.
    fn clear_twin(&self, index: u32) {
        self.forget_card_constant(index);
        if let Some(made) = self.twins.get(index as usize)
            && made.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            null_buffer_view(self.at(self.raw + index));
            self.put(self.raw + index);
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        self.keep_with_upload(index, resource, None);
    }

    fn keep_with_upload(&self, index: u32, resource: Option<ID3D12Resource>, upload: Option<std::sync::Arc<crate::host::UploadReservation>>) {
        self.keep_owned(index, resource, upload, None);
    }

    fn keep_texture(&self, index: u32, resource: Option<ID3D12Resource>, texture: Option<std::sync::Arc<TextureDescriptorPin>>) {
        self.keep_owned(index, resource, None, texture);
    }

    fn keep_owned(&self, index: u32, resource: Option<ID3D12Resource>, upload: Option<std::sync::Arc<crate::host::UploadReservation>>, texture: Option<std::sync::Arc<TextureDescriptorPin>>) {
        let Some(slot) = self.kept.get(index as usize) else {
            return;
        };
        let old = {
            use windows::core::Interface;
            let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            // Two different suballocations may have the same resource.
            // Update range ownership even when the COM pointer is unchanged.
            let ranges = if upload.is_some() {
                Some(self.upload_ranges.get_or_init(Default::default))
            } else {
                self.upload_ranges.get()
            };
            let old_range = ranges.and_then(|ranges| {
                let mut ranges = ranges.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(upload) = upload {
                    ranges.insert(index, upload)
                } else {
                    ranges.remove(&index)
                }
            });
            // The same again: nothing to retire.
            let old_resource = if slot.resource.as_ref().map(Interface::as_raw) == resource.as_ref().map(Interface::as_raw) {
                None
            } else {
                std::mem::replace(&mut slot.resource, resource)
            };
            let old_texture = std::mem::replace(&mut slot.texture, texture);
            (old_resource, old_range, old_texture)
        };
        if index < self.count {
            if old.0.is_some() || old.1.is_some() || old.2.is_some() {
                let owner = std::sync::Arc::new(SharedSlotOwner {
                    _resource: old.0, _upload: old.1, _texture: old.2,
                });
                self.shared_uses.displace(owner.clone());
                // Preserve the existing submitted/queued retirement
                // boundary as well as the earlier unsubmitted recording.
                crate::host::retire(owner);
            }
            return;
        }
        // A running submission may still read the old resource through
        // this slot.
        if let Some(old) = old.0 {
            crate::host::retire_resource(old);
        }
        if let Some(old) = old.1 {
            crate::host::retire(old);
        }
        if let Some(old) = old.2 {
            crate::host::retire(old);
        }
    }

    /// What slot `index` views.
    fn kept_in(&self, index: u32) -> Option<ID3D12Resource> {
        self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner()).resource.clone()
    }

    /// The actual owned texture behind the slot, never a fresh resource
    /// lookup standing in for the descriptor's recorded native identity.
    pub(crate) fn texture_pin(&self, index: u32, view: &View) -> Option<std::sync::Arc<TextureDescriptorPin>> {
        let pin = self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner()).texture.clone()?;
        pin.current(view).then_some(pin)
    }

    /// A pending descriptor can only transfer into a fresh private span.
    /// It cannot be reused by ordinary, cached or shared table consumers.
    pub(crate) fn private_sparse_texture_pin(&self, index: u32, view: &View) -> Option<std::sync::Arc<TextureDescriptorPin>> {
        if index < self.count || !self.writable_slot(index) { return None; }
        let pin = self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner()).texture.clone()?;
        (pin.sparse() && pin.private_recording_current(view)).then_some(pin)
    }

    /// Reuse only when the copied descriptor still names the current
    /// native owner, including ordinary buffers whose address record can
    /// remain unchanged across replacement of the shadow allocation.
    pub(crate) fn cached_slot_current(&self, index: u32, words: [u32; 3]) -> bool {
        let Some(view) = super::view_record(words) else {
            // Non-record slots are deliberately null; expired records
            // must not reuse a previously valid descriptor.
            return words[0] != VIEW_TAG;
        };
        if matches!(view, View::Constant(..)) {
            // A list's own constant scratch reservation is independent
            // of the title address and refreshed at submission.
            return true;
        }
        let Some(slot) = self.kept.get(index as usize) else { return false };
        let (resource, pin) = {
            let slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            (slot.resource.clone(), slot.texture.clone())
        };
        cached_view_owner_matches(&view, resource.as_ref(), pin.as_deref())
    }

    /// A shared table slot must still describe the same guest record.
    pub(crate) fn static_texture_pin(&self, index: u32, handle: u64, view: &View) -> Option<std::sync::Arc<TextureDescriptorPin>> {
        let key = record_key(handle);
        let _held = self.made.lock(index);
        let pin = self.texture_pin(index, view)?;
        (super::view(handle).as_ref() == Some(view)
            && descriptor_identity_matches(self.made.get(index)?, key, self.made.get_serial(index), Some(pin.serial()))
            && record_key(handle) == key).then_some(pin)
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        if !self.writable_slot(index) { return; }
        let Some(host) = host() else { return };
        let Some(range) = raw_view_range(buffer, offset, len, &RAW_SRV_CUTS) else {
            self.null_raw_at(index);
            return;
        };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.at(index))
        };
        self.put(index);
        // (Bound by its handle, not read by index.)
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        if !self.writable_slot(index) { return; }
        null_buffer_view(self.at(index));
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        if !self.writable_slot(index) { return; }
        let Some(host) = host() else { return };
        let Some(range) = raw_view_range(buffer, offset, len, &RAW_UAV_CUTS) else {
            self.null_raw_uav_at(index);
            return;
        };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 1);
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        if !self.writable_slot(index) { return; }
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.at(index),
            )
        };
        self.put(index);
        self.clear_twin(index);
        self.write_stride(index, 0);
        self.keep(index, None);
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart().ptr };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory, `size` bytes at `gpu` of `buffer`, which the slot holds.
    ///
    /// The list holds it too, until it is reset; the slot shows it until it
    /// is made again, and a shader that picks the slot by an index it
    /// computes from wrong data reads it through there. The list's scratch
    /// chunks go back to the pool and are freed past its limit: session n02
    /// lost the device to a page fault in the memory of three freed ones.
    /// `VICTORY_SLOT_HOLDS=0`: only the list holds it, as before.
    pub(crate) fn constant_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) {
        self.constant_at_with_upload(index, buffer, gpu, size, None);
    }

    pub(crate) fn constant_at_with_upload(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32, upload: Option<std::sync::Arc<crate::host::UploadReservation>>) {
        static HOLDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let holds = *HOLDS.get_or_init(|| std::env::var_os("VICTORY_SLOT_HOLDS").is_none_or(|v| v != "0"));
        self.constant_at_owned(index, buffer, gpu, size, upload, holds);
    }

    /// The ordinary CPU fill remains authoritative unless a complete,
    /// exclusive, aligned dynamic slot claim can be captured.
    pub(crate) fn recorded_constant_at(&self, heap: usize, index: u32, buffer: &ID3D12Resource, gpu: u64,
        size: u32, upload: Option<std::sync::Arc<crate::host::UploadReservation>>) -> Option<std::sync::Arc<CardConstantSlot>> {
        if !crate::host::card_constant_slots() || !size.is_multiple_of(256) || size == 0 {
            self.constant_at_with_upload(index, buffer, gpu, size, upload);
            return None;
        }
        let slots = self.next.lock().unwrap_or_else(|e| e.into_inner());
        if !self.card_slot_allocated(&slots.1, index) || !Self::card_constant_extent(buffer, gpu, size) {
            drop(slots);
            self.constant_at_with_upload(index, buffer, gpu, size, upload);
            return None;
        }
        if !self.constant_at_owned(index, buffer, gpu, size, upload.clone(), true) { return None; }
        let slot = std::sync::Arc::new(CardConstantSlot {
            heap, heap_id: self.id, index, size, original: buffer.clone(), gpu, upload,
        });
        self.card_constant_slots.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner()).set(index, &slot, false);
        Some(slot)
    }

    fn card_constant_extent(buffer: &ID3D12Resource, gpu: u64, size: u32) -> bool {
        // SAFETY: the exact native resource is held by the recording.
        let (base, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
        native_constant_extent(base, width, gpu, size)
    }

    fn card_slot_allocated(&self, slots: &[bool], index: u32) -> bool {
        !self.sampler && index.checked_sub(self.count).and_then(|at| slots.get(at as usize)) == Some(&true)
            && self.writable_slot(index)
    }

    fn card_claim_current(&self, slots: &[bool], slot: &std::sync::Arc<CardConstantSlot>, patched: bool) -> bool {
        self.id == slot.heap_id && self.card_slot_allocated(slots, slot.index)
            && self.card_constant_slots.get().is_some_and(|claims|
                claims.lock().unwrap_or_else(|e| e.into_inner()).current(slot.index, slot, patched))
    }

    pub(crate) fn preflight_card_constant(&self, slot: &std::sync::Arc<CardConstantSlot>, buffer: &ID3D12Resource, gpu: u64) -> bool {
        let slots = self.next.lock().unwrap_or_else(|e| e.into_inner());
        self.card_claim_current(&slots.1, slot, false) && Self::card_constant_extent(buffer, gpu, slot.size)
    }

    /// Apply only the same live recording claim; the allocation lock
    /// prevents concurrent retirement/reuse. The move-owned recording
    /// excludes another legitimate writer to this dynamic slot.
    pub(crate) fn rewrite_card_constant(&self, slot: &std::sync::Arc<CardConstantSlot>,
        replacement: Option<(&ID3D12Resource, u64)>) -> bool {
        let slots = self.next.lock().unwrap_or_else(|e| e.into_inner());
        if !self.card_claim_current(&slots.1, slot, replacement.is_none()) { return false; }
        let (buffer, gpu, upload) = match replacement {
            Some((buffer, gpu)) => (buffer, gpu, None),
            None => (&slot.original, slot.gpu, slot.upload.clone()),
        };
        if !Self::card_constant_extent(buffer, gpu, slot.size)
            || !self.constant_at_owned(slot.index, buffer, gpu, slot.size, upload, true) { return false; }
        self.card_constant_slots.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner()).set(slot.index, slot, replacement.is_some());
        true
    }

    fn forget_card_constant(&self, index: u32) {
        if let Some(claims) = self.card_constant_slots.get() {
            claims.lock().unwrap_or_else(|e| e.into_inner()).remove(index);
        }
    }

    /// Section-backed/dedicated copies are never allowed to outlive their
    /// slot's retained native resource. The legacy scratch opt-out is not
    /// permission to drop these owners.
    pub(crate) fn section_constant_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) {
        self.constant_at_owned(index, buffer, gpu, size, None, true);
    }

    pub(crate) fn native_constant_at(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32) -> bool {
        if self.sampler || !self.writable_slot(index) || host().is_none() { return false; }
        let Some(at) = index.checked_sub(self.count) else { return false; };
        // SAFETY: the caller holds this exact host resource.
        let (base, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
        if !native_constant_extent(base, width, gpu, size) { return false; }
        // Serialize against releasing this dynamic allocation. A table
        // cannot publish into a title slot or an unreserved dynamic slot.
        let guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        if guard.1.get(at as usize) != Some(&true) { return false; }
        let mut native = self.native_constant_slots.lock().unwrap_or_else(|e| e.into_inner());
        // Never rewrite an earlier recording's GPU snapshot.
        if !native.insert(index) { return false; }
        if self.constant_at_owned(index, buffer, gpu, size, None, true) { return true; }
        native.remove(&index);
        false
    }

    fn constant_at_owned(&self, index: u32, buffer: &ID3D12Resource, gpu: u64, size: u32, upload: Option<std::sync::Arc<crate::host::UploadReservation>>, holds: bool) -> bool {
        if !self.writable_slot(index) { return false; }
        let Some(host) = host() else { return false };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: constant_bytes(size),
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.at(index))
        };
        self.put(index);
        // A program that reads it as raw bytes reads its twin.
        let twin = self.twin(index).filter(|_| desc.SizeInBytes > 0);
        if let Some(twin) = twin {
            // SAFETY: a live buffer that holds the range.
            let first = (gpu - unsafe { buffer.GetGPUVirtualAddress() }) / 4;
            let raw = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: first,
                        NumElements: desc.SizeInBytes / 4,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            // SAFETY: as above, and a slot of our heaps.
            unsafe { host.device.CreateShaderResourceView(buffer, Some(&raw), twin) };
        }
        self.twin_made(index, twin.is_some());
        self.write_stride(index, 0);
        // After the descriptor: what it showed is let go when nothing shows
        // it any more.
        self.keep_with_upload(index, holds.then(|| buffer.clone()), upload);
        true
    }

    /// Where a descriptor for slot `index` is made, then [`HostHeap::put`]:
    /// a slot of this thread's in a heap the card does not see
    /// ([`staged`]), or the slot itself.
    fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        staged(self.sampler, 0).unwrap_or_else(|| self.cpu(index))
    }

    /// The descriptor this thread made last ([`HostHeap::at`]) goes to slot
    /// `index`.
    fn put(&self, index: u32) {
        self.forget_buffer_binding(index);
        self.forget_card_constant(index);
        self.copy_to(index, 0);
    }

    fn forget_buffer_binding(&self, index: u32) {
        if index < self.count
            && let Some(bindings) = self.buffer_bindings.get()
            && bindings.lock().unwrap_or_else(|e| e.into_inner()).remove(&index).is_some()
        {
            self.changed.put(index);
        }
    }

    /// The raw twin this thread made last goes to that of slot `index`.
    fn put_twin(&self, index: u32) {
        self.forget_card_constant(index);
        if self.twin(index).is_some() {
            self.copy_to(self.raw + index, 1);
        }
    }

    fn copy_to(&self, to: u32, which: u32) {
        if !allocatable_descriptor(self.count, self.dynamic, self.raw, to) { return; }
        #[cfg(feature = "diagnostics")]
        if let Some(written) = self.written.get(to as usize) {
            written.store(crate::host::coarse_ms() as u32, std::sync::atomic::Ordering::Relaxed);
        }
        let (Some(from), Some(host)) = (staged(self.sampler, which), host()) else {
            return; // made in place
        };
        let kind = if self.sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        // SAFETY: a slot of our heap, and one of this thread's heap slots.
        unsafe { host.device.CopyDescriptorsSimple(1, self.cpu(to), from, kind) };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// The records last seen of the title's heap, `step` bytes each, held for
    /// threads that compare what they read of its changed pages beside one
    /// another ([`Copied::changes`]; `super::sync_heaps`: the title copies
    /// records into its heap as bytes).
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    pub(crate) fn copied_begin(&self, step: usize) -> Copied<'_> {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        if copied.is_empty() {
            // Nothing there: a slot never looked at that holds nothing is
            // as it was.
            copied.resize(self.count as usize * step, 0);
        }
        let (at, len) = (copied.as_mut_ptr(), copied.len());
        Copied { at, len, step, _held: copied }
    }

    /// Whether new records of draws' tables are left to the draws
    /// (`VICTORY_HEAP_SYNC=all`: every new record is mirrored at once, as
    /// it first was).
    ///
    /// The title builds each draw's tables in its heap by copying records
    /// there as bytes: 60,000 to 210,000 a frame in its world (session
    /// play-1125-0127), 0.9 microseconds each on the submitting thread and
    /// 1.4 more in the buffer pass they were all handed to, 120 to 600 ms
    /// of every frame, and the draws make what they read of them anyway.
    pub(crate) fn copied_waits(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "all"))
    }

    /// Whether a draw read title slot `index` through a table within the
    /// last few frames before `frame` ([`HostHeap::tabled`]): what it holds
    /// is such a draw's to make.
    pub(crate) fn copied_tabled(&self, index: u32, frame: u64) -> bool {
        if !self.copied_waits() {
            return false;
        }
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        stamp != 0 && now.wrapping_sub(stamp) & !TABLED_READ <= COPIED_FRAMES
    }

    /// New records the title copied into slots `slots` in `frame` wait for
    /// the draw that may read them through a table.
    pub(crate) fn copied_wait(&self, frame: u64, slots: Vec<u32>) {
        self.waiting.lock().unwrap_or_else(|e| e.into_inner()).push_back((frame, slots));
    }

    /// The slots that have waited long enough at `frame`
    /// ([`HostHeap::copied_wait`]), each once.
    pub(crate) fn copied_before(&self, frame: u64) -> Vec<u32> {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while waiting.front().is_some_and(|(written, _)| written + COPIED_GRACE <= frame) {
            out.extend(waiting.pop_front().into_iter().flat_map(|(_, slots)| slots));
        }
        drop(waiting);
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_record(index, handle, for_draw, None, false)
    }

    /// Immediate mirror of a checked descriptor transaction. The writer
    /// supplies the exact words it just published while pinning the heap.
    pub(super) fn mirror_snapshot(&self, index: u32, handle: u64, words: [u32; 3]) -> Option<View> {
        self.mirror_record(index, handle, false, Some(words), false)
    }

    /// Refresh the exact shadow used when creating this static buffer
    /// descriptor, never a second address lookup that could select a
    /// different allocation. This does not freeze the mutable heap.
    pub(crate) fn mirror_buffer(&self, index: u32, handle: u64) -> Option<(View, std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
        // SAFETY: the heap supplies the live title slot address.
        let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let view = self.mirror_record(index, handle, true, Some(words), true)?;
        if !ordered_buffer_view(&view) { return None; }
        let _made = self.made.lock(index);
        let key = record_key(handle);
        if key == 0 || self.made.get(index) != Some(key)
            || view_at(key as u32, (key >> 32) as u32).as_ref() != Some(&view)
        {
            self.changed.put(index);
            return None;
        }
        let (shadow, address, len) = {
            let bindings = self.buffer_bindings.get()?.lock().unwrap_or_else(|e| e.into_inner());
            bindings.get(&index)?.range(key)?
        };
        use windows::core::Interface;
        if self.kept_in(index).as_ref().map(Interface::as_raw) != Some(shadow.buffer.as_raw()) {
            #[cfg(feature = "diagnostics")]
            crate::draw::HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
            self.forget_buffer_binding(index);
            return None;
        }
        if shadow.offset_in(address).is_none() || shadow.left(address) < len || !shadow.ring_recording_current() {
            self.changed.put(index);
            return None;
        }
        Some((view, shadow, address, len))
    }

    fn buffer_binding_current(&self, index: u32, key: u64) -> bool {
        let owner = {
            let Some(bindings) = self.buffer_bindings.get() else { return false; };
            let bindings = bindings.lock().unwrap_or_else(|e| e.into_inner());
            let Some(binding) = bindings.get(&index).filter(|b| b.current(key)) else { return false; };
            if binding.range.is_none() { return true; }
            binding.range(key).map(|(shadow, _, _)| shadow)
        };
        owner.is_some_and(|shadow| shadow.ring_recording_current())
    }

    /// Check the incremental sweep cache against publication metadata
    /// in one lock acquisition. Drop old strong owners outside the lock.
    pub(crate) fn retain_buffer_ranges(&self, ranges: &mut crate::draw::HeapRanges<std::sync::Arc<crate::shadow::Shadow>>) {
        let removed = if let Some(bindings) = self.buffer_bindings.get() {
            let bindings = bindings.lock().unwrap_or_else(|e| e.into_inner());
            ranges.retain_removed(|index, (shadow, from, to)|
                bindings.get(&index).is_some_and(|binding| binding.matches(shadow, *from, *to)))
        } else {
            ranges.retain_removed(|_, _| false)
        };
        for (index, _) in &removed { self.changed.put(*index); }
        drop(removed);
        // Original ring publication can retire independently of descriptor
        // rewrites. Never carry a stale ring owner into a new refresh.
        let removed = ranges.retain_removed(|_, (shadow, _, _)| shadow.ring_recording_current());
        for (index, _) in &removed { self.changed.put(*index); }
        drop(removed);
    }

    fn mirror_record(&self, index: u32, handle: u64, for_draw: bool, snapshot: Option<[u32; 3]>, capture_buffer: bool) -> Option<View> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = snapshot.unwrap_or_else(|| unsafe { (handle as *const [u32; 3]).read_unaligned() });
        // A copied record may have been superseded while the writer
        // waited for the slot. Never use an old transaction to overwrite
        // a newer static descriptor. The new write's mirror/sweep owns it.
        if snapshot.is_some_and(|words| unsafe { (handle as *const [u32; 3]).read_unaligned() } != words) {
            return None;
        }
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag == VIEW_TAG
            && let Some(view) = view_at(i, generation)
            && reserved_view_refused(&view)
        {
            self.block_static(index);
            return Some(view);
        }
        // A quick hit must not bypass the pending/recovery gate merely
        // because this record was mirrored before its host-copy identity
        // changed. The locked path below repeats this check for races.
        if tag == VIEW_TAG
            && let Some(view) = view_at(i, generation)
            && deferred_ahead_view(&view)
        {
            self.show_later(index, handle, key, descriptor_candidate_serial(&view));
            self.retry_publication(index, handle, key);
            return Some(view);
        }
        // Made from this record, and nothing has changed it: most of the
        // asks, from five recording threads, behind one lock while another
        // held it to make a descriptor (15 % of a recording thread's time in
        // the opening, profile cpu-1).
        if tag == VIEW_TAG
            && quick_mirror()
            && !self.static_blocked(index)
            && self.quick.get(index as usize).is_some_and(|k| k.load(std::sync::atomic::Ordering::Acquire) == key)
            && let Some(view) = view_at(i, generation)
            && self.made.get_serial(index) == Some(descriptor_candidate_serial(&view).unwrap_or(0))
            && (!capture_buffer || !ordered_buffer_view(&view) || self.buffer_binding_current(index, key))
        {
            return Some(view);
        }
        let mut identity = None;
        let held = self.made.lock(index);
        if snapshot.is_some_and(|words| unsafe { (handle as *const [u32; 3]).read_unaligned() } != words) {
            return None;
        }
        let shown = self.made.get(index).unwrap_or(0);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if shown != 0 {
                self.quick_is(index, 0);
                self.made.set(index, 0);
                self.make_null(index);
                let _ = self.note_buffer(index, None, false);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer(index, None, false);
            }
            self.unblock_static(index);
            return None;
        };
        if reserved_view_refused(&view) {
            self.block_static(index);
            return Some(view);
        }
        let candidate_serial = descriptor_candidate_serial(&view).unwrap_or(0);
        if deferred_ahead_view(&view) {
            drop(held);
            self.show_later(index, handle, key, Some(candidate_serial));
            self.retry_publication(index, handle, key);
            return Some(view);
        }
        if shown != key || self.made.get_serial(index) != Some(candidate_serial) || self.static_blocked(index)
            || (capture_buffer && ordered_buffer_view(&view) && !self.buffer_binding_current(index, key))
        {
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held.
            // (When this slot's lock is let go: a lock at a time.)
            let stale = self.note_buffer_key(index, Some(&view), for_draw, key);
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            if later
                && keep_views()
                && let Some(old) = view_at(shown as u32, (shown >> 32) as u32)
            {
                let kin = kin(&old, &view);
                if kin == Kin::Same {
                    KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                // And of another texture that can stand for it
                // ([`keep_shown`]): black, then grey for a frame or two is
                // what popped.
                if is_texture_view(&old) {
                    let kept = kin.kept(keep_shown());
                    rewritten(kin, kept);
                    if kept {
                        drop(held);
                        self.unmake_stale(index, stale);
                        return Some(view);
                    }
                }
            }
            // A texture made while lists sent before it may still run: those
            // read this slot by index, and must not find it ([`show_new_later`]).
            // The slot shows what it showed (or the neutral texture), and the
            // new view when they have all run.
            if !later
                && !self.sampler
                && !self.static_blocked(index)
                && show_new_later()
                && is_texture_view(&view)
                && let Some(after) = begun_before(&view)
            {
                // Asked again (each draw that reads the slot, each pass)
                // while it waits: nothing more to do.
                let own = (self.id, index, key);
                if !NEW_PENDING.lock().unwrap_or_else(|e| e.into_inner()).insert(own) {
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                let old = view_at(shown as u32, (shown >> 32) as u32);
                let kept = old.is_some_and(|old| match kin(&old, &view) {
                    Kin::Same => true,
                    kin => kin.kept(keep_shown()),
                });
                if shown == 0 || !kept {
                    #[cfg(feature = "diagnostics")]
                    note_before(index, shown, "neutral, new texture");
                    self.quick_is(index, 0);
                    self.made.set(index, 0);
                    self.made.set_serial(index, 0);
                    let kept = neutral_for(&view, self.at(index));
                    self.put(index);
                    self.clear_twin(index);
                    self.keep(index, kept);
                }
                let late = Some(crate::frame::current());
                let flip = Flip { after, heap: self.id, index, handle, key, late, ahead_serial: None };
                FLIPS.lock().unwrap_or_else(|e| e.into_inner()).push(flip);
                NEW_LATER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                drop(held);
                self.unmake_stale(index, stale);
                return Some(view);
            }
            #[cfg(feature = "diagnostics")]
            if !self.sampler && is_texture_view(&view) {
                note_before(index, shown, if later { "null, waits" } else { "at once" });
            }
            self.quick_is(index, 0);
            self.forget_buffer_binding(index);
            let mut buffer = None;
            let made = if later {
                None
            } else {
                make_twinned_capture_buffer_for(&view, self.at(index), self.twin(index), None, true, false, &mut identity, &mut buffer)
            };
            let (kept, serial, pin) = match made {
                Some((kept, serial, pin)) => (Some(kept), serial, pin),
                None => (None, None, None),
            };
            if reserved_view_refused(&view) || (self.static_blocked(index) && kept.is_none()) {
                self.block_static(index);
                drop(held);
                self.retry_publication(index, handle, key);
                return Some(view);
            }
            if kept.is_none() && deferred_ahead_view(&view) {
                drop(held);
                self.show_later(index, handle, key, descriptor_candidate_serial(&view));
                self.retry_publication(index, handle, key);
                return Some(view);
            }
            self.made.set(index, if later { 0 } else { key });
            self.made.set_serial(index, if later { 0 } else { serial.unwrap_or(0) });
            if kept.is_none() && !self.sampler {
                null_for(&view, self.at(index));
            }
            if kept.is_some() || !self.sampler {
                self.put(index);
            }
            self.twin_made(index, kept.is_some() && twinned(&view));
            self.keep_texture(index, kept.flatten(), pin);
            if !later && ordered_buffer_view(&view) {
                // The slot's made lock protects this publication. A null
                // result is recorded too, so a refused descriptor is not
                // recreated on every sweep.
                self.buffer_bindings.get_or_init(Default::default).lock()
                    .unwrap_or_else(|e| e.into_inner()).insert(index, StaticBufferBinding::new(key,
                        buffer.as_ref().map(|b| (&b.shadow, b.address, b.len))));
            }
            self.unblock_static(index);
            self.quick_is(index, if later { 0 } else { key });
            drop(held);
            self.unmake_stale(index, stale);
        }
        Some(view)
    }

    /// Whether slot `index` was made from no record: what [`HostHeap::mirror`]
    /// would find before it did nothing for one that holds no view.
    pub(crate) fn shows_none(&self, index: u32) -> bool {
        self.made.get(index).unwrap_or(0) == 0
    }

    /// Slot `index` is made from record `key` and stays so (0: not). Under
    /// the lock of `made`.
    fn quick_is(&self, index: u32, key: u64) {
        if let Some(quick) = self.quick.get(index as usize) {
            quick.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.get(index).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let shown = self.kept_in(index)?;
        Some(windows::core::Interface::as_raw(&shown) == windows::core::Interface::as_raw(buffer))
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.queue(super::queue_site::OTHER);
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame { "now".to_string() } else { format!("@{}", w.due) },
                w.written,
                w.looks,
                w.mapped,
                w.checked.2 != 0
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Slots of this thread's own in heaps the card does not see, two of views
/// and two of samplers (`which` 0 or 1): descriptors are made there and
/// copied whole into the heaps it does see. Made in place they are seen half
/// written: an RX 7900 XTX saw a texture of no size in 4 % of its reads of
/// slots whose views a thread made over and over (the driver clears the
/// descriptor and fills it step by step), and none in 8,500 million with the
/// same descriptors copied, three times as fast
/// (`indirect::tests::descriptors_written_under_readers`). Title threads and
/// our passes rewrite slots while submissions run whose shaders pick them;
/// three device losses of 2026-11-25 (play-1125-0203, n02, n03) were reads of
/// memory no view names. `VICTORY_VIEW_COPY=0`: made in place, as before.
fn staged(sampler: bool, which: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    /// Threads at a time that have slots; more make views in place.
    const THREADS: u32 = 4096;
    struct Stage {
        starts: [usize; 2],
        steps: [usize; 2],
        _heaps: [ID3D12DescriptorHeap; 2],
    }
    // SAFETY: descriptor heaps are free-threaded; each thread has slots of
    // its own.
    unsafe impl Send for Stage {}
    // SAFETY: as above.
    unsafe impl Sync for Stage {}
    static STAGE: std::sync::OnceLock<Option<Stage>> = std::sync::OnceLock::new();
    /// Places given back, and how many were ever given out.
    static PLACES: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));
    struct Place(Option<u32>);
    impl Drop for Place {
        fn drop(&mut self) {
            if let Some(place) = self.0 {
                PLACES.lock().unwrap_or_else(|e| e.into_inner()).0.push(place);
            }
        }
    }
    thread_local! {
        static PLACE: Place = {
            let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
            Place(places.0.pop().or_else(|| {
                (places.1 < THREADS).then(|| {
                    places.1 += 1;
                    places.1 - 1
                })
            }))
        };
    }
    let stage = STAGE
        .get_or_init(|| {
            if std::env::var_os("VICTORY_VIEW_COPY").is_some_and(|v| v == "0") {
                return None;
            }
            let host = host()?;
            let make = |kind: D3D12_DESCRIPTOR_HEAP_TYPE| -> Option<ID3D12DescriptorHeap> {
                // SAFETY: plain heap creation.
                unsafe {
                    host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: 2 * THREADS,
                        ..Default::default()
                    })
                }
                .inspect_err(|e| tracing::warn!(error = %e, "no heap to make views in: they are made in place"))
                .ok()
            };
            let kinds = [D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER];
            let heaps = [make(kinds[0])?, make(kinds[1])?];
            // SAFETY: live heaps, plain queries.
            let (starts, steps) = unsafe {
                (
                    [0, 1].map(|i: usize| heaps[i].GetCPUDescriptorHandleForHeapStart().ptr),
                    kinds.map(|kind| host.device.GetDescriptorHandleIncrementSize(kind) as usize),
                )
            };
            Some(Stage { starts, steps, _heaps: heaps })
        })
        .as_ref()?;
    // (A thread that is ending has none any more.)
    let place = PLACE.try_with(|p| p.0).ok().flatten()?;
    let kind = usize::from(sampler);
    Some(D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: stage.starts[kind] + (2 * place + which) as usize * stage.steps[kind],
    })
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

/// Classifies a shader view without touching the guest Resource. A null
/// descriptor requests the resource's default view; texture resources still
/// need a lifetime lease before their descriptor/copy metadata is inspected.
fn shader_view_is_texture(desc: Option<[u32; 10]>) -> bool {
    desc.is_none_or(|words| (2..=10).contains(&words[1]))
}

/// A null resource or an address-only AS view is not a texture dependency.
/// The shape of a non-null SRV is independent of registry membership.
fn shader_texture_dependency(resource: usize, desc: Option<[u32; 10]>) -> bool {
    resource != 0 && shader_view_is_texture(desc)
}

pub(crate) fn shader_buffer_view(view: &View) -> bool {
    matches!(view, View::Shader(_, Some(words)) if words[1] == 1)
        || matches!(view, View::Placed(false, resource, _) if resource[0] == 1)
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) if desc[1] == 1 => (
            explicit_buffer_extent(*r)?.0,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) if desc[1] == 1 => {
            let base = explicit_buffer_extent(*r)?.0;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base.checked_add(buffer.FirstElement.checked_mul(element)?)?,
        u64::from(buffer.NumElements).checked_mul(element)?,
    ))
}

/// The address a shader finds in a descriptor of title memory: where a
/// buffer view starts, or the ray-tracing structure of a structure's view
/// (no resource: the view's description holds the address, and the shader
/// walks the structure from there itself).
pub(crate) fn view_address(view: &View) -> Option<u64> {
    const STRUCTURE: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    match view {
        View::Shader(_, Some(desc)) if desc[1] == STRUCTURE => {
            Some(u64::from(desc[4]) | u64::from(desc[5]) << 32)
        }
        _ => buffer_range(view).map(|range| range.0),
    }
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(desc)) | View::Unordered(r, _, Some(desc)) if desc[1] == 1 => {
            explicit_buffer_extent(*r)
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

fn explicit_buffer_extent(resource: usize) -> Option<(u64, u64)> {
    if crate::port::ordering() || crate::resource::native_title_used() {
        crate::shadow::registered_buffer_extent(resource)
    } else {
        let (data, len) = crate::resource::buffer_bytes(resource as crate::object::This)?;
        Some((data as u64, len))
    }
}

fn explicit_buffer_shadow(resource: usize, base: u64, width: u64) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    crate::shadow::explicit_copy_shadow(resource, base, base, width, false)
}

pub(crate) fn ordered_buffer_view(view: &View) -> bool {
    match view {
        View::Shader(r, Some(desc)) | View::Unordered(r, _, Some(desc)) => *r != 0 && desc[1] == 1,
        View::Placed(_, resource, desc) => resource[0] == 1 && (desc[10] != 0 || desc[11] != 0),
        _ => false,
    }
}

fn ordered_buffer_extent(view: &View) -> Option<(u64, u64)> {
    if !ordered_buffer_view(view) || matches!(view, View::Unordered(_, counter, _) if *counter != 0) {
        return None;
    }
    let (base, width) = match view {
        View::Shader(resource, _) | View::Unordered(resource, _, _) => crate::shadow::registered_buffer_extent(*resource)?,
        View::Placed(_, _, desc) if desc[1] != 1 => return None,
        _ => buffer_extent(view)?,
    };
    (base != 0 && width != 0 && base.checked_add(width).is_some()).then_some((base, width))
}

fn ordered_buffer_record_current(
    view: &View, words: [u32; 3],
    expected: Option<&std::sync::Arc<crate::resource::NativeTitleBuffer>>,
) -> bool {
    super::view_record_pinned(words).is_some_and(|(current, native)|
        &current == view && same_native_owner(expected, native.as_ref()))
}

fn pin_placed_buffer_owner(base: u64, width: u64) -> Option<(crate::shadow::BufferKey, BufferResourceOwner)> {
    let key = crate::shadow::pin_buffer(base, Some(width))?;
    Some((key, BufferResourceOwner(key.resource)))
}

fn same_native_owner(
    a: Option<&std::sync::Arc<crate::resource::NativeTitleBuffer>>,
    b: Option<&std::sync::Arc<crate::resource::NativeTitleBuffer>>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
        _ => false,
    }
}

struct BufferResourceOwner(usize);
impl Drop for BufferResourceOwner {
    fn drop(&mut self) {
        crate::resource::resource_release(self.0 as crate::object::This);
    }
}

struct BufferBinding {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    len: u64,
}

struct StaticBufferBinding<T> {
    key: u64,
    range: Option<(std::sync::Weak<T>, u64, u64)>,
}

impl<T> StaticBufferBinding<T> {
    fn new(key: u64, binding: Option<(&std::sync::Arc<T>, u64, u64)>) -> Self {
        Self { key, range: binding.map(|(owner, address, len)| (std::sync::Arc::downgrade(owner), address, len)) }
    }

    fn current(&self, key: u64) -> bool {
        self.key == key && self.range.as_ref().is_none_or(|(shadow, _, _)| shadow.strong_count() != 0)
    }

    fn range(&self, key: u64) -> Option<(std::sync::Arc<T>, u64, u64)> {
        if self.key != key { return None; }
        let (shadow, address, len) = self.range.as_ref()?;
        let shadow = shadow.upgrade()?;
        if *len == 0 || address.checked_add(*len).is_none() { return None; }
        Some((shadow, *address, *len))
    }

    fn matches(&self, shadow: &std::sync::Arc<T>, from: u64, to: u64) -> bool {
        self.range.as_ref().is_some_and(|(owner, start, len)|
            owner.as_ptr() == std::sync::Arc::as_ptr(shadow)
                && *len != 0 && *start == from && start.checked_add(*len) == Some(to))
    }
}

#[test]
fn cpu_b191_static_buffer_capture_uses_exact_weak_owner_and_range() {
    use std::sync::Arc;
    let original = Arc::new(7u32);
    let other = Arc::new(7u32);
    let capture = StaticBufferBinding::new(11, Some((&original, 0x1000, 64)));
    assert_eq!(Arc::strong_count(&original), 1);
    assert!(capture.current(11));
    assert!(!capture.current(12));
    assert!(capture.range(12).is_none());
    let (owner, at, len) = capture.range(11).unwrap();
    assert!(Arc::ptr_eq(&owner, &original));
    assert_eq!((at, len), (0x1000, 64));
    assert!(capture.matches(&original, 0x1000, 0x1040));
    assert!(!capture.matches(&other, 0x1000, 0x1040));
    assert!(!capture.matches(&original, 0x1004, 0x1040));
    assert!(!capture.matches(&original, 0x1000, 0x103f));
    let invalid = StaticBufferBinding::new(11, Some((&original, u64::MAX, 2)));
    assert!(invalid.range(11).is_none());
    drop(owner);
    drop(original);
    assert!(!capture.current(11));
    assert!(capture.range(11).is_none());
    let null = StaticBufferBinding::<u32>::new(11, None);
    assert!(null.current(11));
    assert!(!null.current(12));
    assert!(null.range(11).is_none());
    assert!(!null.matches(&other, 0x1000, 0x1040));
}

pub(crate) struct OrderedBufferBinding {
    binding: BufferBinding,
    _owner: BufferResourceOwner,
}

impl OrderedBufferBinding {
    pub(crate) fn range(&self) -> (&std::sync::Arc<crate::shadow::Shadow>, u64, u64) {
        (&self.binding.shadow, self.binding.address, self.binding.len)
    }
}

#[test]
fn cpu_b186_ordered_buffer_record_keeps_exact_resource_and_rejects_stale_record() {
    let resource = crate::resource::test_buffer(256);
    let (data, width) = crate::resource::buffer_bytes(resource).unwrap();
    let base = data as u64;
    let mut desc = [0u32; 10];
    desc[1] = 1;
    let view = View::Shader(resource as usize, Some(desc));
    let mut slot = [0u32; 8];
    super::create_srv(std::ptr::null(), resource, &desc, slot.as_mut_ptr() as u64);
    let words = [slot[0], slot[1], slot[2]];
    assert!(ordered_buffer_view(&view));
    assert_eq!(ordered_buffer_extent(&view), Some((base, width)));
    assert!(ordered_buffer_record_current(&view, words, None));
    let (key, owner) = pin_placed_buffer_owner(base, width).unwrap();
    assert_eq!(key.resource, resource as usize);
    assert!(pin_placed_buffer_owner(base, width + 1).is_none());
    assert_eq!(crate::resource::resource_release(resource), 1);
    assert!(ordered_buffer_record_current(&view, words, None));
    assert!(!ordered_buffer_record_current(&View::Shader(0, Some(desc)), words, None));
    drop(owner);
    assert!(!ordered_buffer_record_current(&view, words, None));
    assert!(ordered_buffer_extent(&view).is_none());
    assert!(pin_placed_buffer_owner(base, width).is_none());
}

#[test]
fn cpu_b186_ordered_buffer_extent_refuses_malformed_placed_and_counter_views() {
    let mut resource = [0u32; 14];
    resource[0] = 1;
    resource[4] = 256;
    let mut desc = [0u32; 16];
    desc[1] = 1;
    desc[10] = 0x1000;
    assert_eq!(ordered_buffer_extent(&View::Placed(false, resource, desc)), Some((0x1000, 256)));
    desc[1] = 2;
    assert!(ordered_buffer_extent(&View::Placed(false, resource, desc)).is_none());
    desc[1] = 1;
    resource[4] = u32::MAX;
    resource[5] = u32::MAX;
    assert!(ordered_buffer_extent(&View::Placed(false, resource, desc)).is_none());
    let mut uav = [0u32; 10];
    uav[1] = 1;
    assert!(ordered_buffer_extent(&View::Unordered(1, 2, Some(uav))).is_none());
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    if crate::port::ordering() || crate::resource::native_title_used() {
        if let View::Shader(resource, _) | View::Unordered(resource, _, _) = view {
            let (base, width) = explicit_buffer_extent(*resource)?;
            let shadow = explicit_buffer_shadow(*resource, base, width)?;
            if address < base || address.checked_add(len)? > base.checked_add(width)? { return None; }
            return Some((view_home(shadow, address, len, view_elements(view)?), address, len));
        }
    }
    if view_extent()
        && let Some((base, width)) = buffer_extent(view)
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::find(base, width)
    {
        return Some((view_home(shadow, address, len, view_elements(view)?), address, len));
    }
    let shadow = crate::shadow::find(address, len)?;
    Some((view_home(shadow, address, len, view_elements(view)?), address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base.checked_add(buffer.FirstElement.checked_mul(element)?)?,
        u64::from(buffer.NumElements).checked_mul(element)?,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

/// Raw twins ([`raw_twins`]) made since the last frame line, and those of them that
/// do not begin on 16 bytes, as a raw view must ([`move_raw`]), and those of
/// these that could not be moved there (null).
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Moves the raw view at `at`, a slot of our heaps the card does not see,
/// which shows `bytes` from `start` on (GPU address), `by` bytes on: for a
/// twin whose view begins between two multiples of 16, where the host makes
/// no raw view. An AMD descriptor of a raw buffer is its address (48 bits),
/// its bytes and flags; only one that says just that is changed, and only
/// where what the handle points at is the descriptor. False: not moved.
pub(crate) fn move_raw(at: D3D12_CPU_DESCRIPTOR_HANDLE, start: u64, bytes: u32, by: u32) -> bool {
    // (Off dwords too, as the typed view it stands for begins there: a view
    // of 16 bit values at an odd one.)
    if by >= bytes {
        return false;
    }
    let mut words = [0u8; 16];
    if !crate::host::read_into(at.ptr as *const u8, &mut words) {
        return false;
    }
    let word = |i: usize| u32::from_le_bytes([words[4 * i], words[4 * i + 1], words[4 * i + 2], words[4 * i + 3]]);
    let address = u64::from(word(0)) | u64::from(word(1)) << 32;
    if address != start || word(2) != bytes || start >> 48 != 0 {
        return false;
    }
    let moved = start + u64::from(by);
    // SAFETY: this thread's own slot (it has slots of its own: the caller
    // asks only for those), read just now.
    unsafe {
        let words = at.ptr as *mut u32;
        words.write(moved as u32);
        words.add(1).write((moved >> 32) as u32);
        words.add(2).write(bytes - by);
    }
    true
}

/// The bytes a buffer view the host takes ([`buffer_view_ok`]) shows as a raw
/// view (first dword, dwords, and the bytes past that dword it begins: a raw
/// view begins on 16 bytes); of a buffer of `width` bytes.
fn twin_window(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> Option<(u64, u32, u32)> {
    use std::sync::atomic::Ordering::Relaxed;
    TWINS[0].fetch_add(1, Relaxed);
    let element = if raw {
        4
    } else if stride > 0 {
        u64::from(stride)
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let (start, end) = (first * element, ((first + u64::from(count)) * element).next_multiple_of(4));
    let end = end.min(width & !3);
    let from = start & !15;
    if end <= start {
        return None;
    }
    let dwords = u32::try_from((end - from) / 4).ok()?;
    if from != start {
        TWINS[1].fetch_add(1, Relaxed);
    }
    Some((from / 4, dwords, (start - from) as u32))
}

/// Exact logical byte range for a live shared buffer view. Rounded host
/// capacity does not confer permission to view neighboring guest bytes.
fn logical_view_bytes(first: u64, count: u32, element: u64, width: u64) -> Option<(u64, u64)> {
    if element == 0 || count == 0 { return None; }
    let start = first.checked_mul(element)?;
    let len = u64::from(count).checked_mul(element)?;
    (start.checked_add(len)? <= width).then_some((start, len))
}

/// A raw twin of shared writable bytes cannot widen the view, even if
/// the underlying canonical allocation covers adjacent live data.
fn exact_shared_twin(start: u64, len: u64) -> bool {
    start.is_multiple_of(16) && len != 0 && len.is_multiple_of(4)
        && start.checked_add(len).is_some()
}

fn exact_buffer_geometry(first: u64, count: u32, unit: u64, offset: u64, len: u64) -> bool {
    unit != 0 && len != 0
        && first.checked_mul(unit) == Some(offset)
        && u64::from(count).checked_mul(unit) == Some(len)
}

fn buffer_srv(
    address: u64,
    len: u64,
    desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    explicit: Option<usize>,
    capture: &mut Option<BufferBinding>,
) -> Option<Kept> {
    let shadow = match explicit {
        Some(resource) => explicit_buffer_shadow(resource, address, len)?,
        None => crate::shadow::find(address, len)?,
    };
    let binding = buffer_srv_bound(address, len, desc, at, twin, shadow, explicit.is_some(), false)?;
    let kept = binding.shadow.buffer.clone();
    *capture = Some(binding);
    Some(Some(kept))
}

fn buffer_srv_bound(
    address: u64, len: u64, mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE, twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    mut shadow: std::sync::Arc<crate::shadow::Shadow>, strict: bool, exact_owner: bool,
) -> Option<BufferBinding> {
    let mut offset = shadow.offset(address);
    let unit = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let (logical_start, logical_len) = if shadow.ordered_shared() || strict {
        logical_view_bytes(own.FirstElement, own.NumElements, unit, len)?
    } else {
        (own.FirstElement.checked_mul(unit)?, u64::from(own.NumElements).checked_mul(unit)?)
    };
    let start = address.checked_add(logical_start)?;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = if exact_owner { shadow.clone() } else { view_home(shadow.clone(), start, logical_len, kind) };
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, offset) = (home, 0);
        own.FirstElement = 0;
    }
    if exact_owner && (shadow.offset_in(start).is_none() || shadow.left(start) < logical_len) { return None; }
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || offset % element != 0 {
            once!(
                offset,
                element,
                "buffer view not on an element of its host copy"
            );
            return None;
        }
        buffer.FirstElement = buffer.FirstElement.checked_add(offset / element)?;
    }
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let width = shadow.view_width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    if exact_owner && (!exact_buffer_geometry(first, count, element, shadow.offset(start), logical_len)
        || twin.is_some() && !exact_shared_twin(shadow.offset(start), logical_len)) { return None; }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = if (shadow.ordered_shared() || exact_owner) && !exact_shared_twin(shadow.offset(start), logical_len) {
            None
        } else { twin_window(desc.Format, first, count, stride, raw, width) };
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateShaderResourceView(&shadow.buffer, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            if by > 0 && !(staged(false, 1).is_some_and(|s| s.ptr == twin.ptr) && move_raw(twin, start, count.saturating_mul(4), by)) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin);
            }
        } else {
            null_buffer_view(twin);
        }
    }
    Some(BufferBinding { shadow, address: start, len: logical_len })
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    explicit: Option<usize>,
    capture: &mut Option<BufferBinding>,
) -> Option<Kept> {
    let shadow = match explicit {
        Some(resource) => explicit_buffer_shadow(resource, address, len)?,
        None => crate::shadow::find(address, len)?,
    };
    let binding = buffer_uav_bound(address, len, desc, at, twin, shadow, explicit.is_some(), false)?;
    let kept = binding.shadow.buffer.clone();
    *capture = Some(binding);
    Some(Some(kept))
}

fn buffer_uav_bound(
    address: u64, len: u64, mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE, twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    mut shadow: std::sync::Arc<crate::shadow::Shadow>, strict: bool, exact_owner: bool,
) -> Option<BufferBinding> {
    if exact_owner && !shadow.ordered_copy_writable() { return None; }
    let unit = {
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        }
    };
    // SAFETY: a buffer view's union member.
    let own = unsafe { &mut desc.Anonymous.Buffer };
    let (logical_start, logical_len) = if shadow.ordered_shared() || strict {
        logical_view_bytes(own.FirstElement, own.NumElements, unit, len)?
    } else {
        (own.FirstElement.checked_mul(unit)?, u64::from(own.NumElements).checked_mul(unit)?)
    };
    let start = address.checked_add(logical_start)?;
    let kind = (own.StructureByteStride, own.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, desc.Format.0 as u32);
    let home = if exact_owner { shadow.clone() } else { view_home(shadow.clone(), start, logical_len, kind) };
    let mut address = address;
    if !std::sync::Arc::ptr_eq(&home, &shadow) {
        // Its own bytes: it begins where they do.
        (shadow, address) = (home, start);
        own.FirstElement = 0;
    }
    if exact_owner && (shadow.offset_in(start).is_none() || shadow.left(start) < logical_len) { return None; }
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement = buffer.FirstElement.checked_add(offset / element)?;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    // SAFETY: a live buffer.
    let width = shadow.view_width();
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let final_unit = if raw { 4 } else { element };
    if exact_owner && (!exact_buffer_geometry(first, count, final_unit, shadow.offset(start), logical_len)
        || twin.is_some() && !exact_shared_twin(shadow.offset(start), logical_len)) { return None; }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    if let Some(twin) = twin {
        let window = if (shadow.ordered_shared() || exact_owner) && !exact_shared_twin(shadow.offset(start), logical_len) {
            None
        } else { twin_window(desc.Format, first, count, stride, raw, width) };
        if let Some((first, count, by)) = window {
            desc.Format = DXGI_FORMAT_R32_TYPELESS;
            desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
                FirstElement: first,
                NumElements: count,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            };
            // SAFETY: a live buffer and a slot of our heap.
            let start = unsafe {
                host.device
                    .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), twin);
                shadow.buffer.GetGPUVirtualAddress() + first * 4
            };
            if by > 0 && !(staged(false, 1).is_some_and(|s| s.ptr == twin.ptr) && move_raw(twin, start, count.saturating_mul(4), by)) {
                TWINS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                null_buffer_view(twin);
            }
        } else {
            null_buffer_view(twin);
        }
    }
    Some(BufferBinding { shadow, address: start, len: logical_len })
}

#[test]
fn b151_shared_descriptor_logical_extent_and_raw_twin_are_exact() {
    assert_eq!(logical_view_bytes(4, 4, 16, 128), Some((64, 64)));
    assert_eq!(logical_view_bytes(4, 5, 16, 128), None);
    assert_eq!(logical_view_bytes(u64::MAX, 1, 4, u64::MAX), None);
    assert_eq!(logical_view_bytes(0, 0, 4, 128), None);
    assert_eq!(logical_view_bytes(0, 1, 0, 128), None);
    assert!(exact_shared_twin(64, 32));
    assert!(!exact_shared_twin(68, 32));
    assert!(!exact_shared_twin(64, 30));
    assert!(!exact_shared_twin(u64::MAX - 15, 16));
    assert!(exact_buffer_geometry(8, 4, 4, 32, 16));
    assert!(!exact_buffer_geometry(7, 4, 4, 32, 16));
    assert!(!exact_buffer_geometry(8, 5, 4, 32, 16));
    assert!(!exact_buffer_geometry(u64::MAX, 1, 4, 32, 16));
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(texture: &ID3D12Resource, mut format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        crate::resource::note_cast(
            if unordered { "unordered access" } else { "shader resource" },
            own,
            view,
        );
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

fn native_constant_extent(base: u64, width: u64, gpu: u64, size: u32) -> bool {
    size != 0 && size <= 65536 && gpu != 0 && gpu.is_multiple_of(256)
        && gpu.checked_sub(base).and_then(|offset| offset.checked_add(u64::from(constant_bytes(size))))
            .is_some_and(|end| end <= width)
        && gpu.checked_add(u64::from(constant_bytes(size))).is_some()
}

#[cfg(test)]
#[test]
fn native_dynamic_cbv_extent_checks_padded_twin() {
    assert!(native_constant_extent(0x1000, 256, 0x1000, 16));
    assert!(native_constant_extent(0x1000, 512, 0x1100, 240));
    assert!(!native_constant_extent(0x1000, 511, 0x1100, 240));
    assert!(!native_constant_extent(0x1000, 512, 0x1010, 16));
    assert!(!native_constant_extent(0x1000, 512, 0x0f00, 16));
    assert!(!native_constant_extent(0x1000, 512, 0x1000, 0));
    assert!(!native_constant_extent(0x1000, 65537, 0x1000, 65537));
    assert!(!native_constant_extent(u64::MAX - 255, 256, u64::MAX - 255, 256));
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
#[cfg(test)]
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    make_twinned(view, at, None)
}

/// [`make`]; `twin`: where the raw twin of a buffer view goes
/// ([`raw_twins`]; a constant buffer's is the same view again, other views
/// have none).
fn make_twinned(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    make_twinned_for(view, at, twin, None, false)
}

/// Makes a dynamic/list-local descriptor and returns the exact native
/// texture serial it was built from, if it was a texture view.
fn make_twinned_capture(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<(Kept, Option<u64>, Option<std::sync::Arc<TextureDescriptorPin>>)> {
    make_twinned_capture_for(view, at, twin, None, false, false, &mut None)
}

fn make_sparse_capture_for(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, Option<u64>, Option<std::sync::Arc<TextureDescriptorPin>>)> {
    make_twinned_capture_for(view, at, None, None, false, true, &mut None)
}

/// Only the private-table entry point may obtain a sole native owner.
/// Derive the exact demand from guest geometry before acquiring a native
/// owner, then verify it against the pinned native geometry. No ordinary
/// allocation or unpinned native resource is needed for this inspection.
fn make_single_native_capture_for(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, Option<u64>, Option<std::sync::Arc<TextureDescriptorPin>>)> {
    let View::Shader(resource, desc) = view else { return None; };
    if !shader_view_is_texture(*desc) { return None; }
    let resource = *resource as crate::object::This;
    let identity = crate::resource::pin_texture_identity_live(resource)?;
    let shape = crate::resource::single_native_view_shape(resource)?;
    let all = sparse_srv_range(&shape, None)?;
    let mut native_desc = desc.as_ref().map(srv_desc);
    let requested = sparse_srv_range(&shape, native_desc.as_ref())?;
    let (copy, range, pending) = if let Some((copy, range)) =
        crate::resource::single_native_read_copy(resource, requested) {
        (copy, Some(range), None)
    } else {
        let (copy, demand) = crate::resource::single_native_pending_copy(resource, requested)?;
        (copy, None, Some(demand))
    };
    let tiled = copy.tiled.as_ref()?;
    let own = unsafe { copy.texture.GetDesc() };
    if !fits(&copy.texture, native_desc.as_mut().map(|d| &mut d.Format), false) {
        return None;
    }
    let exact_lease = match (&range, &pending) {
        (Some(range), None) => range.belongs_to(tiled) && private_srv_lease(requested, range.mask(), all),
        (None, Some(demand)) => demand.belongs_to(tiled) && private_srv_lease(requested, demand.mask(), all),
        _ => false,
    };
    if all != tiled.every_level() || !exact_lease
        || !fallback_srv_geometry(&shape, &own, native_desc.as_ref(), requested)
    {
        return None;
    }
    let pin = std::sync::Arc::new(TextureDescriptorPin {
        copy: copy.clone(), resource: resource as usize, _identity: Some(identity),
        desc: *desc, range, pending, requested, single_native: true,
    });
    if !pin.private_recording_current(view) { return None; }
    let device = &host()?.device;
    if pin.pending() {
        // Keep native identity only as metadata. A pending view must
        // never become a real SRV until settled submission promotes it.
        if let Some(words) = desc {
            null_like(words, at);
        } else if own.DepthOrArraySize > 1 {
            // A default view of an array is a Texture2DArray, not 2D.
            let mut words = [0u32; 10];
            words[1] = D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32;
            null_like(&words, at);
        } else {
            null_view(at);
        }
    } else {
        unsafe { device.CreateShaderResourceView(&copy.texture,
            native_desc.as_ref().map(std::ptr::from_ref), at); }
    }
    Some((Some(copy.texture.clone()), Some(copy.serial), Some(pin)))
}

fn private_srv_lease(requested: u32, held: u32, all: u32) -> bool {
    requested != 0 && requested & !all == 0 && held == requested
}

#[test]
fn cpu_b89_private_srv_lease_is_exact_demand() {
    let all = 0b111111;
    let requested = 0b001100;
    assert!(private_srv_lease(requested, requested, all));
    assert!(private_srv_lease(all, all, all));
    assert!(!private_srv_lease(requested, all, all));
    assert!(!private_srv_lease(requested, 0b000100, all));
    assert!(!private_srv_lease(0b1000000, 0b1000000, all));
    assert!(!private_srv_lease(0, 0, all));
}

fn make_twinned_capture_for(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    ahead_serial: Option<(u64, bool)>,
    static_slot: bool,
    sparse_read: bool,
    identity: &mut Option<crate::resource::TextureIdentityPin>,
) -> Option<(Kept, Option<u64>, Option<std::sync::Arc<TextureDescriptorPin>>)> {
    make_twinned_capture_buffer_for(view, at, twin, ahead_serial, static_slot, sparse_read, identity, &mut None)
}

fn make_twinned_capture_buffer_for(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    ahead_serial: Option<(u64, bool)>,
    static_slot: bool,
    sparse_read: bool,
    identity: &mut Option<crate::resource::TextureIdentityPin>,
    buffer: &mut Option<BufferBinding>,
) -> Option<(Kept, Option<u64>, Option<std::sync::Arc<TextureDescriptorPin>>)> {
    let mut serial = None;
    let mut pin = None;
    let kept = make_twinned_record(view, at, twin, ahead_serial, static_slot, sparse_read, &mut serial, &mut pin, identity, buffer)?;
    Some((kept, serial, pin))
}

fn ahead_view_resource(view: &View) -> Option<crate::object::This> {
    match view {
        View::Shader(resource, desc) if shader_texture_dependency(*resource, *desc) => Some(*resource as crate::object::This),
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            crate::resource::texture_at_made(address, resource)
        }
        _ => None,
    }
}

pub(crate) fn deferred_ahead_view(view: &View) -> bool {
    ahead_view_resource(view).is_some_and(|resource| crate::resource::descriptor_ordinary_status(resource).0)
}

pub(crate) fn strict_ahead_view(view: &View) -> bool {
    ahead_view_resource(view).is_some_and(|resource| crate::resource::descriptor_ordinary_status(resource).1)
}

/// Explicitly null descriptors have no texture dependency. Other supported
/// SRVs need a full ordinary copy when sparse streaming can be admitted.
pub(crate) fn required_texture_view(view: &View) -> bool {
    match view {
        View::Shader(resource, desc) => shader_texture_dependency(*resource, *desc),
        View::Placed(false, resource, desc) => resource[0] != 1 && (desc[10] != 0 || desc[11] != 0),
        _ => false,
    }
}

pub(crate) fn requires_texture_snapshot(view: &View) -> bool {
    strict_ahead_view(view) || (crate::tiles::ordinary_full_fallback() && required_texture_view(view))
}

/// Static delayed publication of a title-filled fallback must carry the
/// exact ordinary upload serial, rather than a later native replacement.
fn full_fallback_view(view: &View) -> bool {
    crate::tiles::ordinary_full_fallback() && required_texture_view(view)
        && ahead_view_resource(view).and_then(|resource| crate::resource::descriptor_ordinary_status(resource).2)
            .is_none_or(|flags| flags & 0x7 == 0)
}

pub(crate) fn descriptor_serial(view: &View) -> Option<u64> {
    descriptor_candidate_serial(view)
}

/// No production path yet owns a completed, immutable initialized-range
/// proof through the lifetime of every descriptor (including bindless
/// descriptors). Reserved creation must use this gate, even on opt-in
/// hardware. Keep the ordinary full committed texture available instead.
pub(crate) const RESERVED_VIEW_ADMISSION: bool = false;

/// The narrow private static-SRV path is not admitted yet, even with
/// an explicit runtime opt-in. COPY-queue admission is independent.
pub(crate) fn reserved_view_admission() -> bool {
    // Keep native admission hard closed until the dual-generation fallback,
    // backing lifetime and sealed-span submission tests are complete.
    RESERVED_VIEW_ADMISSION
}

/// A view can expose every mip it names, including explicit integer Load
/// indices. A minimum LOD clamp is not a proof that those mips are unused.
/// A mip bit owns all slices of that mip, not just the slices in the view.
/// The caller checks the exact tile owner's layer count. A subset view
/// still pins the complete group, preserving cube/array indexing.
fn sparse_srv_range(own: &D3D12_RESOURCE_DESC, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> Option<u32> {
    let levels = u32::from(own.MipLevels);
    let layers = u32::from(own.DepthOrArraySize);
    if own.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || layers == 0 || own.SampleDesc.Count != 1
        || !(1..=32).contains(&levels)
    {
        return None;
    }
    let (first, count) = if let Some(desc) = desc {
        let valid_slices = |first: u32, count: u32| count != 0
            && first.checked_add(count).is_some_and(|end| end <= layers);
        // SAFETY: each arm checks the union's active dimension.
        let (first, count, clamp) = unsafe {
            match desc.ViewDimension {
                D3D12_SRV_DIMENSION_TEXTURE2D if layers == 1 => {
                    let view = desc.Anonymous.Texture2D;
                    if view.PlaneSlice != 0 { return None; }
                    (view.MostDetailedMip, view.MipLevels, view.ResourceMinLODClamp)
                }
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                    let view = desc.Anonymous.Texture2DArray;
                    if view.PlaneSlice != 0 || !valid_slices(view.FirstArraySlice, view.ArraySize) {
                        return None;
                    }
                    (view.MostDetailedMip, view.MipLevels, view.ResourceMinLODClamp)
                }
                D3D12_SRV_DIMENSION_TEXTURECUBE if layers == 6 => {
                    let view = desc.Anonymous.TextureCube;
                    (view.MostDetailedMip, view.MipLevels, view.ResourceMinLODClamp)
                }
                D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                    let view = desc.Anonymous.TextureCubeArray;
                    if !layers.is_multiple_of(6) || !view.First2DArrayFace.is_multiple_of(6)
                        || !valid_slices(view.First2DArrayFace, view.NumCubes.checked_mul(6)?)
                    {
                        return None;
                    }
                    (view.MostDetailedMip, view.MipLevels, view.ResourceMinLODClamp)
                }
                _ => return None,
            }
        };
        if !clamp.is_finite() || clamp < 0.0 {
            return None;
        }
        (first, count)
    } else {
        (0, u32::MAX)
    };
    let remaining = levels.checked_sub(first)?;
    let count = if count == u32::MAX { remaining } else { count };
    if count == 0 || count > remaining {
        return None;
    }
    let mask = if count == 32 { u32::MAX } else { (1u32 << count) - 1 };
    Some(mask << first)
}

/// Reserved layout/alignment differ by construction. Dimensions, native
/// format and the exact view range must not differ when substituting the
/// ordinary SRV for a sparse one.
fn fallback_srv_geometry(sparse: &D3D12_RESOURCE_DESC, full: &D3D12_RESOURCE_DESC,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>, mask: u32) -> bool {
    sparse.Dimension == full.Dimension
        && sparse.Width == full.Width && sparse.Height == full.Height
        && sparse.DepthOrArraySize == full.DepthOrArraySize
        && sparse.MipLevels == full.MipLevels && sparse.Format == full.Format
        && sparse.SampleDesc.Count == full.SampleDesc.Count
        && sparse.SampleDesc.Quality == full.SampleDesc.Quality
        && mask != 0 && sparse_srv_range(sparse, desc) == Some(mask)
        && sparse_srv_range(full, desc) == Some(mask)
}

/// The supplied mask must describe fully initialized mip levels of the
/// exact native resource, after the relevant queue completion. Mapping
/// ownership, a packed-tail allocation, or first_shown alone is not proof.
fn sparse_srv_initialized(serial: u64, requested: Option<u32>, completed: Option<(u64, u32)>) -> bool {
    serial != 0 && requested.is_some_and(|mask| mask != 0
        && completed.is_some_and(|(generation, initialized)| generation == serial
            && initialized & mask == mask))
}

#[cfg(test)]
mod sparse_descriptor20_tests {
    use super::*;

    #[test]
    fn cpu_sparse_descriptor20_admission_stays_hard_closed() {
        assert!(!RESERVED_VIEW_ADMISSION);
        assert!(!reserved_view_admission());
        assert!(!crate::texture::ahead::RESERVED_COPY_QUEUE);
    }

    #[test]
    fn cpu_sparse_descriptor20_null_srv_uses_texture_identity_path() {
        let mut buffer = [0u32; 10];
        buffer[1] = D3D12_SRV_DIMENSION_BUFFER.0 as u32;
        let mut texture = [0u32; 10];
        texture[1] = D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32;
        assert!(!shader_view_is_texture(Some(buffer)));
        assert!(shader_view_is_texture(Some(texture)));
        assert!(shader_view_is_texture(None));
        let mut acceleration = [0u32; 10];
        acceleration[1] = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
        assert!(!shader_view_is_texture(Some(acceleration)));
        assert!(!required_texture_view(&View::Shader(0, None)));
        assert!(!required_texture_view(&View::Shader(0, Some(texture))));
        assert!(!required_texture_view(&View::Shader(0x1000, Some(buffer))));
        assert!(!required_texture_view(&View::Shader(0, Some(acceleration))));
        assert!(required_texture_view(&View::Shader(0x1000, Some(texture))));
        assert!(required_texture_view(&View::Shader(0x1000, None)));
        assert!(shader_buffer_view(&View::Shader(0, Some(buffer))));
        // Fake/stale texture pointers must never be dereferenced as buffers.
        assert!(buffer_range(&View::Shader(0x1000, Some(texture))).is_none());
        assert!(buffer_extent(&View::Shader(0x1000, Some(texture))).is_none());
    }

    fn texture(levels: u16) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            DepthOrArraySize: 1,
            MipLevels: levels,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    fn view(first: u32, count: u32, clamp: f32, plane: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: first, MipLevels: count,
                    ResourceMinLODClamp: clamp, PlaneSlice: plane,
                },
            },
            ..Default::default()
        }
    }

    #[test]
    fn cpu_sparse_descriptor20_exact_range() {
        let own = texture(6);
        assert_eq!(sparse_srv_range(&own, None), Some(0b111111));
        assert_eq!(sparse_srv_range(&own, Some(&view(2, 2, 4.0, 0))), Some(0b001100));
        assert_eq!(sparse_srv_range(&own, Some(&view(3, u32::MAX, 0.0, 0))), Some(0b111000));
        assert_eq!(sparse_srv_range(&texture(32), None), Some(u32::MAX));
        assert_eq!(sparse_srv_range(&texture(32), Some(&view(31, 1, 0.0, 0))), Some(1 << 31));
    }

    #[test]
    fn cpu_b84_fallback_preserves_exact_native_geometry_and_view_range() {
        let mut sparse = texture(6);
        sparse.Width = 256;
        sparse.Height = 128;
        sparse.Format = DXGI_FORMAT(28);
        sparse.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
        let mut full = sparse;
        full.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        let requested = view(2, 2, 0.0, 0);
        assert!(fallback_srv_geometry(&sparse, &full, Some(&requested), 0b001100));
        assert!(fallback_srv_geometry(&sparse, &full, None, 0b111111));
        assert!(!fallback_srv_geometry(&sparse, &full, Some(&requested), 0b111111));
        assert!(!fallback_srv_geometry(&sparse, &full, None, 0));
        let mut changed = full;
        changed.Width /= 2;
        assert!(!fallback_srv_geometry(&sparse, &changed, Some(&requested), 0b001100));
        changed = full;
        changed.Format = DXGI_FORMAT(29);
        assert!(!fallback_srv_geometry(&sparse, &changed, Some(&requested), 0b001100));
        changed = full;
        changed.MipLevels -= 1;
        assert!(!fallback_srv_geometry(&sparse, &changed, Some(&requested), 0b001100));
        changed = full;
        changed.DepthOrArraySize = 2;
        assert!(!fallback_srv_geometry(&sparse, &changed, Some(&requested), 0b001100));
    }

    #[test]
    fn cpu_sparse_descriptor20_holes_and_generation() {
        let requested = sparse_srv_range(&texture(6), Some(&view(1, 4, 4.0, 0)));
        assert!(sparse_srv_initialized(7, requested, Some((7, 0b011110))));
        assert!(!sparse_srv_initialized(7, requested, Some((7, 0b011010))));
        assert!(!sparse_srv_initialized(7, requested, Some((7, 0b111000))));
        assert!(!sparse_srv_initialized(8, requested, Some((7, u32::MAX))));
        assert!(!sparse_srv_initialized(7, requested, None));
        assert!(!sparse_srv_initialized(0, requested, Some((0, u32::MAX))));
    }

    #[test]
    fn cpu_sparse_descriptor20_unsupported_views_refused() {
        let own = texture(6);
        for bad in [
            view(6, 1, 0.0, 0), view(u32::MAX, 1, 0.0, 0),
            view(4, 3, 0.0, 0), view(0, 0, 0.0, 0),
            view(0, 1, 0.0, 1), view(0, 1, f32::NAN, 0),
        ] {
            let mask = sparse_srv_range(&own, Some(&bad));
            assert_eq!(mask, None);
            assert!(!sparse_srv_initialized(7, mask, Some((7, u32::MAX))));
        }
        let mut bad_dimension = view(0, 1, 0.0, 0);
        bad_dimension.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
        assert_eq!(sparse_srv_range(&own, Some(&bad_dimension)), None);
        let mut array = own;
        array.DepthOrArraySize = 2;
        assert_eq!(sparse_srv_range(&array, Some(&view(0, 1, 0.0, 0))), None);
        let mut msaa = own;
        msaa.SampleDesc.Count = 4;
        assert_eq!(sparse_srv_range(&msaa, None), None);
        assert_eq!(sparse_srv_range(&texture(0), None), None);
        assert_eq!(sparse_srv_range(&texture(33), None), None);
        assert!(!RESERVED_VIEW_ADMISSION);
    }

    #[test]
    fn cpu_sparse_descriptor20_array_cube_group_coverage() {
        let mut own = texture(6);
        own.DepthOrArraySize = 12;
        assert_eq!(sparse_srv_range(&own, None), Some(0b111111));
        let array = |first, count, plane| D3D12_SHADER_RESOURCE_VIEW_DESC {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: 1, MipLevels: 2, FirstArraySlice: first,
                    ArraySize: count, PlaneSlice: plane, ResourceMinLODClamp: 4.0,
                },
            },
            ..Default::default()
        };
        let range = sparse_srv_range(&own, Some(&array(10, 2, 0)));
        assert_eq!(range, Some(0b000110));
        assert!(sparse_srv_initialized(9, range, Some((9, 0b000110))));
        assert!(!sparse_srv_initialized(9, range, Some((9, 0b000100))));
        for invalid in [array(11, 2, 0), array(0, 0, 0), array(u32::MAX, 2, 0), array(0, 1, 1)] {
            assert_eq!(sparse_srv_range(&own, Some(&invalid)), None);
        }
        let cubes = |first, count| D3D12_SHADER_RESOURCE_VIEW_DESC {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBEARRAY,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV {
                    MostDetailedMip: 2, MipLevels: u32::MAX, First2DArrayFace: first,
                    NumCubes: count, ResourceMinLODClamp: 0.0,
                },
            },
            ..Default::default()
        };
        assert_eq!(sparse_srv_range(&own, Some(&cubes(6, 1))), Some(0b111100));
        for invalid in [cubes(1, 1), cubes(6, 2), cubes(0, 0), cubes(0, u32::MAX)] {
            assert_eq!(sparse_srv_range(&own, Some(&invalid)), None);
        }
        let cube = D3D12_SHADER_RESOURCE_VIEW_DESC {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCube: D3D12_TEXCUBE_SRV {
                    MostDetailedMip: 4, MipLevels: 1, ResourceMinLODClamp: 0.0,
                },
            },
            ..Default::default()
        };
        assert_eq!(sparse_srv_range(&own, Some(&cube)), None);
        own.DepthOrArraySize = 6;
        assert_eq!(sparse_srv_range(&own, Some(&cube)), Some(0b010000));
    }
}

/// Defence for an already-existing reserved identity. The resource
/// constructor's gate also covers unknown/dynamically indexed views.
pub(crate) fn reserved_view_refused(view: &View) -> bool {
    // The opt-in is immutable for a process. Avoid a resource lookup for
    // every ordinary descriptor when no reserved copies can have existed.
    if !crate::tiles::requested() {
        return false;
    }
    reserved_view_resource(view).is_some_and(|resource| {
        let (ordinary, sparse) = crate::resource::descriptor_generations(resource);
        ordinary_generation_refused(ordinary, sparse)
    })
}

fn ordinary_generation_refused(ordinary: Option<(u64, u32)>, sparse: Option<u64>) -> bool {
    sparse.is_some() && !ordinary.is_some_and(|(_, base)| base == 0)
}

/// Sparse eligibility is separate from the availability of an ordinary SRV.
pub(crate) fn sparse_view_candidate(view: &View) -> bool {
    crate::tiles::wanted()
        && matches!(view, View::Shader(..))
        && ahead_view_resource(view).is_some_and(|resource| {
            let (ordinary, sparse) = crate::resource::descriptor_generations(resource);
            sparse.is_some() || ordinary.is_some_and(|(_, base)| base == 0)
                || crate::resource::single_native_view_shape(resource).is_some()
        })
}

#[test]
fn cpu_sparse_descriptor20_coexisting_generations_keep_ordinary_available() {
    assert!(!ordinary_generation_refused(Some((11, 0)), Some(22)));
    assert!(ordinary_generation_refused(None, Some(22)));
    assert!(ordinary_generation_refused(Some((11, 1)), Some(22)));
    assert!(!ordinary_generation_refused(Some((11, 1)), None));
}

fn reserved_view_resource(view: &View) -> Option<crate::object::This> {
    match view {
        View::Unordered(resource, ..) => Some(*resource as crate::object::This),
        View::Placed(_, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            crate::resource::texture_at_made(address, resource)
        }
        _ => ahead_view_resource(view),
    }
}

/// Request the generic ordinary fallback outside descriptor locks. If
/// it cannot supply the replacement, the consuming command must refuse.
pub(crate) fn ordinary_view_available(view: &View) -> bool {
    if !reserved_view_refused(view) { return true; }
    let Some(resource) = reserved_view_resource(view) else { return false; };
    let Some(_identity) = crate::resource::pin_texture_identity_live(resource) else { return false; };
    crate::resource::host_copy(resource)
        .is_some_and(|copy| copy.tiled.is_none() && copy.base == 0
            && crate::resource::is_current_copy(resource, &copy))
}

/// The current candidate serial without admitting it to an ordinary
/// consumer. Used only to compare a prior static descriptor with the exact
/// identity a worker or recovery is about to publish.
fn descriptor_candidate_serial(view: &View) -> Option<u64> {
    let resource = match view {
        View::Shader(resource, desc) if shader_texture_dependency(*resource, *desc) => *resource as crate::object::This,
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            crate::resource::texture_at_made(address, resource)?
        }
        _ => return None,
    };
    crate::resource::descriptor_generations(resource).0.map(|(serial, _)| serial)
}

fn descriptor_identity_matches(
    shown_key: u64,
    key: u64,
    shown_serial: Option<u64>,
    expected_serial: Option<u64>,
) -> bool {
    shown_key == key && expected_serial.is_some() && shown_serial == expected_serial
}

pub(crate) fn view_first_mip(view: &View) -> u32 {
    let placed = placed_texture(view);
    match placed.as_ref().unwrap_or(view) {
        View::Shader(_, Some(desc)) => crate::resource::first_mip(desc),
        View::Placed(_, _, desc) => crate::resource::first_mip(desc),
        _ => 0,
    }
}

fn list_local_descriptor_matches(cached: Option<u64>, current: Option<u64>) -> bool {
    cached == current
}

/// A CPU descriptor copy must not substitute a new native owner merely
/// because its guest record or GPU address is unchanged. Unknown owners
/// (including depth-twin UAVs and acceleration structures) take the
/// ordinary fresh-construction path instead of a cache hit.
fn cached_view_owner_matches(view: &View, kept: Option<&ID3D12Resource>, pin: Option<&TextureDescriptorPin>) -> bool {
    use windows::core::Interface;
    if let Some(pin) = pin {
        return pin.current(view)
            && kept.is_some_and(|r| r.as_raw() == pin.copy.texture.as_raw());
    }
    if explicit_null_view(view) {
        return kept.is_none();
    }
    if let Some((shadow, _, _)) = buffer_copy(view) {
        // A canonical COM pointer is intentionally shared across guest
        // aliases. Pointer equality alone cannot validate a cached
        // descriptor's translated offset after virtual remapping.
        if shadow.ordered_section() { return false; }
        return kept.is_some_and(|r| r.as_raw() == shadow.buffer.as_raw());
    }
    if let View::Unordered(resource, ..) = view {
        if let Some(copy) = crate::resource::existing_ordinary_copy(*resource as crate::object::This) {
            return copy.tiled.is_none() && kept.is_some_and(|r| r.as_raw() == copy.texture.as_raw());
        }
    }
    false
}

fn explicit_null_view(view: &View) -> bool {
    const AS: u32 = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    match view {
        View::Shader(0, desc) => desc.as_ref().is_none_or(|d| d[1] != AS),
        View::Unordered(0, 0, _) => true,
        View::Placed(_, _, desc) => desc[10] == 0 && desc[11] == 0,
        _ => false,
    }
}

#[test]
fn cpu_copy73_null_record_is_not_acceleration_structure_proof() {
    assert!(explicit_null_view(&View::Shader(0, None)));
    assert!(cached_view_owner_matches(&View::Shader(0, None), None, None));
    assert!(explicit_null_view(&View::Unordered(0, 0, None)));
    let mut desc = [0u32; 10];
    desc[1] = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    desc[4] = 0x1000;
    assert!(!explicit_null_view(&View::Shader(0, Some(desc))));
    assert!(!explicit_null_view(&View::Shader(0x1000, None)));
}

pub(crate) fn dynamic_descriptor_ready(expected: Option<u64>, current: Option<u64>, prepared: bool) -> bool {
    expected.is_some() && expected == current && prepared
}

fn make_twinned_for(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    ahead_serial: Option<(u64, bool)>,
    static_slot: bool,
) -> Option<Kept> {
    make_twinned_capture_for(view, at, twin, ahead_serial, static_slot, false, &mut None)
        .map(|(kept, _, _)| kept)
}

fn make_twinned_record(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    ahead_serial: Option<(u64, bool)>,
    static_slot: bool,
    sparse_read: bool,
    made_serial: &mut Option<u64>,
    made_pin: &mut Option<std::sync::Arc<TextureDescriptorPin>>,
    identity: &mut Option<crate::resource::TextureIdentityPin>,
    made_buffer: &mut Option<BufferBinding>,
) -> Option<Kept> {
    // Ahead completion applies only to a shader view of the exact texture,
    // including a placed shader view which resolves to it.
    if ahead_serial.is_some() && !matches!(view, View::Shader(..) | View::Placed(false, ..)) {
        return None;
    }
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = if shadow.ordered_section() {
                shadow.section_constant_address(address, u64::from(size))?
            } else { shadow.gpu(address) };
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: slots of our heap; the range lies in the host copy.
            unsafe {
                device.CreateConstantBufferView(Some(&desc), at);
                if let Some(twin) = twin {
                    device.CreateConstantBufferView(Some(&desc), twin);
                }
            }
            Some(Some(shadow.buffer.clone()))
        }
        View::Shader(resource, desc) => {
            if *resource == 0 {
                return None;
            }
            let resource = *resource as crate::object::This;
            // The descriptor may outlive the title's last reference. Acquire
            // the identity lease before the first Resource dereference or
            // cache lookup; final Release is serialized by TEXTURES.
            // Descriptor shape is enough to distinguish texture from buffer
            // without dereferencing the guest Resource. The registry lease
            // below must precede every Resource field/cache access.
            if !shader_view_is_texture(*desc) {
                if sparse_read || ahead_serial.is_some() || !shader_buffer_view(view) {
                    return None;
                }
                let (data, len) = explicit_buffer_extent(resource as usize)?;
                let explicit = (crate::port::ordering() || crate::resource::native_title_used()).then_some(resource as usize);
                return buffer_srv(data, len, srv_desc(desc.as_ref()?), at, twin, explicit, made_buffer);
            }
            // Caller retains this lease until after its slot lock is gone,
            // including every early return. A final Release invalidates
            // descriptor records and must not happen under that lock.
            *identity = Some(crate::resource::pin_texture_identity_live(resource)?);
            if sparse_read && static_slot {
                return None;
            }
            let (copy, range) = if sparse_read {
                if ahead_serial.is_some() || static_slot || twinned(view) {
                    return None;
                }
                let current = crate::resource::existing_ordinary_copy(resource)?;
                // SAFETY: the exact current native texture owner is retained.
                let own = unsafe { current.texture.GetDesc() };
                let view_desc = desc.as_ref().map(srv_desc);
                let requested = sparse_srv_range(&own, view_desc.as_ref())?;
                drop(current);
                // The Resource admission path acquires the exact range
                // pin before handing the native allocation to us.
                let (copy, range) = crate::resource::sparse_read_copy(resource, requested)?;
                (Some(copy), Some(range))
            } else {
                (match ahead_serial {
                    Some((serial, worker)) => Some(crate::resource::publication_copy(resource, serial, worker)?),
                    None if static_slot => crate::resource::static_copy(resource),
                    None => crate::resource::host_copy(resource),
                }, None)
            };
            if let Some(copy) = copy {
                let texture = &copy.texture;
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                let range = match (&copy.tiled, range) {
                    (Some(tiled), Some(range)) if sparse_read => {
                        // Recheck the FINAL native shape/adjusted SRV.
                        // A differently sized or shifted view must not
                        // borrow another range's eviction protection.
                        let own = unsafe { texture.GetDesc() };
                        let requested = sparse_srv_range(&own, desc.as_ref())?;
                        if requested != range.mask() || !range.belongs_to(tiled) {
                            return None;
                        }
                        Some(range)
                    }
                    (None, None) if !sparse_read => None,
                    _ => return None,
                };
                if crate::tiles::ordinary_full_fallback() && copy.base != 0 {
                    return None;
                }
                if copy.base > 0
                    && let Some(desc) = &mut desc
                {
                    from_base(desc, copy.base);
                }
                let identity = range.as_ref().and_then(|_| identity.take());
                let requested = range.as_ref().map_or(0, |range| range.mask());
                let pin = std::sync::Arc::new(TextureDescriptorPin { copy: copy.clone(), resource: resource as usize, _identity: identity, desc: match view {
                    View::Shader(_, desc) => *desc,
                    _ => unreachable!("texture view resolved above"),
                }, range, pending: None, requested, single_native: false });
                if !pin.current(view) {
                    return None;
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                *made_serial = Some(copy.serial);
                *made_pin = Some(pin);
                Some(Some(texture.clone()))
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            if (crate::port::ordering() || crate::resource::native_title_used())
                && let Some(desc) = desc.as_ref().filter(|d| d[1] == 1) {
                let (data, len) = explicit_buffer_extent(resource as usize)?;
                return buffer_uav(data, len, uav_desc(desc), at, twin, Some(resource as usize), made_buffer);
            }
            if reserved_view_refused(view) {
                return None;
            }
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at, twin, None, made_buffer)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some(Some(texture.clone()))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make_twinned_record(&view, at, None, ahead_serial, static_slot, false, made_serial, made_pin, identity, made_buffer);
            }
            if ahead_serial.is_some() {
                return None;
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                if *unordered || at != 0 {
                    // shortcut: unordered access to a texture the title placed
                    // itself is not mirrored; give it a resource as shader
                    // views of such textures get when a dispatch writes one.
                    // Each texture is said once (the first 64), with how many times
                    // such a view was asked for so far: what shaders write through
                    // them is lost.
                    static SAID: Mutex<std::collections::BTreeSet<u64>> = Mutex::new(std::collections::BTreeSet::new());
                    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let times = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                    if (said.len() < 64 && said.insert(at)) || times.is_power_of_two() {
                        tracing::warn!(
                            address = format_args!("{at:#x}"),
                            unordered = *unordered,
                            times,
                            "placed texture view not mirrored (null): resource {resource:?}, view {:?}",
                            &desc[..10]
                        );
                    }
                }
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at, twin, None, made_buffer)
            } else {
                buffer_srv(address, len, srv_desc(words), at, twin, None, made_buffer)
            }
        }
    }
}

/// The view `desc` of a texture, of a host copy of its levels from `base`
/// on (`crate::resource::held_only`). What it shows of larger ones, if any,
/// is left out.
fn from_base(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, base: u32) {
    if desc.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D {
        return;
    }
    // SAFETY: the member its dimension says.
    let t = unsafe { &mut desc.Anonymous.Texture2D };
    let lost = base.saturating_sub(t.MostDetailedMip);
    t.MostDetailedMip = t.MostDetailedMip.saturating_sub(base);
    if t.MipLevels != u32::MAX {
        t.MipLevels = t.MipLevels.saturating_sub(lost).max(1);
    }
    t.ResourceMinLODClamp = (t.ResourceMinLODClamp - base as f32).max(0.0);
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// What the texture view a slot is written with has to do with the one it
/// shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kin {
    /// A view of the same placed texture ([`same_placed_texture`]).
    Same,
    /// A texture of the same description placed elsewhere (moved, or one of
    /// its kind).
    Moved,
    /// One of the same format and shape in another size: the same texture
    /// with more or fewer levels, as a title streams it.
    Sized,
    /// A view of the same dimension, of another texture.
    Other,
    /// A view no shader that reads the one can read.
    None,
}

impl Kin {
    /// Whether the slot goes on showing what it shows, by [`keep_shown`].
    fn kept(self, keep: u8) -> bool {
        match self {
            Kin::Same => true,
            Kin::Moved | Kin::Sized => keep >= 1,
            Kin::Other => keep >= 2,
            Kin::None => false,
        }
    }
}

/// [`Kin`] of the view `old`, which a slot shows, and `new`.
fn kin(old: &View, new: &View) -> Kin {
    if same_placed_texture(old, new) {
        return Kin::Same;
    }
    if let (View::Placed(false, a, from), View::Placed(false, b, to)) = (old, new) {
        if a[0] == 1 || b[0] == 1 || from[1] != to[1] {
            return Kin::None;
        }
        // (Width, 64 bits, height, depth and levels, format: words 4 to 8.)
        if a[0] == b[0] && a[2..13] == b[2..13] {
            return Kin::Moved;
        }
        let (wide, high) = ([a[4], b[4]].map(u64::from), [a[6], b[6]].map(u64::from));
        return if from[0] == to[0] && a[0] == b[0] && wide[0] * high[1] == wide[1] * high[0] {
            Kin::Sized
        } else {
            Kin::Other
        };
    }
    let dimension = |view: &View| match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        View::Shader(r, Some(desc)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => desc[1],
        _ => 0,
    };
    match (dimension(old), dimension(new)) {
        (0, _) | (_, 0) => Kin::None,
        (a, b) if a == b => Kin::Other,
        _ => Kin::None,
    }
}

/// Whether a slot that is written with a view of another texture goes on
/// showing the one it shows until the new one is made and its upload has run
/// (`VICTORY_KEEP_SHOWN`): 0: never, it reads as zeros, then as the neutral
/// texture; 1: one of the same kind in another place or size; 2: any of the
/// same dimension.
fn keep_shown() -> u8 {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_KEEP_SHOWN") {
        return if on { 2 } else { 0 };
    }
    static KEEP: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| std::env::var("VICTORY_KEEP_SHOWN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1))
}

/// Slots that showed a texture and were written with a view of another,
/// since the start, by [`Kin`] (moved, sized, other, none), and those of
/// them that kept what they showed.
static REWRITTEN: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn rewritten(kin: Kin, kept: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let class = match kin {
        Kin::Moved | Kin::Same => 0,
        Kin::Sized => 1,
        Kin::Other => 2,
        Kin::None => 3,
    };
    REWRITTEN[class].fetch_add(1, Relaxed);
    REWRITTEN[4].fetch_add(u64::from(kept), Relaxed);
    let n: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(5000) {
        tracing::info!(
            "slots that showed a texture and were written with another, since the start: {} of the same kind elsewhere, {} of another size, {} others, {} of another dimension; {} of them kept what they showed meanwhile (VICTORY_KEEP_SHOWN)",
            REWRITTEN[0].load(Relaxed),
            REWRITTEN[1].load(Relaxed),
            REWRITTEN[2].load(Relaxed),
            REWRITTEN[3].load(Relaxed),
            REWRITTEN[4].load(Relaxed)
        );
    }
}

/// Diagnostics: whether a texture that a slot showed until its new one came
/// holds the new one's bytes (the title moved it), by the bytes their host
/// copies were filled from: equal, different, not known.
#[cfg(feature = "diagnostics")]
fn same_bytes(old: u64, new: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static SEEN: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
    let view = |key: u64| view_at(key as u32, (key >> 32) as u32);
    let (Some(old), Some(new)) = (view(old), view(new)) else {
        return;
    };
    let held = |view: &View| {
        let View::Placed(false, resource, desc) = view else {
            return None;
        };
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        crate::resource::texture_held(crate::resource::texture_at_made(address, resource)?)
    };
    let class = match kin(&old, &new) {
        Kin::Moved => 0,
        Kin::Same | Kin::None => return,
        _ => 3,
    };
    let which = match (held(&old), held(&new)) {
        (Some(a), Some(b)) if a == b => 0,
        (Some(a), Some(b)) if a.0 == b.0 => 1,
        _ => 2,
    };
    SEEN[class + which].fetch_add(1, Relaxed);
    let n: u64 = SEEN.iter().map(|n| n.load(Relaxed)).sum();
    if n.is_multiple_of(1000) {
        let seen: Vec<u64> = SEEN.iter().map(|n| n.load(Relaxed)).collect();
        tracing::info!(
            "slots that went on showing another texture until the new one came, since the start: of one of the same kind elsewhere {} had the new one's bytes, {} others, {} not known; of others {}, {}, {}",
            seen[0], seen[1], seen[2], seen[3], seen[4], seen[5]
        );
    }
}

/// For `crate::popwatch`, since the start: slots made null as they were
/// written with another texture, such that kept the old one, slots given the
/// neutral texture, slots made null as their memory was another's.
#[cfg(feature = "diagnostics")]
pub(crate) fn pop_causes() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    let all: u64 = REWRITTEN[..4].iter().map(|n| n.load(Relaxed)).sum();
    let kept = REWRITTEN[4].load(Relaxed);
    [all.saturating_sub(kept), kept, LATE[3].load(Relaxed), STALE[0].load(Relaxed)]
}

/// Whether a slot already made from its record is told so without the lock
/// (`VICTORY_QUICK_MIRROR=0`: with it, as before).
fn quick_mirror() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUICK_MIRROR").is_none_or(|v| v != "0"))
}

/// The records last seen of a heap, held ([`HostHeap::copied_begin`]).
pub(crate) struct Copied<'a> {
    at: *mut u8,
    len: usize,
    step: usize,
    _held: std::sync::MutexGuard<'a, Vec<u8>>,
}

// SAFETY: the bytes are reached through `changes` alone, whose callers take
// parts apart from one another; the guard stays with the thread that has it.
unsafe impl Sync for Copied<'_> {}

impl Copied<'_> {
    /// The slots of `records` (as the title has them now, from slot `first`
    /// on) that are not the ones last seen, which they are from here on.
    /// (`records`: as the caller read them, through the kernel, which fails on
    /// a page the title unmapped meanwhile where a read in place would fault:
    /// the title unmaps heap pages too.)
    ///
    /// # Safety
    /// No other call beside this one has any of these slots.
    pub(crate) unsafe fn changes(&self, first: u32, records: &[u8], out: &mut Vec<u32>) {
        let at = first as usize * self.step;
        let end = (at + records.len()).min(self.len);
        if at >= end {
            return;
        }
        // SAFETY: within the records held; the caller's slots alone.
        let last = unsafe { std::slice::from_raw_parts_mut(self.at.add(at), end - at) };
        changed_records(last, &records[..end - at], self.step, first, out);
    }

    /// As [`Copied::changes`] for the `count` records of title memory at
    /// `title` (slot `first` on), 32 bytes each, read where they are, each
    /// once ([`crate::safecopy::changed`]); `bits` is room. False when a page
    /// of them could not be read: those before it are done, the others
    /// stay as last seen.
    ///
    /// # Safety
    /// As [`Copied::changes`]; `title` is title memory (read by a copy that
    /// fails where a page is not there).
    pub(crate) unsafe fn changes_in_place(&self, first: u32, title: *const u8, count: usize, bits: &mut Vec<u64>, out: &mut Vec<u32>) -> bool {
        let at = first as usize * self.step;
        let count = count.min(self.len.saturating_sub(at) / 32);
        if self.step != 32 || count == 0 {
            return true;
        }
        bits.clear();
        bits.resize(count.div_ceil(64), 0);
        // SAFETY: within the records held; the caller's slots alone.
        let whole = unsafe { crate::safecopy::changed(title, self.at.add(at), count, bits) };
        for (n, &word) in bits.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                out.push(first + (n * 64) as u32 + word.trailing_zeros());
                word &= word - 1;
            }
        }
        whole
    }

    /// The `count` records last seen from slot `first` on (fewer where the
    /// heap ends).
    ///
    /// # Safety
    /// As [`Copied::changes`]: no other call beside this one has any of
    /// these slots.
    pub(crate) unsafe fn seen(&self, first: u32, count: usize) -> &[u8] {
        let at = (first as usize * self.step).min(self.len);
        let len = (count * self.step).min(self.len - at);
        // SAFETY: within the records held; the caller's slots alone.
        unsafe { std::slice::from_raw_parts(self.at.add(at), len) }
    }
}

/// The records (`step` bytes each, the first is slot `first`) that differ
/// between `last` and `records` (of one length) go into `out` and `last`.
/// Most of a changed page is as it was: it is looked at sixteen records at a
/// time.
fn changed_records(last: &mut [u8], records: &[u8], step: usize, first: u32, out: &mut Vec<u32>) {
    const AT_A_TIME: usize = 16;
    let block = AT_A_TIME * step;
    for (b, (old, new)) in last.chunks_mut(block).zip(records.chunks(block)).enumerate() {
        if old == new {
            continue;
        }
        for (n, (old, new)) in old.chunks_exact_mut(step).zip(new.chunks_exact(step)).enumerate() {
            if old != new {
                old.copy_from_slice(new);
                out.push(first + (b * AT_A_TIME + n) as u32);
            }
        }
    }
}

#[cfg(test)]
mod changed_records_tests {
    use super::changed_records;

    #[test]
    fn changed_records_are_those_that_differ_one_by_one() {
        for (step, count) in [(32usize, 128usize), (32, 2048), (16, 77), (32, 5), (32, 17)] {
            let mut seed = 7u64;
            let mut random = move || {
                seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                (seed >> 33) as usize
            };
            let mut last: Vec<u8> = (0..step * count).map(|_| random() as u8).collect();
            let mut now = last.clone();
            let mut differ = Vec::new();
            for slot in 0..count {
                if random() % 9 == 0 {
                    now[slot * step + random() % step] ^= 1 + (random() % 255) as u8;
                    differ.push(1000 + slot as u32);
                }
            }
            let mut out = Vec::new();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert_eq!(out, differ);
            assert_eq!(last, now);
            out.clear();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert!(out.is_empty());
        }
    }
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            // (Words 1 and 13 are the filler of the description's layout, not
            // part of what a texture is: `crate::resource::texture_at`.)
            let same = |from: usize, to: usize| resource[from..to] == other[from..to];
            resource[0] != 1 && resource[0] == other[0] && same(2, 13) && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    crate::resource::want_level(texture, crate::resource::first_mip(desc));
    Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
}

enum GuardNativeNull {
    Srv(D3D12_SHADER_RESOURCE_VIEW_DESC),
    Uav(D3D12_UNORDERED_ACCESS_VIEW_DESC),
    Cbv(D3D12_CONSTANT_BUFFER_VIEW_DESC),
}

/// Construct the exact resource class used by the translated operation.
/// No native device is needed to validate the descriptor geometry.
fn guard_native_null(spec: victory_shader::emit::GuardNull) -> Option<GuardNativeNull> {
    let kind = spec.kind;
    if kind == 13 {
        return (!spec.uav).then_some(GuardNativeNull::Cbv(D3D12_CONSTANT_BUFFER_VIEW_DESC::default()));
    }
    let format = match (kind, spec.component) {
        (11, 0) => DXGI_FORMAT_R32_TYPELESS,
        (12, 0) => DXGI_FORMAT_UNKNOWN,
        (_, 0x409) => DXGI_FORMAT_R32G32B32A32_FLOAT,
        (_, 0x105) => DXGI_FORMAT_R32_UINT,
        (_, 0x107) => DXGI_FORMAT_R32G32_UINT,
        _ => return None,
    };
    if spec.uav {
        let mut d = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: format, ..Default::default() };
        match kind {
            1 => d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D,
            2 => d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
            4 => {
                d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
                d.Anonymous.Texture3D = D3D12_TEX3D_UAV { WSize: 1, ..Default::default() };
            }
            6 => {
                d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
                d.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV { ArraySize: 1, ..Default::default() };
            }
            7 => {
                d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
                d.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { ArraySize: 1, ..Default::default() };
            }
            10..=12 => {
                d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
                d.Anonymous.Buffer = D3D12_BUFFER_UAV { NumElements: 1, StructureByteStride: spec.stride,
                    Flags: if kind == 11 { D3D12_BUFFER_UAV_FLAG_RAW } else { D3D12_BUFFER_UAV_FLAG_NONE },
                    ..Default::default() };
            }
            _ => return None,
        }
        return Some(GuardNativeNull::Uav(d));
    }
    let mut d = D3D12_SHADER_RESOURCE_VIEW_DESC { Format: format,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default() };
    match kind {
        1 => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
            d.Anonymous.Texture1D = D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() };
        }
        2 => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            d.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() };
        }
        4 => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            d.Anonymous.Texture3D = D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() };
        }
        5 => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
            d.Anonymous.TextureCube = D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() };
        }
        6 => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
            d.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() };
        }
        7 => {
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            d.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() };
        }
        10..=12 => {
            d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            d.Anonymous.Buffer = D3D12_BUFFER_SRV { NumElements: 1, StructureByteStride: spec.stride,
                Flags: if kind == 11 { D3D12_BUFFER_SRV_FLAG_RAW } else { D3D12_BUFFER_SRV_FLAG_NONE },
                ..Default::default() };
        }
        _ => return None,
    }
    Some(GuardNativeNull::Srv(d))
}

#[test]
fn cpu_b198_guarded_null_native_geometry_covers_bank_without_allocatable_slots() {
    use victory_shader::emit::{GUARD_NULL_COUNT, guard_null_spec, guard_null_bank_start};
    let null = 999_999;
    let start = guard_null_bank_start(null).unwrap();
    for i in 0..GUARD_NULL_COUNT {
        let spec = guard_null_spec(i).unwrap();
        let native = guard_native_null(spec).unwrap();
        assert!(!allocatable_descriptor(start - 16, 16, 0, start + i));
        match native {
            GuardNativeNull::Cbv(d) => {
                assert_eq!(spec.kind, 13);
                assert_eq!(d.BufferLocation, 0);
            }
            GuardNativeNull::Srv(d) => {
                assert!(!spec.uav);
                if (10..=12).contains(&spec.kind) {
                    assert_eq!(d.ViewDimension, D3D12_SRV_DIMENSION_BUFFER);
                    let b = unsafe { d.Anonymous.Buffer };
                    assert_eq!(b.StructureByteStride, spec.stride);
                    assert_eq!(b.Flags == D3D12_BUFFER_SRV_FLAG_RAW, spec.kind == 11);
                }
            }
            GuardNativeNull::Uav(d) => {
                assert!(spec.uav);
                if (10..=12).contains(&spec.kind) {
                    assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_BUFFER);
                    let b = unsafe { d.Anonymous.Buffer };
                    assert_eq!(b.StructureByteStride, spec.stride);
                    assert_eq!(b.Flags == D3D12_BUFFER_UAV_FLAG_RAW, spec.kind == 11);
                }
            }
        }
    }
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(_, _, desc) => (
            desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(_, desc) if desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_dynamic_and_list_local_descriptors_require_exact_serial_and_preparation() {
        assert!(dynamic_descriptor_ready(Some(11), Some(11), true));
        assert!(!dynamic_descriptor_ready(Some(11), Some(11), false));
        assert!(!dynamic_descriptor_ready(Some(11), Some(12), true));
        assert!(list_local_descriptor_matches(Some(21), Some(21)));
        assert!(!list_local_descriptor_matches(Some(21), Some(22)));
        assert!(!list_local_descriptor_matches(None, Some(22)));
        assert!(!descriptor_identity_matches(7, 7, Some(11), Some(12)));
        assert!(descriptor_identity_matches(7, 7, Some(11), Some(11)));
        assert!(!descriptor_identity_matches(7, 8, Some(11), Some(11)));
    }

    fn rr(size: u64, offset: u64, len: u64) -> (Option<(u64, u32)>, Option<Cut>) {
        let (range, cut) = raw_range(size, offset, len);
        (range.map(|v| (v.first, v.elements)), cut)
    }

    fn range(size: u64, offset: u64, len: u64) -> Option<(u64, u32)> {
        rr(size, offset, len).0
    }

    /// The table of the first review, plus the counterexample it found: 100
    /// bytes of buffer, an offset of 112 — the clamp this replaced viewed bytes
    /// 96 to 99, which the request had asked nothing about.
    #[test]
    fn the_range_stays_inside_the_buffer() {
        assert_eq!(range(1024, 0, 256), Some((0, 64)));
        assert_eq!(range(1024, 768, 512), Some((192, 64)));
        assert_eq!(range(1024, 1024, 16), None, "a start at the end");
        assert_eq!(range(1024, 1040, 16), None, "a start past the end");
        assert_eq!(range(100, 112, 16), None, "no intersection: never the tail");
        assert_eq!(range(100, 96, 16), Some((24, 1)), "the last dword");
        assert_eq!(range(100, 96, 4), Some((24, 1)));
        assert_eq!(range(0, 0, 16), None, "an empty buffer");
        assert_eq!(range(3, 0, 16), None, "no whole dword");
        assert_eq!(range(1024, 0, 0), Some((0, 1)), "the floor of one element stands");
        assert_eq!(range(1024, 0, 1), Some((0, 1)), "as does a length under a dword");
        assert_eq!(range(1024, 3, 16), None, "not on 16 bytes");
        assert_eq!(range(1024, u64::MAX, 16), None, "no wrap, no clamp back");
        assert_eq!(range(1024, 0, u64::MAX), Some((0, 256)), "the length is cut");
    }

    /// Why a request was refused or cut, which is what the counters report.
    #[test]
    fn the_cause_is_the_one_the_counters_would_report() {
        assert_eq!(rr(100, 112, 16), (None, Some(Cut::Past)));
        assert_eq!(rr(1024, 3, 16), (None, Some(Cut::Unaligned)));
        assert_eq!(rr(1024, 0, 0), (Some((0, 1)), Some(Cut::Short)));
        assert_eq!(rr(1024, 768, 512), (Some((192, 64)), Some(Cut::Length)));
        // Nothing cut, nothing refused: no counter is touched at all.
        assert_eq!(rr(1024, 0, 256), (Some((0, 64)), None));
        assert_eq!(rr(1024, 0, 1020), (Some((0, 255)), None), "255 of 256 dwords");
    }

    /// `FirstElement` is 64-bit: a start past the 32-bit element index is kept
    /// as it is, not narrowed to `u32::MAX`.
    #[test]
    fn a_start_past_32_bits_is_kept() {
        let size = 1u64 << 40;
        let offset = (u64::from(u32::MAX) + 10) * 16;
        let range = range(size, offset, 64).expect("inside the buffer");
        assert_eq!(range.0, offset / 4);
        assert!(range.0 > u64::from(u32::MAX));
        assert_eq!(range.1, 16);
    }

    /// `NumElements` is 32-bit: the length alone is cut at `u32::MAX`.
    #[test]
    fn the_length_is_cut_at_32_bits() {
        let size = 1u64 << 40;
        assert_eq!(range(size, 0, u64::MAX), Some((0, u32::MAX)));
    }

    /// An aligned start far past a buffer is still refused: alignment is not a
    /// reason to accept a request, and the check is not reached by the
    /// unaligned case first.
    #[test]
    fn an_aligned_start_past_the_buffer_is_refused() {
        let size = 1u64 << 40;
        assert_eq!(rr(size, 1u64 << 60, 64), (None, Some(Cut::Past)));
        assert_eq!(rr(size, size, 64), (None, Some(Cut::Past)));
        assert_eq!(rr(size, size - 16, 64), (Some((size / 4 - 4, 4)), Some(Cut::Length)));
    }

    /// Every accepted range holds the four things the patch promises, and no
    /// request that the input rules allow is turned away for no reason.
    #[test]
    fn accepted_ranges_hold_their_invariant() {
        let sizes = [0u64, 1, 3, 4, 100, 1024, 4096, 1 << 30];
        let offsets = [0u64, 4, 16, 48, 96, 112, 1024, 1040, 4096, u64::MAX];
        let lens = [0u64, 1, 3, 4, 16, 512, 1 << 20, u64::MAX];
        for size in sizes {
            for offset in offsets {
                for len in lens {
                    let (range, _) = raw_range(size, offset, len);
                    let aligned = offset.is_multiple_of(16);
                    let inside = offset / 4 < size / 4;
                    match range {
                        Some(range) => {
                            assert!(range.elements > 0, "{size} {offset} {len}");
                            assert_eq!(
                                range.first,
                                offset / 4,
                                "{size} {offset} {len}: the start moved"
                            );
                            assert_eq!(range.first % 4, 0, "a raw view starts on 16 bytes");
                            assert!(
                                range.first + u64::from(range.elements) <= size / 4,
                                "{size} {offset} {len}: {} + {} past the buffer",
                                range.first,
                                range.elements
                            );
                        }
                        None => assert!(
                            !(aligned && inside),
                            "{size} {offset} {len}: refused though the rules allow it"
                        ),
                    }
                }
            }
        }
    }

    /// A view of a host copy that begins at a later level shows the same
    /// levels of it.
    #[test]
    fn views_count_from_the_first_level_of_the_host_copy() {
        let view = |first, levels, clamp| {
            let mut desc = srv_desc(&[98, 4, 5768, 0, first, levels, 0, 0, 0, 0]);
            desc.Anonymous.Texture2D.ResourceMinLODClamp = clamp;
            from_base(&mut desc, 3);
            // SAFETY: the member its dimension says.
            let t = unsafe { desc.Anonymous.Texture2D };
            (t.MostDetailedMip, t.MipLevels, t.ResourceMinLODClamp)
        };
        assert_eq!(view(3, 4, 0.0), (0, 4, 0.0));
        assert_eq!(view(5, u32::MAX, 5.5), (2, u32::MAX, 2.5));
        // (Two levels the copy has not.)
        assert_eq!(view(1, 4, 0.0), (0, 2, 0.0));
    }

    /// 2D textures and arrays have a neutral stand-in, others a null view.
    #[test]
    fn a_texture_not_there_yet_has_a_neutral_stand_in() {
        let Some(host) = host() else { return };
        // SAFETY: plain heap creation and queries.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .unwrap();
            let at = heap.GetCPUDescriptorHandleForHeapStart();
            let view = |dimension| View::Shader(0, Some([98, dimension, 5768, 0, 0, 1, 0, 1, 0, 0]));
            assert!(neutral_for(&view(4), at).is_some());
            assert!(neutral_for(&view(5), at).is_some());
            assert!(neutral_for(&view(9), at).is_none());
            assert!(neutral_for(&view(8), at).is_none());
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
    }

    /// Memory past the levels a slot's view shows is not its texture's.
    #[test]
    fn a_view_of_smaller_levels_is_not_told_of_memory_past_them() {
        let mut spans = Spans::default();
        spans.note(1, 0x10000, 0x50000, true);
        spans.shows(1, 3, 0x12000);
        spans.note(2, 0x10000, 0x50000, true);
        spans.shows(2, 0, 0x50000);
        assert_eq!(spans.slots_holding(0x11000, 0x11800), vec![1, 2]);
        assert_eq!(spans.slots_holding(0x20000, 0x21000), vec![2]);
        assert_eq!(spans.slots_in(0x20000, 0x21000), vec![2]);
        spans.forget(2);
        assert!(spans.slots_in(0x20000, 0x21000).is_empty());
        assert_eq!(spans.slots_in(0x0, 0x10001), vec![1]);
    }

    /// A texture filled with less than was mapped is looked at again, but
    /// not for ever: memory that is shown and cannot be read ends it, and a
    /// filling that got everything starts the count anew.
    #[test]
    fn a_short_filling_is_looked_at_again_a_few_times() {
        // An address no other test names.
        let start = 0x7fee_1234_0000u64;
        let pending = || super::SHORT.lock().unwrap().0.remove(&start);
        for _ in 0..super::SHORT_IN_A_ROW {
            super::read_short(start);
            assert!(pending());
        }
        super::read_short(start);
        assert!(!pending());
        super::read_all(start);
        super::read_short(start);
        assert!(pending());
        super::read_all(start);
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// What the texture code asks of the spans (levels on demand): where
    /// the next texture starts inside a span, the lowest level a view of a
    /// texture shows, and a texture's slots.
    #[test]
    fn spans_say_the_next_start_and_the_lowest_level_viewed() {
        let mut spans = Spans::default();
        // A 512x512 texture of 0x56000 bytes viewed from levels 3 and 1,
        // and the next one 0x6000 after it (run 188).
        spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(1, 3, u64::MAX);
        spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(2, 1, u64::MAX);
        spans.note(3, 0x1_6000, 0x1_6000 + 0x5_6000, true);
        assert_eq!(spans.next_start(0x1_0000, 0x1_0000 + 0x5_6000), Some(0x1_6000));
        assert_eq!(spans.next_start(0x1_6000, 0x1_6000 + 0x5_6000), None);
        assert_eq!(spans.first_viewed(0x1_0000), Some(1));
        assert_eq!(spans.first_viewed(0x1_6000), None);
        assert_eq!(spans.slots_at(0x1_0000), vec![1, 2]);
        // The view from level 1 goes: the texture is viewed from level 3.
        spans.forget(2);
        assert_eq!(spans.first_viewed(0x1_0000), Some(3));
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
        let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
        assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    #[test]
    fn ranges_that_touch_are_one() {
        let mut ranges = vec![(40, 50), (30, 40), (35, 40), (10, 20), (45, 60), (60, 61), (1, 1)];
        join(&mut ranges);
        assert_eq!(ranges, [(1, 1), (10, 20), (30, 61)]);
        join(&mut ranges);
        assert_eq!(ranges.len(), 3);
    }

    /// Typed buffer views of integer formats are marked in the table of
    /// strides; float, normalized, raw and structured ones are not.
    #[test]
    fn integer_typed_buffer_views_are_marked_in_the_table_of_strides() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        assert_eq!(view_stride(&uav(12, 0, 0)), Some(8));
    }

    /// What may stand for a texture that is not there yet: one of its kind in
    /// another place or size; another one only if asked; nothing a shader
    /// cannot read in its place.
    #[test]
    fn a_slot_shows_on_what_can_stand_for_its_new_texture() {
        let texture = [3, 0, 0, 0, 512, 0, 256, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], format: u32, dimension: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[10], desc[11]) = (format, dimension, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let old = view(texture, 98, 4, 0x1000_0000);
        let mut twice = texture;
        (twice[4], twice[6], twice[7]) = (1024, 512, 0x9_0001);
        let mut square = texture;
        square[6] = 512;
        let mut buffer = texture;
        buffer[0] = 1;
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x1000_0000)), Kin::Same);
        assert_eq!(kin(&old, &view(texture, 98, 4, 0x2000_0000)), Kin::Moved);
        assert_eq!(kin(&old, &view(twice, 98, 4, 0x2000_0000)), Kin::Sized);
        assert_eq!(kin(&old, &view(square, 98, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(twice, 83, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(kin(&old, &view(texture, 98, 9, 0x2000_0000)), Kin::None);
        assert_eq!(kin(&old, &view(buffer, 98, 1, 0x2000_0000)), Kin::None);
        for (kin, kept) in [(Kin::Same, [true; 3]), (Kin::Moved, [false, true, true]), (Kin::Sized, [false, true, true]), (Kin::Other, [false, false, true]), (Kin::None, [false; 3])] {
            assert_eq!([0, 1, 2].map(|keep| kin.kept(keep)), kept, "{kin:?}");
        }
    }

    /// A constant buffer view larger than the host takes is cut to what it
    /// takes: the device, which such a view removes, stays.
    #[test]
    fn an_oversized_constant_buffer_view_leaves_the_device_alive() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        // SAFETY: a plain device query.
        let alive = || unsafe { host.device.GetDeviceRemovedReason() }.is_ok();
        // Made first: an allocation that fails on a removed device must not
        // end the test early.
        let (buffer, _) = host.upload_buffer(1 << 20).expect("an upload buffer");
        let memory = vec![0u8; 2 << 20];
        let at = (memory.as_ptr() as u64).next_multiple_of(64 << 10);
        for size in [969_472u32, 896_256] {
            assert!(make(&View::Constant(at, size), heap.cpu(0)).is_some());
            assert!(alive(), "a view of {size} bytes");
        }
        // SAFETY: a live upload buffer.
        heap.constant_at(1, &buffer, unsafe { buffer.GetGPUVirtualAddress() }, 969_472);
        assert!(alive(), "a view of the list's own memory");
        assert_eq!(constant_bytes(480), 512);
        assert_eq!(constant_bytes(64 << 10), 64 << 10);
        assert_eq!(constant_bytes(u32::MAX), 64 << 10);
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
    }

    /// The raw twin of a view shows the same bytes: typed and structured ones
    /// that begin on 16 bytes, whole dwords, none past the buffer.
    #[test]
    fn raw_twins_show_the_views_bytes() {
        let (u16s, u32s, none) = (DXGI_FORMAT(57), DXGI_FORMAT(42), DXGI_FORMAT_UNKNOWN);
        assert_eq!(twin_window(u32s, 4, 10, 0, false, 4096), Some((4, 10, 0)));
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 4096), Some((4, 4, 0)));
        // the last dword would reach past the buffer
        assert_eq!(twin_window(u16s, 8, 7, 0, false, 30), Some((4, 3, 0)));
        assert_eq!(twin_window(none, 2, 3, 24, false, 4096), Some((12, 18, 0)));
        assert_eq!(twin_window(DXGI_FORMAT_R32_TYPELESS, 8, 5, 0, true, 4096), Some((8, 5, 0)));
        // where no raw view begins: from the 16 bytes below
        assert_eq!(twin_window(none, 1, 3, 24, false, 4096), Some((4, 20, 8)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4096), Some((0, 11, 4)));
        assert_eq!(twin_window(u32s, 1, 10, 0, false, 4), None);
    }

    /// What a slot is made as is made beside the heap and copied in whole: the
    /// slot's descriptor is the one the view has, and each thread makes its
    /// own.
    #[test]
    fn views_are_made_beside_the_heap_and_copied_in() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let (Some(a), Some(b)) = (staged(false, 0), staged(false, 1)) else {
            return;
        };
        assert_ne!(a.ptr, b.ptr);
        assert_ne!(Some(a.ptr), std::thread::spawn(|| staged(false, 0).map(|h| h.ptr)).join().unwrap());
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let index = heap.dynamic(1).unwrap();
        let bytes = |at: D3D12_CPU_DESCRIPTOR_HANDLE| {
            let mut bytes = [0u8; 32];
            crate::host::read_into(at.ptr as *const u8, &mut bytes).then_some(bytes)
        };
        heap.raw_at(index, &buffer, 64, 1024);
        let (slot, beside) = (bytes(heap.cpu(index)), bytes(staged(false, 0).unwrap()));
        assert_eq!(slot, beside, "copied as it was made");
        heap.null_raw_at(index);
        assert_ne!(bytes(heap.cpu(index)), slot, "another view since");
        // SAFETY: a plain query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// A raw view moved on by some dwords says so in its descriptor, on a
    /// card whose descriptors are what we take them for; on another nothing
    /// is changed.
    #[test]
    fn a_raw_view_is_moved_only_where_its_descriptor_says_where_it_is() {
        let (Some(host), Some(at)) = (host(), staged(false, 1)) else {
            return; // no host GPU here
        };
        let (buffer, _) = host.shared_buffer(1 << 16).unwrap();
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 8,
                    NumElements: 100,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: this thread's slot, a live buffer.
        let start = unsafe {
            host.device.CreateShaderResourceView(&buffer, Some(&desc), at);
            buffer.GetGPUVirtualAddress() + 32
        };
        let words = || {
            let mut bytes = [0u8; 32];
            assert!(crate::host::read_into(at.ptr as *const u8, &mut bytes));
            bytes
        };
        let before = words();
        assert!(!move_raw(at, start + 16, 400, 8), "another address");
        assert!(!move_raw(at, start, 404, 8), "another size");
        assert!(!move_raw(at, start, 400, 400), "nothing left");
        assert_eq!(words(), before);
        if move_raw(at, start, 400, 8) {
            let moved = words();
            assert_eq!(moved[..8], (start + 8).to_le_bytes());
            assert_eq!(moved[8..12], 392u32.to_le_bytes());
            assert_eq!(moved[12..], before[12..]);
        } else {
            assert_eq!(words(), before);
        }
    }

    /// Views that begin where no host view can: raw ones off 16 bytes,
    /// structured ones off their elements (and off 16 bytes, where they are
    /// made raw), typed ones off theirs.
    #[test]
    fn views_off_their_elements_are_told() {
        // the colour table bakes' parameter block: raw, 8 bytes into its window
        assert!(off_elements(8, 0, true, 4));
        assert!(!off_elements(0, 0, true, 4));
        assert!(!off_elements(48, 0, true, 4));
        // 456-byte elements: at one of them, on 16 bytes, at neither
        assert!(!off_elements(456, 456, false, 0));
        assert!(!off_elements(32, 456, false, 0));
        assert!(off_elements(100, 456, false, 0));
        // A typed view of 12-byte elements on 16 bytes and not on an element.
        assert!(off_elements(23_702_896, 0, false, 12));
        assert!(!off_elements(48, 0, false, 12));
        assert!(!off_elements(12, 0, false, 4));
        assert!(off_elements(12, 0, false, 8));
    }

    /// Such a view is made on a copy of its own bytes, and that copy is the one
    /// brought up to date for it; another's is its buffer's.
    #[test]
    fn views_off_their_elements_get_a_copy_of_their_bytes() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let memory = vec![0u64; 1 << 13];
        let start = (memory.as_ptr() as u64).next_multiple_of(4096);
        // SAFETY: a plain CPU-side heap of one view.
        let cpu: ID3D12DescriptorHeap = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
        }
        .unwrap();
        // SAFETY: a live heap.
        let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
        // Memory placed at `address`, seen as the title passes it: raw, 32
        // dwords, or four 456-byte elements.
        let view = |address: u64, raw: bool| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4 * 456, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            let words = if raw {
                [39, 1, 5768, 0, 0, 0, 32, 0, 1, 0]
            } else {
                [0, 1, 5768, 0, 0, 0, 4, 456, 0, 0]
            };
            desc[..10].copy_from_slice(&words);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, resource, desc)
        };
        let width = |v: &View| {
            let made = make(v, at).expect("a view").expect("a buffer");
            // SAFETY: a live buffer.
            unsafe { made.GetDesc() }.Width
        };
        for (off, raw, len) in [(8, true, 128u64), (8, false, 4 * 456)] {
            let v = view(start + off, raw);
            assert_eq!(width(&v), len.next_multiple_of(256));
            let (copy, address, bytes) = buffer_copy(&v).unwrap();
            assert_eq!((copy.span(), address, bytes), ((start + off, len), start + off, len));
        }
        for (off, raw) in [(16, true), (32, false)] {
            let v = view(start + off, raw);
            let (copy, ..) = buffer_copy(&v).unwrap();
            assert_ne!(copy.span().0, start + off, "its buffer's copy");
            // SAFETY: a live buffer.
            assert_eq!(width(&v), unsafe { copy.buffer.GetDesc() }.Width);
        }
    }

    /// The queue of textures picked by index serves the slots looked at
    /// before first, then the newest write and the oldest in turns; a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let mut q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9), [9, 9, 0, 0, 8, 0]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // Due again, and ahead of every slot never looked at.
            assert_eq!(q.due(frame, 100)[0].0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        // The census made with the slots due is the census.
        for at in [0, 9, frame, u64::MAX] {
            assert_eq!(q.due_and_census(at).1, q.census(at));
        }
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    /// A slot uploaded whole that waits for a look again is counted apart:
    /// not as waiting for its memory, and not as the oldest due slot.
    #[test]
    fn slots_waiting_for_a_look_again_are_not_waiting_for_their_memory() {
        let mut q = TextureQueue::default();
        q.written(1, 1, 0, false);
        q.written(2, 5, 0, false);
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let (w1, w2) = (write(&q, 1), write(&q, 2));
        // Slot 1 uploaded whole at frame 10, looked at again from frame 14;
        // slot 2's memory not there at frame 10.
        q.recheck(1, w1, 14, (0x1_0000, 4096), 7, 0, 10);
        q.later(2, w2, 10, 4);
        let c = q.census(20);
        assert_eq!((c[2], c[5]), (1, 1));
        assert_eq!(c[4], 15, "the oldest is slot 2's write, not slot 1's");
        for at in [0, 12, 20] {
            assert_eq!(q.due_and_census(at).1, q.census(at));
        }
    }

    #[test]
    fn texture_demand_scheduling_prefers_unserved_and_preserves_exact_metadata() {
        let mut q = TextureQueue::default();
        // Verification is due but already has pixels; first upload,
        // incomplete upload and unserved retry should precede it.
        for i in 1..=4 {
            q.written(i, 0, 0, false);
        }
        let get = |q: &TextureQueue, i| q.slots[&i].write;
        let (check, partial, retry) = (get(&q, 1), get(&q, 3), get(&q, 4));
        q.recheck(1, check, 8, (0x1000, 64), 77, 0, 2);
        q.partly(3, partial, 8, 128);
        q.later(4, retry, 7, 4);
        let (due, census) = q.due_and_census(8);
        let (order, known) = due.prioritized(8, 4);
        assert_eq!(order, [(4, retry), (3, partial), (2, get(&q, 2)), (1, check)]);
        assert_eq!(known, [None, None, None, Some((0x1000, 64, 77, 0, 2))]);
        assert_eq!(q.checked_for_write(1, check), Some(known[3]));
        assert_eq!(q.checked_for_write(2, get(&q, 2)), Some(None));
        assert_eq!(census, q.census(8));
        let legacy = q.due(8, 4);
        assert_eq!(legacy[2], (1, check), "fallback retains original recheck ordering");
    }

    #[test]
    fn texture_demand_scheduling_keeps_maintenance_opportunity_and_budget() {
        let mut q = TextureQueue::default();
        for i in 0..12 {
            q.written(i, 0, 0, false);
        }
        for i in 0..2 {
            let write = q.slots[&i].write;
            q.recheck(i, write, 0, (0x1000 + u64::from(i) * 64, 64), 7, 0, 0);
        }
        let (due, _) = q.due_and_census(8);
        let (order, known) = due.prioritized(8, 8);
        assert_eq!(order.len(), 8);
        assert!(known[..7].iter().all(Option::is_none));
        assert_eq!(order[7].0, 0, "oldest due check gets the reserved opportunity");
        assert!(known[7].is_some());
        for frame in 0..8 {
            let (due, _) = q.due_and_census(frame);
            let (order, known) = due.prioritized(frame, 1);
            assert_eq!(order.len(), 1);
            assert_eq!(known[0].is_some(), frame == 7);
        }
        let (due, _) = q.due_and_census(8);
        assert!(due.prioritized(8, 0).0.is_empty());
    }

    #[test]
    fn texture_demand_scheduling_respects_backoff_pressure_and_replacement() {
        let marks = std::sync::Arc::new(QueueMarks::new(8));
        let mut q = TextureQueue::with_marks(marks.clone());
        q.written(1, 0, 0, false);
        q.written(2, 0, 9, false);
        q.written(3, 0, 0, false);
        let held = q.slots[&3].write;
        q.hold(3, held, 20);
        let old = q.slots[&1].write;
        let (due, _) = q.due_and_census(8);
        let (order, _) = due.prioritized(8, 100);
        assert_eq!(order, [(1, old)]);
        q.changed(1, 8, 8);
        assert_ne!(marks.get(1), Some(old));
        assert!(q.same(1, old).is_none());
        assert_eq!(q.checked_for_write(1, old), None);
        q.done(1, old);
        q.later(1, old, 8, 100);
        let new = q.slots[&1].write;
        assert_eq!(marks.get(1), Some(new));
        assert_eq!(q.checked_for_write(1, new), Some(None));
        let (due, _) = q.due_and_census(8);
        assert_eq!(due.prioritized(8, 100).0, [(1, new)]);
        assert_eq!(q.room(8), 1);
        let (due, _) = q.due_and_census(8);
        assert!(due.prioritized(8, 100).0.contains(&(3, held)));
    }

    #[test]
    fn texture_predictive_prefetch_requires_actual_recent_read() {
        let now = 42;
        assert_eq!(predicted_write_key(TABLED_READ | 41, now, 100, false), 100);
        assert_eq!(predicted_write_key(TABLED_READ | 40, now, 100, false), 100);
        assert_eq!(predicted_write_key(41, now, 100, false), 0);
        assert_eq!(predicted_write_key(TABLED_READ | 39, now, 100, false), 0);
        assert_eq!(predicted_write_key(TABLED_READ | 43, now, 100, false), 0);
        assert_eq!(predicted_write_key(TABLED_READ, now, 100, false), 0);
        assert_eq!(predicted_write_key(TABLED_READ | 41, now, 100, true), 0);
    }

    #[test]
    fn texture_predictive_prefetch_only_imminent_exact_fresh_write_without_due_work() {
        let mut q = TextureQueue::default();
        q.written_with_prediction(9, 10, 10 + TABLED_GRACE, false, 91);
        q.written_with_prediction(1, 11, 11 + TABLED_GRACE, false, 12);
        q.written(2, 11, 11 + TABLED_GRACE, false); // no observed read
        assert_eq!(q.predicted(15), None);
        let prediction = q.predicted(16).unwrap();
        assert_eq!((prediction.index, prediction.key), (9, 91));
        assert_eq!(q.slots[&9].due, 18); // prediction cannot change due date
        q.written(7, 16, 16, false); // required/ordinary due work always wins
        assert_eq!(q.predicted(16), None);
        q.remove(7);
        assert_eq!(q.predicted(16), Some(prediction));
        q.written_with_prediction(9, 16, 16 + TABLED_GRACE, false, 92);
        assert!(q.same(9, prediction.write).is_none());
        assert_ne!(q.predicted(17), Some(prediction));
        q.remove(1);
        q.remove(2);
        assert_eq!(q.predicted(22).unwrap().key, 92);
        q.changed(9, 22, 24); // remapping cancels the generation hint
        assert_eq!(q.predicted(22), None);
        assert_eq!(q.slots[&9].prefetch_key, 0);
    }

    #[test]
    fn texture_predictive_prefetch_never_overrides_retry_hold_or_table_consumption() {
        let mut q = TextureQueue::default();
        for i in 1..=5 {
            q.written_with_prediction(i, 10, 18, false, u64::from(i));
        }
        let writes: Vec<_> = (1..=5).map(|i| q.slots[&i].write).collect();
        q.hold(1, writes[0], 18);
        q.later(2, writes[1], 17, 1);
        q.partly(3, writes[2], 18, 4096);
        q.recheck(4, writes[3], 18, (0x1000, 64), 1, 0, 16);
        q.remove(5); // table read consumed it
        assert_eq!(q.predicted(16), None);
        q.written_with_prediction(6, 10, 18, false, 61);
        let candidate = q.predicted(16).unwrap();
        assert_eq!(candidate.index, 6);
        q.written_with_prediction(6, 16, 24, true, 62); // seen is not a write
        assert_eq!(q.predicted(16), Some(candidate));
        assert_eq!(q.predicted(18), None); // all are ordinary due now
    }

    #[test]
    fn texture_predictive_prefetch_refuses_large_future_backlog() {
        let mut q = TextureQueue::default();
        for i in 0..4096 {
            q.written_with_prediction(i, 10, 18, false, u64::from(i) + 1);
        }
        assert!(q.predicted(16).is_some());
        q.written(4096, 10, 19, false);
        assert_eq!(q.predicted(16), None);
    }

    /// Slots held back for lack of room on the card are not handed out
    /// until their frame, keep their place, are not counted as waiting
    /// for their memory, and all come back at once when the card has room;
    /// a slot written again meanwhile is the title's new write.
    #[test]
    fn slots_held_for_lack_of_room_come_back_when_there_is_room() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(20 + i, 1, 0, false);
        }
        let due = q.due(1, 100);
        assert_eq!(due.len(), 4);
        // The card is full: slots 20 and 21 are held back until frame 101.
        for &(index, write) in due.iter().filter(|d| d.0 < 22) {
            q.hold(index, write, 101);
        }
        let now: Vec<u32> = q.due(2, 100).into_iter().map(|d| d.0).collect();
        assert!(!now.contains(&20) && !now.contains(&21));
        assert!(now.contains(&22) && now.contains(&23));
        assert_eq!(q.census(2)[2], 0, "held slots do not wait for their memory");
        // Due again at their frame, in the order they had.
        assert_eq!(q.due(101, 100), due);
        // Slot 21 is written again while held: due as written.
        q.written(21, 3, 0, false);
        assert!(q.due(3, 100).iter().any(|d| d.0 == 21));
        // Room again at frame 5: slot 20 is due at once, and only it was
        // still held as it was.
        assert_eq!(q.room(5), 1);
        assert!(q.due(5, 100).iter().any(|d| d.0 == 20));
        assert_eq!(q.room(6), 0);
    }

    /// Textures of which only the smallest levels are held, packed into
    /// one another's address range (the three of run 188: 0x2c000 bytes
    /// each at full size, their starts 0x2000 and 0x4000 apart): writing
    /// any of them, in any order and again, leaves the others.
    #[test]
    fn packed_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xb_86bf_8000u64;
        let (a, b, c) = (at, at + 0x2000, at + 0x6000);
        assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
        // The first written again (as a title does when levels arrive),
        // from another slot too: its span reaches over the other two.
        assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [7, 105_998, 106_004, 108_521]);
        // A draw makes a slot of the second texture: it is one of them.
        assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
        assert_eq!(spans.by_slot.get(&9), Some(&b));
    }

    /// A texture written where another starts replaces it: at the same
    /// address with another length, or inside the block of its smallest
    /// levels. The packed neighbours of the one replaced stay.
    #[test]
    fn a_texture_written_at_the_start_of_another_replaces_it() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        // Another length from the same start: slot 1 is stale, slot 2 not.
        assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
        // A start inside the first 4 KiB of slot 3's texture: stale too.
        assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
        // And the other way: a texture that starts just before one.
        assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [4, 5]);
        // Exactly 4 KiB apart: both there.
        assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view that clashes is left out, and nothing is stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
        assert_eq!(spans.by_slot.len(), 3);
    }

    /// A slot written with another texture leaves its old span; the same
    /// view written again changes nothing.
    #[test]
    fn a_slot_rewritten_moves_to_its_new_span() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
        // Slot 1 now views a texture far away.
        assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
        assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
        spans.forget(1);
        spans.forget(2);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps, unmaps or writes names the textures that
    /// are there: among packed neighbours the one whose held levels the
    /// range lies in (it ends where the next one starts), and the ones
    /// that start inside the range.
    #[test]
    fn memory_changed_under_packed_neighbours_names_the_ones_there() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // Inside the first one's held levels.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
        // Inside the second's: not the first, which ends where it starts.
        assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
        // Past the last start: the last one.
        assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
        // A range over all of them.
        assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
        // Past the end of all: none.
        assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    }

    /// A write names the textures that hold its bytes: the one that
    /// starts where the write starts, not the neighbour before it, whose
    /// held levels end there.
    #[test]
    fn a_write_at_the_start_of_a_packed_texture_names_it_alone() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // A request that fills the second texture's held levels.
        assert_eq!(spans.slots_in(at + 0x2000, at + 0x6000), [1, 2]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
        // From inside the first one's held levels on: both.
        assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);
        // A whole 64 KiB page: every texture that starts in it.
        assert_eq!(spans.slots_holding(at, at + 0x10000), [1, 2, 3]);
        // Past the last start, the last one; past all, or no bytes, none.
        assert_eq!(spans.slots_holding(at + 0x20000, at + 0x21000), [3]);
        assert_eq!(spans.slots_holding(at + 0x32000, at + 0x33000), [] as [u32; 0]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x2000), [] as [u32; 0]);
    }

    /// A write behind the guards' back under a placed texture: a slot
    /// waiting for its first upload is left alone, one uploaded before is
    /// counted, and made due two frames on when that is asked for. (The
    /// ranges are handed over here, not through the list all heaps share.)
    #[test]
    fn a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let written = [(at, at + 0x1000)];
        // Waiting for its first upload: held, not uploaded, nothing done.
        assert_eq!(heap.slots_written_under(&written, 50, true), [1, 0, 0]);
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Uploaded and out of the queue. Memory elsewhere: nothing.
        assert_eq!(heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true), [0, 0, 0]);
        // Under it, counted only: it stays out of the queue.
        assert_eq!(heap.slots_written_under(&written, 60, false), [1, 1, 0]);
        assert_eq!(slots(u64::MAX), []);
        // Under it, asked for: due two frames on, not before.
        assert_eq!(heap.slots_written_under(&written, 60, true), [1, 1, 1]);
        assert_eq!(slots(61), []);
        assert_eq!(slots(62), [1]);
    }

    /// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
    /// overlaps others is left out of the spans, as before.
    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans { rule: Rule::Never, ..Default::default() };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    /// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
    /// written over memory that older views describe otherwise makes
    /// those stale; views of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans { rule: Rule::Overlap, ..Default::default() };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn remapped_memory_makes_its_texture_slots_due() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    /// A write of no placed texture view forgets the slot in the spans
    /// whether it goes by their lock or not (`spans_quick`): slots that are
    /// in them stay marked, also one another's view made stale.
    #[test]
    fn writes_of_other_views_leave_the_spans_as_under_their_lock() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let marked = |slot: u32| heap.spanned.all(|_| true).contains(&slot);
        let at = 0x7fed_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        assert!(marked(1) && !marked(2));
        // Slot 1 made stale by slot 2: out of `by_slot`, still in `first`.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert!(marked(1) && marked(2));
        assert!(heap.placed.lock().unwrap().first.contains_key(&1));
        // Written with no view: forgotten, under the lock, and unmarked.
        assert!(heap.note_buffer(1, None, false).is_empty());
        assert!(!marked(1) && !heap.placed.lock().unwrap().first.contains_key(&1));
        // A slot never in the spans: nothing there to change.
        assert!(heap.note_buffer(3, None, false).is_empty());
        assert!(heap.note_buffer(2, None, false).is_empty());
        let spans = heap.placed.lock().unwrap();
        assert!(spans.by_slot.is_empty() && spans.by_start.is_empty() && spans.first.is_empty());
        assert!(heap.spanned.all(|_| true).is_empty());
    }

    #[test]
    fn a_set_of_slots_holds_what_was_put_in() {
        let set = Slots::new(200);
        for slot in [199, 0, 64, 63, 130, 64] {
            set.put(slot);
        }
        assert_eq!(set.all(|_| true), [0, 63, 64, 130, 199]);
        assert_eq!(set.all(|slot| slot % 2 == 0), [0, 64, 130]);
        assert!(set.remove(64) && !set.remove(64) && !set.remove(5));
        assert_eq!(set.take(), [0, 63, 130, 199]);
        assert!(set.take().is_empty());
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn slots_read_through_tables_leave_the_texture_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [3, 2]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
        // Notes that change nothing (taken out of a queue that does not
        // hold the slot, made as the queue holds it) leave it as it is,
        // and its marks say what it holds.
        let marks = |heap: &HostHeap| (0..8).map(|i| heap.queued(i)).collect::<Vec<_>>();
        let held = |queued: &[u32]| (0..8).map(|i| queue_marks().then_some(queued.contains(&i))).collect::<Vec<_>>();
        assert_eq!(marks(&heap), held(&[2]));
        heap.queue_texture(5, false, false, frame + 4 + TABLED_FRAMES);
        heap.queue_texture(2, true, true, frame + 4 + TABLED_FRAMES);
        heap.tabled_in(6, true, frame + 4 + TABLED_FRAMES);
        assert_eq!(slots(u64::MAX), [2]);
        assert_eq!(marks(&heap), held(&[2]));
        heap.queue_texture(2, false, false, frame + 5 + TABLED_FRAMES);
        assert_eq!(slots(u64::MAX), []);
        assert_eq!(marks(&heap), held(&[]));
    }

    /// A slot written after its first table read of a frame waits for its
    /// grace frames; a later read in that frame takes it out only with
    /// `VICTORY_TABLED_REREAD=1` (`tabled_in_as`'s `reread`).
    #[test]
    fn a_slot_written_after_its_read_leaves_at_the_next_read_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        if !tabled_out() || !queue_marks() {
            return;
        }
        let frame = 200;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        heap.tabled_in_as(4, true, frame, true);
        heap.queue_texture(4, true, false, frame);
        assert_eq!(slots(frame + TABLED_GRACE - 1), []);
        assert_eq!(slots(frame + TABLED_GRACE), [4]);
        // Read again in that frame, as before: it stays.
        heap.tabled_in_as(4, true, frame, false);
        assert_eq!(slots(frame + TABLED_GRACE), [4]);
        // With the re-read: out, and counted.
        let before = TABLED_WRITES[2].load(std::sync::atomic::Ordering::Relaxed);
        heap.tabled_in_as(4, true, frame, true);
        assert_eq!(slots(u64::MAX), []);
        assert!(TABLED_WRITES[2].load(std::sync::atomic::Ordering::Relaxed) > before);
        assert!(!heap.texture_slot_queued(4));
        // A slot not queued: nothing to take out.
        heap.tabled_in_as(5, true, frame, true);
        heap.tabled_in_as(5, true, frame, true);
        assert_eq!(slots(u64::MAX), []);
    }

    /// The slots due come in their order with what the queue knew of each
    /// (a slot uploaded whole and waiting for a look again), as asked slot
    /// by slot.
    #[test]
    fn the_slots_due_come_with_what_is_known_of_them() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(30 + i, 1, 0, false);
        }
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w31 = write(&q, 31);
        q.recheck(31, w31, 5, (0x2000, 4096), 9, 0, 2);
        let w32 = write(&q, 32);
        q.later(32, w32, 2, 4);
        let (order, known) = q.due_and_census(u64::MAX).0.ordered(100);
        assert_eq!(order, q.due(u64::MAX, 100));
        assert_eq!(known.len(), order.len());
        for (&(index, _), knew) in order.iter().zip(&known) {
            assert_eq!(*knew, q.checked(index));
        }
        assert_eq!(known.iter().filter(|k| k.is_some()).count(), 1);
        let (order, known) = q.due_and_census(u64::MAX).0.ordered(1);
        assert_eq!((order.len(), known.len()), (1, 1));
    }

    /// What the pass tells of several slots under one take of the lock ends
    /// as told slot by slot.
    #[test]
    fn slots_told_together_end_as_told_one_at_a_time() {
        let (Some(a), Some(b)) = (HostHeap::new(false, 8), HostHeap::new(false, 8)) else {
            return; // no host GPU
        };
        for heap in [&a, &b] {
            for i in 0..6 {
                heap.queue_texture(i, true, false, 10);
            }
        }
        let due = |heap: &HostHeap, at: u64| heap.texture_slots_due(at, 8).0;
        let handed = due(&a, u64::MAX);
        assert_eq!(handed, due(&b, u64::MAX));
        let w = |i: u32| handed.iter().find(|d| d.0 == i).unwrap().1;
        let what = [
            (0, Told::Done(None)),
            (1, Told::Done(Some((12, 4096)))),
            (2, Told::Recheck(14, (0x1000, 64), 7, 0, 10)),
            (3, Told::Later(10, 4)),
            (4, Told::Held(30)),
            // A write the queue does not hold any more: dropped.
            (5, Told::Done(None)),
        ];
        let mut told: Vec<_> = what.iter().map(|&(i, t)| (i, if i == 5 { 0 } else { w(i) }, 10, t)).collect();
        a.texture_slots_told(&mut told);
        assert!(told.is_empty());
        b.texture_slot_done(0, w(0), None);
        b.texture_slot_done(1, w(1), Some((12, 4096)));
        b.texture_slot_recheck(2, w(2), 14, (0x1000, 64), 7, 0, 10);
        b.texture_slot_later(3, w(3), 10, 4);
        b.texture_slot_held(4, w(4), 30);
        b.texture_slot_done(5, 0, None);
        for at in [10, 11, 12, 14, 30, u64::MAX] {
            assert_eq!(due(&a, at), due(&b, at), "due at {at}");
        }
        for i in 0..6 {
            assert_eq!(a.texture_slot_checked(i), b.texture_slot_checked(i));
            assert_eq!(a.texture_slot_mapped(i), b.texture_slot_mapped(i));
            assert_eq!(a.texture_slot_write(i).map(|w| w != 0), b.texture_slot_write(i).map(|w| w != 0));
        }
    }

    /// The queue's marks say which slots it holds, by the write of each
    /// entry: set by writes and memory made due, kept by looks, uploads in
    /// part and makes of a slot it holds, cleared when the slot leaves.
    #[test]
    fn the_texture_queue_marks_what_it_holds() {
        let marks = std::sync::Arc::new(QueueMarks::new(32));
        let mut q = TextureQueue::with_marks(marks.clone());
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        q.written(1, 1, 0, false);
        q.written(2, 1, 0, false);
        let w1 = write(&q, 1);
        assert_eq!(marks.get(1), Some(w1));
        // Made as it is held: the entry and its mark stay.
        q.written(1, 2, 0, true);
        assert_eq!(marks.get(1), Some(w1));
        q.done(1, w1);
        assert_eq!(marks.get(1), Some(0));
        // Written again; a done of the old write changes nothing.
        q.written(1, 3, 0, false);
        let w1b = write(&q, 1);
        q.done(1, w1);
        assert_eq!(marks.get(1), Some(w1b));
        // Made due by memory: the new write is marked.
        q.changed(1, 4, 5);
        assert_eq!(marks.get(1), Some(write(&q, 1)));
        assert_ne!(marks.get(1), Some(w1b));
        // Looks, uploads in part and looks again keep entry and mark.
        let w2 = write(&q, 2);
        q.later(2, w2, 4, 4);
        q.partly(2, w2, 6, 4096);
        q.recheck(2, w2, 8, (0x1000, 4096), 7, 0, 6);
        q.hold(2, w2, 9);
        assert_eq!(marks.get(2), Some(w2));
        q.remove(2);
        assert_eq!(marks.get(2), Some(0));
        assert!(q.take_out(1));
        assert!(!q.take_out(1));
        assert_eq!(marks.get(1), Some(0));
        // Past the marks: not known.
        assert_eq!(marks.get(32), None);
        // A queue made without marks works as one with them.
        let mut plain = TextureQueue::default();
        plain.written(40, 1, 0, false);
        assert!(plain.take_out(40));
    }

    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(heap.id(), a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }

    #[test]
    fn dynamic_slots_are_given_back_only_to_the_heap_that_took_them() {
        let (Some(a), Some(b)) = (HostHeap::new(false, 4), HostHeap::new(false, 4)) else {
            return; // no host GPU
        };
        assert_ne!(a.id(), b.id());
        let first = a.dynamic(2).unwrap();
        let after_alloc = a.free.load(std::sync::atomic::Ordering::Relaxed);
        a.release(b.id(), first, 2);
        assert_eq!(
            a.free.load(std::sync::atomic::Ordering::Relaxed),
            after_alloc,
            "releasing with another heap's identity must not free slots"
        );
        a.release(a.id(), first, 2);
        assert_eq!(a.free.load(std::sync::atomic::Ordering::Relaxed), after_alloc + 2);
    }

    #[test]
    fn dynamic_search_can_find_a_run_across_the_cursor() {
        let Some(heap) = HostHeap::new(false, 4) else {
            eprintln!("no host descriptor heap; skipped");
            return;
        };
        let first = heap.dynamic(1).unwrap();
        let left = heap.dynamic(2).unwrap();
        let right = heap.dynamic(2).unwrap();
        let rest = heap.dynamic(heap.dynamic - 5).unwrap();
        assert_eq!((first, left, right, rest), (4, 5, 7, 9));

        // Reallocating the left half puts the cursor back in the middle.
        heap.release(heap.id(), left, 2);
        assert_eq!(heap.dynamic(2), Some(left));
        heap.release(heap.id(), left, 2);
        heap.release(heap.id(), right, 2);
        assert_eq!(heap.dynamic(4), Some(left));
        assert_eq!(heap.dynamic(1), None);

        // A free slot at each physical end does not form a two-slot range.
        heap.release(heap.id(), first, 1);
        let last = first + heap.dynamic - 1;
        heap.release(heap.id(), last, 1);
        assert_eq!(heap.dynamic(2), None);
    }

    #[test]
    fn dynamic_slots_populate_and_clear_stride_table() {
        use victory_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let Some((_, _, data)) = heap.strides else {
            panic!("view heap should allocate strides table");
        };
        let read_stride = |slot: u32| -> u32 {
            // SAFETY: inside `SLOT_STRIDES_COUNT` mapping of `heap.strides`.
            unsafe { *(data as *const u32).add(slot as usize) }
        };
        let memory = vec![0u64; 1 << 11];
        let addr = (memory.as_ptr() as u64).next_multiple_of(4096);
        let placed_typed = |uav: bool, dxgi_fmt: u32, elems: u32| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4096, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            // [format, dim=1 (buffer), mapping/pad, ..., num_elements @6, stride @7, flags @8]
            let words = if uav {
                [dxgi_fmt, 1, 0, 0, elems, 0, 0, 0, 0, 0]
            } else {
                [dxgi_fmt, 1, 5768, 0, 0, 0, elems, 0, 0, 0]
            };
            desc[..10].copy_from_slice(&words);
            (desc[10], desc[11]) = (addr as u32, (addr >> 32) as u32);
            View::Placed(uav, resource, desc)
        };

        let s0 = heap.dynamic(4).unwrap();
        // R16G16B16A16_UINT (12): 8 bytes + VIEW_INTEGER
        let u16x4 = placed_typed(true, 12, 64);
        heap.make_at(s0, &u16x4).unwrap();
        assert_eq!(read_stride(s0), 8 | VIEW_INTEGER);

        // R16_SINT (59): 2 bytes + VIEW_INTEGER | VIEW_SIGNED
        let s16 = placed_typed(false, 59, 64);
        heap.make_at(s0 + 1, &s16).unwrap();
        assert_eq!(read_stride(s0 + 1), 2 | VIEW_INTEGER | VIEW_SIGNED);

        // R16G16B16A16_FLOAT (10): 8 bytes, no integer bits
        let f16x4 = placed_typed(true, 10, 64);
        heap.make_at(s0 + 2, &f16x4).unwrap();
        assert_eq!(read_stride(s0 + 2), 8);

        // Clearing / nulling / raw views overwrite stale bits cleanly.
        heap.make_null(s0);
        assert_eq!(read_stride(s0), 0);
        heap.null_raw_at(s0 + 1);
        assert_eq!(read_stride(s0 + 1), 0);
        heap.null_raw_uav_at(s0 + 2);
        assert_eq!(read_stride(s0 + 2), 0);

        // `make_listed` (both cold creation and cached copy hit) must populate strides.
        let mut slot_mem = [0u32; 8];
        crate::descriptor::record(slot_mem.as_mut_ptr() as u64, u16x4);
        let rec = [slot_mem[0], slot_mem[1], slot_mem[2]];
        assert!(heap.make_listed(0x1234, rec, s0).is_some());
        assert_eq!(read_stride(s0), 8 | VIEW_INTEGER);
        heap.make_null(s0 + 3);
        assert_eq!(read_stride(s0 + 3), 0);
        assert!(heap.make_listed(0x1234, rec, s0 + 3).is_some());
        assert_eq!(read_stride(s0 + 3), 8 | VIEW_INTEGER);
    }
}

/// What is known of a record a list's tables hold, in that recording of the
/// list ([`HostHeap::make_listed`]).
#[derive(Clone, Copy)]
pub(crate) struct Listed {
    pub(crate) kind: Option<victory_shader::native::ResourceType>,
    pub(crate) texture: bool,
    /// Exact host-copy identity the cached descriptor names.
    pub(crate) serial: Option<u64>,
    /// Read at this epoch of the list ([`crate::host::HostList::epoch`]) with
    /// this depth target tested: up to date; and whether it is that target's.
    pub(crate) ready: (u64, usize, bool),
    /// The title's slot last noted for it, and whether the draw read it.
    pub(crate) tabled: Option<(u32, bool)>,
}

struct ListView {
    view: View,
    /// Its descriptor's slot in [`ListViews`]; its raw twin's is the next.
    at: u32,
    twin: bool,
    stride_word: u32,
    kept: Kept,
    pin: Option<std::sync::Arc<TextureDescriptorPin>>,
    listed: Listed,
}

/// The descriptors a thread made for one recording of a list, by the record
/// they were made from, in a heap the card does not see.
///
/// The title's culling and lighting dispatches each bind a table of their own
/// that differs in one constant buffer, and the same thirty views beside it:
/// each was found, checked, made and brought up to date anew for every
/// dispatch, some 2,500 indirect dispatches in the one recording job the
/// frame waits for last (timeline waits-2: 24 of 65 ms). Here a list makes a
/// view once, as it makes a table once (`crate::draw::State::tables`), and
/// copies its descriptor.
struct ListViews {
    recording: u64,
    heap: ID3D12DescriptorHeap,
    step: usize,
    start: usize,
    made: std::collections::HashMap<[u32; 3], ListView, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
}

impl ListViews {
    const SLOTS: u32 = 8192;

    fn new() -> Option<ListViews> {
        let host = host()?;
        // SAFETY: plain object creation.
        unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: Self::SLOTS,
                    ..Default::default()
                })
                .ok()?;
            let step = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            Some(ListViews { recording: 0, heap, step, start, made: Default::default() })
        }
    }

    fn slot(&self, i: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(i < Self::SLOTS && !windows::core::Interface::as_raw(&self.heap).is_null());
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.start + i as usize * self.step }
    }
}

thread_local! {
    static LIST_VIEWS: std::cell::RefCell<Option<ListViews>> = const { std::cell::RefCell::new(None) };
}

/// The view the record `words` names, as this thread made it for `recording`.
pub(crate) fn listed_view(recording: u64, words: [u32; 3]) -> Option<View> {
    LIST_VIEWS.with(|views| {
        let views = views.borrow();
        let views = views.as_ref().filter(|v| v.recording == recording)?;
        let made = views.made.get(&words)?;
        let current = super::view_record(words)?;
        (made.view == current).then_some(current)
    })
}

/// Notes what is known of the record `words` in `recording`.
pub(crate) fn note_listed(recording: u64, words: [u32; 3], listed: Listed) {
    LIST_VIEWS.with(|views| {
        if let Some(views) = views.borrow_mut().as_mut().filter(|v| v.recording == recording)
            && let Some(made) = views.made.get_mut(&words)
        {
            made.listed = listed;
        }
    });
}

/// Whether a list makes a view its tables hold once (`VICTORY_LIST_VIEWS=0`:
/// for every table).
pub(crate) fn list_views() -> bool {
    crate::toggled!("VICTORY_LIST_VIEWS")
}

#[cfg(test)]
mod bake_flip_tests {
    use super::*;

    fn loan_fixture() -> (u64, u64, PendingFlipGuard) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let id = NEXT_PENDING_FLIP.fetch_add(1, Relaxed);
        // Distinct authored heap identity for each fixture; no real heap
        // or GPU object is accessed by the pending registry.
        let heap = u64::MAX - id;
        let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        pending.push(PendingListFlip {
            id,
            origin: (0x1234, 9),
            flip: Flip { after: 0, heap, index: 17, handle: 0, key: 22,
                late: Some(3), ahead_serial: Some((42, false)) },
            loaned: false,
        });
        PENDING_LIST_COUNT.store(pending.len(), Release);
        (heap, id, PendingFlipGuard(std::sync::atomic::AtomicU64::new(id)))
    }

    fn fixture_flips(heap: u64) -> Vec<Flip> {
        let mut flips = FLIPS.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, rest) = flips.drain(..).partition(|f| f.heap == heap);
        *flips = rest;
        mine
    }

    #[test]
    fn heap_flip_lifetime46_retirement_cancels_loan_and_late_worker_flip() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let (old, id, guard) = loan_fixture();
        let (new, new_id, new_guard) = loan_fixture();
        let alive = std::sync::Arc::new(AtomicBool::new(true));
        let replacement_alive = AtomicBool::new(true);
        let flip = |heap| Flip { after: 0, heap, index: 17, handle: 0, key: 22,
            late: Some(3), ahead_serial: Some((42, true)) };
        // Same descriptor index/key, different heap instance. A queued
        // worker result and an outstanding list loan both belong to old.
        enqueue_worker_flip(&alive, flip(old));
        enqueue_worker_flip(&replacement_alive, flip(new));
        NEW_PENDING.lock().unwrap().extend([(old, 17, 22), (new, 17, 22)]);
        let loan = loan_pending_list_flips(old).pop().unwrap();
        retire_flip_heap(old, &alive);
        assert!(!alive.load(Ordering::Acquire));
        // Actual originating submission and bake restoration arrive late.
        guard.submitted(81);
        loan.restore();
        enqueue_worker_flip(&alive, flip(old));
        assert!(fixture_flips(old).is_empty());
        assert!(take_pending_list_flip(id).is_none());
        assert!(loan_pending_list_flips(old).is_empty());
        assert_eq!(fixture_flips(new).len(), 1);
        {
            let pending = NEW_PENDING.lock().unwrap();
            assert!(!pending.contains(&(old, 17, 22)));
            assert!(pending.contains(&(new, 17, 22)));
        }
        new_guard.submitted(82);
        assert_eq!(fixture_flips(new)[0].after, 82);
        assert!(take_pending_list_flip(new_id).is_none());
        retire_flip_heap(new, &replacement_alive);
    }

    #[test]
    fn heap_flip_lifetime46_submission_during_loan_then_retirement_cannot_restore() {
        let (heap, id, guard) = loan_fixture();
        let alive = std::sync::atomic::AtomicBool::new(true);
        let loan = loan_pending_list_flips(heap).pop().unwrap();
        guard.submitted(99);
        retire_flip_heap(heap, &alive);
        loan.restore();
        assert!(take_pending_list_flip(id).is_none());
        assert!(fixture_flips(heap).is_empty());
    }

    #[test]
    fn pending_list_flip_loan33_submission_during_failed_bake_keeps_exact_serial() {
        let (heap, id, guard) = loan_fixture();
        let mut loans = loan_pending_list_flips(heap);
        assert_eq!(loans.len(), 1);
        let loan = loans.pop().unwrap();
        assert_eq!(loan.origin, (0x1234, 9));
        assert!(loan_pending_list_flips(heap).is_empty(), "another bake cannot borrow it");
        // Actual after-submit guard, fired while the request is borrowed.
        guard.submitted(81);
        guard.submitted(999); // an Fn callback must remain one-shot
        drop(guard); // disarmed guard must not cancel the loan
        assert!(fixture_flips(heap).is_empty());
        loan.restore();
        let ready = fixture_flips(heap);
        assert_eq!(ready.len(), 1);
        assert_eq!((ready[0].after, ready[0].index, ready[0].key), (81, 17, 22));
        assert_eq!(ready[0].ahead_serial, Some((42, false)));
        assert!(take_pending_list_flip(id).is_none());
        assert!(loan_pending_list_flips(heap).is_empty());
    }

    #[test]
    fn pending_list_flip_loan33_abandoned_origin_is_not_resurrected() {
        let (heap, id, guard) = loan_fixture();
        let loan = loan_pending_list_flips(heap).pop().unwrap();
        drop(guard);
        loan.restore();
        assert!(take_pending_list_flip(id).is_none());
        assert!(fixture_flips(heap).is_empty());
        assert!(loan_pending_list_flips(heap).is_empty());
    }

    #[test]
    fn pending_list_flip_loan33_restore_before_submission_or_consume_once() {
        let (heap, id, guard) = loan_fixture();
        loan_pending_list_flips(heap).pop().unwrap().restore();
        guard.submitted(82);
        let ready = fixture_flips(heap);
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].after, 82);
        assert!(take_pending_list_flip(id).is_none());
        for submit_first in [false, true] {
            let (heap, id, guard) = loan_fixture();
            let loan = loan_pending_list_flips(heap).pop().unwrap();
            if submit_first {
                guard.submitted(83);
                drop(loan); // successful bake consumes the obsolete request
            } else {
                drop(loan);
                guard.submitted(83);
            }
            assert!(take_pending_list_flip(id).is_none());
            assert!(fixture_flips(heap).is_empty(), "no duplicate promotion");
        }
    }

    #[test]
    fn pending_list_flip_loan33_zero_submission_cancels_request() {
        let (heap, id, guard) = loan_fixture();
        let loan = loan_pending_list_flips(heap).pop().unwrap();
        guard.submitted(0);
        loan.restore();
        assert!(take_pending_list_flip(id).is_none());
        assert!(fixture_flips(heap).is_empty());
    }

    #[test]
    fn pending_list_flips_promote_once_and_clean_up() {
        let heap = 0xdead_beefu64;
        let id1 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id2 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            pending.push(PendingListFlip {
                id: id1,
                origin: (1, 1),
                flip: Flip { after: 0, heap, index: 7, handle: 0, key: 11, late: Some(1), ahead_serial: None },
                loaned: false,
            });
            pending.push(PendingListFlip {
                id: id2,
                origin: (2, 1),
                flip: Flip { after: 0, heap, index: 8, handle: 0, key: 12, late: Some(1), ahead_serial: None },
                loaned: false,
            });
            PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        }
        let taken = take_pending_list_flip(id1).expect("id1 should be present");
        assert_eq!(taken.index, 7);
        assert!(take_pending_list_flip(id1).is_none(), "second take must be a no-op");
        remove_pending_list_flip(id2);
        assert!(take_pending_list_flip(id2).is_none(), "removed entry must be gone");
    }

    #[test]
    fn deferred_flip_closure_keeps_pending_entry_alive_until_called_or_dropped() {
        let heap = 0xcafe_babeu64;
        let id1 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let id2 = NEXT_PENDING_FLIP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        {
            let mut pending = PENDING_LIST_FLIPS.lock().unwrap_or_else(|e| e.into_inner());
            for (id, idx) in [(id1, 10), (id2, 11)] {
                pending.push(PendingListFlip {
                    id,
                    origin: (3, 1),
                    flip: Flip { after: 0, heap, index: idx, handle: 0, key: 20, late: Some(1), ahead_serial: None },
                    loaned: false,
                });
            }
            PENDING_LIST_COUNT.store(pending.len(), std::sync::atomic::Ordering::Release);
        }
        struct TestGuard(u64);
        impl TestGuard {
            fn id(&self) -> u64 {
                self.0
            }
        }
        impl Drop for TestGuard {
            fn drop(&mut self) {
                remove_pending_list_flip(self.0);
            }
        }
        let make_cb = |id: u64| -> Box<dyn Fn() -> Option<u32> + Send + 'static> {
            let guard = TestGuard(id);
            Box::new(move || take_pending_list_flip(guard.id()).map(|f| f.index))
        };
        let cb1 = make_cb(id1);
        let cb2 = make_cb(id2);
        // Must still be present after make_cb returns (guard moved, not dropped).
        assert_eq!(cb1(), Some(10));
        assert_eq!(cb1(), None);
        drop(cb2);
        assert!(take_pending_list_flip(id2).is_none(), "dropping uncalled closure cleans up entry");
    }
}

#[cfg(test)]
mod ahead_descriptor_admission_tests {
    use super::{dynamic_descriptor_ready, list_local_descriptor_matches};

    #[test]
    fn dynamic_descriptor_requires_the_exact_serial_and_this_lists_preparation() {
        assert!(dynamic_descriptor_ready(Some(41), Some(41), true));
        assert!(!dynamic_descriptor_ready(Some(41), Some(41), false));
        assert!(!dynamic_descriptor_ready(Some(41), Some(42), true));
        assert!(!dynamic_descriptor_ready(Some(41), None, true));
        assert!(!dynamic_descriptor_ready(None, None, true));
    }

    #[test]
    fn list_local_cache_hit_rejects_replaced_copy_then_dynamic_fallback_can_recover() {
        assert!(list_local_descriptor_matches(Some(41), Some(41)));
        assert!(!list_local_descriptor_matches(Some(41), Some(42)));
        assert!(!list_local_descriptor_matches(Some(41), None));
        assert!(list_local_descriptor_matches(None, None));
        // make_listed returns None on the mismatch; draw::prepare then makes
        // a fresh dynamic descriptor from serial 42 and checks its own list.
        assert!(dynamic_descriptor_ready(Some(42), Some(42), true));
        assert!(!dynamic_descriptor_ready(Some(41), Some(42), true));
    }
}
