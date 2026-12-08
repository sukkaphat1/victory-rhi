//! First uploads of textures picked by index on a copy queue of their own
//! (`VICTORY_UPLOAD_AHEAD`): read, detiled and copied by threads of ours as
//! soon as the texture pass has made them, and the slots that wait for them
//! shown when the copy has run. Recorded into the pass's list, as every other
//! upload is, the copy ran with the frame that needs it, so a slot that shows
//! its texture only after its upload ([`crate::descriptor::host::show_after`])
//! was black or grey in that frame, and in the next.
//!
//! Only a texture that no list has used is taken: made in the last second,
//! in the common state, and never asked for an upload before
//! ([`crate::resource::HostTexture::ahead`]). It stays in the common state
//! (a copy queue's copies leave it there), from which the card's shaders read
//! it as any texture.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering::{Acquire, AcqRel, Release, Relaxed}};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::Staging;
use crate::object::This;
use crate::resource::HostTexture;

/// Native admission remains closed independently of the ordinary ahead
/// switch. This is a separate transfer path, not a speculative allocation.
pub(crate) const RESERVED_COPY_QUEUE: bool = false;
// Separately qualified same-native restoration. No environment switch
// may open this path until the native cross-queue lifecycle is validated.
const IN_PLACE_COPY_QUEUE: bool = false;
// Multiple required preparations may overlap private queue execution.
// Keep the independent native admission closed until the full chain is
// validated on the actual adapter, including pressure and failure cases.
const BATCH_SUBMISSION_RESTORE: bool = false;

pub(crate) fn submission_restore_width() -> usize {
    if BATCH_SUBMISSION_RESTORE && IN_PLACE_COPY_QUEUE && private_copy_requested() { 4 } else { 1 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReservedSend {
    Alias,
    SignalMapping,
    WaitMapping,
    Copy,
    SignalCopy,
    WaitCopy,
}

#[derive(Debug, PartialEq, Eq)]
enum ReservedSendError<E> {
    Refused,
    Native(E),
}

fn reserved_send_ready(expected: usize, actual: usize, mapped: u32, all: u32) -> bool {
    expected != 0 && expected == actual && all != 0 && mapped == all
}

/// Only the direct queue may map the resource. Its alias barrier follows
/// that mapping, and the COPY queue's wait follows the alias signal.
/// The final direct wait orders the consumer AND its ordinary flight fence.
/// A failed step must not fall through to the consumer or retry the copy.
fn send_reserved<E>(admitted: bool, mut step: impl FnMut(ReservedSend) -> Result<(), E>)
    -> Result<(), ReservedSendError<E>> {
    use ReservedSend::*;
    if !admitted {
        return Err(ReservedSendError::Refused);
    }
    for op in [Alias, SignalMapping, WaitMapping, Copy, SignalCopy, WaitCopy] {
        step(op).map_err(ReservedSendError::Native)?;
    }
    Ok(())
}

struct ClosedTransferList {
    _allocator: ID3D12CommandAllocator,
    list: ID3D12CommandList,
}

impl ClosedTransferList {
    fn record(device: &ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE,
        record: impl FnOnce(&ID3D12GraphicsCommandList)) -> windows::core::Result<Self>
    {
        // SAFETY: newly created allocator/list, never reset or reused.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None)?;
            record(&list);
            list.Close()?;
            Ok(Self { _allocator: allocator, list: list.cast()? })
        }
    }
}

// A first-residency candidate is not in Resource::host.made yet. In
// particular no descriptor or ordinary command list can name its native
// identity. Its independent queue never has to wait for the main queue.
const INITIAL_LIMIT: u64 = 64 << 20;
static INITIAL_BYTES: AtomicU64 = AtomicU64::new(0);
static INITIAL_DISABLED: AtomicBool = AtomicBool::new(false);

static REQUIRED_RESTORE_BYTES: AtomicU64 = AtomicU64::new(0);
struct InitialCharge(u64, &'static AtomicU64);
impl Drop for InitialCharge {
    fn drop(&mut self) { self.1.fetch_sub(self.0, AcqRel); }
}
impl InitialCharge {
    // Split an already charged allocation without charging either part twice.
    fn split(&mut self, bytes: u64) -> Self {
        self.0 = self.0.checked_sub(bytes).expect("exact source charge");
        Self(bytes, self.1)
    }
}

// Reserve the failure-retention slot before issuing any native work.
// A failed signal must not need a new host allocation to keep its owners.
pub(crate) struct FlightQuarantine<T> {
    pending: Vec<T>,
    reserved: usize,
}
impl<T> FlightQuarantine<T> {
    pub(crate) const fn new() -> Self { Self { pending: Vec::new(), reserved: 0 } }
    fn reserve(&mut self) -> Option<()> {
        let needed = self.reserved.checked_add(1)?;
        self.pending.try_reserve(needed).ok()?;
        self.reserved = needed;
        Some(())
    }
    fn reserve_bounded(&mut self, limit: usize) -> Option<()> {
        if self.pending.len().checked_add(self.reserved)? >= limit { return None; }
        self.reserve()
    }
    fn release(&mut self) {
        self.reserved = self.reserved.checked_sub(1).expect("live quarantine reservation");
    }
    fn park(&mut self, flight: T) {
        self.release();
        debug_assert!(self.pending.len() < self.pending.capacity());
        self.pending.push(flight);
    }
    fn landed<const N: usize>(&mut self, mut seen: impl FnMut(&T) -> u64) -> [Option<T>; N] {
        self.landed_exact(|flight| (seen(flight), 1))
    }
    pub(crate) fn landed_exact<const N: usize>(&mut self, mut fence: impl FnMut(&T) -> (u64, u64)) -> [Option<T>; N] {
        let mut complete = std::array::from_fn(|_| None);
        let mut at = 0;
        for slot in &mut complete {
            while at < self.pending.len() {
                let (seen, wanted) = fence(&self.pending[at]);
                if fence_state(seen, wanted) == FenceState::Complete { break; }
                at += 1;
            }
            if at == self.pending.len() { break; }
            *slot = Some(self.pending.swap_remove(at));
        }
        complete
    }
}
pub(crate) struct QuarantineSlot<T: 'static> {
    pool: &'static Mutex<FlightQuarantine<T>>,
    active: bool,
}
impl<T> QuarantineSlot<T> {
    fn reserve(pool: &'static Mutex<FlightQuarantine<T>>) -> Option<Self> {
        pool.lock().unwrap_or_else(|e| e.into_inner()).reserve()?;
        Some(Self { pool, active: true })
    }
    pub(crate) fn reserve_bounded(pool: &'static Mutex<FlightQuarantine<T>>, limit: usize) -> Option<Self> {
        pool.lock().unwrap_or_else(|e| e.into_inner()).reserve_bounded(limit)?;
        Some(Self { pool, active: true })
    }
    pub(crate) fn park(mut self, flight: T) {
        self.pool.lock().unwrap_or_else(|e| e.into_inner()).park(flight);
        self.active = false;
    }
}
impl<T> Drop for QuarantineSlot<T> {
    fn drop(&mut self) {
        if self.active {
            self.pool.lock().unwrap_or_else(|e| e.into_inner()).release();
        }
    }
}

// Reuse already committed pool storage for private work as well as
// mandatory restoration. No speculative growth of the shared pool.
fn private_upload_source(host: &crate::host::Host, bytes: u64)
    -> Option<(Option<PrivateUploadReturn>, ID3D12Resource, u64, *mut u8)> {
    required_upload_source(
        || crate::pool::staging_reuse_only(host, bytes)
            .map(|(piece, buffer, base, data)| (Some(PrivateUploadReturn::Staging(piece)), buffer, base, data)),
        || host.upload_buffer_speculative(bytes).map(|(buffer, data, token)|
            (token.map(PrivateUploadReturn::Native), buffer, 0, data)),
    )
}
pub(super) fn private_source_bounds(base: u64, bytes: u64, width: u64) -> bool {
    bytes != 0 && base % 512 == 0 && base.checked_add(bytes).is_some_and(|end| end <= width)
}

fn immutable_copy_shape(desc: &D3D12_RESOURCE_DESC, heap: D3D12_HEAP_TYPE,
    base: u64, bytes: u64) -> bool {
    // UPLOAD resources have a fixed GENERIC_READ state, which includes
    // COPY_SOURCE. A GPU-writable/shared buffer needs a different
    // cross-queue state and visibility contract.
    heap == D3D12_HEAP_TYPE_UPLOAD && desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
        && desc.Layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR && desc.Flags == D3D12_RESOURCE_FLAG_NONE
        && private_source_bounds(base, bytes, desc.Width)
}

/// Validate the actual frozen source, independently of the allocator
/// that returned it. A refusal is before mapping and falls back to the
/// existing DIRECT copy path.
pub(super) fn immutable_copy_source(source: &ID3D12Resource, base: u64, bytes: u64) -> bool {
    let mut heap = D3D12_HEAP_PROPERTIES::default();
    unsafe { source.GetHeapProperties(Some(&mut heap), None) }.is_ok()
        && immutable_copy_shape(&unsafe { source.GetDesc() }, heap.Type, base, bytes)
}

struct InitialFlight {
    copy: HostTexture,
    staging: Arc<Staging>,
    coverage: u32,
    mip_upload: Option<super::PrivateMipUpload>,
    upload_bytes: u64,
    digest: super::Digest,
    levels: Option<Box<[super::Digest; 16]>>,
    raw_digest: Option<super::Digest>,
    origin: Option<ReplacementOrigin>,
    resource: usize,
    _charge: InitialCharge,
    // Publication and guest recapture may outlive the actual private copy.
    source: Arc<PrivateUploadOwner>,
    quarantine: Option<QuarantineSlot<InitialFlight>>,
    receipt: Arc<InitialQueueReceipt>,
    began: std::time::Instant,
}

struct PrivateCopyHandoff {
    queue: ID3D12CommandQueue,
    alias: ClosedTransferList,
    mapped: ID3D12Fence,
}

/// Exact unpublished destination, mapping queue and closed transfer.
/// The tile owner binds a weak receipt before mapping; the flight owns
/// the strong reference through publication or quarantine.
pub(crate) struct InitialQueueReceipt {
    device: ID3D12Device,
    mapping_queue: ID3D12CommandQueue,
    destination: ID3D12Resource,
    coverage: u32,
    command: ClosedTransferList,
    handoff: Option<PrivateCopyHandoff>,
    final_fence: ID3D12Fence,
    failed_direct: Option<FailedDirectDrain>,
    failed_handoff: Option<FailedHandoffDrain>,
    phase: RestoreIssuePhase,
    observation: Mutex<AcceptedPrivateFences>,
}

// SAFETY: D3D12 objects are free-threaded, command lists never reset,
// and the phase and private queue lock exclude a second issue.
unsafe impl Send for InitialQueueReceipt {}
unsafe impl Sync for InitialQueueReceipt {}

// These fences are private to a single occurrence and can only be
// signalled with 1. An impossible value is not a completion receipt.
fn private_fence_seen(seen: u64) -> u64 {
    if seen <= 1 { seen } else { u64::MAX }
}

fn private_retirement_seen(signalled: bool, seen: u64) -> u64 {
    if signalled { private_fence_seen(seen) } else { u64::MAX }
}

/// A successful Signal is necessary but not sufficient. Keep one
/// monotonic observation per native occurrence, shared by publication
/// and the earlier staging-source collector. Read native fences under
/// this lock so concurrent polls cannot manufacture a regression by
/// publishing their samples in reverse order.
#[derive(Default)]
struct AcceptedPrivateFences {
    seen: u8,
    invalid: bool,
}

impl AcceptedPrivateFences {
    fn observe(&mut self, expected: u8, read: impl FnOnce() -> ([u64; 3], bool)) -> Option<u8> {
        if self.invalid { return None; }
        let (values, healthy) = read();
        let mut seen = 0;
        for (i, value) in values.into_iter().enumerate() {
            let bit = 1 << i;
            if value > 1 || (value == 1 && expected & bit == 0) {
                self.invalid = true;
                return None;
            }
            if value == 1 { seen |= bit; }
        }
        if !healthy || self.seen & !seen != 0 {
            self.invalid = true;
            return None;
        }
        self.seen = seen;
        Some(seen)
    }
}

/// Sample the final fence first, then its predecessor fences. A later
/// observation of an accepted predecessor can only advance, not undo,
/// the physical dependency. Device health is checked after the reads.
fn observe_private_fences(observation: &Mutex<AcceptedPrivateFences>,
    device: &ID3D12Device, fences: [Option<&ID3D12Fence>; 3]) -> Option<u8> {
    let expected = fences.iter().enumerate().fold(0, |mask, (i, fence)|
        mask | if fence.is_some() { 1 << i } else { 0 });
    observation.lock().unwrap_or_else(|e| e.into_inner()).observe(expected, || unsafe {
        let mut values = [0; 3];
        for i in (0..3).rev() {
            values[i] = fences[i].map_or(0, |fence| fence.GetCompletedValue());
        }
        (values, device.GetDeviceRemovedReason().is_ok())
    })
}

#[test]
fn cpu_b192_private_transfer_observation_shared_by_source_and_publication() {
    let mut seen = AcceptedPrivateFences::default();
    assert_eq!(seen.observe(7, || ([1, 0, 0], true)), Some(1));
    assert_eq!(seen.observe(7, || ([1, 1, 0], true)), Some(3));
    // Source can land independently, but publication needs all three.
    assert_eq!(seen.observe(7, || ([1, 1, 1], true)), Some(7));
    assert_eq!(seen.observe(7, || ([1, 0, 1], true)), None);
    assert_eq!(seen.observe(7, || panic!("regression is terminal")), None);
    for (expected, values, healthy) in [
        (4, [0, 0, 1], false), (4, [1, 0, 1], true),
        (5, [1, 0, u64::MAX], true), (7, [1, 2, 1], true),
    ] {
        let mut seen = AcceptedPrivateFences::default();
        assert_eq!(seen.observe(expected, || (values, healthy)), None);
        assert_eq!(seen.observe(expected, || panic!("invalid receipt remains terminal")), None);
    }
    let mut direct = AcceptedPrivateFences::default();
    assert_eq!(direct.observe(4, || ([0, 0, 0], true)), Some(0));
    assert_eq!(direct.observe(4, || ([0, 0, 1], true)), Some(4));
    let mut initial = AcceptedPrivateFences::default();
    assert_eq!(initial.observe(5, || ([1, 0, 0], true)), Some(1));
    assert_eq!(initial.observe(5, || ([1, 0, 1], true)), Some(5));
}

// A failed final DIRECT signal cannot publish copied contents. A distinct
// one-shot fence on the same queue can nevertheless prove that the actual
// list, source and destination have no remaining users from this occurrence.
// Never apply this shortcut to a multi-queue handoff.
struct FailedDirectDrain {
    fence: ID3D12Fence,
    state: Mutex<DirectDrainState>,
}

#[derive(Default)]
struct DirectDrainState {
    attempted: bool,
    accepted: bool,
    landed: bool,
    invalid: bool,
}

impl DirectDrainState {
    fn issue(&mut self, send: impl FnOnce() -> bool) {
        if self.attempted { return; }
        self.attempted = true;
        self.accepted = send();
    }

    fn observe(&mut self, read: impl FnOnce() -> (u64, bool)) -> u64 {
        if !self.accepted || self.invalid { return u64::MAX; }
        let (seen, healthy) = read();
        if !healthy || seen > 1 || (self.landed && seen != 1) {
            self.invalid = true;
            return u64::MAX;
        }
        self.landed = seen == 1;
        seen
    }
}

impl FailedDirectDrain {
    fn create(device: &ID3D12Device, final_fence: &ID3D12Fence) -> Option<Self> {
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()? };
        if fence.as_raw() == final_fence.as_raw() { return None; }
        Some(Self { fence, state: Mutex::new(DirectDrainState::default()) })
    }

    fn issue(&self, device: &ID3D12Device, queue: &ID3D12CommandQueue) {
        // The receipt's issue phase already serializes this occurrence.
        // Mark the attempt before the native call; a failed second signal
        // is terminal even if a numeric value subsequently appears.
        self.state.lock().unwrap_or_else(|e| e.into_inner()).issue(|| unsafe {
            device.GetDeviceRemovedReason().is_ok() && queue.Signal(&self.fence, 1).is_ok()
        });
    }

    fn seen(&self, device: &ID3D12Device) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).observe(|| unsafe {
            (self.fence.GetCompletedValue(), device.GetDeviceRemovedReason().is_ok())
        })
    }
}

// A failed cross-queue operation may still have reached its target. The
// last attempted queue must drain, and every accepted predecessor signal
// must independently land. A failed Wait is included in the attempted
// prefix, but its predecessor Signal was accepted before issuing it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FailedHandoffPrefix {
    target: RestoreQueueRole,
    accepted: u8,
    possible: u8,
}

#[derive(Default)]
struct HandoffDrainState {
    prefix: Option<FailedHandoffPrefix>,
    drain: DirectDrainState,
    observed: u8,
    invalid: bool,
}

impl HandoffDrainState {
    fn issue(&mut self, prefix: FailedHandoffPrefix, send: impl FnOnce() -> bool) {
        if self.prefix.is_some() { return; }
        self.prefix = Some(prefix);
        self.drain.issue(send);
    }

    fn observe_originals(&mut self, fences: [u64; 3], healthy: bool) -> Option<u8> {
        let prefix = self.prefix?;
        if self.invalid { return None; }
        let mut observed = 0;
        for (i, value) in fences.into_iter().enumerate() {
            if value > 1 || (value == 1 && prefix.possible & (1 << i) == 0) {
                self.invalid = true;
                return None;
            }
            if value == 1 { observed |= 1 << i; }
        }
        if !healthy || self.observed & !observed != 0 {
            self.invalid = true;
            return None;
        }
        self.observed = observed;
        Some(observed)
    }

    fn observe(&mut self, read: impl FnOnce() -> ([u64; 3], u64, bool)) -> u64 {
        let Some(prefix) = self.prefix else { return u64::MAX; };
        if self.invalid || !self.drain.accepted || self.drain.invalid { return u64::MAX; }
        let (fences, marker, healthy) = read();
        let Some(observed) = self.observe_originals(fences, healthy) else { return u64::MAX; };
        match self.drain.observe(|| (marker, healthy)) {
            1 if observed & prefix.accepted == prefix.accepted => 1,
            0 | 1 => 0,
            _ => u64::MAX,
        }
    }

    // Restore source is read only by COPY. Its earlier accepted COPY
    // signal is independently sufficient, even if the final queue's
    // marker was refused. Never use the numeric value of a failed signal.
    fn source_landed(&mut self, read: impl FnOnce() -> ([u64; 3], bool)) -> bool {
        if self.invalid || self.drain.invalid
            || !self.prefix.is_some_and(|prefix| prefix.accepted & 3 == 3) { return false; }
        let (fences, healthy) = read();
        self.observe_originals(fences, healthy).is_some_and(|seen| seen & 3 == 3)
    }
}

struct FailedHandoffDrain {
    fence: ID3D12Fence,
    state: Mutex<HandoffDrainState>,
}

impl FailedHandoffDrain {
    fn create(device: &ID3D12Device, originals: &[&ID3D12Fence]) -> Option<Self> {
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()? };
        if originals.iter().any(|original| original.as_raw() == fence.as_raw()) { return None; }
        Some(Self { fence, state: Mutex::new(HandoffDrainState::default()) })
    }

    fn issue(&self, prefix: FailedHandoffPrefix, device: &ID3D12Device, queue: &ID3D12CommandQueue) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).issue(prefix, || unsafe {
            device.GetDeviceRemovedReason().is_ok() && queue.Signal(&self.fence, 1).is_ok()
        });
    }

    fn seen(&self, device: &ID3D12Device, originals: [&ID3D12Fence; 2], third: Option<&ID3D12Fence>) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).observe(|| unsafe {
            ([originals[0].GetCompletedValue(), originals[1].GetCompletedValue(),
                third.map_or(0, |fence| fence.GetCompletedValue())],
                self.fence.GetCompletedValue(), device.GetDeviceRemovedReason().is_ok())
        })
    }

    fn restore_source_landed(&self, device: &ID3D12Device, originals: [&ID3D12Fence; 3]) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).source_landed(|| unsafe {
            (originals.map(|fence| fence.GetCompletedValue()), device.GetDeviceRemovedReason().is_ok())
        })
    }
}

#[test]
fn cpu_b186_failed_direct_drain_retires_owners_without_publication() {
    let phase = RestoreIssuePhase::new();
    assert!(phase.begin_mapping() && phase.mapped());
    let mut drain = DirectDrainState::default();
    assert!(!phase.issue(|| {
        drain.issue(|| true);
        false
    }));
    assert!(phase.failed() && !phase.signalled());
    assert!(!phase.issue(|| panic!("never replay native commands")));
    drain.issue(|| panic!("never repeat drain signal"));
    let mut quarantine = FlightQuarantine::new();
    quarantine.reserve().unwrap();
    quarantine.park(42u32);
    static LEDGER: AtomicU64 = AtomicU64::new(0);
    assert!(charge_bytes(&LEDGER, 96, 96));
    let mut destination = InitialCharge(96, &LEDGER);
    let source = Mutex::new(Some(destination.split(32)));
    let pending = drain.observe(|| (0, true));
    assert_eq!(quarantine.landed::<1>(|_| pending), [None]);
    assert!(take_landed_restore_source(&source, || pending == 1).is_none());
    assert_eq!(LEDGER.load(Acquire), 96);
    let landed = drain.observe(|| (1, true));
    drop(take_landed_restore_source(&source, || landed == 1));
    assert_eq!(LEDGER.load(Acquire), 64);
    assert!(take_landed_restore_source(&source, || panic!("source already returned")).is_none());
    assert_eq!(quarantine.landed::<1>(|_| landed), [Some(42)]);
    assert_eq!(quarantine.landed::<1>(|_| landed), [None]);
    assert_eq!(private_retirement_seen(phase.signalled(), landed), u64::MAX);
    assert!(!restored_contents_complete(phase.signalled(), landed, false));
    drop(destination);
    assert_eq!(LEDGER.load(Acquire), 0);
}

#[test]
fn cpu_b186_failed_direct_drain_requires_accepted_healthy_monotonic_fence() {
    let mut refused = DirectDrainState::default();
    assert_eq!(refused.observe(|| panic!("unissued fence")), u64::MAX);
    refused.issue(|| false);
    refused.issue(|| panic!("failed drain is terminal"));
    assert_eq!(refused.observe(|| panic!("unaccepted fence")), u64::MAX);
    for (seen, healthy) in [(1, false), (2, true), (u64::MAX, true)] {
        let mut drain = DirectDrainState::default();
        drain.issue(|| true);
        assert_eq!(drain.observe(|| (seen, healthy)), u64::MAX);
        assert_eq!(drain.observe(|| panic!("invalid fence is terminal")), u64::MAX);
    }
    let mut regressed = DirectDrainState::default();
    regressed.issue(|| true);
    assert_eq!(regressed.observe(|| (1, true)), 1);
    assert_eq!(regressed.observe(|| (0, true)), u64::MAX);
    assert_eq!(regressed.observe(|| panic!("regressed fence is terminal")), u64::MAX);
}

fn initial_copy_completion(mapped: u64, copied: u64) -> u64 {
    if mapped > 1 || copied > 1 { return u64::MAX; }
    if mapped == 1 && copied == 1 { 1 } else { 0 }
}

#[test]
fn cpu_b144_private_copy_requires_both_fences_and_bounded_retirement() {
    for mapped in [0, 1, 2, u64::MAX] {
        for copied in [0, 1, 2, u64::MAX] {
            let seen = initial_copy_completion(mapped, copied);
            assert_eq!(fence_state(seen, 1) == FenceState::Complete, mapped == 1 && copied == 1);
            assert_eq!(seen == u64::MAX, mapped > 1 || copied > 1);
            assert_eq!(private_retirement_seen(false, seen), u64::MAX);
        }
    }
    let mut pool = FlightQuarantine::new();
    for _ in 0..18 { pool.reserve().unwrap(); }
    let capacity = pool.pending.capacity();
    pool.release();
    for i in 0..17 { pool.park((i, if i < 15 { 1 } else if i == 15 { 0 } else { u64::MAX })); }
    assert_eq!(pool.reserved, 0);
    assert_eq!(pool.pending.capacity(), capacity);
    assert_eq!(pool.landed::<8>(|v| v.1).into_iter().flatten().count(), 8);
    assert_eq!(pool.landed::<8>(|v| v.1).into_iter().flatten().count(), 7);
    assert_eq!(pool.pending.len(), 2);
    assert!(pool.pending.iter().all(|v| v.1 != 1));
}

#[test]
fn cpu_b144_private_staging_checks_exact_rebased_extent() {
    assert!(private_source_bounds(512, 65536, 66048));
    assert!(!private_source_bounds(512, 65536, 66047));
    assert!(!private_source_bounds(1, 65536, u64::MAX));
    assert!(!private_source_bounds(u64::MAX & !511, 65536, u64::MAX));
    assert!(!private_source_bounds(0, 0, 0));
    let mut desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 66048,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
    };
    assert!(immutable_copy_shape(&desc, D3D12_HEAP_TYPE_UPLOAD, 512, 65536));
    assert!(!immutable_copy_shape(&desc, D3D12_HEAP_TYPE_UPLOAD, 1024, 65536));
    assert!(!immutable_copy_shape(&desc, D3D12_HEAP_TYPE_CUSTOM, 512, 65536));
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    assert!(!immutable_copy_shape(&desc, D3D12_HEAP_TYPE_UPLOAD, 512, 65536));
}
impl InitialFlight {
    fn completion_seen(&self) -> u64 {
        self.receipt.completion_seen()
    }
    fn physical_seen(&self) -> u64 {
        self.receipt.physical_seen()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrivateCopyStep {
    Alias,
    SignalMapping,
    WaitMapping,
    Copy,
    SignalComplete,
}

// Unlike the ordinary reserved prelude, the destination is private.
// No consumer needs a queue wait: it can only acquire a completed
// generation after the final COPY fence has physically landed.
fn send_private_copy<E>(mut step: impl FnMut(PrivateCopyStep) -> Result<(), E>) -> Result<(), (PrivateCopyStep, E)> {
    use PrivateCopyStep::*;
    for op in [Alias, SignalMapping, WaitMapping, Copy, SignalComplete] {
        step(op).map_err(|error| (op, error))?;
    }
    Ok(())
}

fn initial_failed_prefix(step: PrivateCopyStep) -> Option<FailedHandoffPrefix> {
    use PrivateCopyStep::*;
    let (target, accepted, possible) = match step {
        SignalMapping => (RestoreQueueRole::Prepare, 0, 1),
        WaitMapping => (RestoreQueueRole::Copy, 1, 1),
        SignalComplete => (RestoreQueueRole::Copy, 1, 3),
        // ExecuteCommandLists has no failure return.
        Alias | PrivateCopyStep::Copy => return None,
    };
    Some(FailedHandoffPrefix { target, accepted, possible })
}

fn initial_identity_matches(expected: usize, actual: usize, coverage: u32, mapped: u32) -> bool {
    expected != 0 && expected == actual && coverage != 0 && coverage == mapped
}

pub(crate) fn resource_on_device(resource: &ID3D12Resource, device: &ID3D12Device) -> bool {
    let mut owner: Option<ID3D12Device> = None;
    (unsafe { resource.GetDevice(&mut owner).is_ok() })
        && owner.is_some_and(|owner| owner.as_raw() == device.as_raw())
}

impl InitialQueueReceipt {
    pub(crate) fn device(&self) -> &ID3D12Device { &self.device }
    pub(crate) fn mapping_queue(&self) -> &ID3D12CommandQueue { &self.mapping_queue }
    pub(crate) fn destination(&self) -> &ID3D12Resource { &self.destination }
    pub(crate) fn coverage(&self) -> u32 { self.coverage }
    pub(crate) fn begin_mapping(&self) -> bool { self.phase.begin_mapping() }
    pub(crate) fn mark_mapped(&self, mapped: u32) -> bool {
        mapped == self.coverage && mapped != 0 && self.phase.mapped()
    }
    fn issue(&self, locked_queue: &ID3D12CommandQueue) -> bool {
        if self.mapping_queue.as_raw() != locked_queue.as_raw() { return false; }
        self.phase.issue(|| {
            if let Some(handoff) = &self.handoff {
                let sent = send_private_copy(|step| unsafe {
                    match step {
                        PrivateCopyStep::Alias => self.mapping_queue.ExecuteCommandLists(&[Some(handoff.alias.list.clone())]),
                        PrivateCopyStep::SignalMapping => self.mapping_queue.Signal(&handoff.mapped, 1)?,
                        PrivateCopyStep::WaitMapping => handoff.queue.Wait(&handoff.mapped, 1)?,
                        PrivateCopyStep::Copy => handoff.queue.ExecuteCommandLists(&[Some(self.command.list.clone())]),
                        PrivateCopyStep::SignalComplete => handoff.queue.Signal(&self.final_fence, 1)?,
                    }
                    Ok::<(), windows::core::Error>(())
                });
                if let Err((step, _)) = &sent {
                    if let (Some(drain), Some(prefix)) = (&self.failed_handoff, initial_failed_prefix(*step)) {
                        let target = match prefix.target {
                            RestoreQueueRole::Prepare => &self.mapping_queue,
                            RestoreQueueRole::Copy => &handoff.queue,
                            RestoreQueueRole::Restore => unreachable!("initial copy has no restore queue"),
                        };
                        drain.issue(prefix, &self.device, target);
                    }
                }
                sent.is_ok()
            } else {
                unsafe {
                    self.mapping_queue.ExecuteCommandLists(&[Some(self.command.list.clone())]);
                    let sent = self.mapping_queue.Signal(&self.final_fence, 1).is_ok();
                    if !sent {
                        if let Some(drain) = &self.failed_direct {
                            drain.issue(&self.device, &self.mapping_queue);
                        }
                    }
                    sent
                }
            }
        })
    }
    fn signalled(&self) -> bool { self.phase.signalled() }
    fn completion_seen(&self) -> u64 {
        if !self.signalled() { return u64::MAX; }
        let mapped = self.handoff.as_ref().map(|handoff| &handoff.mapped);
        let expected = if mapped.is_some() { 5 } else { 4 };
        observe_private_fences(&self.observation, &self.device, [mapped, None, Some(&self.final_fence)])
            .map_or(u64::MAX, |seen| u64::from(seen == expected))
    }
    fn retirement_seen(&self) -> u64 {
        private_retirement_seen(self.signalled(), self.completion_seen())
    }
    fn physical_seen(&self) -> u64 {
        if self.phase.failed() {
            if let Some(handoff) = &self.handoff {
                return self.failed_handoff.as_ref().map_or(u64::MAX, |drain|
                    drain.seen(&self.device, [&handoff.mapped, &self.final_fence], None));
            }
            return self.failed_direct.as_ref().map_or(u64::MAX, |drain| drain.seen(&self.device));
        }
        self.retirement_seen()
    }
    pub(crate) fn completed_fence(&self, native: usize, held: u32) -> Option<&ID3D12Fence> {
        (initial_identity_matches(self.destination.as_raw() as usize, native, self.coverage, held)
            && self.retirement_seen() == 1).then_some(&self.final_fence)
    }
}

#[test]
fn cpu_b166_initial_receipt_requires_exact_destination_and_mapped_coverage() {
    assert!(initial_identity_matches(1, 1, 0b110, 0b110));
    assert!(!initial_identity_matches(1, 2, 0b110, 0b110));
    assert!(!initial_identity_matches(0, 0, 0b110, 0b110));
    assert!(!initial_identity_matches(1, 1, 0b110, 0b100));
    assert!(!initial_identity_matches(1, 1, 0b110, 0b111));
    assert!(!initial_identity_matches(1, 1, 0, 0));
    let phase = RestoreIssuePhase::new();
    assert!(phase.begin_mapping());
    assert!(!phase.issue(|| panic!("mapping not admitted")));
    assert!(phase.mapped());
    assert!(phase.issue(|| true));
    assert!(phase.signalled());
    assert!(!phase.issue(|| panic!("initial receipt must not issue twice")));
}

fn private_copy_requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIRTUAL_TEXTURE_PRIVATE_COPY")
        .is_some_and(|value| value == "1"))
}

/// Hash the exact conservative canonical source blocks read by
/// reserved_source_levels, across every array slice. A console packed
/// tail is one source block; changing any of it marks every sibling.
/// No claim is made from geometry or a partially captured chain.
pub(super) fn private_source_levels(layout: &victory_formats::texture::Layout, read: &[u8])
    -> Option<Box<[super::Digest; 16]>> {
    if read.len() as u64 != layout.size { return None; }
    private_level_blocks(layout, super::mip_mask(layout.mips.len())?, [0, u64::MAX],
        |start, end| Some(super::digest(read.get(start..end)?)))
}

/// Shared geometry for full snapshot proof and selected-range
/// revalidation. A tail read covers the entire source packing block,
/// even if the native view only needs one mip in it.
pub(super) fn visit_private_blocks(layout: &victory_formats::texture::Layout,
    requested: u32, [first, limit]: [u64; 2],
    mut visit: impl FnMut(u32, std::ops::Range<usize>) -> Option<()>)
    -> Option<()> {
    let count = layout.mips.len();
    let tail = layout.first_tail_mip as usize;
    if !(1..=16).contains(&count) || !(1..=64).contains(&layout.slices)
        || tail > count || requested == 0 || requested & !super::mip_mask(count)? != 0
        || first >= count as u64 || requested & ((1u32 << first) - 1) != 0
        || layout.slice_size.checked_mul(u64::from(layout.slices))? != layout.size
        || !layout.addressable() { return None; }
    for slice in 0..layout.slices {
        let mut block = |mip: usize, mask: u32| -> Option<()> {
            let range = layout.canonical_2d_source_block(mip as u32, slice).ok()?;
            if range.end as u64 > limit { return None; }
            visit(mask, range)
        };
        for mip in 0..tail {
            if requested & (1 << mip) == 0 { continue; }
            block(mip, 1 << mip)?;
        }
        let tail_mask = requested & !((1u32 << tail) - 1);
        if tail < count && tail_mask != 0 {
            block(tail, tail_mask)?;
        }
    }
    Some(())
}

fn fold_private_levels(levels: &mut [super::Digest; 16], mask: u32, block: super::Digest) {
    for (mip, level) in levels.iter_mut().enumerate() {
        if mask & (1 << mip) == 0 { continue; }
        let mut pair = [0u8; 32];
        pair[..16].copy_from_slice(&level.0.to_le_bytes());
        pair[16..].copy_from_slice(&block.0.to_le_bytes());
        *level = super::digest(&pair);
    }
}

fn private_level_blocks(layout: &victory_formats::texture::Layout,
    requested: u32, judgement: [u64; 2],
    mut read: impl FnMut(usize, usize) -> Option<super::Digest>)
    -> Option<Box<[super::Digest; 16]>> {
    let mut levels = Box::new([super::digest(&[]); 16]);
    visit_private_blocks(layout, requested, judgement, |mask, range| {
        fold_private_levels(&mut levels, mask, read(range.start, range.end)?);
        Some(())
    })?;
    Some(levels)
}

/// A qualified SRV can only access its exact pinned native mip range.
/// Re-read that range rather than the entire logical texture. Missing
/// per-level proof uses the legacy full-chain check; failed selected
/// reads or mismatches never authorize use by themselves.
pub(crate) fn private_range_current(resource: This, copy: &HostTexture, requested: u32) -> Option<bool> {
    let tiled = copy.tiled.as_ref()?;
    if !tiled.has_private_level_proof() { return None; }
    let Some(staging) = &copy.sparse_source else { return Some(false); };
    let Some(alias_receipt) = crate::resource::private_span_receipt(resource) else { return Some(false); };
    if staging.serial != copy.serial || !staging.on_demand || staging.buffer.is_some()
        || !staging.initial_source_current(resource) || staging.read as u64 > INITIAL_LIMIT {
        return Some(false);
    }
    let levels = capture_private_range(staging, requested);
    Some(levels.is_some_and(|levels| staging.initial_source_current(resource)
        && crate::resource::private_span_current(resource, alias_receipt)
        && tiled.private_level_current(requested, &levels)))
}

pub(super) fn capture_private_range(staging: &Staging, requested: u32)
    -> Option<Box<[super::Digest; 16]>> {
    let judgement = staging.judgement();
    let mut largest = 0;
    visit_private_blocks(&staging.layout, requested, judgement, |_, range| {
        if range.end > staging.read { return None; }
        largest = largest.max(range.len());
        Some(())
    })?;
    // These consumers require only a digest, not an upload snapshot.
    // Bound newly requested scratch even for a large canonical block.
    // The original whole-block qualification and final producer receipt
    // remain mandatory under the same mapping lease.
    const DIGEST_SCRATCH: usize = 1 << 20;
    super::with_reserved_read(largest.min(DIGEST_SCRATCH), |scratch| {
        staging.private_capture(judgement, |source| {
            private_level_blocks(&staging.layout, requested, judgement, |start, end| {
                let bytes = end.checked_sub(start)?;
                let address = (staging.memory as usize).checked_add(start)?;
                if bytes > scratch.len() && !source.committed(address, bytes) { return None; }
                super::digest_read(bytes, scratch, |offset, out| {
                    source.read(address.checked_add(offset)?, out).then_some(())
                })
            })
        })
    })
}

#[test]
fn cpu_b210_selected_digest_uses_bounded_scratch_and_refuses_partial_read() {
    let bytes: Vec<u8> = (0..(2 * (1 << 20) + 73)).map(|i| (i % 251) as u8).collect();
    // Golden outputs calculated from the unchanged pre-B210 algorithm.
    for (len, expected) in [
        (0, 0xc5a718dea03f8951e234e420255d53edu128),
        (1, 0xaa6b384f31548f92501cb442254eb018),
        (63, 0x411cb745536b18730d002559d106963d),
        (64, 0x907ae06d11c77074b3c055e5a8c58d2b),
        (65, 0xc18911b9273c6f4dd9d9ae5ed9b12264),
        (129, 0x284b23556fd2ce1531f2065ab76259ba),
        (4097, 0x1008158e6c42ab1a62ae8891a75910b2),
    ] {
        assert_eq!(super::digest(&bytes[..len]), super::Digest(expected));
    }
    let mut scratch = vec![0; 1 << 20];
    let mut seen = Vec::new();
    let digest = super::digest_read(bytes.len(), &mut scratch, |at, out| {
        seen.push((at, out.len()));
        out.copy_from_slice(bytes.get(at..at + out.len())?);
        Some(())
    });
    assert_eq!(digest, Some(super::digest(&bytes)));
    assert_eq!(seen, [(0, 1 << 20), (1 << 20, 1 << 20), (2 << 20, 73)]);
    for len in [0, 1, 63, 64, 65, 127, 128, 129, 4096, 4097, bytes.len()] {
        let mut odd = [0u8; 1031];
        assert_eq!(super::digest_read(len, &mut odd, |at, out| {
            out.copy_from_slice(bytes.get(at..at + out.len())?);
            Some(())
        }), Some(super::digest(&bytes[..len])));
    }
    for fail_at in [0, 1 << 20, 2 << 20] {
        assert!(super::digest_read(bytes.len(), &mut scratch, |at, out| {
            if at == fail_at { return None; }
            out.copy_from_slice(bytes.get(at..at + out.len())?);
            Some(())
        }).is_none());
    }
}

#[test]
fn cpu_b161_eviction_capture_hashes_only_resident_slice_and_tail_blocks() {
    use crate::tiles::EvictionCaptureScope;
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
    for element_bytes in [8, 16] {
        let layout = Layout::new(&Desc { dimension: Dimension::Tex2d,
            width: 1024, height: 1024, depth: 4, mips: 10, element_bytes,
            block: 4, samples: 1, swizzle: Swizzle::SW_64KB_S }).unwrap();
        let tail = layout.first_tail_mip;
        assert!(tail > 1 && tail < 9);
        let all = super::mip_mask(layout.mips.len()).unwrap();
        let coverage = (1 << 1) | (all & !((1 << tail) - 1));
        let mut source = vec![0x39; layout.size as usize];
        let prior = private_source_levels(&layout, &source).unwrap();
        let mut expected = Vec::new();
        for slice in 0..layout.slices {
            for mip in [1, tail] {
                expected.push(layout.canonical_2d_source_block(mip, slice).unwrap());
            }
        }
        let capture = |bytes: &[u8], missing: Option<usize>| {
            let mut seen = Vec::new();
            let proof = EvictionCaptureScope::Selected(coverage).capture(|mask|
                private_level_blocks(&layout, mask, [0, u64::MAX], |start, end| {
                    let range = start..end;
                    assert!(expected.contains(&range));
                    if missing == Some(start) { return None; }
                    seen.push(range.clone());
                    Some(super::digest(bytes.get(range)?))
                }), || panic!("partial eviction may not capture the full chain"));
            if proof.is_some() {
                assert_eq!(seen, expected);
                assert_eq!(seen.len(), 8);
                assert!(seen.iter().map(|range| range.len()).sum::<usize>() < bytes.len());
            }
            proof
        };
        // Changes outside resident groups are irrelevant; no access
        // to those source blocks is made by the selected capture.
        let unmapped = layout.canonical_2d_source_block(0, 2).unwrap();
        source[unmapped.start] ^= 0x55;
        let proof = capture(&source, None).unwrap();
        assert!(proof.full_digest().is_none());
        assert!(selected_levels_match(coverage, &prior, proof.levels().unwrap()));
        for block in &expected {
            assert!(capture(&source, Some(block.start)).is_none());
        }
        // Mutations in different slices invalidate precisely their
        // standard group or all siblings of the shared console tail.
        let standard = layout.canonical_2d_source_block(1, 3).unwrap();
        source[standard.start] ^= 0x55;
        let proof = capture(&source, None).unwrap();
        let levels = proof.levels().unwrap();
        assert_ne!(levels[1], prior[1]);
        for mip in tail as usize..10 { assert_eq!(levels[mip], prior[mip]); }
        let packed = layout.canonical_2d_source_block(tail, 2).unwrap();
        source[packed.start] ^= 0x55;
        let proof = capture(&source, None).unwrap();
        let levels = proof.levels().unwrap();
        for mip in tail as usize..10 { assert_ne!(levels[mip], prior[mip]); }
    }
}

/// Check precisely the same ranges that the compact restore would
/// read. This is a commitment preflight only, never a retained byte
/// capture or a substitute for the submission-time source proof.
fn selected_source_committed(layout: &victory_formats::texture::Layout,
    coverage: u32, judgement: [u64; 2], base: usize, read: usize,
    mut committed: impl FnMut(usize, usize) -> bool) -> bool {
    if base == 0 || layout.size != read as u64 || base.checked_add(read).is_none() {
        return false;
    }
    visit_private_blocks(layout, coverage, judgement, |_, range| {
        if range.end > read { return None; }
        let address = base.checked_add(range.start)?;
        let bytes = range.len();
        address.checked_add(bytes)?;
        committed(address, bytes).then_some(())
    }).is_some()
}

pub(crate) fn pending_selected_source_committed(resource: This, copy: &HostTexture,
    coverage: u32) -> bool {
    let Some(staging) = &copy.sparse_source else { return false; };
    let Some(tiled) = copy.tiled.as_ref() else { return false; };
    let all = tiled.every_level();
    if coverage == 0 || coverage == all || coverage & !all != 0
        || staging.serial != copy.serial || !staging.on_demand || staging.buffer.is_some()
        || staging.first != 0 || staging.level0 != 0 || staging.read as u64 > INITIAL_LIMIT
        || super::mip_mask(staging.layout.mips.len()) != Some(all)
        || staging.layout.slices != tiled.layers()
        || !staging.initial_source_current(resource) {
        return false;
    }
    let judgement = staging.judgement();
    let alias_receipt = crate::resource::private_span_receipt(resource);
    let committed = staging.private_capture(judgement, |source| {
        selected_source_committed(&staging.layout, coverage, judgement,
            staging.memory as usize, staging.read,
            |address, bytes| source.committed(address, bytes)).then_some(())
    }).is_some();
    committed && staging.initial_source_current(resource) && alias_receipt.is_some()
        && alias_receipt.is_some_and(|receipt| crate::resource::private_span_current(resource, receipt))
}

#[test]
fn cpu_b160_pending_commitment_checks_exact_selected_all_slice_blocks() {
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
    for element_bytes in [8, 16] {
        let layout = Layout::new(&Desc { dimension: Dimension::Tex2d,
            width: 1024, height: 1024, depth: 4, mips: 10, element_bytes,
            block: 4, samples: 1, swizzle: Swizzle::SW_64KB_S }).unwrap();
        let tail = layout.first_tail_mip;
        assert!(tail > 1 && tail < 9);
        let coverage = (1 << 1) | (1 << tail) | (1 << 9);
        let base = 0x10000usize;
        let read = layout.size as usize;
        let mut checked = Vec::new();
        assert!(selected_source_committed(&layout, coverage, [0, u64::MAX], base, read,
            |address, bytes| {
                checked.push((address, bytes));
                true
            }));
        let mut expected = Vec::new();
        for slice in 0..4 {
            for mip in [1, tail] {
                let block = layout.canonical_2d_source_block(mip, slice).unwrap();
                expected.push((base + block.start, block.len()));
            }
        }
        assert_eq!(checked, expected);
        assert_eq!(checked.len(), 8);
        assert!(checked.iter().map(|(_, bytes)| bytes).sum::<usize>() < read);
        // Every exact slice and canonical packed block is necessary.
        for &(missing, _) in &expected {
            assert!(!selected_source_committed(&layout, coverage, [0, u64::MAX], base, read,
                |address, _| address != missing));
        }
        assert!(!selected_source_committed(&layout, coverage, [2, u64::MAX], base, read,
            |_, _| unreachable!()));
        let (last, len) = *expected.last().unwrap();
        assert!(!selected_source_committed(&layout, coverage, [0, (last + len - base - 1) as u64],
            base, read, |_, _| true));
        assert!(!selected_source_committed(&layout, coverage, [0, u64::MAX],
            usize::MAX - 1, read, |_, _| unreachable!()));
        assert!(!selected_source_committed(&layout, coverage, [0, u64::MAX],
            base, read - 1, |_, _| unreachable!()));
    }
}

struct CompactRestoreBlock {
    logical: std::ops::Range<usize>,
    packed: std::ops::Range<usize>,
    mask: u32,
}

struct CompactRestorePlan {
    blocks: Vec<CompactRestoreBlock>,
    bytes: usize,
}

impl CompactRestorePlan {
    fn new(layout: &victory_formats::texture::Layout, coverage: u32, judgement: [u64; 2])
        -> Option<Self> {
        let mut plan = Self { blocks: Vec::new(), bytes: 0 };
        visit_private_blocks(layout, coverage, judgement, |mask, logical| {
            let end = plan.bytes.checked_add(logical.len())?;
            if end as u64 > layout.size || end > isize::MAX as usize { return None; }
            plan.blocks.try_reserve(1).ok()?;
            plan.blocks.push(CompactRestoreBlock { logical, packed: plan.bytes..end, mask });
            plan.bytes = end;
            Some(())
        })?;
        // Logical ranges are disjoint and ordered by slice. Sorting
        // inside each slice changes no per-level fold order and gives
        // exact logarithmic lookup for every native upload subresource.
        plan.blocks.sort_unstable_by_key(|block| block.logical.start);
        if plan.blocks.windows(2).any(|pair| pair[0].logical.end > pair[1].logical.start) {
            return None;
        }
        (plan.bytes != 0).then_some(plan)
    }

    /// Read each exact block once in the original slice order, hashing
    /// the same compact bytes the native upload will subsequently use.
    fn capture(&self, scratch: &mut [u8],
        mut read: impl FnMut(usize, &mut [u8]) -> Option<()>)
        -> Option<Box<[super::Digest; 16]>> {
        if scratch.len() != self.bytes { return None; }
        let mut levels = Box::new([super::digest(&[]); 16]);
        for block in &self.blocks {
            let data = scratch.get_mut(block.packed.clone())?;
            read(block.logical.start, data)?;
            fold_private_levels(&mut levels, block.mask, super::digest(data));
        }
        Some(levels)
    }

    fn block<'a>(&self, scratch: &'a [u8], layout: &victory_formats::texture::Layout,
        mip: u32, slice: u32) -> Option<&'a [u8]> {
        if scratch.len() != self.bytes { return None; }
        let logical = layout.canonical_2d_source_block(mip, slice).ok()?;
        let bit = 1u32.checked_shl(mip)?;
        let index = self.blocks.binary_search_by_key(&logical.start, |entry| entry.logical.start).ok()?;
        let entry = &self.blocks[index];
        if entry.logical != logical || entry.mask & bit == 0 { return None; }
        scratch.get(entry.packed.clone())
    }
}

enum RestoreSource<'a> {
    Full(&'a [u8]),
    Selected(&'a CompactRestorePlan, &'a [u8]),
}

impl RestoreSource<'_> {
    fn detile(&self, plan: &super::PrivateMipUpload, layout: &victory_formats::texture::Layout,
        dest: &mut [u8]) -> Option<()> {
        match self {
            Self::Full(source) => plan.detile(layout, source, dest),
            Self::Selected(capture, bytes) => plan.detile_selected(layout, dest,
                |mip, slice| capture.block(bytes, layout, mip, slice)),
        }
    }
}

fn selected_levels_match(coverage: u32, expected: &[super::Digest; 16],
    actual: &[super::Digest; 16]) -> bool {
    coverage != 0 && coverage & !0xffff == 0
        && expected.iter().zip(actual.iter()).enumerate().all(|(mip, (a, b))|
            coverage & (1 << mip) == 0 || a == b)
}

fn private_capture_growth(required: bool) -> crate::residency::UploadGrowth {
    use crate::residency::UploadGrowth;
    if required { UploadGrowth::ExistingRequired } else { UploadGrowth::Speculative }
}

#[test]
fn cpu_b209_private_capture_growth_preserves_required_priority_and_reuse() {
    use crate::residency::UploadGrowth;
    let mut scratch = vec![0x51; 64];
    let capacity = scratch.capacity();
    // Existing allocated storage must remain usable without spending
    // another speculative-growth permit, even during recovery.
    assert!(super::reserve_read_with(&mut scratch, capacity, |_| -> Option<()> {
        panic!("existing capture capacity needs no growth")
    }).is_some());
    let next = capacity + 1;
    for required in [false, true] {
        let result = super::reserve_read_with(&mut scratch, next, |bytes| {
            assert_eq!(bytes, next);
            match private_capture_growth(required) {
                UploadGrowth::Speculative => None, // recovery or commit pressure
                UploadGrowth::ExistingRequired => Some(()),
                _ => panic!("unexpected capture policy"),
            }
        });
        assert_eq!(result.is_some(), required);
        assert!(scratch[..64].iter().all(|&byte| byte == 0x51));
    }
}

/// Reconstruct a mapped union from freshly captured selected bytes
/// when the permit retains complete historical source lineage. The
/// selected proof is never a whole-source digest. Failed selected
/// reads are a refusal, not a speculative fallback.
fn capture_restore_source<R>(staging: &Staging, permit: &crate::tiles::RestorePermit,
    all: u32, accept: impl FnOnce(RestoreSource<'_>, crate::tiles::RestoreSourceProof) -> Option<R>)
    -> Option<R> {
    let coverage = permit.coverage();
    if coverage == 0 || coverage & !all != 0 { return None; }
    let policy = private_capture_growth(permit.required_restore());
    if coverage != all && permit.has_retained_levels() {
        let judgement = staging.judgement();
        let capture = CompactRestorePlan::new(&staging.layout, coverage, judgement)?;
        return super::with_reserved_read_policy(capture.bytes, policy, |scratch| {
            let actual = staging.private_capture(judgement, |source| {
                capture.capture(scratch,
                    |offset, out| {
                        let address = (staging.memory as usize).checked_add(offset)?;
                        source.read(address, out).then_some(())
                    })
            })?;
            accept(RestoreSource::Selected(&capture, scratch),
                crate::tiles::RestoreSourceProof::Selected { coverage, levels: actual })
        });
    }
    staging.capture_initial_policy(all, policy, |read, digest| {
        let levels = private_source_levels(&staging.layout, read);
        accept(RestoreSource::Full(read), crate::tiles::RestoreSourceProof::Full { digest, levels })
    })
}

#[test]
fn cpu_b157_retained_restore_capture_detiles_exact_union_without_unmapped_reads() {
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
    for element_bytes in [8, 16] {
        let layout = Layout::new(&Desc { dimension: Dimension::Tex2d,
            width: 1024, height: 1024, depth: 4, mips: 10, element_bytes,
            block: 4, samples: 1, swizzle: Swizzle::SW_64KB_S }).unwrap();
        let tail = layout.first_tail_mip as usize;
        assert!(tail > 1 && tail < 10);
        let all = super::mip_mask(layout.mips.len()).unwrap();
        let coverage = (1 << 1) | (all & !((1 << tail) - 1));
        let mut original = vec![0; layout.size as usize];
        let mut footprints = Vec::new();
        let mut rows = Vec::new();
        let mut row_bytes = Vec::new();
        for (sub, shape) in layout.mips.iter().cycle().take(40).enumerate() {
            let row = shape.width as usize * element_bytes as usize;
            let linear = vec![sub as u8 + 1; row * shape.height as usize];
            layout.tile(&mut original, (sub % 10) as u32, (sub / 10) as u32,
                &linear, row, linear.len()).unwrap();
            footprints.push(D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Width: (layout.desc.width >> (sub % 10)).max(1),
                    Height: (layout.desc.height >> (sub % 10)).max(1),
                    Depth: 1, RowPitch: row.next_multiple_of(256) as u32,
                    ..Default::default()
                },
            });
            rows.push(shape.height);
            row_bytes.push(row as u64);
        }
        let old_levels = private_source_levels(&layout, &original).unwrap();
        let plan = super::PrivateMipUpload::new(10, 4, coverage,
            &footprints, &rows, &row_bytes).unwrap();
        let mut expected = vec![0; plan.bytes as usize];
        plan.detile(&layout, &original, &mut expected).unwrap();
        let mut current = original.clone();
        let unmapped = layout.mips[0].offset as usize;
        let slice_bytes = layout.slice_size as usize;
        current[unmapped] ^= 0xff;
        assert_ne!(super::digest(&current), super::digest(&original));
        let compact = CompactRestorePlan::new(&layout, coverage, [0, u64::MAX]).unwrap();
        assert!(compact.bytes < original.len());
        let mut scratch = vec![0xff; compact.bytes];
        let capture = |source: &[u8], scratch: &mut [u8], missing: Option<usize>| {
            let mut reads = 0;
            let mut read_bytes = 0;
            let levels = compact.capture(scratch,
                |start, out| {
                    let slice = start / slice_bytes;
                    // No standard mip zero read, and the shared tail
                    // is captured once per slice.
                    assert!(start + out.len() <= slice * slice_bytes + unmapped);
                    if missing == Some(slice) { return None; }
                    reads += 1;
                    read_bytes += out.len();
                    out.copy_from_slice(&source[start..start + out.len()]);
                    Some(())
                });
            if levels.is_some() {
                assert_eq!(reads, 8);
                assert_eq!(read_bytes, compact.bytes);
            }
            levels
        };
        let actual = capture(&current, &mut scratch, None).unwrap();
        assert!(selected_levels_match(coverage, &old_levels, &actual));
        assert!(compact.block(&scratch, &layout, 0, 0).is_none());
        let mut restored = vec![0xff; plan.bytes as usize];
        RestoreSource::Selected(&compact, &scratch).detile(&plan, &layout, &mut restored).unwrap();
        assert_eq!(restored, expected);
        assert!(capture(&current, &mut scratch, Some(3)).is_none());
        // A changed selected block still supplies exact upload bytes,
        // but cannot authorize reuse by the historical full digest.
        let mapped = 3 * slice_bytes + layout.mips[1].offset as usize;
        current[mapped] ^= 0x55;
        let actual = capture(&current, &mut scratch, None).unwrap();
        assert!(!selected_levels_match(coverage, &old_levels, &actual));
        let proof = crate::tiles::RestoreSourceProof::Selected { coverage, levels: actual };
        assert!(proof.full_digest().is_none());
        assert!(restore_source_matches(coverage, all, proof.full_digest(), proof.levels(),
            |mask| {
                assert_eq!(mask, coverage);
                capture(&current, &mut scratch, None)
            }, || panic!("selected proof must not read the full source")));
        let mut changed_expected = vec![0; plan.bytes as usize];
        plan.detile(&layout, &current, &mut changed_expected).unwrap();
        RestoreSource::Selected(&compact, &scratch).detile(&plan, &layout, &mut restored).unwrap();
        assert_eq!(restored, changed_expected);
        current[mapped] ^= 0x55;
        current[2 * slice_bytes] ^= 0x55;
        let actual = capture(&current, &mut scratch, None).unwrap();
        assert!(!selected_levels_match(coverage, &old_levels, &actual));
        assert!((tail..layout.mips.len()).all(|mip| actual[mip] != old_levels[mip]));
        plan.detile(&layout, &current, &mut changed_expected).unwrap();
        RestoreSource::Selected(&compact, &scratch).detile(&plan, &layout, &mut restored).unwrap();
        assert_eq!(restored, changed_expected);
        assert!(CompactRestorePlan::new(&layout, coverage, [2, u64::MAX]).is_none());
    }
}

#[test]
fn cpu_b158_compact_capture_rebases_exact_blocks_and_refuses_missing_mips() {
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
    for (swizzle, block, element_bytes) in [
        (Swizzle::LINEAR, 1, 4), (Swizzle::SW_64KB_S, 4, 8),
        (Swizzle::SW_64KB_S, 4, 16), (Swizzle::SW_64KB_S, 1, 4),
    ] {
        let layout = Layout::new(&Desc { dimension: Dimension::Tex2d,
            width: 1023, height: 511, depth: 3, mips: 10, element_bytes,
            block, samples: 1, swizzle }).unwrap();
        let tail = layout.first_tail_mip;
        // Select disjoint standard mips and only one packed sibling.
        let coverage = (1 << 0) | (1 << 2) | (1 << 9);
        let source: Vec<u8> = (0..layout.size as usize)
            .map(|i| (i ^ (i >> 8) ^ (i >> 17)) as u8).collect();
        let full_levels = private_source_levels(&layout, &source).unwrap();
        let compact = CompactRestorePlan::new(&layout, coverage, [0, u64::MAX]).unwrap();
        assert!(compact.bytes < source.len());
        let mut scratch = vec![0; compact.bytes];
        let mut captured = 0;
        let levels = compact.capture(&mut scratch, |start, out| {
            captured += out.len();
            out.copy_from_slice(source.get(start..start.checked_add(out.len())?)?);
            Some(())
        }).unwrap();
        assert_eq!(captured, compact.bytes);
        assert!(selected_levels_match(coverage, &full_levels, &levels));
        assert!(compact.capture(&mut scratch[..compact.bytes - 1], |_, _| unreachable!()).is_none());
        for slice in 0..layout.slices {
            for mip in 0..layout.desc.mips {
                let selected = coverage & (1 << mip) != 0;
                let bytes = compact.block(&scratch, &layout, mip, slice);
                assert_eq!(bytes.is_some(), selected);
                let Some(bytes) = bytes else { continue; };
                let logical = layout.canonical_2d_source_block(mip, slice).unwrap();
                assert_eq!(bytes, &source[logical]);
                let shape = &layout.mips[mip as usize];
                let pitch = (shape.width as usize * element_bytes as usize).next_multiple_of(256);
                let len = pitch * shape.height as usize;
                let mut expected = vec![0x5a; len];
                let mut actual = expected.clone();
                layout.detile(&source, mip, slice, &mut expected, pitch, len).unwrap();
                layout.detile_source_block(bytes, mip, slice, &mut actual, pitch, len).unwrap();
                assert_eq!(actual, expected);
                assert!(layout.detile_source_block(&bytes[..bytes.len() - 1], mip, slice,
                    &mut actual, pitch, len).is_err());
            }
            if tail < 9 && coverage & (1 << tail) == 0 {
                assert_eq!(layout.canonical_2d_source_block(tail, slice).unwrap(),
                    layout.canonical_2d_source_block(9, slice).unwrap());
                assert!(compact.block(&scratch, &layout, tail, slice).is_none());
            }
        }
        let mut footprints = Vec::new();
        let mut rows = Vec::new();
        let mut row_bytes = Vec::new();
        for shape in layout.mips.iter().cycle().take(30) {
            let row = shape.width as usize * element_bytes as usize;
            footprints.push(D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Width: shape.width, Height: shape.height, Depth: 1,
                    RowPitch: row.next_multiple_of(256) as u32, ..Default::default()
                },
            });
            rows.push(shape.height);
            row_bytes.push(row as u64);
        }
        let upload = super::PrivateMipUpload::new(10, 3, coverage | (1 << 1),
            &footprints, &rows, &row_bytes).unwrap();
        let mut dest = vec![0; upload.bytes as usize];
        assert!(RestoreSource::Selected(&compact, &scratch).detile(&upload, &layout, &mut dest).is_none());
    }
}

/// An issued restore has a frozen full source snapshot, but its native
/// proof covers only the mapped union. Revalidate exactly that union
/// before reporting background completion. Unmapped source changes are
/// irrelevant; a failed selected read is never rescued by a full digest.
fn restore_source_matches(coverage: u32, all: u32, digest: Option<super::Digest>,
    levels: Option<&[super::Digest; 16]>,
    capture_levels: impl FnOnce(u32) -> Option<Box<[super::Digest; 16]>>,
    capture_full: impl FnOnce() -> Option<super::Digest>) -> bool {
    if coverage == 0 || all & !0xffff != 0 || coverage & !all != 0 { return false; }
    match levels {
        Some(expected) => capture_levels(coverage).is_some_and(|actual|
            selected_levels_match(coverage, expected, &actual)),
        None => digest.is_some_and(|expected| capture_full() == Some(expected)),
    }
}

#[test]
fn cpu_b156_restore_completion_validates_only_exact_mapped_union() {
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
    let layout = Layout::new(&Desc { dimension: Dimension::Tex2d,
        width: 1024, height: 1024, depth: 4, mips: 11,
        element_bytes: 16, block: 4, samples: 1, swizzle: Swizzle::SW_64KB_S }).unwrap();
    let tail = layout.first_tail_mip as usize;
    assert!(tail > 1 && tail < 11);
    let all = super::mip_mask(layout.mips.len()).unwrap();
    let coverage = (1 << 1) | (all & !((1 << tail) - 1));
    let mut bytes = vec![0u8; layout.size as usize];
    let digest = super::digest(&bytes);
    let expected = private_source_levels(&layout, &bytes).unwrap();
    let unresident = layout.mips[0].offset as usize;
    bytes[unresident] = 1;
    let current = |bytes: &[u8], unreadable_slice: Option<usize>| {
        restore_source_matches(coverage, all, Some(digest), Some(&expected), |mask| {
            assert_eq!(mask, coverage);
            private_level_blocks(&layout, mask, [0, u64::MAX], |start, end| {
                // No read of mip zero in any slice, even if it is unavailable.
                assert!(end <= start / layout.slice_size as usize * layout.slice_size as usize + unresident);
                if unreadable_slice == Some(start / layout.slice_size as usize) { return None; }
                Some(super::digest(&bytes[start..end]))
            })
        }, || panic!("selected proof cannot fall back to the full chain"))
    };
    assert!(current(&bytes, None));
    assert!(!current(&bytes, Some(3)));
    let mapped = (3 * layout.slice_size + layout.mips[1].offset) as usize;
    bytes[mapped] = 1;
    assert!(!current(&bytes, None));
    bytes[mapped] = 0;
    bytes[(2 * layout.slice_size) as usize] = 1;
    assert!(!current(&bytes, None));
    assert!(restore_source_matches(coverage, all, Some(digest), None, |_| unreachable!(), || Some(digest)));
    assert!(!restore_source_matches(coverage, all, Some(digest), None, |_| unreachable!(), || None));
    assert!(!restore_source_matches(coverage, all, None, None, |_| unreachable!(), || unreachable!()));
    assert!(!restore_source_matches(0, all, Some(digest), Some(&expected), |_| unreachable!(), || unreachable!()));
    assert!(!restore_source_matches(1 << 15, all, Some(digest), Some(&expected), |_| unreachable!(), || unreachable!()));
}

#[test]
fn cpu_b86_private_level_proof_tracks_every_bc_array_slice_and_console_tail() {
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
    for element_bytes in [8, 16] {
        let layout = Layout::new(&Desc { dimension: Dimension::Tex2d,
            width: 512, height: 512, depth: 4, mips: 10,
            element_bytes, block: 4, samples: 1, swizzle: Swizzle::SW_64KB_S }).unwrap();
        let tail = layout.first_tail_mip as usize;
        assert!(tail > 0 && tail < 10);
        let mut bytes = vec![0u8; layout.size as usize];
        let original = private_source_levels(&layout, &bytes).unwrap();
        let index = (3 * layout.slice_size + layout.mips[0].offset) as usize;
        bytes[index] = 0x5a;
        let changed = private_source_levels(&layout, &bytes).unwrap();
        for mip in 0..10 {
            assert_eq!(original[mip] != changed[mip], mip == 0);
        }
        bytes[index] = 0;
        bytes[(2 * layout.slice_size) as usize] = 0xc3;
        let packed = private_source_levels(&layout, &bytes).unwrap();
        for mip in 0..10 {
            assert_eq!(original[mip] != packed[mip], mip >= tail);
        }
        assert!(private_source_levels(&layout, &bytes[..bytes.len()-1]).is_none());
    }
}

#[test]
fn cpu_b86_private_range_capture_ignores_unrequested_mips_and_requires_all_slices() {
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
    let layout = Layout::new(&Desc { dimension: Dimension::Tex2d,
        width: 1024, height: 1024, depth: 4, mips: 11,
        element_bytes: 16, block: 4, samples: 1, swizzle: Swizzle::SW_64KB_S }).unwrap();
    let mut bytes = vec![0u8; layout.size as usize];
    let full = private_source_levels(&layout, &bytes).unwrap();
    let tail = layout.first_tail_mip as usize;
    assert!(tail > 0 && tail < 11);
    let requested = 1 << tail;
    let mut reads = Vec::new();
    let selected = private_level_blocks(&layout, requested, [tail as u64, u64::MAX], |start, end| {
        reads.push((start, end));
        Some(super::digest(&bytes[start..end]))
    }).unwrap();
    assert_eq!(selected[tail], full[tail]);
    assert_eq!(reads.len(), layout.slices as usize);
    assert!(reads.iter().map(|(start, end)| end-start).sum::<usize>() < bytes.len());
    bytes[layout.mips[0].offset as usize] = 1;
    let selected = private_level_blocks(&layout, requested, [0, u64::MAX],
        |start, end| Some(super::digest(&bytes[start..end]))).unwrap();
    assert_eq!(selected[tail], full[tail]);
    bytes[(3 * layout.slice_size) as usize] = 2;
    let selected = private_level_blocks(&layout, requested, [0, u64::MAX],
        |start, end| Some(super::digest(&bytes[start..end]))).unwrap();
    assert_ne!(selected[tail], full[tail]);
    assert!(private_level_blocks(&layout, requested, [tail as u64 + 1, u64::MAX],
        |_, _| unreachable!()).is_none());
    assert!(private_level_blocks(&layout, requested, [0, layout.slice_size * 3],
        |start, end| Some(super::digest(&bytes[start..end]))).is_none());
    assert!(private_level_blocks(&layout, requested, [0, u64::MAX], |start, end|
        (start < 3 * layout.slice_size as usize).then(|| super::digest(&bytes[start..end]))).is_none());
}

#[test]
fn cpu_b111_union_source_validation_preserves_each_requested_mip_and_reads_tail_once() {
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
    let layout = Layout::new(&Desc { dimension: Dimension::Tex2d,
        width: 512, height: 512, depth: 4, mips: 10,
        element_bytes: 16, block: 4, samples: 1, swizzle: Swizzle::SW_64KB_S }).unwrap();
    let tail = layout.first_tail_mip as usize;
    assert!(tail > 0 && tail + 1 < 10);
    let mut bytes = vec![0u8; layout.size as usize];
    let a = (1 << 0) | (1 << tail);
    let b = 1 << (tail + 1);
    let separate = |mask| private_level_blocks(&layout, mask, [0, u64::MAX],
        |start, end| Some(super::digest(&bytes[start..end]))).unwrap();
    let left = separate(a);
    let right = separate(b);
    let mut reads = 0;
    let union = private_level_blocks(&layout, a | b, [0, u64::MAX], |start, end| {
        reads += 1;
        Some(super::digest(&bytes[start..end]))
    }).unwrap();
    for mip in 0..10 {
        if a & (1 << mip) != 0 { assert_eq!(union[mip], left[mip]); }
        if b & (1 << mip) != 0 { assert_eq!(union[mip], right[mip]); }
    }
    assert_eq!(reads, 2 * layout.slices as usize);
    bytes[(3 * layout.slice_size) as usize] = 0x55;
    let changed = private_level_blocks(&layout, a | b, [0, u64::MAX],
        |start, end| Some(super::digest(&bytes[start..end]))).unwrap();
    assert_eq!(changed[0], union[0]);
    assert_ne!(changed[tail], union[tail]);
    assert_ne!(changed[tail+1], union[tail+1]);
    assert!(private_level_blocks(&layout, a | b, [0, u64::MAX], |start, end|
        (start < 3 * layout.slice_size as usize).then(|| super::digest(&bytes[start..end]))).is_none());
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReplacementOrigin {
    serial: u64,
    native: usize,
    digest: super::Digest,
}

impl ReplacementOrigin {
    fn from_old(old: &HostTexture) -> Option<Self> {
        if old.serial == 0 || old.host_written.load(Acquire) { return None; }
        Some(Self { serial: old.serial, native: old.texture.as_raw() as usize,
            digest: old.tiled.as_ref()?.replacement_source_digest()? })
    }
}

fn replacement_shape(old: &D3D12_RESOURCE_DESC, new: &D3D12_RESOURCE_DESC) -> bool {
    old.Dimension == new.Dimension && old.Width == new.Width && old.Height == new.Height
        && old.DepthOrArraySize == new.DepthOrArraySize && old.MipLevels == new.MipLevels
        && old.Format == new.Format && old.SampleDesc.Count == new.SampleDesc.Count
        && old.SampleDesc.Quality == new.SampleDesc.Quality && old.Flags == new.Flags
}

// SAFETY: these are independent free-threaded D3D objects and immutable
// capture geometry. The upload allocation is never written after send.
unsafe impl Send for InitialFlight {}

static INITIAL_QUARANTINE: Mutex<FlightQuarantine<InitialFlight>> = Mutex::new(FlightQuarantine::new());

pub(crate) struct InitialSparse {
    flight: Option<InitialFlight>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InitialStatus {
    Pending,
    Complete,
    Failed,
}

fn initial_status(signalled: bool, seen: u64, expired: bool) -> InitialStatus {
    if !signalled || seen == u64::MAX { InitialStatus::Failed }
    else if seen >= 1 { InitialStatus::Complete }
    else if expired { InitialStatus::Failed }
    else { InitialStatus::Pending }
}

fn initial_source_eligible(expected: super::Digest, actual: Option<super::Digest>, same_backing: bool, alias: bool) -> bool {
    same_backing && !alias && actual == Some(expected)
}

fn replacement_publication_eligible(expected: Option<ReplacementOrigin>,
    current: Option<ReplacementOrigin>, expected_resource: usize, resource: usize,
    expected_source: (super::Digest, Option<super::Digest>),
    actual_source: Option<(super::Digest, Option<super::Digest>)>, same_backing: bool) -> bool {
    expected == current && expected_resource == resource && same_backing
        && actual_source == Some(expected_source)
}

impl InitialSparse {
    /// Prepare and submit a PRIVATE full-chain candidate. All CPU-side
    /// allocation and command recording happens before any GPU mutation.
    /// The prefetch caller never waits for its fence.
    pub(crate) fn start(resource: This, copy: HostTexture) -> Option<Self> {
        Self::start_inner(resource, copy, None, None)
    }

    /// Initialize only complete demanded groups in an unpublished native
    /// generation. An ordinary fallback remains independent of this work.
    pub(crate) fn start_masked(resource: This, copy: HostTexture, requested: u32) -> Option<Self> {
        copy.tiled.as_ref()?;
        Self::start_inner(resource, copy, None, Some(requested))
    }

    /// Only for a privately allocated replacement, under the caller's
    /// resource identity lock. No existing native allocation is mutated.
    pub(crate) fn start_replacement(resource: This, old: &Arc<HostTexture>, copy: HostTexture) -> Option<Self> {
        // A changed full source can replace only an excluded native
        // generation. Never overwrite storage of existing consumers.
        if Arc::strong_count(old) != 1 || crate::host::references(&old.texture) != 1 { return None; }
        let origin = ReplacementOrigin::from_old(old)?;
        if copy.serial == origin.serial || copy.texture.as_raw() as usize == origin.native
            || !replacement_shape(&unsafe { old.texture.GetDesc() }, &unsafe { copy.texture.GetDesc() })
        { return None; }
        Self::start_inner(resource, copy, Some(origin), None)
    }

    fn start_inner(resource: This, copy: HostTexture, origin: Option<ReplacementOrigin>,
        requested: Option<u32>) -> Option<Self> {
        if INITIAL_DISABLED.load(Acquire) || !crate::tiles::wanted()
            || !crate::tiles::private_candidate_room() { return None; }
        let host = crate::host::host_made()?;
        let tiled = copy.tiled.as_ref();
        let ordinary = tiled.is_none();
        // Ordinary recovery must remain able to capture mapped/soft views.
        // Only private sparse work requires the independent alias proof.
        let alias_receipt = if ordinary { None }
            else { Some(crate::resource::private_span_receipt(resource)?) };
        // Ordinary replacement uses independently committed textures.
        // Never expose pooled placed memory through this private queue.
        if ordinary && (origin.is_none() || !copy.ahead_committed || copy.pooled) { return None; }
        let staging = super::make_staging_bounded(resource, &copy, 0, true, INITIAL_LIMIT)?;
        let all = super::mip_mask(staging.mips as usize)?;
        // SAFETY: the private candidate owns this exact native resource.
        let native_layers = u32::from(unsafe { copy.texture.GetDesc() }.DepthOrArraySize);
        if copy.state.load(Relaxed) != 0 || copy.base != 0 || copy.flags() & 0x7 != 0
            || copy.ahead.load(Acquire) != NONE || !staging.initial_source_current(resource)
            || tiled.is_some_and(|tiled| tiled.every_level() != all || tiled.layers() != native_layers)
            || !super::reserved_transfer_shape(staging.layout.slices, native_layers,
                staging.mips, staging.footprints.len()) { return None; }
        let (coverage, native_bytes, mip_upload) = if let Some(tiled) = tiled {
            let (coverage, native_bytes) = tiled.private_coverage(requested.unwrap_or(all))?;
            (coverage, native_bytes, Some(staging.private_mip_upload(coverage)?))
        } else {
            (all, copy.ahead_bytes(), None)
        };
        let upload_bytes = mip_upload.as_ref().map_or(staging.bytes, |plan| plan.bytes);
        let bytes = native_bytes.checked_add(upload_bytes)?;
        if staging.read as u64 > INITIAL_LIMIT { return None; }
        // Charge the whole private destination and immutable source
        // against current local budget headroom, including other pending
        // candidates. Conservative double counting is preferable to
        // spending the ordinary renderer's reserve.
        collect_live_restore_sources();
        let limit = INITIAL_LIMIT.min(crate::tiles::private_candidate_limit());
        if !charge_bytes(&INITIAL_BYTES, bytes, limit) { return None; }
        let mut charge = InitialCharge(bytes, &INITIAL_BYTES);
        let (upload, digest, levels, raw_digest) = staging.capture_replacement(all, ordinary, private_capture_growth(false), |read, digest, raw_digest| {
            let (piece, buffer, base, data) = private_upload_source(host, upload_bytes)?;
            let upload = UnissuedRestoreUpload::new(buffer, piece, charge.split(upload_bytes), upload_bytes, base, data);
            if data.is_null() || !private_source_bounds(base, upload_bytes, unsafe { upload.resource().GetDesc() }.Width) { return None; }
            // SAFETY: the exclusive upload slice covers the whole
            // validated footprint, and no GPU command has been issued.
            let dest = unsafe { std::slice::from_raw_parts_mut(data, usize::try_from(upload_bytes).ok()?) };
            if let Some(plan) = &mip_upload {
                plan.detile(&staging.layout, read, dest)?;
            } else {
                let initialized = super::detile_reserved(&staging.layout, read, all,
                    &staging.footprints, &staging.rows, dest)?;
                if initialized != all { return None; }
            }
            let levels = (!ordinary).then(|| private_source_levels(&staging.layout, read)).flatten();
            Some((upload, digest, levels, raw_digest))
        })?;
        let source = upload.resource();
        let source_base = upload.base;
        struct Queue(Mutex<ID3D12CommandQueue>);
        // SAFETY: the queue is free-threaded; lock serializes entire
        // private mapping/copy/signal occurrences.
        unsafe impl Send for Queue {}
        unsafe impl Sync for Queue {}
        static QUEUE: OnceLock<Option<Queue>> = OnceLock::new();
        let queue = QUEUE.get_or_init(|| unsafe {
            host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default()
            }).ok().map(|queue| Queue(Mutex::new(queue)))
        }).as_ref()?.0.lock().unwrap_or_else(|e| e.into_inner());
        if INITIAL_DISABLED.load(Acquire) || !crate::tiles::private_candidate_room() { return None; }
        if !queue_on_device(&queue, &host.device, D3D12_COMMAND_LIST_TYPE_DIRECT)
            || !resource_on_device(&copy.texture, &host.device)
            || !resource_on_device(&source, &host.device) { return None; }
        let record_copy = |list: &ID3D12GraphicsCommandList| {
            if let Some(plan) = &mip_upload {
                plan.record_at(list, &copy.texture, &source, source_base);
            } else {
                staging.record_full(list, &copy.texture, &source, source_base);
            }
        };
        // A separate opt-in only for unpublished sparse destinations.
        // If allocation/recording fails before any send, keep the existing
        // private DIRECT path. All private queue submissions are serialized
        // by the mapping queue lock above, including its dedicated COPY queue.
        let private_transfer = if !ordinary && private_copy_requested()
            && immutable_copy_source(&source, source_base, upload_bytes) {
            (|| {
                static COPY: OnceLock<Option<Queue>> = OnceLock::new();
                let copy_queue = COPY.get_or_init(|| unsafe {
                    host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default()
                    }).ok().map(|queue| Queue(Mutex::new(queue)))
                }).as_ref()?.0.lock().unwrap_or_else(|e| e.into_inner()).clone();
                if copy_queue.as_raw() == queue.as_raw()
                    || !queue_on_device(&copy_queue, &host.device, D3D12_COMMAND_LIST_TYPE_COPY) {
                    return None;
                }
                let alias = ClosedTransferList::record(&host.device, D3D12_COMMAND_LIST_TYPE_DIRECT, |list| {
                    unsafe { list.ResourceBarrier(&[crate::host::aliasing_barrier(&copy)]) };
                }).ok()?;
                // COPY queues promote COMMON to COPY_DEST implicitly and
                // decay to COMMON upon execution completion.
                let transfer = ClosedTransferList::record(&host.device, D3D12_COMMAND_LIST_TYPE_COPY,
                    record_copy).ok()?;
                let mapped = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()? };
                Some((transfer, PrivateCopyHandoff { queue: copy_queue, alias, mapped }))
            })()
        } else { None };
        let (command, handoff) = if let Some((command, handoff)) = private_transfer {
            (command, Some(handoff))
        } else {
            (ClosedTransferList::record(&host.device, D3D12_COMMAND_LIST_TYPE_DIRECT, |list| {
            // SAFETY: the unpublished destination starts in COMMON,
            // and the map on this queue precedes this alias barrier.
            unsafe {
                if !ordinary { list.ResourceBarrier(&[crate::host::aliasing_barrier(&copy)]); }
                list.ResourceBarrier(&[crate::host::transition(&copy.texture,
                    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            }
            record_copy(list);
            unsafe { list.ResourceBarrier(&[crate::host::transition(&copy.texture,
                D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]) };
            }).ok()?, None)
        };
        let final_fence: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()? };
        if handoff.as_ref().is_some_and(|handoff| handoff.mapped.as_raw() == final_fence.as_raw()) {
            return None;
        }
        let failed_handoff = match &handoff {
            Some(handoff) => Some(FailedHandoffDrain::create(&host.device, &[&handoff.mapped, &final_fence])?),
            None => None,
        };
        let receipt = Arc::new(InitialQueueReceipt {
            device: host.device.clone(), mapping_queue: queue.clone(), destination: copy.texture.clone(),
            coverage, command,
            failed_direct: if handoff.is_none() { FailedDirectDrain::create(&host.device, &final_fence) } else { None },
            failed_handoff, handoff, final_fence, phase: RestoreIssuePhase::new(),
            observation: Mutex::default(),
        });
        let quarantine = QuarantineSlot::reserve(&INITIAL_QUARANTINE)?;
        if INITIAL_DISABLED.load(Acquire) || !crate::tiles::private_candidate_room()
            || copy.state.load(Acquire) != 0 || copy.host_written.load(Acquire)
            || alias_receipt.is_some_and(|epoch|
                !crate::resource::private_span_current(resource, epoch))
            || !staging.initial_source_current(resource) { return None; }
        use crate::tiles::RequiredMapping;
        if let Some(tiled) = tiled { match tiled.map_initial_receipt(&receipt,
            crate::resource::room(crate::pool::sample_texture_budget(|| host.video_memory()))) {
            RequiredMapping::Ready { mapped, .. } if mapped == coverage => {}
            RequiredMapping::Refused => return None,
            _ => {
                // The mapping flight itself owns the native resource
                // until exact completion. No upload command was sent.
                INITIAL_DISABLED.store(true, Release);
                return None;
            }
        }} else if !receipt.begin_mapping() || !receipt.mark_mapped(all) {
            // Independently committed, unpublished ordinary replacement.
            return None;
        }
        // All owners exist before execution; retain them even if Signal
        // fails, because ExecuteCommandLists does not return a result.
        // Before this point mapping can own only the destination. No
        // copy has been sent, so a refused candidate returns its exact
        // private staging slice without an unrelated ordinary fence.
        let source = Arc::new(PrivateUploadOwner {
            receipt: PrivateUploadReceipt::Initial(receipt.clone()),
            source: Mutex::new(Some(upload.take_for_issue())),
        });
        LIVE_PRIVATE_UPLOADS.lock().unwrap_or_else(|e| e.into_inner()).register(&source);
        let flight = InitialFlight { copy, staging, coverage, mip_upload, upload_bytes,
            digest, levels, raw_digest, origin, resource: resource as usize, _charge: charge,
            source, quarantine: Some(quarantine),
            receipt, began: std::time::Instant::now() };
        if !flight.receipt.issue(&queue) { INITIAL_DISABLED.store(true, Release); }
        Some(Self { flight: Some(flight) })
    }

    pub(crate) fn status(&self) -> InitialStatus {
        let Some(flight) = &self.flight else { return InitialStatus::Failed; };
        flight.source.poll();
        initial_status(flight.receipt.signalled(), flight.completion_seen(),
            flight.began.elapsed().as_secs() >= 2)
    }

    pub(crate) fn expired(&self) -> bool {
        self.flight.as_ref().is_none_or(|flight| flight.began.elapsed().as_secs() >= 2)
    }

    /// Wait only for this candidate's private fence, never for unrelated
    /// ordinary submissions. A timeout leaves the candidate private.
    pub(crate) fn wait_required(&self, limit: std::time::Duration) -> InitialStatus {
        let began = std::time::Instant::now();
        loop {
            let status = self.status();
            if status != InitialStatus::Pending || began.elapsed() >= limit { return status; }
            std::thread::sleep(std::time::Duration::from_millis(1).min(limit.saturating_sub(began.elapsed())));
        }
    }

    /// A real consumer never waits on speculative work. Only a completed
    /// exact source, still belonging to this resource, can be published.
    pub(crate) fn finish(self, resource: This) -> Option<HostTexture> {
        self.finish_inner(resource, None)
    }

    /// Caller still owns the made lock and must exclude new writers of
    /// the old identity through the actual replacement publication.
    pub(crate) fn finish_replacement(self, resource: This, old: &Arc<HostTexture>) -> Option<HostTexture> {
        if Arc::strong_count(old) != 1 || crate::host::references(&old.texture) != 1 { return None; }
        self.finish_inner(resource, Some(ReplacementOrigin::from_old(old)?))
    }

    fn finish_inner(mut self, resource: This, origin: Option<ReplacementOrigin>) -> Option<HostTexture> {
        if self.status() != InitialStatus::Complete { return None; }
        let flight = self.flight.as_ref()?;
        if flight.origin != origin || flight.resource != resource as usize { return None; }
        let all = super::mip_mask(flight.staging.mips as usize)?;
        let ordinary = flight.copy.tiled.is_none();
        let alias_receipt = if ordinary { None }
            else { Some(crate::resource::private_span_receipt(resource)?) };
        let same = flight.staging.initial_source_current(resource);
        // This is publication of an already completed and charged flight,
        // not admission of another speculative upload. Preserve the
        // existing publication/required verification behavior.
        let actual = flight.staging.capture_replacement(all, ordinary, private_capture_growth(true), |_, digest, raw| Some((digest, raw)));
        if !replacement_publication_eligible(flight.origin, origin, flight.resource, resource as usize,
            (flight.digest, flight.raw_digest), actual, same)
            || alias_receipt.is_some_and(|epoch|
                !crate::resource::private_span_current(resource, epoch)) {
            return None;
        }
        // Source capture can take time. Keep the flight in its owning
        // wrapper until a fresh exact queue receipt is observed; a failed
        // or removed device must follow its normal quarantine path.
        if self.status() != InitialStatus::Complete { return None; }
        let flight = self.flight.as_mut()?;
        if let Some(tiled) = &flight.copy.tiled {
            if !tiled.accept_private_snapshot_levels(flight.coverage, flight.digest,
                flight.levels.take(), &flight.receipt) { return None; }
            // The sparse generation is a completed immutable snapshot too.
            // Dynamic SRV consumers revalidate its source digest at submit;
            // never refresh this native identity in place while descriptor
            // pins or recorded lists may still reference it.
            flight.copy.sparse_source = Some(flight.staging.clone());
            flight.copy.ahead.store(DONE, Release);
        } else {
            flight.receipt.completed_fence(flight.copy.texture.as_raw() as usize, all)?;
            // Strict ordinary preparation can reuse this worker-only
            // completed proof without using a fictitious ordinary fence
            // or sharing the private staging allocation.
            *flight.copy.holds.lock().unwrap_or_else(|e| e.into_inner()) = Some((0, flight.raw_digest?));
            flight.copy.ahead.store(DONE, Release);
        }
        flight.copy.aliasing_done.store(true, Release);
        COMPLETED_UPLOAD_BYTES.fetch_add(flight.upload_bytes, Relaxed);
        if let Some(plan) = &flight.mip_upload {
            plan.traffic().publish(&COMPLETED_UPLOAD_PAYLOAD);
        } else {
            flight.staging.full_upload_traffic().publish(&COMPLETED_UPLOAD_PAYLOAD);
        }
        let flight = self.flight.take()?;
        flight.source.release_proved();
        Some(flight.copy)
    }
}

impl Drop for InitialSparse {
    fn drop(&mut self) {
        if let Some(mut flight) = self.flight.take() {
            // A failed signal, device removal or pending fence is not
            // proof of completion. Transfer every actual owner together.
            let seen = flight.physical_seen();
            if seen == u64::MAX { INITIAL_DISABLED.store(true, Release); }
            if seen == 1 {
                flight.source.release_proved();
            } else {
                flight.source.poll();
                flight.quarantine.take().expect("preissued quarantine slot").park(flight);
            }
        }
    }
}

fn collect_initial_quarantine() {
    let complete = {
        let mut pending = INITIAL_QUARANTINE.lock().unwrap_or_else(|e| e.into_inner());
        pending.landed::<8>(InitialFlight::physical_seen)
    };
    for flight in complete.into_iter().flatten() {
        flight.source.release_proved();
    }
    let (sources, restored) = {
        let mut pending = RESTORE_QUARANTINE.lock().unwrap_or_else(|e| e.into_inner());
        let mut sources: [Option<PrivateUploadSource>; 8] = std::array::from_fn(|_| None);
        let mut at = 0;
        for flight in &mut pending.pending {
            if let Some(source) = flight.take_landed_source() {
                sources[at] = Some(source);
                at += 1;
                if at == sources.len() { break; }
            }
        }
        (sources, pending.landed::<8>(|flight| flight.receipt.physical_seen()))
    };
    // Returning pool slices and dropping native allocations can acquire
    // other locks; never do either under the quarantine lock.
    for source in sources.into_iter().flatten() { source.release_landed(); }
    for mut flight in restored.into_iter().flatten() {
        flight.source.release_proved();
        // Physical drain of a failed list only releases its owners. The
        // permit's failed identity remains sticky and cannot publish.
        if !flight.receipt.signalled() { continue; }
        // The GPU copy physically landed even if its worker timed out.
        // Preserve the exact copied-byte proof, not a claim that the
        // guest still contains those bytes. Future readers independently
        // revalidate backing, requested source ranges and current owner.
        flight.record_completed_contents(1);
    }
}

/// The private preparation DIRECT queue owns mapping and alias
/// activation. The COPY queue only touches a COMMON destination.
/// Independent final DIRECT restoration can run on a separate queue
/// without blocking preparation of the next disjoint native owner.
/// Retain every queue until the final restoration lands.
struct RestoreCopyHandoff {
    queue: ID3D12CommandQueue,
    restore_queue: ID3D12CommandQueue,
    prepare: ClosedTransferList,
    restore: ClosedTransferList,
    prepared: ID3D12Fence,
    copied: ID3D12Fence,
}

// A restore's mapping, commands and fence chain are one occurrence.
// It is created before mapping, retained by the exact exclusive permit
// and the flight, and cannot issue twice or publish an unrelated fence.
pub(crate) struct RestoreQueueReceipt {
    device: ID3D12Device,
    mapping_queue: ID3D12CommandQueue,
    destination: ID3D12Resource,
    before: u32,
    coverage: u32,
    copied: u32,
    command: ClosedTransferList,
    handoff: Option<RestoreCopyHandoff>,
    final_fence: ID3D12Fence,
    failed_direct: Option<FailedDirectDrain>,
    failed_handoff: Option<FailedHandoffDrain>,
    copy_signalled: AtomicBool,
    phase: RestoreIssuePhase,
    observation: Mutex<AcceptedPrivateFences>,
}

// SAFETY: all native objects are free-threaded and lists are closed,
// never reset; the issue phase and mapping queue lock exclude reissue.
unsafe impl Send for RestoreQueueReceipt {}
unsafe impl Sync for RestoreQueueReceipt {}

const RESTORE_PREPARED: u8 = 0;
const RESTORE_MAPPING: u8 = 1;
const RESTORE_MAPPED: u8 = 2;
const RESTORE_ISSUING: u8 = 3;
const RESTORE_SIGNALLED: u8 = 4;
const RESTORE_FAILED: u8 = 5;

struct RestoreIssuePhase(AtomicU8);

impl RestoreIssuePhase {
    fn new() -> Self { Self(AtomicU8::new(RESTORE_PREPARED)) }
    fn begin_mapping(&self) -> bool {
        self.0.compare_exchange(RESTORE_PREPARED, RESTORE_MAPPING, AcqRel, Acquire).is_ok()
    }
    fn mapped(&self) -> bool {
        self.0.compare_exchange(RESTORE_MAPPING, RESTORE_MAPPED, AcqRel, Acquire).is_ok()
    }
    fn issue(&self, send: impl FnOnce() -> bool) -> bool {
        if self.0.compare_exchange(RESTORE_MAPPED, RESTORE_ISSUING, AcqRel, Acquire).is_err() {
            return false;
        }
        let sent = send();
        self.0.store(if sent { RESTORE_SIGNALLED } else { RESTORE_FAILED }, Release);
        sent
    }
    fn signalled(&self) -> bool { self.0.load(Acquire) == RESTORE_SIGNALLED }
    fn failed(&self) -> bool { self.0.load(Acquire) == RESTORE_FAILED }
}

fn restore_queue_roles_valid(mapping: usize, copy: usize, restore: usize, separate: bool) -> bool {
    mapping != 0 && copy != 0 && restore != 0 && mapping != copy && restore != copy
        && (mapping != restore) == separate
}

fn restore_fences_distinct(prepared: usize, copied: usize, restored: usize) -> bool {
    prepared != 0 && copied != 0 && restored != 0
        && prepared != copied && prepared != restored && copied != restored
}

pub(crate) fn queue_on_device(queue: &ID3D12CommandQueue, device: &ID3D12Device,
    kind: D3D12_COMMAND_LIST_TYPE) -> bool {
    let mut owner: Option<ID3D12Device> = None;
    // SAFETY: query the actual retained queue's type and parent device.
    (unsafe { queue.GetDevice(&mut owner).is_ok() && queue.GetDesc().Type == kind })
        && owner.is_some_and(|owner| owner.as_raw() == device.as_raw())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RestoreCopyStep {
    Prepare,
    SignalPrepared,
    WaitPrepared,
    Copy,
    SignalCopied,
    WaitCopied,
    RestoreState,
    SignalComplete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RestoreQueueRole {
    Prepare,
    Copy,
    Restore,
}

fn restore_queue_role(step: RestoreCopyStep, separate_restore: bool) -> RestoreQueueRole {
    use RestoreCopyStep::*;
    match step {
        Prepare | SignalPrepared => RestoreQueueRole::Prepare,
        WaitPrepared | Copy | SignalCopied => RestoreQueueRole::Copy,
        WaitCopied | RestoreState | SignalComplete => {
            if separate_restore { RestoreQueueRole::Restore } else { RestoreQueueRole::Prepare }
        }
    }
}

fn send_restore_copy<E>(mut step: impl FnMut(RestoreCopyStep) -> Result<(), E>) -> Result<(), (RestoreCopyStep, E)> {
    use RestoreCopyStep::*;
    for op in [Prepare, SignalPrepared, WaitPrepared, Copy, SignalCopied,
        WaitCopied, RestoreState, SignalComplete] {
        step(op).map_err(|error| (op, error))?;
    }
    Ok(())
}

fn restore_failed_prefix(step: RestoreCopyStep, separate: bool) -> Option<FailedHandoffPrefix> {
    use RestoreCopyStep::*;
    let (accepted, possible) = match step {
        SignalPrepared => (0, 1),
        WaitPrepared => (1, 1),
        SignalCopied => (1, 3),
        WaitCopied => (3, 3),
        SignalComplete => (3, 7),
        Prepare | Copy | RestoreState => return None,
    };
    Some(FailedHandoffPrefix { target: restore_queue_role(step, separate), accepted, possible })
}

#[test]
fn cpu_b187_failed_handoff_tracks_exact_attempted_queue_and_accepted_predecessors() {
    use RestoreQueueRole as Q;
    use RestoreCopyStep as R;
    use PrivateCopyStep as I;
    for (failure, expected) in [
        (I::SignalMapping, (Q::Prepare, 0, 1)),
        (I::WaitMapping, (Q::Copy, 1, 1)),
        (I::SignalComplete, (Q::Copy, 1, 3)),
    ] {
        let mut attempted = Vec::new();
        let error = send_private_copy(|op| {
            attempted.push(op);
            if op == failure { Err(()) } else { Ok(()) }
        }).unwrap_err();
        assert_eq!(attempted.last(), Some(&failure));
        let prefix = initial_failed_prefix(error.0).unwrap();
        assert_eq!((prefix.target, prefix.accepted, prefix.possible), expected);
        if failure == I::SignalMapping {
            assert!(!attempted.contains(&I::WaitMapping));
        }
        if failure != I::SignalComplete {
            assert!(!attempted.contains(&I::Copy));
        }
    }
    for separate in [false, true] {
        let final_queue = if separate { Q::Restore } else { Q::Prepare };
        for (failure, expected) in [
            (R::SignalPrepared, (Q::Prepare, 0, 1)),
            (R::WaitPrepared, (Q::Copy, 1, 1)),
            (R::SignalCopied, (Q::Copy, 1, 3)),
            (R::WaitCopied, (final_queue, 3, 3)),
            (R::SignalComplete, (final_queue, 3, 7)),
        ] {
            let mut attempted = Vec::new();
            let error = send_restore_copy(|op| {
                attempted.push(op);
                if op == failure { Err(()) } else { Ok(()) }
            }).unwrap_err();
            assert_eq!(attempted.last(), Some(&failure));
            let prefix = restore_failed_prefix(error.0, separate).unwrap();
            assert_eq!((prefix.target, prefix.accepted, prefix.possible), expected);
            if failure == R::SignalPrepared {
                assert!(!attempted.contains(&R::WaitPrepared));
            }
            if !attempted.contains(&R::SignalCopied) || failure == R::SignalCopied {
                assert!(!attempted.contains(&R::WaitCopied));
            }
        }
    }
    assert!(initial_failed_prefix(I::Alias).is_none());
    assert!(initial_failed_prefix(I::Copy).is_none());
    assert!(restore_failed_prefix(R::RestoreState, true).is_none());
}

#[test]
fn cpu_b187_failed_handoff_retires_only_exact_proved_prefix_without_publication() {
    use RestoreCopyStep as R;
    for failure in [R::SignalPrepared, R::WaitPrepared, R::SignalCopied,
        R::WaitCopied, R::SignalComplete] {
        let prefix = restore_failed_prefix(failure, true).unwrap();
        let mut state = HandoffDrainState::default();
        let phase = RestoreIssuePhase::new();
        assert!(phase.begin_mapping() && phase.mapped());
        assert!(!phase.issue(|| {
            state.issue(prefix, || true);
            false
        }));
        state.issue(prefix, || panic!("never retry marker"));
        let mut quarantine = FlightQuarantine::new();
        quarantine.reserve().unwrap();
        quarantine.park(42);
        let predecessors = std::array::from_fn(|i| u64::from(prefix.accepted & (1 << i) != 0));
        let seen = state.observe(|| (predecessors, 0, true));
        assert_eq!(quarantine.landed::<1>(|_| seen), [None]);
        let seen = state.observe(|| (predecessors, 1, true));
        assert_eq!(quarantine.landed::<1>(|_| seen), [Some(42)]);
        assert_eq!(quarantine.landed::<1>(|_| seen), [None]);
        assert!(!phase.signalled());
        assert_eq!(private_retirement_seen(phase.signalled(), seen), u64::MAX);
        assert!(!restored_contents_complete(phase.signalled(), seen, false));
    }
    // A failed Wait might have been refused, so its target marker can
    // land before the accepted predecessor. Both proofs are necessary.
    let prefix = restore_failed_prefix(R::WaitCopied, true).unwrap();
    let mut state = HandoffDrainState::default();
    state.issue(prefix, || true);
    assert_eq!(state.observe(|| ([1, 0, 0], 1, true)), 0);
    assert_eq!(state.observe(|| ([1, 1, 0], 1, true)), 1);
}

#[test]
fn cpu_b187_failed_handoff_rejects_unissued_regressed_and_removed_fences() {
    use RestoreCopyStep as R;
    let prefix = restore_failed_prefix(R::WaitPrepared, true).unwrap();
    let mut refused = HandoffDrainState::default();
    refused.issue(prefix, || false);
    assert_eq!(refused.observe(|| panic!("failed marker is not evidence")), u64::MAX);
    for (fences, marker, healthy) in [
        ([1, 1, 0], 1, true), ([1, 0, 1], 1, true),
        ([2, 0, 0], 1, true), ([1, 0, 0], 2, true),
        ([1, 0, 0], 1, false), ([u64::MAX, 0, 0], 1, true),
    ] {
        let mut state = HandoffDrainState::default();
        state.issue(prefix, || true);
        assert_eq!(state.observe(|| (fences, marker, healthy)), u64::MAX);
        assert_eq!(state.observe(|| ([1, 0, 0], 1, true)), u64::MAX);
    }
    let mut state = HandoffDrainState::default();
    state.issue(prefix, || true);
    assert_eq!(state.observe(|| ([1, 0, 0], 0, true)), 0);
    assert_eq!(state.observe(|| ([0, 0, 0], 1, true)), u64::MAX);
    assert_eq!(state.observe(|| ([1, 0, 0], 1, true)), u64::MAX);
    // Failed Signal may nevertheless leave its numeric value, but that
    // is never accepted as a completion substitute for the marker.
    let mut state = HandoffDrainState::default();
    state.issue(restore_failed_prefix(R::SignalCopied, true).unwrap(), || true);
    assert_eq!(state.observe(|| ([1, 1, 0], 0, true)), 0);
    assert_eq!(state.observe(|| ([1, 1, 0], 1, true)), 1);
}

#[test]
fn cpu_b187_failed_handoff_source_requires_accepted_copy_or_whole_drain() {
    use RestoreCopyStep as R;
    let mut failed_copy = HandoffDrainState::default();
    failed_copy.issue(restore_failed_prefix(R::SignalCopied, true).unwrap(), || false);
    assert!(!failed_copy.source_landed(|| panic!("failed COPY signal not accepted")));
    let mut failed_restore = HandoffDrainState::default();
    failed_restore.issue(restore_failed_prefix(R::WaitCopied, true).unwrap(), || false);
    assert_eq!(failed_restore.observe(|| panic!("refused marker")), u64::MAX);
    static LEDGER: AtomicU64 = AtomicU64::new(0);
    assert!(charge_bytes(&LEDGER, 96, 96));
    let mut destination = InitialCharge(96, &LEDGER);
    let source = Mutex::new(Some(destination.split(32)));
    assert!(take_landed_restore_source(&source, ||
        failed_restore.source_landed(|| ([1, 0, 0], true))).is_none());
    assert_eq!(LEDGER.load(Acquire), 96);
    drop(take_landed_restore_source(&source, ||
        failed_restore.source_landed(|| ([1, 1, 0], true))));
    assert_eq!(LEDGER.load(Acquire), 64);
    assert!(take_landed_restore_source(&source, || panic!("source already released")).is_none());
    assert!(!failed_restore.source_landed(|| ([0, 1, 0], true)));
    assert!(!failed_restore.source_landed(|| panic!("regressed predecessor")));
    drop(destination);
    assert_eq!(LEDGER.load(Acquire), 0);
}

/// No intermediate fence is a completion receipt for the whole chain.
fn restore_copy_completion(prepared: u64, copied: u64, restored: u64) -> u64 {
    if [prepared, copied, restored].iter().any(|&seen| seen > 1) { return u64::MAX; }
    if prepared == 1 && copied == 1 && restored == 1 { 1 } else { 0 }
}

fn restore_transfer_matches(expected: (usize, u32, u32, u32),
    actual: (usize, u32, u32, u32)) -> bool {
    let (native, before, coverage, copied) = expected;
    expected == actual && native != 0 && before != 0
        && before & !coverage == 0 && copied != 0 && copied & !coverage == 0
        && (before == coverage || copied == coverage)
}

// The source is consumed only by COPY. Its successful signal and both
// predecessor/COPY fences suffice to recycle it even if the final DIRECT
// state transition is delayed or its Signal failed. Device removal or
// impossible fence values are never evidence of completion.
fn restore_source_landed(signalled: bool, prepared: u64, copied: u64, final_seen: u64) -> bool {
    signalled && prepared == 1 && copied == 1 && final_seen <= 1
}

#[test]
fn cpu_b176_restore_receipt_binds_native_mapping_and_copy() {
    let remap = (17, 0b1000, 0b1100, 0b1100);
    assert!(restore_transfer_matches(remap, remap));
    for other in [(18, 0b1000, 0b1100, 0b1100),
        (17, 0b0100, 0b1100, 0b1100), (17, 0b1000, 0b1110, 0b1110),
        (17, 0b1000, 0b1100, 0b0100)] {
        assert!(!restore_transfer_matches(remap, other));
    }
    let refresh = (17, 0b1100, 0b1100, 0b0100);
    assert!(restore_transfer_matches(refresh, refresh));
    for invalid in [(0, 8, 12, 12), (17, 0, 12, 12), (17, 8, 4, 4),
        (17, 8, 12, 4), (17, 8, 8, 0), (17, 8, 8, 12)] {
        assert!(!restore_transfer_matches(invalid, invalid));
    }
}

#[test]
fn cpu_b176_restore_copy_source_can_retire_independently() {
    static LEDGER: AtomicU64 = AtomicU64::new(0);
    for signalled in [false, true] {
        for prepared in [0, 1, 2, u64::MAX] {
            for copied in [0, 1, 2, u64::MAX] {
                for restored in [0, 1, 2, u64::MAX] {
                    assert_eq!(restore_source_landed(signalled, prepared, copied, restored),
                        signalled && prepared == 1 && copied == 1 && restored <= 1);
                }
            }
        }
    }
    assert!(charge_bytes(&LEDGER, 96, 96));
    let mut mapping = InitialCharge(96, &LEDGER);
    let mut source = Some(mapping.split(32));
    assert_eq!(LEDGER.load(Acquire), 96);
    // COPY has not landed: both ownership charges remain.
    drop(source.take_if(|_| restore_source_landed(true, 1, 0, 0)));
    assert_eq!(LEDGER.load(Acquire), 96);
    // COPY landed, but final restore has not: only the exact upload
    // charge may be released; full-chain retirement must still refuse.
    assert!(!restored_contents_complete(true, restore_copy_completion(1, 1, 0), false));
    drop(source.take_if(|_| restore_source_landed(true, 1, 1, 0)));
    assert_eq!(LEDGER.load(Acquire), 64);
    assert!(source.take_if(|_| restore_source_landed(true, 1, 1, 1)).is_none());
    drop(mapping);
    assert_eq!(LEDGER.load(Acquire), 0);
}

impl RestoreQueueReceipt {
    pub(crate) fn device(&self) -> &ID3D12Device { &self.device }
    pub(crate) fn mapping_queue(&self) -> &ID3D12CommandQueue { &self.mapping_queue }
    pub(crate) fn destination(&self) -> &ID3D12Resource { &self.destination }
    pub(crate) fn matches_transfer(&self, native: usize, before: u32, coverage: u32, copied: u32) -> bool {
        restore_transfer_matches((self.destination.as_raw() as usize, self.before, self.coverage, self.copied),
            (native, before, coverage, copied))
    }
    pub(crate) fn begin_mapping(&self) -> bool { self.phase.begin_mapping() }
    pub(crate) fn mark_mapped(&self) -> bool { self.phase.mapped() }

    fn issue(&self, locked_mapping_queue: &ID3D12CommandQueue) -> bool {
        if self.mapping_queue.as_raw() != locked_mapping_queue.as_raw() { return false; }
        self.phase.issue(|| {
            if let Some(handoff) = &self.handoff {
                let separate = self.mapping_queue.as_raw() != handoff.restore_queue.as_raw();
                let sent = send_restore_copy(|step| unsafe {
                    let target = match restore_queue_role(step, separate) {
                        RestoreQueueRole::Prepare => &self.mapping_queue,
                        RestoreQueueRole::Copy => &handoff.queue,
                        RestoreQueueRole::Restore => &handoff.restore_queue,
                    };
                    match step {
                        RestoreCopyStep::Prepare => target.ExecuteCommandLists(&[Some(handoff.prepare.list.clone())]),
                        RestoreCopyStep::SignalPrepared => target.Signal(&handoff.prepared, 1)?,
                        RestoreCopyStep::WaitPrepared => target.Wait(&handoff.prepared, 1)?,
                        RestoreCopyStep::Copy => target.ExecuteCommandLists(&[Some(self.command.list.clone())]),
                        RestoreCopyStep::SignalCopied => {
                            target.Signal(&handoff.copied, 1)?;
                            self.copy_signalled.store(true, Release);
                        }
                        RestoreCopyStep::WaitCopied => target.Wait(&handoff.copied, 1)?,
                        RestoreCopyStep::RestoreState => target.ExecuteCommandLists(&[Some(handoff.restore.list.clone())]),
                        RestoreCopyStep::SignalComplete => target.Signal(&self.final_fence, 1)?,
                    }
                    Ok::<(), windows::core::Error>(())
                });
                if let Err((step, _)) = &sent {
                    if let (Some(drain), Some(prefix)) = (&self.failed_handoff, restore_failed_prefix(*step, separate)) {
                        let target = match prefix.target {
                            RestoreQueueRole::Prepare => &self.mapping_queue,
                            RestoreQueueRole::Copy => &handoff.queue,
                            RestoreQueueRole::Restore => &handoff.restore_queue,
                        };
                        drain.issue(prefix, &self.device, target);
                    }
                }
                sent.is_ok()
            } else {
                unsafe {
                    self.mapping_queue.ExecuteCommandLists(&[Some(self.command.list.clone())]);
                    let sent = self.mapping_queue.Signal(&self.final_fence, 1).is_ok();
                    if !sent {
                        if let Some(drain) = &self.failed_direct {
                            drain.issue(&self.device, &self.mapping_queue);
                        }
                    }
                    sent
                }
            }
        })
    }

    fn signalled(&self) -> bool { self.phase.signalled() }
    fn accepted_fences(&self) -> Option<u8> {
        if !self.signalled() { return None; }
        let (prepared, copied) = self.handoff.as_ref().map_or((None, None), |handoff|
            (Some(&handoff.prepared), Some(&handoff.copied)));
        observe_private_fences(&self.observation, &self.device, [prepared, copied, Some(&self.final_fence)])
    }
    fn completion_seen(&self) -> u64 {
        let expected = if self.handoff.is_some() { 7 } else { 4 };
        self.accepted_fences().map_or(u64::MAX, |seen| u64::from(seen == expected))
    }

    fn retirement_seen(&self) -> u64 {
        private_retirement_seen(self.signalled(), self.completion_seen())
    }

    fn physical_seen(&self) -> u64 {
        if self.phase.failed() {
            if let Some(handoff) = &self.handoff {
                return self.failed_handoff.as_ref().map_or(u64::MAX, |drain|
                    drain.seen(&self.device, [&handoff.prepared, &handoff.copied], Some(&self.final_fence)));
            }
            return self.failed_direct.as_ref().map_or(u64::MAX, |drain| drain.seen(&self.device));
        }
        self.retirement_seen()
    }

    fn source_landed(&self) -> bool {
        let Some(handoff) = &self.handoff else { return self.physical_seen() == 1; };
        if self.phase.failed() {
            return self.physical_seen() == 1 || self.failed_handoff.as_ref().is_some_and(|drain|
                drain.restore_source_landed(&self.device, [&handoff.prepared, &handoff.copied, &self.final_fence]));
        }
        self.copy_signalled.load(Acquire) && self.accepted_fences().is_some_and(|seen| seen & 3 == 3)
    }

    pub(crate) fn completed_fence(&self) -> Option<&ID3D12Fence> {
        (self.retirement_seen() == 1).then_some(&self.final_fence)
    }
}

#[test]
fn cpu_b165_restore_issue_is_single_use_and_requires_mapping() {
    let phase = RestoreIssuePhase::new();
    assert!(!phase.issue(|| panic!("must map first")));
    assert!(!phase.mapped());
    assert!(phase.begin_mapping());
    assert!(!phase.begin_mapping());
    assert!(!phase.issue(|| panic!("must finish mapping first")));
    assert!(phase.mapped());
    assert!(!phase.mapped());
    assert!(phase.issue(|| true));
    assert!(phase.signalled());
    assert!(!phase.issue(|| panic!("must not reissue")));
    let failed = RestoreIssuePhase::new();
    assert!(failed.begin_mapping());
    assert!(failed.mapped());
    assert!(!failed.issue(|| false));
    assert!(!failed.signalled());
    assert!(!failed.mapped());
    assert!(!failed.issue(|| panic!("must not retry uncertain issue")));
    assert!(restore_queue_roles_valid(1, 2, 1, false));
    assert!(restore_queue_roles_valid(1, 2, 3, true));
    assert!(!restore_queue_roles_valid(1, 2, 1, true));
    assert!(!restore_queue_roles_valid(1, 2, 3, false));
    assert!(!restore_queue_roles_valid(1, 1, 3, true));
    assert!(!restore_queue_roles_valid(1, 2, 2, true));
    assert!(!restore_queue_roles_valid(0, 2, 3, true));
    assert!(restore_fences_distinct(1, 2, 3));
    assert!(!restore_fences_distinct(1, 2, 2));
    assert!(!restore_fences_distinct(1, 1, 3));
    assert!(!restore_fences_distinct(1, 2, 1));
    assert!(!restore_fences_distinct(1, 0, 3));
}

#[test]
fn cpu_b99_in_place_copy_orders_mapping_activation_transfer_and_restoration() {
    use RestoreCopyStep::*;
    let expected = [Prepare, SignalPrepared, WaitPrepared, Copy, SignalCopied,
        WaitCopied, RestoreState, SignalComplete];
    let mut seen = Vec::new();
    send_restore_copy(|step| { seen.push(step); Ok::<(), ()>(()) }).unwrap();
    assert_eq!(seen, expected);
    for (i, &failed) in expected.iter().enumerate() {
        let mut seen = Vec::new();
        assert_eq!(send_restore_copy(|step| {
            seen.push(step);
            if step == failed { Err(step) } else { Ok(()) }
        }), Err((failed, failed)));
        assert_eq!(seen.as_slice(), &expected[..=i]);
    }
    assert!(!IN_PLACE_COPY_QUEUE);
}

#[test]
fn cpu_b108_independent_restore_queue_never_blocks_next_mapping_preparation() {
    use RestoreCopyStep::*;
    use RestoreQueueRole as Q;
    let mut per_queue = [Vec::new(), Vec::new(), Vec::new()];
    // The real issue order is retained; only the final DIRECT operations
    // are routed away from the preparation queue for disjoint owners.
    for owner in [1, 2] {
        send_restore_copy(|step| {
            let queue = match restore_queue_role(step, true) {
                Q::Prepare => 0, Q::Copy => 1, Q::Restore => 2
            };
            per_queue[queue].push((owner, step));
            Ok::<(), ()>(())
        }).unwrap();
    }
    assert_eq!(per_queue[0], vec![(1, Prepare), (1, SignalPrepared),
        (2, Prepare), (2, SignalPrepared)]);
    assert_eq!(per_queue[1], vec![(1, WaitPrepared), (1, Copy), (1, SignalCopied),
        (2, WaitPrepared), (2, Copy), (2, SignalCopied)]);
    assert_eq!(per_queue[2], vec![(1, WaitCopied), (1, RestoreState), (1, SignalComplete),
        (2, WaitCopied), (2, RestoreState), (2, SignalComplete)]);
    for step in [WaitCopied, RestoreState, SignalComplete] {
        assert_eq!(restore_queue_role(step, false), Q::Prepare);
    }
}

#[test]
fn cpu_b99_in_place_copy_needs_every_exact_fence_and_successful_signal() {
    for prepared in [0, 1, 2, u64::MAX] {
        for copied in [0, 1, 2, u64::MAX] {
            for restored in [0, 1, 2, u64::MAX] {
                let seen = restore_copy_completion(prepared, copied, restored);
                let complete = prepared == 1 && copied == 1 && restored == 1;
                assert_eq!(restored_contents_complete(true, seen, false), complete);
                assert!(!restored_contents_complete(false, seen, false));
                assert!(!restored_contents_complete(true, seen, true));
                assert_eq!(private_retirement_seen(false, seen), u64::MAX);
                if [prepared, copied, restored].iter().any(|&seen| seen > 1) {
                    assert_eq!(initial_status(true, seen, false), InitialStatus::Failed);
                }
            }
        }
    }
    // A timed-out transfer is not publishable. A late, exact complete
    // chain can still retain the actual uploaded contents in quarantine.
    assert_eq!(initial_status(true, restore_copy_completion(1, 1, 0), true), InitialStatus::Failed);
    assert_eq!(initial_status(true, restore_copy_completion(1, 1, 1), true), InitialStatus::Complete);
}

/// Same-native expansion is intentionally more conservative than first
/// residency. We reinitialize all retained and newly mapped groups after
/// activation, rather than assuming untouched data inherits across an
/// alias barrier. No second native texture or old-group tile lease.
struct RestoreFlight {
    copy: Arc<HostTexture>,
    permit: crate::tiles::RestorePermit,
    plan: super::PrivateMipUpload,
    proof: Option<crate::tiles::RestoreSourceProof>,
    copied: u32,
    resource: usize,
    _charge: InitialCharge,
    // An independent private queue may outlive ordinary submission
    // retirement. Keep the exact pool slice until its own COPY fence lands.
    source: Arc<PrivateUploadOwner>,
    quarantine: Option<QuarantineSlot<RestoreFlight>>,
    receipt: Arc<RestoreQueueReceipt>,
    restored_state: u32,
    began: std::time::Instant,
}

enum PrivateUploadReturn {
    Staging(crate::pool::StagingPiece),
    Native(crate::pool::PrivateNativeUpload),
}

struct PrivateUploadSource {
    _resource: ID3D12Resource,
    _piece: Option<PrivateUploadReturn>,
    _charge: InitialCharge,
}

// SAFETY: the allocation and its unique return token move together; the
// native resource and our atomic COM notice are free-threaded, and the
// bytes are immutable until COPY lands.
unsafe impl Send for PrivateUploadSource {}

impl PrivateUploadSource {
    fn release_landed(self) {
        // SAFETY: the source is either extracted using its exact successful
        // private transfer receipt or held by an exclusively unissued owner.
        // No ordinary list owns this slice.
        let Self { _resource, _piece, _charge } = self;
        release_private_upload_parts(_resource, _piece, _charge,
            |piece| unsafe { match piece {
                PrivateUploadReturn::Staging(piece) => piece.return_private_completed(),
                PrivateUploadReturn::Native(token) => token.release_landed(),
            } });
    }
}

fn release_private_upload_parts<R, P, C>(resource: R, piece: Option<P>, charge: C,
    return_piece: impl FnOnce(P)) {
    // A completed pool slice can become wholly idle immediately. Drop
    // our native reference before publishing its free range, so the
    // pool's subsequent backing release does not race this last owner.
    drop(resource);
    if let Some(piece) = piece { return_piece(piece); }
    drop(charge);
}

#[test]
fn cpu_b207_private_upload_releases_reference_before_pool_return() {
    use std::cell::Cell;
    struct DropOrder<'a>(&'a Cell<u8>, u8, u8);
    impl Drop for DropOrder<'_> {
        fn drop(&mut self) {
            assert_eq!(self.0.get(), self.1);
            self.0.set(self.2);
        }
    }
    for pooled in [false, true] {
        let order = Cell::new(0);
        release_private_upload_parts(DropOrder(&order, 0, 1), pooled.then_some(7),
            DropOrder(&order, if pooled { 2 } else { 1 }, 3), |piece| {
                assert_eq!(piece, 7);
                assert_eq!(order.get(), 1);
                order.set(2);
            });
        assert_eq!(order.get(), 3);
    }
}

/// CPU-writable exclusive staging that has never been submitted to a
/// native copy list. Initial candidates and restores both retain it
/// locally through pre-issue validation. A restore may also keep it
/// across a single tile-relief retry; the next attempt must detile again.
struct UnissuedRestoreUpload {
    source: Option<PrivateUploadSource>,
    bytes: u64,
    base: u64,
    data: usize,
}

fn restore_retry_charge<T>(retry: &mut Option<T>, required: bool,
    upload: u64, extra: u64, limit: u64, size: impl FnOnce(&T) -> u64) -> Option<(Option<T>, u64)> {
    let reused = retry.take().filter(|source| {
        // Target-local relief can shrink the mapped union. Retain its
        // exclusive, never-issued allocation if the new footprint fits.
        // Charge its entire original capacity, not the smaller payload.
        if !required || upload == 0 { return false; }
        let capacity = size(source);
        upload <= capacity && capacity.checked_add(extra).is_some_and(|sum| sum <= limit)
    });
    let charge = extra.checked_add(if reused.is_some() { 0 } else { upload })?;
    Some((reused, charge))
}

impl UnissuedRestoreUpload {
    fn new(resource: ID3D12Resource, piece: Option<PrivateUploadReturn>,
        charge: InitialCharge, bytes: u64, base: u64, data: *mut u8) -> Self {
        Self { source: Some(PrivateUploadSource { _resource: resource, _piece: piece,
            _charge: charge }), bytes, base, data: data as usize }
    }

    fn resource(&self) -> &ID3D12Resource {
        &self.source.as_ref().expect("unissued restore source")._resource
    }

    fn take_for_issue(mut self) -> PrivateUploadSource {
        self.source.take().expect("unissued restore source")
    }
}

impl Drop for UnissuedRestoreUpload {
    fn drop(&mut self) {
        if let Some(source) = self.source.take() {
            // No native command referencing this exclusive slice has
            // executed. It may return without the ordinary watermark.
            source.release_landed();
        }
    }
}

enum PrivateUploadReceipt {
    Initial(Arc<InitialQueueReceipt>),
    Restore(Arc<RestoreQueueReceipt>),
}

impl PrivateUploadReceipt {
    fn source_landed(&self) -> bool {
        match self {
            Self::Initial(receipt) => receipt.physical_seen() == 1,
            Self::Restore(receipt) => receipt.source_landed(),
        }
    }
}

struct PrivateUploadOwner {
    receipt: PrivateUploadReceipt,
    source: Mutex<Option<PrivateUploadSource>>,
}

impl PrivateUploadOwner {
    fn take_landed(&self) -> Option<PrivateUploadSource> {
        take_landed_restore_source(&self.source, || self.receipt.source_landed())
    }

    fn poll(&self) {
        if let Some(source) = self.take_landed() { source.release_landed(); }
    }

    // Called only after this exact flight has observed physical completion.
    // Its proof covers the source as well as the destination. Extract once
    // outside the quarantine lock, without relying on a second fence read
    // or a try_lock that might fail just before the last owner is dropped.
    fn release_proved(&self) {
        let source = self.source.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(source) = source { source.release_landed(); }
    }
}

fn take_landed_restore_source<T>(slot: &Mutex<Option<T>>, landed: impl FnOnce() -> bool) -> Option<T> {
    // A collector racing final retirement must not block the mandatory
    // reader or recycle the same source twice.
    slot.try_lock().ok()?.take_if(|_| landed())
}

const LIVE_RESTORE_SOURCES: usize = 64;

// A bounded weak index cannot keep an unissued or already retired flight
// alive. Saturation falls back to the flight's own polling/retirement.
struct LiveRestoreSources<T> {
    entries: [Option<Weak<T>>; LIVE_RESTORE_SOURCES],
}

impl<T> LiveRestoreSources<T> {
    const fn new() -> Self { Self { entries: [const { None }; LIVE_RESTORE_SOURCES] } }

    fn register(&mut self, owner: &Arc<T>) -> bool {
        let Some(slot) = self.entries.iter_mut().find(|entry|
            entry.as_ref().is_none_or(|weak| weak.strong_count() == 0)) else { return false; };
        *slot = Some(Arc::downgrade(owner));
        true
    }

    fn snapshot(&self) -> [Option<Weak<T>>; LIVE_RESTORE_SOURCES] {
        self.entries.clone()
    }
}

static LIVE_PRIVATE_UPLOADS: Mutex<LiveRestoreSources<PrivateUploadOwner>> =
    Mutex::new(LiveRestoreSources::new());

fn collect_live_restore_sources() {
    let snapshot = LIVE_PRIVATE_UPLOADS.lock().unwrap_or_else(|e| e.into_inner()).snapshot();
    // Upgrade, query native fences, return pool ranges and release COM
    // ownership outside the registry mutex.
    for weak in snapshot.into_iter().flatten() {
        if let Some(owner) = weak.upgrade() { owner.poll(); }
    }
}

#[test]
fn cpu_b179_initial_upload_recycles_before_publication_without_releasing_destination() {
    static LEDGER: AtomicU64 = AtomicU64::new(0);
    assert!(charge_bytes(&LEDGER, 96, 96));
    let mut destination = InitialCharge(96, &LEDGER);
    let source = Mutex::new(Some(destination.split(32)));
    // A mapping signal alone, a failed final signal and an impossible
    // fence cannot authorize an upload return.
    for (signalled, mapped, copied) in [(true, 1, 0), (false, 1, 1),
        (true, 0, 1), (true, u64::MAX, 1), (true, 1, 2)] {
        assert!(take_landed_restore_source(&source, ||
            private_retirement_seen(signalled, initial_copy_completion(mapped, copied)) == 1).is_none());
        assert_eq!(LEDGER.load(Acquire), 96);
    }
    drop(take_landed_restore_source(&source, ||
        private_retirement_seen(true, initial_copy_completion(1, 1)) == 1));
    assert_eq!(LEDGER.load(Acquire), 64);
    // The destination remains private and charged while the CPU
    // revalidates source bytes; another upload can use the freed budget.
    assert!(charge_bytes(&LEDGER, 32, 96));
    drop(InitialCharge(32, &LEDGER));
    assert!(take_landed_restore_source(&source, || true).is_none());
    drop(destination);
    assert_eq!(LEDGER.load(Acquire), 0);
}

#[test]
fn cpu_b178_live_restore_source_retirement_preserves_pending_flight() {
    static LEDGER: AtomicU64 = AtomicU64::new(0);
    struct Flight {
        source: Mutex<Option<InitialCharge>>,
        _mapping: InitialCharge,
        copied: AtomicU64,
    }
    let make = || {
        assert!(charge_bytes(&LEDGER, 48, 96));
        let mut mapping = InitialCharge(48, &LEDGER);
        let source = mapping.split(32);
        Arc::new(Flight { source: Mutex::new(Some(source)), _mapping: mapping,
            copied: AtomicU64::new(0) })
    };
    let a = make();
    let b = make();
    let mut index = LiveRestoreSources::new();
    assert!(index.register(&a));
    assert!(index.register(&b));
    let collect = |index: &LiveRestoreSources<Flight>| {
        for weak in index.snapshot().into_iter().flatten() {
            if let Some(flight) = weak.upgrade() {
                drop(take_landed_restore_source(&flight.source, ||
                    restore_source_landed(true, 1, flight.copied.load(Acquire), 0)));
            }
        }
    };
    collect(&index);
    assert_eq!(LEDGER.load(Acquire), 96);
    assert!(!charge_bytes(&LEDGER, 32, 96));
    a.copied.store(1, Release);
    // A competing owner of the same slot must not block collection
    // or allow a second caller to return the range.
    let locked = a.source.lock().unwrap();
    collect(&index);
    assert_eq!(LEDGER.load(Acquire), 96);
    drop(locked);
    collect(&index);
    assert_eq!(LEDGER.load(Acquire), 64);
    assert!(charge_bytes(&LEDGER, 32, 96));
    drop(InitialCharge(32, &LEDGER));
    collect(&index);
    assert_eq!(LEDGER.load(Acquire), 64);
    assert!(a.source.lock().unwrap().is_none());
    assert!(b.source.lock().unwrap().is_some());
    assert!(!restored_contents_complete(true, restore_copy_completion(1, 1, 0), false));
    b.copied.store(1, Release);
    collect(&index);
    assert_eq!(LEDGER.load(Acquire), 32);
    drop(a);
    drop(b);
    assert_eq!(LEDGER.load(Acquire), 0);
    assert!(index.snapshot().into_iter().flatten().all(|weak| weak.upgrade().is_none()));
}

#[test]
fn cpu_b178_live_restore_index_is_bounded_and_weak() {
    let mut index = LiveRestoreSources::new();
    let owners: Vec<_> = (0..LIVE_RESTORE_SOURCES).map(Arc::new).collect();
    for owner in &owners { assert!(index.register(owner)); }
    let extra = Arc::new(LIVE_RESTORE_SOURCES);
    assert!(!index.register(&extra));
    let mut owners = owners;
    let old = owners.pop().unwrap();
    let weak = Arc::downgrade(&old);
    drop(old);
    assert!(weak.upgrade().is_none());
    assert!(index.register(&extra));
    assert!(index.snapshot().into_iter().flatten().any(|weak|
        weak.upgrade().is_some_and(|owner| Arc::ptr_eq(&owner, &extra))));
}

// SAFETY: exact immutable source, destination, queue and mapping exclusion
// all move together; D3D12 interfaces are free-threaded.
unsafe impl Send for RestoreFlight {}

impl RestoreFlight {
    fn completion_seen(&self) -> u64 {
        self.receipt.completion_seen()
    }

    fn retirement_seen(&self) -> u64 {
        self.receipt.retirement_seen()
    }

    fn take_landed_source(&mut self) -> Option<PrivateUploadSource> {
        self.source.take_landed()
    }

    fn record_completed_contents(&mut self, seen: u64) -> bool {
        if !restored_contents_complete(self.receipt.signalled(), seen,
            self.copy.host_written.load(Acquire))
            || !restore_state_matches(self.restored_state, self.copy.state.load(Acquire))
            || !self.proof.take().is_some_and(|proof|
                self.permit.finish(proof, self.copied, &self.receipt)) {
            // The queue receipt alone is insufficient to establish
            // restored contents. A contradictory state/coverage proof
            // must not release the permit as an ordinary refusal.
            self.permit.quarantine_transfer(true);
            INITIAL_DISABLED.store(true, Release);
            return false;
        }
        COMPLETED_UPLOAD_BYTES.fetch_add(self.plan.bytes, Relaxed);
        self.plan.traffic().publish(&COMPLETED_UPLOAD_PAYLOAD);
        true
    }

    /// Consume an issued flight only after an exact completion receipt.
    /// A timeout is not a permanent identity failure; keep the exclusive
    /// permit in quarantine until the collector lands this same chain.
    fn retire(mut self) -> Option<u32> {
        let seen = self.retirement_seen();
        if seen != 1 {
            self.source.poll();
            let failed = !self.receipt.signalled() || seen == u64::MAX;
            if failed { INITIAL_DISABLED.store(true, Release); }
            self.permit.quarantine_transfer(failed);
            self.quarantine.take().expect("preissued quarantine slot").park(self);
            return None;
        }
        self.source.release_proved();
        let coverage = self.permit.coverage();
        self.record_completed_contents(seen).then_some(coverage)
    }
}

fn restored_contents_complete(signalled: bool, seen: u64, written: bool) -> bool {
    signalled && !written && seen == 1
}

fn restore_state_matches(expected: u32, actual: u32) -> bool {
    expected == actual && restore_state(expected).is_some()
}

#[test]
fn cpu_b87_restore_retains_only_exact_completed_native_contents() {
    assert!(restored_contents_complete(true, 1, false));
    assert!(!restored_contents_complete(false, 1, false));
    assert!(!restored_contents_complete(true, 0, false));
    assert!(!restored_contents_complete(true, 2, false));
    assert!(!restored_contents_complete(true, u64::MAX, false));
    assert!(!restored_contents_complete(true, 1, true));
    assert!(restore_state_matches(0xc0, 0xc0));
    assert!(restore_state_matches(0, 0));
    assert!(!restore_state_matches(0xc0, 0));
    assert!(!restore_state_matches(0x400, 0x400));
    // Source-currentness is separate from proof of physical contents.
    // A stale source never becomes a current sparse read by completing
    // an upload, but the exact copied bytes are reusable on a later
    // refresh of this identity.
    let old = super::digest(b"old source");
    let changed = super::digest(b"changed source");
    assert!(restored_contents_complete(true, 1, false));
    assert!(!initial_source_eligible(old, Some(changed), true, false));
    assert!(initial_source_eligible(old, Some(old), true, false));
}
static RESTORE_QUARANTINE: Mutex<FlightQuarantine<RestoreFlight>> = Mutex::new(FlightQuarantine::new());

pub(crate) struct InPlaceRestore {
    flight: Option<RestoreFlight>,
}

/// One issued background restore, shared by the worker and a settled
/// mandatory reader of the same sole-native identity. Only one can
/// consume the transfer and its permit. The worker retains the strong
/// handle; the tile owner has only a weak registration.
pub(crate) struct BackgroundRestore {
    resource: usize,
    copy: std::sync::Weak<HostTexture>,
    state: Mutex<BackgroundLanding<InPlaceRestore>>,
    joined: AtomicBool,
}

/// Physical coverage may drive another speculative work request, but
/// only current source evidence may refresh the worker's use age.
pub(crate) struct BackgroundRestoreCompletion {
    pub(crate) coverage: u32,
    pub(crate) source_current: bool,
}

enum BackgroundLanding<F> {
    Issued(F),
    Landed(Option<u32>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackgroundJoin {
    Pending,
    Complete(u32),
    Uncertain,
}

impl<F> BackgroundLanding<F> {
    fn status(&self, status: impl FnOnce(&F) -> InitialStatus) -> InitialStatus {
        match self {
            Self::Issued(flight) => status(flight),
            Self::Landed(Some(_)) => InitialStatus::Complete,
            Self::Landed(None) => InitialStatus::Failed,
        }
    }

    /// Observe before taking ownership. A pending fence does not
    /// release anything. A terminal observation consumes the exact
    /// transfer once, including its quarantine path on uncertainty.
    fn land(&mut self, status: impl FnOnce(&F) -> InitialStatus,
        retire: impl FnOnce(F) -> Option<u32>) -> BackgroundJoin {
        if let Self::Issued(flight) = self {
            if status(flight) == InitialStatus::Pending { return BackgroundJoin::Pending; }
            let Self::Issued(flight) = std::mem::replace(self, Self::Landed(None)) else {
                unreachable!("exact background transfer");
            };
            *self = Self::Landed(retire(flight));
        }
        match self {
            Self::Landed(Some(coverage)) => BackgroundJoin::Complete(*coverage),
            Self::Landed(None) => BackgroundJoin::Uncertain,
            Self::Issued(_) => unreachable!("terminal transfer"),
        }
    }
}

impl BackgroundRestore {
    pub(crate) fn start(resource: This, copy: Arc<HostTexture>,
        permit: crate::tiles::RestorePermit) -> Option<Arc<Self>> {
        if !crate::resource::single_native_refresh_owner(resource, &copy)
            || permit.required_restore() || permit.submission_refresh() {
            return None;
        }
        let flight = InPlaceRestore::start(resource, copy.clone(), permit)?;
        let shared = Arc::new(Self { resource: resource as usize, copy: Arc::downgrade(&copy),
            state: Mutex::new(BackgroundLanding::Issued(flight)), joined: AtomicBool::new(false) });
        {
            let state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            let BackgroundLanding::Issued(flight) = &*state else { unreachable!() };
            // Failure to register is not permission to abandon native
            // work. Dropping the strong handle still retires/quarantines.
            if !flight.flight.as_ref()?.permit.register_background(&shared) { return None; }
        }
        Some(shared)
    }

    pub(crate) fn matches_copy(&self, copy: &Arc<HostTexture>) -> bool {
        self.copy.ptr_eq(&Arc::downgrade(copy))
    }

    pub(crate) fn status(&self) -> InitialStatus {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).status(InPlaceRestore::status)
    }

    pub(crate) fn expired(&self) -> bool {
        match &*self.state.lock().unwrap_or_else(|e| e.into_inner()) {
            BackgroundLanding::Issued(flight) => flight.expired(),
            BackgroundLanding::Landed(_) => false,
        }
    }

    fn land(&self, resource: This, copy: &Arc<HostTexture>, mandatory: bool) -> BackgroundJoin {
        if self.resource != resource as usize || !self.matches_copy(copy) {
            return BackgroundJoin::Uncertain;
        }
        if mandatory { self.joined.store(true, Release); }
        // No title-memory capture or guest identity lock while holding
        // the landing mutex. Only exact native fence retirement.
        // Do not let a contended landing slot bypass the caller's
        // existing bounded join loop. In particular a worker may be
        // releasing native owners after observing completion.
        if mandatory {
            try_background_land(&self.state, InPlaceRestore::status,
                |flight| flight.land_native(resource))
        } else {
            match self.state.lock() {
                Ok(mut state) => state.land(InPlaceRestore::status,
                    |flight| flight.land_native(resource)),
                Err(_) => BackgroundJoin::Uncertain,
            }
        }
    }

    pub(crate) fn finish(&self, resource: This, copy: &Arc<HostTexture>) -> Option<BackgroundRestoreCompletion> {
        let BackgroundJoin::Complete(coverage) = self.land(resource, copy, false) else { return None; };
        let tiled = copy.tiled.as_ref()?;
        // A sealed null demand will independently check its exact
        // requested bytes. Do not make it wait for a redundant union
        // read, or label the physical completion as source-current.
        if self.joined.load(Acquire) || tiled.has_pending_demand() {
            return Some(BackgroundRestoreCompletion { coverage, source_current: false });
        }
        crate::resource::single_native_source_current(resource, copy, coverage)
            .then_some(BackgroundRestoreCompletion { coverage, source_current: true })
    }
}

fn try_background_land<F>(state: &Mutex<BackgroundLanding<F>>,
    status: impl FnOnce(&F) -> InitialStatus,
    retire: impl FnOnce(F) -> Option<u32>) -> BackgroundJoin {
    match state.try_lock() {
        Ok(mut state) => state.land(status, retire),
        Err(std::sync::TryLockError::WouldBlock) => BackgroundJoin::Pending,
        Err(std::sync::TryLockError::Poisoned(_)) => BackgroundJoin::Uncertain,
    }
}

#[test]
fn cpu_b162_background_restore_has_single_exact_retirement_owner() {
    use BackgroundJoin::*;
    let mut slot = BackgroundLanding::Issued(17u64);
    assert_eq!(slot.status(|_| InitialStatus::Pending), InitialStatus::Pending);
    assert_eq!(slot.land(|_| InitialStatus::Pending, |_| unreachable!()), Pending);
    // A mandatory reader may retire the exact issued transfer instead
    // of waiting for its worker. The worker sees the same physical
    // result, never another retirement or synthesized coverage.
    assert_eq!(slot.land(|id| {
        assert_eq!(*id, 17);
        InitialStatus::Complete
    }, |id| {
        assert_eq!(id, 17);
        Some(0b1100)
    }), Complete(0b1100));
    assert_eq!(slot.status(|_| unreachable!()), InitialStatus::Complete);
    assert_eq!(slot.land(|_| unreachable!(), |_| unreachable!()), Complete(0b1100));
    let mut failed = BackgroundLanding::Issued(29u64);
    assert_eq!(failed.land(|_| InitialStatus::Failed, |id| {
        assert_eq!(id, 29);
        None
    }), Uncertain);
    assert_eq!(failed.status(|_| unreachable!()), InitialStatus::Failed);
    assert_eq!(failed.land(|_| unreachable!(), |_| unreachable!()), Uncertain);

    let shared = Mutex::new(BackgroundLanding::Issued(31u64));
    let held = shared.lock().unwrap();
    assert_eq!(try_background_land(&shared, |_| unreachable!(),
        |_| unreachable!()), Pending);
    drop(held);
    assert_eq!(try_background_land(&shared, |_| InitialStatus::Complete,
        |id| { assert_eq!(id, 31); Some(0b1000) }), Complete(0b1000));
    assert_eq!(try_background_land(&shared, |_| unreachable!(),
        |_| unreachable!()), Complete(0b1000));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SubmissionRefresh {
    Ready,
    Refused,
    /// A private copy was issued but its exact completion is unproved.
    /// The caller must not continue the ordinary submission.
    Uncertain,
}

/// Split issue from completion so a settled occurrence can prepare
/// independent native owners while earlier private transfers execute.
/// Dropping an issued attempt still quarantines all exact flight owners.
struct RequiredRestoreAttempt {
    flight: Option<InPlaceRestore>,
    uncertain: bool,
    allocation_refused: bool,
    charge_refused: bool,
    retry_upload: Option<UnissuedRestoreUpload>,
}

pub(crate) struct SubmissionRestore<'p, 's> {
    proof: &'p crate::host::SettledPrivateSubmission<'s>,
    identity: crate::resource::TextureIdentityPin,
    resource: This,
    copy: Arc<HostTexture>,
    requested: u32,
    bytes: u64,
    attempt: RequiredRestoreAttempt,
}

pub(crate) struct SubmissionRestoreOutcome<'p, 's> {
    proof: &'p crate::host::SettledPrivateSubmission<'s>,
    _identity: crate::resource::TextureIdentityPin,
    resource: This,
    copy: Arc<HostTexture>,
    requested: u32,
    bytes: u64,
    result: SubmissionRefresh,
    allocation_refused: bool,
    charge_refused: bool,
    retry_upload: Option<UnissuedRestoreUpload>,
}

impl RequiredRestoreAttempt {
    fn uncertain(&self) -> bool {
        self.uncertain || self.flight.as_ref().is_some_and(|flight| flight.status() == InitialStatus::Failed)
    }

    fn finish(&mut self, resource: This, copy: &Arc<HostTexture>, requested: u32)
        -> (SubmissionRefresh, bool, bool) {
        use SubmissionRefresh::*;
        if self.uncertain() { return (Uncertain, false, false); }
        if let Some(flight) = self.flight.take() {
            loop {
                match flight.status() {
                    InitialStatus::Complete => break,
                    InitialStatus::Failed => return (Uncertain, false, false),
                    InitialStatus::Pending => std::thread::sleep(std::time::Duration::from_millis(1)),
                }
            }
            // Land the actual copied bytes first. The exact requested
            // source check below is sufficient for a mandatory reader;
            // do not reread the whole texture just to discard its result.
            if flight.land_native(resource).is_none() {
                return (Uncertain, false, false);
            }
        }
        if copy.tiled.as_ref().is_some_and(|tiled| tiled.restore_uncertain()) {
            return (Uncertain, false, false);
        }
        if crate::resource::single_native_source_current(resource, copy, requested) {
            (Ready, false, false)
        } else {
            (Refused, self.allocation_refused, self.charge_refused)
        }
    }
}

impl<'p, 's> SubmissionRestore<'p, 's> {
    pub(crate) fn finish_first(self) -> SubmissionRestoreOutcome<'p, 's> {
        let mut attempt = self.attempt;
        let (result, allocation_refused, charge_refused) =
            attempt.finish(self.resource, &self.copy, self.requested);
        SubmissionRestoreOutcome { proof: self.proof, _identity: self.identity,
            resource: self.resource, copy: self.copy, requested: self.requested,
            bytes: self.bytes, result, allocation_refused, charge_refused,
            retry_upload: if result == SubmissionRefresh::Refused && allocation_refused {
                attempt.retry_upload.take()
            } else { None } }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RestoreRetry {
    None,
    GroupCharge,
    TileRelief,
}

fn restore_retry(result: SubmissionRefresh, allocation_refused: bool, charge_refused: bool,
    bytes: u64, grouped: bool) -> RestoreRetry {
    if result != SubmissionRefresh::Refused { return RestoreRetry::None; }
    if charge_refused && grouped { return RestoreRetry::GroupCharge; }
    if allocation_refused && bytes != 0 { return RestoreRetry::TileRelief; }
    RestoreRetry::None
}

#[test]
fn cpu_b106_group_restore_never_retries_uncertain_or_unissued_charge_without_group() {
    use SubmissionRefresh::*;
    use RestoreRetry::*;
    for result in [Ready, Uncertain] {
        assert_eq!(restore_retry(result, true, true, 65536, true), None);
    }
    assert_eq!(restore_retry(Refused, false, true, 65536, false), None);
    assert_eq!(restore_retry(Refused, false, true, 65536, true), GroupCharge);
    assert_eq!(restore_retry(Refused, true, false, 65536, true), TileRelief);
    assert_eq!(restore_retry(Refused, true, false, 0, true), None);
    assert_eq!(restore_retry(Refused, false, false, 65536, true), None);
    assert_eq!(submission_restore_width(), 1);
}

impl SubmissionRestoreOutcome<'_, '_> {
    pub(crate) fn result(&self) -> SubmissionRefresh { self.result }

    /// Called only after all first-attempt transfers of this group have
    /// been settled. Failed allocation may reclaim once. A charge-only
    /// refusal caused by other group flights gets one fresh attempt.
    pub(crate) fn recover(self, retry_group_charge: bool) -> SubmissionRefresh {
        match restore_retry(self.result, self.allocation_refused, self.charge_refused,
            self.bytes, retry_group_charge) {
            RestoreRetry::None => self.result,
            RestoreRetry::GroupCharge => InPlaceRestore::refresh_submission(self.resource,
                self.copy, self.requested, self.proof),
            RestoreRetry::TileRelief => InPlaceRestore::recover_submission(self.resource,
                self.copy, self.requested, self.bytes, self.proof, self.retry_upload),
        }
    }
}

fn restore_charge_limit(required: bool) -> u64 {
    if required {
        // Required restoration does not compete for the speculative
        // flight charge. Its separate bounded charge includes new tiles
        // and staging; native pool cap/growth checks still apply.
        // Reusing already committed storage needs no new OS commitment.
        // Any fresh allocation separately checks real commit headroom.
        INITIAL_LIMIT
    } else {
        INITIAL_LIMIT.min(crate::tiles::private_candidate_limit())
    }
}

/// Only evict a sole-native victim if the worst-case whole-chain
/// reconstruction fits the existing mandatory transfer contract.
/// This proves the geometry and bounded work, not future availability.
pub(crate) fn sole_victim_reconstruction_bounded(copy: &HostTexture) -> bool {
    if INITIAL_DISABLED.load(Acquire) { return false; }
    let (Some(tiled), Some(staging)) = (&copy.tiled, &copy.sparse_source) else { return false; };
    let all = tiled.every_level();
    let Some((coverage, native)) = tiled.private_coverage(all) else { return false; };
    let Some(upload) = staging.private_mip_upload(all) else { return false; };
    coverage == all && staging.serial == copy.serial
        && sole_restore_cost_bounded(staging.read as u64, native, upload.bytes,
            restore_charge_limit(true))
        // A tile-heap OOM now starts the speculative growth cooldown.
        // Do not let that cooldown alone forbid reclaiming a sole owner
        // during mandatory recovery. Require a fresh host commit sample
        // for its worst-case required upload instead.
        && upload.bytes.checked_add(65535).map(|n| n & !65535)
            .is_some_and(crate::residency::required_staging_room)
}

fn sole_restore_cost_bounded(source: u64, native: u64, upload: u64, limit: u64) -> bool {
    source != 0 && source <= INITIAL_LIMIT && native != 0 && upload != 0
        && native.checked_add(upload).is_some_and(|bytes| bytes <= limit)
}

#[test]
fn cpu_b95_sole_eviction_requires_bounded_worst_case_reconstruction() {
    assert!(sole_restore_cost_bounded(INITIAL_LIMIT, 32<<20, 32<<20, INITIAL_LIMIT));
    assert!(!sole_restore_cost_bounded(INITIAL_LIMIT+1, 1, 1, INITIAL_LIMIT));
    assert!(!sole_restore_cost_bounded(1, 32<<20, (32<<20)+1, INITIAL_LIMIT));
    assert!(!sole_restore_cost_bounded(1, u64::MAX, 1, INITIAL_LIMIT));
    assert!(!sole_restore_cost_bounded(1, 1, 1, 0));
    assert!(!sole_restore_cost_bounded(0, 1, 1, INITIAL_LIMIT));
}

#[test]
fn cpu_b90_required_restore_charge_is_independent_and_exactly_released() {
    static OPTIONAL: AtomicU64 = AtomicU64::new(0);
    static REQUIRED: AtomicU64 = AtomicU64::new(0);
    assert!(charge_bytes(&OPTIONAL, INITIAL_LIMIT, INITIAL_LIMIT));
    let optional = InitialCharge(INITIAL_LIMIT, &OPTIONAL);
    assert!(!charge_bytes(&OPTIONAL, 1, INITIAL_LIMIT));
    assert!(charge_bytes(&REQUIRED, INITIAL_LIMIT, INITIAL_LIMIT));
    let required = InitialCharge(INITIAL_LIMIT, &REQUIRED);
    assert!(!charge_bytes(&REQUIRED, 1, INITIAL_LIMIT));
    drop(required);
    assert_eq!(REQUIRED.load(Acquire), 0);
    assert_eq!(OPTIONAL.load(Acquire), INITIAL_LIMIT);
    drop(optional);
    assert_eq!(OPTIONAL.load(Acquire), 0);
}

fn restore_state(state: u32) -> Option<D3D12_RESOURCE_STATES> {
    // Only the states established by the qualified read-only SRV path.
    matches!(state, 0 | 0x40 | 0x80 | 0xc0)
        .then_some(D3D12_RESOURCE_STATES(state as i32))
}

fn required_upload_source<T>(reuse: impl FnOnce() -> Option<T>,
    allocate: impl FnOnce() -> Option<T>) -> Option<T> {
    reuse().or_else(allocate)
}

#[test]
fn cpu_b104_required_restore_reuses_committed_source_before_growth() {
    assert_eq!(required_upload_source(|| Some(7), || panic!("reuse needs no allocation")), Some(7));
    assert_eq!(required_upload_source(|| None, || Some(9)), Some(9));
    assert_eq!(required_upload_source(|| None, || None), None::<u32>);
}

#[test]
fn cpu_b183_tile_retry_preserves_exact_source_charge_and_growth_allowance() {
    static LEDGER: AtomicU64 = AtomicU64::new(0);
    let upload = 48 << 20;
    let tiles = 16 << 20;
    assert!(charge_bytes(&LEDGER, upload + tiles, INITIAL_LIMIT));
    let mut first = InitialCharge(upload + tiles, &LEDGER);
    let mut retained = Some(first.split(upload));
    // Tile allocation refusal rolls back the destination charge but
    // keeps the already allocated immutable-source capacity.
    drop(first);
    assert_eq!(LEDGER.load(Acquire), upload);
    let (source, retry_bytes) = restore_retry_charge(&mut retained, true,
        upload, tiles, INITIAL_LIMIT, |source| source.0).unwrap();
    assert!(retained.is_none());
    assert_eq!(retry_bytes, tiles);
    assert!(charge_bytes(&LEDGER, retry_bytes, INITIAL_LIMIT));
    let retry = InitialCharge(retry_bytes, &LEDGER);
    assert_eq!(LEDGER.load(Acquire), INITIAL_LIMIT);
    assert!(!charge_bytes(&LEDGER, 1, INITIAL_LIMIT));
    drop(retry);
    // A larger footprint must release the old allocation charge before
    // a fresh budgeted allocation; never pretend it has new capacity.
    let mut retained = source;
    let (reuse, bytes) = restore_retry_charge(&mut retained, true,
        upload + 512, tiles - 512, INITIAL_LIMIT, |source| source.0).unwrap();
    assert!(reuse.is_none() && retained.is_none());
    assert_eq!(bytes, INITIAL_LIMIT);
    assert_eq!(LEDGER.load(Acquire), 0);
    assert!(charge_bytes(&LEDGER, bytes, INITIAL_LIMIT));
    drop(InitialCharge(bytes, &LEDGER));
}

#[test]
fn cpu_b205_self_relief_retry_retains_larger_unissued_source_capacity() {
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};
    let layout = Layout::new(&Desc { dimension: Dimension::Tex2d,
        width: 512, height: 512, depth: 2, mips: 9, element_bytes: 16,
        block: 4, samples: 1, swizzle: Swizzle::SW_64KB_S }).unwrap();
    let all = super::mip_mask(layout.mips.len()).unwrap();
    let tail = layout.first_tail_mip as usize;
    assert!(tail > 1 && tail < 9);
    let packed = all & !((1u32 << tail) - 1);
    let first_union = packed | 1 | (1 << 1);
    let retry_union = first_union & !1;
    let mut footprints = Vec::new();
    let mut rows = Vec::new();
    let mut row_bytes = Vec::new();
    for shape in layout.mips.iter().cycle().take(18) {
        let row = shape.width as usize * 16;
        footprints.push(D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Width: shape.width, Height: shape.height, Depth: 1,
                RowPitch: row.next_multiple_of(256) as u32, ..Default::default()
            },
        });
        rows.push(shape.height);
        row_bytes.push(row as u64);
    }
    let first = super::PrivateMipUpload::new(9, 2, first_union, &footprints, &rows, &row_bytes).unwrap();
    let retry = super::PrivateMipUpload::new(9, 2, retry_union, &footprints, &rows, &row_bytes).unwrap();
    assert!(retry.bytes < first.bytes);
    static LEDGER: AtomicU64 = AtomicU64::new(0);
    let extra = 65536;
    let limit = first.bytes + extra;
    assert!(charge_bytes(&LEDGER, first.bytes, limit));
    let mut retained = Some(InitialCharge(first.bytes, &LEDGER));
    let (source, charge) = restore_retry_charge(&mut retained, true,
        retry.bytes, extra, limit, |source| source.0).unwrap();
    assert_eq!(source.as_ref().unwrap().0, first.bytes);
    assert_eq!(charge, extra);
    assert!(charge_bytes(&LEDGER, charge, limit));
    let tile_charge = InitialCharge(charge, &LEDGER);
    assert_eq!(LEDGER.load(Acquire), limit);

    // Fresh capture/detile uses only the new relative footprint, not
    // the previous contents or the unused suffix of the retained slice.
    let canonical = vec![0x42; layout.size as usize];
    let mut reused = vec![0xa5; first.bytes as usize];
    let mut fresh = vec![0; retry.bytes as usize];
    retry.detile(&layout, &canonical, &mut reused[..retry.bytes as usize]).unwrap();
    retry.detile(&layout, &canonical, &mut fresh).unwrap();
    assert_eq!(&reused[..retry.bytes as usize], fresh.as_slice());
    assert!(reused[retry.bytes as usize..].iter().all(|&b| b == 0xa5));
    drop(tile_charge);

    // If the full original allocation no longer fits the retry's
    // charge bound, drop it before admitting a smaller fresh source.
    let mut retained = source;
    let (source, charge) = restore_retry_charge(&mut retained, true,
        retry.bytes, extra + 1, limit, |source| source.0).unwrap();
    assert!(source.is_none() && retained.is_none());
    assert_eq!(charge, retry.bytes + extra + 1);
    assert_eq!(LEDGER.load(Acquire), 0);
    assert!(charge_bytes(&LEDGER, charge, limit));
    drop(InitialCharge(charge, &LEDGER));
    assert_eq!(LEDGER.load(Acquire), 0);
}

impl InPlaceRestore {
    pub(crate) fn matches_copy(&self, copy: &Arc<HostTexture>) -> bool {
        self.flight.as_ref().is_some_and(|flight| Arc::ptr_eq(&flight.copy, copy))
    }

    /// Caller acquired the permit under the exact Resource identity lock
    /// after excluding every previous native user. New sparse consumers
    /// must acquire a range pin; ordinary consumers use the other copy.
    pub(crate) fn start(resource: This, copy: Arc<HostTexture>,
        permit: crate::tiles::RestorePermit) -> Option<Self> {
        Self::start_inner(resource, copy, permit, &mut false, &mut false, &mut false, &mut None, None, None)
    }

    fn start_inner(resource: This, copy: Arc<HostTexture>,
        mut permit: crate::tiles::RestorePermit, uncertain: &mut bool,
        allocation_refused: &mut bool,
        charge_refused: &mut bool,
        retry_upload: &mut Option<UnissuedRestoreUpload>,
        recovery: Option<&crate::tiles::RecoveryCapacity>,
        settled: Option<&crate::host::SettledPrivateSubmission<'_>>) -> Option<Self> {
        let submission = permit.submission_refresh();
        let required = permit.required_restore();
        // Reclaim exact earlier COPY sources before either the charge
        // check or the staging allocator can refuse this new restore.
        collect_live_restore_sources();
        if required { collect_reserved_direct_sources(); }
        let alias_receipt = crate::resource::private_span_receipt(resource)?;
        if INITIAL_DISABLED.load(Acquire)
            || (!required && !crate::tiles::private_candidate_room())
            || (required && !crate::resource::single_native_refresh_owner(resource, &copy))
            || (submission && !required)
            || copy.ahead.load(Acquire) != DONE || copy.base != 0 || copy.pooled
            || copy.flags() & 7 != 0 || copy.host_written.load(Acquire)
            || !permit.belongs_to(copy.tiled.as_ref()?) { return None; }
        let state = restore_state(copy.state.load(Acquire))?;
        let host = crate::host::host_made()?;
        let staging = copy.sparse_source.as_ref()?;
        let all = copy.tiled.as_ref()?.every_level();
        if staging.serial != copy.serial || !staging.on_demand || staging.buffer.is_some()
            || !staging.initial_source_current(resource)
            || staging.read as u64 > INITIAL_LIMIT { return None; }
        let (source, proof, copied, plan, charge) =
            capture_restore_source(staging, &permit, all, |read, proof| {
            if recovery.is_some_and(|owner| !owner.still_admitted()) { return None; }
            let copied = permit.copy_mask_for(&proof)?;
            if copied == 0 {
                // Source-only change (e.g. a nonresident finer mip) or
                // redundant request. Preserve the completed native proof,
                // but independently revalidate the exact backing below.
                return Some((None, proof, 0, None, None));
            }
            let plan = staging.private_mip_upload(copied)?;
            let ledger = if required { &REQUIRED_RESTORE_BYTES } else { &INITIAL_BYTES };
            // An exact, never-issued allocation is already charged.
            // Drop an incompatible allocation before checking the new
            // charge; never refund the native growth-attempt allowance.
            let limit = restore_charge_limit(required);
            let (reused, bytes) = restore_retry_charge(retry_upload, required,
                plan.bytes, permit.extra_bytes(), limit, |source| source.bytes)?;
            if !charge_bytes(ledger, bytes, limit) {
                *charge_refused = true;
                return None;
            }
            let mut charge = InitialCharge(bytes, ledger);
            let upload = if let Some(upload) = reused {
                upload
            } else {
                let (piece, buffer, base, data) = if required {
                    required_upload_source(
                        || crate::pool::staging_reuse_only(host, plan.bytes)
                            .map(|(piece, buffer, base, data)| (Some(PrivateUploadReturn::Staging(piece)), buffer, base, data)),
                        || {
                            let upload = if let Some(proof) = settled {
                                proof.allocate_required_upload(host, plan.bytes)
                            } else {
                                let lane = recovery?;
                                crate::host::RequiredUploadBudget::new()
                                    .allocate(host, plan.bytes, || lane.still_admitted())
                            };
                            upload.map(|(buffer, data)| (None, buffer, 0, data))
                        },
                    )?
                } else {
                    private_upload_source(host, plan.bytes)?
                };
                UnissuedRestoreUpload::new(buffer, piece, charge.split(plan.bytes), plan.bytes, base, data)
            };
            // Exact resource-relative footprint bounds, before mapping
            // or executing either queue. The slice pointer is already
            // biased to base, whereas copy locations must be rebased.
            if upload.data == 0 || plan.bytes > upload.bytes
                || !plan.source_base_valid(upload.base, unsafe { upload.resource().GetDesc() }.Width) { return None; }
            let dest = unsafe { std::slice::from_raw_parts_mut(upload.data as *mut u8, usize::try_from(plan.bytes).ok()?) };
            // The fresh detile zeroes the entire compact plan before
            // writing its rows, including when retry geometry changes.
            read.detile(&plan, &staging.layout, dest)?;
            Some((Some(upload), proof, copied, Some(plan), Some(charge)))
        })?;
        if copied == 0 {
            // A selected capture matched the existing resident levels.
            // There is no metadata or native mutation to publish.
            // Only a fresh full capture may update the full digest.
            if let crate::tiles::RestoreSourceProof::Full { digest, levels } = proof
                && !copy.host_written.load(Acquire) && staging.initial_source_current(resource)
                && staging.capture_initial_policy(all, private_capture_growth(required), |_, digest| Some(digest)) == Some(digest)
                && staging.initial_source_current(resource)
                && crate::resource::private_span_current(resource, alias_receipt) {
                permit.finish_unchanged(digest, levels);
            }
            // No pending GPU operation. The following qualified read
            // can use the newly validated proof immediately.
            return None;
        }
        let (upload, plan, charge) = (source?, plan?, charge?);
        let source = upload.resource();
        let source_base = upload.base;
        struct Queue(Mutex<ID3D12CommandQueue>);
        unsafe impl Send for Queue {}
        unsafe impl Sync for Queue {}
        static QUEUE: OnceLock<Option<Queue>> = OnceLock::new();
        let queue = QUEUE.get_or_init(|| unsafe {
            host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default()
            }).ok().map(|queue| Queue(Mutex::new(queue)))
        }).as_ref()?.0.lock().unwrap_or_else(|e| e.into_inner());
        // All cross-queue objects are created before mapping or any
        // execution. A settled mandatory occurrence or an exclusive
        // quiescent restore permit may use this path. The existing private DIRECT path remains the fallback
        // if this preflight fails. The queue lock serializes issue of
        // each exact mapping/prepare/COPY/restore chain, not its execution.
        if !queue_on_device(&queue, &host.device, D3D12_COMMAND_LIST_TYPE_DIRECT)
            || !resource_on_device(&copy.texture, &host.device)
            || !resource_on_device(&source, &host.device) { return None; }
        let private_transfer = if IN_PLACE_COPY_QUEUE && private_copy_requested()
            && immutable_copy_source(&source, source_base, plan.bytes) {
            (|| {
                static COPY: OnceLock<Option<Queue>> = OnceLock::new();
                let copy_queue = COPY.get_or_init(|| unsafe {
                    host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default()
                    }).ok().map(|queue| Queue(Mutex::new(queue)))
                }).as_ref()?.0.lock().unwrap_or_else(|e| e.into_inner()).clone();
                let restore_queue = if BATCH_SUBMISSION_RESTORE {
                    static RESTORE: OnceLock<Option<Queue>> = OnceLock::new();
                    RESTORE.get_or_init(|| unsafe {
                        host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                            Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default()
                        }).ok().map(|queue| Queue(Mutex::new(queue)))
                    }).as_ref()?.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
                } else { queue.clone() };
                if !restore_queue_roles_valid(queue.as_raw() as usize, copy_queue.as_raw() as usize,
                    restore_queue.as_raw() as usize, BATCH_SUBMISSION_RESTORE)
                    || !queue_on_device(&copy_queue, &host.device, D3D12_COMMAND_LIST_TYPE_COPY)
                    || !queue_on_device(&restore_queue, &host.device, D3D12_COMMAND_LIST_TYPE_DIRECT) {
                    return None;
                }
                let prepare = ClosedTransferList::record(&host.device, D3D12_COMMAND_LIST_TYPE_DIRECT, |list| {
                    unsafe {
                        if permit.changes_mapping() {
                            list.ResourceBarrier(&[crate::host::aliasing_barrier(&copy)]);
                        }
                        if state != D3D12_RESOURCE_STATE_COMMON {
                            list.ResourceBarrier(&[crate::host::transition(&copy.texture,
                                state, D3D12_RESOURCE_STATE_COMMON)]);
                        }
                    }
                }).ok()?;
                let transfer = ClosedTransferList::record(&host.device, D3D12_COMMAND_LIST_TYPE_COPY, |list| {
                    // COPY queue promotion from COMMON and decay on
                    // completion. No shader-state barrier on COPY.
                    plan.record_at(list, &copy.texture, &source, source_base);
                }).ok()?;
                let restore = ClosedTransferList::record(&host.device, D3D12_COMMAND_LIST_TYPE_DIRECT, |list| {
                    if state != D3D12_RESOURCE_STATE_COMMON {
                        unsafe { list.ResourceBarrier(&[crate::host::transition(&copy.texture,
                            D3D12_RESOURCE_STATE_COMMON, state)]) };
                    }
                }).ok()?;
                let prepared = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()? };
                let copied = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()? };
                Some((transfer, RestoreCopyHandoff { queue: copy_queue, restore_queue, prepare, restore, prepared, copied }))
            })()
        } else { None };
        // Restore the same tracked state before signalling. No other
        // command list may acquire a sparse pin until completion.
        let (command, handoff) = if let Some((command, handoff)) = private_transfer {
            (command, Some(handoff))
        } else {
            (ClosedTransferList::record(&host.device, D3D12_COMMAND_LIST_TYPE_DIRECT, |list| {
            unsafe {
                if permit.changes_mapping() {
                    list.ResourceBarrier(&[crate::host::aliasing_barrier(&copy)]);
                }
                list.ResourceBarrier(&[crate::host::transition(&copy.texture,
                    state, D3D12_RESOURCE_STATE_COPY_DEST)]);
            }
            plan.record_at(list, &copy.texture, &source, source_base);
            unsafe { list.ResourceBarrier(&[crate::host::transition(&copy.texture,
                D3D12_RESOURCE_STATE_COPY_DEST, state)]) };
            }).ok()?, None)
        };
        let final_fence: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()? };
        if handoff.as_ref().is_some_and(|handoff| !restore_fences_distinct(
            handoff.prepared.as_raw() as usize, handoff.copied.as_raw() as usize,
            final_fence.as_raw() as usize)) {
            return None;
        }
        let failed_direct = if handoff.is_none() {
            FailedDirectDrain::create(&host.device, &final_fence)
        } else { None };
        let failed_handoff = match &handoff {
            Some(handoff) => Some(FailedHandoffDrain::create(&host.device,
                &[&handoff.prepared, &handoff.copied, &final_fence])?),
            None => None,
        };
        let receipt = Arc::new(RestoreQueueReceipt {
            device: host.device.clone(), mapping_queue: queue.clone(), command, handoff,
            destination: copy.texture.clone(), before: permit.before(), coverage: permit.coverage(), copied,
            failed_direct, failed_handoff, final_fence, copy_signalled: AtomicBool::new(false), phase: RestoreIssuePhase::new(),
            observation: Mutex::default(),
        });
        let quarantine = QuarantineSlot::reserve(&RESTORE_QUARANTINE)?;
        if INITIAL_DISABLED.load(Acquire)
            || (!required && !crate::tiles::private_candidate_room())
            || (required && !crate::resource::single_native_refresh_owner(resource, &copy))
            || copy.host_written.load(Acquire) || !staging.initial_source_current(resource)
            || !crate::resource::private_span_current(resource, alias_receipt)
            || copy.state.load(Acquire) != state.0 as u32 {
            return None;
        }
        use crate::tiles::RequiredMapping;
        match permit.map(&receipt, &proof, allocation_refused, recovery) {
            RequiredMapping::Ready { mapped, changed }
                if mapped == permit.coverage() && changed == permit.changes_mapping() => {}
            RequiredMapping::Refused => {
                // Tile reservation refused before copy issue. The closed
                // lists and permit die on return; only the exclusive
                // staging allocation may be carried to the fresh retry.
                if submission && required && *allocation_refused {
                    *retry_upload = Some(upload);
                }
                return None;
            }
            _ => {
                INITIAL_DISABLED.store(true, Release);
                *uncertain = true;
                return None;
            }
        }
        let source = Arc::new(PrivateUploadOwner { receipt: PrivateUploadReceipt::Restore(receipt.clone()),
            source: Mutex::new(Some(upload.take_for_issue())) });
        LIVE_PRIVATE_UPLOADS.lock().unwrap_or_else(|e| e.into_inner()).register(&source);
        let flight = RestoreFlight { copy, permit, plan, proof: Some(proof), copied, resource: resource as usize,
            _charge: charge, source, quarantine: Some(quarantine),
            receipt, restored_state: state.0 as u32, began: std::time::Instant::now() };
        if !flight.receipt.issue(&queue) {
            INITIAL_DISABLED.store(true, Release);
            // A partial cross-queue chain cannot be retried or exposed.
            // Quarantine owns the source, destination, permit and queues.
            flight.permit.quarantine_transfer(true);
        }
        Some(Self { flight: Some(flight) })
    }

    /// Refresh or expand a private read on the same native allocation.
    /// A settled, serialized submission is the only caller allowed to
    /// keep its recorded range pins. All prior mapped groups survive.
    pub(crate) fn refresh_submission(resource: This, copy: Arc<HostTexture>,
        requested: u32, proof: &crate::host::SettledPrivateSubmission<'_>) -> SubmissionRefresh {
        match Self::begin_submission(resource, copy, requested, proof) {
            Ok(attempt) => attempt.finish_first().recover(false),
            Err(result) => result,
        }
    }

    pub(crate) fn begin_submission<'p, 's>(resource: This, copy: Arc<HostTexture>,
        requested: u32, proof: &'p crate::host::SettledPrivateSubmission<'s>) -> Result<SubmissionRestore<'p, 's>, SubmissionRefresh> {
        use SubmissionRefresh::*;
        let identity = crate::resource::pin_texture_identity_live(resource).ok_or(Refused)?;
        let Some(tiled) = copy.tiled.as_ref() else { return Err(Refused); };
        // A null pending descriptor may have been recorded while this
        // same native owner was being restored by a private worker. Join
        // its exact permit before attempting another mutation. No other
        // texture, resource identity lock or GPU queue lock is involved.
        let began = std::time::Instant::now();
        while tiled.restore_in_progress() {
            if tiled.restore_uncertain() || began.elapsed().as_secs() >= 2 {
                return Err(Uncertain);
            }
            if let Some(background) = tiled.background_restore() {
                match background.land(resource, &copy, true) {
                    BackgroundJoin::Complete(_) => continue,
                    BackgroundJoin::Uncertain => return Err(Uncertain),
                    BackgroundJoin::Pending => {}
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        if tiled.restore_uncertain() { return Err(Uncertain); }
        if !crate::resource::single_native_refresh_owner(resource, &copy) { return Err(Refused); }
        // The earlier flight may already have supplied the complete
        // demanded range. Revalidate the actual source and exact demand
        // before allocating/capturing another full-chain upload.
        if tiled.submission_demand_held(requested)
            && crate::resource::single_native_source_current(resource, &copy, requested) {
            return Ok(SubmissionRestore { proof, identity, resource, copy, requested, bytes: 0,
                attempt: RequiredRestoreAttempt { flight: None, uncertain: false,
                    allocation_refused: false, charge_refused: false, retry_upload: None } });
        }
        let Some(permit) = tiled.begin_submission_refresh(requested, proof) else { return Err(Refused); };
        let bytes = permit.extra_bytes();
        let attempt = Self::begin_required_inner(resource, &copy, permit, None, Some(proof), None);
        if attempt.uncertain() || tiled.restore_uncertain() { return Err(Uncertain); }
        Ok(SubmissionRestore { proof, identity, resource, copy, requested, bytes, attempt })
    }

    fn recover_submission(resource: This, copy: Arc<HostTexture>, requested: u32, bytes: u64,
        proof: &crate::host::SettledPrivateSubmission<'_>, retry_upload: Option<UnissuedRestoreUpload>) -> SubmissionRefresh {
        use SubmissionRefresh::*;
        let Some(tiled) = copy.tiled.as_ref() else { return Refused; };
        // The failed reservation rolled back every unsent tile, and the
        // target permit/transfer/queue lock have all been dropped. Only
        // the settled occurrence may retire other exact recoverable owners.
        // Never repeat a mutation with uncertain completion.
        // Hold the optional allocation lane before issuing any unmaps.
        // Returned runs and empty heaps remain available to the retry;
        // mandatory legacy writers and all actual budget checks survive.
        let Some(recovery) = crate::tiles::RecoveryCapacity::begin(proof) else { return Refused; };
        match crate::resource::relieve_required_pressure(resource, &copy, requested, bytes, proof) {
            crate::tiles::RequiredPressureRelief::Refused => Refused,
            crate::tiles::RequiredPressureRelief::Uncertain => Uncertain,
            crate::tiles::RequiredPressureRelief::Reclaimed => {
                if !crate::resource::single_native_refresh_owner(resource, &copy) { return Refused; }
                if tiled.restore_uncertain() { return Uncertain; }
                let Some(permit) = tiled.begin_submission_refresh(requested, proof) else { return Refused; };
                // A fresh source capture and real allocation, not a
                // promise that another allocation left bytes free.
                Self::restore_required_inner(resource, copy, requested, permit, Some(recovery), Some(proof), retry_upload).0
            }
        }
    }

    /// The caller holds either an exclusive quiescent permit or the
    /// settled occurrence's permit. No resource lock may span the wait.
    pub(crate) fn restore_required(resource: This, copy: Arc<HostTexture>,
        requested: u32, permit: crate::tiles::RestorePermit) -> SubmissionRefresh {
        Self::restore_required_inner(resource, copy, requested, permit, None, None, None).0
    }

    fn restore_required_inner(resource: This, copy: Arc<HostTexture>,
        requested: u32, permit: crate::tiles::RestorePermit,
        recovery: Option<crate::tiles::RecoveryCapacity>,
        settled: Option<&crate::host::SettledPrivateSubmission<'_>>,
        retry_upload: Option<UnissuedRestoreUpload>) -> (SubmissionRefresh, bool) {
        if !permit.required_restore() { return (SubmissionRefresh::Refused, false); }
        let (result, allocation_refused, _) = Self::begin_required_inner(resource, &copy, permit, recovery, settled, retry_upload)
            .finish(resource, &copy, requested);
        (result, allocation_refused)
    }

    fn begin_required_inner(resource: This, copy: &Arc<HostTexture>, permit: crate::tiles::RestorePermit,
        recovery: Option<crate::tiles::RecoveryCapacity>,
        settled: Option<&crate::host::SettledPrivateSubmission<'_>>,
        retry_upload: Option<UnissuedRestoreUpload>) -> RequiredRestoreAttempt {
        let mut attempt = RequiredRestoreAttempt { flight: None, uncertain: false,
            allocation_refused: false, charge_refused: false, retry_upload };
        if !permit.required_restore() { return attempt; }
        // Acquire the same lane on the first settled attempt, not only
        // after allocation failure. This preserves reusable empty heaps
        // during collection and prevents new speculative admission
        // during capture, staging and exact tile reservation. Release
        // before waiting for the private queue to finish.
        let recovery = match (recovery, settled) {
            (Some(lane), _) => Some(lane),
            (None, Some(proof)) => {
                let Some(lane) = crate::tiles::RecoveryCapacity::begin(proof) else { return attempt; };
                Some(lane)
            }
            (None, None) => {
                let Some(lane) = crate::tiles::RecoveryCapacity::begin_quiescent(&permit) else { return attempt; };
                Some(lane)
            },
        };
        // Collect completed retirements before the new transaction; no
        // resource, tile or queue lock is held by this caller.
        crate::tiles::reclaim_required_retirements(crate::tiles::retirement_credit(),
            std::time::Duration::ZERO);
        attempt.flight = Self::start_inner(resource, copy.clone(), permit, &mut attempt.uncertain,
            &mut attempt.allocation_refused, &mut attempt.charge_refused, &mut attempt.retry_upload, recovery.as_ref(), settled);
        // The retry has either acquired exact leases or refused. Do not
        // block optional allocation during the potentially long copy wait.
        drop(recovery);
        attempt
    }

    pub(crate) fn status(&self) -> InitialStatus {
        let Some(flight) = &self.flight else { return InitialStatus::Failed; };
        flight.source.poll();
        initial_status(flight.receipt.signalled(), flight.completion_seen(),
            flight.began.elapsed().as_secs() >= 2)
    }

    pub(crate) fn expired(&self) -> bool {
        self.flight.as_ref().is_none_or(|flight| flight.began.elapsed().as_secs() >= 2)
    }

    /// Record physical contents from the completed immutable transfer.
    /// This alone never authorizes a source-current descriptor.
    fn land_native(mut self, resource: This) -> Option<u32> {
        let flight = self.flight.take()?;
        let exact = resource as usize == flight.resource;
        flight.retire().filter(|_| exact)
    }

    pub(crate) fn finish(mut self, resource: This) -> Option<u32> {
        if self.status() != InitialStatus::Complete { return None; }
        let flight = self.flight.as_ref()?;
        let alias_receipt = (resource as usize == flight.resource)
            .then(|| crate::resource::private_span_receipt(resource)).flatten();
        let current = resource as usize == flight.resource
            && alias_receipt.is_some()
            && flight.copy.sparse_source.as_ref().is_some_and(|staging| {
                flight.copy.tiled.as_ref().is_some_and(|tiled| {
                    staging.serial == flight.copy.serial && staging.on_demand
                        && staging.buffer.is_none() && staging.read as u64 <= INITIAL_LIMIT
                        && staging.initial_source_current(resource)
                        && flight.proof.as_ref().is_some_and(|proof| restore_source_matches(
                            flight.permit.coverage(), tiled.every_level(), proof.full_digest(), proof.levels(),
                            |requested| capture_private_range(staging, requested),
                            || staging.capture_initial(tiled.every_level(), |_, digest| Some(digest))))
                        && staging.initial_source_current(resource)
                        && alias_receipt.is_some_and(|receipt| crate::resource::private_span_current(resource, receipt))
                })
            });
        // Record what the completed GPU operation actually copied even
        // if the source changed in flight. No caller can sample it solely
        // from this proof: current source and range checks are mandatory.
        self.flight.take()?.retire().filter(|_| current)
    }
}

impl Drop for InPlaceRestore {
    fn drop(&mut self) {
        if let Some(flight) = self.flight.take() {
            let _ = flight.retire();
        }
    }
}

#[test]
fn cpu_b83_restore_rejects_unproved_native_states() {
    for state in [0, 0x40, 0x80, 0xc0] {
        assert_eq!(restore_state(state).unwrap().0, state as i32);
    }
    for state in [4, 8, 0x400, 0x800, 0xc4, u32::MAX] {
        assert!(restore_state(state).is_none());
    }
}

#[test]
fn cpu_sparse_initial_publication_requires_completed_exact_current_source() {
    use InitialStatus::*;
    assert_eq!(initial_status(true, 0, false), Pending);
    assert_eq!(initial_status(true, 1, false), Complete);
    assert_eq!(initial_status(true, u64::MAX, false), Failed);
    assert_eq!(initial_status(false, 1, false), Failed);
    assert_eq!(initial_status(true, 0, true), Failed);
    let a = super::digest(b"initial authored bytes");
    let b = super::digest(b"changed authored bytes");
    assert!(initial_source_eligible(a, Some(a), true, false));
    assert!(!initial_source_eligible(a, Some(b), true, false));
    assert!(!initial_source_eligible(a, None, true, false));
    assert!(!initial_source_eligible(a, Some(a), false, false));
    assert!(!initial_source_eligible(a, Some(a), true, true));
}

#[test]
fn cpu_b82_private_copy_never_sends_after_a_failed_predecessor() {
    use PrivateCopyStep::*;
    let steps = [Alias, SignalMapping, WaitMapping, Copy, SignalComplete];
    for failed in 0..steps.len() {
        let mut seen = Vec::new();
        let result = send_private_copy(|step| {
            seen.push(step);
            if step == steps[failed] { Err(step) } else { Ok(()) }
        });
        assert_eq!(result, Err((steps[failed], steps[failed])));
        assert_eq!(seen, steps[..=failed]);
    }
    let mut seen = Vec::new();
    assert_eq!(send_private_copy(|step| { seen.push(step); Ok::<(), ()>(()) }), Ok(()));
    assert_eq!(seen, steps);
}

#[test]
fn cpu_b74_restore21_publication_checks_exact_origin_and_both_source_digests() {
    let a = super::digest(b"authored canonical source");
    let b = super::digest(b"authored raw source");
    let c = super::digest(b"changed source");
    let old = ReplacementOrigin { serial: 11, native: 19, digest: a };
    let expected = (a, Some(b));
    let qualifies = |current, resource, actual, same| replacement_publication_eligible(
        Some(old), current, 7, resource, expected, actual, same);
    assert!(qualifies(Some(old), 7, Some(expected), true));
    assert!(!qualifies(None, 7, Some(expected), true));
    assert!(!qualifies(Some(ReplacementOrigin { serial: 12, ..old }), 7, Some(expected), true));
    assert!(!qualifies(Some(ReplacementOrigin { native: 20, ..old }), 7, Some(expected), true));
    assert!(!qualifies(Some(ReplacementOrigin { digest: c, ..old }), 7, Some(expected), true));
    assert!(!qualifies(Some(old), 8, Some(expected), true));
    assert!(!qualifies(Some(old), 7, None, true));
    assert!(!qualifies(Some(old), 7, Some((c, Some(b))), true));
    assert!(!qualifies(Some(old), 7, Some((a, Some(c))), true));
    assert!(!qualifies(Some(old), 7, Some((a, None)), true));
    assert!(!qualifies(Some(old), 7, Some(expected), false));
    assert!(replacement_publication_eligible(Some(old), Some(old), 7, 7,
        (a, None), Some((a, None)), true));
    // New complete bytes are allowed only with the exact old lineage
    // and a fresh match against the replacement's captured source.
    assert!(replacement_publication_eligible(Some(old), Some(old), 7, 7,
        (c, Some(b)), Some((c, Some(b))), true));
    assert!(!replacement_publication_eligible(Some(old), Some(old), 7, 7,
        (c, Some(b)), Some((a, Some(b))), true));
    assert_eq!(initial_status(true, 0, true), InitialStatus::Failed);
    assert_eq!(initial_status(false, 1, false), InitialStatus::Failed);
    assert_eq!(initial_status(true, u64::MAX, false), InitialStatus::Failed);
}

#[test]
fn cpu_b74_restore21_native_geometry_preserves_all_subresources() {
    let old = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 512, Height: 256, DepthOrArraySize: 2, MipLevels: 8,
        Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default() };
    assert!(replacement_shape(&old, &D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN, ..old }));
    assert!(!replacement_shape(&old, &D3D12_RESOURCE_DESC { MipLevels: 7, ..old }));
    assert!(!replacement_shape(&old, &D3D12_RESOURCE_DESC { DepthOrArraySize: 1, ..old }));
    assert!(!replacement_shape(&old, &D3D12_RESOURCE_DESC { Width: 256, ..old }));
    assert!(!replacement_shape(&old, &D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, ..old }));
}

/// Both lists are prepared before this occurrence is removed from its
/// ordinary prelude. The recording retains this owner through ordinary
/// retirement, but the shared source slot has an independent COPY receipt.
pub(crate) struct ReservedTransfer {
    device: ID3D12Device,
    direct: ID3D12CommandQueue,
    copy: ID3D12CommandQueue,
    mapping_fence: ID3D12Fence,
    copy_fence: ID3D12Fence,
    alias: ClosedTransferList,
    transfer: ClosedTransferList,
    phase: RestoreIssuePhase,
    observation: Arc<Mutex<AcceptedPrivateFences>>,
    // Preallocated native-owner predecessor ledger slot. It is consumed
    // exactly once when the ordinary submission publishes this transfer.
    completion_claim: crate::tiles::ReservedCopyClaim,
    // Hold the exact occurrence, destination and guest identity. Only
    // the one-shot source slot may be cleared before ordinary completion.
    _upload: super::PreludeUpload,
}

/// Fence-only proof retained by the physical tile owner. In particular,
/// this must not retain the transfer, upload, or native destination:
/// those already own the tile owner through the native resource.
pub(crate) struct ReservedCopyCompletion {
    device: ID3D12Device,
    mapped: ID3D12Fence,
    copied: ID3D12Fence,
    ordinary_after: u64,
    observation: Arc<Mutex<AcceptedPrivateFences>>,
}

// SAFETY: private D3D12 fence interfaces are free-threaded.
unsafe impl Send for ReservedCopyCompletion {}
unsafe impl Sync for ReservedCopyCompletion {}

impl ReservedCopyCompletion {
    pub(crate) fn observation(&self) -> (u64, u64) {
        (self.ordinary_after, observe_private_fences(&self.observation, &self.device,
            [Some(&self.mapped), None, Some(&self.copied)])
            .map_or(u64::MAX, |seen| u64::from(seen == 5)))
    }
}

static LIVE_RESERVED_COPIES: Mutex<LiveRestoreSources<ReservedTransfer>> =
    Mutex::new(LiveRestoreSources::new());

/// An accepted ordinary DIRECT prelude reads the immutable source only
/// once. Its exact host queue signal covers that read, independently of
/// the lifetime of the replayable main recording and destination.
enum DirectSource {
    Reserved(Weak<Mutex<Option<crate::host::FrozenCopySource>>>),
    StrictPooled(Weak<Mutex<Option<super::StrictPooledSource>>>),
}

impl DirectSource {
    fn expired(&self) -> bool {
        match self {
            Self::Reserved(source) => source.strong_count() == 0,
            Self::StrictPooled(source) => source.strong_count() == 0,
        }
    }
}

struct ReservedDirectReceipt {
    source: DirectSource,
    device: ID3D12Device,
    fence: ID3D12Fence,
    after: u64,
    seen: AtomicU64,
}

// Unlike private one-shot fences, the ordinary fence may advance beyond
// the accepted value. A removed device or observed regression poisons
// this receipt: keep the payload under its original list owner.
fn poll_direct_source<T>(source: &Mutex<Option<T>>, after: u64,
    seen: &AtomicU64, sample: impl FnOnce() -> (u64, bool), release: impl FnOnce(T)) -> bool {
    let Ok(mut slot) = source.try_lock() else { return false; };
    if slot.is_none() { return true; }
    let last = seen.load(Relaxed);
    if last == u64::MAX { return true; }
    let (now, healthy) = sample();
    if !healthy || now == u64::MAX || now < last || after == 0 || after == u64::MAX {
        seen.store(u64::MAX, Relaxed);
        return true;
    }
    seen.store(now, Relaxed);
    if now < after { return false; }
    let landed = slot.take();
    drop(slot);
    if let Some(landed) = landed { release(landed); }
    true
}

impl ReservedDirectReceipt {
    fn poll(&self) -> bool {
        // Both the native observation and the one-way extraction are
        // serialized by the exact source slot, not the registry lock.
        let sample = || unsafe {
            let now = self.fence.GetCompletedValue();
            (now, self.device.GetDeviceRemovedReason().is_ok())
        };
        match &self.source {
            DirectSource::Reserved(source) => source.upgrade().is_none_or(|source|
                poll_direct_source(&source, self.after, &self.seen, sample, drop)),
            DirectSource::StrictPooled(source) => source.upgrade().is_none_or(|source|
                poll_direct_source(&source, self.after, &self.seen, sample,
                    super::StrictPooledSource::release_completed)),
        }
    }
}

// Receipts retain only fence/device interfaces and a weak source slot.
// Saturation leaves the original list pin intact, never an unsafe reuse.
static LIVE_RESERVED_DIRECT: Mutex<[Option<Arc<ReservedDirectReceipt>>; LIVE_RESTORE_SOURCES]> =
    Mutex::new([const { None }; LIVE_RESTORE_SOURCES]);

pub(super) fn register_reserved_direct_source(source: &Arc<Mutex<Option<crate::host::FrozenCopySource>>>,
    fence: &ID3D12Fence, after: u64) {
    register_direct_source(DirectSource::Reserved(Arc::downgrade(source)), fence, after);
}

pub(super) fn register_strict_direct_source(source: &Arc<Mutex<Option<super::StrictPooledSource>>>,
    fence: &ID3D12Fence, after: u64) {
    register_direct_source(DirectSource::StrictPooled(Arc::downgrade(source)), fence, after);
}

fn register_direct_source(source: DirectSource, fence: &ID3D12Fence, after: u64) {
    let Some(host) = crate::host::host_made() else { return; };
    if after == 0 || after == u64::MAX || !host.owns_submission_fence(fence) { return; }
    let receipt = Arc::new(ReservedDirectReceipt { source,
        device: host.device.clone(), fence: fence.clone(), after, seen: AtomicU64::new(0) });
    if receipt.poll() { return; }
    let mut entries = LIVE_RESERVED_DIRECT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = entries.iter_mut().find(|entry|
        entry.as_ref().is_none_or(|old| old.source.expired())) {
        *entry = Some(receipt);
    }
}

pub(crate) fn collect_reserved_direct_sources() {
    let snapshot = LIVE_RESERVED_DIRECT.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for (index, receipt) in snapshot.into_iter().enumerate() {
        let Some(receipt) = receipt else { continue; };
        if receipt.poll() {
            let mut entries = LIVE_RESERVED_DIRECT.lock().unwrap_or_else(|e| e.into_inner());
            // A concurrent registration may have reused an expired
            // slot. Remove only the exact receipt we just observed.
            if entries[index].as_ref().is_some_and(|entry| Arc::ptr_eq(entry, &receipt)) {
                entries[index] = None;
            }
        }
    }
}

pub(crate) fn collect_reserved_copy_sources() {
    // Also used before another ordinary reserved upload allocation.
    collect_reserved_direct_sources();
    if !RESERVED_COPY_QUEUE { return; }
    let snapshot = LIVE_RESERVED_COPIES.lock().unwrap_or_else(|e| e.into_inner()).snapshot();
    for weak in snapshot.into_iter().flatten() {
        if let Some(transfer) = weak.upgrade() { transfer.poll_source(); }
    }
}

#[test]
fn cpu_b203_reserved_direct_source_needs_healthy_monotonic_accepted_fence() {
    let slot = Mutex::new(Some(7u64));
    let seen = AtomicU64::new(0);
    let poll = |now, healthy| poll_direct_source(&slot, 5, &seen, || (now, healthy), drop);
    assert!(!poll(4, true));
    assert_eq!(*slot.lock().unwrap(), Some(7));
    let guard = slot.lock().unwrap();
    assert!(!poll_direct_source(&slot, 5, &seen, || panic!("busy slot"), drop));
    drop(guard);
    assert!(poll(6, true));
    assert_eq!(*slot.lock().unwrap(), None);
    assert!(poll_direct_source(&slot, 5, &seen, || panic!("already retired"), drop));

    for (after, first, second, healthy) in [
        (5, 4, 3, true), (5, 4, 5, false), (5, 4, u64::MAX, true),
        (0, 0, 0, true), (u64::MAX, 0, 0, true),
    ] {
        let slot = Mutex::new(Some(9u64));
        let seen = AtomicU64::new(first);
        assert!(poll_direct_source(&slot, after, &seen, || (second, healthy), drop));
        assert_eq!(*slot.lock().unwrap(), Some(9));
        assert!(poll_direct_source(&slot, after, &seen, || panic!("poisoned receipt"), drop));
        assert_eq!(*slot.lock().unwrap(), Some(9));
    }
}

#[test]
fn cpu_b204_strict_direct_retirement_releases_exact_payload_once() {
    let slot = Arc::new(Mutex::new(Some(17u64)));
    let list_pin = slot.clone();
    let seen = AtomicU64::new(0);
    let released = std::cell::Cell::new(0);
    let release = |payload| {
        // The exact source lock must be free before returning to a pool.
        assert!(slot.try_lock().unwrap().is_none());
        assert_eq!(payload, 17);
        released.set(released.get() + 1);
    };
    assert!(!poll_direct_source(&slot, 8, &seen, || (7, true), release));
    assert_eq!(released.get(), 0);
    assert_eq!(*list_pin.lock().unwrap(), Some(17));
    assert!(poll_direct_source(&slot, 8, &seen, || (8, true), release));
    assert!(poll_direct_source(&slot, 8, &seen, || panic!("already consumed"), release));
    assert_eq!(released.get(), 1);
    assert!(list_pin.lock().unwrap().is_none());

    let uncertain = Mutex::new(Some(23u64));
    let seen = AtomicU64::new(0);
    assert!(poll_direct_source(&uncertain, 9, &seen, || (9, false),
        |_| panic!("unhealthy receipt must not return a pooled piece")));
    assert_eq!(*uncertain.lock().unwrap(), Some(23));
}

pub(crate) fn take_reserved_copy_source<T>(slot: &Mutex<Option<T>>, signalled: bool,
    fences: impl FnOnce() -> (u64, u64)) -> Option<T> {
    if !signalled { return None; }
    take_landed_restore_source(slot, || {
        let (mapped, copied) = fences();
        initial_copy_completion(mapped, copied) == 1
    })
}

#[test]
fn cpu_b179_reserved_copy_cannot_issue_before_exact_mapping_or_reissue() {
    let phase = RestoreIssuePhase::new();
    let mut issued = Vec::new();
    assert!(!phase.issue(|| panic!("unmapped occurrence")));
    assert!(phase.begin_mapping());
    assert!(!phase.begin_mapping());
    assert!(!phase.issue(|| panic!("mapping not completed")));
    assert!(!reserved_send_ready(17, 18, 3, 3));
    assert!(!reserved_send_ready(17, 17, 1, 3));
    assert!(reserved_send_ready(17, 17, 3, 3));
    assert!(phase.mapped());
    assert!(phase.issue(|| send_reserved(true, |op| {
        issued.push(op);
        Ok::<(), ()>(())
    }).is_ok()));
    assert_eq!(issued, [ReservedSend::Alias, ReservedSend::SignalMapping,
        ReservedSend::WaitMapping, ReservedSend::Copy, ReservedSend::SignalCopy,
        ReservedSend::WaitCopy]);
    assert!(phase.signalled());
    assert!(!phase.mapped());
    assert!(!phase.issue(|| panic!("second issue")));
}

// SAFETY: the closed D3D12 lists and fences are free-threaded, never reset,
// and this occurrence is only sent by the serialized host submission.
unsafe impl Send for ReservedTransfer {}
unsafe impl Sync for ReservedTransfer {}

impl ReservedTransfer {
    pub(crate) fn prepare(host: &crate::host::Host, upload: &super::PreludeUpload) -> Option<Self> {
        if !RESERVED_COPY_QUEUE { return None; }
        struct Queue(ID3D12CommandQueue);
        // SAFETY: queue methods are free-threaded.
        unsafe impl Send for Queue {}
        unsafe impl Sync for Queue {}
        static QUEUE: OnceLock<Option<Queue>> = OnceLock::new();
        // SAFETY: ordinary host device, same device as the native destination.
        let copy = QUEUE.get_or_init(|| unsafe {
            host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default()
            }).ok().map(Queue)
        }).as_ref()?.0.clone();
        let direct = host.queue().clone();
        let owner = upload.reserved_source.as_ref()?;
        let guard = owner.lock().ok()?;
        let source = guard.as_ref()?;
        let all = upload.copy.tiled.as_ref()?.every_level();
        if direct.as_raw() == copy.as_raw()
            || !queue_on_device(&direct, &host.device, D3D12_COMMAND_LIST_TYPE_DIRECT)
            || !queue_on_device(&copy, &host.device, D3D12_COMMAND_LIST_TYPE_COPY)
            || !resource_on_device(&upload.copy.texture, &host.device)
            || !resource_on_device(&source.buffer, &host.device)
            || !immutable_copy_source(&source.buffer, source.base, upload.staging.bytes)
            || !source.matches(upload.staging.bytes)
            || upload.reserved_coverage?.mapping(upload.copy.serial, all) != Some(all)
            || !upload.reserved_mapped.as_ref().is_some_and(|mapped| mapped.load(Acquire) == 0) {
            return None;
        }
        let alias = ClosedTransferList::record(&host.device, D3D12_COMMAND_LIST_TYPE_DIRECT, |list| {
            // SAFETY: the mapping is ordered before this alias barrier at send.
            unsafe { list.ResourceBarrier(&[crate::host::aliasing_barrier(&upload.copy)]) };
        }).ok()?;
        let transfer = ClosedTransferList::record(&host.device, D3D12_COMMAND_LIST_TYPE_COPY, |list| {
            // COMMON implicitly promotes to COPY_DEST and decays after
            // completion of a COPY queue execution. No shader state is
            // legal on this queue; the direct prelude does those transitions.
            upload.staging.record_full(list, &upload.copy.texture, &source.buffer, source.base);
        }).ok()?;
        drop(guard);
        // SAFETY: new, private fences, each signalled exactly once.
        let (mapping_fence, copy_fence): (ID3D12Fence, ID3D12Fence) = unsafe {
            (host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?,
             host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?)
        };
        if mapping_fence.as_raw() == copy_fence.as_raw() { return None; }
        let completion_claim = upload.copy.tiled.as_ref()?.reserve_copy_completion()?;
        // The submitting PreludeUpload owns the RefreshPermit until the
        // ordinary signal; the fenced snapshot prevents new publication
        // before that signal completes. The list's long-lived retention
        // must not indefinitely block later descriptor pins.
        let mut retained = upload.clone();
        retained.reserved_refresh = None;
        retained.reserved_mapping = None;
        Some(Self { device: host.device.clone(), direct, copy, mapping_fence, copy_fence,
            alias, transfer, phase: RestoreIssuePhase::new(), observation: Arc::new(Mutex::default()),
            completion_claim, _upload: retained })
    }

    pub(crate) fn submitted(&self) -> bool {
        self.phase.signalled()
    }

    pub(super) fn publication(&self, upload: &super::PreludeUpload,
        fence: &ID3D12Fence, after: u64) -> Option<(&crate::tiles::ReservedCopyClaim, ReservedCopyCompletion)> {
        if !self.submitted() || !self.matches_upload(upload)
            || !upload.copy.tiled.as_ref().is_some_and(|tiled| self.completion_claim.matches(tiled))
            || after == 0 || after == u64::MAX
            || !crate::host::host_made().is_some_and(|host|
                host.owns_submission_fence(fence) && host.queue().as_raw() == self.direct.as_raw())
            || fence.as_raw() == self.mapping_fence.as_raw()
            || fence.as_raw() == self.copy_fence.as_raw() {
            return None;
        }
        Some((&self.completion_claim, ReservedCopyCompletion { device: self.device.clone(),
            mapped: self.mapping_fence.clone(), copied: self.copy_fence.clone(),
            ordinary_after: after, observation: self.observation.clone() }))
    }

    pub(super) fn register_source(self: &Arc<Self>) {
        LIVE_RESERVED_COPIES.lock().unwrap_or_else(|e| e.into_inner()).register(self);
    }

    pub(super) fn poll_source(&self) {
        let Some(source) = &self._upload.reserved_source else { return; };
        // The receipt is private to this one immutable COPY occurrence.
        // The consumer wait and ordinary fence retain destination/list
        // ownership, but do not read any of these upload bytes.
        if !self.phase.signalled() { return; }
        drop(take_landed_restore_source(source, ||
            observe_private_fences(&self.observation, &self.device,
                [Some(&self.mapping_fence), None, Some(&self.copy_fence)]) == Some(5)));
    }

    pub(super) fn matches_upload(&self, upload: &super::PreludeUpload) -> bool {
        let retained = &self._upload;
        let (Some(mapped), Some(expected_mapped), Some(source), Some(expected_source)) =
            (&upload.reserved_mapped, &retained.reserved_mapped,
            &upload.reserved_source, &retained.reserved_source) else { return false; };
        // The source slot is immutable except for one-way retirement;
        // identity remains checkable after the physical source is gone.
        Arc::ptr_eq(mapped, expected_mapped) && Arc::ptr_eq(source, expected_source)
            && Arc::ptr_eq(&upload.copy, &retained.copy)
            && Arc::ptr_eq(&upload.staging, &retained.staging)
            && upload.reserved_coverage == retained.reserved_coverage
    }

    pub(super) fn begin_mapping(&self, actual: &ID3D12CommandQueue, upload: &super::PreludeUpload) -> bool {
        self.direct.as_raw() == actual.as_raw() && self.matches_upload(upload)
            && upload.copy.tiled.as_ref().is_some_and(|tiled| self.completion_claim.matches(tiled))
            && upload.reserved_mapped.as_ref().is_some_and(|mapped| mapped.load(Acquire) == 0)
            && upload.reserved_source.as_ref().is_some_and(|source|
                source.try_lock().is_ok_and(|slot| slot.is_some()))
            && self.phase.begin_mapping()
    }

    pub(crate) fn send(&self, actual: &ID3D12CommandQueue, upload: &super::PreludeUpload, mapped: u32, all: u32) {
        use ReservedSend::*;
        // SAFETY: these lists are closed and uniquely owned per occurrence.
        // The direct mapping callback is serialized with the ordinary send.
        let admitted = reserved_send_ready(self.direct.as_raw() as usize,
            actual.as_raw() as usize, mapped, all)
            && self.matches_upload(upload)
            && self._upload.reserved_mapped.as_ref().is_some_and(|receipt| receipt.load(Acquire) == mapped)
            && self._upload.copy.tiled.as_ref().is_some_and(|tiled| tiled.every_level() == all)
            && self._upload.reserved_coverage.is_some_and(|coverage|
                coverage.mapping(self._upload.copy.serial, all) == Some(all));
        if !admitted || !self.phase.mapped() {
            crate::host::fail(format_args!("reserved texture transfer lacks its exact mapped occurrence"));
        }
        if !self.phase.issue(|| {
            let result = send_reserved(admitted, |op| unsafe {
                match op {
                    Alias => actual.ExecuteCommandLists(&[Some(self.alias.list.clone())]),
                    SignalMapping => actual.Signal(&self.mapping_fence, 1)?,
                    WaitMapping => self.copy.Wait(&self.mapping_fence, 1)?,
                    Copy => self.copy.ExecuteCommandLists(&[Some(self.transfer.list.clone())]),
                    SignalCopy => self.copy.Signal(&self.copy_fence, 1)?,
                    WaitCopy => actual.Wait(&self.copy_fence, 1)?,
                }
                Ok::<(), windows::core::Error>(())
            });
            if let Err(error) = result {
                // No ordinary execution, publication, or resource reuse can
                // follow an uncertain cross-queue submission.
                crate::host::fail(format_args!("reserved texture queue handoff failed ({error:?})"));
            }
            true
        }) {
            crate::host::fail(format_args!("reserved texture transfer occurrence was sent twice"));
        }
    }
}

/// [`HostTexture::ahead`]: no upload was asked for yet; one is on its way
/// here; it has run; one was recorded into a list.
pub(crate) const NONE: u8 = 0;
pub(crate) const PENDING: u8 = 1;
pub(crate) const DONE: u8 = 2;
pub(crate) const LISTED: u8 = 3;
/// This identity cannot be exposed to another queue. It may still be in
/// use by a worker; ordinary users must create a different host copy.
const ABANDONED: u8 = 4;
/// No worker commands were submitted for this identity. A normal list may
/// retry it, but static descriptors wait for ordinary completion.
pub(crate) const REFUSED: u8 = 5;
/// The worker's fence completed, but the snapshot/cache publication did not
/// qualify; or this is a freshly allocated identity replacing an abandoned
/// one. Ordinary initialization is a new refresh, not a retry of uncertain
/// commands. Static descriptors still wait for completion.
pub(crate) const RECOVERY_NEEDED: u8 = 6;
/// Ordinary full initialization/qualified reuse has genuinely landed. Keep the worker/recovery origin
/// for the entire native identity's lifetime (including cache replacement).
pub(crate) const RECOVERED: u8 = 7;

pub(crate) fn snapshot_owned(state: u8) -> bool {
    matches!(state, PENDING | DONE | REFUSED | RECOVERY_NEEDED | RECOVERED)
}

/// Dynamic consumers must establish their own preparation even after
/// initial publication. An abandoned identity must never qualify.
pub(crate) fn requires_preparation(state: u8) -> bool {
    snapshot_owned(state) || state == ABANDONED
}

/// Bytes of title memory on their way at most: past it uploads go into the
/// lists, as before.
const MOST: u64 = 96 << 20;
/// Bytes and textures of one submission at most.
const BATCH: (u64, usize) = (16 << 20, 64);
// A prediction has no waiting consumer. A due descriptor may defer one
// pass, whereas an ordinary list can be blocked on the exact native copy.
const PREDICTED: u8 = 0;
const DUE: u8 = 1;
const LIST_WAIT: u8 = 2;

/// Whether it is on (`VICTORY_UPLOAD_AHEAD`; off).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_UPLOAD_AHEAD") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_AHEAD").is_some_and(|v| v != "0"))
}

/// An upload on its way.
pub(crate) struct Job {
    staging: Arc<Staging>,
    copy: Arc<HostTexture>,
    /// Holds the guest Resource alive until cache promotion and retirement.
    resource: usize,
    _resource: crate::resource::TextureIdentityPin,
    asked: std::time::Instant,
    charge: u64,
    priority: AtomicU8,
    then: Mutex<Callbacks>,
}

type Callback = (Option<(u64, u32, u64)>, Box<dyn FnOnce(bool) + Send>);

enum Callbacks {
    Pending(Vec<Callback>),
    Completing(Vec<Callback>),
    Complete(bool),
}

fn register_callback(then: &Mutex<Callbacks>, key: Option<(u64, u32, u64)>, f: impl FnOnce(bool) + Send + 'static) {
    let mut then = then.lock().unwrap_or_else(|e| e.into_inner());
    match &mut *then {
        Callbacks::Pending(queue) | Callbacks::Completing(queue) => {
            if key.is_none() || !queue.iter().any(|(old, _)| *old == key) {
                queue.push((key, Box::new(f)));
            }
        }
        Callbacks::Complete(success) => {
            let success = *success;
            drop(then);
            f(success);
        }
    }
}

// Keep the job registered until callbacks registered during completion have
// also run. A second completion cannot replace the first terminal outcome.
fn complete_callbacks(then: &Mutex<Callbacks>, success: bool) {
    let mut callbacks = {
        let mut state = then.lock().unwrap_or_else(|e| e.into_inner());
        let Callbacks::Pending(queue) = &mut *state else { return };
        let queue = std::mem::take(queue);
        *state = Callbacks::Completing(Vec::new());
        queue
    };
    loop {
        for (_, callback) in callbacks {
            callback(success);
        }
        let mut state = then.lock().unwrap_or_else(|e| e.into_inner());
        let Callbacks::Completing(queue) = &mut *state else { unreachable!() };
        if queue.is_empty() {
            *state = Callbacks::Complete(success);
            return;
        }
        callbacks = std::mem::take(queue);
    }
}

impl Job {
    /// Calls `f` when the copy has run: now if it has.
    #[cfg(test)]
    pub(crate) fn then(&self, f: impl FnOnce() + Send + 'static) {
        self.then_for(None, move |success| if success { f() });
    }

    pub(crate) fn serial(&self) -> u64 {
        self.copy.serial
    }

    /// Conservative retained storage charge (including pool alignment).
    pub(crate) fn charge(&self) -> u64 {
        self.charge
    }

    pub(crate) fn then_for(&self, key: Option<(u64, u32, u64)>, f: impl FnOnce(bool) + Send + 'static) {
        register_callback(&self.then, key, f);
    }
}

/// What a texture asked for here gets.
pub(crate) enum Taken {
    /// A job of its own, to be [`send`] once what follows it is added.
    New(Arc<Job>),
    /// One already on its way, or that has run.
    Known(Arc<Job>),
}

static QUEUE: (Mutex<VecDeque<Arc<Job>>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());
/// Those on their way, by host copy ([`HostTexture::serial`]).
static ON_THEIR_WAY: Mutex<Vec<(u64, Arc<Job>)>> = Mutex::new(Vec::new());
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static LANDED: Condvar = Condvar::new();
static BYTES: AtomicU64 = AtomicU64::new(0);
static DISABLED: AtomicBool = AtomicBool::new(false);
/// Since the start: uploads, bytes, microseconds from the asking until the
/// copy had run, the longest; askings turned down; waits of lists.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static COMPLETED_UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
static COMPLETED_UPLOAD_PAYLOAD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

// Observe promotions at dequeue, including those made after send().
// Preserve FIFO within a priority and never extend a demanded batch
// with purely speculative work. One oversized texture may run alone.
fn take_upload_batch<T>(queue: &mut VecDeque<T>, jobs: &mut Vec<T>,
    priority: impl Fn(&T) -> u8, size: impl Fn(&T) -> u64) {
    let mut minimum = PREDICTED;
    let mut bytes = 0u64;
    while jobs.len() < BATCH.1 && bytes < BATCH.0 {
        let mut best = None;
        for (index, job) in queue.iter().enumerate() {
            let rank = priority(job);
            if rank >= minimum && best.is_none_or(|(_, old)| rank > old) {
                best = Some((index, rank));
                if rank == LIST_WAIT { break; }
            }
        }
        let Some((index, rank)) = best else { break };
        let Some(total) = bytes.checked_add(size(&queue[index])) else { break };
        if !jobs.is_empty() && total > BATCH.0 { break; }
        jobs.push(queue.remove(index).expect("selected queued upload"));
        bytes = total;
        minimum = rank;
    }
}

/// [logical copy bytes, unmeasured commands] after genuine worker completion.
pub(crate) fn completed_upload_payload() -> [u64; 2] {
    super::read_upload_traffic(&COMPLETED_UPLOAD_PAYLOAD)
}

/// Copy footprints whose worker fence actually completed, including stale
/// snapshots that were not published. Not an estimate of GPU bus traffic.
pub(crate) fn completed_upload_bytes() -> u64 {
    COMPLETED_UPLOAD_BYTES.load(Relaxed)
}

/// Takes the first upload of `resource`'s levels from `first` on, `there` of
/// whose bytes are mapped (`u64::MAX`: not known). `None`: the list's.
pub(crate) fn take(resource: This, first: u32, there: u64) -> Option<Taken> {
    if on() { claim(resource, first, there) } else { None }
}

/// Non-allocating native destination lookup: only the caller's already
/// existing, exact copy may be claimed. Never create a replacement for
/// speculative work. Budget is checked before allocating staging.
pub(crate) fn take_existing_exact(resource: This, expected: &Arc<HostTexture>, first: u32, there: u64, max_charge: u64) -> Option<Taken> {
    if !on() || DISABLED.load(Acquire) {
        return None;
    }
    claim_copy(resource, expected.clone(), first, there, max_charge, PREDICTED)
}

fn retained_charge(staging: u64, destination: u64, limit: u64) -> Option<u64> {
    if staging == 0 || destination == 0 {
        return None;
    }
    staging.checked_next_multiple_of(512)?.checked_add(destination).filter(|&n| n <= limit)
}

fn reserve_ahead_charge(ledger: &'static AtomicU64, staging: u64, destination: u64,
    max_charge: u64, most: u64, paused: impl Fn() -> bool) -> Option<InitialCharge> {
    if paused() { return None; }
    let bytes = retained_charge(staging, destination, max_charge)?;
    if !charge_bytes(ledger, bytes, most) { return None; }
    let charge = InitialCharge(bytes, ledger);
    // Required recovery may have started while the reservation was
    // taken. Do not begin new optional backing in that case.
    (!paused()).then_some(charge)
}

fn worker_allocation_eligible(committed: bool, pooled: bool) -> bool {
    // The COPY worker is deliberately restricted to independent committed
    // resources. Pooled placements use the ordinary HostList alias barrier.
    committed && !pooled
}

fn worker_state_eligible(state: u32) -> bool {
    // The worker's COPY list may only touch an independently committed
    // resource that has never been transitioned or exposed by a HostList.
    state == 0
}

/// Multi-layer predictive uploads are opt-in with the virtual-streaming
/// policy. The full footprint validator still checks actual source geometry
/// before a worker job can be registered.
fn worker_shape_eligible(shape: &D3D12_RESOURCE_DESC, streaming: bool) -> bool {
    shape.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && shape.SampleDesc.Count == 1
        && shape.DepthOrArraySize != 0
        && (shape.DepthOrArraySize == 1 || (streaming && shape.DepthOrArraySize <= 64))
        && (1..=16).contains(&shape.MipLevels)
}

fn claim(resource: This, first: u32, there: u64) -> Option<Taken> {
    #[cfg(all(windows, feature = "diagnostics"))]
    let _census = crate::heapcensus::scope(crate::heapcensus::Sub::TextureQueue);
    if DISABLED.load(Acquire) {
        return None;
    }
    workers()?;
    let copy = crate::resource::ahead_candidate(resource)?;
    claim_copy(resource, copy, first, there, u64::MAX, DUE)
}

fn claim_copy(resource: This, copy: Arc<HostTexture>, first: u32, there: u64, max_charge: u64, priority: u8) -> Option<Taken> {
    let turned_down = || {
        STATS[4].fetch_add(1, Relaxed);
        None
    };
    let resource_pin = crate::resource::pin_texture_identity(resource, &copy)?;
    let current = || crate::resource::existing_copy_for(resource, &copy).is_some();
    if copy.ahead.load(Acquire) == PENDING {
        let way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        return way.iter().find(|(serial, job)| *serial == copy.serial && Arc::ptr_eq(&job.copy, &copy)
            && job.charge <= max_charge && current()).map(|(_, job)| {
                job.priority.fetch_max(priority, AcqRel);
                Taken::Known(job.clone())
            });
    }
    let most = if crate::residency::limited_host_ram() { 32 << 20 } else { MOST };
    let destination = copy.ahead_bytes();
    let limit = max_charge.min(most.saturating_sub(BYTES.load(Acquire)));
    if retained_charge(1, destination, limit).is_none() {
        return turned_down();
    }
    // The independent COPY worker handles complete single-plane 2D
    // chains, including arrays under the experimental streaming policy.
    let shape = unsafe { copy.texture.GetDesc() };
    let single_plane = crate::resource::texture_memory(resource)
        .and_then(|(_, desc)| crate::resource::texture_layout(&desc))
        .is_some_and(|layout| layout.planes.len() == 1);
    if !crate::residency::allow_staging_growth(false)
        || BYTES.load(Relaxed) >= most
        || copy.flags() & 0x7 != 0
        || !worker_state_eligible(copy.state.load(Relaxed))
        || copy.grown.load(Relaxed)
        || copy.tiled.is_some()
        || copy.holds.lock().unwrap_or_else(|e| e.into_inner()).is_some()
        || !worker_allocation_eligible(copy.ahead_committed, copy.pooled)
        || copy.base != 0
        || !worker_shape_eligible(&shape, crate::tiles::virtual_streaming())
        || !single_plane
        || super::host_wrote_exact(resource as usize, &copy)
        || crate::resource::has_alias_target(resource)
    {
        return turned_down();
    }
    workers()?;
    if !current() || !reserve(&copy.ahead) {
        return turned_down();
    }
    if !current() {
        refuse(&copy.ahead);
        return turned_down();
    }
    let previous = super::PICKING.replace(Some(there));
    let staging = super::make_staging_bounded_inner(resource, &copy, first, false, limit - destination, None,
        |bytes| reserve_ahead_charge(&BYTES, bytes, destination, max_charge, most,
            crate::tiles::optional_allocation_paused));
    super::PICKING.set(previous);
    let Some((staging, mut reservation)) = staging.filter(|(s, _)| {
        !s.on_demand && s.strict_snapshot && s.first == s.level0
            && !s.uploaded.load(Relaxed) && s.once.load(Relaxed)
            && super::full_snapshot_geometry(&s.layout, &shape, s.read, s.footprints.len())
    }) else {
        refuse(&copy.ahead);
        return turned_down();
    };
    // The reservation already covers the actual storage, including the
    // destination. Keep it live until the exact job takes ownership.
    let charge = reservation.0;
    let job = Arc::new(Job { staging, copy: copy.clone(), resource: resource as usize, _resource: resource_pin, charge, asked: std::time::Instant::now(), priority: AtomicU8::new(priority), then: Mutex::new(Callbacks::Pending(Vec::new())) });
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        if DISABLED.load(Acquire) || job.copy.ahead.load(Acquire) != PENDING || !current()
            || way.try_reserve(1).is_err() {
            refuse(&job.copy.ahead);
            return turned_down();
        }
        way.push((job.copy.serial, job.clone()));
        // Registry retirement or quarantine now owns this charge. Do
        // not release it on return from the claim function as well.
        reservation.0 = 0;
        IN_FLIGHT.store(way.len(), std::sync::atomic::Ordering::Release);
        // A list may already be waiting on PENDING before registration.
        LANDED.notify_all();
    }
    Some(Taken::New(job))
}

/// Sends a job of [`take`] on its way.
pub(crate) fn send(job: &Arc<Job>) {
    let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
    if DISABLED.load(Acquire) || job.copy.ahead.load(Acquire) != PENDING
        || queue.try_reserve(1).is_err() {
        drop(queue);
        reject(std::slice::from_ref(job));
    } else {
        queue.push_back(job.clone());
        QUEUE.1.notify_one();
    }
}

/// Waits until every upload currently on its way here has finished copying
/// and run its completion callbacks (queuing slot flips into `FLIPS`).
/// Returns (jobs waited for, jobs without completion at the deadline).
/// A timed-out identity is abandoned, never declared finished.
pub(crate) fn drain() -> (usize, usize) {
    collect_quarantine();
    if IN_FLIGHT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return (0, 0);
    }
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let waiting = way.len();
    let started = std::time::Instant::now();
    while !way.is_empty() && started.elapsed().as_millis() < 2000 {
        way = LANDED
            .wait_timeout(way, std::time::Duration::from_millis(50))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    let unresolved = way.len();
    if unresolved != 0 {
        for (_, job) in way.iter() {
            abandon(&job.copy.ahead);
        }
        drop(way);
        stop_admissions();
        LANDED.notify_all();
    }
    (waiting, unresolved)
}

fn reserve(state: &AtomicU8) -> bool {
    state.compare_exchange(NONE, PENDING, AcqRel, Acquire).is_ok()
}

fn charge_bytes(bytes: &AtomicU64, charge: u64, limit: u64) -> bool {
    bytes.fetch_update(AcqRel, Acquire, |old| old.checked_add(charge).filter(|&sum| sum <= limit)).is_ok()
}

fn refuse(state: &AtomicU8) {
    let _ = state.compare_exchange(PENDING, REFUSED, AcqRel, Acquire);
    LANDED.notify_all();
}

fn completed(state: &AtomicU8) -> bool {
    state.compare_exchange(PENDING, DONE, AcqRel, Acquire).is_ok()
}

fn completed_but_stale(state: &AtomicU8) {
    let _ = state.compare_exchange(PENDING, RECOVERY_NEEDED, AcqRel, Acquire);
    LANDED.notify_all();
}

pub(crate) fn finish_admission(state: &AtomicU8, cached: bool) -> bool {
    if cached {
        completed(state)
    } else {
        // A completed worker copy without a serial-qualified cache handoff
        // is not exposed; the ordinary list can recover it instead.
        completed_but_stale(state);
        false
    }
}

fn abandon(state: &AtomicU8) -> bool {
    state.compare_exchange(PENDING, ABANDONED, AcqRel, Acquire).is_ok()
}

#[derive(Debug, PartialEq, Eq)]
enum Admission {
    Ordinary,
    Wait,
    DifferentIdentity,
}

fn ordinary_admission(state: &AtomicU8) -> Admission {
    match state.compare_exchange(NONE, LISTED, AcqRel, Acquire) {
        Ok(_) | Err(DONE | LISTED | REFUSED | RECOVERY_NEEDED | RECOVERED) => Admission::Ordinary,
        Err(PENDING) => Admission::Wait,
        Err(ABANDONED) => Admission::DifferentIdentity,
        _ => unreachable!("invalid texture ahead state"),
    }
}

/// An already-admitted ordinary owner may record an upload. An inspection
/// handle (including an abandoned worker's Arc) is not an admission.
pub(crate) fn ordinary_upload_allowed(state: &AtomicU8) -> bool {
    matches!(state.load(Acquire), DONE | LISTED | REFUSED | RECOVERY_NEEDED | RECOVERED)
}

pub(crate) fn publication_deferred(copy: &HostTexture) -> bool {
    ordinary_landed(copy);
    matches!(copy.ahead.load(Acquire), PENDING | REFUSED | RECOVERY_NEEDED | ABANDONED)
        || (copy.single_native_recovery() && !external_recovery_ready(copy))
}

/// Static descriptors must not wait or admit an unfinished recovery.
pub(crate) fn static_admission(copy: &HostTexture) -> bool {
    if copy.single_native_recovery() { return external_recovery_ready(copy); }
    static_admission_state(&copy.ahead)
}

// An ordinary recovery created for a sole sparse owner starts with no
// initialized bytes. Neither a state label nor a zero snapshot serial
// is evidence of landing. Require both real logical receipts to have
// completed before exposing this identity outside a prepared list.
fn external_recovery_landed(state: u8, recovery: u64, snapshot: u64, finished: u64) -> bool {
    state == RECOVERED && finished != u64::MAX
        && recovery != 0 && recovery <= finished
        && snapshot != 0 && snapshot <= finished
}

pub(crate) fn external_recovery_ready(copy: &HostTexture) -> bool {
    external_recovery_landed(copy.ahead.load(Acquire), copy.recovery_after.load(Acquire),
        copy.snapshot_after.load(Acquire), crate::host::submissions().1)
}

fn static_admission_state(state: &AtomicU8) -> bool {
    matches!(state.compare_exchange(NONE, LISTED, AcqRel, Acquire), Ok(_) | Err(DONE | LISTED | RECOVERED))
}

fn ordinary_published(state: &AtomicU8, after: u64, finished: u64) -> bool {
    if after == 0 || after == u64::MAX || after > finished { return false; }
    let current = state.load(Acquire);
    matches!(current, DONE | REFUSED | RECOVERY_NEEDED)
        && state.compare_exchange(current, RECOVERED, AcqRel, Acquire).is_ok()
}

pub(crate) fn ordinary_landed(copy: &HostTexture) {
    ordinary_published(&copy.ahead, copy.recovery_after.load(Acquire), crate::host::submissions().1);
}

fn record_recovery_signal(state: &AtomicU8, recovery_after: &AtomicU64, after: u64) -> bool {
    after != 0 && after != u64::MAX
        && matches!(state.load(Acquire), DONE | REFUSED | RECOVERY_NEEDED)
        && recovery_after.compare_exchange(0, after, AcqRel, Acquire).is_ok()
}

/// Call only after a complete frozen upload or a qualified full snapshot
/// reuse has been selected for this list. The submission number is assigned
/// only after the real host queue signal.
pub(crate) fn recovery_recorded(list: &crate::host::HostList, copy: &Arc<HostTexture>) {
    if !matches!(copy.ahead.load(Acquire), DONE | REFUSED | RECOVERY_NEEDED) {
        return;
    }
    let copy = copy.clone();
    list.defer_after_submit(move |after| {
        record_recovery_signal(&copy.ahead, &copy.recovery_after, after);
    });
}

/// A native write to a worker-completed texture changes its content
/// provenance, not its initialization status. Never promote a refused or
/// recovery-needed texture using this path, even if a caller claims a write.
fn native_write_handoff(state: &AtomicU8, recovery_after: &AtomicU64, after: u64) -> bool {
    state.load(Acquire) == DONE && record_recovery_signal(state, recovery_after, after)
}

pub(crate) fn native_write_submitted(copy: &HostTexture, after: u64) {
    native_write_handoff(&copy.ahead, &copy.recovery_after, after);
}

pub(crate) fn publication_matches(state: u8, current: u64, expected: u64, worker: bool) -> bool {
    current == expected && if worker { state == DONE } else { matches!(state, DONE | LISTED | RECOVERED) }
}

/// Reserve the ordinary-use side before exposing the exact host copy to a
/// descriptor or list. A pending claim is protected even before its job
/// has been registered. False requires a different host-copy identity.
pub(crate) fn listed(copy: &HostTexture) -> bool {
    let state = &copy.ahead;
    match ordinary_admission(state) {
        Admission::Ordinary => return true,
        Admission::DifferentIdentity => return false,
        Admission::Wait => {}
    }
    STATS[5].fetch_add(1, Relaxed);
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let started = std::time::Instant::now();
    while state.load(Acquire) == PENDING && started.elapsed().as_millis() < 1000 {
        if let Some((_, job)) = way.iter().find(|(serial, job)|
            *serial == copy.serial && std::ptr::eq(job.copy.as_ref(), copy)) {
            job.priority.fetch_max(LIST_WAIT, AcqRel);
        }
        way = LANDED.wait_timeout(way, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
    }
    let abandoned = abandon(state);
    drop(way);
    if abandoned {
        // The job still owns this texture and its staging. Stop admission;
        // ordinary users may only use a new copy, never the uncertain one.
        stop_admissions();
        return false;
    }
    ordinary_admission(state) == Admission::Ordinary
}

fn stop_admissions() {
    DISABLED.store(true, Release);
    let mut queued = {
        let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
        let queued = std::mem::take(&mut *queue);
        QUEUE.1.notify_all();
        queued
    };
    reject(queued.make_contiguous());
}

/// The copy queue and its threads, made on first use.
fn workers() -> Option<&'static ID3D12CommandQueue> {
    /// Free-threaded.
    struct Queue(ID3D12CommandQueue);
    // SAFETY: a command queue is free-threaded.
    unsafe impl Send for Queue {}
    // SAFETY: as above.
    unsafe impl Sync for Queue {}
    static WORKERS: OnceLock<Option<Queue>> = OnceLock::new();
    WORKERS
        .get_or_init(|| {
            let host = crate::host::host()?;
            // SAFETY: plain object creation.
            let queue: ID3D12CommandQueue = unsafe {
                host.device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        ..Default::default()
                    })
                    .ok()?
            };
            let mut started = 0;
            for n in 0..2 {
                let Ok(worker) = Worker::new(&host.device, queue.clone()) else { break };
                if std::thread::Builder::new().name(format!("uploads ahead {n}")).spawn(move || worker.work()).is_err() {
                    break;
                }
                started += 1;
            }
            (started != 0).then_some(Queue(queue))
        })
        .as_ref()
        .map(|q| &q.0)
}

struct Worker {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
}

#[derive(Debug)]
enum CopyFailure {
    BeforeSubmit(windows::core::Error),
    Uncertain(Option<windows::core::Error>),
}

#[derive(Debug, PartialEq, Eq)]
enum FenceState {
    Pending,
    Complete,
    Removed,
}

fn fence_state(seen: u64, wanted: u64) -> FenceState {
    if seen == u64::MAX {
        FenceState::Removed
    } else if wanted == 0 || wanted == u64::MAX {
        FenceState::Pending
    } else if seen >= wanted {
        FenceState::Complete
    } else {
        FenceState::Pending
    }
}

// A failed signal or wait is not evidence of completion. Keep the actual
// queue, allocator, list, fence, staging and destination alive until this
// exact submission's fence proves completion (or process teardown).
// Admission is disabled; reclamation never publishes or retries a job.
struct Quarantined {
    worker: Worker,
    jobs: Vec<Arc<Job>>,
    value: u64,
}

static QUARANTINE: Mutex<FlightQuarantine<Quarantined>> = Mutex::new(FlightQuarantine::new());

/// Called by the ordinary renderer's sweep, even if the worker was disabled
/// or no further ahead jobs can be admitted. A removed device is not a
/// completed fence. Drop outside the lock because a guest reference's final
/// Release may acquire resource/descriptor registry locks.
pub(crate) fn collect_quarantine() {
    collect_reserved_copy_sources();
    collect_live_restore_sources();
    collect_initial_quarantine();
    let completed = {
        let mut pending = QUARANTINE.lock().unwrap_or_else(|e| e.into_inner());
        pending.landed_exact::<8>(|entry| {
            (unsafe { entry.worker.fence.GetCompletedValue() }, entry.value)
        })
    };
    for entry in completed.into_iter().flatten() {
        let charge = entry.jobs.iter().map(|job| job.charge).sum::<u64>();
        // Destroy the closed command list/allocator and their job owners
        // only after the exact fence has landed. Their ABANDONED states
        // and failed callback outcomes are deliberately left unchanged.
        drop(entry);
        BYTES.fetch_sub(charge, AcqRel);
    }
}

// SAFETY: a worker's objects are its thread's own; the queue is free-threaded.
unsafe impl Send for Worker {}

impl Worker {
    fn new(device: &ID3D12Device, queue: ID3D12CommandQueue) -> windows::core::Result<Worker> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            Ok(Worker { queue, allocator, list, fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? })
        }
    }

    fn work(self) {
        let mut value = 0u64;
        loop {
            let mut jobs = Vec::new();
            if jobs.try_reserve_exact(BATCH.1).is_err() {
                stop_admissions();
                return;
            }
            {
                let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                while queue.is_empty() && !DISABLED.load(Acquire) {
                    queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
                }
                if DISABLED.load(Acquire) {
                    return;
                }
                take_upload_batch(&mut queue, &mut jobs,
                    |job| job.priority.load(Acquire), |job| job.staging.read as u64);
            }
            jobs.retain(|job| {
                let valid = job.copy.ahead.load(Acquire) == PENDING
                    && job.staging.initial_source_current(job.resource as This)
                    && job.staging.refresh_ahead();
                if !valid { reject(std::slice::from_ref(job)); }
                valid
            });
            if jobs.is_empty() {
                continue;
            }
            if DISABLED.load(Acquire) {
                reject(&jobs);
                return;
            }
            // All owners must fit in the failure-retention pool before a
            // copy can be issued. In particular, never allocate its slot
            // while handling an uncertain Signal or device removal.
            let Some(quarantine) = QuarantineSlot::reserve(&QUARANTINE) else {
                stop_admissions();
                reject(&jobs);
                return;
            };
            let Some(next) = value.checked_add(1u64).filter(|v| *v != u64::MAX) else {
                stop_admissions();
                reject(&jobs);
                return;
            };
            value = next;
            match self.copy(&jobs, value) {
                Ok(()) => finish(jobs),
                Err(CopyFailure::BeforeSubmit(error)) => {
                    tracing::warn!(%error, "uploads ahead refused before submission");
                    stop_admissions();
                    reject(&jobs);
                    return;
                }
                Err(CopyFailure::Uncertain(error)) => {
                    tracing::warn!(?error, "uploads ahead completion unproved; retaining submission");
                    stop_admissions();
                    for job in &jobs {
                        abandon(&job.copy.ahead);
                        set_callbacks(job, false);
                    }
                    retire(&jobs, false);
                    quarantine.park(Quarantined { worker: self, jobs, value });
                    return;
                }
            }
        }
    }

    fn copy(&self, jobs: &[Arc<Job>], value: u64) -> Result<(), CopyFailure> {
        // SAFETY: this worker's allocator and list, whose last submission has
        // run; the jobs hold what the list names until after the wait.
        unsafe {
            self.allocator.Reset().map_err(CopyFailure::BeforeSubmit)?;
            self.list.Reset(&self.allocator, None).map_err(CopyFailure::BeforeSubmit)?;
            for job in jobs {
                job.record(&self.list);
            }
            self.list.Close().map_err(CopyFailure::BeforeSubmit)?;
            let list = self.list.cast().map_err(CopyFailure::BeforeSubmit)?;
            self.queue.ExecuteCommandLists(&[Some(list)]);
            self.queue.Signal(&self.fence, value).map_err(|error| CopyFailure::Uncertain(Some(error)))?;
            let started = std::time::Instant::now();
            loop {
                match fence_state(self.fence.GetCompletedValue(), value) {
                    FenceState::Complete => break,
                    FenceState::Removed => return Err(CopyFailure::Uncertain(None)),
                    FenceState::Pending if started.elapsed().as_secs() >= 2 => return Err(CopyFailure::Uncertain(None)),
                    FenceState::Pending => std::thread::sleep(std::time::Duration::from_millis(1)),
                }
            }
        }
        Ok(())
    }
}

impl Job {
    /// # Safety
    /// `list` is an open copy list, and the job lives until it has run.
    unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        // The COPY worker is admitted only for independently committed
        // resources. Pooled placements stay on HostLists for their
        // per-native-serial aliasing barrier.
        let s = &self.staging;
        s.record_full(list, &self.copy.texture, s.normal_buffer(), s.base);
    }
}

/// The jobs' copies have run.
fn finish(jobs: Vec<Arc<Job>>) {
    let mut publishable = [false; BATCH.1];
    for (job, publish) in jobs.iter().zip(&mut publishable) {
        COMPLETED_UPLOAD_BYTES.fetch_add(job.staging.bytes, Relaxed);
        job.staging.full_upload_traffic().publish(&COMPLETED_UPLOAD_PAYLOAD);
        job.staging.uploaded.store(true, Relaxed);
        job.staging.dirty.store(false, Relaxed);
        let current = job.staging.initial_source_current(job.resource as This)
            && job.staging.worker_snapshot_current()
            && job.staging.initial_source_current(job.resource as This);
        // Drain uses the same registry lock when it abandons overdue jobs.
        // Promotion and PENDING->DONE are one critical section: waiters can
        // never observe DONE before this serial's cache entry exists.
        let published = {
            let _way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
            if current {
                job.staging.note_held();
                crate::resource::promote_ahead_staging(
                    job.resource as This,
                    &job.copy,
                    job.staging.clone(),
                )
            } else {
                completed_but_stale(&job.copy.ahead);
                false
            }
        };
        // Release the ownership gate before a callback takes a descriptor
        // lock which an ordinary consumer may already be holding.
        LANDED.notify_all();
        if !published {
            set_callbacks(job, false);
        }
        *publish = published;
    }
    for (job, published) in jobs.iter().zip(publishable) {
        let us = job.asked.elapsed().as_micros() as u64;
        let n = STATS[0].fetch_add(1, Relaxed) + 1;
        let bytes = STATS[1].fetch_add(job.staging.read as u64, Relaxed) + job.staging.read as u64;
        let all = STATS[2].fetch_add(us, Relaxed) + us;
        let most = STATS[3].fetch_max(us, Relaxed).max(us);
        if n == 1 || n.is_multiple_of(5000) {
            tracing::info!(
                "textures uploaded ahead of the lists (VICTORY_UPLOAD_AHEAD=1), since the start: {n}, {} MB, {:.1} ms from the asking until they were there, the longest {:.0}; {} turned down, {} waited for by lists",
                bytes >> 20,
                all as f64 / n as f64 / 1e3,
                most as f64 / 1e3,
                STATS[4].load(Relaxed),
                STATS[5].load(Relaxed)
            );
        }
        if published {
            set_callbacks(job, job.copy.ahead.load(Acquire) == DONE);
        }
    }
    // Remove from `ON_THEIR_WAY` only after `job.then` callbacks have queued
    // their `FLIPS` entries so `drain()` observes every flip ready to apply.
    retire(&jobs, true);
    crate::descriptor::host::flip_now();
}

fn set_callbacks(job: &Job, success: bool) {
    complete_callbacks(&job.then, success);
}

fn reject(jobs: &[Arc<Job>]) {
    for job in jobs {
        refuse(&job.copy.ahead);
        set_callbacks(job, false);
    }
    retire(jobs, true);
}

fn retire(jobs: &[Arc<Job>], release_charge: bool) {
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    way.retain(|(_, job)| {
        if jobs.iter().any(|retired| Arc::ptr_eq(job, retired)) {
            if release_charge {
                BYTES.fetch_sub(job.charge, AcqRel);
            }
            false
        } else {
            true
        }
    });
    IN_FLIGHT.store(way.len(), Release);
    LANDED.notify_all();
}

/// Whether `resource`'s host copy was filled here: no list still brings what
/// it shows.
pub(crate) fn there(resource: This) -> bool {
    crate::resource::ahead_finished(resource)
}

pub(crate) fn finished(copy: &HostTexture) -> bool {
    copy.ahead.load(Acquire) == DONE
}

/// The state of [`HostTexture::ahead`] of a new host copy.
pub(crate) fn fresh() -> AtomicU8 {
    AtomicU8::new(NONE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_b197_ahead_preallocation_reservation_excludes_concurrent_overcommit() {
        static LEDGER: AtomicU64 = AtomicU64::new(0);
        let start = std::sync::Barrier::new(2);
        let claim = || {
            start.wait();
            reserve_ahead_charge(&LEDGER, 513, 1024, 2048, 2048, || false)
        };
        let (a, b) = std::thread::scope(|scope| {
            let a = scope.spawn(&claim);
            let b = scope.spawn(&claim);
            (a.join().unwrap(), b.join().unwrap())
        });
        // Both callers requested the exact same remaining allowance.
        // Only one may enter native staging allocation.
        assert_ne!(a.is_some(), b.is_some());
        assert_eq!(LEDGER.load(Acquire), 2048);
        drop(a);
        drop(b);
        assert_eq!(LEDGER.load(Acquire), 0);
        assert!(reserve_ahead_charge(&LEDGER, 513, 1024, 2047, 2048, || false).is_none());
        assert_eq!(LEDGER.load(Acquire), 0);
    }

    #[test]
    fn cpu_b197_ahead_preallocation_reservation_rolls_back_on_recovery_priority() {
        static LEDGER: AtomicU64 = AtomicU64::new(0);
        assert!(reserve_ahead_charge(&LEDGER, 512, 512, 1024, 1024, || true).is_none());
        assert_eq!(LEDGER.load(Acquire), 0);
        let calls = std::cell::Cell::new(0);
        assert!(reserve_ahead_charge(&LEDGER, 512, 512, 1024, 1024, || {
            let call = calls.get();
            calls.set(call + 1);
            if call == 1 { assert_eq!(LEDGER.load(Acquire), 1024); }
            call != 0
        }).is_none());
        assert_eq!(calls.get(), 2);
        assert_eq!(LEDGER.load(Acquire), 0);
        let mut accepted = reserve_ahead_charge(&LEDGER, 512, 512, 1024, 1024, || false).unwrap();
        // Transfer to the already established exact retirement ledger.
        let registered_bytes = accepted.0;
        accepted.0 = 0;
        drop(accepted);
        assert_eq!(LEDGER.load(Acquire), registered_bytes);
        LEDGER.fetch_sub(registered_bytes, AcqRel);
        assert_eq!(LEDGER.load(Acquire), 0);
    }

    #[test]
    fn cpu_b196_ahead_dequeue_observes_live_promotion_and_keeps_priority_batches_separate() {
        let job = |id, rank, bytes| (id, AtomicU8::new(rank), bytes);
        let mut queue = VecDeque::from([
            job(0, PREDICTED, 1), job(1, PREDICTED, 1),
            job(2, DUE, 1), job(3, DUE, 1), job(4, PREDICTED, 1),
        ]);
        // Promote an already queued prediction, then a due job with a
        // waiting list. A later speculative lookup must not demote either.
        queue[1].1.fetch_max(DUE, AcqRel);
        queue[3].1.fetch_max(LIST_WAIT, AcqRel);
        queue[3].1.fetch_max(PREDICTED, AcqRel);
        let mut batch = Vec::new();
        let select = |queue: &mut VecDeque<(u32, AtomicU8, u64)>, batch: &mut Vec<_>|
            take_upload_batch(queue, batch, |job| job.1.load(Acquire), |job| job.2);
        select(&mut queue, &mut batch);
        assert_eq!(batch.drain(..).map(|job| job.0).collect::<Vec<_>>(), [3]);
        select(&mut queue, &mut batch);
        assert_eq!(batch.drain(..).map(|job| job.0).collect::<Vec<_>>(), [1, 2]);
        select(&mut queue, &mut batch);
        assert_eq!(batch.drain(..).map(|job| job.0).collect::<Vec<_>>(), [0, 4]);
        assert!(queue.is_empty());
    }

    #[test]
    fn cpu_b196_ahead_dequeue_preserves_byte_limit_and_oversized_progress() {
        let mut queue = VecDeque::from([(0, BATCH.0 + 1), (1, BATCH.0 - 1), (2, 2)]);
        let mut batch = Vec::new();
        for expected in [0, 1, 2] {
            take_upload_batch(&mut queue, &mut batch, |_| DUE, |job| job.1);
            assert_eq!(batch.len(), 1);
            assert_eq!(batch.pop().unwrap().0, expected);
        }
        assert!(queue.is_empty());
    }

    #[test]
    fn cpu_reserved_copy21_orders_mapping_alias_copy_and_consumer() {
        use ReservedSend::*;
        let mut seen = Vec::new();
        send_reserved(true, |op| { seen.push(op); Ok::<(), ()>(()) }).unwrap();
        assert_eq!(seen, [Alias, SignalMapping, WaitMapping, Copy, SignalCopy, WaitCopy]);
        seen.clear();
        assert_eq!(send_reserved(false, |op| { seen.push(op); Ok::<(), ()>(()) }),
            Err(ReservedSendError::Refused));
        assert!(seen.is_empty());
        assert!(!RESERVED_COPY_QUEUE);
    }

    #[test]
    fn cpu_reserved_copy21_failure_never_retries_or_reaches_consumer() {
        use ReservedSend::*;
        let order = [Alias, SignalMapping, WaitMapping, Copy, SignalCopy, WaitCopy];
        for failed in order {
            let mut seen = Vec::new();
            assert_eq!(send_reserved(true, |op| {
                seen.push(op);
                if op == failed { Err(op) } else { Ok(()) }
            }), Err(ReservedSendError::Native(failed)));
            let at = order.iter().position(|op| *op == failed).unwrap();
            assert_eq!(seen, order[..=at]);
        }
    }

    #[test]
    fn cpu_b164_reserved_copy_requires_exact_consumer_queue_and_full_mapping() {
        for (expected, actual, mapped, all, ready) in [
            (1, 1, 0b111, 0b111, true),
            (1, 2, 0b111, 0b111, false),
            (0, 0, 0b111, 0b111, false),
            (1, 1, 0b011, 0b111, false),
            (1, 1, 0b1111, 0b111, false),
            (1, 1, 0, 0, false),
        ] {
            let admitted = reserved_send_ready(expected, actual, mapped, all);
            assert_eq!(admitted, ready);
            let mut issued = 0;
            let result = send_reserved(admitted, |_| { issued += 1; Ok::<(), ()>(()) });
            assert_eq!(issued, if ready { 6 } else { 0 });
            assert_eq!(result.is_ok(), ready);
        }
    }

    #[test]
    fn cpu_b78_predictive_array_worker_requires_opt_in_and_supported_shape() {
        let mut shape = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 512, Height: 512, DepthOrArraySize: 1, MipLevels: 10,
            ..Default::default()
        };
        shape.SampleDesc.Count = 1;
        assert!(worker_shape_eligible(&shape, false));
        assert!(worker_shape_eligible(&shape, true));
        for layers in [2, 6, 64] {
            shape.DepthOrArraySize = layers;
            assert!(!worker_shape_eligible(&shape, false));
            assert!(worker_shape_eligible(&shape, true));
        }
        for layers in [0, 65, u16::MAX] {
            shape.DepthOrArraySize = layers;
            assert!(!worker_shape_eligible(&shape, true));
        }
        shape.DepthOrArraySize = 6;
        shape.SampleDesc.Count = 4;
        assert!(!worker_shape_eligible(&shape, true));
        shape.SampleDesc.Count = 1;
        for mips in [0, 17] {
            shape.MipLevels = mips;
            assert!(!worker_shape_eligible(&shape, true));
        }
        shape.MipLevels = 10;
        shape.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        assert!(!worker_shape_eligible(&shape, true));
    }

    #[test]
    fn cpu_prefetch19_retained_charge_checks_alignment_and_cap() {
        assert_eq!(retained_charge(513, 65536, 66560), Some(66560));
        assert_eq!(retained_charge(513, 65536, 66559), None);
        assert_eq!(retained_charge(512, 65536, 66048), Some(66048));
        assert_eq!(retained_charge(0, 65536, u64::MAX), None);
        assert_eq!(retained_charge(512, 0, u64::MAX), None);
        assert_eq!(retained_charge(u64::MAX, 65536, u64::MAX), None);
        assert_eq!(retained_charge(512, u64::MAX, u64::MAX), None);
    }

    #[test]
    fn cpu_cross_consumer_quarantine_reclaims_only_exact_completed_fences() {
        #[derive(Debug, PartialEq, Eq)]
        struct Hold { id: u32, seen: u64, wanted: u64, bytes: u64 }
        let mut pending = FlightQuarantine::new();
        let holds = [
            Hold { id: 1, seen: 3, wanted: 4, bytes: 16 },
            Hold { id: 2, seen: 5, wanted: 5, bytes: 32 },
            Hold { id: 3, seen: u64::MAX, wanted: 7, bytes: 64 },
            Hold { id: 4, seen: 9, wanted: 8, bytes: 128 },
        ];
        for _ in &holds { pending.reserve().unwrap(); }
        let capacity = pending.pending.capacity();
        for hold in holds { pending.park(hold); }
        let mut landed = pending.landed_exact::<8>(|h| (h.seen, h.wanted))
            .into_iter().flatten().collect::<Vec<_>>();
        landed.sort_by_key(|h| h.id);
        assert_eq!(landed.iter().map(|h| h.id).collect::<Vec<_>>(), [2, 4]);
        assert_eq!(landed.iter().map(|h| h.bytes).sum::<u64>(), 160);
        assert_eq!(pending.pending.len(), 2);
        assert!(pending.landed_exact::<8>(|h| (h.seen, h.wanted)).iter().all(Option::is_none));
        pending.pending.iter_mut().find(|h| h.id == 1).unwrap().seen = 4;
        assert_eq!(pending.landed_exact::<8>(|h| (h.seen, h.wanted))[0].as_ref().unwrap().id, 1);
        assert_eq!(pending.pending.len(), 1);
        assert_eq!(pending.pending[0].id, 3);
        assert_eq!(pending.pending.capacity(), capacity);
    }

    #[test]
    fn cpu_b169_bounded_quarantine_reserves_before_issue_and_never_reaps_unknown() {
        let mut q = FlightQuarantine::new();
        assert_eq!(q.reserve_bounded(0), None);
        assert_eq!(q.reserve_bounded(2), Some(()));
        assert_eq!(q.reserve_bounded(2), Some(()));
        assert_eq!(q.reserve_bounded(2), None);
        let cap = q.pending.capacity();
        q.park((0u64, 0u64)); // unknown issue
        q.park((3u64, 4u64)); // successfully signalled, not completed
        assert_eq!(q.reserve_bounded(2), None);
        assert!(q.landed_exact::<8>(|h| *h).iter().all(Option::is_none));
        q.pending[0].0 = 100;
        q.pending[1].0 = u64::MAX; // removed device, not completion
        assert!(q.landed_exact::<8>(|h| *h).iter().all(Option::is_none));
        q.pending[1].0 = 4;
        assert_eq!(q.landed_exact::<8>(|h| *h)[0], Some((4, 4)));
        assert_eq!(q.reserve_bounded(2), Some(()));
        q.release();
        assert_eq!(q.pending, vec![(100, 0)]);
        assert_eq!(q.pending.capacity(), cap);
    }

    #[test]
    fn cpu_cross_consumer_callbacks_drain_and_preserve_terminal_result() {
        for success in [false, true] {
            let then = Arc::new(Mutex::new(Callbacks::Pending(Vec::new())));
            let seen = Arc::new(Mutex::new(Vec::new()));
            let (nested, output) = (then.clone(), seen.clone());
            register_callback(&then, None, move |value| {
                output.lock().unwrap().push(value);
                let output = output.clone();
                register_callback(&nested, None, move |value| output.lock().unwrap().push(value));
            });
            complete_callbacks(&then, success);
            complete_callbacks(&then, !success);
            let output = seen.clone();
            register_callback(&then, None, move |value| output.lock().unwrap().push(value));
            assert_eq!(*seen.lock().unwrap(), vec![success; 3]);
        }
    }

    #[test]
    fn cpu_cross_consumer_ordinary_first_excludes_worker() {
        let state = AtomicU8::new(NONE);
        assert_eq!(ordinary_admission(&state), Admission::Ordinary);
        assert!(!reserve(&state));
        assert!(publication_matches(state.load(Acquire), 11, 11, false));
        assert!(!publication_matches(state.load(Acquire), 11, 11, true));
    }

    #[test]
    fn cpu_descriptor_writers_admit_before_a_same_serial_can_be_sampled() {
        // HostHeap::make_at/make_listed use host_copy -> listed; static
        // mirror/make_waiting use static_copy -> static_admission. Either
        // path wins NONE before writing a descriptor, so the worker cannot
        // reserve this same serial behind an already submitted/in-flight list.
        let dynamic = AtomicU8::new(NONE);
        assert_eq!(ordinary_admission(&dynamic), Admission::Ordinary);
        assert!(!reserve(&dynamic));

        let static_slot = AtomicU8::new(NONE);
        assert!(static_admission_state(&static_slot));
        assert!(!reserve(&static_slot));
    }

    #[test]
    fn cpu_cross_consumer_pending_blocks_then_completed_identity_is_shared() {
        let state = AtomicU8::new(NONE);
        assert!(reserve(&state));
        assert_eq!(ordinary_admission(&state), Admission::Wait);
        assert!(!publication_matches(state.load(Acquire), 11, 11, true));
        assert!(!publication_matches(state.load(Acquire), 11, 11, false));
        assert!(completed(&state));
        assert_eq!(ordinary_admission(&state), Admission::Ordinary);
        assert!(publication_matches(state.load(Acquire), 11, 11, true));
        assert!(!publication_matches(state.load(Acquire), 12, 11, true));
    }

    #[test]
    fn cpu_cross_consumer_presubmit_refusal_allows_only_ordinary_retry() {
        let state = AtomicU8::new(NONE);
        assert!(reserve(&state));
        refuse(&state);
        assert_eq!(ordinary_admission(&state), Admission::Ordinary);
        assert!(!reserve(&state));
        assert!(!completed(&state));
        assert!(!publication_matches(state.load(Acquire), 11, 11, true));
        assert!(!publication_matches(state.load(Acquire), 11, 11, false));
        assert!(ordinary_published(&state, 7, 7));
        assert!(publication_matches(state.load(Acquire), 11, 11, false));
        assert!(!publication_matches(state.load(Acquire), 12, 11, false));
    }

    #[test]
    fn cpu_cross_consumer_unknown_never_reused_or_published() {
        let state = AtomicU8::new(NONE);
        assert!(reserve(&state));
        assert!(abandon(&state));
        refuse(&state);
        assert!(!completed(&state));
        assert_eq!(ordinary_admission(&state), Admission::DifferentIdentity);
        assert!(!publication_matches(state.load(Acquire), 11, 11, false));
        assert!(!publication_matches(state.load(Acquire), 11, 11, true));
    }

    #[test]
    fn ordinary_upload_requires_admitted_identity_never_an_uncertain_arc() {
        for (initial, allowed) in [(NONE, false), (PENDING, false), (ABANDONED, false),
            (DONE, true), (LISTED, true), (REFUSED, true), (RECOVERY_NEEDED, true), (RECOVERED, true)] {
            let state = AtomicU8::new(initial);
            assert_eq!(ordinary_upload_allowed(&state), allowed);
            assert_eq!(state.load(Acquire), initial);
        }
    }

    #[test]
    fn cpu_review55_preparation_requirement_survives_all_worker_outcomes() {
        for state in [PENDING, DONE, REFUSED, RECOVERY_NEEDED, RECOVERED, ABANDONED] {
            assert!(requires_preparation(state));
        }
        for state in [NONE, LISTED] {
            assert!(!requires_preparation(state));
        }
        let state = AtomicU8::new(DONE);
        assert!(ordinary_published(&state, 8, 8));
        assert_eq!(state.load(Acquire), RECOVERED);
        assert!(requires_preparation(state.load(Acquire)));
    }

    #[test]
    fn cpu_snapshot54_origin_survives_recovery_signal_landing_and_new_cache() {
        for initial in [DONE, REFUSED, RECOVERY_NEEDED] {
            let state = AtomicU8::new(initial);
            let after = AtomicU64::new(0);
            assert!(snapshot_owned(state.load(Acquire)));
            assert!(!record_recovery_signal(&state, &after, 0));
            assert!(!record_recovery_signal(&state, &after, u64::MAX));
            assert_eq!(after.load(Acquire), 0);
            assert!(!ordinary_published(&state, after.load(Acquire), 99));
            assert!(record_recovery_signal(&state, &after, 8));
            assert!(!record_recovery_signal(&state, &after, 9));
            assert!(!ordinary_published(&state, after.load(Acquire), 7));
            assert!(ordinary_published(&state, after.load(Acquire), 8));
            assert_eq!(state.load(Acquire), RECOVERED);
            assert!(snapshot_owned(state.load(Acquire)));
            assert!(ordinary_upload_allowed(&state));
            assert!(static_admission_state(&state));
            assert!(publication_matches(state.load(Acquire), 42, 42, false));
            assert!(!publication_matches(state.load(Acquire), 42, 42, true));
            assert!(!reserve(&state));
        }
        for initial in [NONE, LISTED, PENDING, ABANDONED, RECOVERED] {
            let state = AtomicU8::new(initial);
            let after = AtomicU64::new(0);
            assert!(!record_recovery_signal(&state, &after, 8));
            assert_eq!(after.load(Acquire), 0);
        }
        assert!(!snapshot_owned(NONE));
        assert!(!snapshot_owned(LISTED));
        assert!(!snapshot_owned(ABANDONED));
    }

    #[test]
    fn cpu_snapshot54_native_write_handoff_never_initializes_refused_copy() {
        for initial in [NONE, LISTED, PENDING, REFUSED, RECOVERY_NEEDED, ABANDONED, RECOVERED] {
            let state = AtomicU8::new(initial);
            let after = AtomicU64::new(0);
            assert!(!native_write_handoff(&state, &after, 8));
            assert_eq!(after.load(Acquire), 0);
        }
        let state = AtomicU8::new(DONE);
        let after = AtomicU64::new(0);
        assert!(native_write_handoff(&state, &after, 8));
        assert!(!ordinary_published(&state, after.load(Acquire), 7));
        assert!(ordinary_published(&state, after.load(Acquire), 8));
        assert!(snapshot_owned(state.load(Acquire)));
    }

    #[test]
    fn cpu_cross_consumer_fence_and_capacity_are_exact() {
        assert_eq!(fence_state(3, 4), FenceState::Pending);
        assert_eq!(fence_state(4, 4), FenceState::Complete);
        assert_eq!(fence_state(u64::MAX, 4), FenceState::Removed);
        assert_eq!(fence_state(5, 0), FenceState::Pending);
        assert_eq!(fence_state(u64::MAX - 1, u64::MAX), FenceState::Pending);
        let bytes = AtomicU64::new(8);
        assert!(!charge_bytes(&bytes, u64::MAX, u64::MAX));
        assert!(!charge_bytes(&bytes, 9, 16));
        assert!(charge_bytes(&bytes, 8, 16));
        assert_eq!(bytes.load(Acquire), 16);
        assert!(!charge_bytes(&bytes, 1, 16));
    }

    #[test]
    fn cpu_cross_consumer_static_admission_and_recovery_fence() {
        for (initial, allowed) in [(NONE, true), (PENDING, false), (DONE, true),
            (LISTED, true), (REFUSED, false), (RECOVERY_NEEDED, false), (ABANDONED, false), (RECOVERED, true)] {
            let state = AtomicU8::new(initial);
            assert_eq!(static_admission_state(&state), allowed);
            assert_eq!(state.load(Acquire), if initial == NONE { LISTED } else { initial });
        }
        let state = AtomicU8::new(REFUSED);
        assert!(!ordinary_published(&state, 0, 9));
        assert!(!ordinary_published(&state, 10, 9));
        assert!(!static_admission_state(&state));
        assert!(ordinary_published(&state, 10, 10));
        assert!(static_admission_state(&state));
        assert!(!ordinary_published(&state, 10, 10));
        assert!(!publication_matches(state.load(Acquire), 12, 11, false));
        let unknown = AtomicU8::new(ABANDONED);
        assert!(!ordinary_published(&unknown, 10, 10));
        assert!(external_recovery_landed(RECOVERED, 10, 9, 10));
        assert!(external_recovery_landed(RECOVERED, 10, 12, 12));
        assert!(!external_recovery_landed(DONE, 10, 10, 10));
        assert!(!external_recovery_landed(RECOVERED, 0, 10, 10));
        assert!(!external_recovery_landed(RECOVERED, 10, 0, 10));
        assert!(!external_recovery_landed(RECOVERED, 11, 10, 10));
        assert!(!external_recovery_landed(RECOVERED, 10, 11, 10));
        assert!(!external_recovery_landed(RECOVERED, 10, 10, u64::MAX));
    }

    #[test]
    fn cpu_cross_consumer_worker_never_owns_a_pooled_or_reserved_allocation() {
        assert!(worker_allocation_eligible(true, false));
        assert!(!worker_allocation_eligible(true, true));
        assert!(!worker_allocation_eligible(false, false));
        assert!(!worker_allocation_eligible(false, true));
        assert!(worker_state_eligible(0));
        assert!(!worker_state_eligible(0x400)); // COPY_DEST
        assert!(!worker_state_eligible(0x800)); // COPY_SOURCE
        assert!(!worker_state_eligible(0x80));  // PIXEL_SHADER_RESOURCE
    }

    #[test]
    fn cpu_cross_consumer_done_follows_cache_and_never_overrides_abandonment() {
        let ready = AtomicU8::new(PENDING);
        assert!(finish_admission(&ready, true));
        assert_eq!(ready.load(Acquire), DONE);

        let no_cache = AtomicU8::new(PENDING);
        assert!(!finish_admission(&no_cache, false));
        assert_eq!(no_cache.load(Acquire), RECOVERY_NEEDED);

        let abandoned = AtomicU8::new(ABANDONED);
        assert!(!finish_admission(&abandoned, true));
        assert_eq!(abandoned.load(Acquire), ABANDONED);
    }

    #[test]
    fn cpu_cross_consumer_completed_stale_is_refresh_not_refusal_or_unknown_retry() {
        let state = AtomicU8::new(PENDING);
        completed_but_stale(&state);
        assert_eq!(state.load(Acquire), RECOVERY_NEEDED);
        assert_eq!(ordinary_admission(&state), Admission::Ordinary);
        assert!(!reserve(&state));
        assert!(!static_admission_state(&state));
        assert!(!ordinary_published(&state, 8, 7));
        assert!(ordinary_published(&state, 8, 8));
        assert!(static_admission_state(&state));

        let uncertain = AtomicU8::new(ABANDONED);
        completed_but_stale(&uncertain);
        assert_eq!(ordinary_admission(&uncertain), Admission::DifferentIdentity);
        assert!(!ordinary_published(&uncertain, 8, 8));
    }

    /// The texels of a placed texture arrive by the copy queue, all levels of
    /// them, and what waits for them is called then; a second asking finds the
    /// first on its way, and a later one is the list's.
    #[test]
    #[ignore = "requires explicit physical D3D12 validation"]
    fn a_placed_texture_is_filled_ahead_of_the_lists() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(host) = crate::host::host() else { return };
        // 256x256 BC7, nine levels.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { (0..whole).for_each(|i| at.add(i).write((i * 13 + i / 509) as u8)) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::ahead_candidate(texture).unwrap();
        if !copy.ahead_committed {
            return;
        }
        assert!(!there(texture));
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let (told, heard) = std::sync::mpsc::channel();
        let also = told.clone();
        let Some(Taken::Known(same)) = claim(texture, 0, u64::MAX) else { panic!("not known") };
        assert!(Arc::ptr_eq(&job, &same));
        job.then(move || told.send(1).unwrap());
        same.then(move || also.send(2).unwrap());
        send(&job);
        let wait = std::time::Duration::from_secs(20);
        assert_eq!((heard.recv_timeout(wait), heard.recv_timeout(wait)), (Ok(1), Ok(2)));
        assert!(there(texture) && claim(texture, 0, u64::MAX).is_none());
        // Level 0 as the card has it, and as the layout says.
        let layout = crate::resource::texture_memory(texture)
            .and_then(|(_, d)| crate::resource::texture_layout(&d).map(|t| t.planes[0].layout.clone()))
            .unwrap();
        let (pitch, rows) = (1024usize, 64usize);
        let mut expected = vec![0u8; pitch * rows];
        // SAFETY: the memory above.
        let tiled = unsafe { std::slice::from_raw_parts(at, whole) };
        layout.detile(tiled, 0, 0, &mut expected, pitch, pitch * rows).unwrap();
        let back = host.read_back_buffer((pitch * rows) as u64).unwrap();
        let list = host.new_list().unwrap();
        list.close();
        list.reset();
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(98),
                Width: 256,
                Height: 256,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&back) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list, live resources; the mapping spans the buffer.
        unsafe {
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.close();
            host.execute(&[&list]);
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let seen = std::slice::from_raw_parts(data.cast::<u8>(), pitch * rows);
            assert!(seen == expected.as_slice(), "level 0's blocks");
            back.Unmap(0, None);
        }
    }

    #[test]
    #[ignore = "requires explicit physical D3D12 validation"]
    fn predictive_array_every_slice_and_mip_readback() {
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, IDXGIFactory4, IDXGIAdapter1,
            DXGI_CREATE_FACTORY_FLAGS, DXGI_ADAPTER_FLAG_SOFTWARE};
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        assert!(crate::tiles::virtual_streaming() && on(),
            "enable virtual streaming, fenced reclamation and ahead upload");
        assert!(!crate::tiles::requested(), "fixture does not enable sparse admission");
        assert_eq!(std::env::var("VICTORY_TEXTURE_POOL").as_deref(), Ok("0"),
            "require independently committed allocation");
        let host = crate::host::host().expect("physical D3D12 host required");
        // Fail, rather than silently pass, if the requested hardware or
        // debug validation is absent. No WARP fallback is accepted.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
            let adapter: IDXGIAdapter1 = factory.EnumAdapterByLuid(host.device.GetAdapterLuid()).unwrap();
            let info = adapter.GetDesc1().unwrap();
            assert_eq!(info.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0);
        }
        let _debug = host.device.cast::<ID3D12InfoQueue>().expect("enable D3D12 debug layer");
        assert!(host.log_messages().is_none());
        // Four slices, nine mips, BC7. Deliberately more than 32 native
        // subresources; each has independently generated source bytes.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0004, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!at.is_null());
        // The placed resource registry owns this test source until process
        // teardown, as in the existing single-slice fixture.
        let raw = unsafe { std::slice::from_raw_parts_mut(at, whole) };
        let texture = crate::resource::texture_at(at as u64, &desc).expect("placed array");
        let layout = crate::resource::texture_memory(texture)
            .and_then(|(_, d)| crate::resource::texture_layout(&d).map(|t| t.planes[0].layout.clone()))
            .unwrap();
        assert_eq!(layout.slices, 4);
        assert_eq!(layout.mips.len(), 9);
        let mut expected = Vec::new();
        for slice in 0..layout.slices {
            for (mip, m) in layout.mips.iter().enumerate() {
                let row = m.width as usize * layout.desc.element_bytes as usize;
                let bytes = vec![(1 + slice * 9 + mip as u32) as u8; row * m.height as usize];
                layout.tile(raw, mip as u32, slice, &bytes, row, bytes.len()).unwrap();
                expected.push((row, bytes));
            }
        }
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::ahead_candidate(texture).expect("native committed array");
        assert!(copy.ahead_committed && !copy.pooled);
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("array refused") };
        assert_eq!(job.staging.footprints.len(), 36);
        let Some(Taken::Known(same)) = claim(texture, 0, u64::MAX) else { panic!("duplicate not coalesced") };
        assert!(Arc::ptr_eq(&job, &same));
        let (told, heard) = std::sync::mpsc::channel();
        job.then(move || told.send(()).unwrap());
        send(&job);
        heard.recv_timeout(std::time::Duration::from_secs(20)).expect("array worker completed");
        assert!(there(texture));
        assert!(claim(texture, 0, u64::MAX).is_none());
        let staging = &job.staging;
        let back = host.read_back_buffer(staging.bytes).expect("readback buffer");
        let list = host.new_list().unwrap();
        list.close();
        list.reset();
        unsafe {
            list.list.ResourceBarrier(&[crate::host::transition(&copy.texture,
                D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            for (i, footprint) in staging.footprints.iter().enumerate() {
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&back),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&copy.texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
                };
                list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            }
            list.list.ResourceBarrier(&[crate::host::transition(&copy.texture,
                D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
            list.close();
            host.execute_sync_internal(&list);
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let seen = std::slice::from_raw_parts(data.cast::<u8>(), staging.bytes as usize);
            for (i, (row, bytes)) in expected.iter().enumerate() {
                let f = &staging.footprints[i];
                assert_eq!(staging.row_bytes[i], *row as u64);
                for y in 0..staging.rows[i] as usize {
                    let start = f.Offset as usize + y * f.Footprint.RowPitch as usize;
                    assert_eq!(&seen[start..start + row], &bytes[y * row..(y + 1) * row],
                        "subresource {i}, block row {y}");
                }
            }
            back.Unmap(0, None);
            host.device.GetDeviceRemovedReason().unwrap();
        }
        assert!(host.log_messages().is_none(), "D3D12 validation errors");
    }

    #[test]
    #[ignore = "requires explicit physical D3D12 validation"]
    fn drain_waits_until_then_callbacks_have_run() {
        use std::sync::atomic::AtomicBool;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(_host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 128, 0, 128, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays for the test.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(at, 0x5a, whole) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::ahead_candidate(texture).unwrap();
        if !copy.ahead_committed {
            return;
        }
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let ran = Arc::new(AtomicBool::new(false));
        let flag = ran.clone();
        job.then(move || flag.store(true, std::sync::atomic::Ordering::Release));
        send(&job);
        let (waited, unresolved) = drain();
        assert!(waited >= 1);
        assert_eq!(unresolved, 0);
        assert!(ran.load(std::sync::atomic::Ordering::Acquire), "job.then callback must run before drain() returns");
        assert_eq!(drain(), (0, 0));
    }
}
