//! A bounded, persistently mapped host upload ring for list-owned scratch.
//!
//! Each reservation belongs to a recording, not a frame or a timer. The
//! host's existing list retirement/reset path returns it after the list's
//! last submission has finished (or an unsubmitted recording is discarded).
//! No title pointers are relocated here, and descriptor slots that may
//! outlive a recording still use their existing path.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

const CAPACITY: u64 = 16 << 20;
const ALIGN: u64 = 256;
const OVERFLOW_BYTES: u64 = 4 << 20;
const OVERFLOW_LIMIT: usize = 4;
// Cumulative actual allocations, not just requested switches.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

pub(super) fn report() {
    if enabled() {
        let [primary, overflow, blocks, dedicated, failed] =
            COUNTS.each_ref().map(|n| n.load(Ordering::Relaxed));
        tracing::info!(primary, overflow, blocks, dedicated, failed,
            "host constant ring reservation counts since start");
    }
}

/// Run the production ring's range allocator against a fixed CPU-only
/// recording/submit schedule. `()` stands in for the mapped D3D12 resource.
#[cfg(test)]
pub(super) fn synthetic_workload(
    sizes: &[u64],
    submissions: usize,
    in_flight: usize,
) -> crate::perf_switch_bench::Metrics {
    use crate::perf_switch_bench::Metrics;
    use std::collections::VecDeque;
    use std::time::Instant;

    let started = Instant::now();
    let ring = Ring::new((), CAPACITY);
    let mut metrics = Metrics {
        backing_allocations: 1,
        backing_bytes: CAPACITY,
        ..Metrics::default()
    };
    let mut in_flight_lists: VecDeque<Vec<Lease<()>>> = VecDeque::new();
    let mut live_bytes = 0u64;
    let mut live_allocations = 0u64;
    let mut last_at = None;

    for _ in 0..submissions {
        let mut leases = Vec::with_capacity(sizes.len());
        for &requested in sizes {
            let bytes = requested.max(1).next_multiple_of(ALIGN);
            let lease = ring
                .take(bytes, ALIGN)
                .expect("synthetic workload fits the live ring");
            if last_at.is_some_and(|last| lease.at < last) {
                metrics.ring_wraps += 1;
            }
            last_at = Some(lease.at);
            metrics.requests += 1;
            metrics.requested_bytes += requested;
            live_bytes += lease.bytes;
            live_allocations += 1;
            leases.push(lease);
            metrics.peak_live_bytes = metrics.peak_live_bytes.max(live_bytes);
            metrics.peak_live_allocations = metrics.peak_live_allocations.max(live_allocations);
        }
        in_flight_lists.push_back(leases);
        if in_flight_lists.len() > in_flight {
            for lease in in_flight_lists.pop_front().unwrap() {
                live_bytes -= lease.bytes;
                live_allocations -= 1;
                drop(lease);
            }
        }
    }
    while let Some(leases) = in_flight_lists.pop_front() {
        for lease in leases {
            live_bytes -= lease.bytes;
            live_allocations -= 1;
            drop(lease);
        }
    }
    debug_assert_eq!((live_bytes, live_allocations), (0, 0));
    assert!(
        ring.state.lock().unwrap_or_else(|e| e.into_inner()).live.is_empty()
    );
    metrics.elapsed_us = started.elapsed().as_micros();
    metrics
}

struct Ring<T> {
    backing: T,
    capacity: u64,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    cursor: u64,
    occupied: u64,
    // Start and exclusive end of every live reservation.
    live: BTreeMap<u64, u64>,
}

impl State {
    fn gap(&self, from: u64, capacity: u64, bytes: u64, align: u64) -> Option<u64> {
        let mut at = from.checked_next_multiple_of(align)?;
        // Only the predecessor can cross the starting point. Avoid walking
        // all earlier reservations on every forward allocation.
        // Start at the original predecessor's key, not at the rounded-up
        // end of that reservation: rounding can cross a live successor.
        let first = self
            .live
            .range(..=at)
            .next_back()
            .map_or(at, |(&start, _)| start);
        for (&start, &end) in self.live.range(first..) {
            if end <= at {
                continue;
            }
            if at.checked_add(bytes).is_some_and(|to| to <= start) {
                return Some(at);
            }
            at = end.checked_next_multiple_of(align)?;
        }
        (at.checked_add(bytes)? <= capacity).then_some(at)
    }
}

impl<T> Ring<T> {
    fn new(backing: T, capacity: u64) -> Arc<Self> {
        Arc::new(Self {
            backing,
            capacity,
            state: Mutex::default(),
        })
    }

    fn take(self: &Arc<Self>, bytes: u64, align: u64) -> Option<Lease<T>> {
        if bytes == 0 || bytes > self.capacity || !align.is_power_of_two() {
            return None;
        }
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if bytes > self.capacity - s.occupied {
            return None;
        }
        // Search to the end first, then wrap. Searching the whole ring on
        // wrap also finds a hole that straddles the old cursor.
        let at = s
            .gap(s.cursor, self.capacity, bytes, align)
            .or_else(|| s.gap(0, self.capacity, bytes, align))?;
        let end = at.checked_add(bytes)?;
        s.live.insert(at, end);
        s.occupied += bytes;
        s.cursor = if end == self.capacity { 0 } else { end };
        Some(Lease {
            ring: self.clone(),
            at,
            bytes,
        })
    }
}

/// A non-cloneable ownership token. A bare GPU address does not keep a
/// reservation alive; the recording retains this token.
struct Lease<T> {
    ring: Arc<Ring<T>>,
    at: u64,
    bytes: u64,
}

impl<T> Drop for Lease<T> {
    fn drop(&mut self) {
        let mut state = self.ring.state.lock().unwrap_or_else(|e| e.into_inner());
        let removed = state.live.remove(&self.at);
        debug_assert_eq!(removed, Some(self.at + self.bytes));
        if removed.is_some() {
            state.occupied -= self.bytes;
        }
    }
}

struct Mapped {
    _buffer: ID3D12Resource,
    cpu: usize,
    gpu: u64,
}

static RING: OnceLock<Option<Arc<Ring<Mapped>>>> = OnceLock::new();

pub(crate) struct Reservation(Lease<Mapped>);

impl Reservation {
    pub(super) fn addresses(&self) -> (u64, *mut u8) {
        let b = &self.0.ring.backing;
        (b.gpu + self.0.at, (b.cpu + self.0.at as usize) as *mut u8)
    }

    pub(super) fn bytes(&self) -> u64 {
        self.0.bytes
    }

    pub(super) fn region(&self) -> (ID3D12Resource, u64, *mut u8) {
        (
            self.0.ring.backing._buffer.clone(),
            self.0.at,
            self.addresses().1,
        )
    }
}

/// Opt in only. Exhaustion, mapping refusal or an oversized request leaves
/// the old scratch allocator available, without waiting for other lists.
pub(super) fn take(len: u64) -> Option<Reservation> {
    take_aligned(len.max(1), ALIGN)
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch_enabled(std::env::var_os("VICTORY_HOST_UPLOAD_RING")))
}

fn switch_enabled(value: Option<std::ffi::OsString>) -> bool {
    value.is_some_and(|v| v == "1")
}

#[cfg(test)]
pub(super) fn switch_enabled_for_test(value: Option<std::ffi::OsString>) -> bool {
    switch_enabled(value)
}

/// A CBV can outlive the recording. When the shared ring cannot supply
/// its range, use one independently owned native upload buffer, with the
/// same reservation contract. Unlike list scratch chunks, the buffer
/// cannot be handed to a different recording while a slot still holds it.
pub(super) fn take_constant(len: u64) -> Option<Reservation> {
    if !enabled() || !(1..=65536).contains(&len) {
        return None;
    }
    let bytes = len.checked_next_multiple_of(ALIGN)?;
    if let Some(range) = take(len) {
        COUNTS[0].fetch_add(1, Ordering::Relaxed);
        return Some(range);
    }
    // Use bounded additional segments of the SAME range allocator before
    // allocating a dedicated resource for every small constant. A live
    // descriptor/list lease prevents reuse even after its list resets.
    static OVERFLOW: Mutex<Vec<Arc<Ring<Mapped>>>> = Mutex::new(Vec::new());
    {
        let mut blocks = OVERFLOW.lock().unwrap_or_else(|e| e.into_inner());
        for block in blocks.iter() {
            if let Some(range) = block.take(bytes, ALIGN) {
                COUNTS[1].fetch_add(1, Ordering::Relaxed);
                return Some(Reservation(range));
            }
        }
        if blocks.len() < OVERFLOW_LIMIT
            && let Some(block) = mapped_ring(OVERFLOW_BYTES, "host constant ring overflow")
            && let Some(range) = block.take(bytes, ALIGN)
        {
            blocks.push(block);
            COUNTS[1].fetch_add(1, Ordering::Relaxed);
            COUNTS[2].fetch_add(1, Ordering::Relaxed);
            return Some(Reservation(range));
        }
    }
    let result = mapped_ring(bytes, "constant upload pressure fallback")
        .and_then(|block| block.take(bytes, ALIGN)).map(Reservation);
    COUNTS[if result.is_some() { 3 } else { 4 }].fetch_add(1, Ordering::Relaxed);
    result
}

fn mapped_ring(bytes: u64, label: &'static str) -> Option<Arc<Ring<Mapped>>> {
        let (buffer, data) = super::host()?.upload_buffer(bytes)?;
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let cpu = data as usize;
        if cpu == 0 || gpu == 0 || !gpu.is_multiple_of(ALIGN)
            || cpu.checked_add(bytes as usize).is_none()
            || gpu.checked_add(bytes).is_none()
        {
            return None;
        }
        super::name(&buffer, || label.into());
        Some(Ring::new(Mapped { _buffer: buffer, cpu, gpu }, bytes))
}

/// Copyable texture footprints require 512-byte offsets; ordinary
/// constants need only 256. Both share the same recording ownership.
pub(super) fn take_aligned(len: u64, align: u64) -> Option<Reservation> {
    if !matches!(align, 256 | 512) || len == 0 {
        return None;
    }
    if !enabled() {
        return None;
    }
    let bytes = len.checked_next_multiple_of(align)?;
    if bytes > CAPACITY {
        return None;
    }
    let ring = RING
        .get_or_init(|| {
            let (buffer, data) = super::host()?.upload_buffer(CAPACITY)?;
            // SAFETY: a live buffer, retained by the ring.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let cpu = data as usize;
            if cpu == 0
                || gpu == 0
                || !cpu.is_multiple_of(ALIGN as usize)
                || !gpu.is_multiple_of(ALIGN)
                || cpu.checked_add(CAPACITY as usize).is_none()
                || gpu.checked_add(CAPACITY).is_none()
            {
                return None;
            }
            super::name(&buffer, || "shared host upload ring".into());
            Some(Ring::new(
                Mapped {
                    _buffer: buffer,
                    cpu,
                    gpu,
                },
                CAPACITY,
            ))
        })
        .as_ref()?;
    ring.take(bytes, align).map(Reservation)
}

/// Reuse only already committed storage. A strict submission must not
/// initialize the shared ring under the ordinary allocation policy.
pub(super) fn take_aligned_existing(len: u64, align: u64) -> Option<Reservation> {
    if !enabled() || !matches!(align, 256 | 512) { return None; }
    take_existing(&RING, len, align).map(Reservation)
}

fn take_existing<T>(ring: &OnceLock<Option<Arc<Ring<T>>>>, len: u64, align: u64) -> Option<Lease<T>> {
    ring.get()?.as_ref()?.take(len.checked_next_multiple_of(align)?, align)
}

#[test]
fn cpu_b199_strict_upload_ring_reuse_never_initializes_or_overlaps() {
    let ring = OnceLock::<Option<Arc<Ring<()>>>>::new();
    assert!(take_existing(&ring, 512, 512).is_none());
    assert!(ring.get().is_none());
    assert!(ring.set(Some(Ring::new((), 1024))).is_ok());
    let first = take_existing(&ring, 1, 512).unwrap();
    let second = take_existing(&ring, 512, 512).unwrap();
    assert_eq!((first.at, first.bytes, second.at, second.bytes), (0, 512, 512, 512));
    assert!(take_existing(&ring, 1, 512).is_none());
    drop(first);
    assert_eq!(take_existing(&ring, 512, 512).unwrap().at, 0);
    assert!(take_existing(&ring, u64::MAX, 512).is_none());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_b180_reserved_copy_recycles_exact_ring_while_ordinary_pin_lives() {
        use crate::texture::ahead::take_reserved_copy_source;
        let ring = Ring::new((), 1024);
        // Actual range allocator, not a mock free counter: one ordinary
        // replayable reservation and one exclusive frozen COPY range.
        let ordinary = Arc::new(ring.take(512, 512).unwrap());
        let copy = Arc::new(Mutex::new(Some(ring.take(512, 512).unwrap())));
        let list_pin = copy.clone();
        let transfer_pin = copy.clone();
        let at = copy.lock().unwrap().as_ref().unwrap().at;
        for (signalled, mapped, copied) in [(false, 1, 1), (true, 0, 1),
            (true, 1, 0), (true, 1, u64::MAX), (true, 2, 1)] {
            assert!(take_reserved_copy_source(&transfer_pin, signalled, || (mapped, copied)).is_none());
            assert!(ring.take(512, 512).is_none());
        }
        let held = copy.lock().unwrap();
        assert!(take_reserved_copy_source(&transfer_pin, true, || (1, 1)).is_none());
        drop(held);
        drop(take_reserved_copy_source(&transfer_pin, true, || (1, 1)).unwrap());
        assert!(list_pin.lock().unwrap().is_none());
        let reused = ring.take(512, 512).unwrap();
        assert_eq!(reused.at, at);
        assert!(take_reserved_copy_source(&copy, true, || (1, 1)).is_none());
        assert!(ring.take(512, 512).is_none());
        drop(ordinary);
        assert_ne!(ring.take(512, 512).unwrap().at, at);
        drop(reused);
        assert_eq!(ring.state.lock().unwrap().occupied, 0);
    }

    #[test]
    fn cpu_b180_frozen_direct_fallback_pin_preserves_independent_replay_ranges() {
        let ring = Ring::new((), 1024);
        // Each fresh occurrence freezes a new source; the recorded
        // intent contains no old frozen range. Direct-only fallback is
        // never entered into the independent COPY retirement registry.
        let first = Arc::new(Mutex::new(Some(ring.take(512, 512).unwrap())));
        let retained = first.clone();
        drop(first);
        let second = Arc::new(Mutex::new(Some(ring.take(512, 512).unwrap())));
        assert_ne!(retained.lock().unwrap().as_ref().unwrap().at,
            second.lock().unwrap().as_ref().unwrap().at);
        assert!(ring.take(512, 512).is_none());
        drop(second);
        assert_eq!(ring.state.lock().unwrap().occupied, 512);
        drop(retained);
        assert_eq!(ring.state.lock().unwrap().occupied, 0);
    }

    #[test]
    fn shared_range_survives_until_last_owner() {
        let ring = Ring::new((), 1024);
        let recording = Arc::new(ring.take(1024, 256).unwrap());
        let slot = recording.clone();
        drop(recording);
        assert!(ring.take(1, 256).is_none());
        drop(slot);
        assert!(ring.take(1024, 256).is_some());
    }

    #[test]
    #[ignore = "requires D3D12; VICTORY_HOST_UPLOAD_RING=1 and VICTORY_BURY_LAG=0"]
    fn descriptor_slot_retains_ring_range_after_recording_reset() {
        use crate::descriptor::host::HostHeap;
        let host = super::super::host().expect("D3D12 required");
        let heap = HostHeap::new(false, 4).expect("descriptor heap");
        let index = heap.dynamic(1).expect("dynamic slot");
        let list = host.new_list().unwrap();
        let (buffer, gpu, data, owner) = list.scratch_held(256).unwrap();
        let owner = owner.expect("ring must be enabled");
        let ring = owner.0.ring.clone();
        let at = owner.0.at;
        unsafe { data.write_bytes(0x69, 256) };
        heap.constant_at_with_upload(index, &buffer, gpu, 256, Some(owner));
        // Close and complete an actual GPU copy before resetting the list.
        let read = host.read_back_buffer(256).unwrap();
        unsafe { list.list.CopyBufferRegion(&read, 0, &buffer, at, 256) };
        list.close();
        host.execute_sync_internal(&list);
        unsafe {
            let mut mapped = std::ptr::null_mut();
            read.Map(0, None, Some(&mut mapped)).unwrap();
            assert!(
                std::slice::from_raw_parts(mapped.cast::<u8>(), 256)
                    .iter()
                    .all(|&b| b == 0x69)
            );
            read.Unmap(0, None);
        }
        list.reset();
        assert!(ring.state.lock().unwrap().live.contains_key(&at));
        // The same native buffer, different range. COM identity alone
        // must not preserve the old reservation or lose the new one.
        let (b2, g2, _, owner2) = list.scratch_held(256).unwrap();
        let owner2 = owner2.unwrap();
        let at2 = owner2.0.at;
        assert_eq!(buffer, b2);
        assert_ne!(at, at2);
        heap.constant_at_with_upload(index, &b2, g2, 256, Some(owner2));
        assert!(!ring.state.lock().unwrap().live.contains_key(&at));
        list.close();
        host.execute_sync_internal(&list);
        list.reset();
        assert!(ring.state.lock().unwrap().live.contains_key(&at2));
        heap.release(heap.id(), index, 1);
        assert!(!ring.state.lock().unwrap().live.contains_key(&at2));
        heap.make_null(index);
        assert!(ring.state.lock().unwrap().live.is_empty());
        assert!(ring.take(CAPACITY, ALIGN).is_some());
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Exercise the actual dynamic CBV with a shader rather than copying
    /// the backing buffer directly. Two separately owned ranges share the
    /// native buffer; releasing one slot cannot affect the other.
    #[test]
    #[ignore = "requires D3D12; ring and slot holds on, bury lag zero"]
    fn dynamic_constant_slots_shader_read_and_release() {
        use crate::descriptor::host::HostHeap;
        use windows::Win32::Graphics::Direct3D::{Fxc::D3DCompile, ID3DBlob};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::s;
        const SOURCE: &str = "#define RS \"DescriptorTable(CBV(b0)),UAV(u0)\"\ncbuffer C : register(b0) { uint4 value; };\nRWByteAddressBuffer output : register(u0);\n[RootSignature(RS)]\n[numthreads(1,1,1)] void main() { output.Store4(0,value); }";
        let host = super::super::host().expect("D3D12 required");
        let heap = HostHeap::new(false, 4).unwrap();
        let list = host.new_list().unwrap();
        let first = heap.dynamic(2).unwrap();
        let mut owned = Vec::new();
        for (index, value) in [
            (first, [1u32, 23, 456, 7890]),
            (first + 1, [42, 99, 0xfeed, 0x12345678]),
        ] {
            let (buffer, gpu, data, owner) = list.scratch_held(256).unwrap();
            let owner = owner.expect("shared constant path");
            unsafe {
                data.write_bytes(0, 256);
                std::ptr::copy_nonoverlapping(value.as_ptr(), data.cast::<u32>(), 4);
            }
            owned.push((owner.0.ring.clone(), owner.0.at, buffer.clone(), value));
            heap.constant_at_with_upload(index, &buffer, gpu, 256, Some(owner));
        }
        assert_eq!(owned[0].2, owned[1].2);
        assert_ne!(owned[0].1, owned[1].1);
        let mut code: Option<ID3DBlob> = None;
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            D3DCompile(
                SOURCE.as_ptr().cast(),
                SOURCE.len(),
                s!("ring-test"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )
            .unwrap();
            let code = code.unwrap();
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, bytes).unwrap();
            let pso = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            (root, pso)
        };
        let read = host.read_back_buffer(32).unwrap();
        let words = [host.uav_buffer(256).unwrap(), host.uav_buffer(256).unwrap()];
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            for (i, buffer) in words.iter().enumerate() {
                list.list.ResourceBarrier(&[super::super::transition(
                    buffer,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                list.list
                    .SetComputeRootDescriptorTable(0, heap.gpu_handle(first + i as u32));
                list.list
                    .SetComputeRootUnorderedAccessView(1, buffer.GetGPUVirtualAddress());
                list.list.Dispatch(1, 1, 1);
                list.list.ResourceBarrier(&[super::super::transition(
                    buffer,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.list
                    .CopyBufferRegion(&read, i as u64 * 16, buffer, 0, 16);
            }
        }
        list.close();
        host.execute_sync_internal(&list);
        unsafe {
            let mut mapped = std::ptr::null_mut();
            read.Map(0, None, Some(&mut mapped)).unwrap();
            let output = std::slice::from_raw_parts(mapped.cast::<u32>(), 8);
            assert_eq!(&output[..4], &owned[0].3);
            assert_eq!(&output[4..], &owned[1].3);
            read.Unmap(0, None);
        }
        let ring = &owned[0].0;
        heap.release(heap.id().wrapping_add(1), first, 2);
        assert_eq!(ring.state.lock().unwrap().live.len(), 2);
        heap.release(heap.id(), first, 1);
        // List still holds both allocations until reset.
        assert_eq!(ring.state.lock().unwrap().live.len(), 2);
        list.reset();
        assert!(!ring.state.lock().unwrap().live.contains_key(&owned[0].1));
        assert!(ring.state.lock().unwrap().live.contains_key(&owned[1].1));
        heap.release(heap.id(), first + 1, 1);
        assert!(ring.state.lock().unwrap().live.is_empty());
        assert!(ring.take(CAPACITY, ALIGN).is_some());
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        eprintln!("8 shader output words matched; both ranges reclaimed");
    }

    #[test]
    fn constants_and_texture_footprints_share_aligned_nonoverlapping_ranges() {
        let ring = Ring::new((), 2048);
        let a = ring.take(256, 256).unwrap();
        let b = ring.take(512, 512).unwrap();
        let c = ring.take(256, 256).unwrap();
        let d = ring.take(512, 512).unwrap();
        assert_eq!((a.at, b.at, c.at, d.at), (0, 512, 1024, 1536));
        assert!(ring.take(512, 512).is_none());
        drop(b);
        assert_eq!(ring.take(512, 512).unwrap().at, 512);
        assert!(take_aligned(0, 512).is_none());
        assert!(take_aligned(1, 128).is_none());
    }

    /// A full shared ring must not force a descriptor to refer to scratch
    /// storage that another recording can overwrite on reset.
    #[test]
    #[ignore = "physical D3D12; ring and slot holds on, bury lag zero"]
    fn constant_pressure_retains_fallback_across_submissions() {
        use crate::descriptor::host::HostHeap;
        use windows::Win32::Graphics::Direct3D::{Fxc::D3DCompile, ID3DBlob};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::s;
        let host = super::super::host().expect("D3D12 required");
        let pressure = host.new_list().unwrap();
        let (shared, _) = pressure.scratch(CAPACITY).unwrap();
        let recording = host.new_list().unwrap();
        let heap = HostHeap::new(false, 4).unwrap();
        let first = heap.dynamic(2).unwrap();
        let values = [[11u32, 22, 33, 44], [55, 66, 77, 88]];
        let mut allocations = Vec::new();
        let mut buffers = Vec::new();
        for (i, value) in values.iter().enumerate() {
            let (buffer, gpu, data, owner) = recording.scratch_held(480).unwrap();
            let owner = owner.expect("pressure fallback must retain its range");
            assert_eq!(gpu % 256, 0);
            assert_ne!(gpu, shared);
            assert_eq!(owner.bytes(), 512);
            unsafe {
                data.write_bytes(0, 512);
                std::ptr::copy_nonoverlapping(value.as_ptr(), data.cast::<u32>(), 4);
            }
            allocations.push(Arc::downgrade(&owner));
            buffers.push(buffer.clone());
            heap.constant_at_with_upload(first + i as u32, &buffer, gpu, 480, Some(owner));
        }
        assert_eq!(buffers[0], buffers[1], "small overflow reservations should share one native allocation");
        recording.close();
        host.execute_sync_internal(&recording);
        recording.reset();
        assert!(allocations.iter().all(|r| r.upgrade().is_some()));
        // Reuse ordinary scratch while both descriptor slots remain live.
        for i in 0..16 {
            let (gpu, data) = recording.scratch(512).unwrap();
            assert_ne!(gpu, shared);
            unsafe { data.write_bytes(i, 512) };
            recording.close();
            host.execute_sync_internal(&recording);
            recording.reset();
        }
        const SOURCE: &str = "#define RS \"DescriptorTable(CBV(b0)),UAV(u0)\"\ncbuffer C:register(b0){uint4 value;}\nRWByteAddressBuffer output:register(u0);\n[RootSignature(RS)] [numthreads(1,1,1)] void main(){output.Store4(0,value);}";
        let mut code: Option<ID3DBlob> = None;
        unsafe {
            D3DCompile(SOURCE.as_ptr().cast(), SOURCE.len(), s!("pressure"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None).unwrap();
            let code = code.unwrap();
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, bytes).unwrap();
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            }).unwrap();
            let read = host.read_back_buffer(32).unwrap();
            let output = host.uav_buffer(256).unwrap();
            recording.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            recording.list.SetComputeRootSignature(&root);
            recording.list.SetPipelineState(&pso);
            for i in 0..2 {
                recording.list.ResourceBarrier(&[super::super::transition(&output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                recording.list.SetComputeRootDescriptorTable(0, heap.gpu_handle(first + i));
                recording.list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
                recording.list.Dispatch(1, 1, 1);
                recording.list.ResourceBarrier(&[super::super::transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                recording.list.CopyBufferRegion(&read, u64::from(i) * 16, &output, 0, 16);
                recording.list.ResourceBarrier(&[super::super::transition(&output, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
            }
            recording.close();
            for _ in 0..16 {
                host.execute_sync_internal(&recording);
                let mut mapped = std::ptr::null_mut();
                read.Map(0, None, Some(&mut mapped)).unwrap();
                assert_eq!(std::slice::from_raw_parts(mapped.cast::<u32>(), 8), values.as_flattened());
                read.Unmap(0, None);
            }
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
        recording.reset();
        heap.release(heap.id(), first, 1);
        assert!(allocations[0].upgrade().is_none());
        assert!(allocations[1].upgrade().is_some());
        heap.release(heap.id(), first + 1, 1);
        assert!(allocations[1].upgrade().is_none());
        pressure.close();
        pressure.reset();
        let (again, _) = recording.scratch(CAPACITY).unwrap();
        assert_eq!(again, shared);
        recording.close();
        eprintln!("128 shader words matched over 16 pressured submissions; both fallbacks released");
    }

    #[test]
    fn alignment_cannot_skip_a_live_successor() {
        let state = State {
            cursor: 0,
            occupied: 768,
            live: BTreeMap::from([(0, 256), (256, 768)]),
        };
        assert_eq!(state.gap(0, 2048, 512, 512), Some(1024));
        assert_eq!(state.gap(0, 1024, 512, 512), None);
    }

    #[test]
    #[ignore = "requires D3D12; run with the upload ring both on and off"]
    fn texture_zeroing_uses_correct_shared_footprints() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let host = super::super::host().expect("D3D12 required");
        let list = host.new_list().unwrap();
        // Force a nonzero texture offset in the shared ring.
        let (_, scratch) = list.scratch(256).unwrap();
        unsafe { scratch.write_bytes(0x3c, 256) };
        let (upload, base, data) = list.copy_upload(host, 1024).unwrap();
        assert!(base.is_multiple_of(512));
        let enabled = std::env::var_os("VICTORY_HOST_UPLOAD_RING").is_some_and(|v| v == "1")
            && super::super::card_steps::stage() <= 1;
        if enabled {
            assert_ne!(base, 0);
            assert_eq!(list.scratch.lock().unwrap().ring.len(), 2);
        } else {
            assert_eq!(base, 0);
        }
        unsafe { data.write_bytes(0x7b, 1024) };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut texture: Option<ID3D12Resource> = None;
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut texture,
                )
                .unwrap();
        }
        let texture = texture.unwrap();
        let before = host.read_back_buffer(1024).unwrap();
        let after = host.read_back_buffer(1024).unwrap();
        let sub = D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(&texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, at| D3D12_TEXTURE_COPY_LOCATION {
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: at,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let transition = super::super::transition;
        let dst = D3D12_RESOURCE_STATE_COPY_DEST;
        let src = D3D12_RESOURCE_STATE_COPY_SOURCE;
        // First prove the nonzero upload reaches the texture, then zero
        // through the real production path and read it back again.
        unsafe {
            list.list
                .CopyTextureRegion(&sub, 0, 0, 0, &rows(&upload, base), None);
            list.list.ResourceBarrier(&[transition(&texture, dst, src)]);
            list.list
                .CopyTextureRegion(&rows(&before, 0), 0, 0, 0, &sub, None);
            list.list.ResourceBarrier(&[transition(&texture, src, dst)]);
        }
        assert_eq!(crate::texture::zeros_native(&list, host, &texture), Some(1));
        if enabled {
            assert_eq!(list.scratch.lock().unwrap().ring.len(), 3);
        }
        unsafe {
            list.list.ResourceBarrier(&[transition(&texture, dst, src)]);
            list.list
                .CopyTextureRegion(&rows(&after, 0), 0, 0, 0, &sub, None);
        }
        list.close();
        host.execute_sync_internal(&list);
        for (read, expected) in [(before, 0x7b), (after, 0)] {
            unsafe {
                let mut mapped = std::ptr::null_mut();
                read.Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
                let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(), 1024);
                for row in 0..4 {
                    assert!(
                        bytes[row * 256..row * 256 + 16]
                            .iter()
                            .all(|&b| b == expected)
                    );
                }
                read.Unmap(0, None);
            }
        }
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        eprintln!("shared={enabled}, copy offset={base}, 128 texel bytes matched");
        list.reset();
    }

    #[test]
    fn aligned_reservations_wrap_only_into_free_memory() {
        let r = Ring::new((), 1024);
        let a = r.take(200, 256).unwrap();
        let b = r.take(400, 256).unwrap();
        let c = r.take(100, 128).unwrap();
        assert_eq!((a.at, b.at, c.at), (0, 256, 768));
        assert!(r.take(256, 256).is_none());
        drop(a);
        let d = r.take(256, 256).unwrap();
        assert_eq!(d.at, 0);
        assert!(r.take(1, 256).is_none());
        drop((b, c, d));
        assert_eq!(r.take(1024, 256).unwrap().at, 0);
    }

    #[test]
    fn invalid_and_exhausted_requests_do_not_change_live_ranges() {
        let r = Ring::new((), 512);
        let a = r.take(512, 1).unwrap();
        for (bytes, align) in [(0, 1), (1, 0), (1, 3), (513, 1), (u64::MAX, 256), (1, 1)] {
            assert!(r.take(bytes, align).is_none());
        }
        assert_eq!(r.state.lock().unwrap().live, BTreeMap::from([(0, 512)]));
        drop(a);
        assert!(r.state.lock().unwrap().live.is_empty());
        assert!(r.take(512, 256).is_some());
    }

    #[test]
    fn recording_ownership_not_submission_order_controls_reuse() {
        let r = Ring::new((), 1024);
        // A list still being recorded, one submitted, one later completed.
        let recording = vec![r.take(256, 256).unwrap()];
        let flight = vec![r.take(256, 256).unwrap()];
        let completed = vec![r.take(512, 256).unwrap()];
        assert!(r.take(1, 1).is_none());
        drop(completed);
        let next = r.take(512, 256).unwrap();
        assert_eq!(next.at, 512);
        assert!(r.take(256, 256).is_none());
        drop(recording); // abandoned recording
        assert_eq!(r.take(256, 256).unwrap().at, 0);
        drop(flight); // existing host completion/reset contract
        drop(next);
        assert!(r.take(1024, 256).is_some());
    }

    #[test]
    fn reservations_from_recording_threads_never_overlap() {
        let r = Ring::new((), 8 * 256);
        let held = std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..8)
                .map(|_| {
                    let r = r.clone();
                    scope.spawn(move || r.take(256, 256).unwrap())
                })
                .collect();
            jobs.into_iter()
                .map(|j| j.join().unwrap())
                .collect::<Vec<_>>()
        });
        let mut starts: Vec<_> = held.iter().map(|r| r.at).collect();
        starts.sort_unstable();
        assert_eq!(starts, (0..8).map(|n| n * 256).collect::<Vec<_>>());
        assert!(r.take(1, 1).is_none());
        drop(held);
        assert!(r.take(8 * 256, 256).is_some());
    }

    /// Run explicitly on a real D3D12 device; no title data is required.
    #[test]
    #[ignore = "requires D3D12 and VICTORY_HOST_UPLOAD_RING=1"]
    fn actual_list_scratch_is_read_by_gpu_and_reused_after_completion() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RANGE;
        assert_eq!(
            std::env::var("VICTORY_HOST_UPLOAD_RING").as_deref(),
            Ok("1")
        );
        let host = super::super::host().expect("D3D12 device required");
        let adapter = host.adapter.as_ref().expect("named D3D12 adapter");
        // SAFETY: plain query of the live adapter.
        let desc = unsafe { adapter.GetDesc1().unwrap() };
        eprintln!(
            "adapter vendor={:#x}, device={:#x}, {}",
            desc.VendorId,
            desc.DeviceId,
            String::from_utf16_lossy(&desc.Description).trim_end_matches('\0')
        );
        let list = host.new_list().expect("host list");
        let (gpu, ptr) = list.scratch(256).expect("ring allocation");
        let (buffer, offset, ring) = {
            let scratch = list.scratch.lock().unwrap();
            assert_eq!(scratch.ring.len(), 1, "must use the new path");
            assert!(scratch.chunks.is_empty());
            let lease = &scratch.ring[0].0;
            assert_eq!(gpu, lease.ring.backing.gpu + lease.at);
            (
                lease.ring.backing._buffer.clone(),
                lease.at,
                lease.ring.clone(),
            )
        };
        let second = host.new_list().unwrap();
        let (other_gpu, other) = second.scratch(256).unwrap();
        assert_ne!(gpu, other_gpu);
        let read = host.read_back_buffer(256).unwrap();
        // SAFETY: distinct list-owned mapped spans, and live D3D12 resources.
        unsafe {
            ptr.write_bytes(0x5a, 256);
            other.write_bytes(0xc3, 256);
            list.list.CopyBufferRegion(&read, 0, &buffer, offset, 256);
        }
        list.close();
        host.execute_sync_internal(&list);
        // SAFETY: execution completed, readback buffer contains 256 bytes.
        unsafe {
            let mut data = std::ptr::null_mut();
            read.Map(
                0,
                Some(&D3D12_RANGE { Begin: 0, End: 256 }),
                Some(&mut data),
            )
            .unwrap();
            assert!(
                std::slice::from_raw_parts(data.cast::<u8>(), 256)
                    .iter()
                    .all(|&b| b == 0x5a)
            );
            read.Unmap(0, None);
        }
        assert_eq!(ring.state.lock().unwrap().live.len(), 2);
        list.reset();
        assert_eq!(ring.state.lock().unwrap().live.len(), 1);
        assert!(ring.take(CAPACITY, ALIGN).is_none());
        drop(second);
        let whole = ring
            .take(CAPACITY, ALIGN)
            .expect("all old reservations returned");
        let fallback = host.new_list().unwrap();
        assert!(fallback.scratch(256).is_some(), "full ring falls back");
        {
            let scratch = fallback.scratch.lock().unwrap();
            assert!(scratch.ring.is_empty());
            assert_eq!(scratch.chunks.len(), 1);
        }
        drop(whole);
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}
