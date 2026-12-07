//! Exact destination ownership of ordinary texture-to-buffer CPU callbacks.
use super::{ExactDestination, ReadbackMap, Ticket, TICKETS, track_range};
use crate::object::This;
use std::sync::{Arc, atomic::Ordering};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

pub(super) struct ResourceOwner(usize);
impl ResourceOwner {
    pub(super) fn pin(resource: This) -> Option<Self> {
        if resource.is_null() || !unsafe { crate::object::try_add_live_ref(resource) } { return None; }
        Some(Self(resource as usize))
    }
}
impl Drop for ResourceOwner {
    fn drop(&mut self) { crate::resource::resource_release(self.0 as This); }
}

#[derive(Clone, Copy)]
struct Rows {
    row: usize,
    rows: usize,
    pitch: usize,
    source_pitch: usize,
    extent: usize,
    source_extent: usize,
}

impl Rows {
    fn new([row, rows, pitch]: [usize; 3]) -> Option<Self> {
        if row == 0 || rows == 0 || pitch < row { return None; }
        Self::legacy([row, rows, pitch])
    }

    fn legacy([row, rows, pitch]: [usize; 3]) -> Option<Self> {
        let source_pitch = row.checked_next_multiple_of(256)?;
        let extent = rows.checked_sub(1)?.checked_mul(pitch)?.checked_add(row)?;
        let source_extent = rows.checked_sub(1)?.checked_mul(source_pitch)?.checked_add(row)?;
        (source_extent <= isize::MAX as usize).then_some(Self {
            row, rows, pitch, source_pitch, extent, source_extent
        })
    }
}

/// A recorded destination, independent of the title's reference. The
/// ticket covers the exact envelope (not a new lookup by address at land).
struct BufferTarget {
    _owner: ResourceOwner,
    ticket: Arc<Ticket>,
    destination: ExactDestination,
    rows: Rows,
}

impl BufferTarget {
    fn new(resource: This, offset: u64, shape: [usize; 3]) -> Option<Self> {
        let rows = Rows::new(shape)?;
        // The command caller supplies a live explicit Resource, not a VA
        // binding or an unowned address from a descriptor.
        let owner = ResourceOwner::pin(resource)?;
        let (data, size) = crate::resource::buffer_bytes(resource)?;
        let base = data as usize;
        let at = base.checked_add(usize::try_from(offset).ok()?)?;
        let end = at.checked_add(rows.extent)?;
        if base == 0 || offset.checked_add(rows.extent as u64)? > size { return None; }
        // Register before native commands are emitted, with the mapping
        // stable. Never wait for a remapping writer under a list lock.
        let mapping = crate::watch::title_memory_reading_now()?;
        let destination = ExactDestination::capture(at, rows.extent, &mapping)?;
        let ticket = track_range(resource as usize, base, at, end);
        drop(mapping);
        Some(Self { _owner: owner, ticket, destination, rows })
    }

    fn range(&self) -> (usize, usize) { (self.ticket.at, self.ticket.end) }

    fn fits_source(&self, size: u64) -> bool { self.rows.source_extent as u64 <= size }

    fn current(&self, mapping: &crate::watch::Reading) -> bool {
        self.destination.current(&self.ticket, mapping)
    }

    fn publish<G>(&self, source: &[u8], prepare: impl FnOnce(usize, usize) -> G) -> bool {
        if source.len() < self.rows.source_extent { return false; }
        // Check before guard publication, then again after it: guard
        // publication may materialize or race a change of title mapping.
        {
            let Some(mapping) = crate::watch::title_memory_reading_now() else { return false; };
            let Ok(_tickets) = TICKETS.try_lock() else { return false; };
            if !self.current(&mapping) { return false; }
        }
        let write = prepare(self.ticket.at, self.rows.extent);
        let landed = {
            let Some(mapping) = crate::watch::title_memory_reading_now() else { return false; };
            let Ok(_tickets) = TICKETS.try_lock() else { return false; };
            if !self.current(&mapping) { return false; }
            // No user-mode access, materialization, or retry outside the
            // identity lease. Padding in either footprint stays untouched.
            (0..self.rows.rows).all(|line| {
                let offset = line * self.rows.source_pitch;
                crate::host::write_private_landing(&mapping,
                    self.ticket.at + line * self.rows.pitch, &source[offset..offset + self.rows.row])
            })
        };
        drop(write);
        landed
    }
}

/// The real native destination must agree with registered backing for
/// each committed run. A logical placeholder or unknown mapped page
/// cannot authorize a write. Called under the mapping read lease.
pub(crate) fn native_destination(at: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_PRIVATE, MEM_MAPPED,
        MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualQuery};
    let Some(end) = at.checked_add(len).filter(|&end| end > at) else { return false; };
    let mut cursor = at;
    while cursor < end {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(cursor as *const _, &mut info, size_of_val(&info)) }
            != size_of_val(&info) || info.State != MEM_COMMIT
            || !matches!(info.Type, MEM_PRIVATE | MEM_MAPPED)
            || !matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE)
            || info.BaseAddress as usize > cursor { return false; }
        let Some(stop) = (info.BaseAddress as usize).checked_add(info.RegionSize)
            .filter(|&stop| stop > cursor) else { return false; };
        let stop = stop.min(end);
        if !crate::inplace::capture_native_backing(cursor, stop - cursor, info.Type == MEM_MAPPED) {
            return false;
        }
        cursor = stop;
    }
    true
}

/// Selection is made once, at recording, never after a failed proof or
/// landing. Keep the ordinary compatibility route when ordered memory
/// is disabled; a failed exact ticket cannot turn into a raw address.
pub(crate) struct BufferDestination(Destination);

enum Destination {
    Legacy { at: usize, rows: Rows, _owner: ResourceOwner },
    Exact(BufferTarget),
}

impl BufferDestination {
    pub(crate) fn for_recording(resource: This, offset: u64, shape: [usize; 3]) -> Option<Self> {
        Self::select(resource, offset, shape, crate::resource::native_title_used()
            || crate::port::ordering() || crate::port::ordering_used() || crate::queue::strict_wait_evidence())
    }

    fn select(resource: This, offset: u64, shape: [usize; 3], ordered: bool) -> Option<Self> {
        if ordered {
            return BufferTarget::new(resource, offset, shape).map(|target| Self(Destination::Exact(target)));
        }
        // Ordinary compatibility retains the actual explicit Resource,
        // even if its title reference disappears before the recording
        // executes. It still uses the original mapping/write semantics.
        let rows = Rows::legacy(shape)?;
        let owner = ResourceOwner::pin(resource)?;
        let (data, size) = crate::resource::buffer_bytes(resource)?;
        if offset.checked_add(rows.extent as u64)? > size { return None; }
        let at = (data as usize).checked_add(usize::try_from(offset).ok()?)?;
        at.checked_add(rows.extent)?;
        Some(Self(Destination::Legacy { at, rows, _owner: owner }))
    }

    pub(crate) fn exact(&self) -> bool { matches!(&self.0, Destination::Exact(_)) }

    pub(crate) fn range(&self) -> (usize, usize) {
        match &self.0 {
            Destination::Legacy { at, rows, .. } => (*at, *at + rows.extent),
            Destination::Exact(target) => target.range(),
        }
    }

    fn rows(&self) -> Rows {
        match &self.0 {
            Destination::Legacy { rows, .. } => *rows,
            Destination::Exact(target) => target.rows,
        }
    }

    pub(crate) fn fits_source(&self, size: u64) -> bool {
        match &self.0 {
            Destination::Legacy { .. } => true,
            Destination::Exact(target) => target.fits_source(size),
        }
    }

    fn publish(&self, source: &[u8]) -> bool {
        match &self.0 {
            Destination::Exact(target) => target.publish(source, crate::watch::kernel_writing),
            Destination::Legacy { at, rows, .. } => {
                if source.len() < rows.source_extent { return false; }
                // Keep the compatibility address semantics, but make
                // these actual writes visible to sparse source receipts.
                let _producer = crate::inplace::begin_virtual_write(*at, rows.extent);
                // SAFETY: the recording pins the explicit Resource and
                // checked its full pitched extent. Non-owning external
                // address resources still require the compatibility
                // caller's mapping lifetime contract.
                unsafe {
                    for line in 0..rows.rows {
                        std::ptr::copy_nonoverlapping(source.as_ptr().add(line * rows.source_pitch),
                            (*at as *mut u8).add(line * rows.pitch), rows.row);
                    }
                }
                true
            }
        }
    }
}

pub(crate) struct BufferBack {
    buffer: ID3D12Resource,
    target: BufferDestination,
    // The command's original native source, retained through landing.
    _source: Option<Arc<crate::resource::HostTexture>>,
}

impl BufferBack {
    pub(crate) fn new(buffer: ID3D12Resource, target: BufferDestination, source: Arc<crate::resource::HostTexture>) -> Self {
        let _source = target.exact().then_some(source);
        Self { buffer, target, _source }
    }

    pub(crate) fn range(&self) -> (usize, usize) { self.target.range() }

    pub(crate) fn exact_preflight(&self) -> bool {
        let Destination::Exact(target) = &self.target.0 else { return false; };
        let Some(mapping) = crate::watch::title_memory_reading_now() else { return false; };
        let Ok(_tickets) = TICKETS.try_lock() else { return false; };
        target.current(&mapping)
    }

    pub(crate) fn private_readback(&self) -> bool {
        matches!(&self.target.0, Destination::Exact(target) if target.destination.spans.is_empty())
    }

    pub(crate) fn land(&self) -> bool {
        let rows = self.target.rows();
        // The old ordinary callback skipped an unavailable Map. Never
        // introduce a fatal strict-publication failure into that route.
        let optional = !self.target.exact();
        let Ok(capacity) = usize::try_from(unsafe { self.buffer.GetDesc() }.Width) else { return optional; };
        if capacity < rows.source_extent { return optional; }
        let mut data = std::ptr::null_mut();
        if unsafe { self.buffer.Map(0, None, Some(&mut data)) }.is_err() { return optional; }
        let mapped = ReadbackMap { buffer: &self.buffer, data, capacity };
        if data.is_null() || data.addr().checked_add(rows.source_extent).is_none() { return optional; }
        let source = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), rows.source_extent) };
        let landed = self.target.publish(source);
        if landed && crate::host::walls_trace() && rows.rows == 1 && rows.row <= 96 {
            let values: Vec<_> = source[..rows.row].chunks_exact(4)
                .map(|word| f32::from_le_bytes(word.try_into().unwrap())).collect();
            tracing::info!(frame = crate::frame::current(),
                to = format_args!("{:#x}", self.target.range().0),
                bytes = rows.row, ?values, "walls trace: a read-back lands in title memory");
        }
        drop(mapped);
        landed || optional
    }
}

#[test]
fn cpu_b185_buffer_readback_retains_owner_and_publishes_exact_rows() {
    let resource = crate::resource::test_buffer(1024);
    let (data, _) = crate::resource::buffer_bytes(resource).unwrap();
    let at = data as usize;
    assert!(BufferTarget::new(resource, 1020, [4, 2, 8]).is_none());
    assert!(BufferTarget::new(resource, 16, [8, 2, 4]).is_none());
    assert!(BufferTarget::new(resource, 16, [4, usize::MAX, 8]).is_none());
    let target = BufferTarget::new(resource, 16, [4, 3, 8]).unwrap();
    assert_eq!(target.range(), (at + 16, at + 36));
    assert!(!target.fits_source(515));
    assert!(target.fits_source(516));
    // The recording, not the title's last reference, owns the destination.
    assert_eq!(crate::resource::resource_release(resource), 1);
    unsafe { data.write_bytes(0x91, 64); }
    let mut source = vec![0xff; 516];
    for line in 0..3 { source[line * 256..line * 256 + 4].fill(0x40 + line as u8); }
    assert!(!target.publish(&source[..515], |_, _| unreachable!()));
    assert!(target.publish(&source, crate::watch::kernel_writing));
    let actual = unsafe { std::slice::from_raw_parts(data, 64) };
    let mut expected = [0x91; 64];
    for line in 0..3 { expected[16 + line*8..20 + line*8].fill(0x40 + line as u8); }
    assert_eq!(actual, &expected);
    // Replacement at the buffer base invalidates an interior ticket.
    super::replaced(at);
    assert!(!target.publish(&source, |_, _| unreachable!()));
    drop(target);
    assert!(crate::shadow::registered_buffer_extent(resource as usize).is_none());
}

#[test]
fn cpu_b185_buffer_readback_refuses_recommitted_destination_after_prepare() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    };
    const P: usize = 65536;
    let raw = unsafe { VirtualAlloc(std::ptr::null(), P, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!raw.is_null());
    let at = raw as usize;
    let resource = crate::resource::test_address_buffer(at, P as u64);
    let target = BufferTarget::new(resource, 32, [8, 2, 16]).unwrap();
    assert_eq!(crate::resource::resource_release(resource), 1);
    let source = vec![0x73; 264];
    assert!(target.publish(&source, crate::watch::kernel_writing));
    assert!(!target.publish(&source, |at, len| {
        let guard = crate::watch::kernel_writing(at, len);
        let mut free = crate::watch::title_memory_preparing_free(raw as usize, P, MEM_DECOMMIT);
        assert_ne!(unsafe { VirtualFree(raw, P, MEM_DECOMMIT) }, 0);
        free.certify_private_free();
        drop(free);
        assert_eq!(unsafe { VirtualAlloc(raw, P, MEM_COMMIT, PAGE_READWRITE) }, raw);
        unsafe { raw.cast::<u8>().write_bytes(0x91, P); }
        guard
    }));
    assert!(!target.ticket.valid.load(Ordering::Acquire));
    assert!(unsafe { std::slice::from_raw_parts(raw.cast::<u8>(), P) }.iter().all(|&b| b == 0x91));
    drop(target);
    let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
    assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
    drop(free);
}

#[test]
fn cpu_b185_buffer_readback_compatibility_is_selected_before_proof() {
    let resource = crate::resource::test_buffer(1024);
    let (data, _) = crate::resource::buffer_bytes(resource).unwrap();
    let at = data as usize;
    let shape = [4, 2, 8];
    let mut source = vec![0xff; 260];
    source[..4].fill(0x42);
    source[256..].fill(0x43);
    unsafe { data.write_bytes(0x91, 64); }
    // Actual mapping writer contention prevents the ordered proof, but
    // never changes the ordinary callback's recording or publication.
    {
        let _change = crate::watch::title_memory_remapping();
        let legacy = BufferDestination::select(resource, 16, shape, false).unwrap();
        assert!(!legacy.exact());
        assert!(BufferDestination::select(resource, 16, shape, true).is_none());
        assert_eq!(legacy.range(), (at + 16, at + 28));
        assert!(legacy.publish(&source));
    }
    let actual = unsafe { std::slice::from_raw_parts(data, 64) };
    let mut expected = [0x91; 64];
    expected[16..20].fill(0x42);
    expected[24..28].fill(0x43);
    assert_eq!(actual, &expected);
    let before = crate::inplace::physical_source_read_receipt(at+16, 12).unwrap();
    let legacy = BufferDestination::select(resource, 16, shape, false).unwrap();
    assert!(legacy.publish(&source));
    assert!(!before.current());
    drop(legacy);
    let exact = BufferDestination::select(resource, 16, shape, true).unwrap();
    assert!(exact.exact());
    super::replaced(at);
    source.fill(0x77);
    assert!(!exact.publish(&source));
    assert_eq!(unsafe { std::slice::from_raw_parts(data, 64) }, &expected);
    // No compatibility path is inferred from exact ticket invalidation.
    assert!(exact.exact());
    assert_eq!(crate::resource::resource_release(resource), 1);
    drop(exact);
    assert!(crate::shadow::registered_buffer_extent(resource as usize).is_none());
}

#[test]
fn cpu_b190_legacy_buffer_readback_owns_recorded_destination_through_landing_or_abandonment() {
    for land in [false, true] {
        let resource = crate::resource::test_buffer(1024);
        let (data, _) = crate::resource::buffer_bytes(resource).unwrap();
        let at = data as usize;
        assert!(BufferDestination::select(resource, 1020, [4, 2, 8], false).is_none());
        let destination = BufferDestination::select(resource, 16, [4, 2, 8], false).unwrap();
        assert!(!destination.exact());
        assert_eq!(crate::resource::resource_release(resource), 1);
        assert_eq!(crate::shadow::registered_buffer_extent(resource as usize), Some((at as u64, 1024)));
        unsafe { data.write_bytes(0x91, 32); }
        if land {
            let mut source = vec![0; 260];
            source[..4].fill(0x42);
            source[256..].fill(0x43);
            assert!(destination.publish(&source));
            let mut expected = [0x91; 32];
            expected[16..20].fill(0x42);
            expected[24..28].fill(0x43);
            assert_eq!(unsafe { std::slice::from_raw_parts(data, 32) }, &expected);
        } else {
            assert_eq!(unsafe { std::slice::from_raw_parts(data, 32) }, &[0x91; 32]);
        }
        drop(destination);
        assert!(crate::shadow::registered_buffer_extent(resource as usize).is_none());
    }
}
