//! Title memory as the card's own memory: a host heap opened on memory
//! the title already has, and a buffer placed in it, so that shaders read
//! and write the title's bytes themselves and no host copy stands between
//! (the console's one memory). This file holds the two openings Direct3D
//! has, a probe that says what this PC's driver makes of them
//! (`VICTORY_INPLACE_PROBE`), and a census of which title memory could be
//! opened.
//!
//! What the Direct3D runtime and the kernel answer, measured on this PC
//! with the software adapter (the rules are theirs, not the adapter's;
//! what the card's driver adds is what the probe is for):
//!
//! - `OpenExistingHeapFromAddress` takes the base address of a whole
//!   `VirtualAlloc` allocation and nothing inside it; every page must be
//!   committed and have one protection. Opening locks every page into the
//!   PC's memory at once (256 MiB never touched: 70 ms and 256 MB of
//!   working set).
//! - `OpenExistingHeapFromAddress1` (`ID3D12Device13`) takes any committed
//!   part of an allocation, with the same rule for its pages; parts may
//!   overlap, and the whole may be opened beside them. It also takes a
//!   committed view of a section.
//! - `OpenExistingHeapFromFileMapping` takes a section made with
//!   `SEC_COMMIT` and refuses one made with `SEC_RESERVE` (how `xmem`
//!   makes the title's page pool today). The heap is the section, not a
//!   view of it: views may be unmapped, mapped elsewhere or made
//!   read-only, and the section's handle closed, with the heap alive.
//!   Opening it locks nothing (256 MiB: 0.2 ms, no working set).
//! - The heap is a custom heap in the PC's memory (write-back pages, pool
//!   L0), shared and cross-adapter shared, 64 KiB aligned. A buffer in it
//!   must have `ALLOW_CROSS_ADAPTER`; unordered access beside it is taken.
//!   A texture must be row-major with one level. Tile mappings into such
//!   a heap are refused and REMOVE THE DEVICE: never call them.
//! - While a heap opened from an address stands, the title cannot
//!   decommit, release or protect the pages in it (`VirtualFree` and
//!   `VirtualProtect` fail with error 87), nor unmap a view in it. Pages
//!   outside the opened part are free to change.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{GUID, IUnknown, Interface, s};
use windows_sys::Win32::System::Memory as mem;

/// The unit heaps and placed buffers are cut on, and the console's page.
const K64: usize = 64 << 10;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// `VICTORY_INPLACE_PROBE`: 0 (unset) nothing; 1 the probe on memory of
/// its own at the first sweep, and the census 30 and 150 seconds later;
/// 2 also opens one part of the title's own memory for a moment at the
/// first census.
pub(crate) fn probe_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_INPLACE_PROBE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `VICTORY_INPLACE`: 0 (unset) off. 1: a window of title memory outside
/// buffers that lies in private memory committed whole is not copied: a
/// part of the title's allocation is opened as a host heap and the window
/// is a buffer placed over it ([`place_for`]). 2: title buffers too,
/// except the big ones in the card's memory.
///
/// What stage 1 covers is private memory (`XMemVirtualAlloc`'s). View
/// memory (the page pool) is turned down here: its section is made
/// reserved, which the host refuses, and what a view shows changes when
/// the title maps pages.
///
/// What it assumes, for 2: nothing reads title memory that a submission
/// not yet run writes through such a buffer. With every submission waited
/// for (the default) that holds; with `VICTORY_LATE_WAIT` it does not,
/// since the flights' rules know shader writes only by the ranges copies
/// declare. Do not combine 2 with late wait.
///
/// shortcut: while a window is in place the title cannot decommit, free
/// or protect its pages (the call fails with error 87; the probe shows
/// it). The title's heaps are allocated once and kept, and nothing of the
/// kind was seen; [`title_memory_freeing`] is there for the runtime to
/// call before such a call once it takes them over.
pub(crate) fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_INPLACE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// The most title memory in place at once, in bytes
/// (`VICTORY_INPLACE_MB`, 4096): opening locks the pages into the PC's
/// memory, also those the title never touched.
fn most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_INPLACE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(4096) << 20)
}

/// In place now: windows and their bytes, title buffers and their bytes;
/// then, since the start: asks turned down because the memory is a view
/// or not private memory committed whole, because the host refused,
/// because of [`most`]; and what was let go because its memory changed.
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// A buffer placed over title memory, and its heap.
pub(crate) struct Placed {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) heap: ID3D12Heap,
    /// The host GPU address of the title memory's first byte.
    pub(crate) gpu: u64,
    /// Bytes from the buffer's first byte to the title memory's first.
    pub(crate) bias: u64,
    /// Opened through our own secondary section view (not private title
    /// memory, whose independent CPU allocation lifetime is not proven).
    pub(crate) section_backed: bool,
    /// Captured under the mapping lock when the heap is opened. A raw
    /// guest address alone cannot identify physical aliases.
    pub(crate) section: Option<SectionBytes>,
    /// Original renderer publication that admitted this canonical view.
    /// Never use this in physical alias comparisons.
    pub(crate) ring_occurrence: Option<crate::port::RingOccurrence>,
}

/// A checked half-open extent in a title physical section. The owning
/// native resource retains the actual mapping; this metadata is used only
/// for conservative conflict detection, never to acquire a new owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SectionIdentity {
    pub(crate) handle: usize,
    // Zero is unregistered/unknown, never a production ownership proof.
    generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SectionBytes {
    section: SectionIdentity,
    offset: u64,
    end: u64,
}

impl SectionBytes {
    #[cfg(test)]
    pub(crate) fn new(section: usize, offset: u64, len: u64) -> Option<Self> {
        // Synthetic producer fixtures have a known identity, unlike
        // unregistered runtime views. Test the production predicate.
        Self::with_identity(SectionIdentity { handle: section, generation: u64::MAX }, offset, len)
    }

    pub(crate) fn with_identity(section: SectionIdentity, offset: u64, len: u64) -> Option<Self> {
        if section.handle == 0 || len == 0 { return None; }
        Some(Self { section, offset, end: offset.checked_add(len)? })
    }

    pub(crate) fn subrange(self, offset: u64, len: u64) -> Option<Self> {
        let span = Self::with_identity(self.section, self.offset.checked_add(offset)?, len)?;
        (span.end <= self.end).then_some(span)
    }

    pub(crate) fn same_section(self, other: Self) -> bool {
        self.section == other.section && self.section.generation != 0
    }

    pub(crate) fn contains(self, other: Self) -> bool {
        self.same_section(other) && self.offset <= other.offset && other.end <= self.end
    }

    /// A producer can extend a contiguous prefix of this exact
    /// physical range, but cannot bridge an unwritten byte or section.
    pub(crate) fn extend_covered_prefix(self, prefix: u64, producer: Self) -> u64 {
        let Some(cursor) = self.offset.checked_add(prefix) else { return prefix; };
        if !self.same_section(producer) || cursor >= self.end
            || producer.offset > cursor || producer.end <= cursor { return prefix; }
        producer.end.min(self.end) - self.offset
    }

    pub(crate) fn len(self) -> u64 { self.end - self.offset }

    pub(crate) fn bounds(self) -> (u64, u64) { (self.offset, self.end) }

    pub(crate) fn matches_bytes(self, offset: u64, len: u64) -> bool {
        self.offset == offset && offset.checked_add(len) == Some(self.end)
    }

    pub(crate) fn overlaps(self, other: Self) -> bool {
        self.section.handle == other.section.handle
            && (self.section.generation == 0 || other.section.generation == 0
                || self.section.generation == other.section.generation)
            && self.offset < other.end && other.offset < self.end
    }
}

/// Opens the 64 KiB pages that hold title memory `[start, start + len)`
/// as a heap of their own and places one buffer over all of them. `Err`
/// with nothing if the memory is not private memory committed whole
/// (nothing was asked of the host), with the host's error if it refused.
pub(crate) fn place_part(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, Option<windows::core::Error>> {
    let at = start & !(K64 as u64 - 1);
    let bytes = start.checked_add(len.max(1)).and_then(|end| end.checked_next_multiple_of(K64 as u64))
        .and_then(|end| end.checked_sub(at)).ok_or(None)?;
    if !private_whole(at as usize, bytes as usize) {
        return Err(None);
    }
    let heap = open(device, From::Part(at as usize, bytes as usize)).map_err(Some)?;
    let buffer = place(device, &heap, 0, bytes).map_err(Some)?;
    if !crate::resource::alias_ownership::retain_private_placement(at, bytes, &buffer, &heap) {
        return Err(None);
    }
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + (start - at);
    Ok(Placed { buffer, heap, gpu, bias: start - at, section_backed: false, section: None, ring_occurrence: None })
}

/// Title memory `[start, start + len)` in place, for a window outside
/// buffers or a title buffer, if [`level`] asks for it and the memory can
/// be opened; `None` leaves the caller to make a copy, as before.
pub(crate) fn place_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    if level() < if window { 1 } else { 2 } {
        return None;
    }
    // View memory: known from the runtime without asking Windows.
    if cover(start as usize, len as usize) != Cover::None {
        STATS[4].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if STATS[1].load(Ordering::Relaxed) + STATS[3].load(Ordering::Relaxed) + len > most() {
        STATS[6].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    match place_part(&host.device, start, len) {
        Ok(placed) => {
            let at = if window { 0 } else { 2 };
            STATS[at].fetch_add(1, Ordering::Relaxed);
            STATS[at + 1].fetch_add(len, Ordering::Relaxed);
            Some(placed)
        }
        Err(None) => {
            STATS[4].fetch_add(1, Ordering::Relaxed);
            None
        }
        Err(Some(e)) => {
            if STATS[5].fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(start = format_args!("{start:#x}"), len, error = %e, "title memory not opened in place: a copy instead");
            }
            None
        }
    }
}

/// Something placed elsewhere (`crate::port`) in the same form: counted as
/// [`place_for`] counts, so that [`gone`] takes it off again.
pub(crate) fn counted(window: bool, bytes: u64) {
    let at = if window { 0 } else { 2 };
    STATS[at].fetch_add(1, Ordering::Relaxed);
    STATS[at + 1].fetch_add(bytes, Ordering::Relaxed);
}

/// What [`place_for`] gave is gone.
pub(crate) fn gone(window: bool, bytes: u64) {
    let at = if window { 0 } else { 2 };
    STATS[at].fetch_sub(1, Ordering::Relaxed);
    STATS[at + 1].fetch_sub(bytes, Ordering::Relaxed);
}

/// Title memory `[at, at + len)` is about to show something else, or the
/// title is about to decommit, free or protect it: what is in place there
/// is let go (the tables forget it; its heap goes when the last list and
/// slot that hold it do). Called for memory the runtime maps anew; for
/// the runtime to call before the title's own `VirtualFree` once it takes
/// that call over.
pub fn title_memory_freeing(at: usize, len: usize) {
    if at == at.saturating_add(len) {
        return;
    }
    // Renderer port 1's regions there: no longer what the title shows.
    crate::port::forget(at, len);
    if STATS[0].load(Ordering::Relaxed) + STATS[2].load(Ordering::Relaxed) == 0 {
        return;
    }
    let gone = crate::shadow::in_place_let_go(at as u64, len as u64);
    STATS[7].fetch_add(gone, Ordering::Relaxed);
}

/// The line of what is in place, every ten seconds while [`level`] is on.
fn say() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    tracing::info!(
        "title memory in place: {} windows {} MB, {} title buffers {} MB (no copy, no refresh, no copy-back); turned down: {} view memory or not private memory committed whole, \
         {} refused by the host, {} over VICTORY_INPLACE_MB; {} let go because their memory changed",
        s[0],
        s[1] >> 20,
        s[2],
        s[3] >> 20,
        s[4],
        s[5],
        s[6],
        s[7]
    );
}

/// What a heap is opened on.
pub(crate) enum From {
    /// A whole `VirtualAlloc` allocation, by its base address.
    Region(usize),
    /// A committed part of one: address and bytes.
    Part(usize, usize),
    /// A section made with `SEC_COMMIT`, by its handle.
    Section(usize),
}

/// Opens a heap on memory the process has.
pub(crate) fn open(device: &ID3D12Device, from: From) -> windows::core::Result<ID3D12Heap> {
    // SAFETY: the calls take an address or a handle and check both
    // themselves; a refusal is an error code.
    unsafe {
        match from {
            From::Region(at) => device.cast::<ID3D12Device3>()?.OpenExistingHeapFromAddress(at as *const c_void),
            From::Part(at, bytes) => device.cast::<ID3D12Device13>()?.OpenExistingHeapFromAddress1(at as *const c_void, bytes),
            From::Section(handle) => device.cast::<ID3D12Device3>()?.OpenExistingHeapFromFileMapping(HANDLE(handle as *mut c_void)),
        }
    }
}

fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// A buffer of `size` bytes at `offset` (a multiple of 64 KiB) of an
/// opened heap, which shaders may read and write, in the common state.
pub(crate) fn place(device: &ID3D12Device, heap: &ID3D12Heap, offset: u64, size: u64) -> windows::core::Result<ID3D12Resource> {
    let mut placed: Option<ID3D12Resource> = None;
    // The heap is cross-adapter shared, so the buffer must say so too.
    let flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    // SAFETY: plain creation in a live heap.
    unsafe { device.CreatePlacedResource(heap, offset, &buffer_desc(size, flags), D3D12_RESOURCE_STATE_COMMON, None, &mut placed)? };
    placed.ok_or_else(windows::core::Error::empty)
}

/// The section-backed port path owns its CPU mapping independently.
/// Do not extend the private-title-memory path's unproven allocation lifetime.
pub(crate) fn place_owned(device: &ID3D12Device, heap: &ID3D12Heap, offset: u64, size: u64) -> windows::core::Result<ID3D12Resource> {
    let placed = place(device, heap, offset, size)?;
    // Native placed resources do not keep their heap alive by themselves.
    // A descriptor can retain only the buffer, outliving the Shadow.
    const KEY: GUID = GUID::from_u128(0xb97f917c_b855_49bf_b63c_7d0e5a6fc114);
    let owner: IUnknown = heap.cast()?;
    // SAFETY: the buffer retains its own reference to the heap. Refuse the
    // placement before publication if the reference cannot be attached.
    unsafe { placed.SetPrivateDataInterface(&KEY, &owner)? };
    Ok(placed)
}

// The title's views of its physical pages, as the runtime maps them: the
// census needs them to say which view memory is one run of a section (one
// placed buffer could show it) and which is scattered pages.

// Bytes, handle, offset, allocation generation. Store the generation in
// the existing view record rather than allocating a second per-view index.
type View = (usize, usize, u64, u64);

struct Views {
    views: BTreeMap<usize, View>,
    view_revision: u64,
    // Generation and whether the allocation has an unambiguous current
    // registration. Watcher aliases keep the original generation even
    // when a duplicate registration invalidates native admission.
    section_generations: BTreeMap<usize, (u64, bool)>,
    last_generation: u64,
    /// By section and byte offset of a 64 KiB page: the address of that
    /// page in every view that shows it. A write through one view of a
    /// page is a write of the bytes every other view shows
    /// (`crate::watch` guards them all).
    pages: BTreeMap<(usize, u64, u64), Vec<usize>>,
    /// Of those, how many are shown more than once.
    pages_twice: usize,
    /// Sections by handle: bytes, and whether made committed.
    sections: Vec<(usize, u64, bool)>,
    // An opaque HLE backing charge, shared with retained native aliases.
    // Not a Section owner: retaining it cannot prevent HLE cleanup.
    section_charges: BTreeMap<usize, std::sync::Arc<dyn Send + Sync>>,
    /// Our own view of a whole section, by its handle (0: the host gave
    /// none), made when first asked for ([`beside`]) and kept.
    whole: Vec<(usize, usize)>,
}

/// Read by many threads at once (write faults, landings), changed when the
/// runtime maps or unmaps.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    views: BTreeMap::new(),
    view_revision: 0,
    section_generations: BTreeMap::new(),
    last_generation: 0,
    pages: BTreeMap::new(),
    pages_twice: 0,
    sections: Vec::new(),
    section_charges: BTreeMap::new(),
    whole: Vec::new(),
});

fn views() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_mut() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

fn registered_generation(v: &Views, section: usize) -> Option<u64> {
    let &(generation, known) = v.section_generations.get(&section)?;
    (known && generation != 0).then_some(generation)
}

/// The exact five original views of the title's graphics section.
/// The resource is a logical C/D/E buffer, not a separate upload ring.
/// This is mapping identity metadata; it does not keep a native buffer
/// alive or authorize a raw CPU/GPU access after the mapping changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingSection {
    starts: [usize; 5],
    end: usize,
    identity: SectionIdentity,
}

impl RingSection {
    pub fn end(self) -> usize { self.end }
    pub fn start(self) -> usize { self.starts[0] }
    /// Caller owns the live title resource, just as for its indirect
    /// methods. Do not create or map a new resource to establish proof.
    pub unsafe fn buffer_matches(self, resource:usize, gpu:usize)->bool {
        let resource=resource as crate::object::This;
        // The layer's CreatePlacedResourceX address-backed resource and
        // descriptor heap return the same guest CPU/GPU addresses.
        // The host canonical buffer's GPU VA is private to the layer.
        if gpu!=self.starts[2] {return false;}
        crate::resource::is_resource(resource) && crate::resource::at_title_address(resource)
            && crate::resource::buffer_bytes(resource).is_some_and(|(at,len)|
                at as usize==self.starts[2] && len==(self.end-self.starts[2]) as u64)
    }
    pub(crate) fn overlaps(self, start: usize, end: usize) -> bool {
        start < self.end && self.start() < end
    }

    pub(crate) fn owns_identity(self,identity:SectionIdentity)->bool {
        self.identity==identity
    }

    pub(crate) fn owns_bytes(self,bytes:SectionBytes)->bool {
        self.owns_identity(bytes.section)
    }

    pub(crate) fn handle(self)->usize { self.identity.handle }

    pub(crate) fn matches_backing(self, first: usize, bytes: usize,
        identity: SectionIdentity, offset: u64) -> bool {
        first == self.start() && first.checked_add(bytes) == Some(self.end)
            && identity == self.identity && offset == 0
    }
}

/// The original allocation is one section, five adjacent views and
/// monotonically increasing physical offsets. The A/B boundary is
/// recovered from the actual registered first view, not guessed from
/// descriptor counts. C, D and E must match their published bases.
fn ring_section_in(v: &Views, start: usize, ring: usize, d: usize, e: usize)
    -> Option<RingSection> {
    if start == 0 || !(start < ring && ring < d && d < e)
        || [start,ring,d,e].iter().any(|at| at % K64 != 0) {
        return None;
    }
    let &(a_bytes, handle, offset, generation) = v.views.get(&start)?;
    if offset != 0 || registered_generation(v, handle) != Some(generation) {
        return None;
    }
    let b = start.checked_add(a_bytes)?;
    if !(start < b && b < ring) || b % K64 != 0 { return None; }
    let capacity = usize::try_from(v.sections.iter().find(|s|s.0==handle)?.1).ok()?;
    let end = start.checked_add(capacity)?;
    if end <= e || end as u64 > 1u64 << 32 || end % K64 != 0 {
        return None;
    }
    let starts = [start,b,ring,d,e];
    let ends = [b,ring,d,e,end];
    if v.views.range(..start).next_back().is_some_and(|(&at,view)|
        at.checked_add(view.0).is_none_or(|stop| stop > start)) {
        return None;
    }
    // Exactly five nonoverlapping views. No extra overlapping or
    // partial view may be silently skipped by a stretch calculation.
    let mut entries = v.views.range(start..end);
    for (at,stop) in starts.into_iter().zip(ends) {
        let (&actual,&view) = entries.next()?;
        if actual != at || view != (stop-at,handle,(at-start) as u64,generation) {
            return None;
        }
    }
    if entries.next().is_some() { return None; }
    Some(RingSection {starts,end,identity:SectionIdentity {handle,generation}})
}

// Check actual native committed mapped storage too: soft placeholders
// or registry-only assertions cannot admit the original backing.
fn ring_native_mapped(section: RingSection) -> bool {
    ring_range_mapped(section.start(),section.end)
}

pub(crate) fn ring_range_mapped(mut at:usize,end:usize)->bool {
    for _ in 0..256 {
        if at==end {return true;}
        let mut info: mem::MEMORY_BASIC_INFORMATION=unsafe {std::mem::zeroed()};
        if unsafe {mem::VirtualQuery(at as *const _,&mut info,size_of_val(&info))}
            != size_of_val(&info) || info.State!=mem::MEM_COMMIT
            || info.Type!=mem::MEM_MAPPED || info.BaseAddress as usize>at {
            return false;
        }
        let Some(stop)=(info.BaseAddress as usize).checked_add(info.RegionSize)
            .filter(|&stop|stop>at) else {return false;};
        at=stop.min(end);
    }
    at==end
}

/// Capture only existing mapped pages and exact section generation.
/// Caller must own the original renderer's initialization lifetime.
pub fn capture_ring_section(start:usize,ring:usize,d:usize,e:usize)->Option<RingSection> {
    let _mapping=crate::watch::title_memory_reading_now()?;
    let v=VIEWS.try_read().ok()?;
    let section=ring_section_in(&v,start,ring,d,e)?;
    ring_native_mapped(section).then_some(section)
}

/// The port already holds the title mapping read lease. Recheck the
/// physical identity without acquiring it recursively.
pub(crate) fn ring_section_current(section:RingSection)->bool {
    let Ok(v)=VIEWS.try_read() else {return false;};
    ring_section_in(&v,section.starts[0],section.starts[2],section.starts[3],section.starts[4])
        ==Some(section) && ring_native_mapped(section)
}

pub fn ring_section_live(section:RingSection)->bool {
    let Some(_mapping)=crate::watch::title_memory_reading_now() else {return false;};
    ring_section_current(section)
}

/// Exact physical intersections of a capture's virtual extent. Private
/// gaps are legal on the ordinary path. Unknown section identities,
/// invalid ranges and excessive fragmentation are not proof of safety.
/// Callers hold VIEWS; no mapping/materialization callback is permitted.
fn capture_section_spans(v: &Views, at: usize, len: usize) -> Option<Vec<SectionBytes>> {
    let end = at.checked_add(len).filter(|&end| end > at)?;
    let first = v.views.range(..=at).next_back()
        .filter(|(base, view)| base.checked_add(view.0).is_none_or(|stop| stop > at));
    let mut spans: Vec<SectionBytes> = Vec::new();
    let mut reached = at;
    for (&base, &(bytes, section, offset, generation)) in
        first.into_iter().chain(v.views.range(at.saturating_add(1)..end))
    {
        let stop = base.checked_add(bytes)?;
        let lo = base.max(at);
        let hi = stop.min(end);
        if lo >= hi || lo < reached || registered_generation(v, section) != Some(generation) {
            return None;
        }
        let offset = offset.checked_add((lo - base) as u64)?;
        let span = SectionBytes::with_identity(SectionIdentity { handle: section, generation },
            offset, (hi - lo) as u64)?;
        let capacity = v.sections.iter().find(|s| s.0 == section)?.1;
        if span.end > capacity { return None; }
        // Contiguous physical runs need not consume one entry per view.
        if let Some(last) = spans.last_mut()
            && last.same_section(span) && last.end == span.offset
        {
            last.end = span.end;
        } else {
            if spans.len() >= 256 || spans.try_reserve(1).is_err() { return None; }
            spans.push(span);
        }
        reached = hi;
    }
    Some(spans)
}

/// Nonblocking generation-qualified physical intersections. The caller
/// owns the title mapping read lease; private gaps are allowed.
pub(crate) fn capture_section_spans_now(at: usize, len: usize, _mapping: &crate::watch::Reading)
    -> Option<Vec<SectionBytes>> {
    capture_section_spans_leased(at, len, false)
}

/// Caller owns the title mapping read lease. An image cannot be an alias
/// of the pagefile-backed original ring, but the other physical-owner
/// callers deliberately retain their stricter image refusal.
pub(crate) fn capture_ring_fill_spans(at: usize, len: usize) -> Option<Vec<SectionBytes>> {
    capture_section_spans_leased(at, len, true)
}

fn capture_section_spans_leased(at: usize, len: usize, allow_image: bool) -> Option<Vec<SectionBytes>> {
    let v = VIEWS.try_read().ok()?;
    let spans = capture_section_spans(&v, at, len)?;
    // A gap in VIEWS is not automatically private memory: an actual
    // unregistered mapped view may expose the pending producer's bytes.
    // Resolve native regions without materializing or touching the bytes.
    let end = at.checked_add(len)?;
    let mut cursor = at;
    while cursor < end {
        let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { mem::VirtualQuery(cursor as *const _, &mut info, size_of_val(&info)) }
            != size_of_val(&info) || info.BaseAddress as usize > cursor { return None; }
        let stop = (info.BaseAddress as usize).checked_add(info.RegionSize)?
            .min(end);
        if stop <= cursor { return None; }
        if info.Type == mem::MEM_MAPPED {
            let known = capture_section_spans(&v, cursor, stop-cursor)?;
            if known.iter().try_fold(0u64, |bytes, span| bytes.checked_add(span.len()))
                != Some((stop-cursor) as u64) { return None; }
        } else if info.Type == mem::MEM_IMAGE && !allow_image
            || (info.State == mem::MEM_COMMIT && (info.Type != mem::MEM_PRIVATE
                && !(allow_image && info.Type == mem::MEM_IMAGE)
                || !no_shown_views_in(&v.views, cursor, stop-cursor))) {
            return None;
        }
        cursor = stop;
    }
    Some(spans)
}

/// A real mapped run must be entirely accounted for by current
/// generation-qualified physical view metadata. Unknown native views
/// cannot be assumed disjoint from the retained import ledger.
pub(crate) fn capture_native_backing(at: usize, len: usize, mapped: bool) -> bool {
    let Ok(v) = VIEWS.try_read() else { return false; };
    if !mapped { return no_shown_views_in(&v.views, at, len); }
    capture_section_spans(&v, at, len).is_some_and(|spans| {
        spans.iter().try_fold(0u64, |bytes, span| bytes.checked_add(span.len()))
            == Some(len as u64) && len != 0
    })
}

/// The HLE has retained the actual section/window owner. Match its
/// exact offset against the generation-qualified GPU view registry
/// before reading through that alternate VA. A bare "copied" flag
/// cannot prove that the source receipt covered these physical bytes.
pub fn capture_section_matches(at: usize, len: usize, handle: usize, offset: u64) -> bool {
    let Ok(v) = VIEWS.try_read() else { return false; };
    let Some(generation) = registered_generation(&v, handle) else { return false; };
    let Some(expected) = SectionBytes::with_identity(SectionIdentity { handle, generation }, offset, len as u64) else { return false; };
    capture_section_spans(&v, at, len).is_some_and(|spans| spans.as_slice() == [expected])
}

/// A projection of exact physical bytes onto all registered title views,
/// including the original VA. The mapping epoch and registry revision
/// bind the projection to one occurrence, not to an address forever.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SourceViewStamp {
    mapping: u64,
    revision: u64,
}

impl SourceViewStamp {
    pub(crate) fn current(self) -> bool {
        self.mapping.is_multiple_of(2) && self.mapping == crate::watch::changes()
            && VIEWS.try_read().ok().is_some_and(|v| v.view_revision == self.revision)
            && self.mapping == crate::watch::changes()
    }
}

pub(crate) struct SourceAliases {
    pub(crate) stamp: SourceViewStamp,
    pub(crate) ranges: Vec<std::ops::Range<usize>>,
}

/// Resolve physical intersections before comparing virtual resource
/// lifetimes or querying protection. No materialization, callbacks,
/// or waiting for the view registry. A bounded failure never truncates
/// the conflict set. Private-only sources avoid the full view scan.
pub(crate) fn source_aliases(ranges: impl IntoIterator<Item = std::ops::Range<usize>>)
    -> Option<SourceAliases> {
    const MAX_SPANS: usize = 1024;
    const MAX_ALIASES: usize = 4096;
    const MAX_COMPARISONS: usize = 1_048_576;
    let mapping = crate::watch::changes();
    if !mapping.is_multiple_of(2) { return None; }
    let v = VIEWS.try_read().ok()?;
    if v.view_revision == u64::MAX { return None; }
    let stamp = SourceViewStamp { mapping, revision: v.view_revision };
    let mut physical = Vec::new();
    for range in ranges {
        let len = range.end.checked_sub(range.start).filter(|&len| len != 0)?;
        let spans = capture_section_spans(&v, range.start, len)?;
        if physical.len().checked_add(spans.len())? > MAX_SPANS { return None; }
        physical.try_reserve(spans.len()).ok()?;
        physical.extend(spans);
    }
    let mut aliases = Vec::<std::ops::Range<usize>>::new();
    if !physical.is_empty() {
        if v.views.len().checked_mul(physical.len())? > MAX_COMPARISONS { return None; }
        for (&base, &(bytes, handle, offset, generation)) in &v.views {
            if !physical.iter().any(|span| span.section.handle == handle) { continue; }
            let stop = base.checked_add(bytes)?;
            let shown = SectionBytes::with_identity(SectionIdentity { handle, generation }, offset, bytes as u64)?;
            for &span in &physical {
                if !span.overlaps(shown) { continue; }
                // An unknown or stale registration cannot establish an
                // independent physical alias even if the numeric handle matches.
                if !span.same_section(shown) || registered_generation(&v, handle) != Some(generation) {
                    return None;
                }
                let from = base.checked_add(usize::try_from(span.offset.max(offset) - offset).ok()?)?;
                let to = base.checked_add(usize::try_from(span.end.min(shown.end) - offset).ok()?)?;
                if from >= to || to > stop || aliases.len() >= MAX_ALIASES { return None; }
                aliases.try_reserve(1).ok()?;
                aliases.push(from..to);
            }
        }
        // Adjacent physical aliases can share one VirtualQuery walk.
        aliases.sort_unstable_by_key(|range| range.start);
        let mut used = 0;
        for i in 0..aliases.len() {
            let range = aliases[i].clone();
            if used != 0 && range.start <= aliases[used - 1].end {
                aliases[used - 1].end = aliases[used - 1].end.max(range.end);
            } else {
                aliases[used] = range;
                used += 1;
            }
        }
        aliases.truncate(used);
    }
    (crate::watch::changes() == mapping).then_some(SourceAliases { stamp, ranges: aliases })
}

#[path = "inplace_writers.rs"]
mod writers;
pub use writers::{begin_physical_section_write, begin_source_protection_change,
    begin_unknown_source_protection_change, source_protection_tracking, PhysicalSectionWrite};
pub(crate) use writers::{begin_virtual_write, begin_unknown_write, physical_source_read_receipt,
    PhysicalSourceReadReceipt, private_producer_issue, PrivateProducerIssue};

/// Test the currently registered CPU views of an extent against the
/// section bytes retained by a recorded GPU access. A reused numeric
/// handle can cause conservative refusal but cannot authorize a new
/// placement or transfer the previous owner's native resource.
pub(crate) fn section_cpu_conflict(spans: &[SectionBytes], at: usize, len: usize) -> bool {
    if spans.is_empty() || len == 0 { return false; }
    let v = views();
    section_cpu_conflict_matching(&v.views, at, len,
        |view| spans.iter().any(|&span| span.overlaps(view)))
}

/// Recording-local producer evidence may be scanned directly without
/// allocating an intermediate vector. None denotes an unprovable write
/// extent, not an absent write. Iteration must use retained metadata
/// only, with no external locks or callbacks under the view registry.
pub(crate) fn section_write_conflict(
    spans: impl Iterator<Item = Option<SectionBytes>> + Clone, at: usize, len: usize,
) -> bool {
    if len == 0 { return false; }
    let mut check = spans.clone();
    let Some(first) = check.next() else { return false; };
    if first.is_none() || check.any(|span| span.is_none()) { return true; }
    let v = views();
    section_cpu_conflict_matching(&v.views, at, len,
        |view| spans.clone().any(|span| span.is_none_or(|span| span.overlaps(view))))
}

#[cfg(test)]
fn section_cpu_conflict_in(
    views: &BTreeMap<usize, View>,
    spans: &[SectionBytes], at: usize, len: usize,
) -> bool {
    section_cpu_conflict_matching(views, at, len,
        |view| spans.iter().any(|&span| span.overlaps(view)))
}

fn section_cpu_conflict_matching(
    views: &BTreeMap<usize, View>,
    at: usize, len: usize,
    mut overlaps: impl FnMut(SectionBytes) -> bool,
) -> bool {
    if len == 0 { return false; }
    let Some(end) = at.checked_add(len) else { return true; };
    let first = views.range(..=at).next_back()
        .filter(|(base, view)| base.checked_add(view.0).is_none_or(|stop| stop > at));
    first.into_iter().chain(views.range(at.saturating_add(1)..end)).any(|(&base, &(bytes, section, offset, generation))| {
        let Some(stop) = base.checked_add(bytes) else { return true; };
        let lo = at.max(base);
        let hi = end.min(stop);
        if lo >= hi { return false; }
        let Some(view) = offset.checked_add((lo - base) as u64)
            .and_then(|offset| SectionBytes::with_identity(
                SectionIdentity { handle: section, generation },
                offset, (hi - lo) as u64)) else {
            return true;
        };
        overlaps(view)
    })
}

/// The runtime made a section of `bytes` for physical pages; `committed`
/// if with `SEC_COMMIT` (only such a section can be opened as a heap).
pub fn title_memory_section(section: usize, bytes: u64, committed: bool) {
    title_memory_section_owned(section, bytes, committed, None);
}

pub fn title_memory_section_owned(section: usize, bytes: u64, committed: bool,
    charge: Option<std::sync::Arc<dyn Send + Sync>>) {
    let mut v = views_mut();
    v.view_revision = v.view_revision.saturating_add(1);
    if v.sections.iter().any(|s| s.0 == section) {
        // An overlapping registration is not a proven handle reuse.
        // Preserve the original watcher alias key, mapping and charge,
        // but do not authorize a new native placement with this identity.
        if let Some(entry) = v.section_generations.get_mut(&section) {
            entry.1 = false;
        }
        return;
    }
    if let Some(next) = v.last_generation.checked_add(1) {
        v.last_generation = next;
        v.section_generations.insert(section, (next, true));
    }
    // A handle's number given out again: the view was of the section that
    // had it before (it stays mapped: someone may be writing through it).
    v.whole.retain(|w| w.0 != section);
    v.sections.push((section, bytes, committed));
    v.section_charges.remove(&section);
    if let Some(charge) = charge { v.section_charges.insert(section, charge); }
}

#[cfg(test)]
pub(crate) fn section_commit_owner(section: usize) -> Option<std::sync::Arc<dyn Send + Sync>> {
    views().section_charges.get(&section).cloned()
}

/// Capacity of the registered physical allocation, independent of the
/// virtual view through which a caller reached it. Caller holds the
/// title mapping read guard while creating or reusing a native heap.
pub(crate) fn section_capacity(section: SectionIdentity) -> Option<u64> {
    let v = views();
    if registered_generation(&v, section.handle) != Some(section.generation) { return None; }
    v.sections.iter().find(|s| s.0 == section.handle).map(|s| s.1)
}

/// Map the exact registered allocation while the section registration
/// is locked. Section Drop removes that registration before CloseHandle,
/// so checking once and later mapping the bare handle is not sufficient.
pub(crate) fn map_native_section(section: SectionIdentity, offset: u64, bytes: u64)
    -> Result<(usize, Option<std::sync::Arc<dyn Send + Sync>>), String> {
    let v = views();
    let capacity = v.sections.iter().find(|s| s.0 == section.handle).map(|s| s.1);
    let Some(len) = usize::try_from(bytes).ok().filter(|&len| len != 0) else {
        return Err("invalid native section mapping length".to_owned());
    };
    if registered_generation(&v, section.handle) != Some(section.generation)
        || capacity.is_none_or(|capacity| offset.checked_add(bytes).is_none_or(|end| end > capacity)) {
        return Err("native section allocation changed".to_owned());
    }
    // SAFETY: registered live handle, checked exact extent. The returned
    // view owns its independent lifetime after the registry guard drops.
    let view = unsafe { mem::MapViewOfFile(section.handle as _, mem::FILE_MAP_WRITE,
        (offset >> 32) as u32, offset as u32, len) }.Value as usize;
    if view == 0 { return Err(format!("no view of the stretch: {}", std::io::Error::last_os_error())); }
    Ok((view, v.section_charges.get(&section.handle).cloned()))
}

/// The runtime lets go of a section, and of its handle: no view the title
/// sees is of it any more, and [`beside`]'s view goes.
pub fn title_memory_section_gone(section: usize) {
    let (whole, charge) = {
        let mut v = views_mut();
        v.view_revision = v.view_revision.saturating_add(1);
        v.sections.retain(|s| s.0 != section);
        v.section_generations.remove(&section);
        let at = v.whole.iter().position(|w| w.0 == section);
        (at.map(|i| v.whole.swap_remove(i).1), v.section_charges.remove(&section))
    };
    crate::port::forget_section(section);
    if let Some(base) = whole.filter(|&base| base != 0) {
        // SAFETY: a view of ours. Who writes through it found the section
        // in a view the title saw and holds off its unmapping
        // (`crate::watch::title_memory_reading`), which came before this.
        if unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut c_void }) } == 0 {
            unsafe { crate::port::retire_section_view(base, charge) };
        }
    }
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    {
        let mut v = views_mut();
        let generation = v.section_generations.get(&section).map_or(0, |entry| entry.0);
        v.view_revision = v.view_revision.saturating_add(1);
        v.views.insert(at, (len, section, offset, generation));
        for k in 0..len.div_ceil(K64) {
            let shown = v.pages.entry((section, generation, offset + (k * K64) as u64)).or_default();
            shown.push(at + k * K64);
            let twice = shown.len() == 2;
            v.pages_twice += usize::from(twice);
        }
    }
    // This view is writable from now on: a guard over the same bytes at
    // another view must look at them again, and the pages are noted written
    // there (`crate::watch`).
    crate::watch::views_mapped(section, offset, len);
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    let end = at.saturating_add(len);
    if at >= end {
        return;
    }
    let mut v = views_mut();
    if v.views.is_empty() {
        return;
    }
    let first = v.views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at).map(|(base, _)| *base);
    let gone: Vec<usize> = first.into_iter().chain(v.views.range(at.saturating_add(1)..end).map(|(base, _)| *base)).collect();
    if !gone.is_empty() {
        v.view_revision = v.view_revision.saturating_add(1);
    }
    for base in gone {
        let Some((bytes, section, offset, generation)) = v.views.remove(&base) else {
            continue;
        };
        for k in 0..bytes.div_ceil(K64) {
            let key = (section, generation, offset + (k * K64) as u64);
            if let Some(pages) = v.pages.get_mut(&key) {
                let page = base + k * K64;
                let before = pages.len();
                pages.retain(|&shown| shown != page);
                let after = pages.len();
                if after == 0 {
                    v.pages.remove(&key);
                }
                v.pages_twice = v.pages_twice.saturating_sub(usize::from(before >= 2 && after < 2));
            }
        }
    }
}

/// The 64 KiB pages of `[start, end)` that the title shows at other
/// addresses too, in address order, each with those; not the ones it shows
/// in very many views (`crate::watch::MANY_VIEWS`).
pub(crate) fn shown_elsewhere(start: usize, end: usize) -> Vec<(usize, Vec<usize>)> {
    let v = views();
    let mut out = Vec::new();
    if start >= end || v.pages_twice == 0 {
        return out;
    }
    let first = v.views.range(..=start).next_back().filter(|(base, view)| *base + view.0 > start).map(|(base, _)| *base);
    for (&base, &(bytes, section, offset, generation)) in v.views.range(first.unwrap_or(start)..end) {
        let from = start.max(base) & !(K64 - 1);
        for page in (from..end.min(base + bytes)).step_by(K64) {
            let Some(shown) = v.pages.get(&(section, generation, offset + (page - base) as u64)) else {
                continue;
            };
            if (2..=crate::watch::MANY_VIEWS).contains(&shown.len()) {
                out.push((page, shown.iter().copied().filter(|&at| at != page).collect()));
            }
        }
    }
    out
}

/// The address of the 64 KiB page shown at `page` in every title view that
/// shows it, `page`'s own address included; empty if `page` is not a view.
pub(crate) fn pages_of(page: usize) -> Vec<usize> {
    let v = views();
    let Some((&base, &(bytes, section, offset, generation))) = v.views.range(..=page).next_back() else {
        return Vec::new();
    };
    let within = page.wrapping_sub(base);
    if within >= bytes || !within.is_multiple_of(K64) {
        return Vec::new();
    }
    v.pages.get(&(section, generation, offset + within as u64)).cloned().unwrap_or_default()
}

/// The title views that show any of the physical bytes `[offset, offset +
/// len)` of `section`, as `(address, bytes)` ranges in address order; not
/// those of a page shown in very many views (`MANY_VIEWS`).
pub(crate) fn views_of_section(section: usize, offset: u64, len: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let v = views();
    let generation = v.section_generations.get(&section).map_or(0, |entry| entry.0);
    let end = offset.saturating_add(len as u64);
    let mut pages: Vec<usize> = Vec::new();
    let mut at = offset - offset % K64 as u64;
    while at < end {
        if let Some(shown) = v.pages.get(&(section, generation, at))
            && shown.len() <= crate::watch::MANY_VIEWS
        {
            pages.extend(shown.iter().copied());
        }
        match at.checked_add(K64 as u64) {
            Some(next) => at = next,
            None => break,
        }
    }
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for page in pages {
        match runs.last_mut() {
            Some((first, bytes)) if *first + *bytes == page => *bytes += K64,
            _ => runs.push((page, K64)),
        }
    }
    runs
}

/// How many bytes of `[at, at + len)` views of physical pages show; `None`
/// if no view touches it (nothing is mapped there, or memory of another
/// kind). The runtime's own record of what it mapped: no question to the
/// host.
pub(crate) fn shown_bytes(at: usize, len: usize) -> Option<u64> {
    let end = at.saturating_add(len);
    let v = views();
    let first = v.views.range(..=at).next_back();
    let rest = v.views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    let (mut there, mut any) = (0u64, false);
    for (&base, view) in first.into_iter().chain(rest) {
        let (from, to) = (base.max(at), base.saturating_add(view.0).min(end));
        if from < to {
            there += (to - from) as u64;
            any = true;
        }
    }
    any.then_some(there)
}

/// What of `[at, at + len)` views of physical pages show, in order, pieces
/// that touch as one: (address, bytes). Empty: nothing, or memory of another
/// kind.
pub(crate) fn shown_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    let end = at.saturating_add(len);
    let v = views();
    let first = v.views.range(..=at).next_back();
    let rest = v.views.range(at.saturating_add(1)..end.max(at.saturating_add(1)));
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (&base, view) in first.into_iter().chain(rest) {
        let (from, to) = (base.max(at), base.saturating_add(view.0).min(end));
        if from >= to {
            continue;
        }
        match runs.last_mut() {
            Some((run, bytes)) if *run + *bytes == from => *bytes += to - from,
            _ => runs.push((from, to - from)),
        }
    }
    runs
}

/// Positive proof that a native free intersects no registered physical
/// view. A malformed extent is not proof. No heap allocation or full
/// scan of the intersecting views is needed under the remapping writer.
pub(crate) fn no_shown_views(at: usize, len: usize) -> bool {
    no_shown_views_in(&views().views, at, len)
}

/// Private capture may hold the mapping lease and submission locks.
/// Do not wait for view metadata or call a materialization callback.
pub(crate) fn no_shown_views_now(at: usize, len: usize) -> bool {
    VIEWS.try_read().ok().is_some_and(|v| no_shown_views_in(&v.views, at, len))
}

fn no_shown_views_in(views: &BTreeMap<usize, View>,
    at: usize, len: usize) -> bool {
    let Some(end) = at.checked_add(len).filter(|&end| end > at) else { return false; };
    if let Some((&base, &(bytes, _, _, _))) = views.range(..=at).next_back()
        && base.checked_add(bytes).is_none_or(|stop| stop > at) {
        return false;
    }
    views.range((std::ops::Bound::Excluded(at), std::ops::Bound::Excluded(end)))
        .next().is_none()
}

/// How the views cover `[at, at + len)`.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum Cover {
    /// No view holds its first byte.
    None,
    /// Views hold a part of it only, or the range has no representable end.
    Holes,
    /// Views hold all of it, from more than one place.
    Scattered,
    /// All of it is one run of one section: the section and the offset of
    /// `at` in it.
    Run(usize, u64),
}

fn cover_in(views: &BTreeMap<usize, View>, at: usize, len: usize) -> Cover {
    // An overflowing range must never be mistaken for a small contiguous
    // run in release builds (nor panic in debug builds).
    let Some(end) = at.checked_add(len.max(1)) else {
        return Cover::Holes;
    };
    let Some((&base, &(bytes, section, offset, generation))) = views.range(..=at).next_back() else {
        return Cover::None;
    };
    let Some(mut reached) = base.checked_add(bytes) else { return Cover::Holes; };
    if reached <= at { return Cover::None; }
    let Some(first_offset) = offset.checked_add((at - base) as u64) else { return Cover::Holes; };
    let first = (section, first_offset);
    let mut one = true;
    while reached < end {
        let Some(&(bytes, s, o, g)) = views.get(&reached) else {
            return Cover::Holes;
        };
        one &= s == first.0 && g == generation && Some(o) == first.1.checked_add((reached - at) as u64);
        let Some(next) = reached.checked_add(bytes).filter(|&next| next > reached) else { return Cover::Holes; };
        reached = next;
    }
    if one { Cover::Run(first.0, first.1) } else { Cover::Scattered }
}

/// [`Cover`] of `[at, at + len)` by the title's views as they are now.
pub(crate) fn cover(at: usize, len: usize) -> Cover {
    cover_in(&views().views, at, len)
}

/// The whole stretch of views around `[at, at + len)` that follow one
/// another in memory and in one section alike, if the range is one run of a
/// section ([`Cover::Run`]): its first address, its bytes, the section and
/// the offset of its first byte in it.
pub(crate) fn native_section_span(at: usize, len: usize) -> Option<(usize, usize, usize, u64)> {
    native_section_backing(at, len).map(|(first, bytes, identity, offset)| (first, bytes, identity.handle, offset))
}

pub(crate) fn native_section_backing(at: usize, len: usize) -> Option<(usize, usize, SectionIdentity, u64)> {
    let v = views();
    if len == 0 || at.checked_add(len).is_none() { return None; }
    let (first, bytes, section, offset) = stretch_in(&v.views, at, len)?;
    // A mapped address alone is not allocation provenance. The HLE
    // physical allocator registers the section's actual capacity when
    // creating it and removes it before closing its handle.
    let &(_, capacity, _) = v.sections.iter().find(|s| s.0 == section)?;
    let generation = registered_generation(&v, section)?;
    if offset.checked_add(bytes as u64)? > capacity
        || !v.views.range(first..first.checked_add(bytes)?)
            .all(|(_, view)| view.3 == generation) { return None; }
    Some((first, bytes, SectionIdentity { handle: section, generation }, offset))
}

/// Exact generation for a currently registered contiguous range. This
/// also prevents a stale view from resolving a newer section's beside
/// mapping after numeric handle reuse.
fn current_view_run(v: &Views, at: usize, len: usize) -> Option<(usize, u64)> {
    let Cover::Run(section, offset) = cover_in(&v.views, at, len) else { return None; };
    let generation = registered_generation(v, section)?;
    let (&first, _) = v.views.range(..=at).next_back()?;
    let end = at.checked_add(len.max(1))?;
    let capacity = v.sections.iter().find(|s| s.0 == section)?.1;
    if offset.checked_add(len.max(1) as u64)? > capacity { return None; }
    v.views.range(first..end).all(|(_, view)| view.3 == generation)
        .then_some((section, offset))
}

fn stretch_in(views: &BTreeMap<usize, View>, at: usize, len: usize) -> Option<(usize, usize, usize, u64)> {
    let Cover::Run(section, offset) = cover_in(views, at, len) else {
        return None;
    };
    // Every view of the stretch has the same address less section offset.
    let delta = at as i128 - offset as i128;
    let (&first, &(n, _, _, generation)) = views.range(..=at).next_back()?;
    let follows = |a: usize, s: usize, o: u64, g: u64|
        s == section && g == generation && a as i128 - o as i128 == delta;
    let mut start = first;
    for (&a, &(n, s, o, g)) in views.range(..first).rev() {
        if a.checked_add(n) != Some(start) || !follows(a, s, o, g) {
            break;
        }
        start = a;
    }
    let mut stop = first.checked_add(n)?;
    for (&a, &(n, s, o, g)) in views.range(first.checked_add(1)?..) {
        if a != stop || !follows(a, s, o, g) {
            break;
        }
        stop = a.checked_add(n)?;
    }
    Some((start, stop.checked_sub(start)?, section, u64::try_from(start as i128 - delta).ok()?))
}

/// Another address of the title memory `[at, at + len)`, if it is a view of
/// the title's pages, all of it one run of a section: in a view of ours of
/// the whole section, which is never guarded (`crate::watch`) nor changed.
///
/// The section's pages are reserved and the runtime commits each before it
/// shows it, which holds for every view of the section. The caller holds
/// `crate::watch::title_memory_reading`: until it lets go the title sees
/// the same pages at `at`.
pub(crate) fn beside(at: usize, len: usize) -> Option<usize> {
    let known = {
        let v = views();
        let (section, offset) = current_view_run(&v, at, len)?;
        v.whole.iter().find(|w| w.0 == section).map(|w| (w.1, offset))
    };
    if let Some((base, offset)) = known {
        return (base != 0).then(|| base + offset as usize);
    }
    let mut v = views_mut();
    let (section, offset) = current_view_run(&v, at, len)?;
    let base = match v.whole.iter().find(|w| w.0 == section) {
        Some(w) => w.1,
        None => {
            let &(_, bytes, _) = v.sections.iter().find(|s| s.0 == section)?;
            // SAFETY: the whole of a section the runtime made; a view the
            // title sees is of it, so its handle is open.
            let base = unsafe { mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, 0, 0, bytes as usize) }.Value as usize;
            if base == 0 {
                tracing::warn!(error = %std::io::Error::last_os_error(), "no view of the title's pages beside its own");
            }
            v.whole.push((section, base));
            base
        }
    };
    (base != 0).then(|| base + offset as usize)
}

/// Our own address of the 64 KiB page the title sees at `page` ([`beside`]),
/// and every address the title sees it at (0: no more); `None` if the page is
/// in no view of a section, or in very many. While the caller holds
/// `crate::watch::title_memory_reading`.
pub(crate) fn beside_page(page: usize) -> Option<(usize, [usize; 8])> {
    for asked in [false, true] {
        {
            let v = views();
            let (&base, &(bytes, section, offset, generation)) = v.views.range(..=page).next_back()?;
            if registered_generation(&v, section) != Some(generation) { return None; }
            let within = page.wrapping_sub(base);
            if within >= bytes || !within.is_multiple_of(K64) {
                return None;
            }
            let offset = offset + within as u64;
            if let Some(whole) = v.whole.iter().find(|w| w.0 == section) {
                let mut shown = [0; 8];
                let all = v.pages.get(&(section, generation, offset))?;
                shown.get_mut(..all.len())?.copy_from_slice(all);
                return (whole.1 != 0).then(|| (whole.1 + offset as usize, shown));
            }
        }
        if asked || beside(page, K64).is_none() {
            return None;
        }
    }
    None
}

/// Whether `[at, at + len)` is private memory, all committed and
/// read-write: what [`From::Part`] takes. One question to Windows (it
/// walks the page tables to the end of the pages that share the first
/// one's state: a millisecond in the title's big blocks, so ask when a
/// copy is made, not when it is used).
pub(crate) fn private_whole(at: usize, len: usize) -> bool {
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == mem::MEM_COMMIT
        && info.Type == mem::MEM_PRIVATE
        && info.Protect == mem::PAGE_READWRITE
        && (info.BaseAddress as usize).saturating_add(info.RegionSize) >= at.saturating_add(len)
}

fn hr<T>(result: &windows::core::Result<T>) -> String {
    match result {
        Ok(_) => "ok".to_owned(),
        Err(e) => format!("REFUSED {:#010x} ({})", e.code().0, e.message().trim()),
    }
}

/// A queue, a list and a fence of the probe's own on `device`: nothing of
/// the host's submissions is touched.
pub(crate) struct Rig {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    done: u64,
    event: HANDLE,
}

impl Drop for Rig {
    fn drop(&mut self) {
        // SAFETY: our event.
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.event);
        }
    }
}

impl Rig {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Rig> {
        // SAFETY: plain creation of objects of our own.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
            list.Close()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Rig { device: device.clone(), queue, allocator, list, fence, done: 0, event })
        }
    }

    /// Records with `record`, runs it and waits (ten seconds at most).
    fn run(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> windows::core::Result<()> {
        // SAFETY: our own list and queue, one run at a time.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            record(&self.list);
            self.list.Close()?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.done += 1;
            self.queue.Signal(&self.fence, self.done)?;
            self.fence.SetEventOnCompletion(self.done, self.event)?;
            if WaitForSingleObject(self.event, 10_000).0 != 0 {
                return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
            }
            self.device.GetDeviceRemovedReason()
        }
    }

    fn committed(&self, kind: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> windows::core::Result<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(size, D3D12_RESOURCE_FLAG_NONE), state, None, &mut buffer)?
        };
        buffer.ok_or_else(windows::core::Error::empty)
    }

    /// What the GPU reads of `size` bytes of `resource` from `offset`.
    pub(crate) fn fetch(&mut self, resource: &ID3D12Resource, offset: u64, size: usize) -> windows::core::Result<Vec<u8>> {
        let back = self.committed(D3D12_HEAP_TYPE_READBACK, size as u64, D3D12_RESOURCE_STATE_COPY_DEST)?;
        // SAFETY: two live buffers, the range inside both.
        self.run(|list| unsafe { list.CopyBufferRegion(&back, 0, resource, offset, size as u64) })?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds `size` bytes until unmapped.
        unsafe {
            back.Map(0, None, Some(&mut data))?;
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), size).to_vec();
            back.Unmap(0, None);
            Ok(bytes)
        }
    }

    /// The GPU writes `bytes` at `offset` of `resource` (a copy).
    pub(crate) fn store(&mut self, resource: &ID3D12Resource, offset: u64, bytes: &[u8]) -> windows::core::Result<()> {
        let up = self.committed(D3D12_HEAP_TYPE_UPLOAD, bytes.len() as u64, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let mut data = std::ptr::null_mut();
        // SAFETY: the mapping holds the buffer's bytes until unmapped.
        unsafe {
            up.Map(0, None, Some(&mut data))?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
            up.Unmap(0, None);
        }
        // SAFETY: two live buffers, the range inside both.
        self.run(|list| unsafe { list.CopyBufferRegion(resource, offset, &up, 0, bytes.len() as u64) })
    }

    /// A compute shader stores, through a root unordered-access view at
    /// `gpu`, the sum of the buffer's first two words in its third.
    fn shade(&mut self, gpu: u64) -> windows::core::Result<()> {
        const SOURCE: &str = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer b : register(u0);\n[RootSignature(RS)]\n[numthreads(1, 1, 1)]\nvoid main() { b.Store(8, b.Load(0) + b.Load(4)); }\n";
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; then the
        // blob's own bytes, which hold the root signature too.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            D3DCompile(SOURCE.as_ptr().cast(), SOURCE.len(), s!("inplace"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None)?;
            let code = code.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        // SAFETY: an open list of ours; the view names a live buffer.
        self.run(|list| unsafe {
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootUnorderedAccessView(0, gpu);
            list.Dispatch(1, 1, 1);
        })
    }

    /// Milliseconds the card takes to copy `bytes` of `from` into its own
    /// memory, the best of three.
    fn copy_ms(&mut self, from: &ID3D12Resource, bytes: u64) -> windows::core::Result<f64> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut to: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc(bytes, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COMMON, None, &mut to)?
        };
        let to = to.ok_or_else(windows::core::Error::empty)?;
        let mut best = f64::MAX;
        for _ in 0..3 {
            let started = std::time::Instant::now();
            // SAFETY: two live buffers of `bytes` bytes or more.
            self.run(|list| unsafe { list.CopyBufferRegion(&to, 0, from, 0, bytes) })?;
            best = best.min(started.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(best)
    }
}

fn fill(at: *mut u8, len: usize, seed: u8) {
    for i in 0..len {
        // SAFETY: the caller's own committed memory of `len` bytes.
        unsafe { at.add(i).write((i as u8).wrapping_mul(31).wrapping_add(seed)) };
    }
}

fn same(at: *const u8, bytes: &[u8]) -> bool {
    // SAFETY: the caller's own committed memory of that length.
    unsafe { std::slice::from_raw_parts(at, bytes.len()) == bytes }
}

/// The process's working set in MB.
fn working_set_mb() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut counters = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut counters, counters.cb) };
    counters.WorkingSetSize as u64 >> 20
}

/// What the probe found. The lines are the whole account; the flags are
/// what the stages build on.
#[derive(Default)]
pub(crate) struct Probe {
    pub(crate) lines: Vec<String>,
    /// A part of private, write-watched memory opens, a buffer in it shows
    /// the memory's bytes to the GPU, also those the CPU wrote afterwards.
    pub(crate) part_reads: bool,
    /// What the GPU writes there (a copy, and a shader through unordered
    /// access) the CPU reads at the memory's address.
    pub(crate) part_writes: bool,
    /// The same two for a committed section, through a view of it.
    pub(crate) section_reads: bool,
    pub(crate) section_writes: bool,
    /// The section's heap outlives the view: the GPU's write with no view
    /// mapped shows in a view mapped afterwards.
    pub(crate) section_outlives_views: bool,
    /// A section made with `SEC_RESERVE` (as `xmem` makes the page pool)
    /// was refused.
    pub(crate) reserved_section_refused: bool,
}

/// Tries the openings on memory of the probe's own, made the way `xmem`
/// makes title memory, with a queue of its own on `device`; `memory`
/// gives the card's memory account (`Host::video_memory`) where there is
/// one. Nothing of the title's is touched. `mb` is the size of the cost
/// measurement (0 leaves it out).
pub(crate) fn probe(device: &ID3D12Device, memory: &dyn Fn() -> Option<[u64; 4]>, mb: usize) -> Probe {
    let mut p = Probe::default();
    let mut rig = match Rig::new(device) {
        Ok(rig) => rig,
        Err(e) => {
            p.lines.push(format!("no queue of its own: {e}"));
            return p;
        }
    };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query that fills our structure.
    let _ = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32) };
    p.lines.push(format!(
        "the device: ID3D12Device3 {}, ID3D12Device13 {} (parts of an allocation); cross-adapter row-major textures {}; heap tier {}",
        device.cast::<ID3D12Device3>().is_ok(),
        device.cast::<ID3D12Device13>().is_ok(),
        options.CrossAdapterRowMajorTextureSupported.as_bool(),
        options.ResourceHeapTier.0
    ));
    // SAFETY: memory of the probe's own, made and released here; every
    // address used lies inside it.
    unsafe {
        private(&mut p, &mut rig);
        section(&mut p, &mut rig);
        if mb > 0 {
            cost(&mut p, &mut rig, memory, mb);
        }
    }
    p.lines.push(format!(
        "VERDICT: private memory in place: reads {}, writes {}; the page pool's section in place: reads {}, writes {}, whatever the views do {}; \
         a reserved section is refused {} (the pool must be made committed to be opened)",
        p.part_reads, p.part_writes, p.section_reads, p.section_writes, p.section_outlives_views, p.reserved_section_refused
    ));
    p
}

fn describe(heap: &ID3D12Heap) -> String {
    // SAFETY: a plain query.
    let d = unsafe { heap.GetDesc() };
    format!(
        "heap of {} KiB: type {} (4 = custom), CPU pages {} (3 = write-back), pool {} (1 = the PC's memory), alignment {}, flags {:#x} (0x1 shared, 0x20 cross-adapter, 0x200 write watch, 0x400 shader atomics)",
        d.SizeInBytes >> 10,
        d.Properties.Type.0,
        d.Properties.CPUPageProperty.0,
        d.Properties.MemoryPoolPreference.0,
        d.Alignment,
        d.Flags.0
    )
}

/// Private memory, reserved as `xmem` reserves the title's heaps
/// (committed, read-write, write-watched): a part of it opened.
unsafe fn private(p: &mut Probe, rig: &mut Rig) {
    const SIZE: usize = 64 * K64;
    // SAFETY (the whole function): the allocation below, `SIZE` bytes.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), SIZE, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
        if base.is_null() {
            p.lines.push("private memory: none to try with".to_owned());
            return;
        }
        // The part: 16 pages from the 16th on.
        let (at, bytes) = (base.add(16 * K64), 16 * K64);
        let whole = open(&rig.device, From::Region(base as usize));
        p.lines.push(format!("private memory, the whole allocation (OpenExistingHeapFromAddress): {}", hr(&whole)));
        drop(whole);
        let opened = open(&rig.device, From::Part(at as usize, bytes));
        p.lines.push(format!("private memory, a part of it (OpenExistingHeapFromAddress1): {}", hr(&opened)));
        if let Ok(heap) = &opened {
            p.lines.push(format!("  {}", describe(heap)));
            let placed = place(&rig.device, heap, K64 as u64, 4 * K64 as u64);
            p.lines.push(format!("  a buffer placed in it (cross-adapter, unordered access): {}", hr(&placed)));
            if let Ok(buffer) = &placed {
                let memory = at.add(K64);
                fill(memory, 4 * K64, 1);
                let first = rig.fetch(buffer, 0, 4 * K64).is_ok_and(|got| same(memory, &got));
                fill(memory, 4 * K64, 77);
                let second = rig.fetch(buffer, 0, 4 * K64).is_ok_and(|got| same(memory, &got));
                p.part_reads = first && second;
                p.lines.push(format!("  the GPU reads the memory's bytes: {first}; and those the CPU wrote afterwards, with no call in between: {second}"));
                mem::ResetWriteWatch(base.cast(), SIZE);
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x5a).collect();
                let copied = rig.store(buffer, 4096, &new).is_ok() && same(memory.add(4096), &new);
                let (mut found, mut count, mut granularity) = ([0usize; 64], 64usize, 0u32);
                let watched = mem::GetWriteWatch(0, base.cast(), SIZE, found.as_mut_ptr().cast(), &mut count, &mut granularity) == 0;
                memory.cast::<[u32; 3]>().write([40, 2, 0]);
                let shaded = rig.shade(buffer.GetGPUVirtualAddress());
                let shader = shaded.is_ok() && memory.cast::<[u32; 3]>().read()[2] == 42;
                p.part_writes = copied && shader;
                p.lines.push(format!(
                    "  the CPU reads at the memory's address what the GPU wrote: by a copy {copied}; by a shader through unordered access {shader} ({}); \
                     write watching saw {} of the copy's 16 pages{}",
                    hr(&shaded),
                    if watched { count } else { 0 },
                    if watched { "" } else { " (the asking failed)" }
                ));
            }
            // What the title can still do with the pages while the heap stands.
            let mut old = 0;
            let protect_in = mem::VirtualProtect(at.add(8 * K64).cast(), K64, mem::PAGE_READONLY, &mut old) != 0;
            if protect_in {
                mem::VirtualProtect(at.add(8 * K64).cast(), K64, mem::PAGE_READWRITE, &mut old);
            }
            let decommit_in = mem::VirtualFree(at.add(9 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
            let decommit_out = mem::VirtualFree(base.add(40 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
            p.lines.push(format!(
                "  with the heap standing, the title's own calls: read-only inside the part {protect_in}, decommit inside {decommit_in}, decommit outside {decommit_out} \
                 (false inside means the heap must go before the title frees or guards those pages)"
            ));
            drop(placed);
        }
        drop(opened);
        let freed = mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE) != 0;
        p.lines.push(format!("  released after the heap went: {freed}"));
    }
}

/// A section and a view of it in a placeholder, as `xmem` maps physical
/// pages: reserved (as it is made today) and committed.
unsafe fn section(p: &mut Probe, rig: &mut Rig) {
    const SIZE: usize = 32 * K64;
    // SAFETY (the whole function): the sections, placeholder and views
    // made below.
    unsafe {
        let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let reserved = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_RESERVE, 0, SIZE as u32, std::ptr::null());
        if !reserved.is_null() {
            let opened = open(&rig.device, From::Section(reserved as usize));
            p.reserved_section_refused = opened.is_err();
            p.lines.push(format!("a section made reserved, as the page pool is today (OpenExistingHeapFromFileMapping): {}", hr(&opened)));
            drop(opened);
            windows_sys::Win32::Foundation::CloseHandle(reserved);
        }
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, 0, SIZE as u32, std::ptr::null());
        let hole = mem::VirtualAlloc2(process, std::ptr::null(), SIZE, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0).cast::<u8>();
        if handle.is_null() || hole.is_null() {
            p.lines.push("a committed section: none to try with".to_owned());
            return;
        }
        // Pages 4..12 of the section at the placeholder's start.
        mem::VirtualFree(hole.cast(), 8 * K64, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
        let view = mem::MapViewOfFile3(handle, process, hole.cast(), (4 * K64) as u64, 8 * K64, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
        let opened = open(&rig.device, From::Section(handle as usize));
        p.lines.push(format!("a section made committed (OpenExistingHeapFromFileMapping): {}", hr(&opened)));
        let mut unmapped = false;
        if let (Ok(heap), false) = (&opened, view.Value.is_null()) {
            p.lines.push(format!("  {}", describe(heap)));
            // The section's page 5 is the view's second page.
            let placed = place(&rig.device, heap, 5 * K64 as u64, 2 * K64 as u64);
            p.lines.push(format!("  a buffer placed at the section's offset of a view's pages: {}", hr(&placed)));
            if let Ok(buffer) = &placed {
                let memory = hole.add(K64);
                fill(memory, 2 * K64, 3);
                p.section_reads = rig.fetch(buffer, 0, 2 * K64).is_ok_and(|got| same(memory, &got));
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x33).collect();
                p.section_writes = rig.store(buffer, 0, &new).is_ok() && same(memory, &new);
                // The guard of `watch.rs`: the view read-only.
                let mut old = 0;
                let guarded = mem::VirtualProtect(memory.cast(), K64, mem::PAGE_READONLY, &mut old) != 0;
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x44).collect();
                let through = rig.store(buffer, 0, &new).is_ok() && same(memory, &new);
                // The view goes; the GPU writes; another view shows it.
                unmapped = mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0;
                let new: Vec<u8> = (0..K64).map(|i| (i as u8) ^ 0x55).collect();
                let stored = rig.store(buffer, 0, &new).is_ok();
                let other = mem::MapViewOfFile(handle, mem::FILE_MAP_WRITE, 0, (5 * K64) as u32, K64);
                p.section_outlives_views = unmapped && stored && !other.Value.is_null() && same(other.Value.cast(), &new);
                p.lines.push(format!(
                    "  the GPU reads the view's bytes {}; the CPU reads through the view what the GPU wrote {}; the view made read-only under the heap {guarded}, \
                     and the GPU writes it all the same {through}; the view unmapped under the heap {unmapped}, the GPU's write then shows in a view mapped afterwards {}",
                    p.section_reads, p.section_writes, p.section_outlives_views
                ));
                if !other.Value.is_null() {
                    mem::UnmapViewOfFile(other);
                }
            }
        }
        drop(opened);
        if !unmapped && !view.Value.is_null() {
            mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER);
        }
        windows_sys::Win32::Foundation::CloseHandle(handle);
        // The placeholder was split in two: each half is released.
        mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
        mem::VirtualFree(hole.add(8 * K64).cast(), 0, mem::MEM_RELEASE);
    }
}

/// What opening costs, on `mb` MB each of private memory never touched
/// and of a committed section never touched: the time, the working set,
/// the card's account of the PC's memory shared with it; and how fast the
/// card copies out of such a heap against a shared buffer of today's kind.
unsafe fn cost(p: &mut Probe, rig: &mut Rig, memory: &dyn Fn() -> Option<[u64; 4]>, mb: usize) {
    let bytes = mb << 20;
    let shared = || memory().map_or(0, |m| m[3] >> 20);
    let ms = |speed: Option<f64>| speed.map_or("?".to_owned(), |ms| format!("{ms:.1}"));
    // SAFETY (the whole function): the allocation and the section below.
    unsafe {
        let base = mem::VirtualAlloc(std::ptr::null(), bytes, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
        if !base.is_null() {
            let (set, account, started) = (working_set_mb(), shared(), std::time::Instant::now());
            let opened = open(&rig.device, From::Part(base as usize, bytes));
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let placed = opened.as_ref().ok().and_then(|heap| place(&rig.device, heap, 0, bytes as u64).ok());
            let speed = placed.as_ref().and_then(|buffer| rig.copy_ms(buffer, bytes as u64).ok());
            p.lines.push(format!(
                "cost, {mb} MB of private memory never touched: {}; opened in {took:.1} ms; working set {set} -> {} MB; shared with the card {account} -> {} MB; \
                 the card copies it out in {} ms",
                hr(&opened),
                working_set_mb(),
                shared(),
                ms(speed)
            ));
            drop((placed, opened));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, (bytes as u64 >> 32) as u32, bytes as u32, std::ptr::null());
        if !handle.is_null() {
            let (set, account, started) = (working_set_mb(), shared(), std::time::Instant::now());
            let opened = open(&rig.device, From::Section(handle as usize));
            let took = started.elapsed().as_secs_f64() * 1000.0;
            let (set_opened, account_opened) = (working_set_mb(), shared());
            let placed = opened.as_ref().ok().and_then(|heap| place(&rig.device, heap, 0, bytes as u64).ok());
            let speed = placed.as_ref().and_then(|buffer| rig.copy_ms(buffer, bytes as u64).ok());
            p.lines.push(format!(
                "cost, {mb} MB of a committed section never touched: {}; opened in {took:.1} ms; working set {set} -> {set_opened} -> after the card read all of it {} MB; \
                 shared with the card {account} -> {account_opened} -> {} MB; the card copies it out in {} ms",
                hr(&opened),
                working_set_mb(),
                shared(),
                ms(speed)
            ));
            drop((placed, opened));
            windows_sys::Win32::Foundation::CloseHandle(handle);
        }
        // Today's kind of host copy, for the comparison.
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let made = rig.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc(bytes as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        );
        if let (Ok(()), Some(buffer)) = (made, buffer) {
            let speed = rig.copy_ms(&buffer, bytes as u64).ok();
            p.lines.push(format!("cost, for comparison: the card copies {mb} MB out of a shared buffer of today's kind in {} ms", ms(speed)));
        }
    }
}

// The census: which of the title memory that has host copies today could
// be opened, and by which opening.

/// Counts and bytes by kind, in the order of [`KINDS`].
#[derive(Default, Clone, Copy)]
struct Tally([(u64, u64); 6]);

const KINDS: [&str; 6] = [
    "private, committed whole (a part can be opened)",
    "view memory, one run of a section (one placed buffer)",
    "view memory, scattered pages",
    "view memory with unmapped pages",
    "private but not committed whole, or guarded",
    "other",
];

fn kind_of(at: usize, len: usize, known: &mut Vec<(usize, usize)>) -> usize {
    match cover(at, len) {
        Cover::Run(..) => return 1,
        Cover::Scattered => return 2,
        Cover::Holes => return 3,
        Cover::None => {}
    }
    let end = at + len;
    if known.iter().any(|&(from, to)| from <= at && end <= to) {
        return 0;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { mem::VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    if n == 0 {
        return 5;
    }
    let reach = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    if info.Type == mem::MEM_PRIVATE && info.State == mem::MEM_COMMIT && info.Protect == mem::PAGE_READWRITE {
        known.push((info.BaseAddress as usize, reach));
        return if reach >= end { 0 } else { 4 };
    }
    match info.Type {
        mem::MEM_PRIVATE => 4,
        mem::MEM_MAPPED => 3,
        _ => 5,
    }
}

/// The census lines for `spans` (start, bytes, whether a window outside
/// buffers).
fn census_of(spans: &[(u64, u64, bool)]) -> Vec<String> {
    let mut known = Vec::new();
    let (mut buffers, mut windows) = (Tally::default(), Tally::default());
    for &(start, len, window) in spans {
        let kind = kind_of(start as usize, len as usize, &mut known);
        let tally = if window { &mut windows } else { &mut buffers };
        tally.0[kind].0 += 1;
        tally.0[kind].1 += len;
    }
    let mut lines = Vec::new();
    for (name, tally) in [("title buffers", buffers), ("windows outside buffers", windows)] {
        let all = tally.0.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        lines.push(format!("census, {name}: {} of {} MB", all.0, all.1 >> 20));
        for (kind, &(n, bytes)) in KINDS.iter().zip(&tally.0) {
            if n > 0 {
                lines.push(format!("census,   {kind}: {n} of {} MB", bytes >> 20));
            }
        }
    }
    let v = views();
    let (count, bytes) = (v.views.len(), v.views.values().map(|view| view.0 as u64).sum::<u64>());
    let pages = v.views.values().filter(|view| view.0 == K64).count();
    let big = v.views.values().map(|view| view.0).max().unwrap_or(0);
    lines.push(format!(
        "census, the title's views of physical pages: {count} of {} MB; {pages} of them one 64 KiB page; the longest {} MB",
        bytes >> 20,
        big >> 20
    ));
    for &(_, bytes, committed) in &v.sections {
        lines.push(format!(
            "census, a section of {} MB, {}",
            bytes >> 20,
            if committed { "committed: it can be opened as one heap" } else { "reserved: refused as a heap until it is made with SEC_COMMIT" }
        ));
    }
    lines
}

/// With [`probe_level`] 2: one part of the title's own private memory
/// (the start of the biggest such title buffer, 4 MiB at most) is opened
/// for a moment, a buffer placed, 64 KiB read by the GPU and compared
/// with what the CPU reads there (the title may be writing it meanwhile:
/// the count of equal bytes is given), and all of it released. While the
/// heap stands (milliseconds) a `VirtualFree` of the title's on those
/// pages would fail.
fn real_part(spans: &[(u64, u64, bool)]) -> Vec<String> {
    let Some(host) = crate::host::host() else {
        return Vec::new();
    };
    let mut known = Vec::new();
    let found = spans
        .iter()
        .filter(|s| !s.2 && s.1 >= 2 * K64 as u64)
        .filter(|s| kind_of(s.0 as usize, s.1 as usize, &mut known) == 0)
        .max_by_key(|s| s.1);
    let Some(&(start, len, _)) = found else {
        return vec!["the title's memory: no title buffer in private, committed memory to try".to_owned()];
    };
    let at = (start as usize).next_multiple_of(K64);
    let bytes = ((start + len) as usize).saturating_sub(at).min(4 << 20) & !(K64 - 1);
    if bytes == 0 || !private_whole(at, bytes) {
        return vec!["the title's memory: the buffer found holds no whole 64 KiB page that is still committed".to_owned()];
    }
    let mut lines = Vec::new();
    let (set, started) = (working_set_mb(), std::time::Instant::now());
    let opened = open(&host.device, From::Part(at, bytes));
    lines.push(format!(
        "the title's memory, {} KiB at {at:#x} (of the title buffer {start:#x}+{len:#x}): {}; in {:.1} ms; working set {set} -> {} MB",
        bytes >> 10,
        hr(&opened),
        started.elapsed().as_secs_f64() * 1000.0,
        working_set_mb()
    ));
    if let Ok(heap) = &opened {
        let placed = place(&host.device, heap, 0, bytes as u64);
        lines.push(format!("  a buffer placed over it: {}", hr(&placed)));
        if let (Ok(buffer), Ok(mut rig)) = (&placed, Rig::new(&host.device)) {
            let mut before = vec![0u8; K64];
            crate::host::copy_mapped(before.as_mut_ptr(), at as *const u8, K64, false);
            let got = rig.fetch(buffer, 0, K64);
            let mut after = vec![0u8; K64];
            crate::host::copy_mapped(after.as_mut_ptr(), at as *const u8, K64, false);
            match got {
                Ok(got) => {
                    let equal = (0..K64).filter(|&i| got[i] == before[i] || got[i] == after[i]).count();
                    let zeros = got.iter().filter(|&&b| b == 0).count();
                    lines.push(format!(
                        "  the GPU read 64 KiB of the title's own bytes: {equal} of {K64} equal to what the CPU read just before or just after ({zeros} of them zero)"
                    ));
                }
                Err(e) => lines.push(format!("  the GPU's read failed: {e}")),
            }
        }
    }
    lines
}

/// Called once a second by the thread that submits, before a submission
/// (`host::sweep`): with [`probe_level`], the probe at the first call, the
/// census (on a thread of its own: it asks Windows about every copy) 30
/// and 150 seconds later.
pub(crate) fn tick() {
    if level() > 0 {
        say();
    }
    if probe_level() == 0 {
        return;
    }
    static STARTED: AtomicU64 = AtomicU64::new(0);
    static DONE: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms().max(1);
    let started = match STARTED.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => {
            let Some(host) = crate::host::host() else {
                return;
            };
            let mb = std::env::var("VICTORY_INPLACE_PROBE_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64usize);
            let took = std::time::Instant::now();
            let probe = probe(&host.device, &|| host.video_memory(), mb.min(1024));
            for line in &probe.lines {
                tracing::info!("in place probe: {line}");
            }
            tracing::info!("in place probe: took {:.0} ms", took.elapsed().as_secs_f64() * 1000.0);
            now
        }
        Err(started) => started,
    };
    let due = match DONE.load(Ordering::Relaxed) {
        0 => now >= started + 30_000,
        1 => now >= started + 150_000,
        _ => false,
    };
    if due {
        let which = DONE.fetch_add(1, Ordering::Relaxed);
        std::thread::spawn(move || {
            let spans = crate::shadow::spans();
            for line in census_of(&spans) {
                tracing::info!("in place {line}");
            }
            if which == 0 && probe_level() >= 2 {
                for line in real_part(&spans) {
                    tracing::info!("in place probe: {line}");
                }
            }
        });
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Views as the runtime tells them: a range inside one view, or over
    /// views that continue each other in one section, is one run; over
    /// views from elsewhere it is scattered; over a gap it has holes.
    #[test]
    fn the_views_say_how_much_of_a_range_is_there() {
        const K64: usize = 64 << 10;
        // Addresses nothing has: only the record is asked.
        let at = 0x7ff1_0000_0000_usize;
        for (block, blocks) in [(0, 1), (1, 1), (4, 2)] {
            super::title_memory_view(at + block * K64, blocks * K64, 7, 0);
        }
        let shown = |from: usize, len: usize| super::shown_bytes(at + from, len);
        assert_eq!(shown(0, 8 * K64), Some(4 * K64 as u64));
        assert_eq!(shown(100, K64), Some(K64 as u64));
        assert_eq!(shown(K64 + 100, 2 * K64), Some(K64 as u64 - 100));
        assert_eq!(shown(5 * K64 + 1, 10), Some(10));
        assert_eq!(shown(2 * K64, 2 * K64), None);
        assert_eq!(shown(6 * K64, 2 * K64), None);
        // The same as runs: views that touch are one, cut to the range.
        let runs = |from: usize, len: usize| super::shown_runs(at + from, len);
        assert_eq!(runs(0, 8 * K64), vec![(at, 2 * K64), (at + 4 * K64, 2 * K64)]);
        assert_eq!(runs(100, K64), vec![(at + 100, K64)]);
        assert_eq!(runs(5 * K64 + 1, 10), vec![(at + 5 * K64 + 1, 10)]);
        assert_eq!(runs(2 * K64, 2 * K64), vec![]);
        super::views_gone(at + K64, K64);
        assert_eq!(shown(0, 2 * K64), Some(K64 as u64));
        assert_eq!(runs(0, 2 * K64), vec![(at, K64)]);
        super::views_gone(at, 8 * K64);
        assert_eq!(shown(0, 8 * K64), None);
    }

    #[test]
    fn b162_private_free_view_exclusion_requires_exact_nonoverlap() {
        let mut views = BTreeMap::new();
        views.insert(0x10000, (K64, 9, 0, 0));
        views.insert(0x40000, (K64, 9, K64 as u64, 0));
        assert!(no_shown_views_in(&views, 0x20000, 0x20000));
        assert!(!no_shown_views_in(&views, 0x1ffff, 1));
        assert!(!no_shown_views_in(&views, 0x20000, 0x20001));
        assert!(!no_shown_views_in(&views, 0x8000, 0x50000));
        assert!(no_shown_views_in(&views, 0x50000, 1));
        assert!(!no_shown_views_in(&views, usize::MAX - 1, 3));
        assert!(!no_shown_views_in(&views, 0x20000, 0));
        views.insert(usize::MAX - 4, (8, 10, 0, 0));
        assert!(!no_shown_views_in(&views, usize::MAX - 2, 1));
    }

    #[test]
    fn b162_recorded_section_write_scan_refuses_unknown_and_finds_alias() {
        let base = 0x7ff2_0000_0000usize;
        let alias = base + 4 * K64;
        title_memory_view(base, K64, 91, 0);
        title_memory_view(alias, K64, 91, 0);
        let span = SectionBytes::new(91, 32, 32).unwrap();
        let known = [Some(span)];
        let unknown = [Some(span), None];
        let empty: [Option<SectionBytes>; 0] = [];
        let results = [
            section_write_conflict(known.into_iter(), alias + 31, 2),
            !section_write_conflict(known.into_iter(), alias + 64, 1),
            !section_write_conflict(known.into_iter(), base + 2 * K64, 1),
            section_write_conflict(unknown.into_iter(), base + 2 * K64, 1),
            !section_write_conflict(empty.into_iter(), alias, K64),
            !section_write_conflict(unknown.into_iter(), alias, 0),
        ];
        views_gone(base, K64);
        views_gone(alias, K64);
        assert!(results.into_iter().all(|result| result));
    }

    #[test]
    fn cpu_b178_section_generation_separates_reused_handles_and_watcher_aliases() {
        // Model deterministic numeric handle reuse with the real
        // registration and view-notification paths; never map this handle.
        let handle = 0x1780001;
        let old_at = 0x7ff4_1000_0000usize;
        let old_alias = old_at + 4 * K64;
        let next_at = old_at + K64;
        title_memory_section(handle, 2 * K64 as u64, true);
        title_memory_view(old_at, K64, handle, 0);
        title_memory_view(old_alias, K64, handle, 0);
        let (_, _, old, _) = native_section_backing(old_at, 1).unwrap();
        let old_bytes = SectionBytes::with_identity(old, 0, 64).unwrap();
        assert_eq!(pages_of(old_at), vec![old_at, old_alias]);
        title_memory_section_gone(handle);
        // Same capacity and same numeric handle must not admit a stale
        // view. A new mapping immediately adjacent is a distinct run.
        title_memory_section(handle, 2 * K64 as u64, true);
        title_memory_view(next_at, K64, handle, 0);
        let (_, _, new, _) = native_section_backing(next_at, 1).unwrap();
        assert_ne!(old, new);
        assert!(native_section_backing(old_at, 1).is_none());
        assert!(beside(old_at, 1).is_none());
        assert!(map_native_section(old, 0, K64 as u64).is_err());
        assert_eq!(cover(old_at, 2 * K64), Cover::Scattered);
        assert_eq!(pages_of(next_at), vec![next_at]);
        assert_eq!(views_of_section(handle, 0, K64), vec![(next_at, K64)]);
        assert!(section_cpu_conflict(&[old_bytes], old_alias, 1));
        assert!(!section_cpu_conflict(&[old_bytes], next_at, 1));
        let new_bytes = SectionBytes::with_identity(new, 0, 64).unwrap();
        assert!(!old_bytes.same_section(new_bytes));
        assert!(!old_bytes.overlaps(new_bytes));
        let unknown = SectionBytes::with_identity(SectionIdentity { handle, generation: 0 }, 0, 64).unwrap();
        assert!(unknown.overlaps(new_bytes));
        assert!(!unknown.same_section(unknown));
        // Duplicate live registration is not proof of another allocation.
        title_memory_section(handle, 2 * K64 as u64, true);
        assert!(native_section_backing(next_at, 1).is_none());
        assert!(map_native_section(new, 0, K64 as u64).is_err());
        // Refusing a native placement must not sever CPU watcher aliases
        // if the duplicate registration actually named the same section.
        let ambiguous_alias = next_at + 6 * K64;
        title_memory_view(ambiguous_alias, K64, handle, 0);
        assert_eq!(pages_of(next_at), vec![next_at, ambiguous_alias]);
        assert!(native_section_backing(ambiguous_alias, 1).is_none());
        assert!(section_cpu_conflict(&[new_bytes], ambiguous_alias, 1));
        views_gone(old_at, 2 * K64);
        views_gone(old_alias, K64);
        views_gone(ambiguous_alias, K64);
        title_memory_section_gone(handle);
    }

    #[test]
    fn views_say_what_one_placed_buffer_could_show() {
        let mut views = BTreeMap::new();
        let at = 0x7_0000_0000usize;
        views.insert(at, (4 * K64, 9, 16 * K64 as u64, 0));
        // Continues the first in the section.
        views.insert(at + 4 * K64, (2 * K64, 9, 20 * K64 as u64, 0));
        // Follows in address, from elsewhere in the section.
        views.insert(at + 6 * K64, (K64, 9, 3 * K64 as u64, 0));
        // After a gap of one page.
        views.insert(at + 8 * K64, (K64, 9, 4 * K64 as u64, 0));
        assert_eq!(cover_in(&views, at + K64, 2 * K64), Cover::Run(9, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at + K64, 5 * K64), Cover::Run(9, 17 * K64 as u64));
        assert_eq!(cover_in(&views, at, 7 * K64), Cover::Scattered);
        assert_eq!(cover_in(&views, at + 6 * K64, 3 * K64), Cover::Holes);
        assert_eq!(cover_in(&views, at + 7 * K64, K64), Cover::None);
        assert_eq!(cover_in(&views, at - K64, 2 * K64), Cover::None);
    }

    #[test]
    fn mapping_boundary_overflow_is_not_a_contiguous_run() {
        let mut views = BTreeMap::new();
        let at = 0x7_0000_0000usize;
        views.insert(at, (2 * K64, 9, 0, 0));
        assert_eq!(cover_in(&views, at + K64, K64), Cover::Run(9, K64 as u64));
        assert_eq!(stretch_in(&views, at + K64, K64), Some((at, 2 * K64, 9, 0)));
        assert_eq!(cover_in(&views, at, usize::MAX), Cover::Holes);
        assert_eq!(stretch_in(&views, at, usize::MAX), None);
    }

    #[test]
    fn mapping_boundary_empty_remap_leaves_the_view_intact() {
        // Synthetic record only; neither a host resource nor memory is mapped.
        let at = 0x7_5000_0000usize;
        title_memory_view(at, 2 * K64, 79, 0);
        let outcome = std::panic::catch_unwind(|| views_gone(at + K64, 0));
        let before = cover(at, 2 * K64);
        // A nonempty remap still forgets the overlapping view.
        views_gone(at + K64, K64);
        assert_eq!(cover(at, K64), Cover::None);
        assert!(outcome.is_ok(), "empty remap must not panic");
        assert_eq!(before, Cover::Run(79, 0));
    }

    /// The stretch around a run: views on both sides that follow in memory
    /// and in the section, up to a view from elsewhere or a gap.
    #[test]
    fn b146_section_alias_hazards_across_five_views() {
        let mut views = BTreeMap::new();
        let base = 0x1000_0000usize;
        let page = K64;
        for i in 0..5 {
            views.insert(base + i * page, (page, 9, (i * page) as u64, 0));
        }
        let alias = base + 8 * page;
        views.insert(alias, (2 * page, 9, (2 * page) as u64, 0));
        let span = SectionBytes::new(9, (2 * page - 32) as u64, 64).unwrap();
        assert!(section_cpu_conflict_in(&views, &[span], base + 2 * page - 1, 2));
        assert!(section_cpu_conflict_in(&views, &[span], alias, 32));
        assert!(!section_cpu_conflict_in(&views, &[span], alias + 32, 1));
        assert!(!section_cpu_conflict_in(&views, &[span], base + 4 * page, page));
        assert!(!section_cpu_conflict_in(&views, &[span], alias, 0));
        views.insert(alias, (2 * page, 10, (2 * page) as u64, 0));
        assert!(!section_cpu_conflict_in(&views, &[span], alias, 32));
        assert!(section_cpu_conflict_in(&views, &[span], usize::MAX - 2, 4));
        assert_eq!(span.subrange(32, 32), SectionBytes::new(9, (2 * page) as u64, 32));
        assert!(span.subrange(32, 33).is_none());
    }

    #[test]
    fn a_stretch_is_the_views_around_a_run_that_follow_in_the_section() {
        let mut views = BTreeMap::new();
        let at = 0x7_2000_0000usize;
        // From elsewhere in the section, just below.
        views.insert(at - K64, (K64, 9, 40 * K64 as u64, 0));
        for (k, n) in [(0usize, 2usize), (2, 3), (5, 1)] {
            views.insert(at + k * K64, (n * K64, 9, ((10 + k) * K64) as u64, 0));
        }
        // Next in memory, of another section; then a gap.
        views.insert(at + 6 * K64, (K64, 8, 16 * K64 as u64, 0));
        views.insert(at + 8 * K64, (K64, 9, 18 * K64 as u64, 0));
        let whole = Some((at, 6 * K64, 9, 10 * K64 as u64));
        assert_eq!(stretch_in(&views, at + 3 * K64 + 5, 10), whole);
        assert_eq!(stretch_in(&views, at, 6 * K64), whole);
        assert_eq!(stretch_in(&views, at + 5 * K64, 2 * K64), None, "into the other section");
        assert_eq!(stretch_in(&views, at + 6 * K64, K64), Some((at + 6 * K64, K64, 8, 16 * K64 as u64)));
        assert_eq!(stretch_in(&views, at + 7 * K64, K64), None, "the gap");
    }

    /// What the runtime forgets when memory is mapped anew.
    #[test]
    fn remapped_memory_forgets_its_views() {
        let at = 0x7_4000_0000usize;
        title_memory_view(at, 4 * K64, 77, 0);
        title_memory_view(at + 4 * K64, K64, 77, 4 * K64 as u64);
        assert_eq!(cover(at, 5 * K64), Cover::Run(77, 0));
        // One page inside the first view goes: the whole view is forgotten
        // (the runtime maps and tells again what stays of it).
        views_gone(at + K64, K64);
        assert_eq!(cover(at, K64), Cover::None);
        assert_eq!(cover(at + 4 * K64, K64), Cover::Run(77, 4 * K64 as u64));
        views_gone(at + 4 * K64, K64);
        assert_eq!(cover(at + 4 * K64, K64), Cover::None);
    }

    /// Only private memory committed whole, read-write, is taken for a part.
    #[test]
    fn only_private_memory_committed_whole_is_a_part() {
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE, mem::PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert!(!private_whole(base as usize, K64), "reserved only");
            mem::VirtualAlloc(base.cast(), 4 * K64, mem::MEM_COMMIT, mem::PAGE_READWRITE);
            assert!(private_whole(base as usize, 4 * K64));
            assert!(private_whole(base as usize + K64, 2 * K64));
            assert!(!private_whole(base as usize, 5 * K64), "reaches into the reserved half");
            let mut old = 0;
            mem::VirtualProtect(base.cast(), K64, mem::PAGE_READONLY, &mut old);
            assert!(!private_whole(base as usize, 2 * K64), "a guarded page");
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    pub(crate) fn warp() -> Option<ID3D12Device> {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::*;
        // SAFETY: plain DXGI queries and device creation on the software
        // adapter; a card is never opened.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                return None;
            }
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
            device
        }
    }

    /// The probe, whole, on the software adapter: the same calls the card
    /// gets. The runtime's and the kernel's rules hold there; the card's
    /// driver is what a run with `VICTORY_INPLACE_PROBE=1` adds.
    #[test]
    fn warp_probe_opens_title_like_memory_and_the_gpu_sees_its_bytes() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            eprintln!("no ID3D12Device13 here: parts of an allocation cannot be opened");
            return;
        }
        let probe = probe(&device, &|| None, 4);
        for line in &probe.lines {
            eprintln!("in place probe: {line}");
        }
        assert!(probe.part_reads, "the GPU reads private memory in place");
        assert!(probe.part_writes, "GPU writes land in private memory");
        assert!(probe.section_reads && probe.section_writes, "a committed section in place");
        assert!(probe.section_outlives_views, "the section's heap does not depend on views");
        assert!(probe.reserved_section_refused, "a reserved section is refused");
    }

    /// Stage 1's own call on the software adapter: a title buffer that
    /// begins and ends off the 64 KiB lines is placed over its pages, the
    /// GPU reads the buffer's bytes at the offset the views use, and its
    /// write lands at the title's address. Memory that is not committed
    /// whole is turned down without asking the host.
    #[test]
    fn warp_a_title_buffer_in_place_shows_its_bytes_at_its_offset() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = warp() else { return };
        if device.cast::<ID3D12Device13>().is_err() {
            return;
        }
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT | MEM_WRITE_WATCH, mem::PAGE_READWRITE).cast::<u8>();
            let (start, len) = (base as u64 + K64 as u64 + 0x1230, 2 * K64 as u64 + 5);
            let placed = place_part(&device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x1230);
            assert_eq!(placed.gpu, placed.buffer.GetGPUVirtualAddress() + 0x1230);
            assert_eq!(placed.buffer.GetDesc().Width, 3 * K64 as u64, "the pages that hold the buffer");
            let mut rig = Rig::new(&device).unwrap();
            fill(start as *mut u8, len as usize, 7);
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(same(start as *const u8, &got), "the GPU reads the title buffer's bytes");
            rig.store(&placed.buffer, placed.bias + 16, &[0xa5; 64]).unwrap();
            assert!(same((start + 16) as *const u8, &[0xa5; 64]), "the GPU's write is at the title's address");
            drop(placed);
            // Half of it decommitted: turned down, the host not asked.
            // The heap lets go of the pages a moment after its last
            // reference, if the adapter is busy with other tests' work.
            let gone = (0..500).any(|_| {
                let done = mem::VirtualFree(base.add(2 * K64).cast(), K64, mem::MEM_DECOMMIT) != 0;
                if !done {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                done
            });
            assert!(gone, "the heap keeps the pages");
            assert!(matches!(place_part(&device, start, len), Err(None)));
            mem::VirtualFree(base.cast(), 0, mem::MEM_RELEASE);
        }
    }

    /// The census names each kind of memory.
    #[test]
    fn census_tells_private_memory_from_views() {
        // SAFETY: an allocation of the test's own.
        unsafe {
            let base = mem::VirtualAlloc(std::ptr::null(), 8 * K64, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as u64;
            let view = 0x7_8000_0000u64;
            title_memory_view(view as usize, 2 * K64, 5, 0);
            title_memory_view(view as usize + 2 * K64, K64, 5, 9 * K64 as u64);
            let lines = census_of(&[(base, 2 * K64 as u64, false), (base + 4 * K64 as u64, K64 as u64, true), (view, K64 as u64, true), (view, 3 * K64 as u64, false)]);
            let text = lines.join("\n");
            assert!(text.contains("census, title buffers: 2 of"), "{text}");
            assert!(text.contains("census,   private, committed whole (a part can be opened): 1 of"), "{text}");
            assert!(text.contains("census,   view memory, scattered pages: 1 of"), "{text}");
            assert!(text.contains("census,   view memory, one run of a section (one placed buffer): 1 of"), "{text}");
            views_gone(view as usize, 3 * K64);
            mem::VirtualFree(base as *mut c_void, 0, mem::MEM_RELEASE);
        }
    }
}
