//! The title's buffer copies, done on the card at their place in the list
//! (`VICTORY_COPIES_IN_PLACE`, on by default; `0`: all at submission, on the
//! CPU, as before).
//!
//! A buffer copy was done in title memory when its list was submitted, before
//! any draw of the submission ran, and the host copies refreshed after it.
//! That is another order than the list's: draws ahead of the copy read what
//! it put; of two copies to the same bytes with a draw behind each, both
//! draws read the second; a source that a dispatch of the same submission
//! writes first was read as it was before it; and a destination the
//! submissions in the air still read changed under them (where its host copy
//! has one side only, `crate::shadow::card_all`).
//!
//! Now the list copies, in the destination's host copy: out of the source's
//! host copy where shaders write that one, else out of upload memory of the
//! list that takes the source's bytes when the list is submitted (a source
//! shaders never wrote is the title's CPU's, or a copy's put there earlier in
//! the submission). What is written there is a shader's write from then on:
//! the bytes are declared, and what the card made of them is put into title
//! memory before the title is told of the submission.
//!
//! Title memory takes the copy at submission as well, as it did: fills of
//! upload memory, textures and host copies that lie over the same bytes read
//! it there. The reference of the destination's host copy takes the same
//! bytes ([`Shadow::placed_copy`]), so what the landing finds is what the card
//! made of them afterwards (a counter copied to zero and counted up; a source
//! that a shader wrote in between), and nothing is sent up over it. Where
//! flights in the air may write the source or the destination this is left to
//! the landing: what they wrote is not in title memory yet, and what they
//! will put there must not stand over this copy's bytes. If a step of the
//! submission reads the destination on the CPU, it waits for them instead
//! ([`Placed::waits`]).
//!
//! Copies to memory that has no host copy yet are done as before: nothing on
//! the card has read or written it. So are those of more than 8 MiB out of
//! memory shaders do not write (streaming).

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPIES_IN_PLACE").is_none_or(|v| v != "0"))
}

/// The most bytes copied out of memory shaders do not write.
const MOST: usize = 8 << 20;

/// A retained GPU producer intermediate, in COMMON outside its copy.
pub(super) struct MixedConstantCopy {
    ticket: super::native_order::CopyTicket,
    source: ID3D12Resource,
    // The identity in the ticket must never be recycled during recording.
    _owner: std::sync::Arc<Shadow>,
}

/// A live reference acquired under the buffer registry lock. The private
/// CBV does not depend on the title resource after recording its GPU copy,
/// but its producer's ordinary shadow must still publish into that exact
/// allocation when the list completes.
pub(super) struct ConstantOwner(usize);

impl ConstantOwner {
    fn explicit_buffer(resource: crate::object::This, address: usize, len: usize) -> Option<Self> {
        if resource.is_null() || len == 0 || !unsafe { crate::object::try_add_live_ref(resource) } {
            return None;
        }
        let owner = Self(resource as usize);
        let (base, width) = crate::resource::buffer_bytes(resource)?;
        let offset = address.checked_sub(base as usize)?;
        if u64::try_from(offset.checked_add(len)?).ok()? > width { return None; }
        Some(owner)
    }
}

impl Drop for ConstantOwner {
    fn drop(&mut self) {
        crate::resource::resource_release(self.0 as crate::object::This);
    }
}

impl Deferred {
    fn retain_texture_source(&mut self, resource: crate::object::This, address: usize, len: usize) -> bool {
        let Some(owner) = ConstantOwner::explicit_buffer(resource, address, len) else { return false; };
        self.native_table_owners.push(owner);
        true
    }
}

/// Since the last frame-rate line: copies at their place, their bytes, those
/// out of a host copy, and texture copies out of one.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the CPU does at submission for a copy at its place in a list.
pub(super) struct Placed {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) len: usize,
    /// The destination's host copy.
    pub(super) shadow: std::sync::Arc<Shadow>,
    /// Upload memory the list copies from, to be given the source's bytes.
    from: Option<usize>,
    ring: Option<(crate::port::RingFillSource,crate::port::RingFillSource)>,
}

impl Placed {
    /// Whether flights that write `written` are waited for.
    pub(super) fn waits(&self, written: &[(usize, usize)]) -> Waits {
        let source = touches(written, self.src, self.src + self.len);
        if source && self.from.is_some() {
            return Waits::Yes;
        }
        match source || touches(written, self.dst, self.dst + self.len) {
            true => Waits::ForReaders,
            false => Waits::No,
        }
    }

    /// At submission, in the order of the steps: the list's upload memory
    /// takes the source's bytes and, if `free` (no flight in the air may write
    /// source or destination), title memory at the destination does. Gives
    /// the bytes if it took them.
    pub(super) fn prepare(&self, free: bool) -> Option<Vec<u8>> {
        if let Some((to,from))=self.ring {
            // The exact recording takes the isolated synchronous route;
            // a live predecessor is not permission to skip its mirror.
            if !free {fail(format_args!("tracked placed mirror has an unsettled predecessor"));}
            let bytes=crate::port::RingFillSource::copy_title_mirror(to,from)
                .unwrap_or_else(||fail(format_args!("placed CPU mirror lost its recorded endpoint")));
            if let Some(upload)=self.from {
                // SAFETY: the list's exclusive upload range.
                unsafe {std::ptr::copy_nonoverlapping(bytes.as_ptr(),upload as *mut u8,self.len)};
            }
            crate::watch::wrote(self.dst,self.len);
            return Some(bytes);
        }
        if self.len!=0 && crate::port::ring_fill_tracking() {
            fail(format_args!("missing placed CPU mirror receipt"));
        }
        if !free && self.from.is_none() {
            return None;
        }
        let mut bytes = vec![0u8; self.len];
        // (What is not there reads as zeros, as any copy's source.)
        copy_mapped(bytes.as_mut_ptr(), self.src as *const u8, self.len, false);
        if let Some(to) = self.from {
            // SAFETY: the list's own upload memory of that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, self.len) };
        }
        if !free {
            return None;
        }
        copy_mapped(self.dst as *mut u8, bytes.as_ptr(), self.len, true);
        crate::watch::wrote(self.dst, self.len);
        // Title memory that is not all there was left alone.
        let mut there = vec![0u8; self.len];
        (read_into(self.dst as *const u8, &mut there) && there == bytes).then_some(bytes)
    }
}

/// Whether a copy waits for flights before its submission is prepared: not;
/// yes, as it takes a source on the CPU that they may write; or only if
/// another step of the submission reads its destination on the CPU.
pub(super) enum Waits {
    No,
    ForReaders,
    Yes,
}

/// Whether a step of `runs` reads one of `ranges` on the CPU.
pub(super) fn read_by(runs: &[&HostList], mut ranges: Vec<(usize, usize)>) -> bool {
    join_ranges(&mut ranges, []);
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            &Step::Copy(_, src, len) | &Step::CommittedCopy(_, src, len) | &Step::Fill(_, src, len, _) => touches(&ranges, src, src + len),
            Step::Texture(staging) => {
                let (at, len) = staging.memory();
                touches(&ranges, at, at + len)
            }
            &Step::Plane((at, len), _) => touches(&ranges, at, at.saturating_add(len)),
            Step::Host(_, (from, to)) => touches(&ranges, *from, *to),
            Step::Placed(p) => p.from.is_some() && touches(&ranges, p.src, p.src + p.len),
            _ => false,
        })
    })
}

/// Everything recorded so far is done, and seen, before what follows.
///
/// # Safety
/// An open list.
fn enhanced_list(host: &Host, list: &ID3D12GraphicsCommandList) -> Option<ID3D12GraphicsCommandList7> {
    static ENHANCED: OnceLock<bool> = OnceLock::new();
    let enhanced = *ENHANCED.get_or_init(|| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    });
    if enhanced { list.cast().ok() } else { None }
}

unsafe fn shared_access_barrier(list: &ID3D12GraphicsCommandList7) {
    unsafe {
            let all = [D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            }];
            list.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: all.as_ptr(),
                },
            }]);
    }
}

unsafe fn wait_for_all(host: &Host, list: &ID3D12GraphicsCommandList) {
    // SAFETY: the caller's.
    unsafe {
        if let Some(enhanced) = enhanced_list(host, list) {
            shared_access_barrier(&enhanced);
            return;
        }
        let alias = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        list.ResourceBarrier(&[alias, uav]);
    }
}

/// The host copy of `[src, src + len)` if shaders write it: what it holds at
/// a place in a list is not what title memory holds at submission.
fn shaders_own(src: usize, len: usize) -> Option<std::sync::Arc<Shadow>> {
    crate::shadow::peek(src as u64, len as u64).filter(|s| s.written() && !s.in_place())
}

impl HostList {
    /// Texture readback to an exact native title buffer. The intermediate
    /// texture footprint is copied row by row at the original command position;
    /// title pitch padding is never overwritten. No CPU landing copy follows.
    /// All admission and allocation checks precede the source recording callback.
    pub(crate) fn place_native_readback(
        &self, resource: crate::object::This, address: usize,
        plan: crate::resource::NativeReadbackRows,
        record: impl FnOnce(&ID3D12Resource, u64),
    ) -> bool {
        if !crate::resource::native_title_used() && !crate::port::ordering() { return false; }
        let Some((base, _)) = crate::resource::buffer_bytes(resource) else { return false; };
        let bytes = plan.span;
        let Some(to) = crate::shadow::explicit_copy_shadow(resource as usize, base as u64, address as u64, bytes, true)
            .or_else(|| crate::shadow::ordered_section_resource(resource as usize, base as u64, address as u64, bytes)) else { return false; };
        if !to.ordered_shared() { return false; }
        let offset = to.offset(address as u64);
        let physical = unsafe { to.buffer.GetDesc().Width };
        if offset.checked_add(bytes).is_none_or(|end| end > physical) { return false; }
        let Some(host) = host() else { return false; };
        if to.ordered_section() && enhanced_list(host, &self.list).is_none() { return false; }
        // As for native buffer copies, keep the exact destination
        // Resource alive, not just its host buffer. Raw alias consumers
        // may use the emitted physical producer after the title drops it.
        if !crate::shadow::pin_copy_endpoint(resource as usize, base as u64,
            address as u64, bytes, &to) { return false; }
        let owner = ConstantOwner(resource as usize);
        // When the title already uses a legal placed footprint, copy into
        // the native buffer itself, without allocating a staging resource.
        if offset.is_multiple_of(512) && plan.pitch == plan.host_pitch {
            to.refresh(self, address as u64, bytes);
            unsafe { wait_for_all(host, &self.list) };
            record(&to.buffer, offset);
            unsafe { wait_for_all(host, &self.list) };
            self.finish_native_readback(&to, address, plan, owner);
            return true;
        }
        let Some(scratch) = host.uav_buffer(plan.size) else { return false; };
        self.keep(&scratch);
        to.refresh(self, address as u64, bytes);
        unsafe {
            self.list.ResourceBarrier(&[transition(&scratch, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
        }
        record(&scratch, 0);
        unsafe {
            self.list.ResourceBarrier(&[transition(&scratch, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            wait_for_all(host, &self.list);
            for (dst, src, row) in plan.ranges() {
                self.list.CopyBufferRegion(&to.buffer, offset + dst, &scratch, src, row);
            }
            wait_for_all(host, &self.list);
            self.list.ResourceBarrier(&[transition(&scratch, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
        }
        self.finish_native_readback(&to, address, plan, owner);
        true
    }

    /// Both the direct texture copy and the scratch row-copy route call
    /// this only after the final native command and completion barrier.
    /// Declare and certify exactly those physical bytes that were emitted.
    fn finish_native_readback(&self, to: &std::sync::Arc<Shadow>, address: usize,
        plan: crate::resource::NativeReadbackRows, owner: ConstantOwner) {
        let key = std::sync::Arc::as_ptr(to) as usize;
        let ranges = readback_producer_ranges(address, plan);
        for (at, bytes) in ranges {
            to.gpu_writes(self, at as u64, bytes as u64);
            if to.ordered_section() {
                // The real GpuWrite step retains this shadow and is
                // checked against the canonical COM identity at the
                // consumer. Deduplicated declarations still name it.
                self.deferred().raw_section_producers.insert((key, at, bytes));
            }
        }
        let mut deferred = self.deferred();
        deferred.native_table_owners.push(owner);
        deferred.title_written_range(Some((address, plan.span as usize)));
        drop(deferred);
        self.changed_something();
    }

    /// A native allocation already is the title's memory. Record the copy
    /// at its actual command position rather than overwriting it on the CPU
    /// during submission. Both endpoints are resolved by Resource identity.
    pub(crate) fn place_native_copy(
        &self, dst_resource: crate::object::This, dst: usize,
        src_resource: crate::object::This, src: usize, len: usize,
    ) -> bool {
        if len == 0 || !crate::resource::native_title_used() && !crate::port::ordering() {
            return false;
        }
        let Some((dst_base, _)) = crate::resource::buffer_bytes(dst_resource) else { return false; };
        let Some((src_base, _)) = crate::resource::buffer_bytes(src_resource) else { return false; };
        let exact = |resource: crate::object::This, base: *mut u8, at: usize, native_only| {
            crate::shadow::explicit_copy_shadow(resource as usize, base as u64, at as u64, len as u64, native_only)
        };
        let shared = |resource: crate::object::This, base: *mut u8, at: usize| {
            exact(resource, base, at, true).or_else(||
                crate::shadow::ordered_section_resource(resource as usize, base as u64, at as u64, len as u64))
        };
        let native_to = shared(dst_resource, dst_base, dst);
        let native_from = shared(src_resource, src_base, src);
        let chained = native_to.is_none() && native_from.is_none();
        if chained {
            // Do not create ordinary mirrors just to probe unrelated
            // copies. An earlier emitted mixed endpoint must require
            // command-position ordering at this source or destination.
            let deferred = self.deferred();
            use super::native_order::dependent_range;
            if !dependent_range(src, len, deferred.native_mixed_writes.iter().map(|&(_, at, n)| (at, n)))
                && !dependent_range(dst, len, deferred.native_mixed_reads.iter()
                    .chain(&deferred.native_mixed_writes).map(|&(_, at, n)| (at, n))) {
                return false;
            }
        }
        let Some(to) = native_to.or_else(|| exact(dst_resource, dst_base, dst, false)) else { return false; };
        let Some(from) = native_from.or_else(|| exact(src_resource, src_base, src, false)) else { return false; };
        if !to.ordered_copy_writable() || from.in_place() && !from.ordered_shared() { return false; }
        let Some(source_kind) = copy_backing(&from, src, len) else { return false; };
        let Some(destination_kind) = copy_backing(&to, dst, len) else { return false; };
        let src_offset = from.offset(src as u64);
        let dst_offset = to.offset(dst as u64);
        let same_buffer = from.buffer.as_raw() == to.buffer.as_raw();
        let plan = if chained {
            if source_kind != CopyBacking::Ordinary || destination_kind != CopyBacking::Ordinary {
                return false;
            }
            let deferred = self.deferred();
            chained_copy_plan(
                std::sync::Arc::as_ptr(&from) as usize, std::sync::Arc::as_ptr(&to) as usize,
                same_buffer, src, dst, src_offset, dst_offset, len as u64, from.width(), to.width(),
                &deferred.native_mixed_reads, &deferred.native_mixed_writes)
        } else {
            ordered_copy_plan(source_kind, destination_kind, same_buffer, src, dst,
                src_offset, dst_offset, len as u64, from.width(), to.width())
        };
        let Some(plan) = plan else { return false; };
        if plan == SectionCopy::Noop { return true; }

        // The exact guest allocation has to survive CPU preparation and
        // publication as well as the GPU command. A retained host buffer
        // alone does not pin an ordinary title address.
        if !crate::shadow::pin_copy_endpoint(src_resource as usize, src_base as u64, src as u64, len as u64, &from) { return false; }
        let source_owner = ConstantOwner(src_resource as usize);
        if !crate::shadow::pin_copy_endpoint(dst_resource as usize, dst_base as u64, dst as u64, len as u64, &to) { return false; }
        let destination_owner = ConstantOwner(dst_resource as usize);
        let Some(host) = host() else { return false; };
        let section = from.ordered_section() || to.ordered_section() || chained;
        let enhanced = if section {
            let Some(list) = enhanced_list(host, &self.list) else { return false; };
            Some(list)
        } else { None };
        // A small native->ordinary transfer may immediately supply an
        // unaligned root CBV. Retain its exact GPU bytes in a private
        // intermediate; the consumer never has to guess the state of the
        // shared destination or read its stale CPU mirror.
        let retain_for_constants = (from.ordered_shared() || chained) && !to.ordered_shared() && len <= 65536;
        let between = if plan == SectionCopy::Staged {
            let Some(buffer) = self.between(host, len.min(MOST) as u64) else { return false; };
            Some(buffer)
        } else if retain_for_constants {
            // Without the private producer bytes, a later unaligned CBV
            // cannot use the established exact-ticket consumer path.
            let Some(buffer) = self.between(host, len as u64) else { return false; };
            Some(buffer)
        } else {
            None
        };
        // All fallible allocation and extent checks preceded recording.
        // The Refresh steps retain both exact Shadow owners until reset.
        from.refresh(self, src as u64, len as u64);
        to.refresh(self, dst as u64, len as u64);
        unsafe {
            wait_for_all(host, &self.list);
            if let Some(between) = &between {
                for (offset, bytes) in section_copy_chunks(src_offset, dst_offset, len as u64, MOST as u64) {
                    // The intermediate has a private state protocol, even
                    // when one endpoint is a writable shared section.
                    self.list.ResourceBarrier(&[transition(between, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                    self.list.CopyBufferRegion(between, 0, &from.buffer, src_offset + offset, bytes);
                    self.list.ResourceBarrier(&[transition(between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    if plan == SectionCopy::Staged { wait_for_all(host, &self.list); }
                    self.list.CopyBufferRegion(&to.buffer, dst_offset + offset, between, 0, bytes);
                    self.list.ResourceBarrier(&[transition(between, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
                    wait_for_all(host, &self.list);
                }
            } else {
                self.list.CopyBufferRegion(&to.buffer, dst_offset, &from.buffer, src_offset, len as u64);
            }
            if let Some(list) = &enhanced { shared_access_barrier(list); }
            else { wait_for_all(host, &self.list); }
        }
        let before_write = self.deferred().copies.len();
        to.gpu_writes(self, dst as u64, len as u64);
        let mut deferred = self.deferred();
        if !from.ordered_shared() {
            deferred.native_mixed_reads.insert((std::sync::Arc::as_ptr(&from) as usize, src, len));
        }
        if !to.ordered_shared() {
            deferred.native_mixed_writes.insert((std::sync::Arc::as_ptr(&to) as usize, dst, len));
        }
        if to.ordered_section() {
            // Only after CopyBufferRegion and the completion barrier have
            // been emitted. The GpuWrite step retains this exact Shadow.
            deferred.raw_section_producers.insert((std::sync::Arc::as_ptr(&to) as usize, dst, len));
        }
        // Only a producer whose ordinary destination has an actual
        // publication declaration is eligible. This is an optional narrow
        // consumer path, not a replacement for unsupported copy-back.
        if retain_for_constants
            && let Some(buffer) = &between
            && matches!(deferred.copies.get(before_write),
                Some(Step::GpuWrite(shadow, at, bytes))
                    if std::sync::Arc::ptr_eq(shadow, &to) && *at == dst && *bytes == len)
            && let Some(ticket) = super::native_order::CopyTicket::new(
                std::sync::Arc::as_ptr(&to) as usize, dst, len,
                self.title_calls(), deferred.native_binding, deferred.copies.len())
        {
            deferred.mixed_constant_copies.push(MixedConstantCopy {
                ticket, source: buffer.clone(), _owner: to.clone(),
            });
        }
        // Ordinary destinations publish by GPU writeback, never by an
        // early CPU Copy or Placed step. Shared destinations already hold
        // the final GPU bytes. Keep both guest objects through landing.
        deferred.native_table_owners.extend([source_owner, destination_owner]);
        deferred.title_written_range(Some((dst, len)));
        self.changed_something();
        true
    }

    /// Address-only copies have no Resource arguments. Resolve both exact
    /// live owners under the buffer registry before using the same ordered
    /// copy implementation as CopyBufferRegion. The temporary pins bridge
    /// resolution to the recording's own retained endpoint references.
    /// None means unrelated; Some(false) is an ordered copy that cannot
    /// be supported. Never retry classification after a failed pin.
    pub(crate) fn place_raw_native_copy(&self, dst: usize, src: usize, len: usize) -> Option<bool> {
        if !self.native_copy_requires_order(dst, src, len) { return None; }
        let Some((destination, source)) = pin_raw_copy_owners(dst, src, len) else { return Some(false); };
        Some(self.place_native_copy(destination.0 as crate::object::This, dst,
            source.0 as crate::object::This, src, len))
    }

    /// CPU fallback cannot read a prior GPU producer, nor overwrite an
    /// earlier GPU input. Physical aliases are checked alongside virtual
    /// addresses. Also refuse fallback for native-owned or retained
    /// canonical bytes even before their first access in this recording.
    pub(crate) fn native_copy_requires_order(&self, dst: usize, src: usize, len: usize) -> bool {
        if len == 0 || !crate::resource::native_title_used() && !crate::port::ordering_used() {
            return false;
        }
        for at in [src, dst] {
            if at.checked_add(len).is_none()
                || !matches!(crate::resource::native_title_lease(at as u64, len as u64),
                    crate::resource::NativeRange::Unknown)
                || crate::port::canonical_conflict(at, len)
                || self.native_gpu_dependent(at as u64, len as u64)
            {
                return true;
            }
        }
        let deferred = self.deferred();
        let section_reads = deferred.copies.iter().filter_map(|step| match step {
            Step::Refresh(shadow, at, len) if shadow.ordered_section() && *len != 0 =>
                Some(shadow.section_bytes(*at, *len)),
            _ => None,
        });
        crate::inplace::section_write_conflict(section_reads, dst, len)
            || super::native_order::dependent_range(dst, len,
                deferred.native_mixed_reads.iter().map(|&(_, at, len)| (at, len))
                    .chain(deferred.copies.iter().filter_map(|step| match step {
                        Step::Refresh(shadow, at, len) if shadow.ordered_shared() => Some((*at, *len)),
                        _ => None,
                    })))
    }

    /// Copies `len` bytes of title memory at `src` to `dst`, at this place of
    /// the list (see the file). `false` if it is to be done at submission.
    pub(crate) fn place_copy(&self, dst: usize, src: usize, len: usize) -> bool {
        if !on() {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let Some(to) = crate::shadow::peek(dst as u64, len as u64).filter(|s| !s.in_place()) else {
            return false;
        };
        let own = shaders_own(src, len);
        let scratch = match &own {
            Some(_) => None,
            None if len <= MOST => match if card_steps::stage() <= 1 {
                self.scratch_region(len as u64)
            } else {
                self.scratch_at(len as u64)
            } {
                Some(scratch) => Some(scratch),
                None => return false,
            },
            None => return false,
        };
        let at = to.offset(dst as u64);
        // Capture both title endpoints before recording any copy command.
        let ring=self.deferred().record_placed_ring(dst,src,len);
        // What the title's CPU wrote around and under it so far goes first.
        to.refresh(self, dst as u64, len as u64);
        // SAFETY (both): an open list; live buffers (the list holds the
        // copies and its scratch memory), ranges inside them.
        unsafe { wait_for_all(host, &self.list) };
        match (&own, &scratch) {
            (Some(from), _) => {
                from.refresh(self, src as u64, len as u64);
                let offset = from.offset(src as u64);
                if from.buffer.as_raw() == to.buffer.as_raw() {
                    let Some(between) = self.between(host, len as u64) else {
                        return false;
                    };
                    unsafe {
                        self.list.CopyBufferRegion(&between, 0, &from.buffer, offset, len as u64);
                        self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        wait_for_all(host, &self.list);
                        self.list.CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                    }
                } else {
                    unsafe { self.list.CopyBufferRegion(&to.buffer, at, &from.buffer, offset, len as u64) };
                }
                STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            (None, Some((from, offset, _))) => unsafe {
                self.list.CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
            },
            (None, None) => return false,
        }
        unsafe { wait_for_all(host, &self.list) };
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        to.gpu_writes(self, dst as u64, len as u64);
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Placed(Placed {
            dst,
            src,
            len,
            shadow: to,
            from: scratch.map(|s| s.2 as usize),
            ring,
        }));
        deferred.title_written_range(Some((dst, len)));
        self.changed_something();
        true
    }

    /// For a copy of `[src, src + len)` into a texture: a buffer (readable by
    /// copies) that holds what shaders wrote there, at this place of the list.
    /// `None` where shaders do not write it.
    pub(crate) fn place_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if !on() {
            return None;
        }
        let from = shaders_own(src, len)?;
        self.copy_texture_source(&from, src, len)
    }

    /// Retain the explicit buffer source before recording its ordinary
    /// deferred upload or shadow refresh.
    pub(crate) fn retain_texture_source(&self, resource: crate::object::This, address: usize, len: usize) -> bool {
        // The recording already owns the destination upload allocation.
        // Keep its explicit CPU source through fill/refresh and native landing.
        self.deferred().retain_texture_source(resource, address, len)
    }

    /// The explicit buffer resource of a placed texture footprint. A
    /// section-backed native source already contains the GPU's writes;
    /// staging its CPU address before execution would lose same-list writes.
    pub(crate) fn place_source_owned(&self, resource: crate::object::This, src: usize, len: usize) -> Option<ID3D12Resource> {
        if len == 0 { return None; }
        let (start, _) = crate::resource::buffer_bytes(resource)?;
        if crate::resource::native_title_used()
            && let Some(from) = crate::shadow::explicit_copy_shadow(resource as usize, start as u64, src as u64, len as u64, true)
        {
            return self.copy_texture_source(&from, src, len);
        }
        if !on() { return None; }
        if let Some(from) = crate::shadow::peek_section_source(resource as usize, start as u64, src as u64, len as u64) {
            return self.copy_texture_source(&from, src, len);
        }
        self.place_source(src, len)
    }

    /// Native or mixed producer buffer -> texture: use the actual GPU
    /// bytes, not a deferred CPU snapshot. Repack the exact copied rows
    /// if the title's offset or pitch violates host footprint constraints.
    pub(crate) fn place_native_texture_source(
        &self, resource: crate::object::This, address: usize,
        footprint: crate::resource::PlacedFootprint,
        mut packed: crate::resource::PlacedFootprint,
        plan: crate::resource::NativeReadbackRows,
    ) -> Option<(ID3D12Resource, crate::resource::PlacedFootprint, bool)> {
        let (base, _) = crate::resource::buffer_bytes(resource)?;
        let bytes = usize::try_from(plan.span).ok()?;
        let from = crate::shadow::explicit_copy_shadow(resource as usize,base as u64,address as u64,plan.span,true)
            .or_else(|| crate::shadow::ordered_section_resource(resource as usize,base as u64,address as u64,plan.span))
            .or_else(|| crate::shadow::explicit_copy_shadow(resource as usize,base as u64,address as u64,plan.span,false))?;
        let mixed = !from.ordered_shared();
        if mixed {
            if copy_backing(&from, address, bytes) != Some(CopyBacking::Ordinary) {
                return None;
            }
            let deferred = self.deferred();
            if !mixed_source_owned(std::sync::Arc::as_ptr(&from) as usize, address, bytes,
                    &deferred.native_mixed_reads, &deferred.native_mixed_writes)
            { return None; }
        }
        let offset = from.offset(address as u64);
        let physical = unsafe { from.buffer.GetDesc().Width };
        if offset.checked_add(plan.span)? > physical { return None; }
        let host = host()?;
        if (from.ordered_section() || mixed) && enhanced_list(host, &self.list).is_none() { return None; }
        if !crate::shadow::pin_copy_endpoint(resource as usize, base as u64,
            address as u64, plan.span, &from) { return None; }
        let owner = ConstantOwner(resource as usize);
        let retain_source = || {
            let mut deferred = self.deferred();
            if mixed {
                deferred.native_mixed_reads.insert((std::sync::Arc::as_ptr(&from) as usize, address, bytes));
            }
            deferred.native_table_owners.push(owner);
        };
        if offset.is_multiple_of(512) && plan.pitch.is_multiple_of(256) {
            from.refresh(self,address as u64,plan.span);
            unsafe { wait_for_all(host,&self.list) };
            let mut direct = footprint;
            direct.offset = offset;
            retain_source();
            return Some((from.buffer.clone(),direct,false));
        }
        let scratch = host.uav_buffer(plan.size)?;
        self.keep(&scratch);
        from.refresh(self,address as u64,plan.span);
        unsafe {
            wait_for_all(host,&self.list);
            self.list.ResourceBarrier(&[transition(&scratch,D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_STATE_COPY_DEST)]);
            for (src,dst,row) in plan.ranges() {
                self.list.CopyBufferRegion(&scratch,dst,&from.buffer,offset+src,row);
            }
            self.list.ResourceBarrier(&[transition(&scratch,D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        }
        packed.offset = 0;
        retain_source();
        Some((scratch,packed,true))
    }

    pub(crate) fn finish_native_texture_source(&self, buffer: &ID3D12Resource, private: bool) {
        if let Some(host) = host() {
            unsafe {
                wait_for_all(host,&self.list);
                if private {
                    self.list.ResourceBarrier(&[transition(buffer,D3D12_RESOURCE_STATE_COPY_SOURCE,D3D12_RESOURCE_STATE_COMMON)]);
                }
            }
        }
    }

    /// CBVs of GPU-written native buffers must read the bytes at their
    /// command position, not a CPU snapshot taken before the list executes.
    /// A misaligned CBV is copied into a separate GPU buffer; its rounded
    /// tail is explicitly cleared rather than reading past the guest view.
    pub(crate) fn native_constant_view(
        &self, from: &std::sync::Arc<Shadow>, address: u64, len: u64,
    ) -> Option<(ID3D12Resource, u64)> {
        if !from.ordered_shared() { return None; }
        self.gpu_constant_view(from, address, len, from.ordered_section())
    }

    /// Command-position view of an exact GPU buffer. For a mixed ordinary
    /// destination the caller has already proved its recording owner and
    /// prior GPU write; the ordinary refresh skips the pending write range.
    fn gpu_constant_view(
        &self, from: &std::sync::Arc<Shadow>, address: u64, len: u64, enhanced_only: bool,
    ) -> Option<(ID3D12Resource, u64)> {
        from.offset_in(address)?;
        let offset = from.offset(address);
        let gpu = from.gpu(address);
        let physical = unsafe { from.buffer.GetDesc() }.Width;
        let plan = native_constant_plan(offset, len, from.left(address), gpu, physical)?;
        let host = host()?;
        let section = if enhanced_only {
            Some(enhanced_list(host, &self.list)?)
        } else { None };
        if matches!(plan, ConstantPlan::Direct) {
            from.refresh(self, address, len);
            if let Some(enhanced) = &section {
                unsafe { shared_access_barrier(enhanced); }
            }
            return Some((from.buffer.clone(), gpu));
        }
        let ConstantPlan::Copy { padded } = plan else { unreachable!() };
        let buffer = host.uav_buffer(padded)?;
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if gpu == 0 || !gpu.is_multiple_of(256) || gpu.checked_add(padded).is_none() {
            return None;
        }
        let zero = if padded > len {
            let (zero, at, data) = self.copy_upload(host, padded - len)?;
            // This is private upload memory, not the title's pointer.
            unsafe { std::ptr::write_bytes(data, 0, (padded - len) as usize) };
            Some((zero, at))
        } else { None };
        if let Some(enhanced) = section {
            self.keep(&buffer);
            from.refresh(self, address, len);
            unsafe {
                shared_access_barrier(&enhanced);
                self.list.CopyBufferRegion(&buffer, 0, &from.buffer, offset, len);
                if let Some((zero, at)) = &zero {
                    self.list.CopyBufferRegion(&buffer, len, zero, *at, padded - len);
                }
                shared_access_barrier(&enhanced);
            }
            return Some((buffer, gpu));
        }
        // Explicitly bracket the dedicated destination's write/read states
        // so the same recorded list can be executed again.
        self.deferred().native_constants.push(buffer.clone());
        from.refresh(self, address, len);
        unsafe {
            wait_for_all(host, &self.list);
            self.list.ResourceBarrier(&[transition(
                &buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            self.list.CopyBufferRegion(&buffer, 0, &from.buffer, from.offset(address), len);
            if let Some((zero, at)) = &zero {
                self.list.CopyBufferRegion(&buffer, len, zero, *at, padded - len);
            }
            self.list.ResourceBarrier(&[transition(
                &buffer, D3D12_RESOURCE_STATE_COPY_DEST,
                constant_read_state(),
            )]);
        }
        Some((buffer, gpu))
    }

    /// Each real bind starts a new GPU consumer epoch. Indirect execution
    /// also advances it before any held/merged command can change a source.
    pub(crate) fn begin_native_binding(&self) {
        if crate::resource::native_title_used() || crate::port::ordering_used() {
            let mut deferred = self.deferred();
            deferred.native_binding = deferred.native_binding.saturating_add(1);
        }
    }

    /// Earlier native/mixed GPU writes, including partially covered ranges
    /// for which no exact producer ticket can be used.
    pub(crate) fn native_gpu_dependent(&self, address: u64, len: u64) -> bool {
        if !crate::resource::native_title_used() && !crate::port::ordering_used() { return false; }
        let (Ok(at), Ok(bytes)) = (usize::try_from(address), usize::try_from(len)) else { return true; };
        let deferred = self.deferred();
        let section_writes = deferred.copies.iter().filter_map(|step| match step {
            Step::GpuWrite(shadow, at, len) if shadow.ordered_section() && *len != 0 =>
                Some(shadow.section_bytes(*at, *len)),
            _ => None,
        });
        crate::inplace::section_write_conflict(section_writes, at, bytes)
            || super::native_order::dependent_range(at, bytes,
            deferred.native_mixed_writes.iter().map(|&(_, at, len)| (at, len))
                .chain(deferred.copies.iter().filter_map(|step| match step {
                    Step::GpuWrite(shadow, at, len) if shadow.ordered_shared() => Some((*at, *len)),
                    _ => None,
                })))
    }

    /// Native-owned ranges also need recording-local constant descriptors.
    pub(crate) fn native_constant_sensitive(&self, address: u64, len: u64,
        captured: Option<Option<crate::shadow::BufferKey>>) -> bool {
        if crate::port::ordering_used()
            && crate::port::canonical_conflict(address as usize, len as usize) {
            return true;
        }
        if crate::port::ordering() && crate::port::wanted(address, len)
            && crate::inplace::native_section_span(address as usize, len as usize).is_some()
            && let Some(key) = captured.unwrap_or_else(|| crate::shadow::pin_buffer(address, Some(len))) {
            let _owner = captured.is_none().then(|| ConstantOwner(key.resource));
            if crate::shadow::find_bound(Some(key), address, len, false)
                .is_some_and(|shadow| shadow.ordered_section()) { return true; }
        }
        if !crate::resource::native_title_used() && !crate::port::ordering_used() { return false; }
        self.native_gpu_dependent(address, len)
            || !matches!(crate::resource::native_title_lease(address, len), crate::resource::NativeRange::Unknown)
    }

    /// Address-only descriptors cannot prove an allocation by their record
    /// words. Pin a unique live range, or require an emitted copy covering
    /// the raw constant's exact canonical physical bytes.
    pub(crate) fn native_table_constant(
        &self, address: u64, len: u64, expected: Option<&std::sync::Arc<crate::resource::NativeTitleBuffer>>,
        captured: Option<Option<crate::shadow::BufferKey>>,
    ) -> Option<(ID3D12Resource, u64)> {
        // Some(None) is an explicitly unowned recorded address. It may
        // use only the exact raw producer proof, never a later pin.
        let key = captured.unwrap_or_else(|| crate::shadow::pin_buffer(address, Some(len)));
        let Some(key) = key else {
            // No live Resource key is required when a preceding write
            // already identifies the same exact canonical physical bytes.
            // A captured direct-native generation may never use this path.
            if expected.is_some() { return None; }
            return self.raw_section_constant(address, len);
        };
        let owner = captured.is_none().then(|| ConstantOwner(key.resource));
        let shadow = crate::shadow::find_bound(Some(key), address, len, false)?;
        // A fresh address lookup must not acquire a native generation
        // that was absent from the source descriptor's captured record.
        if match expected {
            Some(expected) => !shadow.native_owner_matches(expected),
            None => shadow.direct_title(),
        } { return None; }
        let snapshot = if shadow.ordered_shared() {
            self.native_constant_view(&shadow, address, len)
        } else {
            self.mixed_constant_view(&shadow, address, len)
        }?;
        self.deferred().native_table_owners.extend(owner);
        Some(snapshot)
    }

    fn raw_section_constant(&self, address: u64, len: u64) -> Option<(ID3D12Resource, u64)> {
        if !crate::port::ordering_used() || !(1..=65536).contains(&len)
            || !matches!(crate::resource::native_title_lease(address, len), crate::resource::NativeRange::Unknown)
        { return None; }
        let (at, bytes) = (usize::try_from(address).ok()?, usize::try_from(len).ok()?);
        let reading = crate::watch::title_memory_reading_now()?;
        let placed = crate::port::existing_canonical_view(at, bytes)?;
        let wanted = placed.section?;
        let backed = {
            let deferred = self.deferred();
            raw_section_union(wanted, || deferred.copies.iter().filter_map(|step| {
                let Step::GpuWrite(shadow, from, count) = step else { return None; };
                if !shadow.ordered_section()
                    || shadow.ring_occurrence()!=placed.ring_occurrence
                    || !raw_section_producer_emitted(
                        &deferred.raw_section_producers,
                        (std::sync::Arc::as_ptr(shadow) as usize, *from, *count),
                        shadow.buffer.as_raw() as usize, placed.buffer.as_raw() as usize)
                { return None; }
                let produced = shadow.section_bytes(*from, *count)?;
                if !produced.overlaps(wanted)
                    || !crate::port::canonical_view_matches(*from, *count, produced, &shadow.buffer,
                        shadow.ring_occurrence())
                { return None; }
                Some(produced)
            }))
        };
        if !backed { return None; }
        // The current mapping and COM identity are checked again for
        // every section access at submission; no guard crosses GPU work.
        drop(reading);
        let shadow = Shadow::raw_section_view(placed, address, len)?;
        self.native_constant_view(&shadow, address, len)
    }

    /// Replace a root or table CBV's submission-time Fill with a command-position
    /// copy from the private intermediate of its exact preceding producer.
    /// The source and destination are private, so only their barriers are
    /// needed here. No list cut, queue fence or global GPU barrier is added.
    pub(crate) fn mixed_constant_view(
        &self, from: &std::sync::Arc<Shadow>, address: u64, len: u64,
    ) -> Option<(ID3D12Resource, u64)> {
        use super::native_order::Span;
        if from.ordered_shared() || !crate::resource::native_title_used() && !crate::port::ordering_used() { return None; }
        let at = usize::try_from(address).ok()?;
        let bytes = usize::try_from(len).ok()?;
        from.offset_in(address)?;
        if len == 0 || len > from.left(address) || len > 65536 { return None; }
        if crate::port::ordering_used() {
            let exact = {
                let deferred = self.deferred();
                let owner = std::sync::Arc::as_ptr(from) as usize;
                mixed_source_owned(owner, at, bytes, &deferred.native_mixed_reads,
                    &deferred.native_mixed_writes)
            };
            // Unlike the immediate private-copy ticket, the exact live
            // destination reflects all preceding GPU commands, including
            // intervening writes and partially covered constant views.
            if exact {
                let view = self.gpu_constant_view(from, address, len, true)?;
                // The consumer may read untouched bytes beyond the
                // producer's range. A later CPU copy cannot overwrite
                // those bytes before this recorded GPU read.
                self.deferred().native_mixed_reads.insert((std::sync::Arc::as_ptr(from) as usize, at, bytes));
                return Some(view);
            }
        }
        let (source, offset) = {
            let deferred = self.deferred();
            let owner = std::sync::Arc::as_ptr(from) as usize;
            deferred.mixed_constant_copies.iter().rev().find_map(|copy| {
                let later = deferred.copies.get(copy.ticket.step_end..)?;
                let writes = later.iter().filter_map(|step| match step {
                    Step::Copy(dst, _, len) => Some(Span::new(*dst, *len)),
                    Step::Placed(p) => Some(Span::new(p.dst, p.len)),
                    Step::GpuWrite(_, at, len) => Some(Span::new(*at, *len)),
                    Step::Run(_) | Step::CommittedCopy(..) => Some(None),
                    _ => None,
                });
                let offset = copy.ticket.source_offset(
                    owner, at, bytes, self.title_calls(), deferred.native_binding, writes)?;
                Some((copy.source.clone(), offset))
            })?
        };
        let physical = unsafe { source.GetDesc() }.Width;
        if offset.checked_add(len)? > physical { return None; }
        let padded = len.checked_next_multiple_of(256)?;
        let host = host()?;
        let buffer = host.uav_buffer(padded)?;
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if gpu == 0 || !gpu.is_multiple_of(256) || gpu.checked_add(padded).is_none() { return None; }
        let zero = if padded > len {
            let (zero, at, data) = self.copy_upload(host, padded - len)?;
            unsafe { std::ptr::write_bytes(data, 0, (padded - len) as usize) };
            Some((zero, at))
        } else { None };
        // The retained intermediate ended its producer in COMMON. Restore
        // it after every consumer, including repeated list executions.
        self.deferred().native_constants.push(buffer.clone());
        unsafe {
            self.list.ResourceBarrier(&[
                transition(&source, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            self.list.CopyBufferRegion(&buffer, 0, &source, offset, len);
            if let Some((zero, at)) = &zero {
                self.list.CopyBufferRegion(&buffer, len, zero, *at, padded - len);
            }
            self.list.ResourceBarrier(&[
                transition(&source, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
                transition(&buffer, D3D12_RESOURCE_STATE_COPY_DEST, constant_read_state()),
            ]);
        }
        Some((buffer, gpu))
    }

    pub(super) fn native_constants_common(&self) {
        if !crate::resource::native_title_used() && !crate::port::ordering_used() { return; }
        let deferred = self.deferred();
        if deferred.native_constants.is_empty() { return; }
        let barriers: Vec<_> = deferred.native_constants.iter().map(|buffer| {
            transition(buffer, constant_read_state(), D3D12_RESOURCE_STATE_COMMON)
        }).collect();
        // SAFETY: the buffers are retained by this recording and every
        // one was transitioned to constant_read_state before its use.
        unsafe { self.list.ResourceBarrier(&barriers) };
    }

    fn copy_texture_source(&self, from: &std::sync::Arc<Shadow>, src: usize, len: usize) -> Option<ID3D12Resource> {
        let host = host()?;
        let between = self.between(host, len as u64)?;
        from.refresh(self, src as u64, len as u64);
        STATS[3].fetch_add(1, Ordering::Relaxed);
        // SAFETY: an open list; live buffers, ranges inside them.
        unsafe {
            wait_for_all(host, &self.list);
            self.list.CopyBufferRegion(&between, 0, &from.buffer, from.offset(src as u64), len as u64);
            self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            wait_for_all(host, &self.list);
        }
        Some(between)
    }

    /// A buffer on the card for this recording alone.
    fn between(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let buffer = host.uav_buffer(len.checked_next_multiple_of(1 << 16)?)?;
        name(&buffer, || "bytes between copies".into());
        self.keep(&buffer);
        Some(buffer)
    }
}

fn pin_raw_copy_owners(dst: usize, src: usize, len: usize) -> Option<(ConstantOwner, ConstantOwner)> {
    if len == 0 || dst == 0 || src == 0 || dst.checked_add(len).is_none() || src.checked_add(len).is_none() {
        return None;
    }
    let source = ConstantOwner(crate::shadow::pin_buffer(src as u64, Some(len as u64))?.resource);
    let destination = ConstantOwner(crate::shadow::pin_buffer(dst as u64, Some(len as u64))?.resource);
    Some((destination, source))
}

/// Coalesce only physically adjacent emitted rows. This avoids exhausting
/// the bounded union of producer extents for a tightly packed readback;
/// padding, skipped columns/rows and slice gaps are never certified.
/// The caller has checked the full destination extent before recording.
fn readback_producer_ranges(address: usize, plan: crate::resource::NativeReadbackRows)
    -> impl Iterator<Item = (usize, usize)> {
    let mut rows = plan.ranges().peekable();
    std::iter::from_fn(move || {
        let (first, _, bytes) = rows.next()?;
        let mut end = first + bytes;
        while let Some(&(next, _, bytes)) = rows.peek() {
            if next != end { break; }
            end += bytes;
            rows.next();
        }
        Some((address + first as usize, (end - first) as usize))
    })
}

fn raw_section_producer_emitted(
    copies: &std::collections::HashSet<(usize, usize, usize)>,
    key: (usize, usize, usize), producer_buffer: usize, consumer_buffer: usize,
) -> bool {
    producer_buffer != 0 && producer_buffer == consumer_buffer
        && copies.contains(&key)
}

#[cfg(test)]
fn raw_section_producer_matches(
    copies: &std::collections::HashSet<(usize, usize, usize)>,
    key: (usize, usize, usize), producer_buffer: usize, consumer_buffer: usize,
    produced: crate::inplace::SectionBytes, wanted: crate::inplace::SectionBytes,
) -> bool {
    raw_section_producer_emitted(copies, key, producer_buffer, consumer_buffer)
        && raw_section_union(wanted, || std::iter::once(produced))
}

/// The command-position consumer may follow several emitted copies
/// of the same canonical buffer (including different guest aliases).
/// Every byte must have a qualified producer. No new backing, CPU
/// read, or inference about shader-only writes is permitted.
fn raw_section_union<I: Iterator<Item = crate::inplace::SectionBytes>>(
    wanted: crate::inplace::SectionBytes, producers: impl Fn() -> I,
) -> bool {
    // Fast path retains the previous single covering producer behavior.
    // Cache a bounded set of overlapping physical extents on the stack. If
    // the bound is exceeded, refuse the new multi-copy case.
    let mut spans = [None; 32];
    let mut count = 0;
    let mut overflow = false;
    for span in producers() {
        if span.contains(wanted) { return true; }
        if !span.overlaps(wanted) { continue; }
        if count == spans.len() { overflow = true; continue; }
        spans[count] = Some(span);
        count += 1;
    }
    if overflow { return false; }
    let mut prefix = 0;
    for _ in 0..count {
        let before = prefix;
        for span in spans[..count].iter().flatten() {
            prefix = wanted.extend_covered_prefix(prefix, *span);
        }
        if prefix == wanted.len() { return true; }
        if prefix == before { return false; }
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SectionCopy { Noop, Staged, Direct }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyBacking {
    Section(crate::inplace::SectionBytes),
    Direct(u64),
    Ordinary,
}

fn copy_backing(shadow: &Shadow, address: usize, len: usize) -> Option<CopyBacking> {
    if shadow.ordered_section() {
        Some(CopyBacking::Section(shadow.section_bytes(address, len)?))
    } else if shadow.direct_title() {
        Some(CopyBacking::Direct(shadow.native_generation()?))
    } else if !shadow.in_place()
        && !crate::port::canonical_conflict(address, len) {
        Some(CopyBacking::Ordinary)
    } else { None }
}

fn ordered_copy_plan(from: CopyBacking, to: CopyBacking, same_buffer: bool,
    src_guest: usize, dst_guest: usize, src: u64, dst: u64, len: u64,
    src_width: u64, dst_width: u64) -> Option<SectionCopy> {
    use CopyBacking::*;
    if len == 0 || src.checked_add(len)? > src_width || dst.checked_add(len)? > dst_width { return None; }
    let guest_len = usize::try_from(len).ok()?;
    let overlap = super::native_order::Span::new(src_guest, guest_len)?
        .overlaps(super::native_order::Span::new(dst_guest, guest_len)?);
    match (from, to) {
        (Section(a), Section(b)) => {
            if overlap && !same_buffer { return None; }
            section_copy_plan(a, b, same_buffer, src, dst, len, src_width, dst_width)
        }
        (Direct(a), Direct(b)) => {
            if (a == b) != same_buffer || overlap && !same_buffer { return None; }
            if same_buffer { Some(if src == dst { SectionCopy::Noop } else { SectionCopy::Staged }) }
            else { Some(SectionCopy::Direct) }
        }
        (Ordinary, Ordinary) => None,
        (Section(a), _) if !a.matches_bytes(src, len) => None,
        (_, Section(b)) if !b.matches_bytes(dst, len) => None,
        // Cross-kind buffers cannot share physical backing. A coincident
        // guest span would describe inconsistent allocation identities.
        _ if same_buffer || overlap => None,
        _ => Some(SectionCopy::Direct),
    }
}

/// Continue an emitted mixed-copy dependency through two exact ordinary
/// owners. The same-owner GPU shadow, not the CPU's not-yet-landed bytes,
/// is the source. A destination read also requires the later write to
/// stay at its command position. Unrelated copies retain their old path.
fn chained_copy_plan(source: usize, destination: usize, same_buffer: bool,
    src_guest: usize, dst_guest: usize, src: u64, dst: u64, len: u64,
    src_width: u64, dst_width: u64,
    reads: &std::collections::HashSet<(usize, usize, usize)>,
    writes: &std::collections::HashSet<(usize, usize, usize)>) -> Option<SectionCopy> {
    use super::native_order::{mixed_access, Span};
    if source == 0 || destination == 0 || (source == destination) != same_buffer
        || len == 0 || src.checked_add(len)? > src_width || dst.checked_add(len)? > dst_width {
        return None;
    }
    let bytes = usize::try_from(len).ok()?;
    let source_span = Span::new(src_guest, bytes)?;
    let destination_span = Span::new(dst_guest, bytes)?;
    if !same_buffer && source_span.overlaps(destination_span) { return None; }
    let (source_written, source_alias) = mixed_access(source, src_guest, bytes, writes.iter().copied());
    let (_, source_read_alias) = mixed_access(source, src_guest, bytes, reads.iter().copied());
    let (destination_accessed, destination_alias) = mixed_access(destination, dst_guest, bytes,
        reads.iter().chain(writes).copied());
    if source_alias || source_read_alias || destination_alias || !source_written && !destination_accessed {
        return None;
    }
    Some(if same_buffer {
        if src == dst && src_guest == dst_guest { SectionCopy::Noop } else { SectionCopy::Staged }
    } else { SectionCopy::Direct })
}

/// A texture or constant consumer must read the same live ordinary shadow as the
/// earlier mixed GPU producer. Partial coverage is valid: untouched bytes
/// are refreshed, while already-declared GPU writes are not overwritten.
/// An alias of either an earlier read or write cannot prove that backing.
fn mixed_source_owned(owner: usize, at: usize, len: usize,
    reads: &std::collections::HashSet<(usize, usize, usize)>,
    writes: &std::collections::HashSet<(usize, usize, usize)>) -> bool {
    use super::native_order::mixed_access;
    if owner == 0 { return false; }
    let (written, write_alias) = mixed_access(owner, at, len, writes.iter().copied());
    let (_, read_alias) = mixed_access(owner, at, len, reads.iter().copied());
    written && !write_alias && !read_alias
}

fn section_copy_plan(from: crate::inplace::SectionBytes, to: crate::inplace::SectionBytes,
    same_buffer: bool, src: u64, dst: u64, len: u64, src_width: u64, dst_width: u64)
    -> Option<SectionCopy> {
    if len == 0 || src.checked_add(len)? > src_width || dst.checked_add(len)? > dst_width
        || !from.matches_bytes(src, len) || !to.matches_bytes(dst, len) {
        return None;
    }
    if same_buffer {
        if !from.same_section(to) { return None; }
        if src == dst && from == to { Some(SectionCopy::Noop) }
        else { Some(SectionCopy::Staged) }
    } else if from.same_section(to) {
        // Never transfer between distinct placed resources aliasing the
        // same physical section; this route requires canonical identity.
        None
    } else {
        Some(SectionCopy::Direct)
    }
}

fn section_copy_chunks(src: u64, dst: u64, len: u64, limit: u64) -> impl Iterator<Item=(u64, u64)> {
    let mut done = 0;
    std::iter::from_fn(move || {
        if done == len || limit == 0 { return None; }
        let bytes = (len - done).min(limit);
        let offset = if dst > src { len - done - bytes } else { done };
        done += bytes;
        Some((offset, bytes))
    })
}

#[derive(Debug, PartialEq, Eq)]
enum ConstantPlan {
    Direct,
    Copy { padded: u64 },
}

/// Returns the logical destination span, checking both row layouts.
#[cfg(test)]
fn native_readback_span(row: u64, rows: u64, pitch: u64, host_pitch: u64, size: u64) -> Option<u64> {
    if row == 0 || rows == 0 || pitch < row || host_pitch < row || !host_pitch.is_multiple_of(256) {
        return None;
    }
    if host_pitch.checked_mul(rows)? > size { return None; }
    pitch.checked_mul(rows - 1)?.checked_add(row)
}

fn constant_read_state() -> D3D12_RESOURCE_STATES {
    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
        | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
}

fn native_constant_plan(offset: u64, len: u64, remaining: u64, gpu: u64, physical: u64) -> Option<ConstantPlan> {
    if len == 0 || len > 65536 || len > remaining || gpu == 0
        || offset.checked_add(len)? > physical || gpu.checked_add(len).is_none()
    { return None; }
    let padded = len.checked_next_multiple_of(256)?;
    if gpu.is_multiple_of(256) && len == padded && offset.checked_add(padded)? <= physical
        && gpu.checked_add(padded).is_some()
    { Some(ConstantPlan::Direct) } else { Some(ConstantPlan::Copy { padded }) }
}

#[cfg(test)]
mod tests {
    #[test]
    fn b154_raw_constant_requires_emitted_copy_and_exact_physical_coverage() {
        use super::raw_section_producer_matches as matches;
        use crate::inplace::SectionBytes;
        let key = (9, 0x10000, 512);
        let copy = SectionBytes::new(7, 1024, 512).unwrap();
        let sub = SectionBytes::new(7, 1040, 48).unwrap();
        let mut emitted = std::collections::HashSet::new();
        // A prospective shader write does not qualify.
        assert!(!matches(&emitted, key, 42, 42, copy, sub));
        emitted.insert(key);
        assert!(matches(&emitted, key, 42, 42, copy, sub));
        assert!(matches(&emitted, key, 42, 42, copy, copy));
        // A different guest address can be an exact physical alias but
        // the producer's key and physical resource must still be exact.
        assert!(!matches(&emitted, (9, 0x20000, 512), 42, 42, copy, sub));
        assert!(!matches(&emitted, (10, 0x10000, 512), 42, 42, copy, sub));
        assert!(!matches(&emitted, key, 42, 43, copy, sub));
        assert!(!matches(&emitted, key, 0, 0, copy, sub));
        for invalid in [
            SectionBytes::new(8, 1040, 48).unwrap(),
            SectionBytes::new(7, 1008, 32).unwrap(),
            SectionBytes::new(7, 1520, 32).unwrap(),
            SectionBytes::new(7, 1536, 16).unwrap(),
        ] {
            assert!(!matches(&emitted, key, 42, 42, copy, invalid));
        }
        emitted.clear();
        assert!(!matches(&emitted, key, 42, 42, copy, sub));
    }

    #[test]
    fn b161_raw_constant_union_requires_complete_physical_producer_coverage() {
        use super::raw_section_union as covers;
        use crate::inplace::SectionBytes;
        let span = |offset, len| SectionBytes::new(7, offset, len).unwrap();
        let wanted = span(1024, 256);
        let pieces = [span(1200, 80), span(1088, 120), span(1000, 88)];
        assert!(covers(wanted, || pieces.into_iter()));
        assert!(covers(wanted, || [span(1000, 512)].into_iter()));
        assert!(!covers(wanted, || [span(1024, 64), span(1089, 191)].into_iter()));
        assert!(!covers(wanted, || [span(1024, 128),
            SectionBytes::new(8, 1152, 128).unwrap()].into_iter()));
        assert!(!covers(wanted, || [span(1025, 255)].into_iter()));
        assert!(!covers(wanted, || [span(1024, 255)].into_iter()));
        assert!(!covers(wanted, || [span(1024, 64); 33].into_iter()));
        assert!(covers(wanted, || [span(1024, 64); 33].into_iter().chain([wanted])));
        assert!(covers(wanted, || [span(4096, 8); 33].into_iter().chain(pieces)));
    }

    #[test]
    fn b151_ordered_copy_plans_mixed_backings_and_refuses_aliases() {
        use super::{ordered_copy_plan as plan, CopyBacking::*, SectionCopy};
        use crate::inplace::SectionBytes;
        let a = Section(SectionBytes::new(1, 16, 64).unwrap());
        let b = Section(SectionBytes::new(1, 32, 64).unwrap());
        let run = |a, b, same, src_guest, dst_guest| plan(a, b, same, src_guest, dst_guest, 16, 32, 64, 128, 128);
        for (from, to) in [(a, Ordinary), (Ordinary, b), (a, Direct(2)), (Direct(2), b), (Direct(2), Ordinary), (Ordinary, Direct(2))] {
            assert_eq!(run(from, to, false, 0x1000, 0x2000), Some(SectionCopy::Direct));
            assert_eq!(run(from, to, false, 0x1000, 0x1010), None);
            assert_eq!(run(from, to, true, 0x1000, 0x2000), None);
        }
        assert_eq!(run(a, b, true, 0x1000, 0x2000), Some(SectionCopy::Staged));
        assert_eq!(run(Direct(2), Direct(2), false, 0x1000, 0x2000), None);
        assert_eq!(run(Direct(2), Direct(3), true, 0x1000, 0x2000), None);
        assert_eq!(run(Ordinary, Ordinary, false, 0x1000, 0x2000), None);
        assert_eq!(run(Section(SectionBytes::new(1, 17, 64).unwrap()), Ordinary, false, 0x1000, 0x2000), None);
    }

    #[test]
    fn cpu_b181_mixed_texture_source_requires_exact_producer_and_read_owner() {
        use super::{chained_copy_plan, mixed_source_owned, SectionCopy};
        use std::collections::HashSet;
        let base = 0x10000;
        let owner = 7;
        let other = 8;
        let writes = HashSet::from([(owner, base + 512, 32)]);
        let mut reads = HashSet::new();
        // The footprint contains bytes outside the producer. They must
        // retain the same ordinary shadow and be read at this command.
        assert!(mixed_source_owned(owner, base, 1024, &reads, &writes));
        assert!(!mixed_source_owned(other, base, 1024, &reads, &writes));
        assert!(!mixed_source_owned(owner, base, 512, &reads, &writes));
        assert!(!mixed_source_owned(owner, usize::MAX, 2, &reads, &writes));
        reads.insert((other, base + 256, 32));
        assert!(!mixed_source_owned(owner, base, 1024, &reads, &writes));
        reads.clear();
        reads.insert((owner, base, 1024));
        assert!(mixed_source_owned(owner, base, 1024, &reads, &writes));
        // A subsequent copy into previously untouched footprint bytes
        // must stay at its command position because the texture read them.
        assert_eq!(chained_copy_plan(other, owner, false, 0x20000, base + 256,
            0, 256, 16, 1024, 1024, &reads, &writes), Some(SectionCopy::Direct));
        assert_eq!(chained_copy_plan(other, owner, false, 0x20000, base + 256,
            0, 256, 16, 1024, 1024, &HashSet::new(), &writes), None);
    }

    #[test]
    fn cpu_b179_mixed_copy_chain_tracks_exact_producer_and_destination_access() {
        use super::{chained_copy_plan as plan, SectionCopy::*};
        use std::collections::HashSet;
        let mut reads = HashSet::new();
        let mut writes = HashSet::from([(7, 0x1000, 64)]);
        let test = |src, dst, same, a, b, ao, bo, n, reads: &HashSet<_>, writes: &HashSet<_>|
            plan(src, dst, same, a, b, ao, bo, n, 256, 256, reads, writes);
        // Partial overlap with the real source producer; remaining bytes
        // come from the same refreshed ordinary GPU shadow.
        assert_eq!(test(7, 8, false, 0x1030, 0x2000, 48, 0, 32, &reads, &writes), Some(Direct));
        assert_eq!(test(9, 8, false, 0x1030, 0x2000, 48, 0, 32, &reads, &writes), None);
        assert_eq!(test(7, 8, false, 0x1040, 0x2000, 64, 0, 32, &reads, &writes), None);
        // Production records these endpoints only after the actual copy.
        reads.insert((7, 0x1030, 32));
        writes.insert((8, 0x2000, 32));
        assert_eq!(test(8, 10, false, 0x2010, 0x3000, 16, 0, 16, &reads, &writes), Some(Direct));
        // A later ordinary copy must not overwrite an earlier GPU input
        // in the CPU prelude, even if its source is independent.
        assert_eq!(test(10, 7, false, 0x3000, 0x1048, 0, 72, 8, &reads, &writes), Some(Direct));
        assert_eq!(test(10, 9, false, 0x3000, 0x1048, 0, 72, 8, &reads, &writes), None);
        assert_eq!(test(7, 7, true, 0x1010, 0x1018, 16, 24, 16, &reads, &writes), Some(Staged));
        assert_eq!(test(7, 7, true, 0x1010, 0x1010, 16, 16, 16, &reads, &writes), Some(Noop));
        assert_eq!(test(7, 8, true, 0x1010, 0x2000, 16, 0, 16, &reads, &writes), None);
        assert_eq!(test(7, 8, false, 0x1010, 0x1018, 16, 0, 16, &reads, &writes), None);
        assert_eq!(test(7, 8, false, 0x1010, 0x2000, 250, 0, 16, &reads, &writes), None);
        reads.insert((99, 0x1010, 4));
        assert_eq!(test(7, 8, false, 0x1010, 0x2000, 16, 0, 16, &reads, &writes), None);
    }

    #[test]
    fn cpu_b179_mixed_chain_uses_gpu_order_and_retains_small_constant_source() {
        use super::{chained_copy_plan as plan, section_copy_chunks, SectionCopy::*};
        use super::super::native_order::CopyTicket;
        use std::collections::HashSet;
        let mut writes = HashSet::from([(1, 0x1000, 16)]);
        let reads = HashSet::new();
        let cpu = [0x11u8; 32];
        let mut gpu = cpu;
        gpu[..16].fill(0x77); // preceding native-to-ordinary command
        assert_eq!(plan(1, 1, true, 0x1000, 0x1008, 0, 8, 16, 32, 32,
            &reads, &writes), Some(Staged));
        let mut expected = gpu;
        expected.copy_within(0..16, 8);
        for (offset, n) in section_copy_chunks(0, 8, 16, 4) {
            let (offset, n) = (offset as usize, n as usize);
            let scratch = gpu[offset..offset+n].to_vec();
            gpu[8+offset..8+offset+n].copy_from_slice(&scratch);
        }
        assert_eq!(gpu, expected);
        writes.insert((1, 0x1008, 16));
        assert_eq!(plan(1, 2, false, 0x1010, 0x2000, 16, 0, 8, 32, 32,
            &reads, &writes), Some(Direct));
        let producer = &gpu[16..24];
        let ticket = CopyTicket::new(2, 0x2000, 8, 10, 2, 3).unwrap();
        let offset = ticket.source_offset(2, 0x2002, 4, 11, 3, [].into_iter()).unwrap() as usize;
        assert_eq!(&producer[offset..offset+4], &[0x77;4]);
        assert_ne!(&producer[offset..offset+4], &cpu[18..22]);
    }
    #[test]
    fn b150_section_copy_plans_exact_alias_identity_and_bounds() {
        use super::{section_copy_plan as plan, SectionCopy::*};
        use crate::inplace::SectionBytes;
        let a = SectionBytes::new(1, 16, 64).unwrap();
        let b = SectionBytes::new(1, 32, 64).unwrap();
        let c = SectionBytes::new(2, 32, 64).unwrap();
        assert_eq!(plan(a, a, true, 16, 16, 64, 128, 128), Some(Noop));
        assert_eq!(plan(a, b, true, 16, 32, 64, 128, 128), Some(Staged));
        assert_eq!(plan(a, b, false, 16, 32, 64, 128, 128), None);
        assert_eq!(plan(a, c, false, 16, 32, 64, 128, 128), Some(Direct));
        assert_eq!(plan(a, c, true, 16, 32, 64, 128, 128), None);
        assert_eq!(plan(a, b, true, 16, 32, 64, 128, 95), None);
        assert_eq!(plan(a, b, true, 17, 32, 64, 128, 128), None);
    }
    #[test]
    fn b150_section_copy_chunks_preserve_overlapping_bytes() {
        use super::section_copy_chunks;
        for (src, dst, len) in [(0, 3, 12), (3, 0, 12), (0, 12, 7), (12, 0, 7)] {
            let mut bytes = (0u8..24).collect::<Vec<_>>();
            let mut expected = bytes.clone();
            expected.copy_within(src..src+len, dst);
            for (at, n) in section_copy_chunks(src as u64, dst as u64, len as u64, 4) {
                let at = at as usize;
                let n = n as usize;
                let temp = bytes[src+at..src+at+n].to_vec();
                bytes[dst+at..dst+at+n].copy_from_slice(&temp);
            }
            assert_eq!(bytes, expected);
        }
    }
    #[test]
    fn cpu_b182_raw_copy_pins_both_exact_owners_and_releases_on_refusal() {
        use super::pin_raw_copy_owners;
        let source = crate::resource::test_buffer(256);
        let destination = crate::resource::test_buffer(256);
        let src = crate::resource::buffer_bytes(source).unwrap().0 as usize;
        let dst = crate::resource::buffer_bytes(destination).unwrap().0 as usize;
        assert!(pin_raw_copy_owners(dst + 240, src, 32).is_none());
        assert!(pin_raw_copy_owners(dst, src + 240, 32).is_none());
        assert!(pin_raw_copy_owners(dst, src, 0).is_none());
        assert!(pin_raw_copy_owners(usize::MAX, src, 2).is_none());
        // No speculative pin remains after either endpoint was refused.
        let (to, from) = pin_raw_copy_owners(dst + 16, src + 8, 32).unwrap();
        assert_eq!(to.0, destination as usize);
        assert_eq!(from.0, source as usize);
        let (same_to, same_from) = pin_raw_copy_owners(src + 16, src + 8, 32).unwrap();
        assert_eq!(same_to.0, same_from.0);
        drop((same_to, same_from));
        assert_eq!(crate::resource::resource_release(source), 1);
        assert_eq!(crate::resource::resource_release(destination), 1);
        drop((to, from));
        assert!(pin_raw_copy_owners(dst, src, 32).is_none());
    }

    #[test]
    fn native_table_constant_owner_holds_exact_title_allocation() {
        let resource = crate::resource::test_buffer(256);
        let (data, _) = crate::resource::buffer_bytes(resource).unwrap();
        let address = data as u64 + 16;
        let key = crate::shadow::pin_buffer(address, Some(16)).unwrap();
        assert_eq!(key.resource, resource as usize);
        let retained = super::ConstantOwner(key.resource);
        // The title drops its reference while the recording still owns
        // the copy-back destination. A second pin proves it remains live.
        assert_eq!(crate::resource::resource_release(resource), 1);
        let again = crate::shadow::pin_buffer(address, Some(16)).unwrap();
        assert_eq!(again, key);
        assert_eq!(crate::resource::resource_release(resource), 1);
        drop(retained);
        assert!(crate::shadow::pin_buffer(address, Some(16)).is_none());
    }

    #[test]
    fn cpu_b190_explicit_texture_source_retained_through_recording_reset() {
        for submitted in [false, true] {
            let resource = crate::resource::test_buffer(256);
            let (data, _) = crate::resource::buffer_bytes(resource).unwrap();
            let at = data as usize;
            assert!(super::ConstantOwner::explicit_buffer(resource, at+250, 16).is_none());
            assert!(super::ConstantOwner::explicit_buffer(resource, at, 0).is_none());
            let mut recording = super::Deferred::default();
            assert!(recording.retain_texture_source(resource, at+16, 32));
            // The deferred fill must read submission-time bytes, not a
            // snapshot taken at recording.
            unsafe { data.add(16).write_bytes(0x7b, 32); }
            assert_eq!(crate::resource::resource_release(resource), 1);
            if submitted {
                let mut bytes = [0u8; 32];
                super::copy_mapped(bytes.as_mut_ptr(), (at+16) as *const u8, bytes.len(), false);
                assert_eq!(bytes, [0x7b; 32]);
            }
            drop(recording);
            assert!(crate::shadow::registered_buffer_extent(resource as usize).is_none());
        }
    }

    #[test]
    fn native_readback_rows_preserve_padding_and_reject_invalid_extents() {
        use super::native_readback_span as span;
        assert_eq!(span(80, 1, 80, 256, 256), Some(80));
        assert_eq!(span(80, 3, 96, 256, 768), Some(272));
        assert_eq!(span(256, 2, 256, 256, 512), Some(512));
        assert_eq!(span(80, 0, 80, 256, 256), None);
        assert_eq!(span(0, 1, 80, 256, 256), None);
        assert_eq!(span(80, 2, 79, 256, 512), None);
        assert_eq!(span(80, 2, 80, 128, 512), None);
        assert_eq!(span(80, 2, 80, 256, 511), None);
        assert_eq!(span(80, 2, u64::MAX, 256, 512), None);
        assert_eq!(span(80, u64::MAX, 80, 256, u64::MAX), None);
    }

    #[test]
    fn cpu_b178_readback_producers_certify_only_emitted_physical_rows() {
        use super::{readback_producer_ranges, raw_section_producer_emitted, raw_section_union};
        use crate::{inplace::SectionBytes, resource::PlacedFootprint};
        use windows::Win32::Graphics::{Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT, Dxgi::Common::DXGI_FORMAT};
        let title = PlacedFootprint::test_shape(512, 28, 8, 5, 3, 40);
        let source = D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT(28), Width: 10, Height: 10, Depth: 4, RowPitch: 256 };
        let (_, plan) = title.native_readback_rows(&source, 10, 40, [1, 2, 1],
            Some([2, 4, 0, 5, 6, 2]), false).unwrap();
        let base = 0x10000usize;
        let physical = 4096u64;
        let ranges = readback_producer_ranges(base, plan).collect::<Vec<_>>();
        assert_eq!(ranges, [(base+284, 12), (base+324, 12), (base+484, 12), (base+524, 12)]);
        let mut emitted = std::collections::HashSet::new();
        let covers = |keys: &std::collections::HashSet<_>, consumer, offset, len| {
            let wanted = SectionBytes::new(7, physical+offset, len).unwrap();
            raw_section_union(wanted, || ranges.iter().filter_map(|&(at, bytes)| {
                raw_section_producer_emitted(keys, (9, at, bytes), 42, consumer)
                    .then(|| SectionBytes::new(7, physical+(at-base) as u64, bytes as u64).unwrap())
            }))
        };
        assert!(!covers(&emitted, 42, 284, 12));
        for &(at, bytes) in &ranges { emitted.insert((9, at, bytes)); }
        assert!(covers(&emitted, 42, 284, 12));
        assert!(covers(&emitted, 42, 328, 8));
        assert!(!covers(&emitted, 43, 284, 12));
        assert!(!covers(&emitted, 42, 283, 12));
        assert!(!covers(&emitted, 42, 284, 52));
        assert!(!covers(&emitted, 42, 296, 28));
        assert!(!covers(&emitted, 42, 336, 148));
    }

    #[test]
    fn cpu_b178_dense_readback_producer_coalesces_without_certifying_padding() {
        use super::readback_producer_ranges;
        use crate::resource::PlacedFootprint;
        use windows::Win32::Graphics::{Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT, Dxgi::Common::DXGI_FORMAT};
        let source = D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT(28), Width: 64, Height: 64, Depth: 1, RowPitch: 256 };
        let title = PlacedFootprint::test_shape(512, 28, 64, 64, 1, 256);
        let (_, plan) = title.native_readback_rows(&source, 64, 256, [0;3], None, false).unwrap();
        assert_eq!(readback_producer_ranges(0x10000, plan).collect::<Vec<_>>(), [(0x10000, 16384)]);
        let (_, padded) = PlacedFootprint::test_shape(512, 28, 64, 64, 1, 272)
            .native_readback_rows(&source, 64, 256, [0;3], None, false).unwrap();
        let ranges = readback_producer_ranges(0x10000, padded).collect::<Vec<_>>();
        assert_eq!(ranges.len(), 64);
        assert!(ranges.iter().enumerate().all(|(i, &(at, n))| at == 0x10000 + 272*i && n == 256));
    }

    #[test]
    fn native_constant_plan_preserves_exact_range_and_alignment() {
        use super::{ConstantPlan::*, native_constant_plan as plan};
        assert_eq!(plan(0, 64, 64, 0x1000, 256), Some(Copy { padded: 256 }));
        assert_eq!(plan(0, 256, 256, 0x1000, 256), Some(Direct));
        assert_eq!(plan(16, 64, 240, 0x1010, 256), Some(Copy { padded: 256 }));
        assert_eq!(plan(256, 16, 16, 0x1100, 272), Some(Copy { padded: 256 }));
        assert_eq!(plan(0, 65536, 65536, 0x1000, 65536), Some(Direct));
        assert_eq!(plan(0, 0, 256, 0x1000, 256), None);
        assert_eq!(plan(0, 65537, 65537, 0x1000, 65537), None);
        assert_eq!(plan(16, 64, 63, 0x1010, 256), None);
        assert_eq!(plan(240, 32, 32, 0x10f0, 256), None);
        assert_eq!(plan(u64::MAX, 16, 16, 0x1000, u64::MAX), None);
        assert_eq!(plan(0, 16, 16, u64::MAX - 7, 256), None);
    }
    /// What copies with two sides cost to make (ignored: a measurement for
    /// `VICTORY_CARD_ALL`): buffers of 64 KiB on the card and in the PC's
    /// memory.
    #[test]
    #[ignore]
    fn small_buffers_cost() {
        let Some(host) = super::host() else {
            return;
        };
        const N: usize = 1000;
        let used = || host.video_memory().map_or(0, |m| m[1] >> 20);
        let before = used();
        let t = std::time::Instant::now();
        let card: Vec<_> = (0..N).map(|_| host.uav_buffer(1 << 16)).collect();
        let card_us = t.elapsed().as_micros() as f64 / N as f64;
        let after = used();
        let t = std::time::Instant::now();
        let pc: Vec<_> = (0..N).map(|_| host.shared_buffer(1 << 16)).collect();
        let pc_us = t.elapsed().as_micros() as f64 / N as f64;
        println!(
            "{N} buffers of 64 KiB: on the card {card_us:.0} us each, {} MB of its memory; in the PC's memory {pc_us:.0} us each",
            after.saturating_sub(before)
        );
        drop((card, pc));
    }
}
