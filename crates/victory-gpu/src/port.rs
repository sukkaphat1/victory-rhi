//! Renderer port #1: the title's 32-bit graphics heap as the card's own
//! memory (`VICTORY_PORT_CONSTANTS`, off by default).
//!
//! What the title does (game_scarlett_master.exe, the routine at image
//! +0x1e86440, reached at its start): one `XMemVirtualAlloc` of the five
//! sizes it is given together (kind 0x42000: a reservation of 64 KiB
//! pages, flags 7: graphics memory below 4 GiB, 185 MB at 0x34310000 in
//! every run so far), split into five placeholders (`VirtualFree` with
//! `MEM_PRESERVE_PLACEHOLDER`), each turned into graphics memory of its own
//! protection (`XMemVirtualAlloc`, kind 0x20406000, flags 0x27); then ONE
//! `XMemAllocatePhysicalPages` for all their pages and five
//! `XMemMapPhysicalPages`, in order, each from the next page of that one
//! array. `xmem` makes one section of all the pages, so the whole
//! reservation is one stretch of one section: views that follow one
//! another in memory and in the section alike. The title's 174 MB buffer at
//! 0x34e10000 (where its ring of constants lies, and what the skinning
//! passes write through one view of all of it) is in it; it is never
//! tile-mapped (`CopyPageMappings` maps the GPU heap's pages, not these).
//!
//! What the layer did with it: a host copy in the card's memory, the title's
//! writes found and sent up (17 MB a frame in ~600 pieces), what shaders
//! wrote fetched back and merged, and every constant buffer read out of it
//! (~6,000 fills a frame) either waited for flights or done on the card
//! from the copy.
//!
//! What is done here instead: the stretch is mapped once more, at an
//! address of ours (a view of the same section: the same physical pages),
//! and opened as a host heap there (`OpenExistingHeapFromAddress1`); title
//! buffers and windows of title memory in it are buffers placed in that
//! heap ([`crate::shadow::Shadow`]'s in-place form): the card reads and
//! writes the title's bytes where the title wrote them. Nothing is tracked,
//! sent up, fetched back or compared for it, and no compare or hash pass
//! of ours ever runs over it (they are for copies in the card's memory:
//! one such pass over memory shared with the PC removed the device on
//! another tree). No tile mapping is ever made into this heap (that removes
//! the device).
//!
//! Why our own view: a heap opened from an address holds the pages it was
//! opened on: the title could not unmap, decommit or protect them while it
//! stands. Opened on our view, the title's own views stay free to change.
//! When the title maps other pages at such an address, what is in place
//! there is let go (`crate::inplace::title_memory_freeing`) and the region
//! forgotten. The extra view belongs to the native heap; each native buffer
//! retains the heap even if only a descriptor or a recorded list holds it.
//! After the final native owner releases it, the extra view is unmapped.
//!
//! What it assumes: the CPU steps of ours that read this memory at
//! submission (fills of constant buffers, the title's buffer copies done on
//! the CPU) read what the title's CPU wrote, not what a submission still in
//! the air writes there: in place nothing tells the flights' writes, so
//! nothing waits for them. The title's constants are its CPU's; how many
//! such steps there are is on the frame-rate line ([`log`]).

use std::sync::{Mutex, Weak};
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, Interface};
use windows_sys::Win32::System::Memory as mem;

use crate::inplace::{Placed, SectionIdentity, cover, native_section_backing};

#[path = "port_owner.rs"]
mod owner;

const K64: u64 = 64 << 10;

/// The ported memory lies below this: the title's graphics memory for
/// 32-bit addresses, which only that heap is.
const LOW: u64 = 1 << 32;

/// The most bytes of one region: its pages are locked into the PC's memory
/// while the heap stands.
const MOST: u64 = 512 << 20;

/// `VICTORY_PORT_CONSTANTS`: `1` turns renderer port #1 on (title buffers
/// and windows of title memory in the title's 32-bit graphics memory, view
/// memory that is one stretch of a section, used in place); unset or
/// anything else: off, everything as before.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Read once, here: the switch of renderer port #1.
    *ON.get_or_init(|| std::env::var("VICTORY_PORT_CONSTANTS").is_ok_and(|v| v.trim() == "1"))
}

/// The section route is writable, not an upload heap. Until physical
/// validation, opt in separately to the command-order candidate.
pub(crate) fn ordering() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    on() && *ON.get_or_init(|| std::env::var_os("VICTORY_PORT_SECTION_ORDER").is_some_and(|v| v == "1"))
}

// Sticky: recorded lists and bare descriptor references can retain a
// section after its registry mapping is removed.
static ORDERED_USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn ordering_used() -> bool {
    ORDERED_USED.load(Ordering::Acquire)
}

/// A stretch of title memory opened as a heap through a view of ours.
struct Region {
    start: u64,
    end: u64,
    section: SectionIdentity,
    offset: u64,
    heap: ID3D12Heap,
    // Ordered shared sections use one resource for the whole allocation.
    // Every logical Shadow has its own bias into this physical buffer.
    canonical: Option<ID3D12Resource>,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Region {}

static REGIONS: Mutex<Vec<Region>> = Mutex::new(Vec::new());

// Opt-in original ring contract. A retiring registration keeps the
// affected VA extent so a new import cannot silently bind a recycled
// range before the next verified initialization. Existing COM owners
// are retained by the ordinary section lifetime machinery.
#[derive(Clone, Copy)]
struct RingRegistration {
    section: crate::inplace::RingSection,
    live: bool,
    occurrence: RingOccurrence,
}

/// Physical section identity alone is insufficient: the original
/// renderer can reset and publish the same section at the same VA.
/// This stamp names a renderer publication, not a physical byte range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingOccurrence(u64);

/// Immutable source identity of a deferred CPU fill. A raw address
/// (including a same-section alias) is not a renderer publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RingFillSource {
    at: usize,
    len: usize,
    receipt: Option<(RingOccurrence, crate::inplace::SectionBytes)>,
}

static RING_REGISTRATION: Mutex<Option<RingRegistration>>=Mutex::new(None);
static RING_REGISTERED:std::sync::atomic::AtomicBool=std::sync::atomic::AtomicBool::new(false);
// Only native issue + Signal holds a reader. Original reset/retirement
// excludes that short CPU interval, never waits for a GPU fence, and
// releases the writer before touching any shadow registry or original code.
static RING_ISSUE:std::sync::RwLock<()>=std::sync::RwLock::new(());

fn next_ring_registration(old:Option<RingRegistration>,section:crate::inplace::RingSection)
    ->Option<RingRegistration> {
    if let Some(old)=old {
        if old.live {return (old.section==section).then_some(old);}
    }
    let serial=old.map_or(0,|r|r.occurrence.0).checked_add(1)?;
    Some(RingRegistration {section,live:true,occurrence:RingOccurrence(serial)})
}

/// Publish only after the complete original renderer initialization.
/// No native allocation or guest pointer rewrite occurs here.
pub fn register_ring_section(section:crate::inplace::RingSection)->bool {
    register_ring_section_occurrence(section).is_some()
}

/// Return the exact occurrence assigned by this publication, not a later lookup.
pub fn register_ring_section_occurrence(section:crate::inplace::RingSection)->Option<RingOccurrence> {
    if !ordering() {return None;}
    let Some(_mapping)=crate::watch::title_memory_reading_now() else {return None;};
    if !crate::inplace::ring_section_current(section) {return None;}
    let Ok(issue)=RING_ISSUE.try_write() else {return None;};
    let Ok(mut registered)=RING_REGISTRATION.try_lock() else {return None;};
    let Some(next)=next_ring_registration(*registered,section) else {return None;};
    let changed=registered.is_none_or(|r|r.occurrence!=next.occurrence);
    *registered=Some(next);
    RING_REGISTERED.store(true,Ordering::Release);
    drop(registered);
    drop(issue);
    drop(_mapping);
    if changed {
        // Clear only old address-cache owners. Already recorded lists
        // and descriptors retain their immutable old occurrence stamps.
        crate::shadow::invalidate_ring_placements(section,next.occurrence);
    }
    Some(next.occurrence)
}

/// Called before the native renderer resets or tears down its ring.
/// Never drop actual native resource owners here.
pub fn retire_ring_section() {
    retire_ring_where(|_|true);
}

fn retire_ring_where(predicate:impl Fn(crate::inplace::RingSection)->bool) {
    if !RING_REGISTERED.load(Ordering::Acquire) {return;}
    // Unrelated mappings must not queue behind the renderer's issue
    // interval. Release this probe before taking the leaf writer.
    if !RING_REGISTRATION.lock().unwrap_or_else(|e|e.into_inner())
        .is_some_and(|r|r.live && predicate(r.section)) {return;}
    let _issue=RING_ISSUE.write().unwrap_or_else(|e|e.into_inner());
    if let Some(registration)=RING_REGISTRATION.lock().unwrap_or_else(|e|e.into_inner()).as_mut()
        && predicate(registration.section) {registration.live=false;}
}

/// RHI preflight also needs the registration, not only the section
/// geometry (which could disappear and be recreated unchanged).
pub fn registered_ring_section_live(section:crate::inplace::RingSection)->bool {
    let Some(_mapping)=crate::watch::title_memory_reading_now() else {return false;};
    let Ok(registered)=RING_REGISTRATION.try_lock() else {return false;};
    registered.is_some_and(|r|r.live && r.section==section)
        && crate::inplace::ring_section_current(section)
}

/// Hold the real mapping and publication readers through a short, finite
/// CPU ownership transaction. Never call native code, wait, acquire a
/// blocking lock, or reenter the mapping/registration API in `commit`.
/// The caller still owns its original context/node lifetime. These try
/// locks may refuse under contention before any transaction mutation.
pub fn with_ring_section_occurrence<T>(section:crate::inplace::RingSection,
    occurrence:RingOccurrence,commit:impl FnOnce()->T)->Option<T> {
    let _mapping=crate::watch::title_memory_reading_now()?;
    let _issue=RING_ISSUE.try_read().ok()?;
    let registered=(*RING_REGISTRATION.try_lock().ok()?)?;
    if !registered.live || registered.section!=section || registered.occurrence!=occurrence
        || !crate::inplace::ring_section_current(section) {return None;}
    Some(commit())
}

/// The host already owns its existing mapping lease. No extra lock if
/// this candidate has never published; no waits on the submission side.
pub(crate) fn ring_issue_guard()->Option<Option<std::sync::RwLockReadGuard<'static,()>>> {
    // Also exclude the first publication while an earlier untagged
    // recording is issuing under the requested mode.
    if !RING_REGISTERED.load(Ordering::Acquire)
        && !ring_requested() {
        return Some(None);
    }
    RING_ISSUE.try_read().ok().map(Some)
}

fn ring_requested()->bool {
    static REQUESTED:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *REQUESTED.get_or_init(||std::env::var_os("VICTORY_RING_SHARED_BACKING").is_some_and(|v|v=="1"))
}

pub(crate) fn ring_fill_tracking()->bool {
    RING_REGISTERED.load(Ordering::Acquire) || (ordering() && ring_requested())
}

// Mapping lease held. Exact ring reads require a complete contiguous
// physical run; unknown mapped aliases or mixed ring/private ranges are
// not silently downgraded to ordinary upload fills.
fn ring_fill_receipt(at:usize,len:usize)->Option<Option<(RingOccurrence,crate::inplace::SectionBytes)>> {
    let end=at.checked_add(len)?;
    if len==0 || !RING_REGISTERED.load(Ordering::Acquire) {return Some(None);}
    let registration=(*RING_REGISTRATION.try_lock().ok()?)?;
    let spans=crate::inplace::capture_ring_fill_spans(at,len)?;
    let touches=registration.section.overlaps(at,end)
        || spans.iter().any(|&span|registration.section.owns_bytes(span));
    if !touches {return Some(None);}
    let [span]=spans.as_slice() else {return None;};
    if !registration.live || !registration.section.owns_bytes(*span)
        || span.len()!=len as u64 || !crate::inplace::ring_section_current(registration.section)
        || !crate::inplace::ring_range_mapped(at,end) {
        return None;
    }
    Some(Some((registration.occurrence,*span)))
}

impl RingFillSource {
    pub(crate) fn record(at:usize,len:usize)->Option<Self> {
        let _mapping=crate::watch::title_memory_reading_now()?;
        let _issue=ring_issue_guard()?;
        Self::record_leased(at,len)
    }

    fn record_leased(at:usize,len:usize)->Option<Self> {
        Some(Self {at,len,receipt:ring_fill_receipt(at,len)?})
    }

    /// A title-to-title Copy records both endpoints in one publication
    /// and mapping interval. Neither endpoint may be restamped later.
    pub(crate) fn record_copy(dst:usize,src:usize,len:usize)->Option<(Self,Self)> {
        let _mapping=crate::watch::title_memory_reading_now()?;
        let _issue=ring_issue_guard()?;
        Some((Self::record_leased(dst,len)?,Self::record_leased(src,len)?))
    }

    /// The destination is title memory, unlike the private upload in
    /// copy_checked. An optimistic copy followed by validation would
    /// already have overwritten the new publication. Prepare its write
    /// watcher outside the leaf locks, then revalidate *before* touching
    /// bytes and hold both leases through the actual kernel read/write.
    pub(crate) fn copy_title_checked(dst:Self,src:Self)->Option<()> {
        Self::copy_title_prepared(dst,src,crate::watch::kernel_writing)
    }

    fn copy_title_prepared<G>(dst:Self,src:Self,prepare:impl FnOnce(usize,usize)->G)->Option<()> {
        Self::copy_title_snapshot(dst,src,prepare,false).map(|_|())
    }

    /// Placed CPU mirror needs the same bytes for the upload and the
    /// destination shadow reference. Return the single existing snapshot
    /// only after verifying the actual destination under the same leaves.
    pub(crate) fn copy_title_mirror(dst:Self,src:Self)->Option<Vec<u8>> {
        Self::copy_title_snapshot(dst,src,crate::watch::kernel_writing,true)
    }

    fn copy_title_snapshot<G>(dst:Self,src:Self,prepare:impl FnOnce(usize,usize)->G,verify:bool)->Option<Vec<u8>> {
        // A full private snapshot handles even overlapping physical
        // aliases. Bound the scratch for this experimental CPU route;
        // do not guess direction for scattered/unknown ordinary views.
        const MAX_SNAPSHOT:usize=16<<20;
        if dst.len!=src.len || dst.len==0 || dst.len>MAX_SNAPSHOT {return None;}
        let (epoch,stamp)={
            let _mapping=crate::watch::title_memory_reading_now()?;
            let _issue=ring_issue_guard()?;
            if !dst.current() || !src.current() {return None;}
            (crate::watch::changes(),ring_publication_stamp()?)
        };
        let mut bytes=Vec::new();
        bytes.try_reserve_exact(src.len).ok()?;
        bytes.resize(src.len,0u8);
        // Includes the exact physical producer notification and prevents
        // a refresh from re-protecting the destination during this copy.
        // Materialization and descriptor callbacks must be outside both
        // mapping/publication leaves. A mapping change refuses this path.
        let writer=prepare(dst.at,dst.len);
        let copied={
            let mapping=crate::watch::title_memory_reading_at_epoch(epoch)?;
            let _issue=ring_issue_guard()?;
            if ring_publication_stamp()?!=stamp || !dst.current() || !src.current() {return None;}
            // No soft-view lookup, user-mode fault, sparse zeros, or
            // callbacks after these checks. A failed source read cannot
            // modify any title bytes. A failed kernel destination write
            // is terminal, never retried against a new mapping.
            if !crate::host::read_private_landing(&mapping,src.at,&mut bytes)
                || !crate::host::write_private_landing(&mapping,dst.at,&bytes) {return None;}
            if verify {
                // Do not allocate a second payload just to verify the
                // mirror. The kernel may have written a prefix on error.
                let mut there=[0u8;4096];
                for (i,piece) in bytes.chunks(there.len()).enumerate() {
                    let at=dst.at.checked_add(i.checked_mul(there.len())?)?;
                    let out=&mut there[..piece.len()];
                    if !crate::host::read_private_landing(&mapping,at,out) || out!=piece {return None;}
                }
            }
            true
        };
        drop(writer);
        copied.then_some(bytes)
    }

    /// The caller already owns the title mapping lease (and, at native
    /// issue, the publication reader). Never restamp a retained fill.
    pub(crate) fn current(self)->bool {
        ring_fill_receipt(self.at,self.len)==Some(self.receipt)
    }

    /// Physical overlap of the retained recording, independent of a
    /// transient disappearance of its virtual alias during preflight.
    pub(crate) fn conflicts(self,spans:&[crate::inplace::SectionBytes])->bool {
        self.receipt.is_some_and(|(_,bytes)|spans.iter().any(|&other|bytes.overlaps(other)))
    }

    /// Two positive receipts of the same live ring publication can
    /// prove a deferred title write disjoint from a late capture.
    /// A non-ring receipt is not physical identity evidence. Caller
    /// separately revalidates both against the current mapping.
    pub(crate) fn disjoint_ring(self, other:Self)->bool {
        let (Some((a,from)),Some((b,to)))=(self.receipt,other.receipt) else {return false;};
        let (Some(end),Some(other_end))=(self.at.checked_add(self.len),
            other.at.checked_add(other.len)) else {return false;};
        a==b && from.same_section(to) && from.len()==self.len as u64
            && to.len()==other.len as u64 && !from.overlaps(to)
            && (end<=other.at || other_end<=self.at)
    }

    #[cfg(test)]
    pub(crate) fn test_receipt(at:usize,len:usize,stamp:u64,bytes:Option<crate::inplace::SectionBytes>)->Self {
        Self {at,len,receipt:bytes.map(|bytes|(RingOccurrence(stamp),bytes))}
    }

    /// A private host transformation (e.g. rectangle expansion) may
    /// consume only this exact recorded range, never a raw title pointer.
    /// The transform runs unlocked on an immutable snapshot; refuse a
    /// changed mapping/publication before its output can be issued.
    pub(crate) fn with_host_bytes(self,work:impl FnOnce(&[u8]))->Option<()> {
        let mut bytes=Vec::new();
        bytes.try_reserve_exact(self.len).ok()?;
        bytes.resize(self.len,0u8);
        self.with_host_scratch(&mut bytes,work)
    }

    /// Read a prefix of the *whole* recorded source into caller-owned
    /// private storage. Linear planes can use their upload directly;
    /// detiling reuses the existing per-thread capture scratch.
    pub(crate) fn with_host_scratch<R>(self,bytes:&mut [u8],work:impl FnOnce(&[u8])->R)->Option<R> {
        if bytes.len()>self.len {return None;}
        let (epoch,stamp)={
            let mapping=crate::watch::title_memory_reading_now()?;
            let _issue=ring_issue_guard()?;
            if !self.current() {return None;}
            let stamp=ring_publication_stamp()?;
            if !crate::host::read_private_landing(&mapping,self.at,bytes) {return None;}
            (crate::watch::changes(),stamp)
        };
        let result=work(bytes);
        let _mapping=crate::watch::title_memory_reading_at_epoch(epoch)?;
        let _issue=ring_issue_guard()?;
        (ring_publication_stamp()?==stamp && self.current()).then_some(result)
    }

    /// Returns true for an exact ring read, false for a successfully
    /// checked ordinary fill, or None if the recording receipt was lost.
    /// Never hold either leaf across the ordinary materialization path.
    pub(crate) fn copy_checked(self,dst:*mut u8,ordinary:impl FnOnce())->Option<bool> {
        let mapping=crate::watch::title_memory_reading_now()?;
        let issue=ring_issue_guard()?;
        if !self.current() {return None;}
        if self.receipt.is_none() {
            // Ordinary fills can materialize soft pages. Observe the
            // exact mapping and publication interval around that copy,
            // including a first publication or transient reset/rebind.
            let epoch=crate::watch::changes();
            let stamp=ring_publication_stamp()?;
            drop(issue);
            drop(mapping);
            ordinary();
            let _mapping=crate::watch::title_memory_reading_at_epoch(epoch)?;
            let _issue=ring_issue_guard()?;
            return (ring_publication_stamp()?==stamp && self.current()).then_some(false);
        }
        // Both leases remain held through the exact kernel read. No
        // materialization, sparse zeros, callbacks or GPU waits here.
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut done=0;
        let copied=unsafe {ReadProcessMemory(GetCurrentProcess(),self.at as *const _,dst.cast(),
            self.len,&mut done)!=0 && done==self.len};
        copied.then_some(true)
    }
}

fn ring_publication_stamp()->Option<Option<(RingOccurrence,bool)>> {
    Some(RING_REGISTRATION.try_lock().ok()?.map(|r|(r.occurrence,r.live)))
}

fn ring_admission(registration:Option<RingRegistration>,at:usize,end:usize,
    first:usize,bytes:usize,identity:SectionIdentity,offset:u64,
    current:impl FnOnce(crate::inplace::RingSection)->bool)->Option<Option<RingOccurrence>> {
    let Some(registration)=registration else {return Some(None);};
    let touches=registration.section.overlaps(at,end);
    if !touches && !registration.section.owns_identity(identity) {return Some(None);}
    // A separate VA alias of this same section may reuse the canonical
    // physical buffer by its checked section offset, but it cannot
    // resurrect a retired original backing. Only the primary original
    // range requires the exact five-view extent.
    (registration.live && (!touches || registration.section.matches_backing(first,bytes,identity,offset))
        && current(registration.section)).then_some(Some(registration.occurrence))
}

// Called only with the mapping lease already held. Copy the registration
// before consulting the view registry; no additional lock is retained
// through native heap opening, list recording or any original callback.
fn ring_import_receipt(at:usize,end:usize,first:usize,bytes:usize,
    identity:SectionIdentity,offset:u64)->Option<Option<RingOccurrence>> {
    if !RING_REGISTERED.load(Ordering::Acquire) {return Some(None);}
    let registration=RING_REGISTRATION.try_lock().ok()?;
    let registered=*registration;
    drop(registration);
    ring_admission(registered,at,end,first,bytes,identity,offset,crate::inplace::ring_section_current)
}

#[cfg(test)]
fn ring_import_admitted(at:usize,end:usize,first:usize,bytes:usize,
    identity:SectionIdentity,offset:u64)->bool {
    ring_import_receipt(at,end,first,bytes,identity,offset).is_some()
}

/// Cheap recording-cache check. The actual section/COM mapping is
/// re-resolved at submission, under the existing title mapping lease.
/// A stale stamped Shadow must never be downgraded to an ordinary copy.
pub(crate) fn ring_shadow_current(at:u64,len:u64,bytes:crate::inplace::SectionBytes,
    occurrence:Option<RingOccurrence>)->bool {
    if !RING_REGISTERED.load(Ordering::Acquire) {return occurrence.is_none();}
    let Ok(registration)=RING_REGISTRATION.try_lock() else {return false;};
    let Some(r)=*registration else {return occurrence.is_none();};
    let Some(end)=at.checked_add(len) else {return false;};
    if r.section.overlaps(at as usize,end as usize) || r.section.owns_bytes(bytes) {
        r.live && r.section.owns_bytes(bytes) && occurrence==Some(r.occurrence)
    } else {
        occurrence.is_none()
    }
}

/// Physical conflict metadata is independent of the address lookup
/// cache. A descriptor-only native buffer can keep the old heap and its
/// view alive after section closure. Never lose that exclusion merely
/// because the original Region is removed.
struct SectionLifetime {
    section: SectionIdentity,
    span: crate::inplace::SectionBytes,
    // The heap notice owns this token through actual unmap, even after
    // all cached regions and Rust Shadow owners are gone.
    mapping: Weak<()>,
    canonical: bool,
}

const IMPORT_HISTORY: usize = 1024;

#[derive(Clone, Copy)]
struct ImportMutation {
    epoch: u64,
    span: Option<crate::inplace::SectionBytes>,
}

struct SectionLifetimes {
    owners: Vec<SectionLifetime>,
    epoch: u64,
    history: [ImportMutation; IMPORT_HISTORY],
}

impl SectionLifetimes {
    const MAX: usize = 4096;

    const fn new() -> Self {
        Self { owners: Vec::new(), epoch: 0,
            history: [ImportMutation { epoch: 0, span: None }; IMPORT_HISTORY] }
    }

    fn prune(&mut self) {
        self.owners.retain(|owner| owner.mapping.strong_count() != 0);
    }

    fn retains_section(&mut self, section: SectionIdentity) -> bool {
        self.prune();
        self.owners.iter().any(|owner| owner.section == section)
    }

    fn publish(&mut self, section: SectionIdentity, offset: u64, len: u64,
        mapping: Weak<()>, canonical: bool) -> Option<()> {
        let span = crate::inplace::SectionBytes::with_identity(section, offset, len)?;
        self.prune();
        // Canonical means one resource owns the entire physical allocation.
        // Do not mix a whole-section import with retained nonordered heaps.
        if mapping.strong_count() == 0 || self.owners.iter().any(|owner|
            owner.section == section && (canonical || owner.canonical))
            || self.owners.len() >= Self::MAX {
            return None;
        }
        self.owners.try_reserve(1).ok()?;
        // Publication is before exposure, and each occurrence receives
        // a nonwrapping receipt even if its native owner dies immediately.
        let epoch = self.epoch.checked_add(1)?;
        self.epoch = epoch;
        self.history[(epoch % IMPORT_HISTORY as u64) as usize] =
            ImportMutation { epoch, span: Some(span) };
        self.owners.push(SectionLifetime { section, span, mapping, canonical });
        Some(())
    }

    fn capture_epoch(&self, spans: &[crate::inplace::SectionBytes]) -> Option<u64> {
        if self.owners.iter().any(|owner| owner.mapping.strong_count() != 0
            && spans.iter().any(|span| span.overlaps(owner.span))) { return None; }
        Some(self.epoch)
    }

    fn capture_current(&self, spans: &[crate::inplace::SectionBytes], epoch: u64) -> bool {
        let Some(count) = self.epoch.checked_sub(epoch) else { return false; };
        if count > IMPORT_HISTORY as u64 { return false; }
        for delta in 1..=count {
            let expected = epoch + delta;
            let mutation = self.history[(expected % IMPORT_HISTORY as u64) as usize];
            if mutation.epoch != expected || mutation.span.is_none_or(|import|
                spans.iter().any(|span| span.overlaps(import))) { return false; }
        }
        true
    }

    // Do not pin surrounding pages that are already imported by an
    // independently retained heap. A requested overlapping range keeps
    // the legacy placement contract, but cannot enlarge the overlap by
    // preemptively importing other pages of the stretch.
    fn layout_for(&mut self, section: SectionIdentity, layout: (u64, u64, u64),
        asked_offset: u64, asked_bytes: u64) -> Option<(u64, u64, u64)> {
        self.prune();
        let (first, bytes, offset) = layout;
        let end = offset.checked_add(bytes)?;
        let asked_end = asked_offset.checked_add(asked_bytes)?;
        if asked_bytes == 0 || asked_offset < offset || asked_end > end
            || !offset.is_multiple_of(K64) || !bytes.is_multiple_of(K64)
            || !asked_offset.is_multiple_of(K64) || !asked_bytes.is_multiple_of(K64) {
            return None;
        }
        let (mut lo, mut hi) = (offset, end);
        for owner in self.owners.iter().filter(|owner| owner.section == section) {
            if owner.canonical { return None; }
            let (a, b) = owner.span.bounds();
            if b <= offset || a >= end { continue; }
            if a < asked_end && asked_offset < b {
                // The exact request was already eligible in the old
                // nonordered route. Do not add another alias admission.
                lo = asked_offset;
                hi = asked_end;
                break;
            }
            if b <= asked_offset { lo = lo.max(b); }
            if a >= asked_end { hi = hi.min(a); }
        }
        if lo > asked_offset || hi < asked_end
            || !lo.is_multiple_of(K64) || !hi.is_multiple_of(K64) { return None; }
        Some((first.checked_add(lo.checked_sub(offset)?)?, hi.checked_sub(lo)?, lo))
    }

    fn snapshot(&mut self) -> Option<CanonicalBackings> {
        self.prune();
        let mut backings = CanonicalBackings::new();
        for owner in self.owners.iter().filter(|owner| owner.canonical) {
            backings.push(owner.span)?;
        }
        Some(backings)
    }
}

// Lock order: REGIONS -> SECTION_LIFETIMES. Snapshots never hold
// this leaf lock while acquiring the title view registry. Actual COM
// retirement only drops the unit Arc; it never enters this ledger.
static SECTION_LIFETIMES: Mutex<SectionLifetimes> =
    Mutex::new(SectionLifetimes::new());

/// A source capture must exclude both ordered and ordinary native
/// physical heaps, including retained mappings that lost their cache
/// entry. These checks consume only already resolved physical metadata,
/// never take VIEWS under the port lock, and never wait for a heap.
pub(crate) fn physical_capture_epoch(spans: &[crate::inplace::SectionBytes]) -> Option<u64> {
    SECTION_LIFETIMES.try_lock().ok()?.capture_epoch(spans)
}

pub(crate) fn physical_capture_current(spans: &[crate::inplace::SectionBytes], epoch: u64) -> bool {
    SECTION_LIFETIMES.try_lock().ok().is_some_and(|owners| owners.capture_current(spans, epoch))
}

/// An import cannot publish its native heap while a physical source is
/// being issued. The driver-side notice releases only a weak lifetime,
/// so actual COM retirement does not need this lock.
pub(crate) struct PhysicalCaptureIssue(std::sync::MutexGuard<'static, SectionLifetimes>);

impl PhysicalCaptureIssue {
    pub(crate) fn current(&self, spans: &[crate::inplace::SectionBytes], epoch: u64) -> bool {
        !spans.is_empty() && self.0.capture_current(spans, epoch)
            && self.0.capture_epoch(spans).is_some()
    }
}

pub(crate) fn physical_capture_issue() -> Option<PhysicalCaptureIssue> {
    Some(PhysicalCaptureIssue(SECTION_LIFETIMES.try_lock().ok()?))
}

/// Short-lived physical metadata snapshot, not native ownership.
/// Keep common small sets on the stack; larger sets spill fallibly.
/// Never truncate a conflict set on allocation failure.
pub(crate) struct CanonicalBackings {
    inline: [Option<crate::inplace::SectionBytes>; 16],
    count: usize,
    extra: Vec<crate::inplace::SectionBytes>,
}

impl CanonicalBackings {
    fn new() -> Self {
        Self { inline: [None; 16], count: 0, extra: Vec::new() }
    }

    pub(crate) fn push(&mut self, span: crate::inplace::SectionBytes) -> Option<()> {
        if self.count < self.inline.len() {
            self.inline[self.count] = Some(span);
            self.count += 1;
        } else {
            self.extra.try_reserve(1).ok()?;
            self.extra.push(span);
        }
        Some(())
    }

    pub(crate) fn conflicts(&self, at: usize, len: usize) -> bool {
        crate::inplace::section_write_conflict(
            self.inline[..self.count].iter().copied()
                .chain(self.extra.iter().copied().map(Some)), at, len)
    }
}

/// Physical ranges that must not acquire an independent GPU mirror.
/// Include native mappings retained after removal from the region cache.
/// Copy only metadata; alias lookup takes the view registry separately.
/// Missing evidence refuses.
pub(crate) fn canonical_backings() -> Option<CanonicalBackings> {
    if !ordering_used() { return Some(CanonicalBackings::new()); }
    SECTION_LIFETIMES.lock().ok()?.snapshot()
}

pub(crate) fn canonical_conflict(at: usize, len: usize) -> bool {
    len != 0 && canonical_backings().is_none_or(|backings| backings.conflicts(at, len))
}

/// The lowest start and highest end of every region (both 0: none), for a
/// quick look on the paths that run thousands of times a frame.
static BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Since the start: regions opened, their bytes; title buffers and windows
/// placed; refused because the memory is not one stretch of a section,
/// not committed, refused by the host; regions forgotten because the title
/// mapped other pages there. Then, since the last line: fills read out of
/// ported memory on the CPU, their bytes, buffer copies on the CPU that
/// touch it, their bytes.
static STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

/// Whether `[at, at + len)` may be ported: in the title's 32-bit graphics
/// memory.
pub(crate) fn wanted(at: u64, len: u64) -> bool {
    on() && at.checked_add(len).is_some_and(|end| end <= LOW && len > 0)
}

/// Title memory `[start, start + len)` in place, if [`wanted`] and the
/// memory is one stretch of a section: a buffer placed in the region's
/// heap. `None` leaves the caller to do what it did before.
pub(crate) fn place_for(start: u64, len: u64, window: bool) -> Option<Placed> {
    if !wanted(start, len) {
        return None;
    }
    let host = crate::host::host()?;
    match place_in(&host.device, start, len) {
        Ok(placed) => {
            if ordering() {
                ORDERED_USED.store(true, Ordering::Release);
            }
            crate::inplace::counted(window, len);
            let n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 32 || n.is_power_of_two() {
                tracing::info!(
                    start = format_args!("{start:#x}"),
                    len,
                    window,
                    "renderer port 1: title memory in place, read and written by the card where the title has it"
                );
            }
            Some(placed)
        }
        Err((at, why)) => {
            let n = STATS[at].fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(start = format_args!("{start:#x}"), len, window, why, "renderer port 1: title memory not in place, a copy as before");
            }
            None
        }
    }
}

/// [`place_for`]'s work: the region holding the pages of `[start, start +
/// len)`, opened if none does, and a buffer placed in it. `Err` with the
/// statistic to count and why.
pub(crate) fn place_in(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, (usize, String)> {
    owner::collect();
    let result = place_current(device, start, len);
    // Collect any mapping of a refused placement after its heap is dropped.
    owner::collect();
    result
}

fn aligned_range(start: u64, len: u64) -> Option<(u64, u64)> {
    if start == 0 || len == 0 { return None; }
    let end = start.checked_add(len)?.checked_next_multiple_of(K64)?;
    let at = start & !(K64 - 1);
    (at < end && usize::try_from(end).is_ok()).then_some((at, end))
}

fn place_current(device: &ID3D12Device, start: u64, len: u64) -> Result<Placed, (usize, String)> {
    let (at, end) = aligned_range(start, len).ok_or_else(|| (3, "invalid placement extent".to_owned()))?;
    // The shadow registry may already be locked by the caller; a remapper
    // takes the mapping lock before invalidating it. Never wait in reverse
    // order. A busy mapping uses the existing copy path instead.
    let _reading = crate::watch::title_memory_reading_now()
        .ok_or_else(|| (3, "title mapping is changing".to_owned()))?;
    let Some((first, bytes, section, offset)) = native_section_backing(at as usize, (end - at) as usize) else {
        return Err((3, format!("not one stretch of a section: {:?}", cover(at as usize, (end - at) as usize))));
    };
    let ring_occurrence=if ordering() {
        ring_import_receipt(at as usize,end as usize,first,bytes,section,offset)
            .ok_or_else(||(3,"original ring backing changed or retired".to_owned()))?
    } else {None};
    let layout = region_layout(first as u64, bytes as u64, offset, at, end)
        .ok_or_else(|| (3, "stretch does not hold the aligned extent".to_owned()))?;
    let asked_offset = offset.checked_add(at - first as u64)
        .ok_or_else(|| (3, "section offset overflow".to_owned()))?;
    let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    if ordering() {
        let capacity = crate::inplace::section_capacity(section)
            .ok_or_else(|| (3, "missing physical section registration".to_owned()))?;
        let bias = section_bias(asked_offset, start - at, len, capacity)
            .ok_or_else(|| (3, "invalid whole-section extent".to_owned()))?;
        if let Some(region) = regions.iter().find(|r| r.section == section && r.canonical.is_some()) {
            return canonical_placement(region, bias, len, capacity,ring_occurrence);
        }
        // Do not open a second heap on an already published allocation.
        // Initial admission needs the entire contiguous original low
        // mapping and a committed secondary view of the entire section.
        if regions.iter().any(|r| r.section == section)
            || !whole_section(first as u64, bytes as u64, offset, capacity) {
            return Err((3, "whole physical section not admitted".to_owned()));
        }
        if SECTION_LIFETIMES.lock().map_err(|_| (3, "section lifetime registry unavailable".to_owned()))?
            .retains_section(section) {
            return Err((3, "previous canonical section mapping still retained".to_owned()));
        }
        let mut region = open_region(device, section, (first as u64, capacity, 0), true)?;
        let resource = crate::inplace::place_owned(device, &region.heap, 0, capacity)
            .map_err(|e| (6, format!("no whole-section buffer: {e}")))?;
        region.canonical = Some(resource);
        let placed = canonical_placement(&region, bias, len, capacity,ring_occurrence)?;
        // The heap is already registered, but do not permanently mark
        // ordered execution used until a real canonical resource exists.
        // Both publications precede returning any native view.
        ORDERED_USED.store(true, Ordering::Release);
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(capacity, Ordering::Relaxed);
        regions.push(region);
        bounds(&regions);
        return Ok(placed);
    }
    if let Some(region) = regions.iter().find(|r| r.section == section
        && matches_region(r.start, r.end, r.section.handle, r.offset, at, end, section.handle, asked_offset)) {
        return place_region(device, region, start, at, end);
    }
    // Do not keep a newly opened mapping if the first native buffer could
    // not be created, attached to its owner, or addressed.
    let layout = SECTION_LIFETIMES.lock()
        .map_err(|_| (3, "section lifetime registry unavailable".to_owned()))?
        .layout_for(section, layout, asked_offset, end - at)
        .ok_or_else(|| (3, "physical import layout refused".to_owned()))?;
    let region = open_region(device, section, layout, false)?;
    let placed = place_region(device, &region, start, at, end)?;
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(region.end - region.start, Ordering::Relaxed);
    regions.push(region);
    bounds(&regions);
    Ok(placed)
}

fn whole_section(start: u64, bytes: u64, offset: u64, capacity: u64) -> bool {
    offset == 0 && bytes == capacity && capacity != 0 && capacity <= MOST
        && start.is_multiple_of(K64) && capacity.is_multiple_of(K64)
        && start.checked_add(capacity).is_some_and(|end| end <= LOW)
}

fn section_bias(aligned_offset: u64, intra_page: u64, len: u64, capacity: u64) -> Option<u64> {
    if !aligned_offset.is_multiple_of(K64) || intra_page >= K64 || len == 0 {
        return None;
    }
    let bias = aligned_offset.checked_add(intra_page)?;
    (bias.checked_add(len)? <= capacity).then_some(bias)
}

fn canonical_placement(region: &Region, bias: u64, len: u64, capacity: u64,
    ring_occurrence:Option<RingOccurrence>) -> Result<Placed, (usize, String)> {
    let invalid = || (6, "invalid canonical section placement".to_owned());
    let buffer = region.canonical.as_ref().ok_or_else(invalid)?;
    if region.offset != 0 || region.end - region.start != capacity
        || bias.checked_add(len).is_none_or(|end| end > capacity) {
        return Err(invalid());
    }
    let base = unsafe { buffer.GetGPUVirtualAddress() };
    let gpu = base.checked_add(bias).filter(|_| base != 0 && base.checked_add(capacity).is_some())
        .ok_or_else(invalid)?;
    let section = crate::inplace::SectionBytes::with_identity(region.section, bias, len).ok_or_else(invalid)?;
    Ok(Placed { buffer: buffer.clone(), heap: region.heap.clone(), gpu, bias,
        section_backed: true, section: Some(section),ring_occurrence })
}

/// Re-resolve an exact, already admitted canonical range. The caller
/// holds the title mapping read guard. This never opens a new heap or
/// creates a mirror, including when the raw range has no Resource object.
pub(crate) fn existing_canonical_view(at: usize, len: usize) -> Option<Placed> {
    if !ordering_used() || !wanted(at as u64, len as u64) { return None; }
    let (first, bytes, section, offset) = native_section_backing(at, len)?;
    let ring_occurrence=ring_import_receipt(at,at.checked_add(len)?,first,bytes,section,offset)?;
    let capacity = crate::inplace::section_capacity(section)?;
    let bias = exact_section_offset(at, len, first, bytes, offset, capacity)?;
    let regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let region = regions.iter().find(|r| r.section == section && r.canonical.is_some())?;
    canonical_placement(region, bias, len as u64, capacity,ring_occurrence).ok()
}

fn exact_section_offset(at: usize, len: usize, first: usize, bytes: usize, offset: u64, capacity: u64) -> Option<u64> {
    if len == 0 || at.checked_add(len)? > first.checked_add(bytes)? { return None; }
    let relative = at.checked_sub(first)?;
    let bias = offset.checked_add(relative as u64)?;
    (bias.checked_add(len as u64)? <= capacity).then_some(bias)
}

/// A retained GPU resource is still the exact current section, including
/// when a numeric section handle or guest VA has been reused.
pub(crate) fn canonical_view_matches(at: usize, len: usize,
    expected: crate::inplace::SectionBytes, buffer: &ID3D12Resource,
    occurrence:Option<RingOccurrence>) -> bool {
    existing_canonical_view(at, len).is_some_and(|placed|
        canonical_recording_matches(placed.section, placed.buffer.as_raw() as usize,placed.ring_occurrence,
            expected, buffer.as_raw() as usize,occurrence))
}

fn canonical_identity_matches(current: Option<crate::inplace::SectionBytes>, current_buffer: usize,
    expected: crate::inplace::SectionBytes, expected_buffer: usize) -> bool {
    current == Some(expected) && current_buffer != 0 && current_buffer == expected_buffer
}

fn canonical_recording_matches(current:Option<crate::inplace::SectionBytes>,current_buffer:usize,
    current_occurrence:Option<RingOccurrence>,expected:crate::inplace::SectionBytes,
    expected_buffer:usize,expected_occurrence:Option<RingOccurrence>)->bool {
    current_occurrence==expected_occurrence
        && canonical_identity_matches(current,current_buffer,expected,expected_buffer)
}

fn place_region(device: &ID3D12Device, region: &Region, start: u64, at: u64, end: u64)
    -> Result<Placed, (usize, String)>
{
    let buffer = crate::inplace::place_owned(device, &region.heap, at - region.start, end - at)
        .map_err(|e| (6, format!("no buffer placed in the region: {e}")))?;
    // SAFETY: a live buffer.
    let (gpu, bias) = translate_gpu(unsafe { buffer.GetGPUVirtualAddress() }, start, at, end)
        .ok_or_else(|| (6, "native GPU address outside the representable range".to_owned()))?;
    let section = crate::inplace::SectionBytes::with_identity(
        region.section, region.offset.checked_add(start - region.start)
            .ok_or_else(|| (6, "section offset overflow".to_owned()))?, end - start,
    ).ok_or_else(|| (6, "invalid section placement extent".to_owned()))?;
    Ok(Placed { buffer, heap: region.heap.clone(), gpu, bias, section_backed: true, section: Some(section),ring_occurrence:None })
}

fn translate_gpu(base: u64, start: u64, at: u64, end: u64) -> Option<(u64, u64)> {
    if base == 0 || at > start || start >= end { return None; }
    base.checked_add(end - at)?;
    let bias = start - at;
    Some((base + bias, bias))
}

fn matches_region(start: u64, stop: u64, section: usize, offset: u64,
    at: u64, end: u64, asked_section: usize, asked_offset: u64) -> bool {
    start <= at && at < end && end <= stop && section == asked_section
        && offset.checked_add(at - start) == Some(asked_offset)
}

/// Select a bounded, aligned subrange of the actual mapped section.
fn region_layout(mut first: u64, mut bytes: u64, mut offset: u64, at: u64, end: u64)
    -> Option<(u64, u64, u64)>
{
    let stop = first.checked_add(bytes)?;
    if first > at || at >= end || stop < end { return None; }
    if first < LOW && stop > LOW {
        bytes = LOW.saturating_sub(first);
    }
    if bytes > MOST {
        // Only what was asked for.
        offset = offset.checked_add(at - first)?;
        (first, bytes) = (at, end - at);
    }
    if bytes == 0 || bytes > MOST || first.checked_add(bytes)? < end
        || first % K64 != 0 || bytes % K64 != 0 || offset % K64 != 0
        || offset.checked_add(bytes).is_none() { return None; }
    Some((first, bytes, offset))
}

/// Opens the selected range through a view of ours of the same pages.
fn open_region(device: &ID3D12Device, section: SectionIdentity, layout: (u64, u64, u64),
    canonical: bool) -> Result<Region, (usize, String)> {
    let (first, bytes, offset) = layout;
    let (view, charge) = crate::inplace::map_native_section(section, offset, bytes)
        .map_err(|why| (5, why))?;
    // SAFETY: successful, exclusively owned MapViewOfFile above.
    let mut mapping = unsafe { owner::View::from_raw(view) }.with_section_charge(charge);
    let mapping_lifetime = mapping.track_lifetime();
    if !committed(view, bytes as usize) {
        return Err((4, "pages of the stretch are not committed".to_owned()));
    }
    match crate::inplace::open(device, crate::inplace::From::Part(view, bytes as usize)) {
        Ok(heap) => {
            const KEY: GUID = GUID::from_u128(0x47ee2a14_8ce2_4c50_aed8_c971b5368459);
            let notice = mapping.into_notice();
            // SAFETY: private data keeps its own IUnknown reference. A
            // buffer in this heap retains the heap via inplace::place_owned.
            if let Err(e) = unsafe { heap.SetPrivateDataInterface(&KEY, &notice) } {
                // Never publish a heap without ownership of its view.
                drop(heap);
                drop(notice);
                return Err((5, format!("cannot retain native heap mapping: {e}")));
            }
            // Record the actual imported extent, not the logical Shadow
            // slice, before any resource can retain or expose this heap.
            // The weak token survives cache removal and queued unmap.
            {
                let mut owners = SECTION_LIFETIMES.lock()
                    .map_err(|_| (3, "section lifetime registry unavailable".to_owned()))?;
                owners.publish(section, offset, bytes, mapping_lifetime, canonical)
                    .ok_or_else(|| (3, "section mapping lifetime admission refused".to_owned()))?;
            }
            tracing::info!(
                start = format_args!("{first:#x}"),
                bytes,
                section = format_args!("{:#x}", section.handle),
                offset = format_args!("{offset:#x}"),
                view = format_args!("{view:#x}"),
                "renderer port 1: a stretch of the title's graphics memory opened as a host heap through a view of ours"
            );
            Ok(Region { start: first, end: first + bytes, section, offset, heap,
                canonical: None })
        }
        Err(e) => Err((5, format!("refused by the host: {e}"))),
    }
}

/// Retain an already-owned mapping after an unsuccessful unmap. The
/// original section commitment remains charged through the retry.
/// # Safety
/// The caller transfers an exclusively owned view at its original base;
/// no other owner may retry the unmap.
pub unsafe fn retire_section_view(address: usize, charge: Option<std::sync::Arc<dyn Send + Sync>>) {
    // SAFETY: the caller transfers an exclusive mapping whose unmap failed.
    drop(unsafe { owner::View::from_raw(address) }.with_section_charge(charge));
}

pub(crate) fn collect_retired_views() {
    owner::collect();
}

/// A new title buffer backed by one owned section rather than an arbitrary
/// driver Map pointer. Keep its CPU address within the guest's normal
/// 40-bit graphics address space. The heap's private-data owner keeps the
/// exact mapping (and budget) alive even through descriptor-only references.
pub(crate) fn allocate_owned_title_buffer(
    device: &ID3D12Device,
    size: u64,
    admit: impl FnOnce(u64) -> bool,
) -> Option<(ID3D12Resource, *mut u8, std::sync::Weak<()>)> {
    if size == 0 || crate::residency::pressured() || crate::residency::critical_commit() {
        return None;
    }
    owner::collect();
    let bytes = size.checked_next_multiple_of(K64)?;
    let (address, mut mapping) = owned_title_view(bytes)?;
    if !admit(address as u64) { return None; }
    let lifetime = mapping.track_lifetime();
    let heap = crate::inplace::open(device, crate::inplace::From::Part(address, bytes as usize)).ok()?;
    const KEY: GUID = GUID::from_u128(0x47ee2a14_8ce2_4c50_aed8_c971b5368459);
    let notice = mapping.into_notice();
    // SAFETY: private data takes its own reference; on failure the heap
    // drops before the local notice and no pointer escapes to the title.
    if unsafe { heap.SetPrivateDataInterface(&KEY, &notice) }.is_err() {
        drop(heap);
        drop(notice);
        return None;
    }
    let buffer = crate::inplace::place_owned(device, &heap, 0, bytes).ok()?;
    crate::host::mapped(device).ok()?;
    Some((buffer, address as *mut u8, lifetime))
}

fn owned_title_view(bytes: u64) -> Option<(usize, owner::View)> {
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_COMMITMENT_LIMIT, GetLastError, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if bytes == 0 || !bytes.is_multiple_of(K64) { return None; }
    let budget = owner::TitleBudget::reserve(bytes)?;
    // This section is genuinely new committed backing, unlike a second
    // view of an existing title section. Check the real OS reserve at
    // the allocation boundary, not the stale frame or logical heap sum.
    let growth = crate::residency::begin_upload_growth(bytes, crate::residency::UploadGrowth::ReserveProtected)?;
    // SAFETY: a new pagefile-backed, committed section of checked size.
    let section = unsafe { mem::CreateFileMappingW(
        INVALID_HANDLE_VALUE, std::ptr::null(),
        mem::PAGE_READWRITE | mem::SEC_COMMIT,
        (bytes >> 32) as u32, bytes as u32, std::ptr::null(),
    ) };
    if section.is_null() {
        if unsafe { GetLastError() } == ERROR_COMMITMENT_LIMIT {
            crate::residency::note_host_commit_limit();
        }
        return None;
    }
    drop(growth);
    let mut requirements = mem::MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: LOW as *mut _,
        HighestEndingAddress: ((1u64 << 40) - 1) as *mut _,
        // MapViewOfFile3 accepts zero (the system's normal allocation
        // granularity). An explicit 64 KiB alignment is rejected on Windows.
        Alignment: 0,
    };
    let mut parameter = mem::MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = mem::MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: the address constraints and section are live for this call.
    let view = unsafe { mem::MapViewOfFile3(
        section, GetCurrentProcess(), std::ptr::null_mut(), 0, bytes as usize,
        0, mem::PAGE_READWRITE, &mut parameter, 1,
    ) };
    // This mapping itself owns the pages; a second handle is unnecessary.
    unsafe { CloseHandle(section) };
    let address = view.Value as usize;
    if address == 0 {
        crate::residency::note_host_commit_changed();
        return None;
    }
    let mapping = unsafe { owner::View::from_raw(address) }.with_budget(budget);
    if (address as u64) < LOW || !address.is_multiple_of(K64 as usize)
        || (address as u64).checked_add(bytes)? > 1u64 << 40
    { return None; }
    Some((address, mapping))
}

#[cfg(test)]
pub(crate) fn native_title_cpu_fixture() -> (usize, windows::core::IUnknown, std::sync::Weak<()>) {
    let (at, mut view) = owned_title_view(K64).expect("constrained CPU section");
    let lifetime = view.track_lifetime();
    (at, view.into_notice(), lifetime)
}

#[cfg(test)]
pub(crate) fn native_title_cpu_fixture_at(at: usize) -> (windows::core::IUnknown, std::sync::Weak<()>) {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    assert!(at >= LOW as usize && at.is_multiple_of(K64 as usize));
    let budget = owner::TitleBudget::reserve(K64).expect("fixture budget");
    let section = unsafe { mem::CreateFileMappingW(
        INVALID_HANDLE_VALUE, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT,
        0, K64 as u32, std::ptr::null(),
    ) };
    assert!(!section.is_null());
    // Map a different section at the precise retired virtual address.
    let mapping = unsafe { mem::MapViewOfFile3(
        section, GetCurrentProcess(), at as *mut _, 0, K64 as usize,
        0, mem::PAGE_READWRITE, std::ptr::null_mut(), 0,
    ) };
    unsafe { CloseHandle(section) };
    assert_eq!(mapping.Value as usize, at, "fixture must reproduce actual VA reuse");
    let mut view = unsafe { owner::View::from_raw(at) }.with_budget(budget);
    let lifetime = view.track_lifetime();
    (view.into_notice(), lifetime)
}

#[cfg(test)]
pub(crate) fn native_title_cpu_collect() {
    owner::collect();
}

#[cfg(test)]
#[test]
fn native_title_section_obeys_guest_bounds_and_last_reference() {
    assert!(owned_title_view(0).is_none());
    assert!(owned_title_view(K64 - 1).is_none());
    let (at, mut view) = owned_title_view(K64).expect("constrained CPU section");
    let lifetime = view.track_lifetime();
    assert!((at as u64) >= LOW && (at as u64) + K64 <= 1u64 << 40);
    assert_eq!(at % K64 as usize, 0);
    let notice = view.into_notice();
    let descriptor = notice.clone();
    drop(notice);
    owner::collect();
    assert_ne!(lifetime.strong_count(), 0);
    // CPU-only: the retained notice stands in for the COM owner.
    unsafe {
        (at as *mut u8).write(0x23);
        ((at + K64 as usize - 1) as *mut u8).write(0xA7);
        assert_eq!((at as *const u8).read(), 0x23);
        assert_eq!(((at + K64 as usize - 1) as *const u8).read(), 0xA7);
    }
    assert!(committed(at, K64 as usize));
    drop(descriptor);
    // Last COM release only queues the unmap, it does not free the range.
    assert_ne!(lifetime.strong_count(), 0);
    owner::collect();
    assert_eq!(lifetime.strong_count(), 0);
    assert!(!committed(at, K64 as usize));
}

/// Whether every page of `[at, at + len)` is committed.
fn committed(at: usize, len: usize) -> bool {
    let Some(end) = at.checked_add(len) else { return false; };
    let mut here = at;
    while here < end {
        // SAFETY: plain data filled in by the query.
        let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { mem::VirtualQuery(here as *const _, &mut info, size_of_val(&info)) } == 0 || info.State != mem::MEM_COMMIT {
            return false;
        }
        let Some(next) = (info.BaseAddress as usize).checked_add(info.RegionSize) else { return false; };
        if next <= here { return false; }
        here = next;
    }
    true
}

fn bounds(regions: &[Region]) {
    let lo = regions.iter().map(|r| r.start).min().unwrap_or(0);
    let hi = regions.iter().map(|r| r.end).max().unwrap_or(0);
    BOUNDS[0].store(lo, Ordering::Relaxed);
    BOUNDS[1].store(hi, Ordering::Relaxed);
}

/// The title maps other pages at `[at, at + len)`: the regions over it are
/// forgotten (what is placed in them is let go by the caller).
pub(crate) fn forget(at: usize, len: usize) {
    let (at, end) = (at as u64, (at as u64).saturating_add(len as u64));
    if at >= end { return; }
    // Even a remap of the exact same physical bytes ends this original
    // publication. A later registration must receive a different stamp.
    retire_ring_where(|section|section.overlaps(at as usize,end as usize));
    // The canonical resource owns the actual physical section, not the
    // virtual mapping that first found it. A changed VA invalidates the
    // corresponding Shadows, but cannot create a second resource over
    // pages retained by descriptors/recordings. Section closure removes it.
    forget_where(|r| r.canonical.is_none() && at < r.end && r.start < end);
}

/// A physical section's numeric handle is about to be closed. Its cached
/// regions cannot be reused if that handle value is handed out again.
pub(crate) fn forget_section(section: usize) {
    retire_ring_where(|ring|ring.handle()==section);
    forget_where(|r| r.section.handle == section);
}

fn forget_where(mut gone: impl FnMut(&Region) -> bool) {
    // No production regions can exist with the original switch off.
    // The direct placement helper is also used by the existing probe.
    if !on() && BOUNDS[1].load(Ordering::Relaxed) == 0 { return; }
    let mut regions = REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    let before = regions.len();
    regions.retain(|r| !gone(r));
    STATS[7].fetch_add((before - regions.len()) as u64, Ordering::Relaxed);
    bounds(&regions);
    drop(regions);
    owner::collect();
}

/// Whether `[at, at + len)` touches ported memory (a quick look).
fn touches(at: usize, len: usize) -> bool {
    let hi = BOUNDS[1].load(Ordering::Relaxed);
    hi != 0 && (at as u64) < hi && (at as u64).saturating_add(len as u64) > BOUNDS[0].load(Ordering::Relaxed)
}

/// A fill of upload memory read `len` bytes at `src` on the CPU.
pub(crate) fn filled(src: usize, len: usize) {
    if touches(src, len) {
        STATS[9].fetch_add(1, Ordering::Relaxed);
        STATS[10].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// A title buffer copy was done on the CPU.
pub(crate) fn copied(dst: usize, src: usize, len: usize) {
    if touches(dst, len) || touches(src, len) {
        STATS[11].fetch_add(1, Ordering::Relaxed);
        STATS[12].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// For the frame-rate line: what is in place, and what of ours read or
/// wrote it on the CPU per frame.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    owner::collect();
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let per: Vec<f64> = STATS[9..].iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "renderer port 1 (VICTORY_PORT_CONSTANTS=1): {} regions of the title's graphics memory in place ({} MB), {} title buffers and windows placed in them \
         (no host copy, nothing sent up or fetched back for them); per frame on the CPU: {:.0} fills read out of them ({:.1} KB), {:.1} buffer copies \
         touching them ({:.1} KB); since the start refused: {} not one stretch of a section, {} not committed, {} by the host, {} no buffer; {} regions \
         forgotten (other pages mapped there)",
        s[0],
        s[1] >> 20,
        s[2],
        per[0],
        per[1] / 1024.0,
        per[2],
        per[3] / 1024.0,
        s[3],
        s[4],
        s[5],
        s[6],
        s[7],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_b187_five_real_views_preserve_backing_and_refuse_stale_import() {
        const CHILD:&str="VICTORY_TEST_B187_RING_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","port::tests::cpu_b187_five_real_views_preserve_backing_and_refuse_stale_import","--nocapture"])
                .env(CHILD,"1").env("VICTORY_PORT_CONSTANTS","1")
                .env("VICTORY_PORT_SECTION_ORDER","1").output().unwrap();
            assert!(output.status.success(),"{}\n{}",String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
            return;
        }
        real_ring_fixture(false,false,false,false,false,false);
    }

    #[test]
    fn cpu_b188_same_section_republication_refuses_old_recorded_owner() {
        const CHILD:&str="VICTORY_TEST_B188_RING_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","port::tests::cpu_b188_same_section_republication_refuses_old_recorded_owner","--nocapture"])
                .env(CHILD,"1").env("VICTORY_PORT_CONSTANTS","1")
                .env("VICTORY_PORT_SECTION_ORDER","1").env("VICTORY_RING_SHARED_BACKING","1")
                .output().unwrap();
            assert!(output.status.success(),"{}\n{}",String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
            return;
        }
        real_ring_fixture(true,false,false,false,false,false);
    }

    #[test]
    fn cpu_b189_raw_ring_fill_preserves_exact_recorded_source() {
        const CHILD:&str="VICTORY_TEST_B189_RING_FILL_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","port::tests::cpu_b189_raw_ring_fill_preserves_exact_recorded_source","--nocapture"])
                .env(CHILD,"1").env("VICTORY_PORT_CONSTANTS","1")
                .env("VICTORY_PORT_SECTION_ORDER","1").env("VICTORY_RING_SHARED_BACKING","1")
                .output().unwrap();
            assert!(output.status.success(),"{}\n{}",String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
            return;
        }
        real_ring_fixture(false,true,false,false,false,false);
    }

    #[test]
    fn cpu_b190_raw_ring_copy_checks_both_endpoints_before_writing() {
        const CHILD:&str="VICTORY_TEST_B190_RING_COPY_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","port::tests::cpu_b190_raw_ring_copy_checks_both_endpoints_before_writing","--nocapture"])
                .env(CHILD,"1").env("VICTORY_PORT_CONSTANTS","1")
                .env("VICTORY_PORT_SECTION_ORDER","1").env("VICTORY_RING_SHARED_BACKING","1")
                .output().unwrap();
            assert!(output.status.success(),"{}\n{}",String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
            return;
        }
        real_ring_fixture(false,false,true,false,false,false);
    }

    #[test]
    fn cpu_b191_ring_host_transform_uses_exact_snapshot() {
        const CHILD:&str="VICTORY_TEST_B191_RING_HOST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","port::tests::cpu_b191_ring_host_transform_uses_exact_snapshot","--nocapture"])
                .env(CHILD,"1").env("VICTORY_PORT_CONSTANTS","1")
                .env("VICTORY_PORT_SECTION_ORDER","1").env("VICTORY_RING_SHARED_BACKING","1")
                .output().unwrap();
            assert!(output.status.success(),"{}\n{}",String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
            return;
        }
        real_ring_fixture(false,false,false,true,false,false);
    }

    #[test]
    fn cpu_b192_ring_placed_mirror_and_movie_plane_use_exact_bytes() {
        const CHILD:&str="VICTORY_TEST_B192_RING_PLACED_PLANE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","port::tests::cpu_b192_ring_placed_mirror_and_movie_plane_use_exact_bytes","--nocapture"])
                .env(CHILD,"1").env("VICTORY_PORT_CONSTANTS","1")
                .env("VICTORY_PORT_SECTION_ORDER","1").env("VICTORY_RING_SHARED_BACKING","1")
                .output().unwrap();
            assert!(output.status.success(),"{}\n{}",String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
            return;
        }
        real_ring_fixture(false,false,false,false,true,false);
    }

    #[test]
    fn cpu_b193_general_texture_capture_uses_recorded_ring_alias() {
        const CHILD:&str="VICTORY_TEST_B193_RING_TEXTURE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","port::tests::cpu_b193_general_texture_capture_uses_recorded_ring_alias","--nocapture"])
                .env(CHILD,"1").env("VICTORY_PORT_CONSTANTS","1")
                .env("VICTORY_PORT_SECTION_ORDER","1").env("VICTORY_RING_SHARED_BACKING","1")
                .output().unwrap();
            assert!(output.status.success(),"{}\n{}",String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
            return;
        }
        real_ring_fixture(false,false,false,false,false,true);
    }

    fn real_ring_fixture(occurrences:bool,raw_fills:bool,raw_copies:bool,raw_hosts:bool,placed_plane:bool,texture:bool) {
        use windows_sys::Win32::Foundation::{CloseHandle,INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        use crate::inplace::{title_memory_section,title_memory_section_gone,title_memory_view,
            views_gone,capture_ring_section,ring_section_live};
        let k=K64 as usize;
        let mut requirements=mem::MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress:0x10000 as *mut _,
            HighestEndingAddress:(LOW-1) as *mut _,
            Alignment:0,
        };
        let mut parameter=mem::MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield=mem::MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer=(&raw mut requirements).cast();
        let process=unsafe {GetCurrentProcess()};
        let start=unsafe {mem::VirtualAlloc2(process,std::ptr::null(),5*k,
            mem::MEM_RESERVE|mem::MEM_RESERVE_PLACEHOLDER,mem::PAGE_NOACCESS,&mut parameter,1)} as usize;
        assert!(start!=0 && start+5*k<=LOW as usize);
        let handle=unsafe {mem::CreateFileMappingW(INVALID_HANDLE_VALUE,std::ptr::null(),
            mem::PAGE_READWRITE|mem::SEC_COMMIT,0,(5*k) as u32,std::ptr::null())};
        assert!(!handle.is_null());
        title_memory_section(handle as usize,(5*k) as u64,true);
        for i in 0..5 {
            let at=start+i*k;
            if i<4 {
                assert_ne!(unsafe {mem::VirtualFree(at as *mut _,k,
                    mem::MEM_RELEASE|mem::MEM_PRESERVE_PLACEHOLDER)},0);
            }
            let view=unsafe {mem::MapViewOfFile3(handle,process,at as *const _,
                (i*k) as u64,k,mem::MEM_REPLACE_PLACEHOLDER,mem::PAGE_READWRITE,
                std::ptr::null_mut(),0)};
            assert_eq!(view.Value as usize,at);
            title_memory_view(at,k,handle as usize,(i*k) as u64);
        }
        let ring=start+2*k;
        let capture=||capture_ring_section(start,ring,start+3*k,start+4*k);
        let section=capture().expect("actual five low mapped views");
        assert_eq!(section.end(),start+5*k);
        assert!(ring_section_live(section));
        let resource=crate::resource::test_address_buffer(ring,(3*k) as u64);
        let short=crate::resource::test_address_buffer(ring,(2*k) as u64);
        assert!(unsafe {section.buffer_matches(resource as usize,ring)});
        assert!(!unsafe {section.buffer_matches(short as usize,ring)});
        assert!(!unsafe {section.buffer_matches(resource as usize,ring+32)});
        assert_eq!(crate::resource::resource_release(resource),0);
        assert_eq!(crate::resource::resource_release(short),0);
        let (_,_,identity,_)=native_section_backing(ring,k).unwrap();
        let admit=|at,end,identity|{
            let _mapping=crate::watch::title_memory_reading_now().unwrap();
            ring_import_admitted(at,end,start,5*k,identity,0)
        };
        let startup=raw_fills.then(||RingFillSource::record(ring,16).unwrap());
        let startup_copy=raw_copies.then(||RingFillSource::record_copy(ring+16,ring,16).unwrap());
        let startup_host=raw_hosts.then(||RingFillSource::record(ring,12).unwrap());
        assert!(register_ring_section(section));
        assert!(admit(ring,ring+k,identity));
        // A same-section alias may reuse the real canonical allocation.
        assert!(admit(start+5*k,start+6*k,identity));
        if texture {
            use victory_formats::texture::{Desc,Dimension,Layout,Swizzle};
            let layout=Layout::new(&Desc {dimension:Dimension::Tex2d,width:16,height:4,depth:1,
                mips:1,element_bytes:4,block:1,samples:1,swizzle:Swizzle::SW_4KB_S}).unwrap();
            let len=layout.size as usize;
            assert!(len<=k);
            let alias=unsafe {mem::MapViewOfFile(handle,mem::FILE_MAP_WRITE,0,(2*k) as u32,k)};
            let at=alias.Value as usize;
            assert_ne!(at,0);
            title_memory_view(at,k,handle as usize,(2*k) as u64);
            let source=RingFillSource::record(at,len).unwrap();
            let mut tiled=vec![0u8;len];
            let linear:Vec<u8>=(0..256).map(|i|i as u8).collect();
            layout.tile(&mut tiled,0,0,&linear,64,256).unwrap();
            unsafe {std::ptr::copy_nonoverlapping(tiled.as_ptr(),ring as *mut u8,len)};
            let mut out=vec![0u8;1024];
            let hash=crate::texture::test_ring_texture_capture(&layout,source,&mut out,256).unwrap();
            for row in 0..4 {assert_eq!(&out[row*256..row*256+64],&linear[row*64..row*64+64]);}
            unsafe {(ring as *mut u8).write_bytes(0,len)};
            let changed=crate::texture::test_ring_texture_capture(&layout,source,&mut out,256).unwrap();
            assert_ne!(hash,changed);
            for row in 0..4 {assert!(out[row*256..row*256+64].iter().all(|&b|b==0));}
            retire_ring_section();
            assert!(register_ring_section(section));
            out.fill(0x7e);
            assert!(crate::texture::test_ring_texture_capture(&layout,source,&mut out,256).is_none());
            assert!(out.iter().all(|&b|b==0x7e));
            let fresh=RingFillSource::record(at,len).unwrap();
            let mut old=0;
            assert_ne!(unsafe {mem::VirtualProtect(at as *const _,k,mem::PAGE_NOACCESS,&mut old)},0);
            assert!(crate::texture::test_ring_texture_capture(&layout,fresh,&mut out,256).is_none());
            assert!(out.iter().all(|&b|b==0x7e));
            assert_ne!(unsafe {mem::VirtualProtect(at as *const _,k,old,&mut old)},0);
            assert_ne!(unsafe {mem::UnmapViewOfFile(alias)},0);
            assert!(crate::texture::test_ring_texture_capture(&layout,fresh,&mut out,256).is_none());
            views_gone(at,k);
        }
        if placed_plane {
            use victory_formats::texture::{Desc,Dimension,Layout,Swizzle};
            let alias=unsafe {mem::MapViewOfFile(handle,mem::FILE_MAP_WRITE,0,(2*k) as u32,k)};
            let at=alias.Value as usize;
            assert_ne!(at,0);
            title_memory_view(at,k,handle as usize,(2*k) as u64);
            // Overlap across more than one 4 KiB verification chunk.
            let size=8193;
            let input:Vec<u8>=(0..size).map(|i|(i%251) as u8).collect();
            unsafe {std::ptr::copy_nonoverlapping(input.as_ptr(),ring as *mut u8,size)};
            let (to,from)=RingFillSource::record_copy(at+8,ring,size).unwrap();
            let snapshot=RingFillSource::copy_title_mirror(to,from).unwrap();
            assert_eq!(snapshot,input);
            assert_eq!(unsafe {std::slice::from_raw_parts((ring+8) as *const u8,size)},input);
            let layout=Layout::new(&Desc {dimension:Dimension::Tex2d,width:16,height:4,depth:1,
                mips:1,element_bytes:1,block:1,samples:1,swizzle:Swizzle::LINEAR}).unwrap();
            let len=layout.size as usize;
            assert!(len<=k);
            let native_pitch=layout.mips[0].pitch as usize;
            let bytes=native_pitch*4;
            let linear:Vec<u8>=(0..64).map(|i|i as u8+1).collect();
            let mut tiled=vec![0u8;len];
            layout.tile(&mut tiled,0,0,&linear,16,64).unwrap();
            unsafe {std::ptr::copy_nonoverlapping(tiled.as_ptr(),ring as *mut u8,len)};
            let plane=RingFillSource::record(at,len).unwrap();
            assert!(bytes<=len);
            let mut direct=vec![0u8;bytes];
            assert!(crate::texture::fill_plane_checked(&layout,len,&mut direct,native_pitch,plane));
            assert_eq!(direct,tiled[..bytes]);
            let pitch=native_pitch+256;
            let mut detiled=vec![0u8;pitch*4];
            assert!(crate::texture::fill_plane_checked(&layout,len,&mut detiled,pitch,plane));
            for row in 0..4 {assert_eq!(&detiled[row*pitch..row*pitch+16],&linear[row*16..row*16+16]);}
            retire_ring_section();
            assert!(register_ring_section(section));
            let before=unsafe {std::slice::from_raw_parts(ring as *const u8,size+8).to_vec()};
            assert!(RingFillSource::copy_title_mirror(to,from).is_none());
            assert_eq!(unsafe {std::slice::from_raw_parts(ring as *const u8,size+8)},before);
            direct.fill(0x9f);
            assert!(!crate::texture::fill_plane_checked(&layout,len,&mut direct,native_pitch,plane));
            assert!(direct.iter().all(|&b|b==0x9f));
            let fresh=RingFillSource::record(at,len).unwrap();
            assert_ne!(unsafe {mem::UnmapViewOfFile(alias)},0);
            assert!(!crate::texture::fill_plane_checked(&layout,len,&mut detiled,pitch,fresh));
            views_gone(at,k);
        }
        if let Some(startup_host)=startup_host {
            let alias=unsafe {mem::MapViewOfFile(handle,mem::FILE_MAP_WRITE,0,(2*k) as u32,k)};
            let at=alias.Value as usize;
            assert_ne!(at,0);
            title_memory_view(at,k,handle as usize,(2*k) as u64);
            let unexpected=|_:&[u8]|panic!("unproved source must not reach the transform");
            assert_eq!(startup_host.with_host_bytes(unexpected),None);
            let source=RingFillSource::record(at,12).unwrap();
            let vertices:[u8;12]=[1f32,2f32,5f32].into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>().try_into().unwrap();
            unsafe {std::ptr::copy_nonoverlapping(vertices.as_ptr(),ring as *mut u8,vertices.len())};
            let mut out=[0u8;24];
            assert_eq!(source.with_host_bytes(|bytes|{
                assert_eq!(bytes,vertices);
                crate::primitive::expand_rects(bytes,&mut out,4,&[(0,41)]);
            }),Some(()));
            assert_eq!(out.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect::<Vec<_>>(),[1.,2.,5.,1.,5.,4.]);
            // A transform must not hold the mapping/publication leaves.
            // Even a transient republication before it returns refuses
            // the prepared upload, though the source bytes were private.
            assert_eq!(source.with_host_bytes(|bytes|{
                retire_ring_section();
                assert!(register_ring_section(section));
                unsafe {(ring as *mut u8).write_bytes(0x79,12)};
                assert_eq!(bytes,vertices);
            }),None);
            assert_eq!(source.with_host_bytes(unexpected),None);
            let fresh=RingFillSource::record(at,12).unwrap();
            assert_eq!(fresh.with_host_bytes(|bytes|assert_eq!(bytes,[0x79;12])),Some(()));
            // Actual mapped source becomes unreadable without changing
            // geometry; the exact kernel read must refuse, not zero-fill.
            let mut old=0;
            assert_ne!(unsafe {mem::VirtualProtect(at as *const _,k,mem::PAGE_NOACCESS,&mut old)},0);
            assert_eq!(fresh.with_host_bytes(unexpected),None);
            assert_ne!(unsafe {mem::VirtualProtect(at as *const _,k,old,&mut old)},0);
            assert_ne!(unsafe {mem::UnmapViewOfFile(alias)},0);
            assert_eq!(fresh.with_host_bytes(unexpected),None);
            views_gone(at,k);
        }
        if let Some((startup_to,startup_from))=startup_copy {
            let alias=unsafe {mem::MapViewOfFile(handle,mem::FILE_MAP_WRITE,0,(2*k) as u32,k)};
            let at=alias.Value as usize;
            assert_ne!(at,0);
            title_memory_view(at,k,handle as usize,(2*k) as u64);
            let original:[u8;32]=std::array::from_fn(|i|i as u8);
            let set=||unsafe {std::ptr::copy_nonoverlapping(original.as_ptr(),ring as *mut u8,original.len())};
            let contents=||unsafe {std::slice::from_raw_parts(ring as *const u8,32).to_vec()};
            set();
            assert_eq!(RingFillSource::copy_title_checked(startup_to,startup_from),None);
            assert_eq!(contents(),original);
            // Different VAs, overlapping physical bytes. The entire
            // original source must be read before writing any destination.
            let (to,from)=RingFillSource::record_copy(at+8,ring,16).unwrap();
            assert_eq!(RingFillSource::copy_title_checked(to,from),Some(()));
            let mut expected=original;
            expected.copy_within(0..16,8);
            assert_eq!(contents(),expected);
            let mut ordinary=[0x9au8;16];
            let (ring_to,ordinary_from)=RingFillSource::record_copy(at+16,ordinary.as_ptr() as usize,16).unwrap();
            let (ordinary_to,ring_from)=RingFillSource::record_copy(ordinary.as_mut_ptr() as usize,ring,16).unwrap();
            assert_eq!(RingFillSource::copy_title_checked(ring_to,ordinary_from),Some(()));
            assert_eq!(&contents()[16..],&ordinary);
            set();
            assert_eq!(RingFillSource::copy_title_checked(ordinary_to,ring_from),Some(()));
            assert_eq!(ordinary,original[..16]);
            // The writer preparation happens outside the leaf locks. A
            // transient reset there must not permit even the first byte.
            assert_eq!(RingFillSource::copy_title_prepared(ring_to,ordinary_from,|dst,len|{
                let writer=crate::watch::kernel_writing(dst,len);
                retire_ring_section();
                assert!(register_ring_section(section));
                writer
            }),None);
            assert_eq!(contents(),original);
            assert_eq!(RingFillSource::copy_title_checked(ring_to,ordinary_from),None);
            ordinary.fill(0x65);
            assert_eq!(RingFillSource::copy_title_checked(ordinary_to,ring_from),None);
            assert_eq!(ordinary,[0x65;16]);
            // A source with no readable pages cannot mutate the valid
            // recorded destination. No sparse zero fallback is allowed.
            let absent=unsafe {mem::VirtualAlloc(std::ptr::null(),k,mem::MEM_RESERVE,mem::PAGE_NOACCESS)};
            assert!(!absent.is_null());
            let (to,from)=RingFillSource::record_copy(ring+16,absent as usize,16).unwrap();
            assert_eq!(RingFillSource::copy_title_checked(to,from),None);
            assert_eq!(contents(),original);
            assert_ne!(unsafe {mem::VirtualFree(absent,0,mem::MEM_RELEASE)},0);
            let (to,from)=RingFillSource::record_copy(at+16,ring,16).unwrap();
            let physical=to.receipt.unwrap().1;
            assert!(to.conflicts(&[physical]));
            assert!(!from.conflicts(&[physical]));
            assert_ne!(unsafe {mem::UnmapViewOfFile(alias)},0);
            assert_eq!(RingFillSource::copy_title_checked(to,from),None);
            assert_eq!(contents(),original);
            views_gone(at,k);
            assert!(!crate::inplace::section_cpu_conflict(&[physical],at+16,16));
            assert!(to.conflicts(&[physical]),"the retained dependency survives disappearance of its alias");
        }
        if let Some(startup)=startup {
            // A real CPU alias, not just a matching numerical address.
            let alias=unsafe {mem::MapViewOfFile(handle,mem::FILE_MAP_WRITE,0,(2*k) as u32,k)};
            let at=alias.Value as usize;
            assert_ne!(at,0);
            title_memory_view(at,k,handle as usize,(2*k) as u64);
            let mut dst=[0u8;16];
            let must_not_fallback=||panic!("ring source must not fall back to a raw read");
            assert_eq!(startup.copy_checked(dst.as_mut_ptr(),must_not_fallback),None);
            let primary=RingFillSource::record(ring,16).unwrap();
            let aliased=RingFillSource::record(at,16).unwrap();
            assert_eq!(primary.receipt,aliased.receipt);
            assert!(primary.receipt.is_some());
            assert!(RingFillSource::record(start+k-8,16).is_some(),"contiguous physical views may cross a boundary");
            assert!(RingFillSource::record(usize::MAX-3,8).is_none());
            unsafe {(ring as *mut u8).write_bytes(0x39,16)};
            assert_eq!(aliased.copy_checked(dst.as_mut_ptr(),must_not_fallback),Some(true));
            assert_eq!(dst,[0x39;16]);
            let ordinary=RingFillSource::record(dst.as_ptr() as usize,dst.len()).unwrap();
            assert!(ordinary.receipt.is_none());
            assert_eq!(ordinary.copy_checked(dst.as_mut_ptr(),||{}),Some(false));
            assert_eq!(ordinary.copy_checked(dst.as_mut_ptr(),||{
                retire_ring_section();
                assert!(register_ring_section(section));
            }),None,"even a transient republish during the unlocked ordinary fill is detected");
            retire_ring_section();
            assert_eq!(aliased.copy_checked(dst.as_mut_ptr(),must_not_fallback),None);
            assert!(register_ring_section(section));
            assert_eq!(primary.copy_checked(dst.as_mut_ptr(),must_not_fallback),None);
            assert_eq!(aliased.copy_checked(dst.as_mut_ptr(),must_not_fallback),None);
            assert_eq!(startup.copy_checked(dst.as_mut_ptr(),must_not_fallback),None);
            let fresh=RingFillSource::record(at,16).unwrap();
            assert_ne!(fresh.receipt,aliased.receipt);
            unsafe {(ring as *mut u8).write_bytes(0x78,16)};
            assert_eq!(fresh.copy_checked(dst.as_mut_ptr(),must_not_fallback),Some(true));
            assert_eq!(dst,[0x78;16]);
            // Even stale registry metadata cannot make an unmapped alias
            // eligible for another CPU read or the final native check.
            assert_ne!(unsafe {mem::UnmapViewOfFile(alias)},0);
            assert_eq!(fresh.copy_checked(dst.as_mut_ptr(),must_not_fallback),None);
            let mapping=crate::watch::title_memory_reading_now().unwrap();
            assert!(!fresh.current());
            drop(mapping);
            views_gone(at,k);
        }
        if occurrences {
            // Retain a real independent mapping with the same IUnknown
            // notice mechanism used by the canonical host heap. No D3D
            // resource or queue is fabricated or executed by this test.
            let (secondary,charge)=crate::inplace::map_native_section(identity,0,(5*k) as u64).unwrap();
            let mut view=unsafe {owner::View::from_raw(secondary)}.with_section_charge(charge);
            let lifetime=view.track_lifetime();
            let notice=view.into_notice();
            let recorded=notice.clone();
            let owner=notice.as_raw() as usize;
            let bytes=crate::inplace::SectionBytes::with_identity(identity,(2*k) as u64,k as u64).unwrap();
            let receipt=||{
                let _mapping=crate::watch::title_memory_reading_now().unwrap();
                ring_import_receipt(ring,ring+k,start,5*k,identity,0).flatten()
            };
            let old=receipt().unwrap();
            let registration=(*RING_REGISTRATION.lock().unwrap()).unwrap();
            assert!(next_ring_registration(Some(RingRegistration {live:false,
                occurrence:RingOccurrence(u64::MAX),..registration}),section).is_none());
            assert!(register_ring_section(section));
            assert_eq!(receipt(),Some(old),"idempotent live publication");
            assert_eq!(register_ring_section_occurrence(section),Some(old));
            assert_eq!(with_ring_section_occurrence(section,old,|| {
                assert!(RING_ISSUE.try_write().is_err());
                // Registration publication also needs the issue writer.
                17
            }),Some(17));
            assert!(ring_shadow_current(ring as u64,k as u64,bytes,Some(old)));
            assert!(ring_shadow_current((start+5*k) as u64,k as u64,bytes,Some(old)));
            assert!(!ring_shadow_current(ring as u64,k as u64,bytes,None),"startup shadow cannot be restamped");
            assert!(ring_shadow_current((start+5*k) as u64,k as u64,
                crate::inplace::SectionBytes::new(0x918,0,k as u64).unwrap(),None));
            assert!(canonical_recording_matches(Some(bytes),owner,Some(old),bytes,owner,Some(old)));
            // The native-issue reader excludes a real concurrent
            // retirement writer until the CPU issue interval ends.
            let issue=ring_issue_guard().unwrap().unwrap();
            let (tx,rx)=std::sync::mpsc::sync_channel(0);
            let worker=std::thread::spawn(move ||{
                assert!(RING_ISSUE.try_write().is_err());
                tx.send(()).unwrap();
                retire_ring_section();
            });
            rx.recv().unwrap();
            assert!(registered_ring_section_live(section));
            assert_eq!(receipt(),Some(old));
            drop(issue);
            worker.join().unwrap();
            assert!(!registered_ring_section_live(section));
            assert!(receipt().is_none());
            assert!(!ring_shadow_current(ring as u64,k as u64,bytes,Some(old)));
            assert!(register_ring_section(section));
            let fresh=receipt().unwrap();
            assert_ne!(fresh,old);
            assert_eq!(with_ring_section_occurrence(section,old,||panic!("stale commit")),None::<()>);
            assert_eq!(with_ring_section_occurrence(section,fresh,||42),Some(42));
            {
                let _writer=RING_ISSUE.write().unwrap();
                assert_eq!(with_ring_section_occurrence(section,fresh,||panic!("busy commit")),None::<()>);
            }
            {
                let _mapping=crate::watch::title_memory_remapping();
                assert_eq!(with_ring_section_occurrence(section,fresh,||panic!("mapping commit")),None::<()>);
            }
            assert!(!canonical_recording_matches(Some(bytes),owner,Some(fresh),bytes,owner,Some(old)));
            assert!(!canonical_recording_matches(Some(bytes),owner,Some(fresh),bytes,owner,None));
            assert!(canonical_recording_matches(Some(bytes),owner,Some(fresh),bytes,owner,Some(fresh)));
            assert!(bytes.overlaps(bytes),"physical exclusion is independent of occurrence");
            assert!(!ring_shadow_current(ring as u64,k as u64,bytes,Some(old)));
            assert!(ring_shadow_current(ring as u64,k as u64,bytes,Some(fresh)));
            // The real remapping path calls forget even if the exact
            // same five physical views will subsequently be restored.
            forget(ring,k);
            assert!(ring_section_live(section));
            assert!(!registered_ring_section_live(section));
            assert!(receipt().is_none());
            assert!(register_ring_section(section));
            assert_ne!(receipt(),Some(fresh));
            // Invalidating admission never frees a recorded owner.
            drop(notice);
            owner::collect();
            assert!(lifetime.upgrade().is_some());
            unsafe {(ring as *mut u8).write_volatile(0x59)};
            assert_eq!(unsafe {((secondary+2*k) as *const u8).read_volatile()},0x59);
            drop(recorded);
            owner::collect();
            assert!(lifetime.upgrade().is_none());
        }
        retire_ring_section();
        assert!(!admit(ring,ring+k,identity));
        assert!(!admit(start+5*k,start+6*k,identity));
        assert!(register_ring_section(section));
        // A changed physical offset is not the original five-view run.
        views_gone(start+3*k,k);
        title_memory_view(start+3*k,k,handle as usize,(4*k) as u64);
        assert!(capture().is_none());
        assert!(!admit(ring,ring+k,identity));
        views_gone(start+3*k,k);
        title_memory_view(start+3*k,k,handle as usize,(3*k) as u64);
        assert_eq!(capture(),Some(section));
        // Numeric handle/address reuse still has a different generation.
        views_gone(start,5*k);
        title_memory_section_gone(handle as usize);
        title_memory_section(handle as usize,(5*k) as u64,true);
        for i in 0..5 {title_memory_view(start+i*k,k,handle as usize,(i*k) as u64);}
        let next=capture().unwrap();
        assert_ne!(next,section);
        assert!(!ring_section_live(section));
        let (_,_,next_identity,_)=native_section_backing(ring,k).unwrap();
        assert!(!admit(ring,ring+k,next_identity));
        // Closing the old physical section now retires the publication
        // automatically, even before RHI sees a new init.
        assert!(!registered_ring_section_live(section));
        assert!(register_ring_section(next));
        assert!(admit(ring,ring+k,next_identity));
        // Metadata alone is insufficient when an actual native view is absent.
        assert_ne!(unsafe {mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS {Value:(start+4*k) as *mut _})},0);
        assert!(capture().is_none());
        assert!(!ring_section_live(next));
        assert!(!admit(ring,ring+k,next_identity));
        retire_ring_section();
        views_gone(start,5*k);
        title_memory_section_gone(handle as usize);
        for i in 0..4 {
            assert_ne!(unsafe {mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS {Value:(start+i*k) as *mut _})},0);
        }
        assert_ne!(unsafe {CloseHandle(handle)},0);
    }

    #[test]
    fn cpu_b176_canonical_conflict_retains_actual_mapping_after_cache_removal() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use crate::inplace::{title_memory_section, title_memory_section_gone, title_memory_view, views_gone};
        let section = unsafe { mem::CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(),
            mem::PAGE_READWRITE, 0, K64 as u32, std::ptr::null()) };
        assert!(!section.is_null());
        let alias = unsafe { mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, K64 as usize) };
        assert!(!alias.Value.is_null());
        let at = alias.Value as usize;
        title_memory_section(section as usize, K64, true);
        title_memory_view(at, K64 as usize, section as usize, 0);
        let (_, _, identity, _) = native_section_backing(at, K64 as usize).unwrap();
        let (view, charge) = crate::inplace::map_native_section(identity, 0, K64).unwrap();
        let mut mapping = unsafe { owner::View::from_raw(view) }.with_section_charge(charge);
        let life = mapping.track_lifetime();
        let notice = mapping.into_notice();
        let descriptor_only = notice.clone();
        let mut owners = SectionLifetimes::new();
        assert!(owners.publish(identity, 0, K64, life.clone(), true).is_some());
        assert!(owners.snapshot().unwrap().conflicts(at + 16, 32));
        assert!(!owners.snapshot().unwrap().conflicts(at + K64 as usize, 1));
        // No Region or Shadow owner exists: only the native notice.
        drop(notice);
        owner::collect();
        assert!(owners.retains_section(identity));
        assert!(owners.publish(identity, 0, K64, life.clone(), true).is_none());
        assert!(owners.snapshot().unwrap().conflicts(at, 1));
        drop(descriptor_only);
        // The queued view still owns its identity until actual unmap.
        assert!(owners.retains_section(identity));
        owner::collect();
        assert_eq!(life.strong_count(), 0);
        assert!(!owners.retains_section(identity));
        assert!(!owners.snapshot().unwrap().conflicts(at, 1));
        let replacement = std::sync::Arc::new(());
        assert!(owners.publish(identity, 0, K64,
            std::sync::Arc::downgrade(&replacement), true).is_some());
        views_gone(at, K64 as usize);
        title_memory_section_gone(section as usize);
        assert_ne!(unsafe { mem::UnmapViewOfFile(alias) }, 0);
        assert_ne!(unsafe { CloseHandle(section) }, 0);
    }

    #[test]
    fn cpu_b178_retained_canonical_ledger_admits_proven_new_section_generation() {
        use crate::inplace::{title_memory_section, title_memory_section_gone, title_memory_view, views_gone};
        let handle = 0x1780002;
        let old_at = 0x7ff4_2000_0000usize;
        let new_at = old_at + 2 * K64 as usize;
        title_memory_section(handle, K64, true);
        title_memory_view(old_at, K64 as usize, handle, 0);
        let (_, _, old, _) = native_section_backing(old_at, 1).unwrap();
        let old_mapping = std::sync::Arc::new(());
        let mut owners = SectionLifetimes::new();
        assert!(owners.publish(old, 0, K64, std::sync::Arc::downgrade(&old_mapping), true).is_some());
        title_memory_section_gone(handle);
        title_memory_section(handle, K64, true);
        title_memory_view(new_at, K64 as usize, handle, 0);
        let (_, _, new, _) = native_section_backing(new_at, 1).unwrap();
        assert_ne!(old, new);
        assert!(owners.retains_section(old));
        assert!(!owners.retains_section(new));
        assert!(owners.snapshot().unwrap().conflicts(old_at, 1));
        assert!(!owners.snapshot().unwrap().conflicts(new_at, 1));
        let new_mapping = std::sync::Arc::new(());
        assert!(owners.publish(new, 0, K64, std::sync::Arc::downgrade(&new_mapping), true).is_some());
        assert!(owners.publish(new, 0, K64, std::sync::Arc::downgrade(&new_mapping), true).is_none());
        assert!(owners.snapshot().unwrap().conflicts(new_at, 1));
        drop(old_mapping);
        assert!(!owners.snapshot().unwrap().conflicts(old_at, 1));
        assert!(owners.snapshot().unwrap().conflicts(new_at, 1));
        views_gone(old_at, K64 as usize);
        views_gone(new_at, K64 as usize);
        title_memory_section_gone(handle);
    }

    #[test]
    fn cpu_b184_physical_issue_retains_import_exclusion_for_every_receipt() {
        use crate::inplace::{physical_source_read_receipt, private_producer_issue,
            title_memory_section, title_memory_section_gone, title_memory_view, views_gone};
        let (at, handle) = (0x1844_0000_0000usize, 0x1844usize);
        let k = K64 as usize;
        title_memory_section(handle, 3*K64, true);
        title_memory_view(at, 3*k, handle, 0);
        let (_, _, identity, _) = native_section_backing(at, k).unwrap();
        let first = physical_source_read_receipt(at+16, 32).unwrap();
        let second = physical_source_read_receipt(at+k+16, 32).unwrap();
        let disjoint = std::sync::Arc::new(());
        assert!(SECTION_LIFETIMES.lock().unwrap().publish(identity, 2*K64, K64,
            std::sync::Arc::downgrade(&disjoint), false).is_some());
        let reading = crate::watch::title_memory_reading_now().unwrap();
        let issue = private_producer_issue([&first, &second], &reading).unwrap();
        assert!(SECTION_LIFETIMES.try_lock().is_err());
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            let owner = std::sync::Arc::new(());
            started_tx.send(()).unwrap();
            assert!(SECTION_LIFETIMES.lock().unwrap().publish(identity, K64, K64,
                std::sync::Arc::downgrade(&owner), false).is_some());
            done_tx.send(owner).unwrap();
        });
        started_rx.recv().unwrap();
        assert!(done_rx.try_recv().is_err());
        drop(issue);
        let owner = done_rx.recv().unwrap();
        thread.join().unwrap();
        assert!(private_producer_issue([&first], &reading).is_some());
        assert!(private_producer_issue([&first, &second], &reading).is_none());
        drop(owner);
        assert!(private_producer_issue([&second], &reading).is_none());
        let fresh = physical_source_read_receipt(at+k+16, 32).unwrap();
        assert!(private_producer_issue([&first, &fresh], &reading).is_some());
        drop(reading);
        drop(disjoint);
        views_gone(at, 3*k);
        title_memory_section_gone(handle);
    }

    #[test]
    fn cpu_b181_capture_receipt_excludes_retained_and_transient_native_imports() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use crate::inplace::{physical_source_read_receipt, title_memory_section, title_memory_section_gone, title_memory_view, views_gone};
        let k = K64 as usize;
        let handle = unsafe { mem::CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(),
            mem::PAGE_READWRITE, 0, (4*k) as u32, std::ptr::null()) };
        assert!(!handle.is_null());
        let a = unsafe { mem::MapViewOfFile(handle, mem::FILE_MAP_WRITE, 0, 0, 4*k) };
        let b = unsafe { mem::MapViewOfFile(handle, mem::FILE_MAP_WRITE, 0, 0, 4*k) };
        assert!(!a.Value.is_null() && !b.Value.is_null());
        let (at, alias) = (a.Value as usize, b.Value as usize);
        title_memory_section(handle as usize, (4*k) as u64, true);
        title_memory_view(at, 4*k, handle as usize, 0);
        title_memory_view(alias, 4*k, handle as usize, 0);
        let (_, _, identity, _) = native_section_backing(at, k).unwrap();
        let before = physical_source_read_receipt(alias+16, 32).unwrap();
        let disjoint = std::sync::Arc::new(());
        assert!(SECTION_LIFETIMES.lock().unwrap().publish(identity, K64, K64,
            std::sync::Arc::downgrade(&disjoint), false).is_some());
        assert!(before.current());
        let (view, charge) = crate::inplace::map_native_section(identity, 0, K64).unwrap();
        let mut mapping = unsafe { owner::View::from_raw(view) }.with_section_charge(charge);
        let life = mapping.track_lifetime();
        let notice = mapping.into_notice();
        let descriptor_only = notice.clone();
        assert!(SECTION_LIFETIMES.lock().unwrap().publish(identity, 0, K64, life.clone(), false).is_some());
        assert!(physical_source_read_receipt(alias+16, 32).is_none());
        assert!(physical_source_read_receipt(at+2*k, 32).is_some());
        drop(notice);
        owner::collect();
        assert!(physical_source_read_receipt(at, 1).is_none());
        drop(descriptor_only);
        assert!(physical_source_read_receipt(at, 1).is_none(), "queued unmap still owns physical bytes");
        owner::collect();
        assert_eq!(life.strong_count(), 0);
        assert!(physical_source_read_receipt(at, 1).is_some());
        assert!(!before.current(), "transient native alias invalidates earlier capture");
        // Section identity changes invalidate a receipt even when the
        // virtual mapping table has not itself changed.
        let fresh = physical_source_read_receipt(at, 1).unwrap();
        title_memory_section(handle as usize, (4*k) as u64, true);
        assert!(!fresh.current());
        assert!(physical_source_read_receipt(at, 1).is_none());
        drop(disjoint);
        views_gone(at, 4*k);
        views_gone(alias, 4*k);
        title_memory_section_gone(handle as usize);
        assert_ne!(unsafe { mem::UnmapViewOfFile(a) }, 0);
        assert_ne!(unsafe { mem::UnmapViewOfFile(b) }, 0);
        assert_ne!(unsafe { CloseHandle(handle) }, 0);
    }

    #[test]
    fn cpu_b181_import_history_gap_never_certifies_disjointness() {
        use crate::inplace::{title_memory_section, title_memory_section_gone, title_memory_view, views_gone, SectionBytes};
        let handle = 0x1810f1;
        let at = 0x181010000usize;
        title_memory_section(handle, 2*K64, true);
        title_memory_view(at, (2*K64) as usize, handle, 0);
        let (_, _, identity, _) = native_section_backing(at, 1).unwrap();
        let source = SectionBytes::with_identity(identity, 0, K64).unwrap();
        let mut owners = SectionLifetimes::new();
        let epoch = owners.capture_epoch(&[source]).unwrap();
        for _ in 0..IMPORT_HISTORY {
            let life = std::sync::Arc::new(());
            assert!(owners.publish(identity, K64, K64, std::sync::Arc::downgrade(&life), false).is_some());
        }
        assert!(owners.capture_current(&[source], epoch));
        let life = std::sync::Arc::new(());
        assert!(owners.publish(identity, K64, K64, std::sync::Arc::downgrade(&life), false).is_some());
        assert!(!owners.capture_current(&[source], epoch));
        assert!(owners.capture_current(&[source], owners.epoch));
        owners.epoch = u64::MAX;
        assert!(owners.publish(identity, K64, K64, std::sync::Arc::downgrade(&life), false).is_none());
        views_gone(at, (2*K64) as usize);
        title_memory_section_gone(handle);
    }

    #[test]
    fn cpu_b179_nonordered_import_layout_respects_retained_physical_pages() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use crate::inplace::{title_memory_section, title_memory_section_gone, title_memory_view, views_gone};
        let k = K64;
        let handle = unsafe { mem::CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(),
            mem::PAGE_READWRITE, 0, (8*k) as u32, std::ptr::null()) };
        assert!(!handle.is_null());
        let alias = unsafe { mem::MapViewOfFile(handle, mem::FILE_MAP_WRITE, 0, 0, (8*k) as usize) };
        assert!(!alias.Value.is_null());
        let at = alias.Value as usize;
        title_memory_section(handle as usize, 8*k, true);
        title_memory_view(at, (8*k) as usize, handle as usize, 0);
        let (_, _, identity, _) = native_section_backing(at, 1).unwrap();
        let (view, charge) = crate::inplace::map_native_section(identity, 2*k, 2*k).unwrap();
        let mut mapping = unsafe { owner::View::from_raw(view) }.with_section_charge(charge);
        let life = mapping.track_lifetime();
        let notice = mapping.into_notice();
        let last_native_ref = notice.clone();
        let mut owners = SectionLifetimes::new();
        assert!(owners.publish(identity, 2*k, 2*k, life.clone(), false).is_some());
        let whole = (at as u64, 8*k, 0);
        let before = (at as u64, 2*k, 0);
        let after = (at as u64 + 4*k, 4*k, 4*k);
        assert_eq!(owners.layout_for(identity, whole, k, k), Some(before));
        assert_eq!(owners.layout_for(identity, whole, 5*k, k), Some(after));
        // A straddling request retains only the explicit overlapping
        // extent. Never accidentally expand a request to the whole run.
        assert_eq!(owners.layout_for(identity, whole, 3*k, 2*k), Some((at as u64+3*k, 2*k, 3*k)));
        assert_eq!(owners.layout_for(identity, whole, 7*k, 2*k), None);
        assert_eq!(owners.layout_for(identity, whole, 1, k), None);
        assert!(!owners.snapshot().unwrap().conflicts(at+2*k as usize, 1),
            "nonordered metadata is not an ordered GPU producer proof");
        assert!(owners.publish(identity, 0, 8*k, life.clone(), true).is_none());
        drop(notice);
        owner::collect();
        assert_eq!(owners.layout_for(identity, whole, k, k), Some(before));
        drop(last_native_ref);
        assert_eq!(owners.layout_for(identity, whole, k, k), Some(before),
            "queued unmap still owns physical pages");
        owner::collect();
        assert_eq!(life.strong_count(), 0);
        assert_eq!(owners.layout_for(identity, whole, k, k), Some(whole));
        let next = std::sync::Arc::new(());
        assert!(owners.publish(identity, 0, 8*k, std::sync::Arc::downgrade(&next), true).is_some());
        assert!(owners.layout_for(identity, whole, k, k).is_none());
        assert!(owners.publish(identity, 2*k, 2*k, std::sync::Arc::downgrade(&next), false).is_none());
        views_gone(at, (8*k) as usize);
        title_memory_section_gone(handle as usize);
        assert_ne!(unsafe { mem::UnmapViewOfFile(alias) }, 0);
        assert_ne!(unsafe { CloseHandle(handle) }, 0);
    }

    #[test]
    fn b164_canonical_conflict_snapshot_keeps_inline_and_spilled_aliases() {
        use crate::inplace::{SectionBytes, title_memory_view, views_gone};
        let base = 0x7ff3_0000_0000usize;
        let alias = base + K64 as usize;
        title_memory_view(base, K64 as usize, 0x91, 0);
        title_memory_view(alias, K64 as usize, 0x91, 0);
        let mut spans = CanonicalBackings::new();
        for i in 0..16u64 {
            spans.push(SectionBytes::new(0x91, i * 32, 16).unwrap()).unwrap();
        }
        let inline = spans.extra.capacity() == 0
            && spans.conflicts(alias + 32, 1)
            && !spans.conflicts(base + 16, 1);
        spans.push(SectionBytes::new(0x91, 512, 16).unwrap()).unwrap();
        let spill = spans.extra.len() == 1
            && spans.conflicts(base + 512, 1)
            && spans.conflicts(alias + 480, 1)
            && !spans.conflicts(alias + 528, 1);
        views_gone(base, K64 as usize);
        views_gone(alias, K64 as usize);
        assert!(inline && spill);
    }

    #[test]
    fn b154_raw_canonical_offset_stays_inside_exact_mapping_and_capacity() {
        let capacity = 8 * K64;
        let at = 0x10000usize;
        let alias = 0x20000usize;
        assert_eq!(exact_section_offset(at + 16, 48, at, 4096, K64, capacity), Some(K64 + 16));
        assert_eq!(exact_section_offset(alias + 16, 48, alias, 4096, K64, capacity), Some(K64 + 16));
        assert_eq!(exact_section_offset(at - 16, 48, at, 4096, K64, capacity), None);
        assert_eq!(exact_section_offset(at + 4080, 32, at, 4096, K64, capacity), None);
        assert_eq!(exact_section_offset(at, 0, at, 4096, K64, capacity), None);
        assert_eq!(exact_section_offset(at + 16, 48, at, 4096, capacity - 32, capacity), None);
        assert_eq!(exact_section_offset(at + 16, 48, at, 4096, u64::MAX, capacity), None);
        assert_eq!(exact_section_offset(usize::MAX - 15, 16, at, 4096, 0, capacity), None);
        let span = crate::inplace::SectionBytes::new(7, K64 + 16, 48).unwrap();
        let remapped = crate::inplace::SectionBytes::new(7, K64 + 32, 48).unwrap();
        assert!(canonical_identity_matches(Some(span), 42, span, 42));
        assert!(!canonical_identity_matches(Some(remapped), 42, span, 42));
        // A reused section handle does not authorize a different backing.
        assert!(!canonical_identity_matches(Some(span), 43, span, 42));
        assert!(!canonical_identity_matches(None, 42, span, 42));
        assert!(!canonical_identity_matches(Some(span), 0, span, 0));
    }

    #[test]
    fn b150_whole_section_aliases_use_physical_offsets() {
        let capacity = 8 * K64;
        assert!(whole_section(2 * K64, capacity, 0, capacity));
        assert!(!whole_section(2 * K64, capacity - K64, 0, capacity));
        assert!(!whole_section(2 * K64, capacity, K64, capacity));
        assert!(!whole_section(LOW - K64, capacity, 0, capacity));
        assert!(!whole_section(K64, MOST + K64, 0, MOST + K64));
        // Different guest mappings of a page share one canonical bias.
        let a = section_bias(3 * K64, 64, 256, capacity);
        let b = section_bias(3 * K64, 64, 256, capacity);
        assert_eq!(a, Some(3 * K64 + 64));
        assert_eq!(a, b);
        assert_eq!(section_bias(7 * K64, K64 - 16, 17, capacity), None);
        assert_eq!(section_bias(0, K64, 1, capacity), None);
        assert_eq!(section_bias(0, 0, 0, capacity), None);
    }

    #[test]
    fn native18_exact_region_bounds_and_section_identity() {
        const K: u64 = K64;
        assert_eq!(aligned_range(2 * K + 0x40, K), Some((2 * K, 4 * K)));
        assert_eq!(aligned_range(0, K), None);
        assert_eq!(aligned_range(K, 0), None);
        assert_eq!(aligned_range(u64::MAX - 1, 2), None);
        assert_eq!(aligned_range(u64::MAX - K, K), None);
        assert_eq!(region_layout(2 * K, 8 * K, 5 * K, 3 * K, 4 * K), Some((2 * K, 8 * K, 5 * K)));
        assert_eq!(region_layout(2 * K, MOST + K, 5 * K, 3 * K, 4 * K), Some((3 * K, K, 6 * K)));
        assert_eq!(region_layout(2 * K, 8 * K, 5 * K, K, 4 * K), None);
        assert_eq!(region_layout(2 * K, 8 * K, 5 * K + 1, 3 * K, 4 * K), None);
        assert_eq!(region_layout(2 * K, 8 * K, u64::MAX & !(K - 1), 3 * K, 4 * K), None);
        assert_eq!(region_layout(LOW - K, 2 * K, 0, LOW - K, LOW + K), None);
        assert!(matches_region(2 * K, 10 * K, 7, 5 * K, 3 * K, 4 * K, 7, 6 * K));
        assert!(!matches_region(2 * K, 10 * K, 7, 5 * K, 3 * K, 4 * K, 8, 6 * K));
        assert!(!matches_region(2 * K, 10 * K, 7, 5 * K, 3 * K, 4 * K, 7, 5 * K));
        assert!(!matches_region(2 * K, 10 * K, 7, 5 * K, 3 * K, 11 * K, 7, 6 * K));
        assert_eq!(translate_gpu(0x1000_0000, 2 * K + 64, 2 * K, 4 * K),
            Some((0x1000_0040, 64)));
        assert_eq!(translate_gpu(0, 2 * K, 2 * K, 3 * K), None);
        assert_eq!(translate_gpu(u64::MAX - K + 1, 2 * K, 2 * K, 3 * K), None);
        assert_eq!(translate_gpu(0x1000, K, 2 * K, 3 * K), None);
        assert_eq!(translate_gpu(0x1000, 3 * K, 2 * K, 3 * K), None);
    }

    /// Only the title's 32-bit memory is asked for.
    #[test]
    fn only_memory_below_4_gib_is_wanted_with_the_switch() {
        // The switch is read once from the environment; tests do not set
        // it, so nothing is wanted.
        if !on() {
            assert!(!wanted(0x3431_0000, 0x1000));
        }
        let low = |at: u64, len: u64| at.checked_add(len).is_some_and(|end| end <= LOW && len > 0);
        assert!(low(0x34e1_0000, 0xae0_0000));
        assert!(!low(0xffff_0000, 0x2_0000));
        assert!(!low(0xe1c80_0000, 0x1000));
        assert!(!low(u64::MAX, 2));
    }

    /// A stretch of a reserved section, mapped as `xmem` maps physical
    /// pages (views of consecutive pages in turn, committed), is opened
    /// through a view of ours: the card reads the bytes the title's views
    /// show, at the buffer's offset, and its writes show in them; a second
    /// buffer in the stretch is placed in the same region.
    #[test]
    fn warp_a_stretch_of_a_reserved_section_is_used_in_place_through_a_view_of_ours() {
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::inplace::tests::warp() else { return };
        if windows::core::Interface::cast::<ID3D12Device13>(&device).is_err() {
            return;
        }
        const K: usize = 64 << 10;
        // SAFETY (the whole test): the section, placeholder and views made
        // here.
        unsafe {
            let process = windows_sys::Win32::System::Threading::GetCurrentProcess();
            let section = mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_RESERVE,
                0,
                8 * K as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            crate::inplace::title_memory_section(section as usize, (8 * K) as u64, false);
            let hole = mem::VirtualAlloc2(process, std::ptr::null(), 8 * K, mem::MEM_RESERVE | mem::MEM_RESERVE_PLACEHOLDER, mem::PAGE_NOACCESS, std::ptr::null_mut(), 0)
                .cast::<u8>();
            assert!(!hole.is_null());
            // Two views, pages 0..3 and 3..8 of the section, in turn.
            mem::VirtualFree(hole.cast(), 3 * K, mem::MEM_RELEASE | mem::MEM_PRESERVE_PLACEHOLDER);
            let mut views = Vec::new();
            for (page, n) in [(0usize, 3usize), (3, 5)] {
                let view = mem::MapViewOfFile3(section, process, hole.add(page * K).cast(), (page * K) as u64, n * K, mem::MEM_REPLACE_PLACEHOLDER, mem::PAGE_READWRITE, std::ptr::null_mut(), 0);
                assert!(!view.Value.is_null(), "{}", std::io::Error::last_os_error());
                assert!(!mem::VirtualAlloc(view.Value, n * K, mem::MEM_COMMIT, mem::PAGE_READWRITE).is_null());
                crate::inplace::title_memory_view(view.Value as usize, n * K, section as usize, (page * K) as u64);
                views.push(view);
            }
            let base = hole as u64;
            let (start, len) = (base + K as u64 + 0x40, 5 * K as u64);
            let placed = place_in(&device, start, len).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(placed.bias, 0x40);
            let mut rig = crate::inplace::Rig::new(&device).unwrap();
            for (i, b) in std::slice::from_raw_parts_mut(start as *mut u8, len as usize).iter_mut().enumerate() {
                *b = (i * 7 + 3) as u8;
            }
            let got = rig.fetch(&placed.buffer, placed.bias, len as usize).unwrap();
            assert!(got == std::slice::from_raw_parts(start as *const u8, len as usize), "the card reads the title's bytes, across both views");
            rig.store(&placed.buffer, placed.bias + 3 * K as u64, &[0x5a; 256]).unwrap();
            assert!(std::slice::from_raw_parts((start + 3 * K as u64) as *const u8, 256).iter().all(|&b| b == 0x5a), "the card's write shows in the title's view");
            // Another buffer in the same stretch: the same region.
            let regions = REGIONS.lock().unwrap().len();
            let second = place_in(&device, base + 6 * K as u64, 100).unwrap_or_else(|e| panic!("not placed: {e:?}"));
            assert_eq!(REGIONS.lock().unwrap().len(), regions, "one region for the stretch");
            assert_eq!(second.bias, 0);
            // The title's views may change under the heap.
            drop((placed, second));
            forget(base as usize, 8 * K);
            for view in views {
                assert!(mem::UnmapViewOfFile2(process, view, mem::MEM_PRESERVE_PLACEHOLDER) != 0, "the title's own view can be unmapped");
            }
            crate::inplace::views_gone(base as usize, 8 * K);
            crate::inplace::title_memory_section_gone(section as usize);
            mem::VirtualFree(hole.cast(), 0, mem::MEM_RELEASE);
            mem::VirtualFree(hole.add(3 * K).cast(), 0, mem::MEM_RELEASE);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }
}
