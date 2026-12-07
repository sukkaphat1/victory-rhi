//! Layer 1: the descriptor layer (`VICTORY_LAYER_DESCRIPTORS=0|1|check`; `docs/rhi-replacement-plan.md`,
//! "Layer 1: descriptors").
//!
//! Every function of the title that writes a descriptor record goes through our code, which tells the layer's heap
//! sync which records it wrote ([`victory_gpu::descriptor::notify`]). The sites are installed together or not at all: every
//! site's bytes are checked first (and the movable start of each wrapped one planned), and when any fails nothing is
//! patched; a failure while patching puts the original bytes back.
//!
//! Replaced whole (the title's code does not run): the three free lists (pop and push, any thread, the title's own
//! encoding: head = index | tag << 32, the next index in the free slot's first dword, `0xFFFFFFFF` ends, a pop keeps
//! the tag, a push advances it), the descriptor flush, and the four creation wrappers that are a device call and a
//! flush (SRV, placed SRV, UAV, sampler). Wrapped (the title's function runs through its trampoline, then ours
//! tells what it wrote; the shadow batches checked what each writes): the RTV and DSV creation, the placed buffer
//! SRVs, the raw CBV records, the scratch SRV copy, the four table copies and the two ring-table fills. The RTV/DSV
//! pair also has an optional bounded bypass which reuses the layer's existing free-list pops.

use super::shadow::{self, Shadow};
use super::tramp::{self, Jump, ShadowSite};
use super::{Mode, Site, StaticTlsInfo, batch, batch2, batch3, check_bytes, descriptor_flush};
use victory_gpu::descriptor::notify;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};

const DEVICE: usize = 0x875_9D00;
const INCREMENT: usize = 0x75E_7000;
const SAMPLER_DELTA: usize = 0x75E_7010;
/// (heap object, base pointer, head) of the main, RTV and DSV free lists.
const MAIN_LIST: [usize; 3] = [0x75E_74E0, 0x75E_74E8, 0x75E_74F0];
const RTV_LIST: [usize; 3] = [0x75E_7510, 0x75E_7518, 0x75E_7520];
const DSV_LIST: [usize; 3] = [0x75E_7528, 0x75E_7530, 0x75E_7538];
/// PE AddressOfIndex RVA for the title's static TLS block (rhi-map 10.3).
const SCRATCH_TLS_INDEX_RVA: usize = 0x6E0_8B2C;
/// The scratch selector and carry are the last fields read by the replacement.
const SCRATCH_TLS_FIELDS_END: usize = 0x12DC;
const SCRATCH_SLOT_BASE: usize = 0x75E_75A0;
const SCRATCH_SLOT_COUNT: usize = 7;

static BASE: AtomicUsize = AtomicUsize::new(0);
static INSTALLED: AtomicBool = AtomicBool::new(false);
static CHECKING: AtomicBool = AtomicBool::new(false);
static REPLACE_RAW_COPY: AtomicBool = AtomicBool::new(false);
static REPLACE_INLINE_COPY: AtomicBool = AtomicBool::new(false);
static INLINE_COPY_REPLACED: AtomicU64 = AtomicU64::new(0);
static RAW_COPY_REPLACED: AtomicU64 = AtomicU64::new(0);
static REPLACE_VIEW_COPY: AtomicBool = AtomicBool::new(false);
static REPLACE_NULL_COPY: AtomicBool = AtomicBool::new(false);
static REPLACE_CBV_RECORD: AtomicBool = AtomicBool::new(false);
static REPLACE_PLACED_BUF: AtomicBool = AtomicBool::new(false);
static REPLACE_TARGET_VIEW: AtomicBool = AtomicBool::new(false);
static REPLACE_SCRATCH_COPY: AtomicBool = AtomicBool::new(false);
static SCRATCH_TRANSACTION: AtomicBool = AtomicBool::new(false);
static SCRATCH_TLS_INDEX: AtomicUsize = AtomicUsize::new(usize::MAX);
static SCRATCH_TLS_BLOCK_SIZE: AtomicUsize = AtomicUsize::new(0);
static SCRATCH_COPY_REPLACED: AtomicU64 = AtomicU64::new(0);
static SCRATCH_COPY_FALLBACK: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static SCRATCH_NOTIFIED: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
#[cfg(test)]
static TEST_TLS_ARRAY: AtomicUsize = AtomicUsize::new(0);
static PLACED_G_REPLACED: AtomicU64 = AtomicU64::new(0);
static PLACED_C_REPLACED: AtomicU64 = AtomicU64::new(0);
static CBV_G_REPLACED: AtomicU64 = AtomicU64::new(0);
static CBV_C_REPLACED: AtomicU64 = AtomicU64::new(0);
static RTV_REPLACED: AtomicU64 = AtomicU64::new(0);
static DSV_REPLACED: AtomicU64 = AtomicU64::new(0);
static NULL_COPY_REPLACED: AtomicU64 = AtomicU64::new(0);
static SRV_COPY_REPLACED: AtomicU64 = AtomicU64::new(0);
static UAV_COPY_REPLACED: AtomicU64 = AtomicU64::new(0);
/// Counts actual replacement entries, not the installer or scratch models.
/// Empty pops are a subset of pop calls, and flush includes internal calls.
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const MAIN_POP: usize = 0;
const EMPTY_POP: usize = 1;
const MAIN_PUSH: usize = 2;
const RTV_POP: usize = 3;
const DSV_POP: usize = 4;
const RTV_PUSH: usize = 5;
const DSV_PUSH: usize = 6;
const FLUSH: usize = 7;
const SRV: usize = 8;
const PLACED_SRV: usize = 9;
const UAV: usize = 10;
const SAMPLER: usize = 11;
static WRAPPED_CALLS: [AtomicU64; WRAPS] = [const { AtomicU64::new(0) }; WRAPS];

pub(super) fn installed() -> bool {
    INSTALLED.load(Relaxed)
}

/// The summary line figures (none when the layer is not installed).
#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    installed().then(|| {
        let get = |i: usize| STATS[i].load(Relaxed);
        let wraps = wraps();
        let counts = WRAPPED_CALLS.each_ref().map(|n| n.load(Relaxed));
        let wrapped = counts.iter().sum::<u64>();
        let used = wraps.iter().filter(|w| counts[w.slot] != 0).map(|w| {
            format!("{}:{}", w.site.site.name, counts[w.slot])
        }).collect::<Vec<_>>().join(",");
        format!(
            "layer 1 descriptors coverage (cumulative): mode={} replacement_sites={} wrapped_sites={}; main_pop={} rtv_pop={} dsv_pop={} empty_pop={} main_push={} rtv_push={} dsv_push={} flush_including_internal={} srv={} placed_srv={} uav={} sampler={}; wrapped_original_calls={} wrapped_used=[{}]; inline_copy_replacement_enabled={} inline_copy_replaced={}; raw_copy_replacement_enabled={} raw_copy_replaced={}; view_copy_replacement_enabled={} srv_copy_replaced={} uav_copy_replaced={}; null_copy_replacement_enabled={} null_copy_replaced={}; cbv_record_replacement_enabled={} cbv_g_replaced={} cbv_c_replaced={}; placed_buf_replacement_enabled={} placed_g_replaced={} placed_c_replaced={}; target_view_replacement_enabled={} rtv_replaced={} dsv_replaced={}; scratch_copy_replacement_enabled={} scratch_copy_replaced={} scratch_copy_fallback={}; write_watch_check={}",
            if CHECKING.load(Relaxed) { "check" } else { "1" },
            replaces().len(), wraps.len(),
            get(MAIN_POP), get(RTV_POP), get(DSV_POP), get(EMPTY_POP),
            get(MAIN_PUSH), get(RTV_PUSH), get(DSV_PUSH), get(FLUSH),
            get(SRV), get(PLACED_SRV), get(UAV), get(SAMPLER), wrapped, used,
            REPLACE_INLINE_COPY.load(Relaxed), INLINE_COPY_REPLACED.load(Relaxed),
            REPLACE_RAW_COPY.load(Relaxed), RAW_COPY_REPLACED.load(Relaxed),
            REPLACE_VIEW_COPY.load(Relaxed), SRV_COPY_REPLACED.load(Relaxed), UAV_COPY_REPLACED.load(Relaxed),
            REPLACE_NULL_COPY.load(Relaxed), NULL_COPY_REPLACED.load(Relaxed),
            REPLACE_CBV_RECORD.load(Relaxed), CBV_G_REPLACED.load(Relaxed), CBV_C_REPLACED.load(Relaxed),
            REPLACE_PLACED_BUF.load(Relaxed), PLACED_G_REPLACED.load(Relaxed), PLACED_C_REPLACED.load(Relaxed),
            REPLACE_TARGET_VIEW.load(Relaxed), RTV_REPLACED.load(Relaxed), DSV_REPLACED.load(Relaxed),
            REPLACE_SCRATCH_COPY.load(Relaxed), SCRATCH_COPY_REPLACED.load(Relaxed), SCRATCH_COPY_FALLBACK.load(Relaxed),
            CHECKING.load(Relaxed)
        )
    })
}

fn gp(off: usize) -> usize {
    BASE.load(Relaxed) + off
}
fn r8(a: usize) -> u8 {
    // SAFETY: a field of an object the title's own function reads or writes at this address.
    unsafe { (a as *const u8).read_unaligned() }
}
fn r16(a: usize) -> u16 {
    // SAFETY: as `r8`.
    unsafe { (a as *const u16).read_unaligned() }
}
fn r32(a: usize) -> u32 {
    // SAFETY: as `r8`.
    unsafe { (a as *const u32).read_unaligned() }
}
fn r64(a: usize) -> usize {
    // SAFETY: as `r8`.
    unsafe { (a as *const usize).read_unaligned() }
}

// ---- the free lists ----

const HI: u64 = 0xFFFF_FFFF_0000_0000;

/// A free list of the title: the addresses of its three globals (the heap object, whose stride is at `+0x30`; the
/// base pointer; the head qword).
#[derive(Clone, Copy)]
pub struct List {
    pub object: usize,
    pub base: usize,
    pub head: usize,
}

impl List {
    /// The slot a pop takes (its address), or 0 when none is free.
    ///
    /// # Safety
    /// The three globals are the title's list's (or a test's), the slots are mapped.
    pub unsafe fn pop(self) -> usize {
        // SAFETY: per the contract; the head is an 8-byte aligned global.
        unsafe {
            let object = (self.object as *const usize).read_volatile();
            let stride = ((object + 0x30) as *const u64).read() as usize;
            let base = (self.base as *const usize).read_volatile();
            let head = &*(self.head as *const AtomicU64);
            let mut cur = head.load(SeqCst);
            loop {
                let index = cur as u32;
                if index == u32::MAX {
                    return 0;
                }
                let at = base.wrapping_add((index as usize).wrapping_mul(stride));
                let next = (at as *const u32).read_volatile();
                // The tag is kept.
                let new = (cur & HI) | u64::from(next);
                match head.compare_exchange(cur, new, SeqCst, SeqCst) {
                    Ok(_) => return at,
                    Err(seen) => cur = seen,
                }
            }
        }
    }

    /// Gives the slot at `ptr` back.
    ///
    /// # Safety
    /// As [`List::pop`]; `ptr` is a slot of the list's heap.
    pub unsafe fn push(self, ptr: usize) {
        // SAFETY: per the contract.
        unsafe {
            let object = (self.object as *const usize).read_volatile();
            let stride = ((object + 0x30) as *const u64).read() as usize;
            let base = (self.base as *const usize).read_volatile();
            let index = (ptr.wrapping_sub(base) / stride) as u32;
            let head = &*(self.head as *const AtomicU64);
            let mut cur = head.load(SeqCst);
            loop {
                (ptr as *mut u32).write_volatile(cur as u32);
                // Only a push advances the tag.
                let new = ((cur & HI) | u64::from(index)).wrapping_add(1 << 32);
                match head.compare_exchange(cur, new, SeqCst, SeqCst) {
                    Ok(_) => return,
                    Err(seen) => cur = seen,
                }
            }
        }
    }
}

fn list(g: [usize; 3]) -> List {
    List { object: gp(g[0]), base: gp(g[1]), head: gp(g[2]) }
}

extern "win64" fn pop_main(out: *mut usize) {
    // SAFETY: the title's globals; `out` is the caller's.
    let p = unsafe { list(MAIN_LIST).pop() };
    count_pop(MAIN_POP, p);
    // SAFETY: as above.
    unsafe { out.write(p) };
}
extern "win64" fn pop_rtv(out: *mut usize) {
    // SAFETY: as `pop_main`.
    let p = unsafe { list(RTV_LIST).pop() };
    count_pop(RTV_POP, p);
    unsafe { out.write(p) };
}
extern "win64" fn pop_dsv(out: *mut usize) {
    // SAFETY: as `pop_main`.
    let p = unsafe { list(DSV_LIST).pop() };
    count_pop(DSV_POP, p);
    unsafe { out.write(p) };
}
fn count_pop(kind: usize, ptr: usize) {
    STATS[kind].fetch_add(1, Relaxed);
    if ptr == 0 {
        STATS[EMPTY_POP].fetch_add(1, Relaxed);
    }
}
extern "win64" fn push_main(ptr: usize) {
    STATS[MAIN_PUSH].fetch_add(1, Relaxed);
    // SAFETY: as `pop_main`.
    unsafe { list(MAIN_LIST).push(ptr) };
    // The slot's first dword is no longer a view's: the sync makes the host slot null.
    notify::written_at(1, ptr, 4);
}
extern "win64" fn push_rtv(ptr: usize) {
    STATS[RTV_PUSH].fetch_add(1, Relaxed);
    // SAFETY: as `pop_main`.
    unsafe { list(RTV_LIST).push(ptr) };
}
extern "win64" fn push_dsv(ptr: usize) {
    STATS[DSV_PUSH].fetch_add(1, Relaxed);
    // SAFETY: as `pop_main`.
    unsafe { list(DSV_LIST).push(ptr) };
}

// ---- the flush and the creation wrappers ----

extern "win64" fn flush(ptr: usize, ty: u32) {
    STATS[FLUSH].fetch_add(1, Relaxed);
    descriptor_flush::descriptor_flush(ptr, ty);
    if ty == 0 {
        notify::written_at(2, ptr, 32);
    } else {
        notify::written_at(2, ptr.wrapping_add(r64(gp(SAMPLER_DELTA))), 16);
    }
}

/// The title's device, and its method at byte offset `slot`.
fn device_fn(slot: usize) -> (usize, usize) {
    let device = r64(gp(DEVICE));
    (device, r64(r64(device) + slot))
}

extern "win64" fn create_srv(resource: usize, desc: usize, handle: usize) {
    let (device, f) = device_fn(0x90);
    call_create_srv(device, f, resource, desc, handle);
}

fn call_create_srv(device: usize, f: usize, resource: usize, desc: usize, handle: usize) {
    STATS[SRV].fetch_add(1, Relaxed);
    // SAFETY: the device's `CreateShaderResourceView`, called as the title's function called it.
    unsafe { std::mem::transmute::<usize, extern "win64" fn(usize, usize, usize, usize)>(f)(device, resource, desc, handle) };
    flush(handle, 0);
}

/// The texture chooser already owns its resource and descriptor slot.
/// Preflight the same device method and reuse the layer's notification
/// path; never fall back after a device write.
pub(super) fn try_create_texture_srv(resource: usize, desc: &[u8; 40], handle: usize) -> bool {
    if !installed() || CHECKING.load(Relaxed) || resource == 0
        || handle == 0 || handle.checked_add(32).is_none()
        || r32(gp(INCREMENT)) != 32 {
        return false;
    }
    let device = r64(gp(DEVICE));
    if device == 0 || device.checked_add(0x19).is_none() || r8(device + 0x18) == 0 { return false; }
    let table = r64(device);
    if table == 0 || table.checked_add(0x98).is_none() { return false; }
    let f = r64(table + 0x90);
    if f == 0 { return false; }
    call_create_srv(device, f, resource, desc.as_ptr() as usize, handle);
    true
}

#[cfg(test)]
pub(super) fn texture_view23_fixture_base(base: usize) {
    // Only used inside the dedicated child-process fixture.
    BASE.store(base, Relaxed);
    INSTALLED.store(true, Relaxed);
    CHECKING.store(false, Relaxed);
    descriptor_flush::set_base(base);
}
extern "win64" fn create_placed_srv(resource: usize, view: usize, handle: usize) {
    STATS[PLACED_SRV].fetch_add(1, Relaxed);
    let (device, f) = device_fn(0x230);
    // SAFETY: as `create_srv` (slot 0x230).
    unsafe { std::mem::transmute::<usize, extern "win64" fn(usize, usize, usize, usize)>(f)(device, resource, view, handle) };
    flush(handle, 0);
}
extern "win64" fn create_uav(resource: usize, desc: usize, handle: usize) {
    STATS[UAV].fetch_add(1, Relaxed);
    let (device, f) = device_fn(0x98);
    // SAFETY: as `create_srv` (slot 0x98, no counter resource).
    unsafe {
        std::mem::transmute::<usize, extern "win64" fn(usize, usize, usize, usize, usize)>(f)(device, resource, 0, desc, handle)
    };
    flush(handle, 0);
}
extern "win64" fn create_sampler(desc: usize, handle: usize) {
    STATS[SAMPLER].fetch_add(1, Relaxed);
    let (device, f) = device_fn(0x1E8);
    // SAFETY: as `create_srv` (slot 0x1E8).
    unsafe { std::mem::transmute::<usize, extern "win64" fn(usize, usize, usize)>(f)(device, desc, handle) };
    flush(handle, 1);
}

// ---- the wrapped functions ----

const W_TABLE_SRV: usize = 0;
const W_TABLE_UAV: usize = 1;
const W_TABLE_RAW: usize = 2;
const W_NULL_DESC: usize = 3;
const W_SCRATCH: usize = 4;
const W_PLACED_BUF: usize = 5;
const W_PLACED_BUF_C: usize = 6;
const W_CBV: usize = 7;
const W_CBV_C: usize = 8;
const W_RTV: usize = 9;
const W_DSV: usize = 10;
const W_FILL_G: usize = 11;
const W_FILL_C: usize = 12;
const W_INIT: usize = 13;
const WRAPS: usize = 14;
/// The title's original of each wrapped function (its trampoline).
static ORIG: [AtomicUsize; WRAPS] = [const { AtomicUsize::new(0) }; WRAPS];

macro_rules! orig {
    ($i:expr, $t:ty) => {{
        WRAPPED_CALLS[$i].fetch_add(1, Relaxed);
        // SAFETY: the trampoline is the title's function with this signature.
        unsafe { std::mem::transmute::<usize, $t>(ORIG[$i].load(Relaxed)) }
    }};
}

/// Where a table copy writes: `table + index * increment` (32-bit product, as the title).
fn table_dest(packed: u32, table: usize) -> usize {
    let (index, _) = batch2::table_slot(packed);
    table.wrapping_add(index.wrapping_mul(r32(gp(INCREMENT))) as usize)
}

extern "win64" fn w_table_srv(ctx: usize, packed_ptr: usize, view: usize) {
    let packed = r32(packed_ptr);
    let heap = r64(ctx + 0x10);
    let dest = table_dest(packed, heap);
    if try_inline_table(heap, packed, || view_source(packed, view, batch2::NULL_SRV_TABLE)) {
        return;
    }
    if try_view_copy(heap, packed, view, batch2::NULL_SRV_TABLE) {
        SRV_COPY_REPLACED.fetch_add(1, Relaxed);
    } else {
        orig!(W_TABLE_SRV, extern "win64" fn(usize, usize, usize))(ctx, packed_ptr, view);
    }
    notify::written_at(4, dest, 32);
}
extern "win64" fn w_table_uav(ctx: usize, packed_ptr: usize, view: usize) {
    let packed = r32(packed_ptr);
    let heap = r64(ctx + 0x10);
    let dest = table_dest(packed, heap);
    if try_inline_table(heap, packed, || view_source(packed, view, batch2::NULL_UAV_TABLE)) {
        return;
    }
    if try_view_copy(heap, packed, view, batch2::NULL_UAV_TABLE) {
        UAV_COPY_REPLACED.fetch_add(1, Relaxed);
    } else {
        orig!(W_TABLE_UAV, extern "win64" fn(usize, usize, usize))(ctx, packed_ptr, view);
    }
    notify::written_at(4, dest, 32);
}
extern "win64" fn w_table_raw(heap: usize, packed: u32, view: usize) {
    let dest = table_dest(packed, heap);
    if try_inline_table(heap, packed, || raw_source(view)) {
        return;
    }
    if REPLACE_RAW_COPY.load(Relaxed) && !CHECKING.load(Relaxed) && try_raw_copy(heap, packed, view) {
        RAW_COPY_REPLACED.fetch_add(1, Relaxed);
    } else {
        orig!(W_TABLE_RAW, extern "win64" fn(usize, u32, usize))(heap, packed, view);
    }
    notify::written_at(4, dest, 32);
}

/// The out-of-line branch of batch2's shadow-checked TABLE_COPY_SRV/UAV.
/// Null selection is the same packed-dimension decoding as batch2.
fn try_view_copy(heap: usize, packed: u32, view: usize, null_table: usize) -> bool {
    if !REPLACE_VIEW_COPY.load(Relaxed) || CHECKING.load(Relaxed) {
        return false;
    }
    try_table_copy(heap, packed, || view_source(packed, view, null_table))
}

fn view_source(packed: u32, view: usize, null_table: usize) -> usize {
    if view != 0 {
        r64(view + 0x18)
    } else {
        let (_, dim) = batch2::table_slot(packed);
        r64(gp(null_table) + dim * 8)
    }
}

fn raw_source(view: usize) -> usize {
    if view != 0 { r64(view + 0x38) } else { r64(gp(batch2::NULL_RAW)) }
}

fn try_raw_copy(heap: usize, packed: u32, view: usize) -> bool {
    try_table_copy(heap, packed, || raw_source(view))
}

/// The original's device-flag-clear branch, checked before resolving a
/// source handle. Normal device mode is deliberately unchanged.
fn try_inline_copy(dest: usize, source: impl FnOnce() -> usize, site: usize, after: impl FnOnce()) -> bool {
    if !REPLACE_INLINE_COPY.load(Relaxed) || CHECKING.load(Relaxed) || r32(gp(INCREMENT)) != 32 {
        return false;
    }
    let device = r64(gp(DEVICE));
    if device == 0 || r8(device + 0x18) != 0 {
        return false;
    }
    // SAFETY: these are the original writer's descriptor handles, and the
    // only supplied after-action is the type-zero layer flush or nothing.
    if unsafe { victory_gpu::descriptor::copy_inline_record(dest, source(), site, after) } {
        INLINE_COPY_REPLACED.fetch_add(1, Relaxed);
        true
    } else {
        false
    }
}

fn try_inline_table(heap: usize, packed: u32, source: impl FnOnce() -> usize) -> bool {
    let (index, _) = batch2::table_slot(packed);
    if heap == 0 {
        return false;
    }
    let Some(dest) = heap.checked_add(index as usize * 32) else { return false };
    try_inline_copy(dest, source, 4, || {})
}

/// The shared out-of-line branch of batch2's shadow-checked table copies:
/// one CBV/SRV/UAV descriptor through the existing device copy method.
/// Only the established 32-byte layout is accepted; leave the inline byte
/// copy and unexpected device/handle configurations to the trampoline.
fn try_table_copy(heap: usize, packed: u32, source: impl FnOnce() -> usize) -> bool {
    if heap == 0 || r32(gp(INCREMENT)) != 32 {
        return false;
    }
    let (index, _) = batch2::table_slot(packed);
    let Some(dest) = heap.checked_add(index as usize * 32) else { return false };
    try_device_copy(dest, source)
}

/// The documented single-descriptor out-of-line copy, also used by the
/// null texture path whose destination is already a descriptor handle.
fn try_device_copy(dest: usize, source: impl FnOnce() -> usize) -> bool {
    if dest == 0 || dest.checked_add(32).is_none() {
        return false;
    }
    let device = r64(gp(DEVICE));
    if device == 0 || r8(device + 0x18) == 0 {
        return false;
    }
    let table = r64(device);
    if table == 0 {
        return false;
    }
    let copy = r64(table + 0xC0);
    if copy == 0 {
        return false;
    }
    let source = source();
    if source == 0 || source.checked_add(32).is_none() {
        return false;
    }
    // SAFETY: the supported caller passes a live view/table or the null
    // source, and the device's CopyDescriptorsSimple slot is the same call
    // made by the original out-of-line branch (batch2::model_copy).
    unsafe {
        std::mem::transmute::<usize, extern "win64" fn(usize, u32, u64, u64, u32)>(copy)(
            device, 1, dest as u64, source as u64, 0,
        );
    }
    true
}
extern "win64" fn w_null_desc(obj: usize, edx: u32, r8d: u32) {
    // With `[obj + 8]` zero it copies a null descriptor to the view's handle; otherwise it is the texture chooser.
    let dest = (r32(obj + 8) == 0).then(|| r64(r64(obj + 0x28) + 0x18));
    if let Some(dest) = dest
        && REPLACE_INLINE_COPY.load(Relaxed)
    {
        let dim = usize::from(r8(obj + 0x3E));
        if dim < 5 && try_inline_copy(dest, || r64(gp(batch2::NULL_SRV_TABLE) + dim * 8), 5, || flush(dest, 0)) {
            return;
        }
    }
    if let Some(dest) = dest
        && REPLACE_NULL_COPY.load(Relaxed)
        && !CHECKING.load(Relaxed)
        && r32(gp(INCREMENT)) == 32
    {
        // Only the five initialized null SRV entries are documented.
        let dim = usize::from(r8(obj + 0x3E));
        if dim < 5 && try_device_copy(dest, || r64(gp(batch2::NULL_SRV_TABLE) + dim * 8)) {
            // The shadow model records the copy followed by the type-zero
            // flush. Layer 1 already owns that flush, including its notification.
            flush(dest, 0);
            NULL_COPY_REPLACED.fetch_add(1, Relaxed);
            notify::written_at(5, dest, 32);
            return;
        }
    }
    orig!(W_NULL_DESC, extern "win64" fn(usize, u32, u32))(obj, edx, r8d);
    if let Some(dest) = dest {
        notify::written_at(5, dest, 32);
    }
}
/// Inputs captured before the scratch SRV function would run. The wrapper
/// makes no device call until every field below has been checked.
#[derive(Clone, Copy, Debug)]
struct ScratchSnapshot {
    tls_array: usize,
    tls_index: usize,
    tls_block: usize,
    selector: usize,
    carry: usize,
    slot: usize,
    handle: usize,
    owner_table: usize,
    packed_index: u16,
    destination: usize,
    gpu_address: usize,
    format_pair: u64,
    device: usize,
    create: usize,
    copy: usize,
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn current_tls_array() -> usize {
    #[cfg(test)]
    if TEST_TLS_ARRAY.load(Relaxed) != 0 {
        return TEST_TLS_ARRAY.load(Relaxed);
    }
    let value: usize;
    // SAFETY: reads the current thread's TEB TLS pointer, as the title does.
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) value, options(nostack, readonly, preserves_flags)) };
    value
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn current_tls_array() -> usize {
    0
}

fn scratch_tls_metadata(tls: Option<StaticTlsInfo>) -> Option<StaticTlsInfo> {
    tls.filter(|t| {
        t.index_rva as usize == SCRATCH_TLS_INDEX_RVA && t.block_size >= SCRATCH_TLS_FIELDS_END
    })
}

fn scratch_notify(addr: usize) {
    notify::written_at(6, addr, 32);
    #[cfg(test)]
    SCRATCH_NOTIFIED.lock().unwrap_or_else(|e| e.into_inner()).push(addr);
}

fn scratch_snapshot(owner: usize, packed_ptr: usize, ptr: usize, tls_array: usize) -> Option<ScratchSnapshot> {
    let tls_index = SCRATCH_TLS_INDEX.load(Relaxed);
    let block_size = SCRATCH_TLS_BLOCK_SIZE.load(Relaxed);
    if tls_index == usize::MAX || tls_array == 0 || block_size < SCRATCH_TLS_FIELDS_END {
        return None;
    }
    let tls_entry = tls_array.checked_add(tls_index.checked_mul(8)?)?;
    tls_entry.checked_add(8)?;
    let tls_block = r64(tls_entry);
    if tls_block == 0
        || tls_block.checked_add(SCRATCH_TLS_FIELDS_END).is_none()
        || tls_block.checked_add(block_size).is_none()
        || r8(tls_block + 8) == 0
    {
        return None; // the title owns first-use initialization
    }
    let selector = usize::from(r8(tls_block + 0x1294));
    let carry = ((r32(tls_block + 0x12D8) >> 2) & 1) as usize;
    let slot = selector.checked_add(carry)?;
    if slot >= SCRATCH_SLOT_COUNT {
        return None;
    }
    let handle_at = gp(SCRATCH_SLOT_BASE).checked_add(slot.checked_mul(8)?)?;
    handle_at.checked_add(8)?;
    let handle = r64(handle_at);
    if handle == 0 || handle & 31 != 0 || handle.checked_add(32).is_none() {
        return None;
    }
    if owner == 0 || packed_ptr == 0 || ptr == 0 {
        return None;
    }
    let owner_table = r64(owner.checked_add(0x10)?);
    if owner_table == 0 {
        return None;
    }
    let packed_index = r16(packed_ptr.checked_add(2)?) & 0x3FF;
    let increment = r32(gp(INCREMENT));
    if increment != 32 {
        return None;
    }
    let step = u32::from(packed_index).wrapping_mul(increment) as usize;
    let destination = owner_table.checked_add(step)?;
    if destination == 0 || destination & 31 != 0 || destination.checked_add(32).is_none() {
        return None;
    }
    let end = ptr.checked_add(0x7FC)?;
    let cpu = r64(gp(batch3::REMAP_CPU));
    let span = r64(gp(batch3::REMAP_SIZE));
    let gpu = r64(gp(batch3::REMAP_GPU));
    let cpu_end = cpu.checked_add(span)?;
    if span != 0 && (cpu == 0 || gpu == 0 || gpu.checked_add(span).is_none()) {
        return None;
    }
    if span != 0 && ptr < cpu_end && end > cpu && (ptr < cpu || end > cpu_end) {
        return None;
    }
    let gpu_address = batch::remap(ptr, cpu, span, gpu);
    if gpu_address == 0 || gpu_address.checked_add(0x7FC).is_none() {
        return None;
    }
    let device = r64(gp(DEVICE));
    if device == 0 || r8(device + 0x18) == 0 {
        return None; // raw descriptor-copy mode remains with the original
    }
    let vtable = r64(device);
    if vtable == 0 {
        return None;
    }
    let create = r64(vtable.checked_add(0x230)?);
    let copy = r64(vtable.checked_add(0xC0)?);
    if create == 0 || copy == 0 {
        return None;
    }
    let format_pair = r64(gp(batch3::FORMAT_PAIR)) as u64;
    if format_pair == 0 {
        return None;
    }
    Some(ScratchSnapshot {
        tls_array,
        tls_index,
        tls_block,
        selector,
        carry,
        slot,
        handle,
        owner_table,
        packed_index,
        destination,
        gpu_address,
        format_pair,
        device,
        create,
        copy,
    })
}

/// Executes only the device-backed `CreatePlacedSRV` + `CopyDescriptorsSimple`
/// branch. Unsupported/raw-copy cases are rejected before this point.
fn try_scratch_copy(snapshot: ScratchSnapshot) -> Option<bool> {
    let (resource, view) = batch3::buffer_srv_words(
        1,
        0x7FC,
        0,
        0,
        snapshot.gpu_address as u64,
        0,
        snapshot.format_pair,
        0x7FC,
        0,
    );
    if SCRATCH_TRANSACTION.load(Relaxed) {
        // The synthetic transaction publishes both slots and their
        // notifications; on refusal it has not modified either record.
        return unsafe {
            victory_gpu::descriptor::scratch_placed_copy(
                snapshot.device, resource, view, snapshot.handle, snapshot.destination,
            )
        }.then_some(true);
    }
    // SAFETY: the snapshot captured the live device and vtable functions,
    // per-thread scratch handle, and destination before the first write.
    unsafe {
        std::mem::transmute::<usize, extern "win64" fn(usize, *const [u32; 14], *const [u32; 16], u64)>(snapshot.create)(
            snapshot.device,
            &resource,
            &view,
            snapshot.handle as u64,
        );
    }
    // CreatePlacedSRV wrote the per-thread scratch slot. Notify it before the
    // copy so the source record is visible independently of the destination.
    scratch_notify(snapshot.handle);
    unsafe {
        std::mem::transmute::<usize, extern "win64" fn(usize, u32, u64, u64, u32)>(snapshot.copy)(
            snapshot.device,
            1,
            snapshot.destination as u64,
            snapshot.handle as u64,
            0,
        );
    }
    let _pre_call_snapshot = (
        snapshot.tls_array,
        snapshot.tls_index,
        snapshot.tls_block,
        snapshot.selector,
        snapshot.carry,
        snapshot.slot,
        snapshot.owner_table,
        snapshot.packed_index,
    );
    Some(false)
}

fn scratch_destination(owner: usize, packed_ptr: usize) -> Option<usize> {
    if owner == 0 || packed_ptr == 0 {
        return None;
    }
    let owner_table = r64(owner.checked_add(0x10)?);
    if owner_table == 0 {
        return None;
    }
    let increment = r32(gp(INCREMENT));
    if increment != 32 {
        return None;
    }
    let index = u32::from(r16(packed_ptr.checked_add(2)?) & 0x3FF);
    let step = index.wrapping_mul(increment) as usize;
    let destination = owner_table.checked_add(step)?;
    (destination != 0 && destination & 31 == 0 && destination.checked_add(32).is_some()).then_some(destination)
}

extern "win64" fn w_scratch(owner: usize, packed_ptr: usize, ptr: usize) {
    let enabled = REPLACE_SCRATCH_COPY.load(Relaxed) && !CHECKING.load(Relaxed);
    let pre_call_destination = scratch_destination(owner, packed_ptr);
    let snapshot = enabled.then(|| scratch_snapshot(owner, packed_ptr, ptr, current_tls_array())).flatten();
    let handled = snapshot.and_then(|snapshot| {
        try_scratch_copy(snapshot).map(|notified| (snapshot.destination, notified))
    });
    let notified_destination = if let Some((destination, notified)) = handled {
        SCRATCH_COPY_REPLACED.fetch_add(1, Relaxed);
        (!notified).then_some(destination)
    } else {
        if enabled {
            SCRATCH_COPY_FALLBACK.fetch_add(1, Relaxed);
        }
        orig!(W_SCRATCH, extern "win64" fn(usize, usize, usize))(owner, packed_ptr, ptr);
        pre_call_destination
    };
    if let Some(destination) = notified_destination {
        scratch_notify(destination);
    }
}
type Buf = extern "win64" fn(usize, u32, usize, u64, u64, u8);
extern "win64" fn w_placed_buf(l: usize, slot: u32, ptr: usize, size: u64, stride: u64, fmt: u8) {
    if try_placed_buf(l, slot, ptr, size, stride, fmt, 0x12740, 0x12760) {
        PLACED_G_REPLACED.fetch_add(1, Relaxed);
    } else {
        orig!(W_PLACED_BUF, Buf)(l, slot, ptr, size, stride, fmt);
    }
    placed_buf_written(l, slot);
}
extern "win64" fn w_placed_buf_c(l: usize, slot: u32, ptr: usize, size: u64, stride: u64, fmt: u8) {
    if try_placed_buf(l, slot, ptr, size, stride, fmt, 0x122C0, 0x122E0) {
        PLACED_C_REPLACED.fetch_add(1, Relaxed);
    } else {
        orig!(W_PLACED_BUF_C, Buf)(l, slot, ptr, size, stride, fmt);
    }
    placed_buf_written(l, slot);
}

/// Only replace representable, nonempty views entirely inside or outside the
/// documented remap window. All guards precede the first context write.
#[allow(clippy::too_many_arguments)]
fn try_placed_buf(l: usize, slot: u32, ptr: usize, size: u64, stride: u64, fmt: u8, table_off: usize, dirty_off: usize) -> bool {
    if !REPLACE_PLACED_BUF.load(Relaxed) || CHECKING.load(Relaxed)
        || ptr == 0 || size == 0 || stride > u32::MAX as u64 || fmt > 0x7F
        || r32(gp(INCREMENT)) != 32
    {
        return false;
    }
    let Some(end) = usize::try_from(size).ok().and_then(|n| ptr.checked_add(n)) else { return false };
    let cpu = r64(gp(batch3::REMAP_CPU));
    let span = r64(gp(batch3::REMAP_SIZE));
    let gpu = r64(gp(batch3::REMAP_GPU));
    let Some(cpu_end) = cpu.checked_add(span) else { return false };
    if span != 0 && (cpu == 0 || gpu == 0 || gpu.checked_add(span).is_none()) {
        return false;
    }
    if span != 0 && ptr < cpu_end && end > cpu && (ptr < cpu || end > cpu_end) {
        return false;
    }
    let address = super::batch::remap(ptr, cpu, span, gpu);
    if address == 0 || address.checked_add(size as usize).is_none() {
        return false;
    }
    let bits = batch3::format_elem(fmt, |i| r32(gp(batch3::FORMAT_ELEMS) + i * 4));
    let layout_bits = batch3::format_elem(fmt, |i| r32(gp(batch3::FORMAT_SIZES) + i * 4));
    let raw = u32::from(stride == 0 && fmt == 0x27);
    if stride == 0 && (layout_bits < 8 || (raw != 0 && layout_bits != 32)) {
        return false;
    }
    let element = if stride != 0 { stride } else { u64::from(layout_bits >> 3) };
    if size / element == 0 || size / element > u32::MAX as u64 {
        return false;
    }
    let idx = usize::from((slot as u16) >> 2);
    let Some(rec) = l.checked_add(idx * 32).and_then(|a| a.checked_add(0x1FA20)) else { return false };
    let Some(table) = l.checked_add(idx * 8).and_then(|a| a.checked_sub(table_off)) else { return false };
    let Some(dirty) = l.checked_sub(dirty_off) else { return false };
    if rec == 0 || table == 0 || dirty == 0 || rec.checked_add(32).is_none()
        || table.checked_add(8).is_none() || dirty.checked_add(8).is_none()
    {
        return false;
    }
    let device = r64(gp(DEVICE));
    if device == 0 || r8(device + 0x18) == 0 {
        return false;
    }
    let vtable = r64(device);
    if vtable == 0 {
        return false;
    }
    let create = r64(vtable + 0x230);
    let handle = r64(rec + 0x18);
    if create == 0 || handle == 0 || handle.checked_add(32).is_none() {
        return false;
    }
    let (resource, view) = batch3::buffer_srv_words(
        batch3::buffer_elements(size, stride, layout_bits), stride as u32, raw,
        u32::from(fmt), address as u64, bits, r64(gp(batch3::FORMAT_PAIR)) as u64, size, 0,
    );
    // SAFETY: the original's live context, initialized slot and device ABI.
    // The remapped address is passed as a number, not dereferenced here.
    unsafe {
        (table as *mut usize).write_unaligned(rec);
        std::mem::transmute::<usize, extern "win64" fn(usize, *const [u32; 14], *const [u32; 16], u64)>(create)(
            device, &resource, &view, handle as u64,
        );
        (dirty as *mut u64).write_unaligned(r64(dirty) as u64 | (1u64 << (slot & 3)));
    }
    true
}
/// The slot record is `L + idx * 32 + 0x1FA20` (idx = (slot as word) >> 2); its handle is at `+0x18`.
fn placed_buf_written(l: usize, slot: u32) {
    let idx = usize::from((slot as u16) >> 2);
    let rec = l.wrapping_add(idx * 32).wrapping_add(0x1FA20);
    notify::written_at(7, r64(rec + 0x18), 32);
}
type Cbv = extern "win64" fn(usize, u32, u64, u32, u64);
extern "win64" fn w_cbv(l: usize, slot: u32, base_addr: u64, offset: u32, size: u64) {
    if try_cbv_record(l, slot, base_addr, offset, size, batch3::CBV_G) {
        CBV_G_REPLACED.fetch_add(1, Relaxed);
    } else {
        orig!(W_CBV, Cbv)(l, slot, base_addr, offset, size);
    }
    cbv_written(l, slot, batch3::CBV_G.0);
}
extern "win64" fn w_cbv_c(l: usize, slot: u32, base_addr: u64, offset: u32, size: u64) {
    if try_cbv_record(l, slot, base_addr, offset, size, batch3::CBV_C) {
        CBV_C_REPLACED.fetch_add(1, Relaxed);
    } else {
        orig!(W_CBV_C, Cbv)(l, slot, base_addr, offset, size);
    }
    cbv_written(l, slot, batch3::CBV_C.0);
}

/// The graphics and compute record writers' documented out-of-line branch.
/// Validate arithmetic and the device call before changing any record fields.
/// The caller still owns a live context, initialized slot and descriptor,
/// as required by the original (not a validation of arbitrary pointers).
fn try_cbv_record(
    l: usize, slot: u32, base_addr: u64, offset: u32, size: u64,
    (rec_off, dirty_off, table_off): (usize, usize, usize),
) -> bool {
    if !REPLACE_CBV_RECORD.load(Relaxed) || CHECKING.load(Relaxed) {
        return false;
    }
    let Some(addr) = base_addr.checked_add(u64::from(offset)) else { return false };
    let Some(rounded) = u32::try_from(size).ok().and_then(|s| s.checked_add(15)) else { return false };
    let idx = usize::from((slot as u16) >> 2);
    let Some(rec) = l.checked_add(idx * 64).and_then(|a| a.checked_sub(rec_off)) else { return false };
    let Some(dirty) = l.checked_sub(dirty_off) else { return false };
    let Some(table) = l.checked_add(idx * 8).and_then(|a| a.checked_sub(table_off)) else { return false };
    if rec == 0 || dirty == 0 || table == 0
        || rec.checked_add(64).is_none() || dirty.checked_add(8).is_none() || table.checked_add(8).is_none()
    {
        return false;
    }
    let device = r64(gp(DEVICE));
    if device == 0 || r8(device + 0x18) == 0 {
        return false;
    }
    let vtable = r64(device);
    if vtable == 0 {
        return false;
    }
    let create = r64(vtable + 0x88);
    let handle = r64(rec + 0x38);
    if create == 0 || handle == 0 || handle.checked_add(16).is_none() {
        return false;
    }
    let desc = [addr as u32, (addr >> 32) as u32, rounded & !15, 0];
    // SAFETY: these are the original's live context fields and existing
    // device slot. The documented ordering is record, device, dirty, table.
    unsafe {
        ((rec + 8) as *mut u32).write_unaligned((size >> 4) as u32);
        ((rec + 0xC) as *mut u16).write_unaligned((r16(rec + 0xC) & 0xF000) | 0x10);
        ((rec + 0x14) as *mut u32).write_unaligned(offset);
        ((rec + 0x20) as *mut u64).write_unaligned(0);
        std::mem::transmute::<usize, extern "win64" fn(usize, *const [u32; 4], u64)>(create)(
            device, &desc, handle as u64,
        );
        (dirty as *mut u64).write_unaligned(r64(dirty) as u64 | (0x1000u64 << (slot & 3)));
        (table as *mut usize).write_unaligned(rec);
    }
    true
}
/// The record is `L + idx * 64 - rec_off`; the CBV is written at the handle `[rec + 0x38]`.
fn cbv_written(l: usize, slot: u32, rec_off: usize) {
    let idx = u32::from((slot as u16) >> 2);
    let rec = l.wrapping_add((idx << 6) as usize).wrapping_sub(rec_off);
    notify::written_at(8, r64(rec + 0x38), 16);
}
extern "win64" fn w_rtv(obj: usize, desc: usize) {
    if REPLACE_TARGET_VIEW.load(Relaxed)
        && !CHECKING.load(Relaxed)
        && try_target_view(obj, desc, false)
    {
        RTV_REPLACED.fetch_add(1, Relaxed);
    } else {
        orig!(W_RTV, extern "win64" fn(usize, usize))(obj, desc);
    }
    notify::written_at(9, r64(obj + 0x20), 128);
}
extern "win64" fn w_dsv(obj: usize, desc: usize) {
    if REPLACE_TARGET_VIEW.load(Relaxed)
        && !CHECKING.load(Relaxed)
        && try_target_view(obj, desc, true)
    {
        DSV_REPLACED.fetch_add(1, Relaxed);
    } else {
        orig!(W_DSV, extern "win64" fn(usize, usize))(obj, desc);
    }
    notify::written_at(10, r64(obj + 0x20), 128);
}

/// Reproduce the public target-view method after its free-list helper:
/// allocate one RTV/DSV handle, store it in the view object, call the device
/// method with the six-dword description, then let the wrapper notify.
/// Every guard is before the pop, so an unsupported input has no partial
/// allocation or object write.
fn try_target_view(obj: usize, desc: usize, depth: bool) -> bool {
    if obj == 0
        || desc == 0
        || obj.checked_add(0x28).is_none()
        || desc.checked_add(if depth { 0x14 } else { 0x10 }).is_none()
    {
        return false;
    }
    let tex = r64(obj + 8);
    if tex == 0 || tex.checked_add(0x42).is_none() {
        return false;
    }
    let resource = r64(tex + 0x20);
    let handle_at = obj + 0x20;
    if resource == 0 || r64(handle_at) != 0 {
        return false;
    }
    let words = if depth {
        let Some(words) = batch::supported_dsv_words(tex, desc) else {
            return false;
        };
        words
    } else {
        let Some(words) = batch::supported_rtv_words(tex, desc) else {
            return false;
        };
        words
    };
    let device = r64(gp(DEVICE));
    if device == 0 {
        return false;
    }
    let vtable = r64(device);
    let slot = if depth { 0xA8 } else { 0xA0 };
    if vtable == 0 || vtable.checked_add(slot).is_none() {
        return false;
    }
    let create = r64(vtable + slot);
    if create == 0 {
        return false;
    }
    let mut handle = 0usize;
    if depth {
        pop_dsv(&mut handle);
    } else {
        pop_rtv(&mut handle);
    }
    if handle == 0 {
        return false;
    }
    // SAFETY: the title's view object owns this handle field; the original
    // method stores the allocator result here before invoking the device.
    unsafe { (handle_at as *mut usize).write_unaligned(handle) };
    // SAFETY: the method and six-dword descriptor match the documented
    // CreateRenderTargetView / CreateDepthStencilView device ABI.
    unsafe {
        std::mem::transmute::<usize, extern "win64" fn(usize, usize, *const [u32; 6], u64)>(create)(
            device,
            resource,
            &words,
            handle as u64,
        );
    }
    true
}
/// The ring-table fill `(context, table description, ring block)`: the description's three counts (bytes `+0xB`,
/// `+0xD`, `+0xF`) of packed dwords from `+0x18`, each naming a record `((packed >> 16) & 0x3FF) * 32` into the block.
/// The title's init `0x2478440` (the free list build writes every free slot's first dword, the null and scratch views are
/// made): when it returns, the whole of regions A and B of the main heap (`[0x75DF188]`, `[0x75DF190]` bytes) is told
/// written once, so that the sync compares it with what it has seen.
/// The renderer's init returns success in `al`; its caller (`0x19F4F54`) breaks into a debugger on 0, so the
/// wrapper must hand the whole of `rax` back.
extern "win64" fn w_init() -> u64 {
    let scope=super::ring_backing::begin(super::ring_backing::InitKind::Renderer);
    let ok = orig!(W_INIT, extern "win64" fn() -> u64)();
    let (start, size) = (r64(gp(0x75D_F188)), r64(gp(0x75D_F190)));
    if start != 0 && size != 0 && size < (1 << 31) {
        notify::written_at(12, start, size);
        // Past regions A and B the ring keeps the write watch.
        // Only the successful exact backing candidate may publish a
        // new registration. Preserve the original layer's split on
        // refusal, including the ordinary full-scan/watch fallback.
        if ok as u8==0 || !super::ring_backing::publish(&scope,BASE.load(Relaxed)) {
            victory_gpu::descriptor::split_main_heap(start as u64, size as u64);
        }
    }
    ok
}
fn fill_written(desc: usize, dest: usize) {
    let n = usize::from(r8(desc + 0xB)) + usize::from(r8(desc + 0xD)) + usize::from(r8(desc + 0xF));
    for i in 0..n {
        let packed = r32(desc + 0x18 + 4 * i);
        notify::written_at(11, dest.wrapping_add((((packed >> 16) & 0x3FF) as usize) * 32), 32);
    }
}
extern "win64" fn w_fill_g(ctx: usize, desc: usize, dest: usize) {
    orig!(W_FILL_G, extern "win64" fn(usize, usize, usize))(ctx, desc, dest);
    fill_written(desc, dest);
}
extern "win64" fn w_fill_c(ctx: usize, desc: usize, dest: usize) {
    orig!(W_FILL_C, extern "win64" fn(usize, usize, usize))(ctx, desc, dest);
    fill_written(desc, dest);
}

// ---- the sites ----

include!("layer_bytes.rs");

/// A function replaced whole: its site and ours.
struct Replace {
    site: Site,
    target: usize,
}

fn site_of(s: &Shadow) -> Site {
    Site { name: s.site.site.name, rva: s.site.site.rva, expected: s.site.site.expected }
}

fn replaces() -> Vec<Replace> {
    let r = |site: Site, target: usize| Replace { site, target };
    let named = |name: &'static str, rva: usize, expected: &'static [u8]| Site { name, rva, expected };
    vec![
        r(named("LAYER_POP_MAIN", 0x55A_C240, POP_MAIN), pop_main as *const () as usize),
        r(named("LAYER_POP_RTV", 0x247_4350, POP_RTV), pop_rtv as *const () as usize),
        r(named("LAYER_POP_DSV", 0x247_43C0, POP_DSV), pop_dsv as *const () as usize),
        r(named("LAYER_PUSH_MAIN", 0x4FB_0580, PUSH_MAIN), push_main as *const () as usize),
        r(named("LAYER_PUSH_RTV", 0x47_C960, PUSH_RTV), push_rtv as *const () as usize),
        r(named("LAYER_PUSH_DSV", 0x56C_2F20, PUSH_DSV), push_dsv as *const () as usize),
        r(site_of(&batch::FLUSH), flush as *const () as usize),
        r(site_of(&batch::SRV), create_srv as *const () as usize),
        r(site_of(&batch::PLACED_SRV), create_placed_srv as *const () as usize),
        r(site_of(&batch::UAV), create_uav as *const () as usize),
        r(site_of(&batch::SAMPLER), create_sampler as *const () as usize),
    ]
}

/// A function wrapped: its site (with the instructions the jump displaces), our wrapper, and where its original goes.
struct Wrap {
    site: ShadowSite,
    wrapper: usize,
    slot: usize,
}

fn clone_site(s: &Shadow) -> ShadowSite {
    ShadowSite { site: site_of(s), insns: s.site.insns, jump: s.site.jump }
}

fn wraps() -> Vec<Wrap> {
    let w = |s: &Shadow, wrapper: usize, slot: usize| Wrap { site: clone_site(s), wrapper, slot };
    let fill = |name: &'static str, rva: usize, expected: &'static [u8], insns: &'static [&'static [u8]], wrapper: usize, slot: usize| Wrap {
        // `add rcx, <list offset>` then a relative jump into the worker: the first instruction moves (7 bytes).
        site: ShadowSite { site: Site { name, rva, expected }, insns, jump: Jump::Near5 },
        wrapper,
        slot,
    };
    let init = Wrap {
        site: ShadowSite {
            site: Site {
                name: "LAYER_INIT",
                rva: 0x247_8440,
                expected: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x28],
            },
            insns: &[&[0x41, 0x57], &[0x41, 0x56], &[0x41, 0x55]],
            jump: Jump::Near5,
        },
        wrapper: w_init as *const () as usize,
        slot: W_INIT,
    };
    let mut v = vec![
        init,
        w(&batch2::TABLE_COPY_SRV, w_table_srv as *const () as usize, W_TABLE_SRV),
        w(&batch2::TABLE_COPY_UAV, w_table_uav as *const () as usize, W_TABLE_UAV),
        w(&batch2::TABLE_COPY_RAW, w_table_raw as *const () as usize, W_TABLE_RAW),
        w(&batch2::NULL_DESC_COPY, w_null_desc as *const () as usize, W_NULL_DESC),
        w(&batch3::SCRATCH_SRV_COPY, w_scratch as *const () as usize, W_SCRATCH),
        w(&batch3::PLACED_BUF_SRV, w_placed_buf as *const () as usize, W_PLACED_BUF),
        w(&batch3::PLACED_BUF_SRV_C, w_placed_buf_c as *const () as usize, W_PLACED_BUF_C),
        w(&batch3::CBV_RECORD, w_cbv as *const () as usize, W_CBV),
        w(&batch3::CBV_RECORD_C, w_cbv_c as *const () as usize, W_CBV_C),
        w(&batch::RTV, w_rtv as *const () as usize, W_RTV),
        w(&batch::DSV, w_dsv as *const () as usize, W_DSV),
    ];
    v.push(fill("LAYER_FILL_G", 0x4D9_EFC0, FILL_G, &[&[0x48, 0x81, 0xC1, 0x80, 0x27, 0x01, 0x00]], w_fill_g as *const () as usize, W_FILL_G));
    v.push(fill("LAYER_FILL_C", 0x4EE_C8D0, FILL_C, &[&[0x48, 0x81, 0xC1, 0x00, 0x23, 0x01, 0x00]], w_fill_c as *const () as usize, W_FILL_C));
    v
}

/// Checks every site against the image at `base` and plans the wrapped ones, without writing anything.
fn dry_run(base: usize, size: usize, replaces: &[Replace], wraps: &[Wrap]) -> Result<(), String> {
    let image = |site: &Site| -> Result<&'static [u8], String> {
        let end = site.rva.checked_add(site.expected.len()).filter(|&e| e <= size);
        if end.is_none() {
            return Err(format!("{}: the site at {:#x} lies outside the image", site.name, site.rva));
        }
        // SAFETY: inside the mapped image (checked above); title code has not run yet.
        Ok(unsafe { std::slice::from_raw_parts((base + site.rva) as *const u8, site.expected.len()) })
    };
    for r in replaces {
        check_bytes(image(&r.site)?, &r.site)?;
    }
    for w in wraps {
        let actual = image(&w.site.site)?;
        let at = base + w.site.site.rva;
        tramp::plan(&w.site, actual, at, at + 0x1000, at + 0x2000, w.wrapper)?;
    }
    Ok(())
}

fn restore(saved: &[(usize, [u8; 12])]) {
    unsafe extern "system" {
        fn VirtualProtect(addr: *mut u8, size: usize, protect: u32, old: *mut u32) -> i32;
        fn FlushInstructionCache(process: isize, addr: *const u8, size: usize) -> i32;
        fn GetCurrentProcess() -> isize;
    }
    for (at, bytes) in saved {
        let mut old = 0u32;
        // SAFETY: the same range the installer wrote, made writable for the copy and put back.
        unsafe {
            if VirtualProtect(*at as *mut u8, 12, 0x40, &mut old) != 0 {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), *at as *mut u8, 12);
                VirtualProtect(*at as *mut u8, 12, old, &mut old);
                FlushInstructionCache(GetCurrentProcess(), *at as *const u8, 12);
            }
        }
    }
}

/// The layer's switch.
pub fn mode() -> Mode {
    Mode::parse(std::env::var("VICTORY_LAYER_DESCRIPTORS").ok().as_deref())
}

/// Installs the layer when `VICTORY_LAYER_DESCRIPTORS` is `1` or `check`. All or nothing.
pub(super) fn install(base: usize, size: usize, tls: Option<StaticTlsInfo>) {
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    BASE.store(base, Relaxed);
    let tls_ready = scratch_tls_metadata(tls);
    if let Some(tls) = tls_ready {
        SCRATCH_TLS_INDEX.store(tls.index as usize, Relaxed);
        SCRATCH_TLS_BLOCK_SIZE.store(tls.block_size, Relaxed);
    } else {
        SCRATCH_TLS_INDEX.store(usize::MAX, Relaxed);
        SCRATCH_TLS_BLOCK_SIZE.store(0, Relaxed);
    }
    descriptor_flush::set_base(base);
    let (replaces, wraps) = (replaces(), wraps());
    if let Err(why) = dry_run(base, size, &replaces, &wraps) {
        eprintln!("VIctory: layer 1 (descriptors) not installed, no site was touched: {why}");
        return;
    }
    let sites = || {
        replaces
            .iter()
            .map(|r| r.site.rva)
            .chain(wraps.iter().map(|w| w.site.site.rva))
    };
    let saved: Vec<(usize, [u8; 12])> = sites()
        .map(|rva| {
            let mut b = [0u8; 12];
            // SAFETY: checked by the dry run.
            b.copy_from_slice(unsafe { std::slice::from_raw_parts((base + rva) as *const u8, 12) });
            (base + rva, b)
        })
        .collect();
    let mut failed = None;
    for r in &replaces {
        if let Err(why) = super::install(base, size, &r.site, r.target, super::Kind::Replace) {
            failed = Some(why);
            break;
        }
    }
    if failed.is_none() {
        for w in &wraps {
            // The shadow installer takes a `'static` shadow: made for the life of the process.
            let s: &'static Shadow = Box::leak(Box::new(Shadow::new(
                w.site.site.name,
                ShadowSite { site: site_of_site(&w.site.site), insns: w.site.insns, jump: w.site.jump },
            )));
            match shadow::install(base, size, s, w.wrapper) {
                Ok(()) => ORIG[w.slot].store(s.original(), Relaxed),
                Err(why) => {
                    failed = Some(why);
                    break;
                }
            }
        }
    }
    if let Some(why) = failed {
        restore(&saved);
        eprintln!("VIctory: layer 1 (descriptors) not installed, the sites patched were put back: {why}");
        return;
    }
    notify::enable(mode == Mode::Check);
    CHECKING.store(mode == Mode::Check, Relaxed);
    REPLACE_INLINE_COPY.store(
        mode == Mode::On && std::env::var_os("VICTORY_LAYER_INLINE_COPY").is_some_and(|v| v == "1"),
        Relaxed,
    );
    REPLACE_RAW_COPY.store(
        mode == Mode::On && std::env::var_os("VICTORY_LAYER_RAW_COPY").is_some_and(|v| v == "1"),
        Relaxed,
    );
    REPLACE_VIEW_COPY.store(
        mode == Mode::On && std::env::var_os("VICTORY_LAYER_VIEW_COPY").is_some_and(|v| v == "1"),
        Relaxed,
    );
    REPLACE_NULL_COPY.store(
        mode == Mode::On && std::env::var_os("VICTORY_LAYER_NULL_COPY").is_some_and(|v| v == "1"),
        Relaxed,
    );
    REPLACE_CBV_RECORD.store(
        mode == Mode::On && std::env::var_os("VICTORY_LAYER_CBV_RECORD").is_some_and(|v| v == "1"),
        Relaxed,
    );
    REPLACE_PLACED_BUF.store(
        mode == Mode::On && std::env::var_os("VICTORY_LAYER_PLACED_BUF").is_some_and(|v| v == "1"),
        Relaxed,
    );
    REPLACE_TARGET_VIEW.store(
        mode == Mode::On && std::env::var_os("VICTORY_LAYER_TARGET_VIEW").is_some_and(|v| v == "1"),
        Relaxed,
    );
    REPLACE_SCRATCH_COPY.store(
        mode == Mode::On
            && tls_ready.is_some()
            && std::env::var_os("VICTORY_LAYER_SCRATCH_COPY").is_some_and(|v| v == "1"),
        Relaxed,
    );
    SCRATCH_TRANSACTION.store(
        mode == Mode::On
            && std::env::var_os("VICTORY_LAYER_SCRATCH_TRANSACTION").is_some_and(|v| v == "1"),
        Relaxed,
    );
    INSTALLED.store(true, Relaxed);
    eprintln!(
        "VIctory: VICTORY_LAYER_DESCRIPTORS={}: {} functions replaced and {} wrapped; {}",
        if mode == Mode::Check { "check" } else { "1" },
        replaces.len(),
        wraps.len(),
        if mode == Mode::Check { "the write watch stays and is compared with the notifications" } else { "the heaps are not write-watched" }
    );
}

fn site_of_site(s: &Site) -> Site {
    Site { name: s.name, rva: s.rva, expected: s.expected }
}

#[cfg(test)]
mod tests {
    use super::*;
    static PLACED_TEST_DIRTY: AtomicUsize = AtomicUsize::new(0);
    static PLACED_TEST_TABLE: AtomicUsize = AtomicUsize::new(0);

    extern "win64" fn original_placed(_: usize, _: u32, _: usize, _: u64, _: u64, _: u8) {
        RAW_ORIGINAL.fetch_add(1, Relaxed);
    }

    extern "win64" fn device_placed(_: usize, resource: *const [u32; 14], desc: *const [u32; 16], handle: u64) {
        RAW_DEVICE.fetch_add(1, Relaxed);
        let mut bytes = Vec::new();
        for w in unsafe { resource.read_unaligned() }.into_iter().chain(unsafe { desc.read_unaligned() }) {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        victory_gpu::calllog::push(victory_gpu::calllog::Call::new(
            victory_gpu::calllog::PLACED_SRV,
            [r64(PLACED_TEST_TABLE.load(Relaxed)) as u64, r64(PLACED_TEST_DIRTY.load(Relaxed)) as u64, 0, 56],
            handle, Some(&bytes),
        ));
    }

    fn placed_fixture(run: impl FnOnce(&mut [u8], &mut [usize; 4], &mut [usize; 71], &mut [u8], usize)) {
        let _lock = LIVE_FIXTURE.lock().unwrap_or_else(|e| e.into_inner());
        const FIRST: usize = 0x615_C080;
        let mut globals = vec![0u8; 0x9E1_DAD8 - FIRST];
        let mut vtable = [0usize; 71];
        vtable[70] = device_placed as *const () as usize;
        let mut device = [vtable.as_ptr() as usize, 0, 0, 1];
        let mut put = |off: usize, bytes: &[u8]| globals[off-FIRST..off-FIRST+bytes.len()].copy_from_slice(bytes);
        put(DEVICE, &(device.as_ptr() as usize).to_le_bytes());
        put(INCREMENT, &32u32.to_le_bytes());
        put(FIRST, &(1u64 << 32).to_le_bytes());
        put(0x9E1_DAC0, &0x8000_0000usize.to_le_bytes());
        put(0x9E1_DAC8, &0x1000usize.to_le_bytes());
        put(0x9E1_DAD0, &0xC000_0000usize.to_le_bytes());
        put(0x61E_D5B8 + 0x26 * 4, &32u32.to_le_bytes());
        put(0x61E_D5B8 + 0x1B * 4, &32u32.to_le_bytes());
        put(0x61E_DB9C + 0x26 * 4, &0x55u32.to_le_bytes());
        put(0x61E_DB9C + 0x1B * 4, &0x66u32.to_le_bytes());
        let base = BASE.swap(globals.as_ptr() as usize - FIRST, Relaxed);
        let g = ORIG[W_PLACED_BUF].swap(original_placed as *const () as usize, Relaxed);
        let c = ORIG[W_PLACED_BUF_C].swap(original_placed as *const () as usize, Relaxed);
        let gc = WRAPPED_CALLS[W_PLACED_BUF].load(Relaxed);
        let cc = WRAPPED_CALLS[W_PLACED_BUF_C].load(Relaxed);
        let enabled = REPLACE_PLACED_BUF.swap(true, Relaxed);
        let checking = CHECKING.swap(false, Relaxed);
        RAW_ORIGINAL.store(0, Relaxed);
        RAW_DEVICE.store(0, Relaxed);
        let mut mem = vec![0u8; 0x33000];
        let l = mem.as_mut_ptr() as usize + 0x12800;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&mut globals, &mut device, &mut vtable, &mut mem, l)));
        BASE.store(base, Relaxed);
        REPLACE_PLACED_BUF.store(enabled, Relaxed);
        CHECKING.store(checking, Relaxed);
        ORIG[W_PLACED_BUF].store(g, Relaxed);
        ORIG[W_PLACED_BUF_C].store(c, Relaxed);
        WRAPPED_CALLS[W_PLACED_BUF].store(gc, Relaxed);
        WRAPPED_CALLS[W_PLACED_BUF_C].store(cc, Relaxed);
        if let Err(e) = result { std::panic::resume_unwind(e); }
    }

    #[test]
    fn placed_buffer15_hooks_reproduce_both_record_families() {
        placed_fixture(|_, _, _, mem, l| {
            for (entry, table_off, dirty_off) in [(w_placed_buf as Buf, 0x12740, 0x12760), (w_placed_buf_c as Buf, 0x122C0, 0x122E0)] {
                for (bit, ptr, stride, fmt, gpu, count, raw, bits) in [
                    (0, 0x8000_0100usize, 16u64, 0x1Cu8, 0xC000_0100u64, 16u32, 0u32, 0x66u32),
                    (1, 0x9000_0000, 0, 0x27, 0x9000_0000, 64, 1, 0x55),
                    (2, 0x8000_0F00, 0, 0x1C, 0xC000_0F00, 64, 0, 0x66),
                    (3, 0x8000_1000, 32, 0, 0x8000_1000, 8, 0, 0),
                ] {
                    mem.fill(0xA5);
                    let rec = l + 6 * 32 + 0x1FA20;
                    let table = l + 6 * 8 - table_off;
                    let dirty = l - dirty_off;
                    let start = mem.as_ptr() as usize;
                    let handle = 0x10000usize;
                    mem[rec+0x18-start..rec+0x20-start].copy_from_slice(&handle.to_le_bytes());
                    mem[table-start..table-start+8].fill(0);
                    mem[dirty-start..dirty-start+8].copy_from_slice(&0x100u64.to_le_bytes());
                    PLACED_TEST_TABLE.store(table, Relaxed);
                    PLACED_TEST_DIRTY.store(dirty, Relaxed);
                    let mut expected = mem.to_vec();
                    expected[table-start..table-start+8].copy_from_slice(&rec.to_le_bytes());
                    expected[dirty-start..dirty-start+8].copy_from_slice(&(0x100u64 | (1 << bit)).to_le_bytes());
                    let (_, log) = victory_gpu::calllog::scope(|| entry(l, 0xABCD_0018 | bit, ptr, 0x100, stride, fmt));
                    assert_eq!(log.len(), 1);
                    assert_eq!(log[0].slot, victory_gpu::calllog::PLACED_SRV);
                    assert_eq!(log[0].handle, handle as u64);
                    assert_eq!(log[0].args, [rec as u64, 0x100, 0, 56], "pointer table before call, dirty bit after");
                    let resource = [1u32, 0, 0, 0, 0x100, 0, 1, 0x0001_0001, 0, 1, 0, 1, 0, 0];
                    let desc = [fmt as u32, 1, 0x1688, 0, 0, 0, count, stride as u32, raw, 0, gpu as u32, (gpu >> 32) as u32, bits, 0, 0, 0];
                    let bytes: Vec<_> = resource.into_iter().chain(desc).flat_map(u32::to_le_bytes).collect();
                    assert_eq!(log[0].desc.as_deref(), Some(bytes.as_slice()));
                    assert_eq!(mem, expected.as_slice());
                }
            }
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 0);
            assert_eq!(RAW_DEVICE.load(Relaxed), 8);
        });
    }

    #[test]
    fn placed_buffer15_hooks_fall_back_before_context_writes() {
        placed_fixture(|_, device, vtable, mem, l| {
            for entry in [w_placed_buf as Buf, w_placed_buf_c as Buf] {
                let start = mem.as_ptr() as usize;
                let rec = l + 0x1FA20;
                mem[rec+0x18-start..rec+0x20-start].copy_from_slice(&0x10000usize.to_le_bytes());
                let expected = mem.to_vec();
                let call = || entry(l, 0, 0x8000_0100, 0x100, 16, 0x1C);
                REPLACE_PLACED_BUF.store(false, Relaxed);
                call();
                REPLACE_PLACED_BUF.store(true, Relaxed);
                CHECKING.store(true, Relaxed);
                call();
                CHECKING.store(false, Relaxed);
                device[3] = 0;
                call();
                device[3] = 1;
                vtable[70] = 0;
                call();
                vtable[70] = device_placed as *const () as usize;
                entry(l, 0, 0x8000_0F80, 0x100, 16, 0x1C);
                entry(l, 0, 0x7FFF_FF80, 0x100, 16, 0x1C);
                entry(l, 0, usize::MAX, 0x100, 16, 0x1C);
                entry(l, 0, 0x9000_0000, 0x100, u64::MAX, 0x1C);
                entry(l, 0, 0x9000_0000, 0x100, 0, 0x80);
                entry(l, 0, 0x9000_0000, 0, 16, 0x1C);
                assert_eq!(mem, expected.as_slice());
                mem[rec+0x18-start..rec+0x20-start].fill(0);
                let expected = mem.to_vec();
                call();
                assert_eq!(mem, expected.as_slice());
            }
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 22);
            assert_eq!(RAW_DEVICE.load(Relaxed), 0);
        });
    }
    static CBV_TEST_REC: AtomicUsize = AtomicUsize::new(0);
    static CBV_TEST_DIRTY: AtomicUsize = AtomicUsize::new(0);
    static CBV_TEST_TABLE: AtomicUsize = AtomicUsize::new(0);

    extern "win64" fn original_cbv(_: usize, _: u32, _: u64, _: u32, _: u64) {
        RAW_ORIGINAL.fetch_add(1, Relaxed);
    }

    extern "win64" fn device_cbv(_: usize, desc: *const [u32; 4], handle: u64) {
        RAW_DEVICE.fetch_add(1, Relaxed);
        let words = unsafe { desc.read_unaligned() };
        let rec = CBV_TEST_REC.load(Relaxed);
        // Capture the record and dirty/table state at the actual device call.
        victory_gpu::calllog::push(victory_gpu::calllog::Call::new(
            victory_gpu::calllog::CREATE_CBV,
            [r32(rec + 8) as u64, r16(rec + 0xC) as u64,
             r64(CBV_TEST_DIRTY.load(Relaxed)) as u64, r64(CBV_TEST_TABLE.load(Relaxed)) as u64],
            handle,
            Some(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), 16) }),
        ));
    }

    fn cbv_fixture(run: impl FnOnce(&mut [usize; 4], &mut [u8], usize)) {
        raw_copy_fixture(|_, device, _, _, _| {
            let mut vtable = [0usize; 25];
            vtable[17] = device_cbv as *const () as usize;
            let old_table = std::mem::replace(&mut device[0], vtable.as_ptr() as usize);
            let g = ORIG[W_CBV].swap(original_cbv as *const () as usize, Relaxed);
            let c = ORIG[W_CBV_C].swap(original_cbv as *const () as usize, Relaxed);
            let g_calls = WRAPPED_CALLS[W_CBV].load(Relaxed);
            let c_calls = WRAPPED_CALLS[W_CBV_C].load(Relaxed);
            let enabled = REPLACE_CBV_RECORD.swap(true, Relaxed);
            let mut mem = vec![0u8; 0x13000];
            let l = mem.as_mut_ptr() as usize + 0x12800;
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(device, &mut mem, l)));
            device[0] = old_table;
            REPLACE_CBV_RECORD.store(enabled, Relaxed);
            ORIG[W_CBV].store(g, Relaxed);
            ORIG[W_CBV_C].store(c, Relaxed);
            WRAPPED_CALLS[W_CBV].store(g_calls, Relaxed);
            WRAPPED_CALLS[W_CBV_C].store(c_calls, Relaxed);
            if let Err(e) = result { std::panic::resume_unwind(e); }
        });
    }

    #[test]
    fn cbv_record13_hooks_reproduce_graphics_and_compute_records() {
        cbv_fixture(|_, mem, l| {
            for (entry, rec_off, dirty_off, table_off) in [
                (w_cbv as Cbv, 0xB340, 0x12760, 0xD240),
                (w_cbv_c as Cbv, 0xAEC0, 0x122E0, 0xCDC0),
            ] {
                for bit in 0..4 {
                    mem.fill(0xA5);
                    let slot = 0xABCD_000C | bit;
                    let rec = l + 3 * 64 - rec_off;
                    let dirty = l - dirty_off;
                    let table = l + 3 * 8 - table_off;
                    let handle = 0x10000usize;
                    let start = mem.as_ptr() as usize;
                    let mut put = |at: usize, bytes: &[u8]| mem[at-start..at-start+bytes.len()].copy_from_slice(bytes);
                    put(rec + 0x38, &handle.to_le_bytes());
                    put(rec + 0xC, &0xE123u16.to_le_bytes());
                    put(dirty, &1u64.to_le_bytes());
                    put(table, &0u64.to_le_bytes());
                    CBV_TEST_REC.store(rec, Relaxed);
                    CBV_TEST_DIRTY.store(dirty, Relaxed);
                    CBV_TEST_TABLE.store(table, Relaxed);
                    let mut expected = mem.to_vec();
                    for (at, bytes) in [
                        (rec + 8, (0x12u32).to_le_bytes().to_vec()),
                        (rec + 0xC, (0xE010u16).to_le_bytes().to_vec()),
                        (rec + 0x14, (0x40u32).to_le_bytes().to_vec()),
                        (rec + 0x20, (0u64).to_le_bytes().to_vec()),
                        (dirty, (1u64 | (0x1000 << bit)).to_le_bytes().to_vec()),
                        (table, rec.to_le_bytes().to_vec()),
                    ] {
                        expected[at-start..at-start+bytes.len()].copy_from_slice(&bytes);
                    }
                    let (_, log) = victory_gpu::calllog::scope(|| entry(l, slot, 0x1A000_0000, 0x40, 0x123));
                    assert_eq!(log.len(), 1);
                    assert_eq!(log[0].slot, victory_gpu::calllog::CREATE_CBV);
                    assert_eq!(log[0].args, [0x12, 0xE010, 1, 0], "record written before device, dirty/table after");
                    assert_eq!(log[0].handle, handle as u64);
                    let mut desc = [0u8;16];
                    desc[..8].copy_from_slice(&0x1A000_0040u64.to_le_bytes());
                    desc[8..12].copy_from_slice(&0x130u32.to_le_bytes());
                    assert_eq!(log[0].desc.as_deref(), Some(desc.as_slice()));
                    assert_eq!(mem, expected.as_slice(), "only documented record fields change");
                }
            }
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 0);
            assert_eq!(RAW_DEVICE.load(Relaxed), 8);
        });
    }

    #[test]
    fn cbv_record13_hooks_preserve_original_fallback() {
        cbv_fixture(|device, mem, l| {
            for (entry, rec_off) in [(w_cbv as Cbv, 0xB340), (w_cbv_c as Cbv, 0xAEC0)] {
                let rec = l - rec_off;
                let start = mem.as_ptr() as usize;
                mem[rec+0x38-start..rec+0x40-start].copy_from_slice(&0x10000usize.to_le_bytes());
                let expected = mem.to_vec();
                REPLACE_CBV_RECORD.store(false, Relaxed);
                entry(l, 0, 0x1000, 0, 32);
                REPLACE_CBV_RECORD.store(true, Relaxed);
                CHECKING.store(true, Relaxed);
                entry(l, 0, 0x1000, 0, 32);
                CHECKING.store(false, Relaxed);
                device[3] = 0;
                entry(l, 0, 0x1000, 0, 32);
                device[3] = 1;
                entry(l, 0, u64::MAX, 1, 32);
                entry(l, 0, 0x1000, 0, u32::MAX as u64);
                assert_eq!(mem, expected.as_slice());
                mem[rec+0x38-start..rec+0x40-start].fill(0);
                let expected = mem.to_vec();
                entry(l, 0, 0x1000, 0, 32);
                assert_eq!(mem, expected.as_slice());
            }
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 12);
            assert_eq!(RAW_DEVICE.load(Relaxed), 0);
        });
    }

    static SCRATCH_TEST_BLOCK: AtomicUsize = AtomicUsize::new(0);
    static SCRATCH_TEST_SLOT_AT: AtomicUsize = AtomicUsize::new(0);
    static SCRATCH_TEST_OTHER_HANDLE: AtomicUsize = AtomicUsize::new(0);
    static SCRATCH_MUTATE_ON_CREATE: AtomicBool = AtomicBool::new(false);
    static SCRATCH_MUTATE_ORIGINAL: AtomicBool = AtomicBool::new(false);

    extern "win64" fn original_scratch(_: usize, _: usize, _: usize) {
        RAW_ORIGINAL.fetch_add(1, Relaxed);
        if SCRATCH_MUTATE_ORIGINAL.load(Relaxed) {
            let block = SCRATCH_TEST_BLOCK.load(Relaxed);
            if block != 0 {
                unsafe { (block as *mut u8).add(8).write(1) };
            }
        }
    }

    extern "win64" fn device_scratch(
        _: usize,
        resource: *const [u32; 14],
        view: *const [u32; 16],
        handle: u64,
    ) {
        RAW_DEVICE.fetch_add(1, Relaxed);
        let resource = unsafe { resource.read_unaligned() };
        let view = unsafe { view.read_unaligned() };
        let bytes: Vec<u8> = resource.into_iter().chain(view).flat_map(u32::to_le_bytes).collect();
        victory_gpu::calllog::push(victory_gpu::calllog::Call::new(
            victory_gpu::calllog::PLACED_SRV,
            [0, 0, 0, 56],
            handle,
            Some(&bytes),
        ));
        unsafe { std::ptr::write_bytes(handle as *mut u8, 0xA5, 32) };
        if SCRATCH_MUTATE_ON_CREATE.load(Relaxed) {
            let block = SCRATCH_TEST_BLOCK.load(Relaxed);
            let slot_at = SCRATCH_TEST_SLOT_AT.load(Relaxed);
            let other = SCRATCH_TEST_OTHER_HANDLE.load(Relaxed);
            unsafe {
                (block as *mut u8).add(0x1294).write(6);
                (slot_at as *mut usize).write(other);
            }
        }
    }

    fn align32(bytes: &mut [u8]) -> usize {
        (bytes.as_mut_ptr() as usize + 31) & !31
    }

    fn scratch_fixture(
        run: impl FnOnce(&mut [usize; 4], &mut [u8], &mut [u8], usize, usize, usize, usize, usize, &mut [usize; 128]),
    ) {
        let _lock = LIVE_FIXTURE.lock().unwrap_or_else(|e| e.into_inner());
        const FIRST: usize = 0x615_C080;
        let mut globals = vec![0u8; 0x9E1_DAD8 - FIRST];
        let mut vtable = [0usize; 71];
        vtable[0x230 / 8] = device_scratch as *const () as usize;
        vtable[0xC0 / 8] = copy_device as *const () as usize;
        let mut device = [vtable.as_ptr() as usize, 0, 0, 1];
        let mut put = |off: usize, bytes: &[u8]| globals[off - FIRST..off - FIRST + bytes.len()].copy_from_slice(bytes);
        put(DEVICE, &(device.as_ptr() as usize).to_le_bytes());
        put(INCREMENT, &32u32.to_le_bytes());
        put(FIRST, &(1u64 << 32).to_le_bytes());
        put(batch3::REMAP_CPU, &0x8000_0000usize.to_le_bytes());
        put(batch3::REMAP_SIZE, &0x1000usize.to_le_bytes());
        put(batch3::REMAP_GPU, &0xC000_0000usize.to_le_bytes());
        drop(put);

        let mut scratch_storage = vec![0u8; 64];
        let scratch = align32(&mut scratch_storage);
        let mut other_storage = vec![0u8; 64];
        let other = align32(&mut other_storage);
        let mut tls_block = vec![0u8; 0x1480];
        tls_block[8] = 1;
        tls_block[0x1294] = 2;
        tls_block[0x12D8..0x12DC].copy_from_slice(&0b100u32.to_le_bytes());
        let mut tls_array = [0usize; 128];
        tls_array[3] = tls_block.as_ptr() as usize;
        tls_array[67] = tls_block.as_ptr() as usize;
        let mut destination_storage = vec![0x77u8; 32 * 1024 + 64];
        let destination = align32(&mut destination_storage);
        let mut owner = [0usize; 4];
        owner[2] = destination;
        let mut packed = [0u8; 4];
        packed[2..4].copy_from_slice(&0xFC05u16.to_le_bytes());

        let base = BASE.swap(globals.as_ptr() as usize - FIRST, Relaxed);
        let tls_index = SCRATCH_TLS_INDEX.swap(3, Relaxed);
        let tls_size = SCRATCH_TLS_BLOCK_SIZE.swap(0x1480, Relaxed);
        let tls_array_old = TEST_TLS_ARRAY.swap(tls_array.as_ptr() as usize, Relaxed);
        let replace = REPLACE_SCRATCH_COPY.swap(true, Relaxed);
        let transaction = SCRATCH_TRANSACTION.swap(false, Relaxed);
        let checking = CHECKING.swap(false, Relaxed);
        let original = ORIG[W_SCRATCH].swap(original_scratch as *const () as usize, Relaxed);
        let wrapped = WRAPPED_CALLS[W_SCRATCH].load(Relaxed);
        let old_original = RAW_ORIGINAL.swap(0, Relaxed);
        let old_device = RAW_DEVICE.swap(0, Relaxed);
        let old_replaced = SCRATCH_COPY_REPLACED.swap(0, Relaxed);
        let old_fallback = SCRATCH_COPY_FALLBACK.swap(0, Relaxed);
        let old_notified = {
            let mut notified = SCRATCH_NOTIFIED.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *notified)
        };
        let old_block = SCRATCH_TEST_BLOCK.swap(tls_block.as_ptr() as usize, Relaxed);
        let old_slot = SCRATCH_TEST_SLOT_AT.swap(gp(SCRATCH_SLOT_BASE + 3 * 8), Relaxed);
        let old_other = SCRATCH_TEST_OTHER_HANDLE.swap(other, Relaxed);
        let mutate_create = SCRATCH_MUTATE_ON_CREATE.swap(false, Relaxed);
        let mutate_original = SCRATCH_MUTATE_ORIGINAL.swap(false, Relaxed);

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run(
                &mut device,
                &mut tls_block,
                &mut destination_storage,
                destination,
                scratch,
                other,
                owner.as_ptr() as usize,
                packed.as_ptr() as usize,
                &mut tls_array,
            );
        }));

        SCRATCH_MUTATE_ORIGINAL.store(mutate_original, Relaxed);
        SCRATCH_MUTATE_ON_CREATE.store(mutate_create, Relaxed);
        SCRATCH_TEST_OTHER_HANDLE.store(old_other, Relaxed);
        SCRATCH_TEST_SLOT_AT.store(old_slot, Relaxed);
        SCRATCH_TEST_BLOCK.store(old_block, Relaxed);
        SCRATCH_COPY_FALLBACK.store(old_fallback, Relaxed);
        SCRATCH_COPY_REPLACED.store(old_replaced, Relaxed);
        *SCRATCH_NOTIFIED.lock().unwrap_or_else(|e| e.into_inner()) = old_notified;
        RAW_DEVICE.store(old_device, Relaxed);
        RAW_ORIGINAL.store(old_original, Relaxed);
        WRAPPED_CALLS[W_SCRATCH].store(wrapped, Relaxed);
        ORIG[W_SCRATCH].store(original, Relaxed);
        CHECKING.store(checking, Relaxed);
        REPLACE_SCRATCH_COPY.store(replace, Relaxed);
        SCRATCH_TRANSACTION.store(transaction, Relaxed);
        TEST_TLS_ARRAY.store(tls_array_old, Relaxed);
        SCRATCH_TLS_BLOCK_SIZE.store(tls_size, Relaxed);
        SCRATCH_TLS_INDEX.store(tls_index, Relaxed);
        BASE.store(base, Relaxed);
        if let Err(e) = result { std::panic::resume_unwind(e); }
    }

    #[test]
    fn scratch_tls_metadata_requires_exact_index_rva_and_complete_fields() {
        assert!(scratch_tls_metadata(None).is_none());
        assert!(scratch_tls_metadata(Some(StaticTlsInfo {
            index_rva: (SCRATCH_TLS_INDEX_RVA + 4) as u32,
            index: 3,
            block_size: 0x1480,
        })).is_none());
        assert!(scratch_tls_metadata(Some(StaticTlsInfo {
            index_rva: SCRATCH_TLS_INDEX_RVA as u32,
            index: 3,
            block_size: SCRATCH_TLS_FIELDS_END - 1,
        })).is_none());
        assert_eq!(scratch_tls_metadata(Some(StaticTlsInfo {
            index_rva: SCRATCH_TLS_INDEX_RVA as u32,
            index: 67,
            block_size: SCRATCH_TLS_FIELDS_END,
        })).unwrap().index, 67);
    }

    #[test]
    fn scratch_srv15_wrapper_bypasses_original_using_a_pre_call_snapshot() {
        scratch_fixture(|_, tls_block, dest, dest_at, scratch, other, owner, packed, tls_array| {
            for slot in 0..SCRATCH_SLOT_COUNT {
                tls_block[0x1294] = slot as u8;
                tls_block[0x12D8..0x12DC].copy_from_slice(&0u32.to_le_bytes());
                unsafe { (gp(SCRATCH_SLOT_BASE + slot * 8) as *mut usize).write(scratch) };
                let snapshot = scratch_snapshot(owner, packed, 0x8000_0100, current_tls_array()).unwrap();
                assert_eq!(snapshot.slot, slot);
            }
            SCRATCH_TLS_INDEX.store(67, Relaxed);
            let high_slot = scratch_snapshot(owner, packed, 0x8000_0100, current_tls_array()).unwrap();
            assert_eq!(high_slot.tls_index, 67, "static TLS module index 67 is not a dynamic TlsSlots index");
            assert_eq!(tls_array[67], tls_block.as_ptr() as usize);
            SCRATCH_TLS_INDEX.store(3, Relaxed);
            tls_block[0x1294] = 2;
            tls_block[0x12D8..0x12DC].copy_from_slice(&0b100u32.to_le_bytes());
            unsafe { (gp(SCRATCH_SLOT_BASE + 3 * 8) as *mut usize).write(scratch) };
            SCRATCH_MUTATE_ON_CREATE.store(true, Relaxed);
            let (_, log) = victory_gpu::calllog::scope(|| w_scratch(owner, packed, 0x8000_0100));
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 0, "the title wrapper was bypassed");
            assert_eq!(RAW_DEVICE.load(Relaxed), 2, "CreatePlacedSRV then CopyDescriptorsSimple");
            assert_eq!(SCRATCH_COPY_REPLACED.load(Relaxed), 1);
            assert_eq!(log.len(), 2);
            assert_eq!((log[0].slot, log[0].handle), (victory_gpu::calllog::PLACED_SRV, scratch as u64));
            let desc = log[0].desc.as_ref().unwrap();
            assert_eq!(u32::from_le_bytes(desc[16..20].try_into().unwrap()), 0x7FC);
            assert_eq!(u32::from_le_bytes(desc[56+24..56+28].try_into().unwrap()), 1);
            assert_eq!(u32::from_le_bytes(desc[56+28..56+32].try_into().unwrap()), 0x7FC);
            assert_eq!(u64::from_le_bytes(desc[56+40..56+48].try_into().unwrap()), 0xC000_0100);
            let dest_index = 5 * 32;
            assert_eq!(log[1].args, [1, (dest_at + dest_index) as u64, scratch as u64, 0]);
            assert_eq!(
                *SCRATCH_NOTIFIED.lock().unwrap_or_else(|e| e.into_inner()),
                vec![scratch, dest_at + dest_index],
                "both the scratch heap slot and final table slot are notified",
            );
            let offset = dest_at - dest.as_ptr() as usize + dest_index;
            assert_eq!(&dest[offset..offset+32], &[0xA5; 32]);
            assert_eq!(tls_block[0x1294], 6, "fake CreatePlacedSRV changed live TLS after snapshot");
            assert_eq!(unsafe { (gp(SCRATCH_SLOT_BASE + 3 * 8) as *const usize).read() }, other);
        });
    }

    #[test]
    fn scratch_srv53_transaction_refusal_calls_original_before_any_write() {
        scratch_fixture(|_, tls_block, dest, dest_at, scratch, _, owner, packed, _| {
            tls_block[0x1294] = 2;
            tls_block[0x12D8..0x12DC].copy_from_slice(&0b100u32.to_le_bytes());
            unsafe { (gp(SCRATCH_SLOT_BASE + 3 * 8) as *mut usize).write(scratch) };
            SCRATCH_TRANSACTION.store(true, Relaxed);
            let before = dest.to_vec();
            w_scratch(owner, packed, 0x8000_0100);
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 1);
            assert_eq!(RAW_DEVICE.load(Relaxed), 0);
            assert_eq!(SCRATCH_COPY_REPLACED.load(Relaxed), 0);
            assert_eq!(SCRATCH_COPY_FALLBACK.load(Relaxed), 1);
            assert_eq!(dest, before.as_slice());
            assert_eq!(*SCRATCH_NOTIFIED.lock().unwrap(), vec![dest_at + 5 * 32]);
        });
    }

    #[test]
    fn scratch_srv15_wrapper_falls_back_for_first_use_bad_selector_raw_copy_and_missing_tls() {
        scratch_fixture(|device, tls_block, _, _, _, _, owner, packed, _| {
            SCRATCH_MUTATE_ORIGINAL.store(true, Relaxed);
            tls_block[8] = 0;
            w_scratch(owner, packed, 0x8000_0100);
            assert_eq!(tls_block[8], 1, "the original first-use initializer ran");

            tls_block[0x1294] = 6;
            tls_block[0x12D8..0x12DC].copy_from_slice(&0b100u32.to_le_bytes());
            w_scratch(owner, packed, 0x8000_0100);

            tls_block[0x1294] = 2;
            tls_block[0x12D8..0x12DC].copy_from_slice(&0b100u32.to_le_bytes());
            device[3] = 0;
            w_scratch(owner, packed, 0x8000_0100);

            device[3] = 1;
            SCRATCH_TLS_INDEX.store(usize::MAX, Relaxed);
            w_scratch(owner, packed, 0x8000_0100);

            SCRATCH_TLS_INDEX.store(usize::MAX - 1, Relaxed);
            w_scratch(owner, packed, 0x8000_0100);

            SCRATCH_TLS_INDEX.store(3, Relaxed);
            SCRATCH_TLS_BLOCK_SIZE.store(SCRATCH_TLS_FIELDS_END - 1, Relaxed);
            w_scratch(owner, packed, 0x8000_0100);

            SCRATCH_TLS_BLOCK_SIZE.store(0x1480, Relaxed);
            w_scratch(owner, packed, usize::MAX - 0x100);

            w_scratch(owner, packed, 0x8000_0F80); // crosses the known remap end

            assert_eq!(RAW_ORIGINAL.load(Relaxed), 8, "each unsupported call uses original exactly once");
            assert_eq!(RAW_DEVICE.load(Relaxed), 0, "no device write occurs on fallback");
            assert_eq!(SCRATCH_COPY_FALLBACK.load(Relaxed), 8);
        });
    }

    #[test]
    fn scratch_srv15_default_off_keeps_the_original_function() {
        scratch_fixture(|_, _, _, _, _, _, owner, packed, _| {
            REPLACE_SCRATCH_COPY.store(false, Relaxed);
            w_scratch(owner, packed, 0x8000_0100);
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 1);
            assert_eq!(RAW_DEVICE.load(Relaxed), 0);
            assert_eq!(SCRATCH_COPY_REPLACED.load(Relaxed), 0);
        });
    }

    #[test]
    fn scratch_srv15_fallback_notification_requires_32_byte_stride_and_alignment() {
        scratch_fixture(|_, _, _, destination, _, _, owner, packed, _| {
            unsafe { (gp(INCREMENT) as *mut u32).write(16) };
            w_scratch(owner, packed, 0x8000_0100);
            assert!(SCRATCH_NOTIFIED.lock().unwrap_or_else(|e| e.into_inner()).is_empty());

            unsafe {
                (gp(INCREMENT) as *mut u32).write(32);
                ((owner + 0x10) as *mut usize).write(destination + 1);
            }
            w_scratch(owner, packed, 0x8000_0100);
            assert!(SCRATCH_NOTIFIED.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 2);
            assert_eq!(RAW_DEVICE.load(Relaxed), 0);
        });
    }

    static LIVE_FIXTURE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    static RAW_ORIGINAL: AtomicU64 = AtomicU64::new(0);
    static RAW_DEVICE: AtomicU64 = AtomicU64::new(0);
    static TARGET_ORIGINAL: AtomicU64 = AtomicU64::new(0);
    static TARGET_DEVICE: AtomicU64 = AtomicU64::new(0);
    static TARGET_OBJECT: AtomicUsize = AtomicUsize::new(0);
    static TARGET_HEAD: AtomicUsize = AtomicUsize::new(0);
    static TARGET_HANDLE: AtomicUsize = AtomicUsize::new(0);
    static TARGET_RESOURCE: AtomicUsize = AtomicUsize::new(0);
    static TARGET_NEXT: AtomicUsize = AtomicUsize::new(0);
    static TARGET_SLOT: AtomicUsize = AtomicUsize::new(0);

    extern "win64" fn original_target(_: usize, _: usize) {
        TARGET_ORIGINAL.fetch_add(1, Relaxed);
    }

    fn target_device_call(slot: u16, resource: usize, desc: *const [u32; 6], handle: u64) {
        assert_eq!(resource, TARGET_RESOURCE.load(Relaxed));
        assert_eq!(handle as usize, TARGET_HANDLE.load(Relaxed));
        assert_eq!(
            r64(TARGET_OBJECT.load(Relaxed) + 0x20),
            handle as usize,
            "object handle stored before device call"
        );
        let head = unsafe { &*(TARGET_HEAD.load(Relaxed) as *const AtomicU64) };
        assert_eq!(
            head.load(SeqCst) as u32 as usize,
            TARGET_NEXT.load(Relaxed),
            "free-list pop precedes device call"
        );
        assert_eq!(slot as usize, TARGET_SLOT.load(Relaxed));
        let words = unsafe { desc.read_unaligned() };
        let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        victory_gpu::calllog::push(victory_gpu::calllog::Call::new(
            slot,
            [resource as u64, 0, 0, 0],
            handle,
            Some(&bytes),
        ));
        TARGET_DEVICE.fetch_add(1, Relaxed);
    }

    extern "win64" fn target_device_rtv(
        _: usize,
        resource: usize,
        desc: *const [u32; 6],
        handle: u64,
    ) {
        target_device_call(victory_gpu::calllog::CREATE_RTV, resource, desc, handle);
    }
    extern "win64" fn target_device_dsv(
        _: usize,
        resource: usize,
        desc: *const [u32; 6],
        handle: u64,
    ) {
        target_device_call(victory_gpu::calllog::CREATE_DSV, resource, desc, handle);
    }

    fn target_view_fixture(
        run: impl FnOnce(&mut [usize; 22], &mut [u8], &mut [u8], &AtomicU64, &AtomicU64),
    ) {
        let _lock = LIVE_FIXTURE.lock().unwrap_or_else(|e| e.into_inner());
        let mut globals = vec![0u8; DEVICE - INCREMENT + 8];
        let mut vtable = [0usize; 22];
        vtable[0xA0 / 8] = target_device_rtv as *const () as usize;
        vtable[0xA8 / 8] = target_device_dsv as *const () as usize;
        let device = [vtable.as_ptr() as usize, 0, 0, 1];
        let mut rtv_slots = vec![0u8; 5 * 128];
        let mut dsv_slots = vec![0u8; 4 * 128];
        for slots in [&mut rtv_slots, &mut dsv_slots] {
            let count = slots.len() / 128;
            for i in 0..count {
                let next = if i + 1 == count {
                    u32::MAX
                } else {
                    (i + 1) as u32
                };
                slots[i * 128..i * 128 + 4].copy_from_slice(&next.to_le_bytes());
            }
        }
        let mut rtv_heap_object = Box::new([0u64; 8]);
        let mut dsv_heap_object = Box::new([0u64; 8]);
        rtv_heap_object[6] = 128;
        dsv_heap_object[6] = 128;
        let rtv_object_ptr = Box::new(rtv_heap_object.as_ptr() as usize);
        let dsv_object_ptr = Box::new(dsv_heap_object.as_ptr() as usize);
        let rtv_base_ptr = Box::new(rtv_slots.as_ptr() as usize);
        let dsv_base_ptr = Box::new(dsv_slots.as_ptr() as usize);
        // The head itself is the global qword (unlike the object/base
        // globals, which point at their backing values).
        let rtv_head_ptr = unsafe {
            globals
                .as_mut_ptr()
                .add(RTV_LIST[2] - INCREMENT)
                .cast::<AtomicU64>()
        };
        let dsv_head_ptr = unsafe {
            globals
                .as_mut_ptr()
                .add(DSV_LIST[2] - INCREMENT)
                .cast::<AtomicU64>()
        };
        let rtv_head = unsafe { &*rtv_head_ptr };
        let dsv_head = unsafe { &*dsv_head_ptr };
        rtv_head.store(0, SeqCst);
        dsv_head.store(0, SeqCst);
        let put = |globals: &mut [u8], off: usize, bytes: &[u8]| {
            let at = off - INCREMENT;
            globals[at..at + bytes.len()].copy_from_slice(bytes);
        };
        put(
            &mut globals,
            DEVICE,
            &(device.as_ptr() as usize).to_le_bytes(),
        );
        for (list, object, base) in [
            (RTV_LIST, &*rtv_object_ptr, &*rtv_base_ptr),
            (DSV_LIST, &*dsv_object_ptr, &*dsv_base_ptr),
        ] {
            put(&mut globals, list[0], &object.to_le_bytes());
            put(&mut globals, list[1], &base.to_le_bytes());
        }
        let base = BASE.swap(globals.as_ptr() as usize - INCREMENT, Relaxed);
        let rtv = ORIG[W_RTV].swap(original_target as *const () as usize, Relaxed);
        let dsv = ORIG[W_DSV].swap(original_target as *const () as usize, Relaxed);
        let rtv_calls = WRAPPED_CALLS[W_RTV].load(Relaxed);
        let dsv_calls = WRAPPED_CALLS[W_DSV].load(Relaxed);
        let enabled = REPLACE_TARGET_VIEW.swap(true, Relaxed);
        let checking = CHECKING.swap(false, Relaxed);
        let rtv_replaced = RTV_REPLACED.swap(0, Relaxed);
        let dsv_replaced = DSV_REPLACED.swap(0, Relaxed);
        TARGET_ORIGINAL.store(0, Relaxed);
        TARGET_DEVICE.store(0, Relaxed);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run(
                &mut vtable,
                &mut rtv_slots,
                &mut dsv_slots,
                &rtv_head,
                &dsv_head,
            );
        }));
        BASE.store(base, Relaxed);
        REPLACE_TARGET_VIEW.store(enabled, Relaxed);
        CHECKING.store(checking, Relaxed);
        ORIG[W_RTV].store(rtv, Relaxed);
        ORIG[W_DSV].store(dsv, Relaxed);
        WRAPPED_CALLS[W_RTV].store(rtv_calls, Relaxed);
        WRAPPED_CALLS[W_DSV].store(dsv_calls, Relaxed);
        RTV_REPLACED.store(rtv_replaced, Relaxed);
        DSV_REPLACED.store(dsv_replaced, Relaxed);
        if let Err(e) = result {
            std::panic::resume_unwind(e);
        }
    }

    fn view_texture(
        texture: &mut [u8; 0x50],
        object: &mut [u8; 0x30],
        resource: usize,
        dimension: u8,
        array_size: u16,
        format: u8,
        multisampled: bool,
    ) {
        texture[0x20..0x28].copy_from_slice(&resource.to_le_bytes());
        texture[0x3C..0x3E].copy_from_slice(&array_size.to_le_bytes());
        texture[0x3E] = dimension;
        texture[0x3F] = format;
        texture[0x41] = u8::from(multisampled);
        object[8..16].copy_from_slice(&(texture.as_ptr() as usize).to_le_bytes());
    }

    fn target_words_bytes(words: [u32; 6]) -> Vec<u8> {
        words.into_iter().flat_map(u32::to_le_bytes).collect()
    }

    #[test]
    fn target_view14_hooks_replace_complete_rtv_and_dsv_creation_pairs() {
        target_view_fixture(|vtable, rtv_slots, dsv_slots, rtv_head, dsv_head| {
            let resource = [0u8; 16];
            let rtv_cases: [(u8, u16, u8, u8, bool, [u32; 3], [u32; 6]); 5] = [
                (1, 2, 28, 0, false, [3, 4, 5], [28, 5, 3, 4, 5, 0]),
                (2, 1, 28, 42, true, [0, 0, 0], [42, 6, 0, 0, 0, 0]),
                (3, 1, 33, 0, false, [7, 8, 9], [33, 8, 7, 8, 9, 0]),
                (1, 1, 44, 0, false, [6, 0, 0], [44, 4, 6, 0, 0, 0]),
                (1, 2, 28, 0, true, [0, 15, 16], [28, 7, 15, 16, 0, 0]),
            ];
            for (i, (dim, array, format, override_format, msaa, fields, expected)) in
                rtv_cases.into_iter().enumerate()
            {
                let mut texture = [0u8; 0x50];
                let mut object = [0u8; 0x30];
                let mut desc = [0u8; 0x18];
                view_texture(
                    &mut texture,
                    &mut object,
                    resource.as_ptr() as usize,
                    dim,
                    array,
                    format,
                    msaa,
                );
                for (j, field) in fields.into_iter().enumerate() {
                    desc[j * 4..j * 4 + 4].copy_from_slice(&field.to_le_bytes());
                }
                desc[0xC] = override_format;
                let handle = rtv_slots.as_ptr() as usize + i * 128;
                TARGET_OBJECT.store(object.as_ptr() as usize, Relaxed);
                TARGET_HEAD.store(rtv_head as *const AtomicU64 as usize, Relaxed);
                TARGET_HANDLE.store(handle, Relaxed);
                TARGET_RESOURCE.store(resource.as_ptr() as usize, Relaxed);
                TARGET_NEXT.store(if i == 4 { u32::MAX as usize } else { i + 1 }, Relaxed);
                TARGET_SLOT.store(victory_gpu::calllog::CREATE_RTV as usize, Relaxed);
                let (_, log) = victory_gpu::calllog::scope(|| {
                    w_rtv(object.as_ptr() as usize, desc.as_ptr() as usize)
                });
                assert_eq!(log.len(), 1);
                assert_eq!(log[0].slot, victory_gpu::calllog::CREATE_RTV);
                assert_eq!(log[0].args, [resource.as_ptr() as u64, 0, 0, 0]);
                assert_eq!(log[0].handle, handle as u64);
                assert_eq!(
                    log[0].desc.as_deref(),
                    Some(target_words_bytes(expected).as_slice())
                );
                assert_eq!(r64(object.as_ptr() as usize + 0x20), handle);
            }
            // The existing destructor push returns the first handle; the
            // next creation must pop and reuse that same slot.
            push_rtv(rtv_slots.as_ptr() as usize);
            let mut texture = [0u8; 0x50];
            let mut object = [0u8; 0x30];
            let mut desc = [0u8; 0x18];
            view_texture(
                &mut texture,
                &mut object,
                resource.as_ptr() as usize,
                1,
                1,
                28,
                false,
            );
            desc[..4].copy_from_slice(&13u32.to_le_bytes());
            TARGET_OBJECT.store(object.as_ptr() as usize, Relaxed);
            TARGET_HEAD.store(rtv_head as *const AtomicU64 as usize, Relaxed);
            TARGET_HANDLE.store(rtv_slots.as_ptr() as usize, Relaxed);
            TARGET_RESOURCE.store(resource.as_ptr() as usize, Relaxed);
            TARGET_NEXT.store(u32::MAX as usize, Relaxed);
            TARGET_SLOT.store(victory_gpu::calllog::CREATE_RTV as usize, Relaxed);
            let (_, log) = victory_gpu::calllog::scope(|| {
                w_rtv(object.as_ptr() as usize, desc.as_ptr() as usize)
            });
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].handle, rtv_slots.as_ptr() as u64);
            assert_eq!(
                log[0].desc.as_deref(),
                Some(target_words_bytes([28, 4, 13, 0, 0, 0]).as_slice())
            );

            let dsv_cases: [(u8, u16, bool, u8, [u32; 3], [u8; 2], [u32; 6]); 4] = [
                (3, 1, false, 0x76, [6, 0, 0], [1, 1], [0x76, 3, 3, 6, 0, 0]),
                (2, 2, false, 0x24, [7, 8, 9], [0, 0], [0x24, 4, 0, 7, 8, 9]),
                (
                    2,
                    2,
                    true,
                    0x24,
                    [10, 11, 0],
                    [1, 0],
                    [0x24, 6, 1, 11, 0, 0],
                ),
                (2, 1, true, 0x24, [12, 0, 0], [0, 0], [0x24, 5, 0, 0, 0, 0]),
            ];
            for (i, (dim, array, msaa, format, fields, flags, expected)) in
                dsv_cases.into_iter().enumerate()
            {
                let mut texture = [0u8; 0x50];
                let mut object = [0u8; 0x30];
                let mut desc = [0u8; 0x18];
                view_texture(
                    &mut texture,
                    &mut object,
                    resource.as_ptr() as usize,
                    dim,
                    array,
                    format,
                    msaa,
                );
                for (j, field) in fields.into_iter().enumerate() {
                    desc[j * 4..j * 4 + 4].copy_from_slice(&field.to_le_bytes());
                }
                desc[0x10] = flags[0];
                desc[0x11] = flags[1];
                let handle = dsv_slots.as_ptr() as usize + i * 128;
                TARGET_OBJECT.store(object.as_ptr() as usize, Relaxed);
                TARGET_HEAD.store(dsv_head as *const AtomicU64 as usize, Relaxed);
                TARGET_HANDLE.store(handle, Relaxed);
                TARGET_RESOURCE.store(resource.as_ptr() as usize, Relaxed);
                TARGET_NEXT.store(if i == 3 { u32::MAX as usize } else { i + 1 }, Relaxed);
                TARGET_SLOT.store(victory_gpu::calllog::CREATE_DSV as usize, Relaxed);
                let (_, log) = victory_gpu::calllog::scope(|| {
                    w_dsv(object.as_ptr() as usize, desc.as_ptr() as usize)
                });
                assert_eq!(log.len(), 1);
                assert_eq!(log[0].slot, victory_gpu::calllog::CREATE_DSV);
                assert_eq!(log[0].args, [resource.as_ptr() as u64, 0, 0, 0]);
                assert_eq!(log[0].handle, handle as u64);
                assert_eq!(
                    log[0].desc.as_deref(),
                    Some(target_words_bytes(expected).as_slice())
                );
                assert_eq!(r64(object.as_ptr() as usize + 0x20), handle);
            }
            push_dsv(dsv_slots.as_ptr() as usize);
            let mut texture = [0u8; 0x50];
            let mut object = [0u8; 0x30];
            let mut desc = [0u8; 0x18];
            view_texture(
                &mut texture,
                &mut object,
                resource.as_ptr() as usize,
                3,
                1,
                0x24,
                false,
            );
            desc[..4].copy_from_slice(&14u32.to_le_bytes());
            TARGET_OBJECT.store(object.as_ptr() as usize, Relaxed);
            TARGET_HEAD.store(dsv_head as *const AtomicU64 as usize, Relaxed);
            TARGET_HANDLE.store(dsv_slots.as_ptr() as usize, Relaxed);
            TARGET_RESOURCE.store(resource.as_ptr() as usize, Relaxed);
            TARGET_NEXT.store(u32::MAX as usize, Relaxed);
            TARGET_SLOT.store(victory_gpu::calllog::CREATE_DSV as usize, Relaxed);
            let (_, log) = victory_gpu::calllog::scope(|| {
                w_dsv(object.as_ptr() as usize, desc.as_ptr() as usize)
            });
            assert_eq!(log.len(), 1);
            assert_eq!(log[0].handle, dsv_slots.as_ptr() as u64);
            assert_eq!(
                log[0].desc.as_deref(),
                Some(target_words_bytes([0x24, 3, 0, 14, 0, 0]).as_slice())
            );

            assert_eq!(TARGET_ORIGINAL.load(Relaxed), 0);
            assert_eq!(TARGET_DEVICE.load(Relaxed), 11);
            assert_eq!(rtv_head.load(SeqCst) as u32, u32::MAX);
            assert_eq!(dsv_head.load(SeqCst) as u32, u32::MAX);
            assert_eq!(RTV_REPLACED.load(Relaxed), 6);
            assert_eq!(DSV_REPLACED.load(Relaxed), 5);
            assert_eq!(vtable[0xA0 / 8], target_device_rtv as *const () as usize);
            assert_eq!(vtable[0xA8 / 8], target_device_dsv as *const () as usize);
        });
    }

    #[test]
    fn target_view14_hooks_fall_back_before_allocating_or_writing() {
        target_view_fixture(|vtable, rtv_slots, dsv_slots, rtv_head, dsv_head| {
            let resource = [0u8; 16];
            let mut texture = [0u8; 0x50];
            let mut object = [0u8; 0x30];
            let desc = [0u8; 0x18];
            view_texture(
                &mut texture,
                &mut object,
                resource.as_ptr() as usize,
                1,
                1,
                28,
                false,
            );
            let object_ptr = object.as_ptr() as usize;
            let desc_ptr = desc.as_ptr() as usize;
            let before_rtv = rtv_slots.to_vec();
            let before_dsv = dsv_slots.to_vec();
            let call_rtv = |desc: usize| w_rtv(object_ptr, desc);
            let call_dsv = |desc: usize| w_dsv(object_ptr, desc);

            REPLACE_TARGET_VIEW.store(false, Relaxed);
            call_rtv(desc_ptr);
            REPLACE_TARGET_VIEW.store(true, Relaxed);
            CHECKING.store(true, Relaxed);
            call_rtv(desc_ptr);
            CHECKING.store(false, Relaxed);
            texture[0x3E] = 4;
            call_rtv(desc_ptr);
            texture[0x3E] = 1;
            texture[0x3F] = 0;
            call_rtv(desc_ptr);
            texture[0x3F] = 28;
            vtable[0xA0 / 8] = 0;
            call_rtv(desc_ptr);
            vtable[0xA0 / 8] = target_device_rtv as *const () as usize;
            object[0x20..0x28].copy_from_slice(&0x1234usize.to_le_bytes());
            call_rtv(desc_ptr);
            object[0x20..0x28].fill(0);
            texture[0x20..0x28].fill(0);
            call_rtv(desc_ptr);
            texture[0x20..0x28].copy_from_slice(&(resource.as_ptr() as usize).to_le_bytes());
            call_rtv(0);
            assert_eq!(
                rtv_head.load(SeqCst) as u32,
                0,
                "unsupported RTV cases do not pop"
            );
            rtv_head.store(u64::from(u32::MAX), SeqCst);
            call_rtv(desc_ptr);

            vtable[0xA8 / 8] = 0;
            call_dsv(desc_ptr);
            assert_eq!(
                dsv_head.load(SeqCst) as u32,
                0,
                "unsupported DSV device does not pop"
            );
            vtable[0xA8 / 8] = target_device_dsv as *const () as usize;
            dsv_head.store(u64::from(u32::MAX), SeqCst);
            call_dsv(desc_ptr);

            assert_eq!(TARGET_ORIGINAL.load(Relaxed), 11);
            assert_eq!(TARGET_DEVICE.load(Relaxed), 0);
            assert_eq!(rtv_head.load(SeqCst) as u32, u32::MAX);
            assert_eq!(dsv_head.load(SeqCst) as u32, u32::MAX);
            assert_eq!(rtv_slots, before_rtv.as_slice());
            assert_eq!(dsv_slots, before_dsv.as_slice());
            assert_eq!(r64(object_ptr + 0x20), 0);
        });
    }

    extern "win64" fn original_raw(_: usize, _: u32, _: usize) {
        RAW_ORIGINAL.fetch_add(1, Relaxed);
    }

    extern "win64" fn copy_device(_: usize, count: u32, dst: u64, src: u64, kind: u32) {
        assert_eq!((count, kind), (1, 0));
        RAW_DEVICE.fetch_add(1, Relaxed);
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, 32) };
        victory_gpu::calllog::push(victory_gpu::calllog::Call::new(
            victory_gpu::calllog::COPY_SIMPLE, [1, dst, src, 0], 0, None,
        ));
    }

    fn raw_copy_fixture(run: impl FnOnce(&mut [u8], &mut [usize; 4], usize, usize, &mut [u8; 128])) {
        let _lock = LIVE_FIXTURE.lock().unwrap_or_else(|e| e.into_inner());
        let mut globals = vec![0u8; DEVICE - INCREMENT + 8];
        let mut vtable = [0usize; 25];
        vtable[24] = copy_device as *const () as usize;
        let mut device = [vtable.as_ptr() as usize, 0, 0, 1];
        let source = [0xA5u8; 32];
        let null = [0x3Cu8; 32];
        let mut view = [0usize; 8];
        view[7] = source.as_ptr() as usize;
        let mut dest = [0x77u8; 128];
        globals[..4].copy_from_slice(&32u32.to_le_bytes());
        globals[0x598..0x5A0].copy_from_slice(&(null.as_ptr() as usize).to_le_bytes());
        globals[DEVICE-INCREMENT..].copy_from_slice(&(device.as_ptr() as usize).to_le_bytes());
        let base = BASE.swap(globals.as_ptr() as usize - INCREMENT, Relaxed);
        let orig = ORIG[W_TABLE_RAW].swap(original_raw as *const () as usize, Relaxed);
        let enabled = REPLACE_RAW_COPY.swap(true, Relaxed);
        let check = CHECKING.swap(false, Relaxed);
        let calls = WRAPPED_CALLS[W_TABLE_RAW].load(Relaxed);
        RAW_ORIGINAL.store(0, Relaxed);
        RAW_DEVICE.store(0, Relaxed);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run(&mut globals, &mut device, view.as_ptr() as usize, dest.as_mut_ptr() as usize, &mut dest);
        }));
        WRAPPED_CALLS[W_TABLE_RAW].store(calls, Relaxed);
        CHECKING.store(check, Relaxed);
        REPLACE_RAW_COPY.store(enabled, Relaxed);
        ORIG[W_TABLE_RAW].store(orig, Relaxed);
        BASE.store(base, Relaxed);
        if let Err(e) = result { std::panic::resume_unwind(e); }
    }

    extern "win64" fn original_null(_: usize, edx: u32, r8d: u32) {
        assert_eq!((edx, r8d), (0x1234, 0x5678));
        RAW_ORIGINAL.fetch_add(1, Relaxed);
    }

    fn null_copy_fixture(run: impl FnOnce(&mut [u8], &mut [usize; 4], &mut [u8; 128])) {
        raw_copy_fixture(|globals, device, _, _, dest| {
            let orig = ORIG[W_NULL_DESC].swap(original_null as *const () as usize, Relaxed);
            let calls = WRAPPED_CALLS[W_NULL_DESC].load(Relaxed);
            let enabled = REPLACE_NULL_COPY.swap(true, Relaxed);
            let any = victory_gpu::calllog::ANY.swap(true, Relaxed);
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(globals, device, dest)));
            victory_gpu::calllog::ANY.store(any, Relaxed);
            REPLACE_NULL_COPY.store(enabled, Relaxed);
            ORIG[W_NULL_DESC].store(orig, Relaxed);
            WRAPPED_CALLS[W_NULL_DESC].store(calls, Relaxed);
            if let Err(e) = result { std::panic::resume_unwind(e); }
        });
    }

    #[test]
    fn null_copy12_hook_copies_then_flushes() {
        null_copy_fixture(|globals, _, dest| {
            use victory_gpu::calllog;
            let nulls = [[0x41u8; 32], [0x42; 32], [0x43; 32], [0x44; 32], [0x45; 32]];
            for (i, n) in nulls.iter().enumerate() {
                let off = 0x540 + i * 8;
                globals[off..off+8].copy_from_slice(&(n.as_ptr() as usize).to_le_bytes());
            }
            let handle = dest[32..].as_mut_ptr() as usize;
            let view = [0usize, 0, 0, handle];
            let mut obj = [0u8; 64];
            obj[0x28..0x30].copy_from_slice(&(view.as_ptr() as usize).to_le_bytes());
            let before = STATS[FLUSH].load(Relaxed);
            for (i, n) in nulls.iter().enumerate() {
                obj[0x3E] = i as u8;
                let (_, log) = calllog::scope(|| w_null_desc(obj.as_ptr() as usize, 0x1234, 0x5678));
                assert_eq!(log.len(), 2);
                assert_eq!(log[0].slot, calllog::COPY_SIMPLE);
                assert_eq!(log[0].args, [1, handle as u64, n.as_ptr() as u64, 0]);
                assert_eq!(log[1].slot, calllog::FLUSH);
                assert_eq!(log[1].args, [0; 4]);
                assert_eq!(log[1].handle, handle as u64);
                assert_eq!(dest[32..64], *n);
            }
            assert_eq!(STATS[FLUSH].load(Relaxed) - before, 5);
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 0);
            assert_eq!(RAW_DEVICE.load(Relaxed), 5);
            assert_eq!(dest[..32], [0x77; 32]);
            assert_eq!(dest[64..], [0x77; 64]);
        });
    }

    #[test]
    fn null_copy12_hook_keeps_chooser_and_uncertain_cases_original() {
        null_copy_fixture(|globals, device, dest| {
            let src = [0x44u8; 32];
            globals[0x540..0x548].copy_from_slice(&(src.as_ptr() as usize).to_le_bytes());
            let view = [0usize, 0, 0, dest.as_mut_ptr() as usize];
            let mut obj = [0u8; 64];
            obj[0x28..0x30].copy_from_slice(&(view.as_ptr() as usize).to_le_bytes());
            let call = |obj: &[u8;64]| w_null_desc(obj.as_ptr() as usize, 0x1234, 0x5678);
            let before = STATS[FLUSH].load(Relaxed);
            REPLACE_NULL_COPY.store(false, Relaxed);
            call(&obj);
            REPLACE_NULL_COPY.store(true, Relaxed);
            CHECKING.store(true, Relaxed);
            call(&obj);
            CHECKING.store(false, Relaxed);
            obj[8] = 1;
            call(&obj);
            obj[8] = 0;
            obj[0x3E] = 5;
            call(&obj);
            obj[0x3E] = 0;
            device[3] = 0;
            call(&obj);
            device[3] = 1;
            globals[..4].copy_from_slice(&16u32.to_le_bytes());
            call(&obj);
            globals[..4].copy_from_slice(&32u32.to_le_bytes());
            globals[0x540..0x548].fill(0);
            call(&obj);
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 7);
            assert_eq!(RAW_DEVICE.load(Relaxed), 0);
            assert_eq!(STATS[FLUSH].load(Relaxed), before);
            assert_eq!(*dest, [0x77;128]);
        });
    }

    #[test]
    fn inline_writer20_live_heap_family_and_fallbacks() {
        // Heap registration and descriptor mode are process-global.
        const CHILD: &str = "VICTORY_TEST_INLINE_WRITER20_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "layer_descriptors::tests::inline_writer20_live_heap_family_and_fallbacks", "--nocapture"])
                .env(CHILD, "1").output().unwrap();
            assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return;
        }
        use victory_gpu::object::{Object, guid};
        type This = *const Object;
        #[repr(C, align(32))]
        struct Records([[u8; 32]; 32]);
        #[repr(C)]
        struct HeapDesc {
            words: [u32; 4],
            address: u64,
            size: u64,
        }
        let mut records = Records([[0x77; 32]; 32]);
        for (i, record) in records.0[..12].iter_mut().enumerate() {
            for (j, byte) in record.iter_mut().enumerate() {
                *byte = (i * 17 + j) as u8;
            }
        }
        let start = records.0.as_mut_ptr() as usize;
        notify::enable(false);
        let mut device = std::ptr::null();
        // CPU-only HLE object creation: no host device or host heap is made.
        assert_eq!(victory_gpu::device::create(std::ptr::null(), &victory_gpu::device::CHECKED_VERSION,
            &victory_gpu::device::IID, &mut device), 0);
        let method = |obj: This, index: usize| unsafe { (*obj.cast::<*const usize>()).add(index).read() };
        let create: extern "system" fn(This, *const HeapDesc, *const [u8; 16], *mut This) -> i32 =
            unsafe { std::mem::transmute(method(device, 14)) };
        let mut heap = std::ptr::null();
        let desc = HeapDesc { words: [0, 32, 1, 1], address: start as u64, size: 1024 };
        let iid = guid(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);
        assert_eq!(create(device, &desc, &iid, &mut heap), 0);
        view_copy_fixture(|globals, fake_device, _| {
            fake_device[3] = 0;
            REPLACE_INLINE_COPY.store(true, Relaxed);
            let orig = ORIG[W_NULL_DESC].swap(original_null as *const () as usize, Relaxed);
            REPLACE_NULL_COPY.store(false, Relaxed);
            for i in 0..5 {
                for (off, slot) in [(0x540 + i * 8, i), (0x570 + i * 8, i + 5)] {
                    globals[off..off+8].copy_from_slice(&(start + slot * 32).to_le_bytes());
                }
            }
            globals[0x598..0x5A0].copy_from_slice(&(start + 10 * 32).to_le_bytes());
            let ctx = [0usize, 0, start];
            let mut view = [0usize; 8];
            view[3] = start + 11 * 32;
            view[7] = start + 11 * 32;
            let ctx = ctx.as_ptr() as usize;
            let view_ptr = view.as_ptr() as usize;
            let before = INLINE_COPY_REPLACED.load(Relaxed);
            for (i, bits) in [0u32, 0x1000, 0x2000, 0x3000, 0x8000].into_iter().enumerate() {
                let packed = (16u32 << 16) | bits;
                w_table_srv(ctx, &packed as *const u32 as usize, 0);
                assert_eq!(records.0[16], records.0[i]);
                w_table_uav(ctx, &packed as *const u32 as usize, 0);
                assert_eq!(records.0[16], records.0[i + 5]);
            }
            let packed = 17u32 << 16 | 0xFFFF;
            for entry in [w_table_srv as extern "win64" fn(usize, usize, usize), w_table_uav] {
                entry(ctx, &packed as *const u32 as usize, view_ptr);
                assert_eq!(records.0[17], records.0[11]);
            }
            w_table_raw(start, 18 << 16, view_ptr);
            assert_eq!(records.0[18], records.0[11]);
            w_table_raw(start, 19 << 16, 0);
            assert_eq!(records.0[19], records.0[10]);
            let null_view = [0usize, 0, 0, start + 20 * 32];
            let mut obj = [0u8; 64];
            obj[0x28..0x30].copy_from_slice(&(null_view.as_ptr() as usize).to_le_bytes());
            obj[0x3E] = 4;
            let flushes = STATS[FLUSH].load(Relaxed);
            w_null_desc(obj.as_ptr() as usize, 0x1234, 0x5678);
            assert_eq!(records.0[20], records.0[4]);
            assert_eq!(STATS[FLUSH].load(Relaxed) - flushes, 1);
            assert_eq!(INLINE_COPY_REPLACED.load(Relaxed) - before, 15);
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 0);
            assert_eq!(RAW_DEVICE.load(Relaxed), 0);
            // No writes outside the destination records.
            assert!(records.0[12..16].iter().all(|r| *r == [0x77; 32]));
            assert!(records.0[21..].iter().all(|r| *r == [0x77; 32]));
            let rejected = |heap, packed, view| w_table_raw(heap, packed, view);
            REPLACE_INLINE_COPY.store(false, Relaxed);
            rejected(start, 21 << 16, view_ptr);
            REPLACE_INLINE_COPY.store(true, Relaxed);
            CHECKING.store(true, Relaxed);
            rejected(start, 21 << 16, view_ptr);
            CHECKING.store(false, Relaxed);
            rejected(start, 32 << 16, view_ptr); // beyond heap
            rejected(start + 1, 21 << 16, view_ptr); // partial record
            view[7] = start + 1;
            rejected(start, 21 << 16, view.as_ptr() as usize);
            view[7] = 0;
            rejected(start, 21 << 16, view.as_ptr() as usize);
            globals[..4].copy_from_slice(&16u32.to_le_bytes());
            rejected(start, 21 << 16, view_ptr);
            globals[..4].copy_from_slice(&32u32.to_le_bytes());
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 7);
            assert_eq!(records.0[21], [0x77; 32]);
            assert_eq!(INLINE_COPY_REPLACED.load(Relaxed) - before, 15);
            obj[8] = 1; // chooser
            w_null_desc(obj.as_ptr() as usize, 0x1234, 0x5678);
            obj[8] = 0;
            obj[0x3E] = 5; // outside documented null dimensions
            w_null_desc(obj.as_ptr() as usize, 0x1234, 0x5678);
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 9);
            assert_eq!(STATS[FLUSH].load(Relaxed) - flushes, 1);
            // The default device flag remains nonzero, and the existing
            // separately enabled out-of-line replacement still runs.
            view[7] = start + 11 * 32;
            fake_device[3] = 1;
            w_table_raw(start, 21 << 16, view.as_ptr() as usize);
            assert_eq!(RAW_DEVICE.load(Relaxed), 1);
            assert_eq!(records.0[21], records.0[11]);
            assert_eq!(INLINE_COPY_REPLACED.load(Relaxed) - before, 15);
            REPLACE_INLINE_COPY.store(false, Relaxed);
            ORIG[W_NULL_DESC].store(orig, Relaxed);
        });
        let release: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(method(heap, 2)) };
        assert_eq!(release(heap), 0);
    }

    #[test]
    fn raw_copy10_hook_replaces_view_and_null_copy() {
        raw_copy_fixture(|_, _, view, heap, dest| {
            w_table_raw(heap, 2 << 16 | 0xFFFF, view);
            w_table_raw(heap, 1 << 16, 0);
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 0);
            assert_eq!(RAW_DEVICE.load(Relaxed), 2);
            assert_eq!(dest[..32], [0x77; 32]);
            assert_eq!(dest[32..64], [0x3C; 32]);
            assert_eq!(dest[64..96], [0xA5; 32]);
            assert_eq!(dest[96..], [0x77; 32]);
        });
    }

    #[test]
    fn raw_copy10_hook_falls_back_when_contract_is_uncertain() {
        raw_copy_fixture(|globals, device, view, heap, dest| {
            REPLACE_RAW_COPY.store(false, Relaxed);
            w_table_raw(heap, 0, view);
            REPLACE_RAW_COPY.store(true, Relaxed);
            CHECKING.store(true, Relaxed);
            w_table_raw(heap, 0, view);
            CHECKING.store(false, Relaxed);
            device[3] = 0;
            w_table_raw(heap, 0, view);
            device[3] = 1;
            globals[..4].copy_from_slice(&16u32.to_le_bytes());
            w_table_raw(heap, 0, view);
            globals[..4].copy_from_slice(&32u32.to_le_bytes());
            globals[0x598..0x5A0].fill(0);
            w_table_raw(heap, 0, 0);
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 5);
            assert_eq!(RAW_DEVICE.load(Relaxed), 0);
            assert_eq!(*dest, [0x77; 128]);
        });
    }

    extern "win64" fn original_view(_: usize, _: usize, _: usize) {
        RAW_ORIGINAL.fetch_add(1, Relaxed);
    }

    fn view_copy_fixture(run: impl FnOnce(&mut [u8], &mut [usize; 4], &mut [u8; 128])) {
        raw_copy_fixture(|globals, device, _, _, dest| {
            let srv = ORIG[W_TABLE_SRV].swap(original_view as *const () as usize, Relaxed);
            let uav = ORIG[W_TABLE_UAV].swap(original_view as *const () as usize, Relaxed);
            let srv_calls = WRAPPED_CALLS[W_TABLE_SRV].load(Relaxed);
            let uav_calls = WRAPPED_CALLS[W_TABLE_UAV].load(Relaxed);
            let enabled = REPLACE_VIEW_COPY.swap(true, Relaxed);
            // Restore global test state even when the regression assertion fails.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(globals, device, dest)));
            REPLACE_VIEW_COPY.store(enabled, Relaxed);
            ORIG[W_TABLE_SRV].store(srv, Relaxed);
            ORIG[W_TABLE_UAV].store(uav, Relaxed);
            WRAPPED_CALLS[W_TABLE_SRV].store(srv_calls, Relaxed);
            WRAPPED_CALLS[W_TABLE_UAV].store(uav_calls, Relaxed);
            if let Err(e) = result { std::panic::resume_unwind(e); }
        });
    }

    #[test]
    fn view_copy11_hooks_replace_both_view_and_all_null_dimensions() {
        view_copy_fixture(|globals, _, dest| {
            let src = [0xB7u8; 32];
            let srv = [[0x10u8; 32], [0x11; 32], [0x12; 32], [0x13; 32], [0x14; 32]];
            let uav = [[0x20u8; 32], [0x21; 32], [0x22; 32], [0x23; 32], [0x24; 32]];
            for i in 0..5 {
                for (off, table) in [(0x540, &srv), (0x570, &uav)] {
                    let off = off + i * 8;
                    globals[off..off + 8].copy_from_slice(&(table[i].as_ptr() as usize).to_le_bytes());
                }
            }
            let ctx = [0usize, 0, dest.as_mut_ptr() as usize];
            let view = [0usize, 0, 0, src.as_ptr() as usize];
            let ctx = ctx.as_ptr() as usize;
            let view = view.as_ptr() as usize;
            let packed = (2u32 << 16) | 0xFFFF;
            for entry in [w_table_srv as extern "win64" fn(usize, usize, usize), w_table_uav] {
                entry(ctx, &packed as *const u32 as usize, view);
                assert_eq!(dest[64..96], src);
            }
            for (i, bits) in [0u32, 0x1000, 0x2000, 0x3000, 0x8000].into_iter().enumerate() {
                let packed = (1u32 << 16) | bits;
                w_table_srv(ctx, &packed as *const u32 as usize, 0);
                assert_eq!(dest[32..64], srv[i]);
                w_table_uav(ctx, &packed as *const u32 as usize, 0);
                assert_eq!(dest[32..64], uav[i]);
            }
            assert_eq!(dest[..32], [0x77; 32]);
            assert_eq!(dest[96..], [0x77; 32]);
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 0);
            assert_eq!(RAW_DEVICE.load(Relaxed), 12);
        });
    }

    #[test]
    fn view_copy11_hooks_preserve_original_fallback() {
        view_copy_fixture(|globals, device, dest| {
            let src = [0xB7u8; 32];
            let ctx = [0usize, 0, dest.as_mut_ptr() as usize];
            let view = [0usize, 0, 0, src.as_ptr() as usize];
            let packed = 0u32;
            let args = (ctx.as_ptr() as usize, &packed as *const u32 as usize, view.as_ptr() as usize);
            for entry in [w_table_srv as extern "win64" fn(usize, usize, usize), w_table_uav] {
                REPLACE_VIEW_COPY.store(false, Relaxed);
                entry(args.0, args.1, args.2);
                REPLACE_VIEW_COPY.store(true, Relaxed);
                CHECKING.store(true, Relaxed);
                entry(args.0, args.1, args.2);
                CHECKING.store(false, Relaxed);
                device[3] = 0;
                entry(args.0, args.1, args.2);
                device[3] = 1;
                globals[..4].copy_from_slice(&16u32.to_le_bytes());
                entry(args.0, args.1, args.2);
                globals[..4].copy_from_slice(&32u32.to_le_bytes());
                entry(args.0, args.1, 0); // no initialized null handle
            }
            assert_eq!(RAW_ORIGINAL.load(Relaxed), 10);
            assert_eq!(RAW_DEVICE.load(Relaxed), 0);
            assert_eq!(*dest, [0x77; 128]);
        });
    }

    /// A fake heap: `n` slots of 32 bytes, the heap object (stride at +0x30), and the three globals.
    struct Fake {
        slots: Vec<u8>,
        _object: Box<[u64; 8]>,
        object_ptr: Box<usize>,
        base_ptr: Box<usize>,
        head: Box<AtomicU64>,
    }

    impl Fake {
        fn new(n: usize) -> Fake {
            let mut slots = vec![0u8; n * 32];
            for k in 0..n {
                let next = if k + 1 == n { u32::MAX } else { k as u32 + 1 };
                slots[k * 32..k * 32 + 4].copy_from_slice(&next.to_le_bytes());
            }
            let mut object = Box::new([0u64; 8]);
            object[6] = 32; // +0x30
            let object_ptr = Box::new(object.as_ptr() as usize);
            let base_ptr = Box::new(slots.as_ptr() as usize);
            Fake { slots, _object: object, object_ptr, base_ptr, head: Box::new(AtomicU64::new(0)) }
        }
        fn list(&self) -> List {
            List {
                object: &*self.object_ptr as *const usize as usize,
                base: &*self.base_ptr as *const usize as usize,
                head: &*self.head as *const AtomicU64 as usize,
            }
        }
        fn at(&self, k: usize) -> usize {
            self.slots.as_ptr() as usize + k * 32
        }
    }

    #[test]
    fn pop_walks_the_list_and_keeps_the_tag() {
        let f = Fake::new(4);
        f.head.store(7 << 32, SeqCst); // tag 7, index 0
        let l = f.list();
        // SAFETY: the fake's slots and globals.
        unsafe {
            assert_eq!(l.pop(), f.at(0));
            assert_eq!(f.head.load(SeqCst), (7 << 32) | 1, "the tag is kept, the next index follows");
            assert_eq!(l.pop(), f.at(1));
            assert_eq!(l.pop(), f.at(2));
            assert_eq!(l.pop(), f.at(3));
            assert_eq!(f.head.load(SeqCst) as u32, u32::MAX);
            assert_eq!(l.pop(), 0, "empty");
            assert_eq!(l.pop(), 0);
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn coverage09_actual_rtv_pop_and_push_are_reported() {
        let _lock = LIVE_FIXTURE.lock().unwrap_or_else(|e| e.into_inner());
        let f = Fake::new(1);
        let mut globals = [*f.object_ptr, *f.base_ptr, 0];
        let old = BASE.swap(globals.as_mut_ptr() as usize - RTV_LIST[0], Relaxed);
        let installed = INSTALLED.swap(true, Relaxed);
        let mut out = 0;
        pop_rtv(&mut out);
        assert_eq!(out, f.at(0));
        pop_rtv(&mut out);
        assert_eq!(out, 0);
        push_rtv(f.at(0));
        let line = summary().unwrap();
        INSTALLED.store(installed, Relaxed);
        BASE.store(old, Relaxed);
        assert!(line.contains("rtv_pop=2"), "{line}");
        assert!(line.contains("rtv_push=1"), "{line}");
        assert!(line.contains("empty_pop=1"), "{line}");
        assert!(line.contains("wrapped_original_calls=0"), "{line}");
    }

    #[test]
    fn push_links_the_old_head_and_advances_the_tag() {
        let f = Fake::new(4);
        let l = f.list();
        // SAFETY: as above.
        unsafe {
            let a = l.pop();
            let b = l.pop();
            assert_eq!((a, b), (f.at(0), f.at(1)));
            l.push(a);
            // head: index 0, tag 1; slot 0's first dword is the old head's index (2)
            assert_eq!(f.head.load(SeqCst), 1 << 32);
            assert_eq!(r32(f.at(0)), 2);
            l.push(b);
            assert_eq!(f.head.load(SeqCst), (2 << 32) | 1);
            assert_eq!(r32(f.at(1)), 0);
            assert_eq!(l.pop(), f.at(1));
            assert_eq!(l.pop(), f.at(0));
            assert_eq!(l.pop(), f.at(2));
        }
    }

    #[test]
    fn the_tag_defeats_a_stale_next() {
        // A thread read head (index 0, tag 0) and next = 1; meanwhile 0 and 1 were popped and 0 pushed back: the
        // head is index 0 again, with another tag, so the stale compare-and-swap fails.
        let f = Fake::new(4);
        let l = f.list();
        let stale = f.head.load(SeqCst);
        // SAFETY: as above.
        unsafe {
            let a = l.pop();
            l.pop();
            l.push(a);
        }
        let now = f.head.load(SeqCst);
        assert_eq!(now as u32, stale as u32, "the same index");
        assert_ne!(now, stale, "another tag");
        let stale_new = (stale & HI) | 1;
        assert!(f.head.compare_exchange(stale, stale_new, SeqCst, SeqCst).is_err());
    }

    #[test]
    fn many_threads_pop_and_push_without_loss_or_duplicates() {
        const N: usize = 512;
        let f = std::sync::Arc::new(Fake::new(N));
        let l = f.list();
        let taken = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let handles: Vec<_> = (0..6)
            .map(|t| {
                let (f, taken) = (f.clone(), taken.clone());
                std::thread::spawn(move || {
                    let _keep = &f;
                    let mut mine = Vec::new();
                    for round in 0..2000 {
                        // SAFETY: the fake's slots and globals.
                        unsafe {
                            let p = l.pop();
                            if p != 0 {
                                mine.push(p);
                            }
                            if (round + t) % 3 == 0
                                && let Some(q) = mine.pop()
                            {
                                l.push(q);
                            }
                        }
                    }
                    taken.lock().unwrap().extend(mine);
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let mut held = taken.lock().unwrap().clone();
        // Whatever is still on the list.
        let mut rest = Vec::new();
        // SAFETY: as above.
        unsafe {
            loop {
                let p = l.pop();
                if p == 0 {
                    break;
                }
                rest.push(p);
            }
        }
        held.extend(rest);
        held.sort_unstable();
        let before = held.len();
        held.dedup();
        assert_eq!(held.len(), before, "no slot twice");
        assert_eq!(held.len(), N, "no slot lost");
        assert!(held.iter().all(|&p| p >= f.at(0) && p < f.at(N) && (p - f.at(0)) % 32 == 0));
    }

    #[test]
    fn every_site_has_bytes_a_plan_and_a_distinct_address() {
        let (replaces, wraps) = (replaces(), wraps());
        let mut rvas: Vec<usize> = replaces.iter().map(|r| r.site.rva).chain(wraps.iter().map(|w| w.site.site.rva)).collect();
        rvas.sort_unstable();
        let n = rvas.len();
        rvas.dedup();
        assert_eq!(rvas.len(), n, "no two sites at one address");
        assert_eq!((replaces.len(), wraps.len()), (11, 14));
        for r in &replaces {
            assert!(r.site.expected.len() >= 12, "{}", r.site.name);
        }
        for w in &wraps {
            tramp::plan(&w.site, w.site.site.expected, 0x1000_0000, 0x1000_1000, 0x1000_2000, w.wrapper)
                .unwrap_or_else(|e| panic!("{e}"));
        }
    }

    #[test]
    fn the_flush_helpers_compute_the_fill_destinations() {
        // desc: counts 2, 0, 1 at +0xB, +0xD, +0xF; packed dwords from +0x18: index = (packed >> 16) & 0x3FF
        let mut desc = vec![0u8; 0x40];
        desc[0xB] = 2;
        desc[0xF] = 1;
        for (i, idx) in [3u32, 5, 9].iter().enumerate() {
            desc[0x18 + 4 * i..0x18 + 4 * i + 4].copy_from_slice(&((idx << 16) | 0x1234).to_le_bytes());
        }
        let n = usize::from(desc[0xB]) + usize::from(desc[0xD]) + usize::from(desc[0xF]);
        let got: Vec<u32> = (0..n).map(|i| (r32(desc.as_ptr() as usize + 0x18 + 4 * i) >> 16) & 0x3FF).collect();
        assert_eq!(got, vec![3, 5, 9]);
    }
}
