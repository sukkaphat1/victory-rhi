//! Logical ownership of successful guest Win32 heap calls.
//!
//! The native allocator remains authoritative. No host heap call runs with
//! our ledger locked; a missing observation cannot authorize a budget
//! reduction. Requested bytes are not heap commitment, and direct Rtl/CRT
//! or unwrapped native callers are not implied by the Win32 coverage.
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
use windows_sys::Win32::System::Memory::{
    HEAP_GENERATE_EXCEPTIONS, HEAP_NO_SERIALIZE, HeapAlloc, HeapCompact, HeapCreate, HeapDestroy, HeapFree, HeapReAlloc, HeapSetInformation,
};

const MAX_HEAPS: usize = 4096;
const MAX_BLOCKS: usize = 262144;
const MAX_COMMIT_EXTENTS: usize = 16384;

struct Heap {
    generation: u64,
    created: bool,
    exceptions: bool,
    destroying: bool,
    active: usize,
    standalone: bool,
    sequence: u64,
    attempted_epoch: u64,
    footprint: Option<commitment::Footprint>,
}

#[derive(Default)]
struct Ledger {
    heaps: HashMap<usize, Heap>,
    blocks: HashMap<(usize, usize), usize>,
    generation: u64,
    inflight: usize,
    invalid: bool,
    unknown_successes: usize,
    global_sequence: u64,
    global_active: usize,
    global_unknown: bool,
}

#[derive(Clone, Copy)]
enum Op {
    Alloc,
    Free(usize),
    Realloc(usize),
    Destroy,
    Compact,
}

struct Ticket {
    heap: usize,
    generation: u64,
    op: Op,
    old: Option<usize>,
    sequence: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Sample {
    pub(super) logical_bytes: usize,
    pub(super) blocks: usize,
    pub(super) created_heaps: usize,
    pub(super) unknown_successes: usize,
}

impl Ledger {
    fn insert_heap(&mut self, heap: usize, created: bool, exceptions: bool) -> bool {
        let Some(generation) = self.generation.checked_add(1) else {
            self.invalid = true;
            return false;
        };
        if heap == 0 || self.heaps.contains_key(&heap) || self.heaps.len() >= MAX_HEAPS
            || self.heaps.try_reserve(1).is_err() {
            self.invalid = true;
            return false;
        }
        self.generation = generation;
        self.heaps.insert(heap, Heap {
            generation, created, exceptions, destroying: false, active: 0,
            standalone: false, sequence: 0, attempted_epoch: 0, footprint: None,
        });
        true
    }

    fn begin_create(&mut self) {
        self.inflight += 1;
    }

    fn finish_create(&mut self, heap: usize, flags: u32) {
        self.inflight -= 1;
        if heap != 0 && !self.invalid {
            // If another thread obtained a recycled handle before the old
            // destroy wrapper returned, the ordering is not yet provable.
            // Refuse accounting, without altering either OS operation.
            self.insert_heap(heap, true, flags & HEAP_GENERATE_EXCEPTIONS != 0);
        }
    }

    fn begin(&mut self, heap: usize, flags: u32, op: Op) -> Option<Ticket> {
        if self.invalid { return None; }
        if !self.heaps.contains_key(&heap) && !self.insert_heap(heap, false, false) {
            return None;
        }
        let owner = self.heaps.get_mut(&heap).unwrap();
        // Any operation may change allocator-internal commitment. A
        // failed request is not proof that the backing stayed unchanged.
        owner.footprint = None;
        if flags & HEAP_NO_SERIALIZE != 0 { owner.standalone = false; }
        let Some(sequence) = owner.sequence.checked_add(1) else {
            self.invalid = true;
            return None;
        };
        owner.sequence = sequence;
        // Exception-generating calls can leave the wrapper through SEH
        // without a normal result. Never rely on their completion.
        if owner.exceptions || flags & HEAP_GENERATE_EXCEPTIONS != 0
            || owner.destroying || (matches!(op, Op::Destroy) && owner.active != 0) {
            self.invalid = true;
            return None;
        }
        owner.active += 1;
        owner.destroying = matches!(op, Op::Destroy);
        self.inflight += 1;
        // Remove a retiring block before the native call: a successful
        // free may make its address available to another allocation even
        // before this wrapper regains control.
        let old = match op {
            Op::Free(ptr) | Op::Realloc(ptr) => self.blocks.remove(&(heap, ptr)),
            _ => None,
        };
        Some(Ticket { heap, generation: owner.generation, op, old, sequence })
    }

    fn insert_block(&mut self, heap: usize, ptr: usize, bytes: usize) {
        let key = (heap, ptr);
        if ptr == 0 || self.blocks.contains_key(&key) || self.blocks.len() >= MAX_BLOCKS
            || self.blocks.try_reserve(1).is_err() {
            self.invalid = true;
            return;
        }
        self.blocks.insert(key, bytes);
    }

    fn finish(&mut self, ticket: Ticket, success: bool, ptr: usize, bytes: usize) {
        self.inflight -= 1;
        let Some(owner) = self.heaps.get_mut(&ticket.heap) else {
            self.invalid = true;
            return;
        };
        if owner.generation != ticket.generation {
            self.invalid = true;
            return;
        }
        owner.active -= 1;
        owner.destroying = false;
        if self.invalid { return; }
        match ticket.op {
            Op::Alloc if success => self.insert_block(ticket.heap, ptr, bytes),
            Op::Free(old_ptr) | Op::Realloc(old_ptr) => {
                if success {
                    if ticket.old.is_none() {
                        self.unknown_successes = self.unknown_successes.saturating_add(1);
                    }
                    if matches!(ticket.op, Op::Realloc(_)) {
                        self.insert_block(ticket.heap, ptr, bytes);
                    }
                } else if let Some(old_bytes) = ticket.old {
                    self.insert_block(ticket.heap, old_ptr, old_bytes);
                }
            }
            Op::Destroy if success => {
                self.blocks.retain(|&(heap, _), _| heap != ticket.heap);
                self.heaps.remove(&ticket.heap);
            }
            _ => {}
        }
    }

    fn sample(&self) -> Option<Sample> {
        if self.invalid || self.inflight != 0 { return None; }
        Some(Sample {
            logical_bytes: self.blocks.values().try_fold(0usize, |a, &b| a.checked_add(b))?,
            blocks: self.blocks.len(),
            created_heaps: self.heaps.values().filter(|heap| heap.created).count(),
            unknown_successes: self.unknown_successes,
        })
    }
}

fn ledger() -> &'static Mutex<Ledger> {
    static LEDGER: OnceLock<Mutex<Ledger>> = OnceLock::new();
    LEDGER.get_or_init(|| Mutex::new(Ledger::default()))
}

fn book_on<T>(ledger: &Mutex<Ledger>, f: impl FnOnce(&mut Ledger) -> T) -> T {
    // Bookkeeping must not alter even the incoming native last-error value.
    let error = unsafe { GetLastError() };
    let result = f(&mut ledger.lock().unwrap_or_else(|e| e.into_inner()));
    unsafe { SetLastError(error) };
    result
}

fn book<T>(f: impl FnOnce(&mut Ledger) -> T) -> T {
    let errors = commitment::Errors::capture();
    let result = book_on(ledger(), f);
    errors.restore();
    result
}

pub(super) fn sample() -> Option<Sample> {
    ledger().try_lock().ok()?.sample()
}

mod commitment;
mod shared;
pub(super) use shared::sample as shared_commitment_sample;

/// XMemDefault uses the runtime's Rust allocator. It is not necessarily
/// a native heap allocation (e.g. over-aligned requests can return an
/// interior pointer). Only the exact raw block returned by the real
/// allocator and verified by the shared heap walk may own a charge.
pub(super) fn default_allocate(observe: bool, bytes: usize, make: impl FnOnce() -> *mut u8) -> *mut u8 {
    let ticket = if observe {
        shared::process_heap().and_then(|heap| shared::begin(heap, 0, Op::Alloc))
    } else { None };
    let ptr = make();
    shared::finish(ticket, !ptr.is_null(), ptr as usize, Some(bytes));
    ptr
}

pub(super) fn default_release(observe: bool, ptr: *mut u8, free: impl FnOnce()) {
    let ticket = if observe {
        shared::process_heap().and_then(|heap| shared::begin(heap, 0, Op::Free(ptr as usize)))
    } else { None };
    free();
    shared::finish(ticket, true, 0, None);
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct CommitmentSample {
    pub(super) observed_heaps: usize,
    pub(super) standalone_heaps: usize,
    pub(super) measured_heaps: usize,
    pub(super) committed_bytes: usize,
    pub(super) extents: usize,
}

/// Return only the last complete walk of heaps with no subsequent
/// observed operation. Unknown/process heaps and dirty/unmeasurable
/// heaps are explicit exclusions. A guest-wide budget is not implied.
pub(super) fn commitment_sample() -> Option<CommitmentSample> {
    let errors = commitment::Errors::capture();
    let result = commitment_sample_inner();
    errors.restore();
    result
}

fn commitment_sample_inner() -> Option<CommitmentSample> {
    commitment::request();
    let l = ledger().try_lock().ok()?;
    if l.invalid || l.inflight != 0 { return None; }
    let mut result = CommitmentSample {
        observed_heaps: l.heaps.len(), standalone_heaps: 0, measured_heaps: 0,
        committed_bytes: 0, extents: 0,
    };
    let mut ranges = Vec::new();
    let mut queries = 65_536;
    for heap in l.heaps.values() {
        if !heap.standalone { continue; }
        result.standalone_heaps += 1;
        let Some(footprint) = &heap.footprint else { continue; };
        if !footprint.revalidate(&mut queries) { continue; }
        if ranges.len().checked_add(footprint.extents.len())? > MAX_COMMIT_EXTENTS { return None; }
        ranges.try_reserve(footprint.extents.len()).ok()?;
        for extent in &footprint.extents {
            ranges.push((extent.base, extent.end));
        }
        result.measured_heaps += 1;
        result.committed_bytes = result.committed_bytes.checked_add(footprint.committed()?)?;
        result.extents += footprint.extents.len();
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0)
        || !super::title_memory::heap_ranges_disjoint(&ranges)? { return None; }
    Some(result)
}

/// Creation is the first safe walk boundary: the native handle has not
/// yet been published to the guest. Rtl heaps with supplied storage,
/// custom parameters/locks or unknown flags cannot establish ownership.
fn finish_native_create(heap: *mut c_void, flags: u32, standalone: bool) {
    let errors = commitment::Errors::capture();
    victory_gpu::note_host_commit_changed();
    let standalone = standalone && !super::on_wine();
    let sequence = book(|l| (l.global_active == 0 && !l.global_unknown && !l.invalid).then_some(l.global_sequence));
    let footprint = if standalone && sequence.is_some() { commitment::walk(heap) } else { None };
    book(|l| {
        l.finish_create(heap as usize, flags);
        let coherent = sequence == Some(l.global_sequence) && l.global_active == 0 && !l.invalid;
        let standalone = standalone && !l.global_unknown;
        if let Some(owner) = l.heaps.get_mut(&(heap as usize)) {
            owner.standalone = standalone;
            owner.attempted_epoch = commitment::epoch();
            owner.footprint = if coherent { footprint } else { None };
        }
    });
    errors.restore();
}

/// Walk at most once per requested sampling epoch and heap, within
/// the still-active native operation. This avoids a new HeapLock at an
/// arbitrary XMem statistics call (and avoids a full walk on every
/// allocation). No ledger mutex is held across the native lock.
fn finish_native(ticket: Option<Ticket>, success: bool, ptr: usize, bytes: usize) {
    let errors = commitment::Errors::capture();
    // Even a failed allocation or realloc can change internal heap
    // commitment. Refresh real headroom, never infer bytes or a failure
    // code from APIs such as HeapAlloc that do not set LastError.
    victory_gpu::note_host_commit_changed();
    if let Some(ticket) = ticket {
        let walk = success && !matches!(ticket.op, Op::Destroy) && book(|l| {
            if l.invalid || l.global_active != 0 { return false; }
            let Some(owner) = l.heaps.get_mut(&ticket.heap) else { return false; };
            let epoch = commitment::epoch();
            if !owner.standalone || owner.generation != ticket.generation
                || owner.sequence != ticket.sequence || owner.active != 1
                || owner.attempted_epoch == epoch { return false; }
            owner.attempted_epoch = epoch;
            true
        });
        let footprint = if walk { commitment::walk(ticket.heap as *mut c_void) } else { None };
        book(|l| {
            if walk && !l.invalid && l.global_active == 0 {
                if let Some(owner) = l.heaps.get_mut(&ticket.heap) {
                    if owner.standalone && owner.generation == ticket.generation
                        && owner.sequence == ticket.sequence && owner.active == 1 {
                        owner.footprint = footprint;
                    }
                }
            }
            l.finish(ticket, success, ptr, bytes);
        });
    }
    errors.restore();
}

mod misc;
pub(super) use misc::{com_exports, global_sample, local_sample, task_sample, win32_exports};

extern "system" fn create(flags: u32, initial: usize, maximum: usize) -> *mut c_void {
    book(Ledger::begin_create);
    let heap = unsafe { HeapCreate(flags, initial, maximum) };
    if heap.is_null() && unsafe { GetLastError() } == windows_sys::Win32::Foundation::ERROR_COMMITMENT_LIMIT {
        let errors = commitment::Errors::capture();
        victory_gpu::note_host_commit_limit();
        errors.restore();
    }
    finish_native_create(heap, flags, flags == 0);
    heap
}

extern "system" fn alloc(heap: *mut c_void, flags: u32, bytes: usize) -> *mut c_void {
    let ticket = book(|l| l.begin(heap as usize, flags, Op::Alloc));
    let shared = shared::begin(heap as usize, flags, Op::Alloc);
    let ptr = unsafe { HeapAlloc(heap, flags, bytes) };
    shared::finish(shared, !ptr.is_null(), ptr as usize, Some(bytes));
    finish_native(ticket, !ptr.is_null(), ptr as usize, bytes);
    ptr
}

extern "system" fn realloc(heap: *mut c_void, flags: u32, old: *const c_void, bytes: usize) -> *mut c_void {
    let ticket = book(|l| l.begin(heap as usize, flags, Op::Realloc(old as usize)));
    let shared = shared::begin(heap as usize, flags, Op::Realloc(old as usize));
    let ptr = unsafe { HeapReAlloc(heap, flags, old, bytes) };
    shared::finish(shared, !ptr.is_null(), ptr as usize, Some(bytes));
    finish_native(ticket, !ptr.is_null(), ptr as usize, bytes);
    ptr
}

extern "system" fn free(heap: *mut c_void, flags: u32, ptr: *const c_void) -> i32 {
    let ticket = book(|l| l.begin(heap as usize, flags, Op::Free(ptr as usize)));
    let shared = shared::begin(heap as usize, flags, Op::Free(ptr as usize));
    let ok = unsafe { HeapFree(heap, flags, ptr) };
    shared::finish(shared, ok != 0, 0, None);
    finish_native(ticket, ok != 0, 0, 0);
    ok
}

extern "system" fn destroy(heap: *mut c_void) -> i32 {
    let ticket = book(|l| l.begin(heap as usize, 0, Op::Destroy));
    let shared = shared::begin(heap as usize, 0, Op::Destroy);
    let ok = unsafe { HeapDestroy(heap) };
    shared::finish(shared, ok != 0, 0, None);
    finish_native(ticket, ok != 0, 0, 0);
    ok
}

extern "system" fn compact(heap: *mut c_void, flags: u32) -> usize {
    let ticket = book(|l| l.begin(heap as usize, flags, Op::Compact));
    let shared = shared::begin(heap as usize, flags, Op::Compact);
    let result = unsafe { HeapCompact(heap, flags) };
    shared::finish(shared, result != 0, 0, None);
    // Zero also denotes no large free block. Compaction can mutate
    // backing even when there is no such block.
    finish_native(ticket, result != 0, 0, 0);
    result
}

// HeapOptimizeResources may decommit LFH caches for every heap when the
// handle is NULL. Keep global operations in flight until the native
// result, invalidate all prior snapshots and do not invent a null heap.
fn invalidate_all(l: &mut Ledger, known_class: bool) {
    if !known_class { l.global_unknown = true; }
    if let Some(sequence) = l.global_sequence.checked_add(1) {
        l.global_sequence = sequence;
    } else {
        l.invalid = true;
    }
    for owner in l.heaps.values_mut() {
        owner.footprint = None;
        owner.attempted_epoch = 0;
        if let Some(sequence) = owner.sequence.checked_add(1) {
            owner.sequence = sequence;
        } else {
            l.invalid = true;
        }
        if !known_class { owner.standalone = false; }
    }
}

fn begin_information(heap: usize, class: i32) -> Option<Ticket> {
    let known_class = matches!(class, 0 | 1 | 3);
    book(|l| {
        if heap == 0 {
            l.begin_create();
            l.global_active += 1;
            invalidate_all(l, known_class);
            return None;
        }
        let ticket = l.begin(heap, 0, Op::Compact);
        if !known_class {
            if let Some(owner) = l.heaps.get_mut(&heap) { owner.standalone = false; }
        }
        ticket
    })
}

fn finish_information(heap: usize, class: i32, ticket: Option<Ticket>, ok: bool) {
    if heap == 0 {
        book(|l| {
            invalidate_all(l, matches!(class, 0 | 1 | 3));
            l.inflight -= 1;
            l.global_active -= 1;
        });
    }
    finish_native(ticket, ok, 0, 0);
}

extern "system" fn set_information(heap: *mut c_void, class: i32, info: *const c_void, bytes: usize) -> i32 {
    let ticket = begin_information(heap as usize, class);
    let shared = shared::information_begin(heap as usize, class);
    let ok = unsafe { HeapSetInformation(heap, class, info, bytes) };
    shared::finish(shared, ok != 0, 0, None);
    finish_information(heap as usize, class, ticket, ok != 0);
    ok
}

pub(super) fn exports() -> [crate::HleExport; 7] {
    commitment::init();
    let _ = shared::process_heap();
    [
        crate::HleExport { name: "HeapCreate", address: create as *const () as usize },
        crate::HleExport { name: "HeapAlloc", address: alloc as *const () as usize },
        crate::HleExport { name: "HeapReAlloc", address: realloc as *const () as usize },
        crate::HleExport { name: "HeapFree", address: free as *const () as usize },
        crate::HleExport { name: "HeapDestroy", address: destroy as *const () as usize },
        crate::HleExport { name: "HeapCompact", address: compact as *const () as usize },
        crate::HleExport { name: "HeapSetInformation", address: set_information as *const () as usize },
    ]
}

// The native Windows 8+ RtlFreeHeap return is LOGICAL (32 bits).
// RtlDestroyHeap returns NULL on success, not a Win32 BOOL.
// RtlReAllocateHeap follows the native phnt signature. No CRT or
// kernel32 translation is performed on these guest import calls.
#[link(name = "ntdll")]
unsafe extern "system" {
    fn RtlCreateHeap(flags: u32, base: *const c_void, reserve: usize, commit: usize,
        lock: *const c_void, parameters: *const c_void) -> *mut c_void;
    fn RtlAllocateHeap(heap: *const c_void, flags: u32, bytes: usize) -> *mut c_void;
    fn RtlReAllocateHeap(heap: *const c_void, flags: u32, old: *const c_void, bytes: usize) -> *mut c_void;
    fn RtlFreeHeap(heap: *const c_void, flags: u32, ptr: *const c_void) -> u32;
    fn RtlDestroyHeap(heap: *const c_void) -> *mut c_void;
    fn RtlCompactHeap(heap: *const c_void, flags: u32) -> usize;
    fn RtlSetHeapInformation(heap: *const c_void, class: i32, info: *mut c_void, bytes: usize) -> i32;
}

extern "system" fn rtl_create(flags: u32, base: *const c_void, reserve: usize, commit: usize,
    lock: *const c_void, parameters: *const c_void) -> *mut c_void {
    book(Ledger::begin_create);
    let heap = unsafe { RtlCreateHeap(flags, base, reserve, commit, lock, parameters) };
    finish_native_create(heap, flags,
        base.is_null() && lock.is_null() && parameters.is_null() && flags & !2 == 0);
    heap
}

extern "system" fn rtl_alloc(heap: *const c_void, flags: u32, bytes: usize) -> *mut c_void {
    let ticket = book(|l| l.begin(heap as usize, flags, Op::Alloc));
    let shared = shared::begin(heap as usize, flags, Op::Alloc);
    let ptr = unsafe { RtlAllocateHeap(heap, flags, bytes) };
    shared::finish(shared, !ptr.is_null(), ptr as usize, Some(bytes));
    finish_native(ticket, !ptr.is_null(), ptr as usize, bytes);
    ptr
}

extern "system" fn rtl_realloc(heap: *const c_void, flags: u32, old: *const c_void, bytes: usize) -> *mut c_void {
    let ticket = book(|l| l.begin(heap as usize, flags, Op::Realloc(old as usize)));
    let shared = shared::begin(heap as usize, flags, Op::Realloc(old as usize));
    let ptr = unsafe { RtlReAllocateHeap(heap, flags, old, bytes) };
    shared::finish(shared, !ptr.is_null(), ptr as usize, Some(bytes));
    finish_native(ticket, !ptr.is_null(), ptr as usize, bytes);
    ptr
}

extern "system" fn rtl_free(heap: *const c_void, flags: u32, ptr: *const c_void) -> u32 {
    let ticket = book(|l| l.begin(heap as usize, flags, Op::Free(ptr as usize)));
    let shared = shared::begin(heap as usize, flags, Op::Free(ptr as usize));
    let result = unsafe { RtlFreeHeap(heap, flags, ptr) };
    shared::finish(shared, result != 0, 0, None);
    finish_native(ticket, result != 0, 0, 0);
    result
}

extern "system" fn rtl_destroy(heap: *const c_void) -> *mut c_void {
    let ticket = book(|l| l.begin(heap as usize, 0, Op::Destroy));
    let shared = shared::begin(heap as usize, 0, Op::Destroy);
    let result = unsafe { RtlDestroyHeap(heap) };
    shared::finish(shared, result.is_null(), 0, None);
    finish_native(ticket, result.is_null(), 0, 0);
    result
}

extern "system" fn rtl_compact(heap: *const c_void, flags: u32) -> usize {
    let ticket = book(|l| l.begin(heap as usize, flags, Op::Compact));
    let shared = shared::begin(heap as usize, flags, Op::Compact);
    let result = unsafe { RtlCompactHeap(heap, flags) };
    shared::finish(shared, result != 0, 0, None);
    finish_native(ticket, result != 0, 0, 0);
    result
}

extern "system" fn rtl_set_information(heap: *const c_void, class: i32, info: *mut c_void, bytes: usize) -> i32 {
    let ticket = begin_information(heap as usize, class);
    let shared = shared::information_begin(heap as usize, class);
    let status = unsafe { RtlSetHeapInformation(heap, class, info, bytes) };
    shared::finish(shared, status >= 0, 0, None);
    finish_information(heap as usize, class, ticket, status >= 0);
    status
}

pub(super) fn rtl_exports() -> [crate::HleExport; 7] {
    commitment::init();
    let _ = shared::process_heap();
    [
        crate::HleExport { name: "RtlCreateHeap", address: rtl_create as *const () as usize },
        crate::HleExport { name: "RtlAllocateHeap", address: rtl_alloc as *const () as usize },
        crate::HleExport { name: "RtlReAllocateHeap", address: rtl_realloc as *const () as usize },
        crate::HleExport { name: "RtlFreeHeap", address: rtl_free as *const () as usize },
        crate::HleExport { name: "RtlDestroyHeap", address: rtl_destroy as *const () as usize },
        crate::HleExport { name: "RtlCompactHeap", address: rtl_compact as *const () as usize },
        crate::HleExport { name: "RtlSetHeapInformation", address: rtl_set_information as *const () as usize },
    ]
}

// UCRT is a different observation boundary: its allocations may be backed
// by a native heap, and aligned pointers may not name the underlying block.
// Never add these requested bytes to the native heap or committed subtotal.
mod crt {
    use super::*;

    const NORMAL: usize = 1;
    const ALIGNED: usize = 2;
    static BOOK: OnceLock<Mutex<Ledger>> = OnceLock::new();
    static API: OnceLock<Option<Api>> = OnceLock::new();

    type P = *mut c_void;
    struct Api {
        malloc: unsafe extern "C" fn(usize) -> P,
        calloc: unsafe extern "C" fn(usize, usize) -> P,
        realloc: unsafe extern "C" fn(P, usize) -> P,
        recalloc: unsafe extern "C" fn(P, usize, usize) -> P,
        expand: unsafe extern "C" fn(P, usize) -> P,
        free: unsafe extern "C" fn(P),
        aligned_malloc: unsafe extern "C" fn(usize, usize) -> P,
        aligned_realloc: unsafe extern "C" fn(P, usize, usize) -> P,
        aligned_recalloc: unsafe extern "C" fn(P, usize, usize, usize) -> P,
        aligned_offset_malloc: unsafe extern "C" fn(usize, usize, usize) -> P,
        aligned_offset_realloc: unsafe extern "C" fn(P, usize, usize, usize) -> P,
        aligned_offset_recalloc: unsafe extern "C" fn(P, usize, usize, usize, usize) -> P,
        aligned_free: unsafe extern "C" fn(P),
        strdup: Option<unsafe extern "C" fn(*const i8) -> P>,
        wcsdup: Option<unsafe extern "C" fn(*const u16) -> P>,
        malloc_base: Option<unsafe extern "C" fn(usize) -> P>,
        calloc_base: Option<unsafe extern "C" fn(usize, usize) -> P>,
        realloc_base: Option<unsafe extern "C" fn(P, usize) -> P>,
        free_base: Option<unsafe extern "C" fn(P)>,
        heap_handle: Option<unsafe extern "C" fn() -> isize>,
        errno: unsafe extern "C" fn() -> *mut i32,
        doserrno: unsafe extern "C" fn() -> *mut u32,
    }

    fn api() -> Option<&'static Api> {
        API.get_or_init(|| {
            // Resolve the actual System32 provider before advertising any
            // of these imports. Never substitute another CRT's allocator.
            macro_rules! host {
                ($name:literal) => {
                    unsafe { std::mem::transmute(crate::host::function("ucrtbase.dll", $name)?) }
                };
            }
            macro_rules! optional {
                ($name:literal, $ty:ty) => {
                    crate::host::function("ucrtbase.dll", $name)
                        .map(|address| unsafe { std::mem::transmute::<usize, $ty>(address) })
                };
            }
            Some(Api {
                malloc: host!("malloc"), calloc: host!("calloc"),
                realloc: host!("realloc"), recalloc: host!("_recalloc"),
                expand: host!("_expand"), free: host!("free"),
                aligned_malloc: host!("_aligned_malloc"), aligned_realloc: host!("_aligned_realloc"),
                aligned_recalloc: host!("_aligned_recalloc"),
                aligned_offset_malloc: host!("_aligned_offset_malloc"),
                aligned_offset_realloc: host!("_aligned_offset_realloc"),
                aligned_offset_recalloc: host!("_aligned_offset_recalloc"),
                aligned_free: host!("_aligned_free"),
                strdup: crate::host::function("ucrtbase.dll", "_strdup")
                    .map(|p| unsafe { std::mem::transmute::<usize, unsafe extern "C" fn(*const i8) -> P>(p) }),
                wcsdup: crate::host::function("ucrtbase.dll", "_wcsdup")
                    .map(|p| unsafe { std::mem::transmute::<usize, unsafe extern "C" fn(*const u16) -> P>(p) }),
                malloc_base: optional!("_malloc_base", unsafe extern "C" fn(usize) -> P),
                calloc_base: optional!("_calloc_base", unsafe extern "C" fn(usize, usize) -> P),
                realloc_base: optional!("_realloc_base", unsafe extern "C" fn(P, usize) -> P),
                free_base: optional!("_free_base", unsafe extern "C" fn(P)),
                heap_handle: optional!("_get_heap_handle", unsafe extern "C" fn() -> isize),
                errno: host!("_errno"), doserrno: host!("__doserrno"),
            })
        }).as_ref()
    }

    fn preserve<T>(f: impl FnOnce(bool) -> T) -> T {
        let errors = commitment::Errors::capture();
        let a = api().expect("registered UCRT provider");
        // The actual CRT's thread-local error locations, not a Rust or
        // another CRT's errno. No heap call occurs inside the ledger lock.
        let errno = unsafe { (a.errno)() };
        let doserrno = unsafe { (a.doserrno)() };
        let e = (!errno.is_null()).then(|| unsafe { errno.read() });
        let d = (!doserrno.is_null()).then(|| unsafe { doserrno.read() });
        let result = f(e.is_some() && d.is_some());
        unsafe {
            if let Some(e) = e { errno.write(e); }
            if let Some(d) = d { doserrno.write(d); }
        }
        errors.restore();
        result
    }

    fn book<T>(f: impl FnOnce(&mut Ledger) -> T) -> T {
        preserve(|error_locations_valid| {
            book_on(BOOK.get_or_init(|| Mutex::new(Ledger::default())), |l| {
                if !error_locations_valid { l.invalid = true; }
                f(l)
            })
        })
    }

    fn shared_begin(family: usize, op: Op) -> Option<shared::Ticket> {
        if family != NORMAL { return None; }
        preserve(|valid| {
            // _get_heap_handle identifies the actual UCRT heap, never
            // assume every CRT/provider uses the default process heap.
            if !valid { return None; }
            let a = api()?;
            let handle = unsafe { (a.heap_handle?)() } as usize;
            shared::begin(handle, 0, op)
        })
    }

    fn shared_finish(ticket: Option<shared::Ticket>, success: bool, ptr: P, bytes: Option<usize>) {
        if ticket.is_none() { return; }
        preserve(|valid| {
            if valid { shared::finish(ticket, success, ptr as usize, bytes); }
            else { shared::cancel(ticket); }
        });
    }

    fn allocate(family: usize, bytes: Option<usize>, make: impl FnOnce() -> P) -> P {
        allocate_measured(family, make, |_| bytes)
    }

    fn allocate_measured(family: usize, make: impl FnOnce() -> P, measure: impl FnOnce(P) -> Option<usize>) -> P {
        let ticket = book(|l| l.begin(family, 0, Op::Alloc));
        let shared = shared_begin(family, Op::Alloc);
        let ptr = make();
        victory_gpu::note_host_commit_changed();
        let bytes = if ptr.is_null() { None } else { preserve(|_| measure(ptr)) };
        shared_finish(shared, !ptr.is_null(), ptr, bytes);
        if let Some(ticket) = ticket {
            book(|l| {
                if !ptr.is_null() && bytes.is_none() { l.invalid = true; }
                l.finish(ticket, !ptr.is_null(), ptr as usize, bytes.unwrap_or(0));
            });
        }
        ptr
    }

    fn resize(family: usize, old: P, bytes: Option<usize>, frees_zero: bool,
        make: impl FnOnce() -> P) -> P {
        if old.is_null() {
            return allocate(family, bytes, make);
        }
        // CRT realloc(p, 0) frees p. HeapReAlloc(p, 0) does not have
        // that contract. _expand is also not a free operation.
        let releases = frees_zero && bytes == Some(0);
        let op = if releases { Op::Free(old as usize) } else { Op::Realloc(old as usize) };
        let ticket = book(|l| l.begin(family, 0, op));
        let shared = shared_begin(family, op);
        let ptr = make();
        victory_gpu::note_host_commit_changed();
        shared_finish(shared, releases || !ptr.is_null(), ptr, bytes);
        if let Some(ticket) = ticket {
            book(|l| {
                if (releases && !ptr.is_null()) || (!ptr.is_null() && bytes.is_none()) {
                    l.invalid = true;
                }
                l.finish(ticket, releases || !ptr.is_null(), ptr as usize, bytes.unwrap_or(0));
            });
        }
        ptr
    }

    fn release(family: usize, ptr: P, free: impl FnOnce()) {
        // free(NULL) is a no-op, not evidence of a missing allocation.
        let ticket = if ptr.is_null() { None } else {
            book(|l| l.begin(family, 0, Op::Free(ptr as usize)))
        };
        let shared = if ptr.is_null() { None } else { shared_begin(family, Op::Free(ptr as usize)) };
        free();
        if !ptr.is_null() { victory_gpu::note_host_commit_changed(); }
        shared_finish(shared, true, std::ptr::null_mut(), None);
        if let Some(ticket) = ticket {
            book(|l| l.finish(ticket, true, 0, 0));
        }
    }

    fn alignment_valid(bytes: Option<usize>, align: usize, offset: usize) -> bool {
        align.is_power_of_two() && bytes.is_some_and(|n| offset == 0 || offset < n)
    }

    fn resize_aligned(old: P, bytes: Option<usize>, align: usize, offset: usize,
        make: impl FnOnce() -> P) -> P {
        // Invalid arguments can return through a user invalid-parameter
        // handler without freeing a zero-sized request. Do not infer it.
        if !alignment_valid(bytes, align, offset) || (!old.is_null() && bytes == Some(0)) {
            // We cannot prove the supplied alignment/offset matches the
            // original allocation. A zero-size NULL result alone cannot
            // distinguish release from an invalid-parameter refusal.
            book(|l| l.invalid = true);
            let ptr = make();
            victory_gpu::note_host_commit_changed();
            return ptr;
        }
        resize(ALIGNED, old, bytes, true, make)
    }

    extern "C" fn malloc(bytes: usize) -> P {
        allocate(NORMAL, Some(bytes), || unsafe { (api().unwrap().malloc)(bytes) })
    }
    extern "C" fn calloc(n: usize, bytes: usize) -> P {
        allocate(NORMAL, n.checked_mul(bytes), || unsafe { (api().unwrap().calloc)(n, bytes) })
    }
    extern "C" fn realloc(old: P, bytes: usize) -> P {
        resize(NORMAL, old, Some(bytes), true, || unsafe { (api().unwrap().realloc)(old, bytes) })
    }
    extern "C" fn recalloc(old: P, n: usize, bytes: usize) -> P {
        resize(NORMAL, old, n.checked_mul(bytes), true, || unsafe { (api().unwrap().recalloc)(old, n, bytes) })
    }
    extern "C" fn expand(old: P, bytes: usize) -> P {
        resize(NORMAL, old, Some(bytes), false, || unsafe { (api().unwrap().expand)(old, bytes) })
    }
    extern "C" fn free(ptr: P) {
        release(NORMAL, ptr, || unsafe { (api().unwrap().free)(ptr) });
    }
    extern "C" fn malloc_base(bytes: usize) -> P {
        allocate(NORMAL, Some(bytes), || unsafe { (api().unwrap().malloc_base.unwrap())(bytes) })
    }
    extern "C" fn calloc_base(n: usize, bytes: usize) -> P {
        allocate(NORMAL, n.checked_mul(bytes), || unsafe { (api().unwrap().calloc_base.unwrap())(n, bytes) })
    }
    extern "C" fn realloc_base(old: P, bytes: usize) -> P {
        resize(NORMAL, old, Some(bytes), true, || unsafe { (api().unwrap().realloc_base.unwrap())(old, bytes) })
    }
    extern "C" fn free_base(ptr: P) {
        release(NORMAL, ptr, || unsafe { (api().unwrap().free_base.unwrap())(ptr) });
    }
    extern "C" fn strdup(source: *const i8) -> P {
        allocate_measured(NORMAL, || unsafe { (api().unwrap().strdup.unwrap())(source) }, |ptr| {
            // Successful UCRT duplication returns a new, exclusively
            // owned NUL-terminated allocation. Never probe the input.
            Some(unsafe { std::ffi::CStr::from_ptr(ptr.cast()).to_bytes_with_nul().len() })
        })
    }
    extern "C" fn wcsdup(source: *const u16) -> P {
        allocate_measured(NORMAL, || unsafe { (api().unwrap().wcsdup.unwrap())(source) }, |ptr| {
            let mut len = 0usize;
            // Windows wchar_t is 16 bits; count code units including NUL.
            while unsafe { ptr.cast::<u16>().add(len).read() } != 0 {
                len = len.checked_add(1)?;
            }
            len.checked_add(1)?.checked_mul(std::mem::size_of::<u16>())
        })
    }
    extern "C" fn aligned_malloc(bytes: usize, align: usize) -> P {
        allocate(ALIGNED, Some(bytes), || unsafe { (api().unwrap().aligned_malloc)(bytes, align) })
    }
    extern "C" fn aligned_realloc(old: P, bytes: usize, align: usize) -> P {
        resize_aligned(old, Some(bytes), align, 0, || unsafe { (api().unwrap().aligned_realloc)(old, bytes, align) })
    }
    extern "C" fn aligned_recalloc(old: P, n: usize, bytes: usize, align: usize) -> P {
        resize_aligned(old, n.checked_mul(bytes), align, 0, || unsafe { (api().unwrap().aligned_recalloc)(old, n, bytes, align) })
    }
    extern "C" fn aligned_offset_malloc(bytes: usize, align: usize, offset: usize) -> P {
        allocate(ALIGNED, Some(bytes), || unsafe { (api().unwrap().aligned_offset_malloc)(bytes, align, offset) })
    }
    extern "C" fn aligned_offset_realloc(old: P, bytes: usize, align: usize, offset: usize) -> P {
        resize_aligned(old, Some(bytes), align, offset, || unsafe { (api().unwrap().aligned_offset_realloc)(old, bytes, align, offset) })
    }
    extern "C" fn aligned_offset_recalloc(old: P, n: usize, bytes: usize, align: usize, offset: usize) -> P {
        resize_aligned(old, n.checked_mul(bytes), align, offset, || unsafe { (api().unwrap().aligned_offset_recalloc)(old, n, bytes, align, offset) })
    }
    extern "C" fn aligned_free(ptr: P) {
        release(ALIGNED, ptr, || unsafe { (api().unwrap().aligned_free)(ptr) });
    }

    pub(super) fn sample() -> Option<Sample> {
        api()?;
        BOOK.get_or_init(|| Mutex::new(Ledger::default())).try_lock().ok()?.sample()
    }

    pub(super) fn exports() -> Option<Vec<crate::HleExport>> {
        let api = api()?;
        macro_rules! export {
            ($name:literal, $f:ident) => { crate::HleExport { name: $name, address: $f as *const () as usize } };
        }
        let mut exports = vec![
            export!("malloc", malloc), export!("calloc", calloc), export!("realloc", realloc),
            export!("_recalloc", recalloc), export!("_expand", expand), export!("free", free),
            export!("_aligned_malloc", aligned_malloc), export!("_aligned_realloc", aligned_realloc),
            export!("_aligned_recalloc", aligned_recalloc), export!("_aligned_offset_malloc", aligned_offset_malloc),
            export!("_aligned_offset_realloc", aligned_offset_realloc),
            export!("_aligned_offset_recalloc", aligned_offset_recalloc), export!("_aligned_free", aligned_free),
        ];
        if api.strdup.is_some() { exports.push(export!("_strdup", strdup)); }
        if api.wcsdup.is_some() { exports.push(export!("_wcsdup", wcsdup)); }
        if api.malloc_base.is_some() { exports.push(export!("_malloc_base", malloc_base)); }
        if api.calloc_base.is_some() { exports.push(export!("_calloc_base", calloc_base)); }
        if api.realloc_base.is_some() { exports.push(export!("_realloc_base", realloc_base)); }
        if api.free_base.is_some() { exports.push(export!("_free_base", free_base)); }
        Some(exports)
    }

    #[test]
    fn cpu_b150_actual_ucrt_base_imports_share_normal_ownership_and_errors() {
        let a = api().unwrap();
        assert!(a.calloc_base.is_some() && a.free_base.is_some());
        let exports = exports().unwrap();
        assert!(exports.iter().any(|e| e.name == "_calloc_base"));
        assert!(exports.iter().any(|e| e.name == "_free_base"));
        let before = sample().unwrap();
        let shared_before = shared::sample().unwrap();
        let p = calloc_base(2, 1 << 20);
        assert!(!p.is_null());
        assert!(unsafe { std::slice::from_raw_parts(p.cast::<u8>(), 256) }.iter().all(|&x| x == 0));
        assert_eq!(sample().unwrap().logical_bytes, before.logical_bytes + (2 << 20));
        let observed = shared::sample().unwrap();
        if unsafe { (a.heap_handle.unwrap())() } as usize == shared::process_heap().unwrap() {
            assert_eq!(observed.candidates, shared_before.candidates + 1);
            assert_eq!(observed.measured, shared_before.measured + 1);
        }
        free(p);
        assert_eq!(sample().unwrap(), before);
        assert_eq!(shared::sample().unwrap(), shared_before);
        let p = malloc(128);
        assert!(!p.is_null());
        unsafe { (a.errno)().write(42); (a.doserrno)().write(43); SetLastError(44); }
        free_base(p);
        assert_eq!(unsafe { (a.errno)().read() }, 42);
        assert_eq!(unsafe { (a.doserrno)().read() }, 43);
        assert_eq!(sample().unwrap(), before);
    }

    #[test]
    fn cpu_b140_crt_zero_resize_and_aligned_roundtrip() {
        let a = api().unwrap();
        let before = sample().unwrap();
        unsafe { (a.errno)().write(42); (a.doserrno)().write(43); SetLastError(44); }
        book(|_| {});
        assert_eq!(unsafe { (a.errno)().read() }, 42);
        assert_eq!(unsafe { (a.doserrno)().read() }, 43);
        assert_eq!(unsafe { GetLastError() }, 44);
        let p = calloc(4, 16);
        assert!(!p.is_null());
        assert!(unsafe { std::slice::from_raw_parts(p.cast::<u8>(), 64) }.iter().all(|&b| b == 0));
        unsafe { p.cast::<u8>().write_bytes(7, 64); }
        let p = recalloc(p, 8, 16);
        assert!(!p.is_null());
        let data = unsafe { std::slice::from_raw_parts(p.cast::<u8>(), 128) };
        assert!(data[..64].iter().all(|&b| b == 7));
        assert!(data[64..].iter().all(|&b| b == 0));
        assert_eq!(sample().unwrap().logical_bytes, before.logical_bytes + 128);
        assert!(realloc(p, 0).is_null());
        let p = aligned_offset_malloc(128, 64, 16);
        assert!(!p.is_null());
        assert_eq!((p as usize + 16) % 64, 0);
        let p = aligned_offset_recalloc(p, 2, 128, 64, 16);
        assert!(!p.is_null());
        assert_eq!((p as usize + 16) % 64, 0);
        assert_eq!(sample().unwrap().logical_bytes, before.logical_bytes + 256);
        aligned_free(p);
        free(std::ptr::null_mut());
        assert_eq!(sample().unwrap(), before);
    }

    #[test]
    fn cpu_b140_crt_failed_resize_preserves_ownership() {
        let before = sample().unwrap();
        let ptr = malloc(24);
        assert!(!ptr.is_null());
        // Exercise the actual resize bookkeeping without asking the native
        // allocator for an enormous block or invoking an invalid handler.
        assert!(resize(NORMAL, ptr, Some(48), true, std::ptr::null_mut).is_null());
        assert_eq!(sample().unwrap().logical_bytes, before.logical_bytes + 24);
        free(ptr);
        assert_eq!(sample().unwrap(), before);
    }

    #[test]
    fn cpu_b144_crt_duplicate_strings_share_normal_heap_lifetime() {
        let a = api().unwrap();
        let before = sample().unwrap();
        let narrow = b"guest\0";
        let wide = [0xd83du16, 0xde00, 65, 0];
        unsafe { (a.errno)().write(42); (a.doserrno)().write(43); SetLastError(44); }
        let p = strdup(narrow.as_ptr().cast());
        assert!(!p.is_null());
        assert_eq!(unsafe { std::slice::from_raw_parts(p.cast::<u8>(), narrow.len()) }, narrow);
        assert_eq!(unsafe { (a.errno)().read() }, 42);
        assert_eq!(unsafe { (a.doserrno)().read() }, 43);
        assert_eq!(sample().unwrap().logical_bytes, before.logical_bytes + narrow.len());
        let q = wcsdup(wide.as_ptr());
        assert!(!q.is_null());
        assert_eq!(unsafe { std::slice::from_raw_parts(q.cast::<u16>(), wide.len()) }, &wide);
        assert_eq!(sample().unwrap().logical_bytes, before.logical_bytes + narrow.len() + wide.len() * 2);
        let p = realloc(p, 16);
        assert!(!p.is_null());
        assert_eq!(sample().unwrap().logical_bytes, before.logical_bytes + 16 + wide.len() * 2);
        free(p);
        free(q);
        assert_eq!(sample().unwrap(), before);
        let empty = wcsdup([0u16].as_ptr());
        assert!(!empty.is_null());
        assert_eq!(sample().unwrap().logical_bytes, before.logical_bytes + 2);
        free(empty);
        assert_eq!(sample().unwrap(), before);
    }
}

pub(super) fn crt_sample() -> Option<Sample> { crt::sample() }
pub(super) fn crt_exports() -> Option<Vec<crate::HleExport>> { crt::exports() }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_b149_native_heap_commitment_follows_actual_regions_and_retirement() {
        commitment::init();
        let before = commitment_sample().unwrap();
        let heap = create(0, 0, 0);
        assert!(!heap.is_null());
        let initial = commitment_sample().unwrap();
        assert_eq!(initial.standalone_heaps, before.standalone_heaps + 1);
        assert_eq!(initial.measured_heaps, before.measured_heaps + 1, "initial full native heap walk");
        assert!(initial.committed_bytes > before.committed_bytes);
        // Exercise a native large-block region as well as the ordinary
        // heap segment. The former has no PROCESS_HEAP_REGION header.
        let ptr = alloc(heap, 0, 2 << 20);
        assert!(!ptr.is_null());
        let grown = commitment_sample().unwrap();
        assert_eq!(grown.measured_heaps, initial.measured_heaps);
        assert!(grown.committed_bytes >= initial.committed_bytes + (2 << 20));
        assert!(grown.extents > initial.extents);
        unsafe { ptr.cast::<u8>().write(37); }
        let ptr = rtl_realloc(heap, 0, ptr, 4 << 20);
        assert!(!ptr.is_null());
        assert_eq!(unsafe { ptr.cast::<u8>().read() }, 37);
        let resized = commitment_sample().unwrap();
        assert_eq!(resized.measured_heaps, grown.measured_heaps);
        assert!(resized.committed_bytes >= initial.committed_bytes + (4 << 20));
        assert_ne!(free(heap, 0, ptr), 0);
        let released = commitment_sample().unwrap();
        assert_eq!(released.measured_heaps, initial.measured_heaps);
        assert!(released.committed_bytes < resized.committed_bytes);
        assert_ne!(destroy(heap), 0);
        assert_eq!(commitment_sample().unwrap(), before);
    }

    #[test]
    fn cpu_b149_native_heap_refuses_unknown_no_serialize_and_dirty_samples() {
        commitment::init();
        let before = commitment_sample().unwrap();
        let heap = create(HEAP_NO_SERIALIZE, 0, 0);
        assert!(!heap.is_null());
        let skipped = commitment_sample().unwrap();
        assert_eq!(skipped.observed_heaps, before.observed_heaps + 1);
        assert_eq!(skipped.standalone_heaps, before.standalone_heaps);
        assert_eq!(skipped.committed_bytes, before.committed_bytes);
        let p = alloc(heap, 0, 64);
        assert!(!p.is_null());
        assert_ne!(free(heap, 0, p), 0);
        assert_ne!(destroy(heap), 0);
        assert_eq!(commitment_sample().unwrap(), before);
        let heap = create(0, 0, 0);
        let first = commitment_sample().unwrap();
        let p = alloc(heap, 0, 64); // samples the requested epoch
        let q = alloc(heap, 0, 64); // invalidates without another walk
        assert!(!p.is_null() && !q.is_null());
        let dirty = commitment_sample().unwrap();
        assert_eq!(dirty.standalone_heaps, first.standalone_heaps);
        assert_eq!(dirty.measured_heaps, before.measured_heaps);
        assert_eq!(dirty.committed_bytes, before.committed_bytes);
        assert_ne!(free(heap, 0, p), 0);
        assert_ne!(free(heap, 0, q), 0);
        assert_ne!(destroy(heap), 0);
        assert_eq!(commitment_sample().unwrap(), before);
        // A heap created outside the observed import boundary is not
        // ours to walk, even if a later wrapped allocation succeeds.
        let unknown = unsafe { HeapCreate(0, 0, 0) };
        assert!(!unknown.is_null());
        let p = alloc(unknown, 0, 64);
        assert!(!p.is_null());
        let sample = commitment_sample().unwrap();
        assert_eq!(sample.observed_heaps, before.observed_heaps + 1);
        assert_eq!(sample.standalone_heaps, before.standalone_heaps);
        assert_eq!(sample.committed_bytes, before.committed_bytes);
        assert_ne!(free(unknown, 0, p), 0);
        assert_ne!(destroy(unknown), 0);
        assert_eq!(commitment_sample().unwrap(), before);
    }

    #[test]
    fn cpu_b149_native_heap_compact_and_information_invalidate_backing() {
        commitment::init();
        let before = commitment_sample().unwrap();
        let heap = create(0, 0, 0);
        let initial = commitment_sample().unwrap();
        assert_eq!(initial.measured_heaps, before.measured_heaps + 1);
        let p = alloc(heap, 0, 256);
        assert!(!p.is_null());
        commitment_sample().unwrap();
        let result = compact(heap, 0);
        let compacted = commitment_sample().unwrap();
        assert_eq!(compacted.measured_heaps, if result != 0 { initial.measured_heaps } else { before.measured_heaps });
        // Use the same actual native heap through the Rtl entrypoint.
        let result = rtl_compact(heap, 0);
        let compacted = commitment_sample().unwrap();
        assert_eq!(compacted.measured_heaps, if result != 0 { initial.measured_heaps } else { before.measured_heaps });
        let mut mode = 0u32;
        let expected = unsafe { RtlSetHeapInformation(heap, 0, (&raw mut mode).cast(), size_of::<u32>()) };
        let status = rtl_set_information(heap, 0, (&raw mut mode).cast(), size_of::<u32>());
        assert_eq!(status, expected); // preserve native NTSTATUS, not a BOOL
        let refreshed = commitment_sample().unwrap();
        assert_eq!(refreshed.measured_heaps, if status >= 0 { initial.measured_heaps } else { before.measured_heaps });
        let expected = unsafe { HeapSetInformation(heap, 0, (&raw const mode).cast(), size_of::<u32>()) };
        assert_eq!(set_information(heap, 0, (&raw const mode).cast(), size_of::<u32>()), expected);
        let _ = commitment_sample().unwrap();
        assert_ne!(free(heap, 0, p), 0);
        assert_ne!(destroy(heap), 0);
        assert_eq!(commitment_sample().unwrap(), before);
    }

    #[test]
    fn cpu_b139_realloc_failure_and_address_reuse() {
        let mut l = Ledger::default();
        l.begin_create();
        l.finish_create(10, 0);
        let a = l.begin(10, 0, Op::Alloc).unwrap();
        assert!(l.sample().is_none());
        l.finish(a, true, 100, 64);
        let r = l.begin(10, 0, Op::Realloc(100)).unwrap();
        l.finish(r, false, 0, 128);
        assert_eq!(l.sample().unwrap().logical_bytes, 64);
        let f = l.begin(10, 0, Op::Free(100)).unwrap();
        let a = l.begin(10, 0, Op::Alloc).unwrap();
        l.finish(a, true, 100, 32);
        assert!(l.sample().is_none());
        l.finish(f, true, 0, 0);
        assert_eq!(l.sample().unwrap().logical_bytes, 32);
        let r = l.begin(10, 0, Op::Realloc(100)).unwrap();
        l.finish(r, true, 200, 96);
        assert_eq!(l.sample().unwrap().logical_bytes, 96);
        assert_eq!(l.sample().unwrap().blocks, 1);
    }

    #[test]
    fn cpu_b139_destroy_failure_and_generation() {
        let mut l = Ledger::default();
        l.begin_create();
        l.finish_create(10, 0);
        let a = l.begin(10, 0, Op::Alloc).unwrap();
        let generation = a.generation;
        l.finish(a, true, 100, 64);
        let d = l.begin(10, 0, Op::Destroy).unwrap();
        l.finish(d, false, 0, 0);
        assert_eq!(l.sample().unwrap().logical_bytes, 64);
        let d = l.begin(10, 0, Op::Destroy).unwrap();
        l.finish(d, true, 0, 0);
        assert_eq!(l.sample().unwrap().logical_bytes, 0);
        l.begin_create();
        l.finish_create(10, 0);
        let a = l.begin(10, 0, Op::Alloc).unwrap();
        assert_ne!(a.generation, generation);
        l.finish(a, true, 100, 16);
        assert_eq!(l.sample().unwrap().created_heaps, 1);
        assert_eq!(l.sample().unwrap().logical_bytes, 16);
    }

    #[test]
    fn cpu_b139_unknown_and_exception_paths_cannot_invent_coverage() {
        let mut l = Ledger::default();
        let f = l.begin(10, 0, Op::Free(100)).unwrap();
        l.finish(f, true, 0, 0);
        assert_eq!(l.sample().unwrap().unknown_successes, 1);
        assert_eq!(l.sample().unwrap().created_heaps, 0);
        assert!(l.begin(10, HEAP_GENERATE_EXCEPTIONS, Op::Alloc).is_none());
        assert!(l.sample().is_none());
    }

    #[test]
    fn cpu_b139_native_heap_roundtrip_preserves_data_and_last_error() {
        unsafe { SetLastError(1234) };
        book(|_| {});
        assert_eq!(unsafe { GetLastError() }, 1234);
        let before = sample().unwrap();
        let heap = create(0, 0, 0);
        assert!(!heap.is_null());
        let ptr = alloc(heap, 0, 64);
        assert!(!ptr.is_null());
        unsafe { ptr.cast::<u8>().write_bytes(0x5a, 64) };
        let next = realloc(heap, 0, ptr, 128);
        assert!(!next.is_null());
        assert!(unsafe { std::slice::from_raw_parts(next.cast::<u8>(), 64) }
            .iter().all(|&byte| byte == 0x5a));
        assert_eq!(sample().unwrap().logical_bytes, before.logical_bytes + 128);
        assert_ne!(free(heap, 0, next), 0);
        assert_ne!(destroy(heap), 0);
        assert_eq!(sample().unwrap(), before);
    }

    #[test]
    fn cpu_b140_win32_and_rtl_share_exact_heap_ownership() {
        let before = sample().unwrap();
        let heap = rtl_create(2, std::ptr::null(), 0, 0, std::ptr::null(), std::ptr::null());
        assert!(!heap.is_null());
        let ptr = alloc(heap, 0, 48);
        assert!(!ptr.is_null());
        unsafe { ptr.cast::<u8>().write_bytes(0x37, 48) };
        let ptr = rtl_realloc(heap, 0, ptr, 96);
        assert!(!ptr.is_null());
        assert!(unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), 48) }
            .iter().all(|&byte| byte == 0x37));
        assert_eq!(sample().unwrap().logical_bytes, before.logical_bytes + 96);
        assert_ne!(rtl_free(heap, 0, ptr), 0);
        let ptr = rtl_alloc(heap, 0, 32);
        assert!(!ptr.is_null());
        assert_ne!(free(heap, 0, ptr), 0);
        assert!(rtl_destroy(heap).is_null());
        assert_eq!(sample().unwrap(), before);
    }
}
