//! Logical ownership of successful guest Win32 heap calls.
//!
//! The native allocator remains authoritative. No host heap call runs with
//! our ledger locked; a missing observation cannot authorize a budget
//! reduction. Requested bytes are not heap commitment, and direct Rtl/CRT
//! or unwrapped native callers are not implied by this coverage.
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
use windows_sys::Win32::System::Memory::{
    HEAP_GENERATE_EXCEPTIONS, HeapAlloc, HeapCreate, HeapDestroy, HeapFree, HeapReAlloc,
};

const MAX_HEAPS: usize = 4096;
const MAX_BLOCKS: usize = 262144;

#[derive(Clone, Copy)]
struct Heap {
    generation: u64,
    created: bool,
    exceptions: bool,
    destroying: bool,
    active: usize,
}

#[derive(Default)]
struct Ledger {
    heaps: HashMap<usize, Heap>,
    blocks: HashMap<(usize, usize), usize>,
    generation: u64,
    inflight: usize,
    invalid: bool,
    unknown_successes: usize,
}

#[derive(Clone, Copy)]
enum Op {
    Alloc,
    Free(usize),
    Realloc(usize),
    Destroy,
}

struct Ticket {
    heap: usize,
    generation: u64,
    op: Op,
    old: Option<usize>,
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
        Some(Ticket { heap, generation: owner.generation, op, old })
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

fn book<T>(f: impl FnOnce(&mut Ledger) -> T) -> T {
    // Bookkeeping must not alter even the incoming native last-error value.
    let error = unsafe { GetLastError() };
    let result = f(&mut ledger().lock().unwrap_or_else(|e| e.into_inner()));
    unsafe { SetLastError(error) };
    result
}

pub(super) fn sample() -> Option<Sample> {
    ledger().try_lock().ok()?.sample()
}

extern "system" fn create(flags: u32, initial: usize, maximum: usize) -> *mut c_void {
    book(Ledger::begin_create);
    let heap = unsafe { HeapCreate(flags, initial, maximum) };
    book(|l| l.finish_create(heap as usize, flags));
    heap
}

extern "system" fn alloc(heap: *mut c_void, flags: u32, bytes: usize) -> *mut c_void {
    let ticket = book(|l| l.begin(heap as usize, flags, Op::Alloc));
    let ptr = unsafe { HeapAlloc(heap, flags, bytes) };
    if let Some(ticket) = ticket {
        book(|l| l.finish(ticket, !ptr.is_null(), ptr as usize, bytes));
    }
    ptr
}

extern "system" fn realloc(heap: *mut c_void, flags: u32, old: *const c_void, bytes: usize) -> *mut c_void {
    let ticket = book(|l| l.begin(heap as usize, flags, Op::Realloc(old as usize)));
    let ptr = unsafe { HeapReAlloc(heap, flags, old, bytes) };
    if let Some(ticket) = ticket {
        book(|l| l.finish(ticket, !ptr.is_null(), ptr as usize, bytes));
    }
    ptr
}

extern "system" fn free(heap: *mut c_void, flags: u32, ptr: *const c_void) -> i32 {
    let ticket = book(|l| l.begin(heap as usize, flags, Op::Free(ptr as usize)));
    let ok = unsafe { HeapFree(heap, flags, ptr) };
    if let Some(ticket) = ticket {
        book(|l| l.finish(ticket, ok != 0, 0, 0));
    }
    ok
}

extern "system" fn destroy(heap: *mut c_void) -> i32 {
    let ticket = book(|l| l.begin(heap as usize, 0, Op::Destroy));
    let ok = unsafe { HeapDestroy(heap) };
    if let Some(ticket) = ticket {
        book(|l| l.finish(ticket, ok != 0, 0, 0));
    }
    ok
}

pub(super) fn exports() -> [crate::HleExport; 5] {
    [
        crate::HleExport { name: "HeapCreate", address: create as *const () as usize },
        crate::HleExport { name: "HeapAlloc", address: alloc as *const () as usize },
        crate::HleExport { name: "HeapReAlloc", address: realloc as *const () as usize },
        crate::HleExport { name: "HeapFree", address: free as *const () as usize },
        crate::HleExport { name: "HeapDestroy", address: destroy as *const () as usize },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
