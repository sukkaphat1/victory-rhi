//! Additional logical allocation observation boundaries. HLOCAL/HGLOBAL
//! are opaque handles for movable allocations, not necessarily pointers.
//! Each family is sampled separately: all three may use native heaps.
use super::*;
use windows_sys::Win32::Foundation::{GlobalFree, HGLOBAL, HLOCAL, LocalFree};
use windows_sys::Win32::System::Memory::{GlobalAlloc, GlobalReAlloc, LocalAlloc, LocalReAlloc};

// Windows SDK winbase.h/minwinbase.h. These flags live outside the
// enabled windows-sys Memory feature, but have the same native value.
const GMEM_MODIFY: u32 = 0x0080;
const LMEM_MODIFY: u32 = 0x0080;

static LOCAL: Mutex<Option<Ledger>> = Mutex::new(None);
static GLOBAL: Mutex<Option<Ledger>> = Mutex::new(None);
static TASK: Mutex<Option<Ledger>> = Mutex::new(None);
const FAMILY: usize = 1;

fn book<T>(ledger: &Mutex<Option<Ledger>>, f: impl FnOnce(&mut Ledger) -> T) -> T {
    let error = unsafe { GetLastError() };
    let result = {
        let mut book = ledger.lock().unwrap_or_else(|e| e.into_inner());
        f(book.get_or_insert_with(Ledger::default))
    };
    unsafe { SetLastError(error) };
    result
}

fn snapshot(ledger: &Mutex<Option<Ledger>>) -> Option<Sample> {
    let book = ledger.try_lock().ok()?;
    match book.as_ref() {
        Some(book) => book.sample(),
        None => Ledger::default().sample(),
    }
}

fn allocate(ledger: &Mutex<Option<Ledger>>, bytes: usize, make: impl FnOnce() -> *mut c_void) -> *mut c_void {
    let ticket = book(ledger, |l| l.begin(FAMILY, 0, Op::Alloc));
    let result = make();
    victory_gpu::note_host_commit_changed();
    if let Some(ticket) = ticket {
        book(ledger, |l| l.finish(ticket, !result.is_null(), result as usize, bytes));
    }
    result
}

fn resize(ledger: &Mutex<Option<Ledger>>, old: *mut c_void, bytes: usize, modify: bool,
    make: impl FnOnce() -> *mut c_void) -> *mut c_void {
    let ticket = book(ledger, |l| l.begin(FAMILY, 0, Op::Realloc(old as usize)));
    let result = make();
    victory_gpu::note_host_commit_changed();
    if let Some(ticket) = ticket {
        book(ledger, |l| {
            // LMEM/GMEM_MODIFY changes flags, not the allocation size.
            // If a previously unobserved handle is successfully modified,
            // no requested-byte value can be assigned to it.
            if modify && !result.is_null() && ticket.old.is_none() { l.invalid = true; }
            let bytes = if modify { ticket.old.unwrap_or(0) } else { bytes };
            l.finish(ticket, !result.is_null(), result as usize, bytes);
        });
    }
    result
}

fn release(ledger: &Mutex<Option<Ledger>>, ptr: *mut c_void,
    free: impl FnOnce() -> *mut c_void) -> *mut c_void {
    let ticket = if ptr.is_null() { None } else {
        book(ledger, |l| l.begin(FAMILY, 0, Op::Free(ptr as usize)))
    };
    let result = free();
    if !ptr.is_null() { victory_gpu::note_host_commit_changed(); }
    if let Some(ticket) = ticket {
        // LocalFree/GlobalFree return NULL on success, not BOOL.
        book(ledger, |l| l.finish(ticket, result.is_null(), 0, 0));
    }
    result
}

extern "system" fn local_alloc(flags: u32, bytes: usize) -> HLOCAL {
    allocate(&LOCAL, bytes, || unsafe { LocalAlloc(flags, bytes) })
}
extern "system" fn local_realloc(handle: HLOCAL, bytes: usize, flags: u32) -> HLOCAL {
    resize(&LOCAL, handle, bytes, flags & LMEM_MODIFY != 0, || unsafe { LocalReAlloc(handle, bytes, flags) })
}
extern "system" fn local_free(handle: HLOCAL) -> HLOCAL {
    release(&LOCAL, handle, || unsafe { LocalFree(handle) })
}
extern "system" fn global_alloc(flags: u32, bytes: usize) -> HGLOBAL {
    allocate(&GLOBAL, bytes, || unsafe { GlobalAlloc(flags, bytes) })
}
extern "system" fn global_realloc(handle: HGLOBAL, bytes: usize, flags: u32) -> HGLOBAL {
    resize(&GLOBAL, handle, bytes, flags & GMEM_MODIFY != 0, || unsafe { GlobalReAlloc(handle, bytes, flags) })
}
extern "system" fn global_free(handle: HGLOBAL) -> HGLOBAL {
    release(&GLOBAL, handle, || unsafe { GlobalFree(handle) })
}

struct TaskApi {
    alloc: unsafe extern "system" fn(usize) -> *mut c_void,
    realloc: unsafe extern "system" fn(*mut c_void, usize) -> *mut c_void,
    free: unsafe extern "system" fn(*mut c_void),
}

fn task_api() -> Option<&'static TaskApi> {
    static API: OnceLock<Option<TaskApi>> = OnceLock::new();
    API.get_or_init(|| {
        // The documented ole32 task allocator exports may forward to
        // combase. Resolve the actual provider before exposing wrappers.
        macro_rules! host {
            ($name:literal) => {
                unsafe { std::mem::transmute(crate::host::function("ole32.dll", $name)?) }
            };
        }
        Some(TaskApi {
            alloc: host!("CoTaskMemAlloc"), realloc: host!("CoTaskMemRealloc"), free: host!("CoTaskMemFree"),
        })
    }).as_ref()
}

extern "system" fn task_alloc(bytes: usize) -> *mut c_void {
    allocate(&TASK, bytes, || unsafe { (task_api().unwrap().alloc)(bytes) })
}
extern "system" fn task_realloc(old: *mut c_void, bytes: usize) -> *mut c_void {
    let api = task_api().unwrap();
    if old.is_null() {
        return allocate(&TASK, bytes, || unsafe { (api.realloc)(old, bytes) });
    }
    if bytes == 0 {
        // Documented COM allocator contract: non-null old + zero frees.
        let ticket = book(&TASK, |l| l.begin(FAMILY, 0, Op::Free(old as usize)));
        let result = unsafe { (api.realloc)(old, bytes) };
        victory_gpu::note_host_commit_changed();
        if let Some(ticket) = ticket {
            book(&TASK, |l| {
                if !result.is_null() { l.invalid = true; }
                l.finish(ticket, true, 0, 0);
            });
        }
        return result;
    }
    resize(&TASK, old, bytes, false, || unsafe { (api.realloc)(old, bytes) })
}
extern "system" fn task_free(ptr: *mut c_void) {
    release(&TASK, ptr, || {
        unsafe { (task_api().unwrap().free)(ptr) };
        std::ptr::null_mut()
    });
}

macro_rules! export {
    ($name:literal, $f:ident) => { crate::HleExport { name: $name, address: $f as *const () as usize } };
}

pub(in super::super) fn win32_exports() -> [crate::HleExport; 6] {
    [
        export!("LocalAlloc", local_alloc), export!("LocalReAlloc", local_realloc), export!("LocalFree", local_free),
        export!("GlobalAlloc", global_alloc), export!("GlobalReAlloc", global_realloc), export!("GlobalFree", global_free),
    ]
}
pub(in super::super) fn com_exports() -> Option<[crate::HleExport; 3]> {
    task_api()?;
    Some([export!("CoTaskMemAlloc", task_alloc), export!("CoTaskMemRealloc", task_realloc), export!("CoTaskMemFree", task_free)])
}
pub(in super::super) fn local_sample() -> Option<Sample> { snapshot(&LOCAL) }
pub(in super::super) fn global_sample() -> Option<Sample> { snapshot(&GLOBAL) }
pub(in super::super) fn task_sample() -> Option<Sample> { task_api()?; snapshot(&TASK) }

#[test]
fn cpu_b145_local_global_movable_handles_reallocate_and_discard() {
    use windows_sys::Win32::System::Memory::{GMEM_MOVEABLE, LMEM_MOVEABLE, GlobalLock, GlobalUnlock, LocalLock, LocalUnlock};
    let local_before = local_sample().unwrap();
    let global_before = global_sample().unwrap();
    let local = local_alloc(LMEM_MOVEABLE, 32);
    let global = global_alloc(GMEM_MOVEABLE, 64);
    assert!(!local.is_null() && !global.is_null());
    let ptr = unsafe { LocalLock(local) };
    assert!(!ptr.is_null());
    unsafe { ptr.cast::<u8>().write(23); LocalUnlock(local); }
    let ptr = unsafe { GlobalLock(global) };
    assert!(!ptr.is_null());
    unsafe { ptr.cast::<u8>().write(45); GlobalUnlock(global); }
    let local = local_realloc(local, 4096, LMEM_MODIFY | LMEM_MOVEABLE);
    assert!(!local.is_null());
    assert_eq!(local_sample().unwrap().logical_bytes, local_before.logical_bytes + 32);
    let local = local_realloc(local, 96, LMEM_MOVEABLE);
    let global = global_realloc(global, 128, GMEM_MOVEABLE);
    assert!(!local.is_null() && !global.is_null());
    let ptr = unsafe { LocalLock(local) };
    assert_eq!(unsafe { ptr.cast::<u8>().read() }, 23);
    unsafe { LocalUnlock(local); }
    let ptr = unsafe { GlobalLock(global) };
    assert_eq!(unsafe { ptr.cast::<u8>().read() }, 45);
    unsafe { GlobalUnlock(global); }
    assert_eq!(local_sample().unwrap().logical_bytes, local_before.logical_bytes + 96);
    assert_eq!(global_sample().unwrap().logical_bytes, global_before.logical_bytes + 128);
    let global = global_realloc(global, 0, GMEM_MOVEABLE);
    assert!(!global.is_null());
    assert_eq!(global_sample().unwrap().logical_bytes, global_before.logical_bytes);
    assert_eq!(global_sample().unwrap().blocks, global_before.blocks + 1);
    assert!(local_free(local).is_null());
    assert!(global_free(global).is_null());
    assert_eq!(local_sample().unwrap(), local_before);
    assert_eq!(global_sample().unwrap(), global_before);
}

#[test]
fn cpu_b145_task_allocator_resize_zero_and_independent_logical_domains() {
    let before = task_sample().unwrap();
    let local_before = local_sample().unwrap();
    let global_before = global_sample().unwrap();
    let p = task_alloc(32);
    assert!(!p.is_null());
    unsafe { p.cast::<u8>().write(19); }
    let p = task_realloc(p, 128);
    assert!(!p.is_null());
    assert_eq!(unsafe { p.cast::<u8>().read() }, 19);
    assert_eq!(task_sample().unwrap().logical_bytes, before.logical_bytes + 128);
    assert!(task_realloc(p, 0).is_null());
    assert_eq!(task_sample().unwrap(), before);
    let q = task_realloc(std::ptr::null_mut(), 40);
    assert!(!q.is_null());
    assert_eq!(task_sample().unwrap().logical_bytes, before.logical_bytes + 40);
    task_free(q);
    task_free(std::ptr::null_mut());
    assert_eq!(task_sample().unwrap(), before);
    assert_eq!(local_sample().unwrap(), local_before);
    assert_eq!(global_sample().unwrap(), global_before);
}

#[test]
fn cpu_b145_misc_failed_mutations_keep_identity_and_last_error() {
    let ledger = Mutex::new(None);
    let ptr = 0x10000usize as *mut c_void;
    unsafe { SetLastError(42) };
    assert_eq!(allocate(&ledger, 32, || {
        assert_eq!(unsafe { GetLastError() }, 42);
        unsafe { SetLastError(43) };
        ptr
    }), ptr);
    assert_eq!(unsafe { GetLastError() }, 43);
    assert!(resize(&ledger, ptr, 64, false, || {
        unsafe { SetLastError(44) };
        std::ptr::null_mut()
    }).is_null());
    assert_eq!(unsafe { GetLastError() }, 44);
    assert_eq!(snapshot(&ledger).unwrap().logical_bytes, 32);
    assert_eq!(release(&ledger, ptr, || {
        unsafe { SetLastError(45) };
        ptr
    }), ptr);
    assert_eq!(unsafe { GetLastError() }, 45);
    assert_eq!(snapshot(&ledger).unwrap().logical_bytes, 32);
    assert_eq!(resize(&ledger, ptr, 1024, true, || ptr), ptr);
    assert_eq!(snapshot(&ledger).unwrap().logical_bytes, 32);
    assert!(release(&ledger, ptr, std::ptr::null_mut).is_null());
    assert_eq!(snapshot(&ledger).unwrap().blocks, 0);
}
