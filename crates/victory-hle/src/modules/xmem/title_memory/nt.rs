//! Native guest VM imports. The kernel owns validation and mutation of
//! the caller's in/out pointers. Bookkeeping only observes guarded copies.
use super::*;
use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, PAGE_GUARD, PAGE_NOACCESS};

type Allocate = unsafe extern "system" fn(HANDLE, *mut *mut c_void, usize, *mut usize, u32, u32) -> i32;
type AllocateEx = unsafe extern "system" fn(HANDLE, *mut *mut c_void, *mut usize, u32, u32, *mut MEM_EXTENDED_PARAMETER, u32) -> i32;
type Free = unsafe extern "system" fn(HANDLE, *mut *mut c_void, *mut usize, u32) -> i32;
type Protect = unsafe extern "system" fn(HANDLE, *mut *mut c_void, *mut usize, u32, *mut u32) -> i32;

struct Api {
    allocate: Allocate,
    allocate_ex: Option<AllocateEx>,
    free: Free,
    protect: Option<Protect>,
    get_status: unsafe extern "system" fn() -> i32,
    set_status: unsafe extern "system" fn(i32),
}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| {
        macro_rules! host {
            ($name:literal) => {
                unsafe { std::mem::transmute(crate::host::function("ntdll.dll", $name)?) }
            };
        }
        Some(Api {
            allocate: host!("NtAllocateVirtualMemory"),
            allocate_ex: crate::host::function("ntdll.dll", "NtAllocateVirtualMemoryEx")
                .map(|address| unsafe { std::mem::transmute::<usize, AllocateEx>(address) }),
            free: host!("NtFreeVirtualMemory"),
            protect: crate::host::function("ntdll.dll", "NtProtectVirtualMemory")
                .map(|address| unsafe { std::mem::transmute::<usize, Protect>(address) }),
            get_status: host!("RtlGetLastNtStatus"),
            set_status: host!("RtlSetLastWin32ErrorAndNtStatusFromNtStatus"),
        })
    }).as_ref()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ThreadErrors {
    win32: u32,
    nt: i32,
}

impl ThreadErrors {
    fn capture(api: &Api) -> Self {
        Self { win32: unsafe { GetLastError() }, nt: unsafe { (api.get_status)() } }
    }

    fn restore(self, api: &Api) {
        // This Rtl helper sets the TEB's last NT status and its mapped
        // Win32 error. Restore the actual Win32 value independently.
        unsafe { (api.set_status)(self.nt); SetLastError(self.win32); }
    }
}

/// Copy a pointer-sized value using a kernel-mediated read. Never
/// dereference the title's raw in/out pointers in Rust. Avoid touching
/// known guard pages (their one-shot semantics belong to the caller).
/// Concurrent protection changes may still make the copy fail.
fn probe_word(address: usize) -> Option<usize> {
    let end = address.checked_add(std::mem::size_of::<usize>())?;
    let mut at = address;
    while at < end {
        let info = query(at)?;
        if info.State != MEM_COMMIT || info.Protect & (PAGE_GUARD | PAGE_NOACCESS) != 0 {
            return None;
        }
        let next = (info.BaseAddress as usize).checked_add(info.RegionSize)?;
        if next <= at { return None; }
        at = next;
    }
    let mut value = 0usize;
    let mut copied = 0usize;
    let bytes = std::mem::size_of::<usize>();
    let ok = unsafe {
        ReadProcessMemory(GetCurrentProcess(), address as *const c_void,
            (&mut value as *mut usize).cast(), bytes, &mut copied)
    };
    (ok != 0 && copied == bytes).then_some(value)
}

#[derive(Clone, Copy)]
struct Range {
    base: usize,
    size: usize,
}

fn probe_range(base: *mut *mut c_void, size: *mut usize) -> Option<Range> {
    let b = base as usize;
    let s = size as usize;
    let width = std::mem::size_of::<usize>();
    // Overlapping outputs cannot prove the original or final tuple.
    if b < s.checked_add(width)? && s < b.checked_add(width)? { return None; }
    Some(Range { base: probe_word(b)?, size: probe_word(s)? })
}

#[derive(Clone, Copy)]
enum Operation { Allocate(u32), Free(u32) }

fn record(ledger: &mut PrivateLedger, op: Operation, before: Range, after: Range) {
    match op {
        Operation::Allocate(kind) => {
            if creates_private_owner(before.base as *const c_void, kind) {
                ledger.record_allocation(after.base, Some(after.size));
            }
        }
        Operation::Free(MEM_RELEASE) => {
            if before.base == 0 || after.base == 0 {
                ledger.invalid = true;
                return;
            }
            ledger.release_native_range(before.base, before.size, after.base, after.size);
        }
        Operation::Free(kind) if kind == MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER => {
            if after.base == 0 || after.size == 0 { ledger.invalid = true; }
            else { ledger.restore_placeholder(after.base); }
        }
        Operation::Free(MEM_DECOMMIT) => {
            // Retain reservation identity. Sampling walks the actual
            // committed subranges after a successful native decommit.
        }
        Operation::Free(kind) if kind == MEM_RELEASE | 1 => {
            // MEM_COALESCE_PLACEHOLDERS changes no private backing.
        }
        Operation::Free(_) => ledger.invalid = true,
    }
}

fn transaction(api: &Api, ledger: &Mutex<PrivateLedger>, process: HANDLE,
    base: *mut *mut c_void, size: *mut usize, op: Operation, call: impl FnOnce() -> i32) -> i32 {
    let input = ThreadErrors::capture(api);
    let scope = process_scope(process, false);
    if scope == ProcessScope::Other {
        input.restore(api);
        return call();
    }
    let (status, output) = {
        let mut ledger = ledger.lock().unwrap_or_else(|e| e.into_inner());
        let before = (scope == ProcessScope::Current).then(|| probe_range(base, size)).flatten();
        input.restore(api);
        let status = call();
        let output = ThreadErrors::capture(api);
        // NT_SUCCESS includes nonnegative informational statuses. Failed
        // requests are never interpreted as allocation or release evidence.
        if status >= 0 {
            match before.and_then(|before| probe_range(base, size).map(|after| (before, after))) {
                Some((before, after)) => record(&mut ledger, op, before, after),
                None => ledger.invalid = true,
            }
        }
        (status, output)
    };
    output.restore(api);
    status
}

/// The native kernel owns the in/out slots and can round or change
/// their values. A pre-call probe is not proof of the mutation extent.
/// Keep source exclusion independent of the accounting diagnostic.
fn source_transaction(api: &Api, process: HANDLE, base: *mut *mut c_void,
    size: *mut usize, op: Operation, call: impl FnOnce() -> i32) -> i32 {
    source_transaction_mode(api, process, base, size, op, native_accounting_enabled(), call)
}

fn source_transaction_mode(api: &Api, process: HANDLE, base: *mut *mut c_void,
    size: *mut usize, op: Operation, account: bool, call: impl FnOnce() -> i32) -> i32 {
    let input = ThreadErrors::capture(api);
    let scope = process_scope(process, false);
    let producer = source_vm_change(0, 0, scope, false);
    input.restore(api);
    let status = if account {
        transaction(api, &PRIVATE, process, base, size, op, call)
    } else { call() };
    let output = ThreadErrors::capture(api);
    drop(producer);
    output.restore(api);
    status
}

#[test]
fn cpu_b185_source_only_native_transaction_preserves_arguments_without_accounting() {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    let api = api().unwrap();
    let process = unsafe { GetCurrentProcess() };
    let before = PRIVATE.lock().unwrap().sample();
    let input = ThreadErrors { win32: 0x185, nt: 0xc000000du32 as i32 };
    let mut base = std::ptr::null_mut();
    let mut size = PAGE;
    input.restore(api);
    let status = source_transaction_mode(api, process, &raw mut base, &raw mut size,
        Operation::Allocate(MEM_RESERVE | MEM_COMMIT), false,
        || unsafe { (api.allocate)(process, &raw mut base, 0, &raw mut size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) });
    assert!(status >= 0 && !base.is_null());
    assert_eq!(PRIVATE.lock().unwrap().sample(), before);
    let mut bad_base = base.wrapping_byte_add(4096);
    let mut bad_size = 0usize;
    input.restore(api);
    let expected = unsafe { (api.free)(process, &raw mut bad_base, &raw mut bad_size, MEM_RELEASE) };
    let errors = ThreadErrors::capture(api);
    assert!(expected < 0);
    let rounded = (bad_base, bad_size);
    bad_base = base.wrapping_byte_add(4096);
    bad_size = 0;
    input.restore(api);
    let actual = source_transaction_mode(api, process, &raw mut bad_base, &raw mut bad_size,
        Operation::Free(MEM_RELEASE), false,
        || unsafe { (api.free)(process, &raw mut bad_base, &raw mut bad_size, MEM_RELEASE) });
    assert_eq!(actual, expected);
    assert_eq!(ThreadErrors::capture(api), errors);
    assert_eq!((bad_base, bad_size), rounded);
    size = 0;
    assert!(source_transaction_mode(api, process, &raw mut base, &raw mut size,
        Operation::Free(MEM_RELEASE), false,
        || unsafe { (api.free)(process, &raw mut base, &raw mut size, MEM_RELEASE) }) >= 0);
    assert_eq!(PRIVATE.lock().unwrap().sample(), before);
}

extern "system" fn allocate(process: HANDLE, base: *mut *mut c_void, zero_bits: usize,
    size: *mut usize, kind: u32, protect: u32) -> i32 {
    let api = api().expect("registered native VM provider");
    let status = observe_status(api, source_transaction(api, process, base, size, Operation::Allocate(kind),
        || unsafe { (api.allocate)(process, base, zero_bits, size, kind, protect) }));
    if status >= 0 && kind & MEM_COMMIT != 0 { victory_gpu::note_host_commit_changed(); }
    status
}

fn observe_status(api: &Api, status: i32) -> i32 {
    if status == windows_sys::Win32::Foundation::STATUS_COMMITMENT_LIMIT {
        let errors = ThreadErrors::capture(api);
        victory_gpu::note_host_commit_limit();
        errors.restore(api);
    }
    status
}

#[test]
fn cpu_b145_guest_commit_limit_forwarding_preserves_native_errors() {
    use windows_sys::Win32::Foundation::{ERROR_COMMITMENT_LIMIT, STATUS_COMMITMENT_LIMIT};
    let api = api().unwrap();
    let errors = ThreadErrors { win32: ERROR_COMMITMENT_LIMIT, nt: STATUS_COMMITMENT_LIMIT };
    errors.restore(api);
    // Inject the exact failure result, without exhausting the machine's
    // commit or creating a GPU device. The real notification runs.
    assert!(super::observe_native_allocation_result(std::ptr::null_mut()).is_null());
    assert_eq!(unsafe { GetLastError() }, errors.win32);
    errors.restore(api);
    assert_eq!(observe_status(api, STATUS_COMMITMENT_LIMIT), STATUS_COMMITMENT_LIMIT);
    assert_eq!(ThreadErrors::capture(api), errors);
    let other = 0xc000000du32 as i32;
    assert_eq!(observe_status(api, other), other);
    assert_eq!(ThreadErrors::capture(api), errors);
}

extern "system" fn free(process: HANDLE, base: *mut *mut c_void, size: *mut usize, kind: u32) -> i32 {
    let api = api().expect("registered native VM provider");
    let input = ThreadErrors::capture(api);
    let scope = process_scope(process, false);
    // Never dereference raw native in/out slots to decide invalidation.
    // Take the mapping lease before the private-ledger transaction, in
    // the same lock order as the Win32 import.
    let changing = (scope == ProcessScope::Current && native_free_notification(kind))
        .then(|| victory_gpu::title_memory_preparing_nt_free(
            || probe_range(base, size).map(|range| (range.base, range.size)), kind));
    input.restore(api);
    let status = source_transaction(api, process, base, size, Operation::Free(kind),
        || unsafe { (api.free)(process, base, size, kind) });
    let output = ThreadErrors::capture(api);
    if status >= 0 && kind & (MEM_RELEASE | MEM_DECOMMIT) != 0 { victory_gpu::note_host_commit_changed(); }
    drop(changing);
    output.restore(api);
    status
}

extern "system" fn allocate_ex(process: HANDLE, base: *mut *mut c_void, size: *mut usize,
    kind: u32, protect: u32, parameters: *mut MEM_EXTENDED_PARAMETER, count: u32) -> i32 {
    let api = api().expect("registered native VM provider");
    let native = api.allocate_ex.expect("registered extended native VM provider");
    let status = observe_status(api, source_transaction(api, process, base, size, Operation::Allocate(kind),
        || unsafe { native(process, base, size, kind, protect, parameters, count) }));
    if status >= 0 && kind & MEM_COMMIT != 0 { victory_gpu::note_host_commit_changed(); }
    status
}

pub(in super::super) fn exports() -> Option<Vec<crate::HleExport>> {
    let api = api()?;
    let mut exports = vec![
        crate::HleExport { name: "NtAllocateVirtualMemory", address: allocate as *const () as usize },
        crate::HleExport { name: "NtFreeVirtualMemory", address: free as *const () as usize },
    ];
    if api.allocate_ex.is_some() {
        exports.push(crate::HleExport { name: "NtAllocateVirtualMemoryEx", address: allocate_ex as *const () as usize });
    }
    Some(exports)
}

extern "system" fn protect(process: HANDLE, base: *mut *mut c_void, size: *mut usize,
    flags: u32, old: *mut u32) -> i32 {
    let api = api().expect("registered native VM provider");
    let native = api.protect.expect("registered native protection provider");
    let input = ThreadErrors::capture(api);
    // The caller owns the in/out pointers and can change them after a
    // probe. Retain an unknown producer, not an invented precise extent.
    let permission = victory_gpu::begin_unknown_source_protection_change();
    input.restore(api);
    let status = unsafe { native(process, base, size, flags, old) };
    let output = ThreadErrors::capture(api);
    drop(permission);
    output.restore(api);
    status
}

pub(in super::super) fn protection_export() -> Option<crate::HleExport> {
    api()?.protect?;
    Some(crate::HleExport { name: "NtProtectVirtualMemory", address: protect as *const () as usize })
}

#[test]
fn cpu_b183_native_protect_forwarding_preserves_rounding_and_errors() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, PAGE_READONLY, PAGE_READWRITE};
    let api = api().unwrap();
    let native = api.protect.unwrap();
    assert_eq!(protection_export().unwrap().address, protect as *const () as usize);
    let at = unsafe { VirtualAlloc(std::ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!at.is_null());
    let process = unsafe { GetCurrentProcess() };
    let errors = ThreadErrors { win32: 1234, nt: 0xc000000du32 as i32 };
    let mut base = at.wrapping_byte_add(17);
    let mut size = 1;
    let mut previous = 0;
    errors.restore(api);
    let status = unsafe { native(process, &raw mut base, &raw mut size, PAGE_READONLY, &raw mut previous) };
    let expected = ThreadErrors::capture(api);
    assert!(status >= 0);
    assert_eq!(previous, PAGE_READWRITE);
    assert_eq!(query(at as usize).unwrap().Protect, PAGE_READONLY);
    let rounded = (base, size);
    assert!(unsafe { native(process, &raw mut base, &raw mut size, PAGE_READWRITE, &raw mut previous) } >= 0);
    base = at.wrapping_byte_add(17);
    size = 1;
    errors.restore(api);
    assert_eq!(protect(process, &raw mut base, &raw mut size, PAGE_READONLY, &raw mut previous), status);
    assert_eq!(ThreadErrors::capture(api), expected);
    assert_eq!((base, size), rounded);
    assert_eq!(previous, PAGE_READWRITE);
    assert_eq!(query(at as usize).unwrap().Protect, PAGE_READONLY);
    assert_eq!(query(at as usize+4096).unwrap().Protect, PAGE_READWRITE);
    assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
}

#[test]
fn cpu_b145_nt_extended_private_reservation_and_cross_api_release() {
    use windows_sys::Win32::System::Memory::{
        MEM_ADDRESS_REQUIREMENTS, MemExtendedParameterAddressRequirements, PAGE_READWRITE,
    };
    let api = api().unwrap();
    let native = api.allocate_ex.unwrap();
    let ledger = Mutex::new(PrivateLedger::default());
    let process = unsafe { GetCurrentProcess() };
    let mut base: *mut c_void = std::ptr::null_mut();
    let mut size = PAGE - 1;
    let mut requirements = MEM_ADDRESS_REQUIREMENTS { Alignment: 2 * PAGE, ..Default::default() };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&mut requirements as *mut MEM_ADDRESS_REQUIREMENTS).cast();
    let b = &raw mut base;
    let s = &raw mut size;
    let errors = ThreadErrors { win32: 1234, nt: 0xc000000du32 as i32 };
    errors.restore(api);
    assert!(transaction(api, &ledger, process, b, s, Operation::Allocate(MEM_RESERVE | MEM_COMMIT), || {
        assert_eq!(ThreadErrors::capture(api), errors);
        unsafe { native(process, b, s, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, &mut parameter, 1) }
    }) >= 0);
    assert_eq!(ThreadErrors::capture(api), errors);
    assert_ne!(base as usize, 0);
    assert_eq!(base as usize % (2 * PAGE), 0);
    assert_eq!(size, PAGE);
    assert_eq!(ledger.lock().unwrap().sample(), Some((PAGE, PAGE)));
    // A Win32 release retires the very same private identity.
    assert_ne!(private_free_in(&ledger, ProcessScope::Current, base as usize, 0, MEM_RELEASE,
        || unsafe { VirtualFreeEx(process, base, 0, MEM_RELEASE) }), 0);
    assert_eq!(ledger.lock().unwrap().sample(), Some((0, 0)));

    // Exercise the production entrypoint, including its shared static
    // owner ledger and the export's exact native signature.
    let before = PRIVATE.lock().unwrap().sample().unwrap();
    let address = exports().unwrap().into_iter()
        .find(|export| export.name == "NtAllocateVirtualMemoryEx").unwrap().address;
    let entry: AllocateEx = unsafe { std::mem::transmute(address) };
    base = std::ptr::null_mut();
    size = PAGE;
    let b = &raw mut base;
    let s = &raw mut size;
    assert!(unsafe { entry(process, b, s, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, std::ptr::null_mut(), 0) } >= 0);
    assert_eq!(PRIVATE.lock().unwrap().sample(), Some((before.0 + PAGE, before.1 + PAGE)));
    assert_ne!(super::free_ex(process, base, 0, MEM_RELEASE), 0);
    assert_eq!(PRIVATE.lock().unwrap().sample(), Some(before));
}

#[test]
fn cpu_b144_nt_private_roundtrip_preserves_native_outputs_and_errors() {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    let api = api().unwrap();
    let ledger = Mutex::new(PrivateLedger::default());
    let process = unsafe { GetCurrentProcess() };
    let mut base: *mut c_void = std::ptr::null_mut();
    let mut size = PAGE - 1;
    let errors = ThreadErrors { win32: 4321, nt: 0xc000000du32 as i32 };
    let b = &raw mut base;
    let s = &raw mut size;
    errors.restore(api);
    assert_eq!(ThreadErrors::capture(api), errors);
    let status = transaction(api, &ledger, process, b, s, Operation::Allocate(MEM_RESERVE), || {
        assert_eq!(ThreadErrors::capture(api), errors);
        unsafe { (api.allocate)(process, b, 0, s, MEM_RESERVE, PAGE_READWRITE) }
    });
    assert!(status >= 0);
    assert_eq!(ThreadErrors::capture(api), errors);
    assert!(!base.is_null());
    assert_eq!(size, PAGE);
    assert_eq!(ledger.lock().unwrap().sample(), Some((PAGE, 0)));
    let owner = base;
    // The kernel rounds the input range and returns it through both
    // pointers. Neither rounding nor repeated commit claims new backing.
    for _ in 0..2 {
        base = unsafe { owner.cast::<u8>().add(1).cast() };
        size = 4096;
        let b = &raw mut base;
        let s = &raw mut size;
        assert!(transaction(api, &ledger, process, b, s, Operation::Allocate(MEM_COMMIT),
            || unsafe { (api.allocate)(process, b, 0, s, MEM_COMMIT, PAGE_READWRITE) }) >= 0);
        assert_eq!(base, owner);
        assert_eq!(size, 8192);
        assert_eq!(ledger.lock().unwrap().sample(), Some((PAGE, 8192)));
    }
    base = owner;
    size = 4096;
    let b = &raw mut base;
    let s = &raw mut size;
    assert!(transaction(api, &ledger, process, b, s, Operation::Free(MEM_DECOMMIT),
        || unsafe { (api.free)(process, b, s, MEM_DECOMMIT) }) >= 0);
    assert_eq!(ledger.lock().unwrap().sample(), Some((PAGE, 4096)));
    // Failed release of a non-base address cannot erase the reservation.
    base = unsafe { owner.cast::<u8>().add(4096).cast() };
    size = 0;
    let b = &raw mut base;
    let s = &raw mut size;
    assert!(transaction(api, &ledger, process, b, s, Operation::Free(MEM_RELEASE),
        || unsafe { (api.free)(process, b, s, MEM_RELEASE) }) < 0);
    assert_eq!(ledger.lock().unwrap().sample(), Some((PAGE, 4096)));
    base = owner;
    size = 0;
    let b = &raw mut base;
    let s = &raw mut size;
    assert!(transaction(api, &ledger, process, b, s, Operation::Free(MEM_RELEASE),
        || unsafe { (api.free)(process, b, s, MEM_RELEASE) }) >= 0);
    assert_eq!(ledger.lock().unwrap().sample(), Some((0, 0)));
}

#[test]
fn cpu_b196_nt_partial_release_preserves_survivors_and_hole_reuse() {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    let api = api().unwrap();
    let process = unsafe { GetCurrentProcess() };
    for (offset, asked_size, cut_offset, cut_size) in [
        (0, PAGE, 0, PAGE),
        (PAGE, PAGE, PAGE, PAGE),
        (PAGE + 1, PAGE, PAGE, PAGE + 4096),
        (3 * PAGE, PAGE, 3 * PAGE, PAGE),
    ] {
        let ledger = Mutex::new(PrivateLedger::default());
        let mut base = std::ptr::null_mut();
        let mut size = 4 * PAGE;
        assert!(transaction(api, &ledger, process, &raw mut base, &raw mut size,
            Operation::Allocate(MEM_RESERVE | MEM_COMMIT), || unsafe {
                (api.allocate)(process, &raw mut base, 0, &raw mut size,
                    MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
            }) >= 0);
        let root = base;
        assert_eq!(ledger.lock().unwrap().sample(), Some((4 * PAGE, 4 * PAGE)));
        base = root.wrapping_byte_add(offset);
        size = asked_size;
        let errors = ThreadErrors { win32: 0x196, nt: 0xc000000du32 as i32 };
        errors.restore(api);
        assert!(transaction(api, &ledger, process, &raw mut base, &raw mut size,
            Operation::Free(MEM_RELEASE), || unsafe {
                (api.free)(process, &raw mut base, &raw mut size, MEM_RELEASE)
            }) >= 0);
        assert_eq!(ThreadErrors::capture(api), errors);
        assert_eq!(base, root.wrapping_byte_add(cut_offset));
        assert_eq!(size, cut_size);
        assert_eq!(ledger.lock().unwrap().sample(), Some((4 * PAGE - cut_size, 4 * PAGE - cut_size)));
        let survivors = ledger.lock().unwrap().owners.clone();
        assert_eq!(survivors.len(), if cut_offset == 0 || cut_offset + cut_size == 4 * PAGE { 1 } else { 2 });

        // A new owner may take an aligned hole without inheriting or
        // duplicating either surviving reservation's backing.
        if cut_offset == PAGE && cut_size == PAGE {
            let reused = private_alloc_in(&ledger, ProcessScope::Current, base, MEM_RESERVE | MEM_COMMIT,
                || unsafe { VirtualAllocEx(process, base, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) });
            assert_eq!(reused, base);
            assert_eq!(ledger.lock().unwrap().sample(), Some((4 * PAGE, 4 * PAGE)));
            assert_ne!(private_free_in(&ledger, ProcessScope::Current, reused as usize, 0, MEM_RELEASE,
                || unsafe { VirtualFreeEx(process, reused, 0, MEM_RELEASE) }), 0);
            assert_eq!(ledger.lock().unwrap().sample(), Some((3 * PAGE, 3 * PAGE)));
        }
        for owner in survivors {
            assert_ne!(private_free_in(&ledger, ProcessScope::Current, owner.base, 0, MEM_RELEASE,
                || unsafe { VirtualFreeEx(process, owner.base as *mut c_void, 0, MEM_RELEASE) }), 0);
        }
        assert_eq!(ledger.lock().unwrap().sample(), Some((0, 0)));
    }
}

#[test]
fn cpu_b197_nt_partial_release_import_preserves_native_results_and_ownership() {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let api = api().unwrap();
    let process = unsafe { GetCurrentProcess() };
    let initial = PRIVATE.lock().unwrap().sample().unwrap();
    let direct = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE,
        MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!direct.is_null());
    let mut hooked = std::ptr::null_mut();
    let mut size = 4 * PAGE;
    assert!(allocate(process, &raw mut hooked, 0, &raw mut size,
        MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) >= 0);
    assert_eq!(PRIVATE.lock().unwrap().sample(), Some((initial.0 + 4 * PAGE, initial.1 + 4 * PAGE)));
    let errors = ThreadErrors { win32: 0x197, nt: 0xc000000du32 as i32 };
    for (offset, len, succeeds) in [(3 * PAGE, 2 * PAGE, false), (PAGE + 1, PAGE, true)] {
        let mut a = direct.wrapping_byte_add(offset);
        let mut b = hooked.wrapping_byte_add(offset);
        let mut alen = len;
        let mut blen = len;
        errors.restore(api);
        let expected = unsafe { (api.free)(process, &raw mut a, &raw mut alen, MEM_RELEASE) };
        let expected_errors = ThreadErrors::capture(api);
        assert_eq!(expected >= 0, succeeds);
        errors.restore(api);
        let actual = free(process, &raw mut b, &raw mut blen, MEM_RELEASE);
        assert_eq!(ThreadErrors::capture(api), expected_errors);
        assert_eq!((actual, blen), (expected, alen));
        assert_eq!(a as usize - direct as usize, b as usize - hooked as usize);
        let retained = 4 * PAGE - if succeeds { alen } else { 0 };
        assert_eq!(PRIVATE.lock().unwrap().sample(), Some((initial.0 + retained, initial.1 + retained)));
    }
    let tail = 2 * PAGE + 4096;
    for offset in [0, tail] {
        assert_ne!(unsafe { VirtualFree(direct.wrapping_byte_add(offset), 0, MEM_RELEASE) }, 0);
        let mut base = hooked.wrapping_byte_add(offset);
        let mut size = 0;
        assert!(free(process, &raw mut base, &raw mut size, MEM_RELEASE) >= 0);
    }
    assert_eq!(PRIVATE.lock().unwrap().sample(), Some(initial));
}

#[test]
fn cpu_b154_nt_free_preserves_outputs_and_native_thread_errors() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, PAGE_READWRITE};
    let api = api().unwrap();
    let process = unsafe { GetCurrentProcess() };
    let a = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    let before = PRIVATE.lock().unwrap().sample().unwrap();
    let mut b = std::ptr::null_mut();
    let mut allocated = PAGE;
    assert!(allocate(process, &raw mut b, 0, &raw mut allocated, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) >= 0);
    assert_eq!(PRIVATE.lock().unwrap().sample(), Some((before.0 + PAGE, before.1 + PAGE)));
    assert!(!a.is_null() && !b.is_null());
    let errors = ThreadErrors { win32: 0x154, nt: 0xc000000du32 as i32 };
    for (offset, size, kind) in [(4096, 0, MEM_RELEASE), (1, 1, MEM_DECOMMIT), (1, 0, MEM_RELEASE)] {
        let mut left = a.wrapping_byte_add(offset);
        let mut right = b.wrapping_byte_add(offset);
        let mut left_size = size;
        let mut right_size = size;
        errors.restore(api);
        let expected = unsafe { (api.free)(process, &raw mut left, &raw mut left_size, kind) };
        let expected_errors = ThreadErrors::capture(api);
        assert_eq!(expected >= 0, offset == 1);
        errors.restore(api);
        let actual = free(process, &raw mut right, &raw mut right_size, kind);
        assert_eq!(ThreadErrors::capture(api), expected_errors);
        assert_eq!(actual, expected);
        assert_eq!(right_size, left_size);
        assert_eq!(right as usize - b as usize, left as usize - a as usize);
    }
    assert_eq!(PRIVATE.lock().unwrap().sample(), Some(before));
}

#[test]
fn cpu_b144_nt_private_invalid_pointers_fail_without_ledger_guesses() {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect};
    let api = api().unwrap();
    let ledger = Mutex::new(PrivateLedger::default());
    let process = unsafe { GetCurrentProcess() };
    let mut size = PAGE;
    let invalid = 1usize as *mut *mut c_void;
    let s = &mut size as *mut usize;
    let errors = ThreadErrors { win32: 2468, nt: 0xc0000022u32 as i32 };
    errors.restore(api);
    let raw_status = unsafe { (api.allocate)(process, invalid, 0, s, MEM_RESERVE, PAGE_READWRITE) };
    let raw_errors = ThreadErrors::capture(api);
    assert!(raw_status < 0);
    errors.restore(api);
    assert_eq!(transaction(api, &ledger, process, invalid, s, Operation::Allocate(MEM_RESERVE),
        || unsafe { (api.allocate)(process, invalid, 0, s, MEM_RESERVE, PAGE_READWRITE) }), raw_status);
    assert_eq!(ThreadErrors::capture(api), raw_errors);
    assert_eq!(ledger.lock().unwrap().sample(), Some((0, 0)));
    size = 0;
    let s = &raw mut size;
    errors.restore(api);
    let raw_status = unsafe { (api.free)(process, invalid, s, MEM_RELEASE) };
    let raw_errors = ThreadErrors::capture(api);
    assert!(raw_status < 0);
    errors.restore(api);
    assert_eq!(transaction(api, &ledger, process, invalid, s, Operation::Free(MEM_RELEASE),
        || unsafe { (api.free)(process, invalid, s, MEM_RELEASE) }), raw_status);
    assert_eq!(ThreadErrors::capture(api), raw_errors);
    assert_eq!(ledger.lock().unwrap().sample(), Some((0, 0)));

    let guard = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!guard.is_null());
    let mut old = 0;
    assert_ne!(unsafe { VirtualProtect(guard, 4096, PAGE_READWRITE | PAGE_GUARD, &mut old) }, 0);
    assert_eq!(probe_word(guard as usize), None);
    assert_ne!(query(guard as usize).unwrap().Protect & PAGE_GUARD, 0);
    assert_ne!(unsafe { VirtualFree(guard, 0, MEM_RELEASE) }, 0);

    // A successful operation with an unreadable input cannot be reconciled.
    assert_eq!(transaction(api, &ledger, process, invalid, s, Operation::Free(MEM_RELEASE), || 1), 1);
    assert!(ledger.lock().unwrap().sample().is_none());

    // A successful operation can also invalidate its own output slots.
    // Verify that a post-call read failure is handled identically.
    let ledger = Mutex::new(PrivateLedger::default());
    let slots = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!slots.is_null());
    let b = slots.cast::<*mut c_void>();
    let s = unsafe { slots.cast::<usize>().add(1) };
    assert!(probe_range(b, s).is_some());
    assert_eq!(transaction(api, &ledger, process, b, s, Operation::Free(MEM_RELEASE), || {
        assert_ne!(unsafe { VirtualFree(slots, 0, MEM_RELEASE) }, 0);
        1
    }), 1);
    assert!(ledger.lock().unwrap().sample().is_none());
}
