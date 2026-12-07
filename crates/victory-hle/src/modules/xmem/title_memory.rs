//! Guest-owned memory accounting, separate from OS process and DXGI use.
//! No alias view creates a second section commitment. Private allocation
//! samples follow allocation identities, not a sum of commit requests.
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use windows_sys::Win32::Foundation::{ERROR_COMMITMENT_LIMIT, ERROR_NOT_SAME_OBJECT, GetLastError, HANDLE, SetLastError};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_PRIVATE, MEM_RELEASE, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEMORY_BASIC_INFORMATION,
    MEM_EXTENDED_PARAMETER, VirtualAlloc2, VirtualAllocEx, VirtualFreeEx, VirtualQuery,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessId, GetProcessId};

const MAX_OWNERS: usize = 8192;
const MAX_REGIONS: usize = 65536;
const PAGE: usize = 64 << 10;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HYDRA_TITLE_MEMORY_ACCOUNTING")
        .is_some_and(|v| v == "1"))
}

#[derive(Default)]
struct TrackedTotals {
    section_capacity: usize,
    section_committed: usize,
    issued_physical_pages: usize,
    default_heap_bytes: usize,
    invalid: bool,
}

static TOTALS: Mutex<TrackedTotals> = Mutex::new(TrackedTotals {
    section_capacity: 0, section_committed: 0, issued_physical_pages: 0,
    default_heap_bytes: 0, invalid: false,
});

/// Lives through the last Section Arc, not the first guest free or unmap.
/// The existing page bitmap is authoritative for first successful commit.
pub(super) struct SectionCharge<'a> {
    totals: &'a Mutex<TrackedTotals>,
    capacity: usize,
    committed: AtomicUsize,
    eager: bool,
}

impl<'a> SectionCharge<'a> {
    fn new(totals: &'a Mutex<TrackedTotals>, capacity: usize, eager: bool) -> Self {
        let committed = if eager { capacity } else { 0 };
        {
            let mut totals = totals.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bytes) = totals.section_capacity.checked_add(capacity) {
                totals.section_capacity = bytes;
                totals.section_committed += committed;
            } else {
                totals.invalid = true;
            }
        }
        Self { totals, capacity, committed: AtomicUsize::new(committed), eager }
    }

    pub(super) fn newly_committed(&self, pages: usize) {
        if self.eager || pages == 0 { return; }
        let bytes = pages.checked_mul(PAGE).expect("section page extent");
        let mut totals = self.totals.lock().unwrap_or_else(|e| e.into_inner());
        let prior = self.committed.load(Ordering::Relaxed);
        assert!(prior <= self.capacity && bytes <= self.capacity - prior);
        self.committed.store(prior + bytes, Ordering::Relaxed);
        if !totals.invalid {
            totals.section_committed += bytes;
        }
    }
}

impl Drop for SectionCharge<'_> {
    fn drop(&mut self) {
        let mut totals = self.totals.lock().unwrap_or_else(|e| e.into_inner());
        if !totals.invalid {
            totals.section_committed -= *self.committed.get_mut();
            totals.section_capacity -= self.capacity;
        }
    }
}

pub(super) fn section_charge(capacity: usize, eager: bool) -> Option<SectionCharge<'static>> {
    enabled().then(|| SectionCharge::new(&TOTALS, capacity, eager))
}

/// The authoritative page-number table is write-locked by the caller.
/// This count is logical guest ownership, not additional backing bytes.
pub(super) fn note_physical_pages(count: usize) {
    if enabled() {
        record_physical_pages(&TOTALS, count);
    }
}

fn record_physical_pages(totals: &Mutex<TrackedTotals>, count: usize) {
    let mut totals = totals.lock().unwrap_or_else(|e| e.into_inner());
    totals.issued_physical_pages = count;
}

// The heap subtotal counts only the default allocator's non-virtual host
// allocations. A custom title allocator can suballocate tracked XMem
// spans; counting its requests again would double count the backing.
pub(super) fn heap_alloc(bytes: usize) {
    update_heap(|n| n.checked_add(bytes));
}

pub(super) fn heap_free(bytes: usize) {
    update_heap(|n| n.checked_sub(bytes));
}

fn update_heap(update: impl FnOnce(usize) -> Option<usize>) {
    if !enabled() { return; }
    let mut totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(bytes) = update(totals.default_heap_bytes) {
        totals.default_heap_bytes = bytes;
    } else {
        totals.invalid = true;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PrivateOwner {
    base: usize,
    end: usize,
}

#[derive(Default)]
struct PrivateLedger {
    owners: Vec<PrivateOwner>,
    invalid: bool,
}

impl PrivateLedger {
    fn allocate(&mut self, new_owner: bool, make: impl FnOnce() -> *mut c_void) -> *mut c_void {
        let at = make();
        // A commit into an existing address is not ownership of its
        // reservation. Known owners pick up changed commitment at sampling.
        if new_owner && !at.is_null() {
            self.record_allocation(at as usize, None);
        }
        at
    }

    fn record_allocation(&mut self, at: usize, reported_size: Option<usize>) {
        let mut budget = MAX_REGIONS;
        match private_extent(at, &mut budget) {
            Some((owner, _)) if owner.base == at
                && reported_size.is_none_or(|size| size != 0 && size <= owner.end - owner.base) =>
                    self.remember(owner),
            _ => self.invalid = true,
        }
    }

    fn free(&mut self, base: usize, size: usize, kind: u32, free: impl FnOnce() -> i32) -> i32 {
        let owner = (kind == MEM_RELEASE && size == 0).then(|| {
            self.owners.partition_point(|owner| owner.base <= base).checked_sub(1)
                .map(|index| self.owners[index]).filter(|owner| base < owner.end)
        }).flatten();
        let rounded = owner.and_then(|owner| {
            if base == owner.base { return Some(base); }
            // VirtualQuery returns the page-rounded query address.
            // A successful release through the first page belongs to
            // the exact reservation, not the unaligned caller pointer.
            let info = query(base)?;
            (info.AllocationBase as usize == owner.base
                && info.BaseAddress as usize == owner.base
                && matches!(info.State, MEM_RESERVE | MEM_COMMIT)
                && info.Type == MEM_PRIVATE).then_some(owner.base)
        });
        let ok = free();
        if ok != 0 {
            if kind == MEM_RELEASE && size == 0 {
                if let Some(base) = rounded { self.forget(base); }
                else if owner.is_some() { self.invalid = true; }
            } else if kind == (MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) {
                self.restore_placeholder(base);
            }
        }
        ok
    }

    fn restore_placeholder(&mut self, base: usize) {
        if self.invalid { return; }
        let Some(index) = self.owners.partition_point(|owner| owner.base <= base).checked_sub(1) else { return; };
        let owner = self.owners[index];
        if base >= owner.end { return; }

        // Windows can restore a subrange and assign a different allocation
        // base to the surviving span on its right. Use the observed split
        // rather than guessing from the caller's length.
        let mut budget = MAX_REGIONS;
        let Some((cut, 0)) = private_extent(base, &mut budget) else {
            self.invalid = true;
            return;
        };
        if cut.base != base || cut.end > owner.end {
            self.invalid = true;
            return;
        }
        self.replace_with_survivors(index, cut, &mut budget);
    }

    // Native NT release can remove a nonzero interior range, leaving
    // separate reservation identities on either side. Accept only the
    // returned extent of a known owner and a confirmed free hole.
    fn release_native_range(&mut self, before_base: usize, before_size: usize,
        after_base: usize, after_size: usize) {
        use windows_sys::Win32::System::Memory::MEM_FREE;
        if self.invalid { return; }
        let Some(after_end) = after_base.checked_add(after_size) else {
            self.invalid = true;
            return;
        };
        let index = self.owners.partition_point(|owner| owner.end <= before_base.min(after_base));
        let Some(&owner) = self.owners.get(index) else { return; };
        if owner.base > before_base.max(after_base)
            && owner.base >= after_end { return; }
        let end = if before_size == 0 && after_size == 0
            && before_base == owner.base && after_base == owner.base {
            owner.end
        } else { after_end };
        let cut = PrivateOwner { base: after_base, end };
        let exact = owner.base <= cut.base && cut.base < cut.end && cut.end <= owner.end
            && cut.base <= before_base && before_base < cut.end
            && if before_size == 0 {
                cut == owner
            } else {
                before_base.checked_add(before_size).is_some_and(|end| end <= cut.end)
            };
        if !exact || !query(cut.base).is_some_and(|info| {
            info.State == MEM_FREE && info.BaseAddress as usize == cut.base
                && info.RegionSize >= cut.end - cut.base
        }) {
            self.invalid = true;
            return;
        }
        let mut budget = MAX_REGIONS;
        self.replace_with_survivors(index, cut, &mut budget);
    }

    fn replace_with_survivors(&mut self, index: usize, cut: PrivateOwner, budget: &mut usize) {
        let owner = self.owners[index];
        let survivors = [PrivateOwner { base: owner.base, end: cut.base },
            PrivateOwner { base: cut.end, end: owner.end }];
        let survivors = survivors.into_iter().filter(|owner| owner.base < owner.end);
        if !survivors.clone().all(|owner| private_extent(owner.base, budget)
            .is_some_and(|(observed, _)| observed == owner)) {
            self.invalid = true;
            return;
        }
        self.owners.remove(index);
        for owner in survivors {
            self.remember(owner);
        }
    }

    fn remember(&mut self, owner: PrivateOwner) {
        if self.invalid { return; }
        match self.owners.binary_search_by_key(&owner.base, |prior| prior.base) {
            Ok(index) => {
                if self.owners[index] != owner { self.invalid = true; }
            }
            Err(index) => {
                if self.owners.len() >= MAX_OWNERS || owner.base >= owner.end
                    || index.checked_sub(1).is_some_and(|i| self.owners[i].end > owner.base)
                    || self.owners.get(index).is_some_and(|next| next.base < owner.end)
                    || self.owners.try_reserve(1).is_err() {
                    self.invalid = true;
                    return;
                }
                self.owners.insert(index, owner);
            }
        }
    }

    fn forget(&mut self, base: usize) {
        if let Ok(index) = self.owners.binary_search_by_key(&base, |owner| owner.base) {
            self.owners.remove(index);
        }
    }

    fn sample(&self) -> Option<(usize, usize)> {
        if self.invalid { return None; }
        let mut budget = MAX_REGIONS;
        let mut capacity = 0usize;
        let mut committed = 0usize;
        for &owner in &self.owners {
            let (observed, bytes) = private_extent(owner.base, &mut budget)?;
            if observed != owner { return None; }
            capacity = capacity.checked_add(owner.end - owner.base)?;
            committed = committed.checked_add(bytes)?;
        }
        Some((capacity, committed))
    }
}

static PRIVATE: Mutex<PrivateLedger> = Mutex::new(PrivateLedger {
    owners: Vec::new(), invalid: false,
});

fn query(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    (unsafe { VirtualQuery(at as *const c_void, &mut info, std::mem::size_of_val(&info)) }
        == std::mem::size_of_val(&info)).then_some(info)
}

/// Walk one private allocation, including reserved gaps and committed
/// subranges with different protections. A mapped physical alias is
/// never counted here. Unknown identity or extent refuses the sample.
fn private_extent(at: usize, budget: &mut usize) -> Option<(PrivateOwner, usize)> {
    let first = query(at)?;
    let base = first.AllocationBase as usize;
    if base == 0 || first.Type != MEM_PRIVATE { return None; }
    let mut cursor = base;
    let mut committed = 0usize;
    loop {
        *budget = budget.checked_sub(1)?;
        let info = query(cursor)?;
        if info.State == windows_sys::Win32::System::Memory::MEM_FREE
            || info.AllocationBase as usize != base { break; }
        if info.BaseAddress as usize != cursor
            || (info.State != MEM_RESERVE && info.State != MEM_COMMIT)
            || info.Type != MEM_PRIVATE || info.RegionSize == 0 {
            return None;
        }
        cursor = cursor.checked_add(info.RegionSize)?;
        if info.State == MEM_COMMIT {
            committed = committed.checked_add(info.RegionSize)?;
        }
    }
    (cursor > base).then_some((PrivateOwner { base, end: cursor }, committed))
}

/// HeapWalk establishes which private allocations a standalone heap
/// owns; VirtualQuery establishes actual committed extent, not request
/// size. Do not assign a heap's range a second private VM charge.
pub(super) fn heap_private_extent(at: usize, budget: &mut usize) -> Option<(usize, usize, usize)> {
    let (owner, committed) = private_extent(at, budget)?;
    Some((owner.base, owner.end, committed))
}

pub(super) fn heap_ranges_disjoint(ranges: &[(usize, usize)]) -> Option<bool> {
    let private = PRIVATE.try_lock().ok()?;
    heap_ranges_disjoint_in(&private, ranges)
}

fn heap_ranges_disjoint_in(private: &PrivateLedger, ranges: &[(usize, usize)]) -> Option<bool> {
    if private.invalid { return None; }
    let mut next = 0;
    // Both collections are in address order; the caller has already
    // rejected overlapping heap extents.
    for &(base, end) in ranges {
        while private.owners.get(next).is_some_and(|owner| owner.end <= base) { next += 1; }
        if private.owners.get(next).is_some_and(|owner| owner.base < end) { return Some(false); }
    }
    Some(true)
}

#[test]
fn cpu_b149_heap_extents_cannot_duplicate_private_vm_ownership() {
    let mut ledger = PrivateLedger::default();
    ledger.remember(PrivateOwner { base: PAGE, end: 3 * PAGE });
    ledger.remember(PrivateOwner { base: 5 * PAGE, end: 6 * PAGE });
    assert_eq!(heap_ranges_disjoint_in(&ledger, &[(3 * PAGE, 5 * PAGE), (6 * PAGE, 7 * PAGE)]), Some(true));
    assert_eq!(heap_ranges_disjoint_in(&ledger, &[(3 * PAGE, 5 * PAGE), (5 * PAGE, 7 * PAGE)]), Some(false));
    assert_eq!(heap_ranges_disjoint_in(&ledger, &[(2 * PAGE, 4 * PAGE)]), Some(false));
    ledger.invalid = true;
    assert_eq!(heap_ranges_disjoint_in(&ledger, &[]), None);
}

/// Serialize bookkeeping with the actual OS operation. Failure never
/// changes the ledger, and no GPU or title-memory callbacks run under it.
pub(super) fn private_alloc(base: *const c_void, kind: u32, make: impl FnOnce() -> *mut c_void) -> *mut c_void {
    let at = if !enabled() { make() } else {
        private_alloc_in(&PRIVATE, ProcessScope::Current, base, kind, make)
    };
    note_commit_allocation(at, kind);
    at
}

fn note_commit_allocation(at: *mut c_void, kind: u32) {
    if !at.is_null() && kind & MEM_COMMIT != 0 {
        victory_gpu::note_host_commit_changed();
    }
}

fn note_commit_release(ok: i32, kind: u32) {
    use windows_sys::Win32::System::Memory::MEM_DECOMMIT;
    if ok != 0 && kind & (MEM_RELEASE | MEM_DECOMMIT) != 0 {
        victory_gpu::note_host_commit_changed();
    }
}

pub(super) fn native_free_notification(kind: u32) -> bool {
    use windows_sys::Win32::System::Memory::MEM_DECOMMIT;
    matches!(kind, MEM_RELEASE | MEM_DECOMMIT) || kind == (MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)
}

/// Called after a native VM allocation, with its actual result. Do not
/// infer host-wide commit pressure from address-space or parameter errors.
pub(super) fn observe_native_allocation_result(at: *mut c_void) -> *mut c_void {
    if at.is_null() {
        let error = unsafe { GetLastError() };
        if error == ERROR_COMMITMENT_LIMIT {
            victory_gpu::note_host_commit_limit();
            unsafe { SetLastError(error) };
        }
    }
    at
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProcessScope {
    Current,
    Other,
    Unknown,
}

/// Compare kernel objects first: VM_OPERATION alone need not permit a PID
/// query. Resolve the comparison optionally, so this diagnostic adds no
/// mandatory host import on the default/Wine paths. Never infer ownership
/// from the numeric address. The handle has the native API's lifetime.
fn process_scope(process: HANDLE, null_is_current: bool) -> ProcessScope {
    type Compare = unsafe extern "system" fn(HANDLE, HANDLE) -> i32;
    static COMPARE: OnceLock<Option<Compare>> = OnceLock::new();
    let error = unsafe { GetLastError() };
    let current = unsafe { GetCurrentProcess() };
    let scope = if (process.is_null() && null_is_current)
        || process == current {
        ProcessScope::Current
    } else if process.is_null() {
        ProcessScope::Unknown
    } else {
        let comparison = COMPARE.get_or_init(|| {
            crate::host::function("kernelbase.dll", "CompareObjectHandles")
                .map(|address| unsafe { std::mem::transmute::<usize, Compare>(address) })
        });
        let compared = comparison.and_then(|compare| {
            // A provider that fails without setting an error must not reuse
            // a stale ERROR_NOT_SAME_OBJECT from an unrelated operation.
            unsafe { SetLastError(0) };
            if unsafe { compare(current, process) } != 0 { Some(ProcessScope::Current) }
            else if unsafe { GetLastError() } == ERROR_NOT_SAME_OBJECT { Some(ProcessScope::Other) }
            else { None }
        });
        compared.unwrap_or_else(|| {
            let pid = unsafe { GetProcessId(process) };
            if pid == 0 { ProcessScope::Unknown }
            else if pid == unsafe { GetCurrentProcessId() } { ProcessScope::Current }
            else { ProcessScope::Other }
        })
    };
    unsafe { SetLastError(error) };
    scope
}

fn private_alloc_in(ledger: &Mutex<PrivateLedger>, scope: ProcessScope, base: *const c_void,
    kind: u32, make: impl FnOnce() -> *mut c_void) -> *mut c_void {
    if scope == ProcessScope::Other || kind & MEM_RESERVE_PLACEHOLDER != 0 { return make(); }
    let new_owner = creates_private_owner(base, kind);
    let input_error = unsafe { GetLastError() };
    let mut last_error = 0;
    let at = {
        let mut ledger = ledger.lock().unwrap_or_else(|e| e.into_inner());
        let at = ledger.allocate(new_owner && scope == ProcessScope::Current, || {
            unsafe { SetLastError(input_error) };
            let at = make();
            last_error = unsafe { GetLastError() };
            at
        });
        // A successful operation through an unqueryable process handle may
        // have changed a guest-owned reservation. Refuse the sample rather
        // than either inventing ownership or retaining a stale identity.
        if !at.is_null() && scope == ProcessScope::Unknown { ledger.invalid = true; }
        at
    };
    // SAFETY: restore the OS call's result after queries and unlocking.
    unsafe { SetLastError(last_error) };
    at
}

fn creates_private_owner(base: *const c_void, kind: u32) -> bool {
    kind & MEM_RESERVE_PLACEHOLDER == 0
        && (kind & (MEM_RESERVE | MEM_REPLACE_PLACEHOLDER) != 0
            || (base.is_null() && kind & MEM_COMMIT != 0))
}

pub(super) fn private_free(base: usize, size: usize, kind: u32, free: impl FnOnce() -> i32) -> i32 {
    let ok = if !enabled() { free() } else {
        private_free_in(&PRIVATE, ProcessScope::Current, base, size, kind, free)
    };
    note_commit_release(ok, kind);
    ok
}

fn private_free_in(ledger: &Mutex<PrivateLedger>, scope: ProcessScope, base: usize,
    size: usize, kind: u32, free: impl FnOnce() -> i32) -> i32 {
    if scope == ProcessScope::Other { return free(); }
    let input_error = unsafe { GetLastError() };
    let mut last_error = 0;
    let ok = {
        let mut ledger = ledger.lock().unwrap_or_else(|e| e.into_inner());
        let forward = || {
            unsafe { SetLastError(input_error) };
            let ok = free();
            last_error = unsafe { GetLastError() };
            ok
        };
        if scope == ProcessScope::Current {
            ledger.free(base, size, kind, forward)
        } else {
            let ok = forward();
            if ok != 0 { ledger.invalid = true; }
            ok
        }
    };
    // SAFETY: restore the OS call's result after bookkeeping and unlocking.
    unsafe { SetLastError(last_error) };
    ok
}

// Native import entrypoints. The Win32 result and all original arguments
// are forwarded, including VirtualAlloc2's extended parameter array.
// These imports observe the native operation, with no synthetic XMem or
// soft-view behavior for Ex/2 callers.
/// Allocation/protection mutations participate in source exclusion even
/// when the independent guest-accounting diagnostic is disabled.
/// Unknown process scope or an OS-selected/released extent is not a
/// precise physical disjointness claim.
fn source_vm_change(base: usize, size: usize, scope: ProcessScope, exact: bool)
    -> victory_gpu::PhysicalSectionWrite {
    if scope == ProcessScope::Other {
        victory_gpu::begin_source_protection_change(0, 0)
    } else if scope != ProcessScope::Current || !exact || base == 0 || size == 0 {
        victory_gpu::begin_unknown_source_protection_change()
    } else {
        victory_gpu::begin_source_protection_change(base, size)
    }
}

// Before source-only registration existed, these native entrypoints
// were installed only with accounting enabled and always observed
// native ownership. Preserve that behavior for existing direct callers;
// the newly available source-only import route does not populate it.
fn native_accounting_enabled() -> bool {
    enabled() || !victory_gpu::source_protection_tracking()
}

extern "system" fn alloc_ex(process: HANDLE, base: *const c_void, size: usize,
    kind: u32, protect: u32) -> *mut c_void {
    let input = unsafe { GetLastError() };
    let scope = process_scope(process, false);
    let producer = source_vm_change(base as usize, size, scope, kind == MEM_COMMIT);
    unsafe { SetLastError(input) };
    let call = || unsafe { VirtualAllocEx(process, base, size, kind, protect) };
    let at = observe_native_allocation_result(if native_accounting_enabled() {
        private_alloc_in(&PRIVATE, scope, base, kind, call)
    } else { call() });
    let output = unsafe { GetLastError() };
    note_commit_allocation(at, kind);
    drop(producer);
    unsafe { SetLastError(output) };
    at
}

extern "system" fn alloc2(process: HANDLE, base: *const c_void, size: usize, kind: u32,
    protect: u32, parameters: *mut MEM_EXTENDED_PARAMETER, count: u32) -> *mut c_void {
    let input = unsafe { GetLastError() };
    let scope = process_scope(process, true);
    let producer = source_vm_change(base as usize, size, scope, kind == MEM_COMMIT);
    unsafe { SetLastError(input) };
    let call = || unsafe { VirtualAlloc2(process, base, size, kind, protect, parameters, count) };
    let at = observe_native_allocation_result(if native_accounting_enabled() {
        private_alloc_in(&PRIVATE, scope, base, kind, call)
    } else { call() });
    let output = unsafe { GetLastError() };
    note_commit_allocation(at, kind);
    drop(producer);
    unsafe { SetLastError(output) };
    at
}

extern "system" fn free_ex(process: HANDLE, base: *mut c_void, size: usize, kind: u32) -> i32 {
    let input_error = unsafe { GetLastError() };
    let scope = process_scope(process, false);
    let producer = source_vm_change(base as usize, size, scope,
        kind == windows_sys::Win32::System::Memory::MEM_DECOMMIT);
    // Native Ex is observational for remote/unknown handles. Only an
    // established current-process mutation owns the GPU mapping lease.
    let mut changing = (scope == ProcessScope::Current && native_free_notification(kind))
        .then(|| victory_gpu::title_memory_preparing_free(base as usize, size, kind));
    unsafe { SetLastError(input_error) };
    let call = || unsafe { VirtualFreeEx(process, base, size, kind) };
    let ok = if native_accounting_enabled() { private_free_in(&PRIVATE, scope, base as usize, size, kind, call) }
        else { call() };
    let output_error = unsafe { GetLastError() };
    note_commit_release(ok, kind);
    if ok != 0 && let Some(free) = changing.as_mut() { free.certify_private_free(); }
    drop(changing);
    drop(producer);
    unsafe { SetLastError(output_error) };
    ok
}

pub(super) fn native_exports() -> [crate::HleExport; 3] {
    [
        crate::HleExport { name: "VirtualAllocEx", address: alloc_ex as *const () as usize },
        crate::HleExport { name: "VirtualAlloc2", address: alloc2 as *const () as usize },
        crate::HleExport { name: "VirtualFreeEx", address: free_ex as *const () as usize },
    ]
}

mod nt;
pub(super) use nt::exports as nt_exports;
pub(super) use nt::protection_export as nt_protection_export;

/// A tracked subtotal, not an assertion that all title allocations or
/// bandwidth classes have been identified. Keep the host process and
/// adapter pressure checks independent of this domain.
#[derive(Debug)]
pub(super) struct Snapshot {
    pub(super) section_capacity: usize,
    pub(super) section_committed: usize,
    pub(super) issued_physical_pages: usize,
    pub(super) private_capacity: usize,
    pub(super) private_committed: usize,
    pub(super) default_heap_bytes: usize,
}

impl Snapshot {
    /// Unique tracked section backing plus private virtual commitment.
    /// Neither issued page numbers nor logical heap requests are backing
    /// charges. This remains a partial commitment sample, not residency.
    pub(super) fn committed_backing_bytes(&self) -> Option<usize> {
        self.section_committed.checked_add(self.private_committed)
    }

    pub(super) fn tracked_bytes(&self) -> Option<usize> {
        self.committed_backing_bytes()?.checked_add(self.default_heap_bytes)
    }
}

pub(super) fn sample() -> Option<Snapshot> {
    if !enabled() { return None; }
    sample_ledgers(&PRIVATE, &TOTALS)
}

fn sample_ledgers(private: &Mutex<PrivateLedger>, totals: &Mutex<TrackedTotals>) -> Option<Snapshot> {
    // Keep the private owner set stable through the section and heap
    // snapshot. Writers only acquire one of these locks.
    let private = private.try_lock().ok()?;
    let (private_capacity, private_committed) = private.sample()?;
    let totals = totals.try_lock().ok()?;
    if totals.invalid
        || totals.issued_physical_pages.checked_mul(PAGE)? > totals.section_capacity {
        return None;
    }
    let snapshot = Snapshot {
        section_capacity: totals.section_capacity,
        section_committed: totals.section_committed,
        issued_physical_pages: totals.issued_physical_pages,
        private_capacity,
        private_committed,
        default_heap_bytes: totals.default_heap_bytes,
    };
    snapshot.tracked_bytes()?;
    Some(snapshot)
}

#[test]
fn cpu_b129_issued_pages_are_distinct_from_retained_section_backing() {
    use std::sync::Arc;
    let private = Mutex::new(PrivateLedger::default());
    let totals = Mutex::new(TrackedTotals::default());
    let section = Arc::new(SectionCharge::new(&totals, 4 * PAGE, false));
    let alias = section.clone();
    section.newly_committed(2);
    record_physical_pages(&totals, 4);
    let issued = sample_ledgers(&private, &totals).unwrap();
    assert_eq!(issued.issued_physical_pages, 4);
    assert_eq!(issued.tracked_bytes(), Some(2 * PAGE));
    record_physical_pages(&totals, 1);
    record_physical_pages(&totals, 1); // duplicate/unknown free does not alter table length
    assert_eq!(sample_ledgers(&private, &totals).unwrap().issued_physical_pages, 1);
    record_physical_pages(&totals, 0);
    drop(section);
    let retained = sample_ledgers(&private, &totals).unwrap();
    assert_eq!(retained.issued_physical_pages, 0);
    assert_eq!(retained.section_capacity, 4 * PAGE);
    assert_eq!(retained.tracked_bytes(), Some(2 * PAGE));
    drop(alias);
    assert_eq!(sample_ledgers(&private, &totals).unwrap().tracked_bytes(), Some(0));
    record_physical_pages(&totals, 1);
    assert!(sample_ledgers(&private, &totals).is_none());
    record_physical_pages(&totals, usize::MAX);
    assert!(sample_ledgers(&private, &totals).is_none());
}

#[test]
fn cpu_b116_owned_sections_count_commit_once_and_retain_until_last_owner() {
    use std::sync::Arc;
    let totals = Mutex::new(TrackedTotals::default());
    let section = Arc::new(SectionCharge::new(&totals, 4 * PAGE, false));
    let alias = section.clone();
    section.newly_committed(2);
    alias.newly_committed(0); // repeated commitment of the same pages
    assert_eq!(totals.lock().unwrap().section_capacity, 4 * PAGE);
    assert_eq!(totals.lock().unwrap().section_committed, 2 * PAGE);
    drop(section);
    assert_eq!(totals.lock().unwrap().section_committed, 2 * PAGE);
    alias.newly_committed(1);
    let eager = SectionCharge::new(&totals, PAGE, true);
    eager.newly_committed(1); // SEC_COMMIT already charged at creation
    assert_eq!(totals.lock().unwrap().section_committed, 4 * PAGE);
    drop(alias);
    assert_eq!(totals.lock().unwrap().section_committed, PAGE);
    drop(eager);
    assert_eq!(totals.lock().unwrap().section_committed, 0);
    assert_eq!(totals.lock().unwrap().section_capacity, 0);
}

#[test]
fn cpu_b116_private_extent_counts_real_commit_not_repeated_requests() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_DECOMMIT, MEM_RELEASE, PAGE_READWRITE,
    };
    let mut ledger = PrivateLedger::default();
    let bytes = 4 * 4096;
    let base = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE, PAGE_READWRITE) };
    assert!(!base.is_null());
    let mut budget = MAX_REGIONS;
    let (owner, committed) = private_extent(base as usize, &mut budget).unwrap();
    assert_eq!(committed, 0);
    ledger.remember(owner);
    assert_eq!(ledger.sample(), Some((bytes, 0)));
    for _ in 0..2 {
        assert!(!unsafe { VirtualAlloc(base, 8192, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        let mut budget = MAX_REGIONS;
        ledger.remember(private_extent(base as usize, &mut budget).unwrap().0);
        assert_eq!(ledger.sample(), Some((bytes, 8192)));
    }
    assert_ne!(unsafe { VirtualFree(base, 4096, MEM_DECOMMIT) }, 0);
    assert_eq!(ledger.sample(), Some((bytes, 4096)));
    assert_ne!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0);
    assert!(ledger.sample().is_none()); // no invented zero from stale identity
    ledger.forget(base as usize);
    assert_eq!(ledger.sample(), Some((0, 0)));
}

#[test]
fn cpu_b121_existing_commit_never_claims_untracked_reservation() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, PAGE_READWRITE};
    let mut ledger = PrivateLedger::default();
    let untracked = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) };
    assert!(!untracked.is_null());
    assert!(!ledger.allocate(false, || unsafe { VirtualAlloc(untracked, 4096, MEM_COMMIT, PAGE_READWRITE) }).is_null());
    assert_eq!(ledger.sample(), Some((0, 0)));
    let tracked = ledger.allocate(true, || unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) });
    assert!(!tracked.is_null());
    assert!(!ledger.allocate(false, || unsafe { VirtualAlloc(tracked, 4096, MEM_COMMIT, PAGE_READWRITE) }).is_null());
    assert!(ledger.allocate(true, std::ptr::null_mut).is_null());
    assert_eq!(ledger.sample(), Some((PAGE, 4096)));
    assert_ne!(unsafe { VirtualFree(tracked, 0, MEM_RELEASE) }, 0);
    assert_ne!(unsafe { VirtualFree(untracked, 0, MEM_RELEASE) }, 0);
}

#[test]
fn cpu_b121_sample_requires_both_ledgers_and_keeps_domains_separate() {
    let private = Mutex::new(PrivateLedger::default());
    let totals = Mutex::new(TrackedTotals { default_heap_bytes: 512, ..Default::default() });
    let section = SectionCharge::new(&totals, 2 * PAGE, false);
    section.newly_committed(1);
    let snapshot = sample_ledgers(&private, &totals).unwrap();
    assert_eq!(snapshot.section_capacity, 2 * PAGE);
    assert_eq!(snapshot.section_committed, PAGE);
    assert_eq!(snapshot.default_heap_bytes, 512);
    assert_eq!(snapshot.committed_backing_bytes(), Some(PAGE));
    assert_eq!(snapshot.tracked_bytes(), Some(PAGE + 512));
    {
        let _writer = private.lock().unwrap();
        assert!(sample_ledgers(&private, &totals).is_none());
    }
    {
        let _writer = totals.lock().unwrap();
        assert!(sample_ledgers(&private, &totals).is_none());
    }
    drop(section);
    assert_eq!(sample_ledgers(&private, &totals).unwrap().tracked_bytes(), Some(512));
    totals.lock().unwrap().invalid = true;
    assert!(sample_ledgers(&private, &totals).is_none());
}

#[test]
fn cpu_b124_placeholder_replacement_releases_exact_private_owner() {
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc2, VirtualFree};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    use std::ptr::null;
    let mut ledger = PrivateLedger::default();
    let placeholder_kind = MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    let allocate = |at, size, kind, protect| unsafe {
        VirtualAlloc2(GetCurrentProcess(), at, size, kind, protect, std::ptr::null_mut(), 0)
    };
    assert!(!creates_private_owner(null(), placeholder_kind));
    let bytes = 4 * PAGE;
    let base = ledger.allocate(false, || allocate(null(), bytes, placeholder_kind, PAGE_NOACCESS));
    assert!(!base.is_null());
    assert_eq!(ledger.sample(), Some((0, 0)));
    let kind = MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER;
    assert!(creates_private_owner(base, kind));
    assert_eq!(ledger.allocate(true, || allocate(base, bytes, kind, PAGE_READWRITE)), base);
    assert_eq!(ledger.sample(), Some((bytes, bytes)));

    let kind = MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER;
    assert_eq!(ledger.free(base as usize, bytes, kind, || 0), 0);
    assert_eq!(ledger.sample(), Some((bytes, bytes)));
    let middle = unsafe { base.cast::<u8>().add(PAGE).cast() };
    let tail = unsafe { base.cast::<u8>().add(2 * PAGE).cast() };
    assert_ne!(ledger.free(middle as usize, PAGE, kind, || unsafe {
        VirtualFree(middle, PAGE, kind)
    }), 0);
    assert_eq!(ledger.sample(), Some((3 * PAGE, 3 * PAGE)));
    assert_eq!(ledger.owners.len(), 2);
    assert_eq!(ledger.owners[0].base, base as usize);
    assert_eq!(ledger.owners[1].base, tail as usize);

    assert_ne!(ledger.free(tail as usize, 2 * PAGE, kind, || unsafe {
        VirtualFree(tail, 2 * PAGE, kind)
    }), 0);
    assert_eq!(ledger.sample(), Some((PAGE, PAGE)));
    assert_ne!(ledger.free(base as usize, PAGE, kind, || unsafe {
        VirtualFree(base, PAGE, kind)
    }), 0);
    assert_eq!(ledger.sample(), Some((0, 0)));
    for placeholder in [base, middle, tail] {
        assert_ne!(unsafe { VirtualFree(placeholder, 0, MEM_RELEASE) }, 0);
    }
}

#[test]
fn cpu_b144_native_private_ex_and_alloc2_share_exact_owner_lifetime() {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, PAGE_READWRITE};
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_VM_OPERATION};
    use std::ptr::{null, null_mut};

    let ledger = Mutex::new(PrivateLedger::default());
    let pseudo = unsafe { GetCurrentProcess() };
    let real = unsafe { OpenProcess(PROCESS_VM_OPERATION | PROCESS_QUERY_LIMITED_INFORMATION, 0, GetCurrentProcessId()) };
    let limited = unsafe { OpenProcess(PROCESS_VM_OPERATION, 0, GetCurrentProcessId()) };
    assert!(!real.is_null());
    assert!(!limited.is_null());
    assert_eq!(process_scope(pseudo, false), ProcessScope::Current);
    assert_eq!(process_scope(real, false), ProcessScope::Current);
    assert_eq!(process_scope(limited, false), ProcessScope::Current);
    assert_eq!(process_scope(null_mut(), true), ProcessScope::Current);
    assert_eq!(process_scope(null_mut(), false), ProcessScope::Unknown);
    let base = private_alloc_in(&ledger, process_scope(limited, false), null(), MEM_RESERVE,
        || unsafe { VirtualAllocEx(limited, null(), PAGE, MEM_RESERVE, PAGE_READWRITE) });
    assert!(!base.is_null());
    assert_eq!(ledger.lock().unwrap().sample(), Some((PAGE, 0)));
    for _ in 0..2 {
        assert_eq!(private_alloc_in(&ledger, process_scope(null_mut(), true), base, MEM_COMMIT,
            || unsafe { VirtualAlloc2(null_mut(), base, 8192, MEM_COMMIT, PAGE_READWRITE, null_mut(), 0) }), base);
    }
    assert_eq!(ledger.lock().unwrap().sample(), Some((PAGE, 8192)));
    assert_ne!(private_free_in(&ledger, process_scope(real, false), base as usize, 4096, MEM_DECOMMIT,
        || unsafe { VirtualFreeEx(real, base, 4096, MEM_DECOMMIT) }), 0);
    assert_eq!(ledger.lock().unwrap().sample(), Some((PAGE, 4096)));
    assert_ne!(private_free_in(&ledger, process_scope(pseudo, false), base as usize, 0, MEM_RELEASE,
        || unsafe { VirtualFreeEx(pseudo, base, 0, MEM_RELEASE) }), 0);
    assert_eq!(ledger.lock().unwrap().sample(), Some((0, 0)));
    let base = private_alloc_in(&ledger, process_scope(null_mut(), true), null(), MEM_RESERVE | MEM_COMMIT,
        || unsafe { VirtualAlloc2(null_mut(), null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, null_mut(), 0) });
    assert!(!base.is_null());
    assert_eq!(ledger.lock().unwrap().sample(), Some((PAGE, PAGE)));
    assert_ne!(private_free_in(&ledger, process_scope(real, false), base as usize + 1, 0, MEM_RELEASE,
        || unsafe { VirtualFreeEx(real, base.wrapping_byte_add(1), 0, MEM_RELEASE) }), 0);
    assert_eq!(ledger.lock().unwrap().sample(), Some((0, 0)));
    assert_ne!(unsafe { CloseHandle(limited) }, 0);
    assert_ne!(unsafe { CloseHandle(real) }, 0);
}

#[test]
fn cpu_b154_native_free_ex_preserves_native_errors_and_scope() {
    use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, PAGE_READWRITE};
    let process = unsafe { GetCurrentProcess() };
    let a = unsafe { VirtualAllocEx(process, std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    let b = unsafe { VirtualAllocEx(process, std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!a.is_null() && !b.is_null());
    for (size, kind) in [(1, MEM_RELEASE), (1, MEM_DECOMMIT), (0, MEM_RELEASE)] {
        unsafe { SetLastError(0x154) };
        let offset = usize::from(kind == MEM_RELEASE && size == 0);
        let expected = unsafe { VirtualFreeEx(process, a.wrapping_byte_add(offset), size, kind) };
        let expected_error = unsafe { GetLastError() };
        unsafe { SetLastError(0x154) };
        let actual = free_ex(process, b.wrapping_byte_add(offset), size, kind);
        let actual_error = unsafe { GetLastError() };
        assert_eq!((actual, actual_error), (expected, expected_error));
    }
    // Unknown handle does not acquire the current-process write lease.
    let _reading = victory_gpu::title_memory_reading();
    unsafe { SetLastError(0x154) };
    let expected = unsafe { VirtualFreeEx(std::ptr::null_mut(), a, 0, MEM_RELEASE) };
    let expected_error = unsafe { GetLastError() };
    unsafe { SetLastError(0x154) };
    let actual = free_ex(std::ptr::null_mut(), a, 0, MEM_RELEASE);
    assert_eq!((actual, unsafe { GetLastError() }), (expected, expected_error));
}

#[test]
fn cpu_b144_native_private_scope_never_guesses_remote_or_unknown_ownership() {
    let ledger = Mutex::new(PrivateLedger::default());
    let base = std::ptr::null();
    let result = 0x10000usize as *mut c_void;
    unsafe { SetLastError(1234) };
    let scope = process_scope(std::ptr::null_mut(), false);
    assert_eq!(scope, ProcessScope::Unknown);
    assert_eq!(unsafe { GetLastError() }, 1234);
    let failed = private_alloc_in(&ledger, scope, base, MEM_RESERVE, || {
        assert_eq!(unsafe { GetLastError() }, 1234);
        unsafe { SetLastError(4321) };
        std::ptr::null_mut()
    });
    assert!(failed.is_null());
    assert_eq!(unsafe { GetLastError() }, 4321);
    assert_eq!(ledger.lock().unwrap().sample(), Some((0, 0)));
    assert_eq!(private_alloc_in(&ledger, ProcessScope::Other, base, MEM_RESERVE, || result), result);
    assert_eq!(private_free_in(&ledger, ProcessScope::Other, result as usize, 0, MEM_RELEASE, || 1), 1);
    assert_eq!(ledger.lock().unwrap().sample(), Some((0, 0)));
    assert_eq!(private_free_in(&ledger, scope, result as usize, 0, MEM_RELEASE, || 0), 0);
    assert_eq!(ledger.lock().unwrap().sample(), Some((0, 0)));
    assert_eq!(private_alloc_in(&ledger, scope, base, MEM_RESERVE, || result), result);
    assert!(ledger.lock().unwrap().sample().is_none());
    let ledger = Mutex::new(PrivateLedger::default());
    assert_eq!(private_free_in(&ledger, scope, result as usize, 0, MEM_RELEASE, || {
        unsafe { SetLastError(2468) };
        1
    }), 1);
    assert_eq!(unsafe { GetLastError() }, 2468);
    assert!(ledger.lock().unwrap().sample().is_none());
}
