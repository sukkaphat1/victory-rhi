//! Guest-owned memory accounting, separate from OS process and DXGI use.
//! No alias view creates a second section commitment. Private allocation
//! samples follow allocation identities, not a sum of commit requests.
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_PRIVATE, MEM_RELEASE, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, VirtualQuery,
};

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
            let mut budget = MAX_REGIONS;
            match private_extent(at as usize, &mut budget) {
                Some((owner, _)) if owner.base == at as usize => self.remember(owner),
                _ => self.invalid = true,
            }
        }
        at
    }

    fn free(&mut self, base: usize, size: usize, kind: u32, free: impl FnOnce() -> i32) -> i32 {
        let ok = free();
        if ok != 0 {
            if kind == MEM_RELEASE && size == 0 {
                self.forget(base);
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
        let survivors = [PrivateOwner { base: owner.base, end: cut.base },
            PrivateOwner { base: cut.end, end: owner.end }];
        let survivors = survivors.into_iter().filter(|owner| owner.base < owner.end);
        if !survivors.clone().all(|owner| private_extent(owner.base, &mut budget)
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
        if info.AllocationBase as usize != base { break; }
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

/// Serialize bookkeeping with the actual OS operation. Failure never
/// changes the ledger, and no GPU or title-memory callbacks run under it.
pub(super) fn private_alloc(base: *const c_void, kind: u32, make: impl FnOnce() -> *mut c_void) -> *mut c_void {
    if !enabled() || kind & MEM_RESERVE_PLACEHOLDER != 0 { return make(); }
    let new_owner = creates_private_owner(base, kind);
    let mut last_error = 0;
    let at = PRIVATE.lock().unwrap_or_else(|e| e.into_inner()).allocate(new_owner, || {
        let at = make();
        // SAFETY: reads this thread's last-error value.
        last_error = unsafe { GetLastError() };
        at
    });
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
    if !enabled() { return free(); }
    let mut last_error = 0;
    let ok = PRIVATE.lock().unwrap_or_else(|e| e.into_inner()).free(base, size, kind, || {
        let ok = free();
        // SAFETY: reads this thread's last-error value.
        last_error = unsafe { GetLastError() };
        ok
    });
    // SAFETY: restore the OS call's result after bookkeeping and unlocking.
    unsafe { SetLastError(last_error) };
    ok
}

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
    pub(super) fn tracked_bytes(&self) -> Option<usize> {
        self.section_committed.checked_add(self.private_committed)?.checked_add(self.default_heap_bytes)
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
