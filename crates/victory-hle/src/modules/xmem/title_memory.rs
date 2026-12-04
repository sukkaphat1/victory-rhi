//! Guest-owned memory accounting, separate from OS process and DXGI use.
//! No alias view creates a second section commitment. Private allocation
//! samples follow allocation identities, not a sum of commit requests.
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_PRIVATE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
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
struct SectionTotals {
    capacity: AtomicUsize,
    committed: AtomicUsize,
}

static SECTIONS: SectionTotals = SectionTotals {
    capacity: AtomicUsize::new(0), committed: AtomicUsize::new(0),
};

/// Lives through the last Section Arc, not the first guest free or unmap.
/// The existing page bitmap is authoritative for first successful commit.
pub(super) struct SectionCharge<'a> {
    totals: &'a SectionTotals,
    capacity: usize,
    committed: AtomicUsize,
    eager: bool,
}

impl<'a> SectionCharge<'a> {
    fn new(totals: &'a SectionTotals, capacity: usize, eager: bool) -> Self {
        let committed = if eager { capacity } else { 0 };
        totals.capacity.fetch_add(capacity, Ordering::AcqRel);
        totals.committed.fetch_add(committed, Ordering::AcqRel);
        Self { totals, capacity, committed: AtomicUsize::new(committed), eager }
    }

    pub(super) fn newly_committed(&self, pages: usize) {
        if self.eager || pages == 0 { return; }
        let bytes = pages.checked_mul(PAGE).expect("section page extent");
        let prior = self.committed.fetch_add(bytes, Ordering::AcqRel);
        assert!(prior <= self.capacity && bytes <= self.capacity - prior);
        self.totals.committed.fetch_add(bytes, Ordering::AcqRel);
    }
}

impl Drop for SectionCharge<'_> {
    fn drop(&mut self) {
        self.totals.committed.fetch_sub(*self.committed.get_mut(), Ordering::AcqRel);
        self.totals.capacity.fetch_sub(self.capacity, Ordering::AcqRel);
    }
}

pub(super) fn section_charge(capacity: usize, eager: bool) -> Option<SectionCharge<'static>> {
    enabled().then(|| SectionCharge::new(&SECTIONS, capacity, eager))
}

// The heap subtotal counts only the default allocator's non-virtual host
// allocations. A custom title allocator can suballocate tracked XMem
// spans; counting its requests again would double count the backing.
static HEAP_BYTES: AtomicUsize = AtomicUsize::new(0);
static HEAP_VALID: AtomicBool = AtomicBool::new(true);

pub(super) fn heap_alloc(bytes: usize) {
    if enabled() && HEAP_BYTES.fetch_update(Ordering::AcqRel, Ordering::Acquire,
        |n| n.checked_add(bytes)).is_err() {
        HEAP_VALID.store(false, Ordering::Release);
    }
}

pub(super) fn heap_free(bytes: usize) {
    if enabled() && HEAP_BYTES.fetch_update(Ordering::AcqRel, Ordering::Acquire,
        |n| n.checked_sub(bytes)).is_err() {
        HEAP_VALID.store(false, Ordering::Release);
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
pub(super) fn private_alloc(eligible: bool, make: impl FnOnce() -> *mut c_void) -> *mut c_void {
    if !eligible || !enabled() { return make(); }
    let mut ledger = PRIVATE.lock().unwrap_or_else(|e| e.into_inner());
    let at = make();
    if !at.is_null() {
        let mut budget = MAX_REGIONS;
        match private_extent(at as usize, &mut budget) {
            Some((owner, _)) => ledger.remember(owner),
            None => ledger.invalid = true,
        }
    }
    at
}

pub(super) fn private_free(base: usize, release: bool, free: impl FnOnce() -> i32) -> i32 {
    if !enabled() { return free(); }
    let mut ledger = PRIVATE.lock().unwrap_or_else(|e| e.into_inner());
    let ok = free();
    if ok != 0 && release { ledger.forget(base); }
    ok
}

/// A tracked subtotal, not an assertion that all title allocations or
/// bandwidth classes have been identified. Keep the host process and
/// adapter pressure checks independent of this domain.
#[derive(Debug)]
pub(super) struct Snapshot {
    pub(super) section_capacity: usize,
    pub(super) section_committed: usize,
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
    if !enabled() || !HEAP_VALID.load(Ordering::Acquire) { return None; }
    let (private_capacity, private_committed) = PRIVATE.try_lock().ok()?.sample()?;
    let section_capacity = SECTIONS.capacity.load(Ordering::Acquire);
    let section_committed = SECTIONS.committed.load(Ordering::Acquire);
    if section_committed > section_capacity { return None; }
    Some(Snapshot { section_capacity, section_committed, private_capacity, private_committed,
        default_heap_bytes: HEAP_BYTES.load(Ordering::Acquire) })
}

#[test]
fn cpu_b116_owned_sections_count_commit_once_and_retain_until_last_owner() {
    use std::sync::Arc;
    let totals = SectionTotals::default();
    let section = Arc::new(SectionCharge::new(&totals, 4 * PAGE, false));
    let alias = section.clone();
    section.newly_committed(2);
    alias.newly_committed(0); // repeated commitment of the same pages
    assert_eq!(totals.capacity.load(Ordering::Acquire), 4 * PAGE);
    assert_eq!(totals.committed.load(Ordering::Acquire), 2 * PAGE);
    drop(section);
    assert_eq!(totals.committed.load(Ordering::Acquire), 2 * PAGE);
    alias.newly_committed(1);
    let eager = SectionCharge::new(&totals, PAGE, true);
    eager.newly_committed(1); // SEC_COMMIT already charged at creation
    assert_eq!(totals.committed.load(Ordering::Acquire), 4 * PAGE);
    drop(alias);
    assert_eq!(totals.committed.load(Ordering::Acquire), PAGE);
    drop(eager);
    assert_eq!(totals.committed.load(Ordering::Acquire), 0);
    assert_eq!(totals.capacity.load(Ordering::Acquire), 0);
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
