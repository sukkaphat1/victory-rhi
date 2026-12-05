//! Native backing snapshots of standalone, serialized guest-created
//! heaps. Requested block sizes never enter this calculation.
use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
use windows_sys::Win32::Foundation::ERROR_NO_MORE_ITEMS;
use windows_sys::Win32::System::Memory::{HeapLock, HeapUnlock, HeapWalk, PROCESS_HEAP_ENTRY};

const REGION: u16 = 1; // PROCESS_HEAP_REGION
const UNCOMMITTED: u16 = 2; // PROCESS_HEAP_UNCOMMITTED_RANGE
const BUSY: u16 = 4; // PROCESS_HEAP_ENTRY_BUSY
const MAX_ENTRIES: usize = 65_536;
const MAX_EXTENTS: usize = 256;
const MAX_QUERIES: usize = 65_536;
static EPOCH: AtomicU64 = AtomicU64::new(1);

pub(super) fn epoch() -> u64 { EPOCH.load(Ordering::Relaxed) }
pub(super) fn request() { EPOCH.fetch_add(1, Ordering::Relaxed); }

#[derive(Debug, Clone, Copy)]
pub(super) struct Extent {
    pub(super) base: usize,
    pub(super) end: usize,
    pub(super) committed: usize,
    region: u8,
}

#[derive(Debug)]
pub(super) struct Footprint {
    pub(super) extents: Vec<Extent>,
}

impl Footprint {
    pub(super) fn committed(&self) -> Option<usize> {
        self.extents.iter().try_fold(0usize, |sum, e| sum.checked_add(e.committed))
    }

    /// Refuse a stale extent at reporting time. A matching extent is
    /// not proof against unobserved destroy/reuse or new heap regions,
    /// so the sample remains scoped to the last observed native walk.
    pub(super) fn revalidate(&self, budget: &mut usize) -> bool {
        self.extents.iter().all(|e| {
            super::super::title_memory::heap_private_extent(e.base, budget)
                == Some((e.base, e.end, e.committed))
        })
    }
}

// Resolve the actual native thread error helpers before registering
// wrappers. If unavailable, refuse intrusive walks rather than alter
// the guest's last native status.
struct ErrorApi {
    get: unsafe extern "system" fn() -> i32,
    set: unsafe extern "system" fn(i32),
}
fn errors_api() -> Option<&'static ErrorApi> {
    static API: OnceLock<Option<ErrorApi>> = OnceLock::new();
    API.get_or_init(|| {
        if super::super::on_wine() { return None; }
        Some(ErrorApi {
            get: unsafe { std::mem::transmute(crate::host::function("ntdll.dll", "RtlGetLastNtStatus")?) },
            set: unsafe { std::mem::transmute(crate::host::function("ntdll.dll", "RtlSetLastWin32ErrorAndNtStatusFromNtStatus")?) },
        })
    }).as_ref()
}
pub(super) fn init() { let _ = errors_api(); }

pub(super) struct Errors {
    win32: u32,
    nt: Option<(&'static ErrorApi, i32)>,
}
impl Errors {
    pub(super) fn capture() -> Self {
        let win32 = unsafe { GetLastError() };
        let nt = errors_api().map(|api| (api, unsafe { (api.get)() }));
        Self { win32, nt }
    }
    pub(super) fn restore(self) {
        unsafe {
            if let Some((api, status)) = self.nt { (api.set)(status); }
            SetLastError(self.win32);
        }
    }
}

/// Caller owns an active native operation on this heap (or has not yet
/// published the newly created heap). Never hold the ledger mutex while
/// acquiring HeapLock; the native lock may be held by another guest.
/// HEAP_NO_SERIALIZE and caller-supplied heap storage are excluded by
/// the caller. No allocation occurs inside the native lock.
pub(super) fn walk(heap: *mut c_void) -> Option<Footprint> {
    let errors = Errors::capture();
    let result = (|| {
        errors.nt?;
        if heap.is_null() { return None; }
        let mut extents = Vec::new();
        extents.try_reserve_exact(MAX_EXTENTS).ok()?;
        if unsafe { HeapLock(heap) } == 0 { return None; }
        let walked = walk_locked(heap, &mut extents);
        let unlocked = unsafe { HeapUnlock(heap) } != 0;
        if unlocked && walked.is_some() { Some(Footprint { extents }) } else { None }
    })();
    errors.restore();
    result
}

fn walk_locked(heap: *mut c_void, extents: &mut Vec<Extent>) -> Option<()> {
    let mut entry = PROCESS_HEAP_ENTRY::default();
    let mut budget = MAX_QUERIES;
    for _ in 0..MAX_ENTRIES {
        unsafe { SetLastError(0) };
        if unsafe { HeapWalk(heap, &mut entry) } == 0 {
            if unsafe { GetLastError() } != ERROR_NO_MORE_ITEMS || extents.is_empty() { return None; }
            return Some(());
        }
        let address = entry.lpData as usize;
        let stop = address.checked_add(entry.cbData as usize)?;
        let region = entry.iRegionIndex;
        if entry.wFlags & !(REGION | UNCOMMITTED | BUSY | 0x10 | 0x20) != 0
            || (entry.wFlags & (REGION | UNCOMMITTED | BUSY)).count_ones() > 1 { return None; }
        // Every ordinary entry should refer to a previously enumerated
        // region. Large blocks omit PROCESS_HEAP_REGION and get their
        // own VirtualAlloc region; distinguish these by allocation base.
        if let Some(known) = extents.iter().find(|e: &&Extent| e.base <= address && address < e.end) {
            if known.region != region || stop > known.end || entry.wFlags & REGION != 0 {
                return None;
            }
            continue;
        }
        let ordinary = entry.wFlags & REGION != 0;
        if !ordinary && (entry.wFlags & BUSY == 0 || entry.wFlags & UNCOMMITTED != 0) { return None; }
        let (base, end, committed) = super::super::title_memory::heap_private_extent(address, &mut budget)?;
        if base > address || stop > end || committed == 0
            || extents.len() == MAX_EXTENTS
            || extents.iter().any(|e| e.region == region || (base < e.end && e.base < end)) {
            return None;
        }
        if ordinary {
            // The region entry explicitly names the heap's own extent.
            // Verify its reported block bounds and committed size against
            // the OS reservation rather than adding dwCommittedSize.
            let details = unsafe { entry.Anonymous.Region };
            let first = details.lpFirstBlock as usize;
            let last = details.lpLastBlock as usize;
            if first < base || first > last || last > end
                || details.dwCommittedSize as usize != committed
                || (details.dwCommittedSize as usize).checked_add(details.dwUnCommittedSize as usize)? != end - base {
                return None;
            }
        }
        extents.push(Extent { base, end, committed, region });
    }
    // A bounded incomplete walk cannot authorize any subtotal.
    None
}

#[derive(Clone, Copy)]
struct SharedCandidate {
    ptr: usize,
    requested: usize,
    extent: Extent,
    matched: bool,
    rejected: bool,
}

/// Microsoft documents that independently allocated large heap blocks
/// have their own region index and no PROCESS_HEAP_REGION header.
/// For a shared heap, a complete enumeration must prove that exact
/// observed pointer is the sole entry in its private reservation and
/// region. Ordinary heap regions are never attributed to the guest.
/// The caller establishes a serialized, live native heap identity.
pub(super) fn walk_shared(heap: *mut c_void, candidates: &[(usize, usize)]) -> Option<Vec<(usize, Extent)>> {
    let errors = Errors::capture();
    let result = (|| {
        errors.nt?;
        if heap.is_null() || candidates.is_empty() { return None; }
        let mut proofs = Vec::new();
        let mut measured = Vec::new();
        proofs.try_reserve_exact(candidates.len()).ok()?;
        measured.try_reserve_exact(candidates.len()).ok()?;
        if unsafe { HeapLock(heap) } == 0 { return None; }
        let walked = walk_shared_locked(heap, candidates, &mut proofs, &mut measured);
        let unlocked = unsafe { HeapUnlock(heap) } != 0;
        if unlocked && walked.is_some() { Some(measured) } else { None }
    })();
    errors.restore();
    result
}

fn walk_shared_locked(heap: *mut c_void, candidates: &[(usize, usize)],
    proofs: &mut Vec<SharedCandidate>, measured: &mut Vec<(usize, Extent)>) -> Option<()> {
    let mut budget = MAX_QUERIES;
    for &(ptr, requested) in candidates {
        let Some((base, end, committed)) =
            super::super::title_memory::heap_private_extent(ptr, &mut budget) else { continue; };
        if base > ptr || ptr.checked_add(requested)? > end || committed < requested { continue; }
        proofs.push(SharedCandidate { ptr, requested,
            extent: Extent { base, end, committed, region: 0 }, matched: false, rejected: false });
    }
    proofs.sort_unstable_by_key(|p| p.extent.base);
    // More than one observed candidate in one allocation is already
    // proof that none of those candidates exclusively owns the backing.
    for i in 1..proofs.len() {
        if proofs[i - 1].extent.end > proofs[i].extent.base {
            proofs[i - 1].rejected = true;
            proofs[i].rejected = true;
        }
    }
    proofs.retain(|p| !p.rejected);
    let mut counts = [0usize; 256];
    let mut entry = PROCESS_HEAP_ENTRY::default();
    for _ in 0..MAX_ENTRIES {
        unsafe { SetLastError(0) };
        if unsafe { HeapWalk(heap, &mut entry) } == 0 {
            if unsafe { GetLastError() } != ERROR_NO_MORE_ITEMS { return None; }
            for proof in proofs.iter() {
                if proof.matched && !proof.rejected && counts[proof.extent.region as usize] == 1 {
                    measured.push((proof.ptr, proof.extent));
                }
            }
            return Some(());
        }
        let address = entry.lpData as usize;
        let end = address.checked_add((entry.cbData as usize).max(1))?;
        let region = entry.iRegionIndex;
        if entry.wFlags & !(REGION | UNCOMMITTED | BUSY | 0x10 | 0x20) != 0
            || (entry.wFlags & (REGION | UNCOMMITTED | BUSY)).count_ones() > 1 { return None; }
        counts[region as usize] += 1;
        // At most MAX_CANDIDATES preallocated entries. No Rust allocator
        // call occurs under the shared native heap lock.
        let first = proofs.partition_point(|p| p.extent.end <= address);
        for p in proofs[first..].iter_mut().take_while(|p| p.extent.base < end) {
            if p.extent.end <= address || p.rejected { continue; }
            if !p.matched && entry.wFlags == BUSY && address == p.ptr
                && end <= p.extent.end && entry.cbData as usize >= p.requested {
                p.matched = true;
                p.extent.region = region;
            } else {
                p.rejected = true;
            }
        }
    }
    None
}

#[test]
fn cpu_b149_heap_walk_preserves_both_native_thread_errors() {
    let api = errors_api().unwrap();
    let heap = unsafe { HeapCreate(0, 0, 0) };
    assert!(!heap.is_null());
    let status = 0xc000000du32 as i32;
    unsafe { (api.set)(status); SetLastError(1234); }
    let measured = walk(heap).unwrap();
    assert!(measured.committed().unwrap() > 0);
    assert_eq!(unsafe { GetLastError() }, 1234);
    assert_eq!(unsafe { (api.get)() }, status);
    assert_ne!(unsafe { HeapDestroy(heap) }, 0);
}

#[test]
fn cpu_b150_shared_walk_proves_only_independent_large_regions() {
    let heap = unsafe { HeapCreate(0, 0, 0) };
    assert!(!heap.is_null());
    let small = unsafe { HeapAlloc(heap, 0, 64) };
    let large = unsafe { HeapAlloc(heap, 0, 2 << 20) };
    let unrelated = unsafe { HeapAlloc(heap, 0, 64) };
    assert!(!small.is_null() && !large.is_null() && !unrelated.is_null());
    let candidates = [(small as usize, 64), (large as usize, 2 << 20)];
    let proof = walk_shared(heap, &candidates).unwrap();
    assert_eq!(proof.len(), 1);
    assert_eq!(proof[0].0, large as usize);
    assert!(proof[0].1.committed >= 2 << 20);
    assert!(walk_shared(heap, &[(large as usize + 16, 64)]).unwrap().is_empty());
    assert!(walk_shared(heap, &[(large as usize, 2 << 20), (large as usize + 16, 64)]).unwrap().is_empty());
    assert_ne!(unsafe { HeapFree(heap, 0, small) }, 0);
    assert_ne!(unsafe { HeapFree(heap, 0, unrelated) }, 0);
    assert_ne!(unsafe { HeapFree(heap, 0, large) }, 0);
    assert!(walk_shared(heap, &[(large as usize, 2 << 20)]).unwrap().is_empty());
    assert_ne!(unsafe { HeapDestroy(heap) }, 0);
}
