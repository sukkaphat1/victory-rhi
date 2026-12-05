//! Owns the extra CPU mapping of a title section opened as a native heap.
//!
//! The heap stores an IUnknown notice using its private-data interface.
//! Every placed buffer also retains the heap, so a descriptor or submitted
//! list that only holds the buffer still keeps the mapping alive. No title
//! pointer or section handle is used to release the extra view.

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};
use windows::core::{GUID, HRESULT, IUnknown, Interface};
use windows_sys::Win32::System::Memory as mem;

type SectionCharge = std::sync::Arc<dyn Send + Sync>;
type PendingView = (usize, Option<TitleBudget>, Option<std::sync::Arc<()>>, Option<SectionCharge>);
static RELEASED: Mutex<Vec<PendingView>> = Mutex::new(Vec::new());

// Independent title allocations use the same native section owner as the
// existing port. Bound their committed bytes, including retired mappings
// which the driver has not yet released.
static TITLE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const TITLE_LIMIT: u64 = 512 << 20;

pub(super) struct TitleBudget(u64);

impl TitleBudget {
    pub(super) fn reserve(bytes: u64) -> Option<Self> {
        if bytes == 0 { return None; }
        TITLE_BYTES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
            used.checked_add(bytes).filter(|&next| next <= TITLE_LIMIT)
        }).ok()?;
        Some(Self(bytes))
    }
}

impl Drop for TitleBudget {
    fn drop(&mut self) {
        TITLE_BYTES.fetch_sub(self.0, Ordering::AcqRel);
    }
}

/// A successful MapViewOfFile of our own. Its eventual unmap is independent
/// of the title's aliases or the numeric section handle.
pub(super) struct View(usize, Option<TitleBudget>, Option<std::sync::Arc<()>>, Option<SectionCharge>);

impl View {
    /// # Safety
    /// `address` is a non-null, exclusively owned MapViewOfFile result.
    pub(super) unsafe fn from_raw(address: usize) -> Self {
        debug_assert_ne!(address, 0);
        Self(address, None, None, None)
    }

    pub(super) fn with_budget(mut self, budget: TitleBudget) -> Self {
        self.1 = Some(budget);
        self
    }

    pub(super) fn with_section_charge(mut self, charge: Option<SectionCharge>) -> Self {
        self.3 = charge;
        self
    }

    /// The allocation registry only keeps a Weak reference. Even a bare
    /// descriptor COM reference keeps this token alive via the heap notice.
    /// A failed unmap must keep it alive too.
    pub(super) fn track_lifetime(&mut self) -> std::sync::Weak<()> {
        std::sync::Arc::downgrade(self.2.get_or_insert_with(|| std::sync::Arc::new(())))
    }

    pub(super) fn into_notice(self) -> IUnknown {
        let raw = Box::into_raw(Box::new(Notice {
            methods: &METHODS.0,
            refs: AtomicU32::new(1),
            _view: self,
        }));
        // SAFETY: our IUnknown-layout object owns exactly one reference.
        unsafe { IUnknown::from_raw(raw.cast()) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        // A native heap may be in its final Release call. Do not reenter
        // Win32 from the private-data callback; collect outside it.
        RELEASED.lock().unwrap_or_else(|e| e.into_inner()).push((self.0, self.1.take(), self.2.take(), self.3.take()));
    }
}

/// Return a failed unmap to the queue rather than dropping its identity.
/// A driver's last heap release can still be unwinding when another
/// thread collects. The next collection retries, without reusing the view.
fn collect_with<T>(released: &Mutex<Vec<T>>, mut unmap: impl FnMut(&T) -> bool) {
    let pending = std::mem::take(&mut *released.lock().unwrap_or_else(|e| e.into_inner()));
    let failed: Vec<_> = pending.into_iter().filter(|item| !unmap(item)).collect();
    if !failed.is_empty() {
        released.lock().unwrap_or_else(|e| e.into_inner()).extend(failed);
    }
}

pub(super) fn collect() {
    collect_with(&RELEASED, |(at, _, _, _)| {
        // SAFETY: exactly the mapping address we took ownership of, never
        // a title address. It is no longer owned by a live native heap.
        let unmapped = unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: *at as *mut c_void }) != 0 };
        if unmapped { crate::residency::note_host_commit_changed(); }
        unmapped
    });
}

#[repr(C)]
struct Notice {
    methods: &'static [*const (); 3],
    refs: AtomicU32,
    _view: View,
}

struct Methods([*const (); 3]);
// SAFETY: this immutable table contains only function pointers.
unsafe impl Sync for Methods {}

static METHODS: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: ordinary IUnknown ABI.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
        HRESULT(0x8000_4002u32 as i32)
    }
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: a live Notice.
    unsafe { (*this.cast::<Notice>()).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: last COM reference destroys the original box exactly once.
    unsafe {
        let left = (*this.cast::<Notice>()).refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            drop(Box::from_raw(this.cast::<Notice>()));
        }
        left
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};

    #[test]
    fn native18_failed_unmap_is_retried_without_duplicate_or_lost_addresses() {
        let released = Mutex::new(vec![11, 22, 33]);
        let mut attempts = Vec::new();
        collect_with(&released, |&at| { attempts.push(at); at != 22 });
        assert_eq!(attempts, [11, 22, 33]);
        assert_eq!(*released.lock().unwrap(), [22]);
        collect_with(&released, |&at| { attempts.push(at); true });
        assert_eq!(attempts, [11, 22, 33, 22]);
        assert!(released.lock().unwrap().is_empty());
    }

    #[test]
    fn native_title_retired_mapping_lifetime_survives_failed_unmap() {
        let token = std::sync::Arc::new(());
        let lifetime = std::sync::Arc::downgrade(&token);
        let pending = Mutex::new(vec![(0x1000usize, token)]);
        collect_with(&pending, |_| false);
        assert_ne!(lifetime.strong_count(), 0);
        collect_with(&pending, |_| true);
        assert_eq!(lifetime.strong_count(), 0);
    }

    #[test]
    fn native18_actual_section_view_lives_through_last_native_notice_reference() {
        // A CPU-only Win32 mapping, no D3D12 object or driver required.
        unsafe {
            let section = mem::CreateFileMappingW(
                INVALID_HANDLE_VALUE, std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_COMMIT, 0, 65536,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let first = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, 65536);
            let second = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, 65536);
            assert!(!first.Value.is_null() && !second.Value.is_null());
            let at = second.Value as usize;
            let charge = std::sync::Arc::new(());
            let lifetime = std::sync::Arc::downgrade(&charge);
            crate::inplace::title_memory_section_owned(section as usize, 65536, true, Some(charge.clone()));
            let notice = View::from_raw(at)
                .with_section_charge(crate::inplace::section_commit_owner(section as usize)).into_notice();
            // Emulate SetPrivateDataInterface taking its own reference,
            // then a descriptor/recorded list keeping the native owner.
            let cache = notice.clone();
            let submitted = notice.cast::<IUnknown>().unwrap();
            drop(notice);
            drop(cache);
            assert_ne!(mem::UnmapViewOfFile(first), 0);
            crate::inplace::title_memory_section_gone(section as usize);
            assert_ne!(CloseHandle(section), 0);
            drop(charge);
            assert!(crate::inplace::section_commit_owner(section as usize).is_none());
            collect();
            assert_ne!(lifetime.strong_count(), 0);
            let mut info: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            assert_ne!(mem::VirtualQuery(at as *const _, &mut info, size_of_val(&info)), 0);
            assert_eq!(info.State, mem::MEM_COMMIT);
            // The original view and handle are gone, but this owner still
            // has a live alias to the same committed section.
            (at as *mut u8).write(0x5A);
            assert_eq!((at as *const u8).read(), 0x5A);
            drop(submitted);
            // Even final COM release is not yet physical retirement.
            assert_ne!(lifetime.strong_count(), 0);
            collect();
            assert_eq!(lifetime.strong_count(), 0);
            assert_ne!(mem::VirtualQuery(at as *const _, &mut info, size_of_val(&info)), 0);
            assert_eq!(info.State, mem::MEM_FREE);
        }
    }

    #[test]
    fn cpu_b148_section_charge_survives_alias_retirement_and_unmap_failure() {
        let charge = std::sync::Arc::new(());
        let lifetime = std::sync::Arc::downgrade(&charge);
        let alias_a: SectionCharge = charge.clone();
        let alias_b: SectionCharge = charge.clone();
        let pending: Mutex<Vec<PendingView>> = Mutex::new(vec![
            (11, None, None, Some(alias_a)),
            (22, None, None, Some(alias_b)),
        ]);
        drop(charge);
        collect_with(&pending, |item| item.0 == 11);
        assert_eq!(lifetime.strong_count(), 1);
        collect_with(&pending, |_| false);
        assert_eq!(lifetime.strong_count(), 1);
        collect_with(&pending, |_| true);
        assert_eq!(lifetime.strong_count(), 0);
    }
}
