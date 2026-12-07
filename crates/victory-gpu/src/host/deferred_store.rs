//! Bottom-of-pipe CPU writes retain their recorded destination identity.
use crate::{object::This, queue::Written, resource::NativeRange};
use std::sync::Arc;

pub(crate) fn ordered() -> bool {
    crate::resource::native_title_used() || crate::port::ordering() || crate::port::ordering_used()
}

struct ResourceOwner(usize);
impl ResourceOwner {
    fn pin_explicit(resource: This, at: usize, end: usize) -> Option<(Self, usize)> {
        if resource.is_null() || !unsafe { crate::object::try_add_live_ref(resource) } { return None; }
        let owner = Self(resource as usize);
        let (data, size) = crate::resource::buffer_bytes(resource)?;
        let base = data as usize;
        if at < base || end > base.checked_add(usize::try_from(size).ok()?)? { return None; }
        Some((owner, base))
    }
}
impl Drop for ResourceOwner {
    fn drop(&mut self) { crate::resource::resource_release(self.0 as This); }
}

struct Exact {
    _owner: Option<ResourceOwner>,
    native: Option<Arc<crate::resource::NativeTitleBuffer>>,
    ticket: Arc<crate::texback::Ticket>,
    epoch: u64,
}

/// Clone ownership into the actual late flight, not just its prediction
/// metadata. Legacy stores retain a known Resource without acquiring an
/// ordered mapping ticket or changing compatibility write semantics.
#[derive(Clone)]
pub(super) struct DeferredStore {
    at: usize,
    what: Written,
    bytes: usize,
    exact: Option<Arc<Exact>>,
    _legacy_owner: Option<Arc<ResourceOwner>>,
}

impl DeferredStore {
    pub(super) fn legacy(at: usize, what: Written, bytes: usize) -> Self {
        Self { at, what, bytes, exact: None, _legacy_owner: None }
    }

    pub(super) fn record(at: usize, what: Written, bytes: usize, resource: Option<This>, ordered: bool) -> Option<Self> {
        let end = at.checked_add(bytes)?;
        if at == 0 || !matches!(bytes, 4 | 8) { return None; }
        if !ordered {
            let owner = if let Some(resource) = resource {
                // Explicit query result: retain that actual allocation,
                // not a lookup of whichever resource later occupies at.
                Some(ResourceOwner::pin_explicit(resource, at, end)?.0)
            } else {
                // A raw value store has no explicit Resource. Keep one
                // only when the registry can uniquely prove ownership.
                crate::shadow::pin_committed_buffer(at as u64, bytes as u64)
                    .map(|key| ResourceOwner(key.resource))
            };
            return Some(Self { _legacy_owner: owner.map(Arc::new), ..Self::legacy(at, what, bytes) });
        }
        let native = match crate::resource::native_title_lease(at as u64, bytes as u64) {
            NativeRange::Owned(owner, _) => Some(owner),
            NativeRange::Conflict => return None,
            NativeRange::Unknown => None,
        };
        let (owner, base) = if let Some(resource) = resource {
            // Explicit query destination supplied by the live recording call.
            let (owner, base) = ResourceOwner::pin_explicit(resource, at, end)?;
            (Some(owner), base)
        } else if let Some(key) = crate::shadow::pin_buffer(at as u64, Some(bytes as u64)) {
            (Some(ResourceOwner(key.resource)), usize::try_from(key.start).ok()?)
        } else if let Some(native) = &native {
            (None, native.cpu)
        } else {
            // An arbitrary address with no live owner is not a receipt.
            return None;
        };
        let _mapping = crate::watch::title_memory_reading_now()?;
        let epoch = crate::watch::changes();
        if !epoch.is_multiple_of(2) || !crate::texback::native_destination(at, bytes)
            || native.as_ref().is_some_and(|owner| !owner.accessible()) { return None; }
        let ticket = crate::texback::track_range(owner.as_ref().map_or(0, |r| r.0), base, at, end);
        Some(Self { at, what, bytes, exact: Some(Arc::new(Exact { _owner: owner, native, ticket, epoch })), _legacy_owner: None })
    }

    pub(super) fn range(&self) -> (usize, usize) { (self.at, self.at + self.bytes) }
    pub(super) fn metadata(&self) -> (usize, Written, usize) { (self.at, self.what, self.bytes) }
    pub(super) fn exact(&self) -> bool { self.exact.is_some() }

    pub(super) fn preflight(&self) -> bool {
        let Some(exact) = &self.exact else { return true; };
        let Some(_mapping) = crate::watch::title_memory_reading_now() else { return false; };
        exact.ticket.while_valid(|| self.current(exact))
    }

    fn current(&self, exact: &Exact) -> bool {
        exact.native.as_ref().is_none_or(|owner| owner.accessible())
            && crate::watch::private_changes_disjoint(exact.epoch, self.at, self.bytes)
            && crate::texback::native_destination(self.at, self.bytes)
    }

    /// Failure never converts an exact ticket to a legacy pointer. The
    /// caller must not publish a completion/fence after a failed callback.
    fn publish<G>(&self, prepare: impl FnOnce(usize, usize) -> G) -> bool {
        let Some(exact) = &self.exact else {
            self.what.write(self.at as *mut u8, self.bytes);
            return true;
        };
        if !self.preflight() { return false; }
        let value = self.what.value_at(self.at).to_le_bytes();
        let guard = prepare(self.at, self.bytes);
        let landed = {
            let Some(mapping) = crate::watch::title_memory_reading_now() else { return false; };
            exact.ticket.while_valid(|| {
                if !self.current(exact) || !super::write_private_landing(&mapping, self.at, &value[..self.bytes]) {
                    return false;
                }
                unsafe { windows_sys::Win32::System::Threading::WakeByAddressAll(self.at as *const _); }
                true
            })
        };
        drop(guard);
        landed
    }

    pub(super) fn land(&self) {
        if !self.publish(crate::watch::kernel_writing) {
            super::fail(format_args!("deferred value store lost its exact destination or publication proof"));
        }
    }
}

/// For a synchronous exact occurrence, publish all known shader producer
/// and CPU callback destinations before native issue. The submission
/// mutex excludes another issue; old flights have already settled.
pub(super) fn begin_sync(number: u64, runs: &[&super::HostList], declared: &[super::Declared],
    picked: &crate::picked::Ranges) {
    let mut ranges = Vec::new();
    for run in runs { ranges.extend(run.deferred().cpu_landing_ranges()); }
    ranges.extend(declared.iter().flat_map(|(_, ranges)| ranges.iter().copied()));
    ranges.extend(picked.written.iter().map(|(_, at, len)| (*at, at.saturating_add(*len))));
    begin_sync_ranges(number, ranges);
}

fn begin_sync_ranges(number: u64, ranges: Vec<(usize, usize)>) {
    let mut state = super::line();
    if number == 0 || !state.line.is_empty() || state.settling || !state.cpu_landing.is_empty()
        || state.issuing_readbacks.is_some() {
        drop(state);
        super::fail(format_args!("strict synchronous producer started with outstanding CPU landing"));
    }
    super::join_ranges(&mut state.cpu_landing, ranges);
    state.issuing_readbacks = Some((number, state.cpu_landing.clone()));
}

fn finish_sync_if_owned(state: &mut super::Line, number: u64) -> bool {
    if state.settling || !state.line.is_empty()
        || !state.issuing_readbacks.as_ref().is_some_and(|(owner, ranges)| {
            *owner == number && *ranges == state.cpu_landing
        }) { return false; }
    state.cpu_landing.clear();
    state.issuing_readbacks = None;
    true
}

pub(super) fn finish_sync(number: u64) {
    let finished = finish_sync_if_owned(&mut super::line(), number);
    if !finished {
        super::fail(format_args!("strict synchronous producer lost its exact landing reservation"));
    }
}

#[test]
fn cpu_b195_sync_shader_destination_retains_exact_pending_occurrence() {
    let mut bytes = [0u8; 32];
    let at = bytes.as_mut_ptr() as usize;
    // Same actual pre-issue registration used by begin_sync. Include an
    // adjacent explicit callback and a disjoint shader declaration.
    begin_sync_ranges(23, vec![(at, at + 4), (at + 4, at + 8), (at + 16, at + 20)]);
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            let mut state = super::line();
            state.cpu_landing.clear();
            state.issuing_readbacks = None;
        }
    }
    let _clear = Clear;
    let mut output = [0x55; 4];
    assert!(!super::read_wait_observed((at + 16) as *const u8, &mut output));
    assert_eq!(output, [0x55; 4]);
    assert!(!finish_sync_if_owned(&mut super::line(), 24));
    assert!(!super::read_wait_observed((at + 4) as *const u8, &mut output));
    bytes[16..20].fill(7);
    assert!(!super::read_wait_observed((at + 16) as *const u8, &mut output));
    finish_sync(23);
    assert!(super::read_wait_observed((at + 16) as *const u8, &mut output));
    assert_eq!(output, [7; 4]);
    assert!(!finish_sync_if_owned(&mut super::line(), 23));
}

#[test]
fn cpu_b186_store_retains_exact_owner_and_lands_before_completion() {
    use super::{Deferred, Late, LandingReceipt};
    let resource = crate::resource::test_buffer(256);
    let (data, _) = crate::resource::buffer_bytes(resource).unwrap();
    let at = data as usize;
    assert!(DeferredStore::record(at + 254, Written::Value(1), 4, Some(resource), true).is_none());
    assert!(DeferredStore::record(at + 8, Written::Value(1), 2, None, true).is_none());
    let mut deferred = Deferred::default();
    // Exercise both the raw-address pin and explicit query-resource route.
    deferred.writes.push(DeferredStore::record(at + 8, Written::Value(0x1_0000_0002), 4, None, true).unwrap());
    deferred.writes.push(DeferredStore::record(at + 16, Written::Value(77), 8, Some(resource), true).unwrap());
    assert!(deferred.has_cpu_landing());
    assert_eq!(deferred.cpu_landing_ranges().collect::<Vec<_>>(), [(at+8, at+12), (at+16, at+24)]);
    unsafe { data.write_bytes(0x91, 32); }
    let source = crate::inplace::physical_source_read_receipt(at+8, 4).unwrap();
    let disjoint = crate::inplace::physical_source_read_receipt(at+24, 8).unwrap();
    let receipt = Arc::new(LandingReceipt::new(1));
    let mut items: Vec<_> = deferred.writes.iter().cloned().map(Late::Write).collect();
    items.push(Late::Complete(receipt.clone()));
    // Actual synchronous pending-range publication excludes observations
    // until the CPU callback boundary, not merely until native fence.
    begin_sync_ranges(1, deferred.cpu_landing_ranges().collect());
    struct ClearPending;
    impl Drop for ClearPending {
        fn drop(&mut self) {
            let mut state = super::line();
            state.cpu_landing.clear();
            state.issuing_readbacks = None;
        }
    }
    let _clear = ClearPending;
    let mut observed = [0u8; 4];
    assert!(!super::read_wait_observed((at+8) as *const u8, &mut observed));
    assert_eq!(crate::resource::resource_release(resource), 2);
    drop(deferred);
    assert!(!receipt.landed());
    for item in &items {
        match item {
            Late::Write(store) => { assert!(!receipt.landed()); store.land(); }
            Late::Complete(done) => {
                assert!(!super::read_wait_observed((at+8) as *const u8, &mut observed));
                finish_sync(1);
                done.complete();
            }
            _ => unreachable!(),
        }
    }
    assert!(receipt.landed());
    assert!(super::read_wait_observed((at+8) as *const u8, &mut observed));
    assert_eq!(observed, 2u32.to_le_bytes());
    let bytes = unsafe { std::slice::from_raw_parts(data, 32) };
    let mut expected = [0x91; 32];
    expected[8..12].copy_from_slice(&2u32.to_le_bytes());
    expected[16..24].copy_from_slice(&77u64.to_le_bytes());
    assert_eq!(bytes, &expected);
    assert!(!source.current());
    assert!(disjoint.current());
    drop(items);
    assert!(crate::shadow::registered_buffer_extent(resource as usize).is_none());
}

#[test]
fn cpu_b186_store_never_rebinds_retired_address_and_legacy_keeps_compatibility() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    };
    const P: usize = 65536;
    let raw = unsafe { VirtualAlloc(std::ptr::null(), P, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!raw.is_null());
    let at = raw as usize;
    // Unknown raw destinations never become exact by VA alone.
    assert!(DeferredStore::record(at+32, Written::Value(7), 8, None, true).is_none());
    let resource = crate::resource::test_address_buffer(at, P as u64);
    let legacy = DeferredStore::record(at+32, Written::Value(5), 8, None, false).unwrap();
    assert!(!legacy.exact());
    {
        let _change = crate::watch::title_memory_remapping();
        legacy.land();
        assert!(DeferredStore::record(at+32, Written::Value(7), 8, Some(resource), true).is_none());
    }
    assert_eq!(unsafe { raw.cast::<u8>().add(32).cast::<u64>().read_unaligned() }, 5);
    drop(legacy);
    let store = DeferredStore::record(at+32, Written::Value(7), 8, Some(resource), true).unwrap();
    assert!(store.preflight());
    assert_eq!(crate::resource::resource_release(resource), 1);
    assert!(!store.publish(|at, len| {
        let guard = crate::watch::kernel_writing(at, len);
        let mut free = crate::watch::title_memory_preparing_free(raw as usize, P, MEM_DECOMMIT);
        assert_ne!(unsafe { VirtualFree(raw, P, MEM_DECOMMIT) }, 0);
        free.certify_private_free();
        drop(free);
        assert_eq!(unsafe { VirtualAlloc(raw, P, MEM_COMMIT, PAGE_READWRITE) }, raw);
        unsafe { raw.cast::<u8>().write_bytes(0x91, P); }
        guard
    }));
    assert!(store.exact());
    assert!(!store.preflight());
    assert!(unsafe { std::slice::from_raw_parts(raw.cast::<u8>(), P) }.iter().all(|&b| b == 0x91));
    drop(store);
    let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
    assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
    drop(free);
}

#[test]
fn cpu_b190_legacy_value_store_clones_recorded_owner_into_exact_late_item() {
    use super::{Deferred, Late, LandingReceipt};
    for explicit in [true, false] {
        let resource = crate::resource::test_buffer(256);
        let (data, _) = crate::resource::buffer_bytes(resource).unwrap();
        let at = data as usize;
        let mut deferred = Deferred::default();
        let store = DeferredStore::record(at + 8, Written::Value(0x55), 8,
            explicit.then_some(resource), false).unwrap();
        assert!(!store.exact());
        assert!(store._legacy_owner.is_some());
        deferred.writes.push(store);
        let receipt = Arc::new(LandingReceipt::new(1));
        let items = [Late::Write(deferred.writes[0].clone()), Late::Complete(receipt.clone())];
        assert_eq!(crate::resource::resource_release(resource), 1);
        drop(deferred); // title may reset the original recording
        assert!(crate::shadow::registered_buffer_extent(resource as usize).is_some());
        unsafe { data.write_bytes(0x91, 32); }
        for item in &items {
            match item {
                Late::Write(store) => { assert!(!receipt.landed()); store.land(); }
                Late::Complete(done) => done.complete(),
                _ => unreachable!(),
            }
        }
        assert!(receipt.landed());
        assert_eq!(unsafe { data.add(8).cast::<u64>().read_unaligned() }, 0x55);
        drop(items);
        assert!(crate::shadow::registered_buffer_extent(resource as usize).is_none());
    }
    // Abandonment is not execution and must release the pin.
    let resource = crate::resource::test_buffer(256);
    let (data, _) = crate::resource::buffer_bytes(resource).unwrap();
    let at = data as usize;
    assert!(DeferredStore::record(at+254, Written::Value(7), 8, Some(resource), false).is_none());
    let abandoned = DeferredStore::record(at+8, Written::Value(7), 8, Some(resource), false).unwrap();
    unsafe { data.write_bytes(0x91, 32); }
    assert_eq!(crate::resource::resource_release(resource), 1);
    assert_eq!(unsafe { data.add(8).cast::<u64>().read_unaligned() }, 0x9191919191919191);
    drop(abandoned);
    assert!(crate::shadow::registered_buffer_extent(resource as usize).is_none());

    // A raw VA with overlapping owners must not acquire an arbitrary
    // reference or introduce an allocation/mapping side effect.
    let resource = crate::resource::test_buffer(256);
    let (data, _) = crate::resource::buffer_bytes(resource).unwrap();
    let alias = crate::resource::test_address_buffer(data as usize, 128);
    let raw = DeferredStore::record(data as usize + 8, Written::Value(7), 8, None, false).unwrap();
    assert!(raw._legacy_owner.is_none());
    drop(raw);
    assert_eq!(crate::resource::resource_release(alias), 0);
    assert_eq!(crate::resource::resource_release(resource), 0);
}
