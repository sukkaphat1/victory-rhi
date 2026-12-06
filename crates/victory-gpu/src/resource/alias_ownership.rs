//! Conservative address-span exclusion for private texture sources.
//! Independent of the ordinary format-compatible alias-copy registry.
//! No driver calls, resource locks, callbacks, or owner destruction while
//! the index is held. The final native issue takes it nonblocking.
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::sync::atomic::{AtomicU32, Ordering};
use std::ffi::c_void;
use windows::core::{GUID, HRESULT, IUnknown, Interface};
use windows::Win32::Graphics::Direct3D12::ID3D12Object;

const MAX_SPANS: usize = 65_536;
const MAX_NATIVE_GENERATIONS: usize = 64;
type Span = (u64, u64);

struct Record {
    span: Option<Span>,
    escaped: bool,
    owner_live: bool,
    // The driver may retain an IUnknown after the Rust native wrapper
    // dies. Weak tokens retire only after the actual last native reference.
    native: Vec<Weak<()>>,
}

impl Record {
    fn native_count(&self) -> usize {
        self.native.iter().filter(|life| life.strong_count() != 0).count()
    }

    fn live(&self) -> bool {
        self.owner_live || self.escaped || self.native_count() != 0
    }
}

#[derive(Default)]
struct Index {
    records: BTreeMap<u64, Record>,
    epoch: u64,
    sealed: bool,
}

impl Index {
    const fn new() -> Self {
        Self { records: BTreeMap::new(), epoch: 0, sealed: false }
    }

    fn advance(&mut self) -> Option<u64> {
        if self.sealed { return None; }
        match self.epoch.checked_add(1) {
            Some(epoch) => { self.epoch = epoch; Some(epoch) }
            None => { self.sealed = true; None }
        }
    }

    fn insert(&mut self, span: Option<Span>) -> Option<u64> {
        if self.records.len() >= MAX_SPANS {
            // Expired COM-only records cannot create a new conflict.
            self.records.retain(|_, record| record.live());
        }
        if self.records.len() >= MAX_SPANS {
            // Never omit an owner and subsequently report a clean span.
            self.sealed = true;
            return None;
        }
        let id = self.advance()?;
        self.records.insert(id, Record { span, escaped: false, owner_live: true, native: Vec::new() });
        Some(id)
    }

    fn escape(&mut self, id: u64) {
        let changed = if let Some(record) = self.records.get_mut(&id) {
            !std::mem::replace(&mut record.escaped, true)
        } else {
            self.sealed = true;
            false
        };
        if changed { let _ = self.advance(); }
    }

    fn remove(&mut self, id: u64) {
        // A raw native borrow has no tracked retirement proof. Keep only
        // metadata, not the allocation or COM object. No address reuse
        // or remap alone certifies that the original borrower is gone.
        let Some(record) = self.records.get_mut(&id) else { return; };
        record.owner_live = false;
        if !record.live() { self.records.remove(&id); }
        let _ = self.advance();
    }

    fn add_native(&mut self, id: u64, life: Weak<()>) {
        let Some(record) = self.records.get_mut(&id) else { self.sealed = true; return; };
        record.native.retain(|life| life.strong_count() != 0);
        if life.strong_count() == 0 || record.native.len() >= MAX_NATIVE_GENERATIONS
            || record.native.try_reserve(1).is_err() {
            self.sealed = true;
            return;
        }
        record.native.push(life);
        let _ = self.advance();
    }

    fn clear_epoch(&self, id: u64, native: Option<usize>) -> Option<u64> {
        if self.sealed { return None; }
        let own = self.records.get(&id)?;
        let (start, end) = own.span?;
        if !own.owner_live || own.escaped || native.is_some_and(|n| n != own.native_count()) { return None; }
        // No fixed lookback: an earlier allocation can contain the whole
        // source. Unknown extents cannot prove disjointness.
        if self.records.iter().any(|(&other, record)| other != id && record.live()
            && record.span.is_none_or(|(lo, hi)| lo < end && start < hi)) {
            return None;
        }
        Some(self.epoch)
    }

    fn current(&self, epoch: u64) -> bool {
        !self.sealed && self.epoch == epoch
    }
}

static INDEX: Mutex<Index> = Mutex::new(Index::new());

/// Shared by a guest wrapper and every corresponding native texture
/// generation, including twins. A retired list retains its original
/// span even when the ordinary alias table drops or replaces the wrapper.
pub(crate) struct SpanOwner { id: u64 }

impl SpanOwner {
    pub(super) fn clear_epoch(&self, native: Option<usize>) -> Option<u64> {
        INDEX.try_lock().ok()?.clear_epoch(self.id, native)
    }

    pub(super) fn native(owner: Arc<Self>) -> NativeSpan {
        let life = Arc::new(());
        INDEX.lock().unwrap_or_else(|e| e.into_inner()).add_native(owner.id, Arc::downgrade(&life));
        NativeSpan { life, owner }
    }
}

/// Each distinct native texture contributes one occurrence, independent
/// of its Arc reference count. Unretired replaced generations therefore
/// cannot masquerade as the only sparse/ordinary pair.
pub(super) struct NativeSpan {
    // Drop the local native token before the guest owner.
    life: Arc<()>,
    owner: Arc<SpanOwner>,
}

impl NativeSpan {
    pub(super) fn belongs_to(&self, owner: &Arc<SpanOwner>) -> bool {
        Arc::ptr_eq(&self.owner, owner)
    }

    pub(super) fn escaped(&self) {
        INDEX.lock().unwrap_or_else(|e| e.into_inner()).escape(self.owner.id);
    }

    pub(super) fn attach(&self, object: &ID3D12Object) -> bool {
        const KEY: GUID = GUID::from_u128(0x74142d94_4260_4ff2_95af_6039caeccb18);
        retain_notice(self.life.clone(), |notice|
            unsafe { object.SetPrivateDataInterface(&KEY, notice) }.is_ok())
    }
}

// Unlike a SpanOwner, the notice owns only a unit Arc. A driver callback
// can drop it while native issue holds INDEX; no callback takes the lock.
// Expiration can only remove a conflict. All additions still take INDEX
// and advance the epoch before the native object is published.
#[repr(C)]
struct NativeNotice {
    methods: &'static [*const (); 3],
    refs: AtomicU32,
    _life: Arc<()>,
}
struct Methods([*const (); 3]);
unsafe impl Sync for Methods {}
static METHODS: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    unsafe {
        if out.is_null() { return HRESULT(0x8000_4003u32 as i32); }
        *out = std::ptr::null_mut();
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        HRESULT(0x8000_4002u32 as i32)
    }
}
unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    unsafe { (*this.cast::<NativeNotice>()).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}
unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    unsafe {
        let left = (*this.cast::<NativeNotice>()).refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 { drop(Box::from_raw(this.cast::<NativeNotice>())); }
        left
    }
}
fn retain_notice(life: Arc<()>, attach: impl FnOnce(&IUnknown) -> bool) -> bool {
    let raw = Box::into_raw(Box::new(NativeNotice { methods: &METHODS.0,
        refs: AtomicU32::new(1), _life: life }));
    // SAFETY: one owned reference to our actual IUnknown implementation.
    let notice = unsafe { IUnknown::from_raw(raw.cast()) };
    attach(&notice)
}

impl Drop for SpanOwner {
    fn drop(&mut self) {
        INDEX.lock().unwrap_or_else(|e| e.into_inner()).remove(self.id);
    }
}

pub(crate) fn enabled() -> bool {
    // Do not add allocations or a new registry hot path to ordinary mode.
    cfg!(test) || crate::descriptor::host::reserved_view_admission()
}

pub(crate) fn track(start: u64, len: Option<u64>) -> Option<Arc<SpanOwner>> {
    if !enabled() { return None; }
    let span = len.and_then(|len| start.checked_add(len))
        .filter(|&end| start != 0 && end > start).map(|end| (start, end));
    let id = INDEX.lock().unwrap_or_else(|e| e.into_inner()).insert(span)?;
    Some(Arc::new(SpanOwner { id }))
}

/// Direct private placement can expose all aligned heap bytes, not just
/// the logical Shadow slice. Retain the whole extent through both native
/// objects. Refuse before publication if the driver cannot attach it.
pub(crate) fn retain_private_placement(start: u64, len: u64,
    buffer: &ID3D12Object, heap: &ID3D12Object) -> bool {
    if !enabled() { return true; }
    let Some(owner) = track(start, Some(len)) else { return false; };
    let span = SpanOwner::native(owner);
    span.attach(buffer) && span.attach(heap)
}

/// A native title buffer's existing mapping notice already proves actual
/// physical retirement, including descriptor-only COM references and a
/// failed unmap. Reuse that lifetime instead of pinning another resource.
pub(super) fn track_mapping(start: u64, len: u64, lifetime: Weak<()>) -> bool {
    if !enabled() { return true; }
    let Some(owner) = track(start, Some(len)) else { return false; };
    let mut index = INDEX.lock().unwrap_or_else(|e| e.into_inner());
    index.add_native(owner.id, lifetime);
    let admitted = !index.sealed;
    drop(index);
    drop(owner);
    admitted
}

pub(crate) struct IssueLease(#[allow(dead_code)] MutexGuard<'static, Index>);

pub(crate) fn issue_at_epoch(epoch: u64) -> Option<IssueLease> {
    let index = INDEX.try_lock().ok()?;
    index.current(epoch).then_some(IssueLease(index))
}

#[test]
fn cpu_b174_alias_index_rejects_unknown_duplicate_and_containing_spans() {
    let mut index = Index::new();
    let source = index.insert(Some((0x2000, 0x4000))).unwrap();
    let adjacent = index.insert(Some((0x4000, 0x5000))).unwrap();
    let before = index.clear_epoch(source, Some(0)).unwrap();
    for span in [Some((0x1000, 0x5000)), Some((0x2000, 0x4000)),
        Some((0x1fff, 0x2001)), Some((0x3fff, 0x4001)), None] {
        let id = index.insert(span).unwrap();
        assert!(index.clear_epoch(source, None).is_none());
        index.remove(id);
        assert!(index.clear_epoch(source, None).is_some());
        assert!(!index.current(before));
    }
    index.remove(adjacent);
    let raw = index.insert(Some((0x3000, 0x3001))).unwrap();
    index.escape(raw);
    index.remove(raw);
    assert!(index.clear_epoch(source, None).is_none());
    assert!(index.records.contains_key(&raw));
    index.epoch = u64::MAX;
    assert!(index.insert(Some((0x8000, 0x9000))).is_none());
    assert!(index.clear_epoch(source, None).is_none());
}

#[test]
fn cpu_b174_alias_span_retained_through_native_owner_and_issue() {
    use std::sync::mpsc;
    // A CPU-only isolated span; no native resource/device initialization.
    let source = track(0x1234_0000_0000, Some(0x1000)).unwrap();
    let writer = track(0x1234_0000_0080, Some(0x80)).unwrap();
    let native = SpanOwner::native(writer.clone());
    assert!(source.clear_epoch(None).is_none());
    drop(writer);
    assert!(source.clear_epoch(None).is_none());
    drop(native);
    let epoch = source.clear_epoch(Some(0)).expect("last native owner retired");
    let lease = issue_at_epoch(epoch).expect("exact alias epoch");
    let (ready, started) = mpsc::channel();
    let (done, completed) = mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            ready.send(()).unwrap();
            let new = track(0x1234_0000_0200, Some(0x80)).unwrap();
            done.send(new).unwrap();
        });
        started.recv().unwrap();
        assert!(completed.try_recv().is_err());
        drop(lease);
        let new = completed.recv().unwrap();
        assert!(source.clear_epoch(None).is_none());
        drop(new);
    });
    assert!(issue_at_epoch(epoch).is_none());
    let prior = source.clear_epoch(Some(0)).unwrap();
    let sparse = SpanOwner::native(source.clone());
    let ordinary = SpanOwner::native(source.clone());
    assert!(source.clear_epoch(Some(2)).is_some());
    let replaced = SpanOwner::native(source.clone());
    assert!(source.clear_epoch(Some(2)).is_none());
    drop(replaced);
    assert!(source.clear_epoch(Some(2)).is_some());
    assert!(issue_at_epoch(prior).is_none());
    drop(ordinary);
    assert!(source.clear_epoch(Some(1)).is_some());
    drop(sparse);
    assert!(source.clear_epoch(Some(0)).is_some());
}

#[test]
fn cpu_b175_alias_native_notice_outlives_wrapper_and_never_locks_issue() {
    let source = track(0x1235_0000_0000, Some(0x1000)).unwrap();
    let writer = track(0x1235_0000_0080, Some(0x80)).unwrap();
    let native = SpanOwner::native(writer.clone());
    let mut com = None;
    assert!(retain_notice(native.life.clone(), |notice| {
        com = Some(notice.clone());
        true
    }));
    drop(writer);
    drop(native);
    assert!(source.clear_epoch(None).is_none(), "descriptor-only native ref");
    drop(com.take());
    assert!(source.clear_epoch(Some(0)).is_some());
    let current = SpanOwner::native(source.clone());
    let replaced = SpanOwner::native(source.clone());
    assert!(retain_notice(replaced.life.clone(), |notice| {
        com = Some(notice.clone());
        true
    }));
    drop(replaced);
    assert!(source.clear_epoch(Some(1)).is_none());
    let epoch = source.clear_epoch(Some(2)).unwrap();
    let lease = issue_at_epoch(epoch).unwrap();
    // Actual IUnknown Release under the issue lock must not deadlock.
    drop(com.take());
    drop(lease);
    assert!(source.clear_epoch(Some(1)).is_some());
    drop(current);
    let mapped = Arc::new(());
    assert!(track_mapping(0x1235_0000_0000, 0x1000, Arc::downgrade(&mapped)));
    assert!(source.clear_epoch(None).is_none());
    drop(mapped);
    assert!(source.clear_epoch(Some(0)).is_some());
}
