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
const MUTATION_HISTORY: usize = 1024;
type Span = (u64, u64);

/// A positive exclusion receipt for one exact owner. The epoch names
/// the mutation history position, not a requirement that unrelated
/// allocations stay completely still.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpanReceipt {
    id: u64,
    epoch: u64,
    views: Option<crate::inplace::SourceViewStamp>,
}

#[derive(Clone, Copy)]
struct Mutation { epoch: u64, span: Option<Span> }

fn overlaps(span: Span, other: Option<Span>) -> bool {
    other.is_none_or(|(lo, hi)| lo < span.1 && span.0 < hi)
}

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

struct Index {
    records: BTreeMap<u64, Record>,
    epoch: u64,
    sealed: bool,
    history: [Mutation; MUTATION_HISTORY],
}

impl Index {
    const fn new() -> Self {
        Self { records: BTreeMap::new(), epoch: 0, sealed: false,
            history: [Mutation { epoch: 0, span: None }; MUTATION_HISTORY] }
    }

    fn advance(&mut self, span: Option<Span>) -> Option<u64> {
        if self.sealed { return None; }
        match self.epoch.checked_add(1) {
            Some(epoch) => {
                self.history[(epoch % MUTATION_HISTORY as u64) as usize] = Mutation { epoch, span };
                self.epoch = epoch;
                Some(epoch)
            }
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
        let id = self.advance(span)?;
        self.records.insert(id, Record { span, escaped: false, owner_live: true, native: Vec::new() });
        Some(id)
    }

    fn escape(&mut self, id: u64) {
        let changed = if let Some(record) = self.records.get_mut(&id) {
            (!std::mem::replace(&mut record.escaped, true)).then_some(record.span)
        } else {
            self.sealed = true;
            None
        };
        if let Some(span) = changed { let _ = self.advance(span); }
    }

    fn remove(&mut self, id: u64) {
        // A raw native borrow has no tracked retirement proof. Keep only
        // metadata, not the allocation or COM object. No address reuse
        // or remap alone certifies that the original borrower is gone.
        let Some(record) = self.records.get_mut(&id) else { return; };
        record.owner_live = false;
        let span = record.span;
        if !record.live() { self.records.remove(&id); }
        let _ = self.advance(span);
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
        let span = record.span;
        let _ = self.advance(span);
    }

    #[cfg(test)]
    fn clear_receipt(&self, id: u64, native: Option<usize>) -> Option<SpanReceipt> {
        self.clear_projected(id, native, None)
    }

    fn clear_projected(&self, id: u64, native: Option<usize>,
        aliases: Option<&crate::inplace::SourceAliases>) -> Option<SpanReceipt> {
        if self.sealed { return None; }
        let own = self.records.get(&id)?;
        let (start, end) = own.span?;
        if !own.owner_live || own.escaped || native.is_some_and(|n| n != own.native_count()) { return None; }
        // No fixed lookback: an earlier allocation can contain the whole
        // source. Unknown extents cannot prove disjointness.
        if self.records.iter().any(|(&other, record)| other != id && record.live()
            && projected_overlap((start, end), aliases, record.span)) {
            return None;
        }
        Some(SpanReceipt { id, epoch: self.epoch, views: aliases.map(|aliases| aliases.stamp) })
    }

    #[cfg(test)]
    fn current(&self, receipt: SpanReceipt) -> bool {
        self.current_projected(receipt, None)
    }

    fn current_projected(&self, receipt: SpanReceipt,
        aliases: Option<&crate::inplace::SourceAliases>) -> bool {
        if self.sealed { return false; }
        if receipt.views != aliases.map(|aliases| aliases.stamp) { return false; }
        let Some(own) = self.records.get(&receipt.id) else { return false; };
        let Some(span) = own.span else { return false; };
        if !own.owner_live || own.escaped { return false; }
        let Some(delta) = self.epoch.checked_sub(receipt.epoch) else { return false; };
        // Every mutation must be present. A conflict that appeared and
        // vanished after capture is still a conflict. A missing history
        // entry never establishes disjointness.
        if delta > MUTATION_HISTORY as u64 { return false; }
        for step in 1..=delta {
            let epoch = receipt.epoch + step;
            let mutation = self.history[(epoch % MUTATION_HISTORY as u64) as usize];
            if mutation.epoch != epoch || projected_overlap(span, aliases, mutation.span) { return false; }
        }
        true
    }

    fn projection(&self, id: u64) -> Option<crate::inplace::SourceAliases> {
        let (start, end) = self.records.get(&id)?.span?;
        crate::inplace::source_aliases(std::iter::once(
            usize::try_from(start).ok()?..usize::try_from(end).ok()?))
    }

    fn current_live(&self, receipt: SpanReceipt) -> bool {
        self.projection(receipt.id).is_some_and(|aliases|
            self.current_projected(receipt, Some(&aliases)) && aliases.stamp.current())
    }
}

fn projected_overlap(span: Span, aliases: Option<&crate::inplace::SourceAliases>, other: Option<Span>) -> bool {
    overlaps(span, other) || aliases.is_some_and(|aliases| aliases.ranges.iter()
        .any(|range| overlaps((range.start as u64, range.end as u64), other)))
}

static INDEX: Mutex<Index> = Mutex::new(Index::new());

/// Shared by a guest wrapper and every corresponding native texture
/// generation, including twins. A retired list retains its original
/// span even when the ordinary alias table drops or replaces the wrapper.
pub(crate) struct SpanOwner { id: u64 }

impl SpanOwner {
    pub(super) fn clear_receipt(&self, native: Option<usize>) -> Option<SpanReceipt> {
        let index = INDEX.try_lock().ok()?;
        let aliases = index.projection(self.id)?;
        let receipt = index.clear_projected(self.id, native, Some(&aliases))?;
        aliases.stamp.current().then_some(receipt)
    }

    pub(super) fn current(&self, receipt: SpanReceipt) -> bool {
        self.id == receipt.id && INDEX.try_lock().ok().is_some_and(|index| index.current_live(receipt))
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

pub(crate) fn issue_for_receipts(receipts: impl IntoIterator<Item = SpanReceipt>) -> Option<IssueLease> {
    let index = INDEX.try_lock().ok()?;
    let mut receipts = receipts.into_iter();
    if !index.current_live(receipts.next()?) || !receipts.all(|receipt| index.current_live(receipt)) {
        return None;
    }
    Some(IssueLease(index))
}

#[test]
fn cpu_b184_resource_receipts_project_physical_aliases_and_transient_owners() {
    use crate::inplace::{title_memory_section, title_memory_section_gone, title_memory_view, views_gone};
    const P: usize = 65536;
    let (a, b, handle) = (0x1841_0000_0000usize, 0x1842_0000_0000usize, 0x1841usize);
    title_memory_section(handle, (2*P) as u64, true);
    title_memory_view(a, 2*P, handle, 0);
    title_memory_view(b, P, handle, 0);
    let source = track((a+16) as u64, Some(64)).unwrap();
    let adjacent = track((b+80) as u64, Some(16)).unwrap();
    let old = source.clear_receipt(Some(0)).unwrap();
    let conflicting = track((b+32) as u64, Some(16)).unwrap();
    let native = SpanOwner::native(conflicting.clone());
    assert!(source.clear_receipt(None).is_none());
    drop(conflicting);
    assert!(source.clear_receipt(None).is_none());
    drop(native);
    assert!(!source.current(old));
    assert!(issue_for_receipts([old]).is_none());
    let fresh = source.clear_receipt(Some(0)).unwrap();
    assert!(issue_for_receipts([fresh]).is_some());
    // Changing the physical projection invalidates prior receipts,
    // even when no resource owner was added or removed.
    views_gone(b, P);
    title_memory_view(b, P, handle, P as u64);
    assert!(!source.current(fresh));
    let disjoint = track((b+32) as u64, Some(16)).unwrap();
    assert!(source.clear_receipt(Some(0)).is_some());
    drop(disjoint);
    drop(adjacent);
    drop(source);
    views_gone(a, 2*P);
    views_gone(b, P);
    title_memory_section_gone(handle);
}

#[test]
fn cpu_b174_alias_index_rejects_unknown_duplicate_and_containing_spans() {
    let mut index = Index::new();
    let source = index.insert(Some((0x2000, 0x4000))).unwrap();
    let adjacent = index.insert(Some((0x4000, 0x5000))).unwrap();
    let before = index.clear_receipt(source, Some(0)).unwrap();
    for span in [Some((0x1000, 0x5000)), Some((0x2000, 0x4000)),
        Some((0x1fff, 0x2001)), Some((0x3fff, 0x4001)), None] {
        let id = index.insert(span).unwrap();
        assert!(index.clear_receipt(source, None).is_none());
        index.remove(id);
        assert!(index.clear_receipt(source, None).is_some());
        assert!(!index.current(before));
    }
    index.remove(adjacent);
    let raw = index.insert(Some((0x3000, 0x3001))).unwrap();
    index.escape(raw);
    index.remove(raw);
    assert!(index.clear_receipt(source, None).is_none());
    assert!(index.records.contains_key(&raw));
    index.epoch = u64::MAX;
    assert!(index.insert(Some((0x8000, 0x9000))).is_none());
    assert!(index.clear_receipt(source, None).is_none());
}

#[test]
fn cpu_b174_alias_span_retained_through_native_owner_and_issue() {
    use std::sync::mpsc;
    // A CPU-only isolated span; no native resource/device initialization.
    let source = track(0x1234_0000_0000, Some(0x1000)).unwrap();
    let writer = track(0x1234_0000_0080, Some(0x80)).unwrap();
    let native = SpanOwner::native(writer.clone());
    assert!(source.clear_receipt(None).is_none());
    drop(writer);
    assert!(source.clear_receipt(None).is_none());
    drop(native);
    let epoch = source.clear_receipt(Some(0)).expect("last native owner retired");
    let lease = issue_for_receipts([epoch]).expect("exact alias epoch");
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
        assert!(source.clear_receipt(None).is_none());
        drop(new);
    });
    assert!(issue_for_receipts([epoch]).is_none());
    let prior = source.clear_receipt(Some(0)).unwrap();
    let sparse = SpanOwner::native(source.clone());
    let ordinary = SpanOwner::native(source.clone());
    assert!(source.clear_receipt(Some(2)).is_some());
    let replaced = SpanOwner::native(source.clone());
    assert!(source.clear_receipt(Some(2)).is_none());
    drop(replaced);
    assert!(source.clear_receipt(Some(2)).is_some());
    assert!(issue_for_receipts([prior]).is_none());
    drop(ordinary);
    assert!(source.clear_receipt(Some(1)).is_some());
    drop(sparse);
    assert!(source.clear_receipt(Some(0)).is_some());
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
    assert!(source.clear_receipt(None).is_none(), "descriptor-only native ref");
    drop(com.take());
    assert!(source.clear_receipt(Some(0)).is_some());
    let current = SpanOwner::native(source.clone());
    let replaced = SpanOwner::native(source.clone());
    assert!(retain_notice(replaced.life.clone(), |notice| {
        com = Some(notice.clone());
        true
    }));
    drop(replaced);
    assert!(source.clear_receipt(Some(1)).is_none());
    let epoch = source.clear_receipt(Some(2)).unwrap();
    let lease = issue_for_receipts([epoch]).unwrap();
    // Actual IUnknown Release under the issue lock must not deadlock.
    drop(com.take());
    drop(lease);
    assert!(source.clear_receipt(Some(1)).is_some());
    drop(current);
    let mapped = Arc::new(());
    assert!(track_mapping(0x1235_0000_0000, 0x1000, Arc::downgrade(&mapped)));
    assert!(source.clear_receipt(None).is_none());
    drop(mapped);
    assert!(source.clear_receipt(Some(0)).is_some());
}

#[test]
fn cpu_b177_range_receipts_refuse_transient_conflicts_and_overwritten_history() {
    let mut index = Index::new();
    let source = index.insert(Some((0x2000, 0x4000))).unwrap();
    let receipt = index.clear_receipt(source, Some(0)).unwrap();
    let adjacent = index.insert(Some((0x4000, 0x5000))).unwrap();
    let adjacent_receipt = index.clear_receipt(adjacent, Some(0)).unwrap();
    assert!(index.current(receipt));
    let transient = index.insert(Some((0x3000, 0x4000))).unwrap();
    index.remove(transient);
    assert!(!index.current(receipt));
    assert!(index.current(adjacent_receipt));
    let receipt = index.clear_receipt(source, Some(0)).unwrap();
    let native = Arc::new(());
    index.add_native(source, Arc::downgrade(&native));
    drop(native);
    assert!(!index.current(receipt));
    let receipt = index.clear_receipt(source, Some(0)).unwrap();
    let unknown = index.insert(None).unwrap();
    index.remove(unknown);
    assert!(!index.current(receipt));
    assert!(!index.current(adjacent_receipt));
    let receipt = index.clear_receipt(source, Some(0)).unwrap();
    for _ in 0..MUTATION_HISTORY / 2 {
        let other = index.insert(Some((0x8000, 0x9000))).unwrap();
        index.remove(other);
    }
    assert!(index.current(receipt));
    index.insert(Some((0xa000, 0xb000))).unwrap();
    assert!(!index.current(receipt));
    assert!(index.clear_receipt(source, Some(0)).is_some());
}

#[test]
fn cpu_b177_issue_admits_distinct_disjoint_receipts_but_refuses_wrong_owner() {
    let a = track(0x1236_0000_0000, Some(0x1000)).unwrap();
    let first = a.clear_receipt(Some(0)).unwrap();
    let b = track(0x1236_0000_1000, Some(0x1000)).unwrap();
    let second = b.clear_receipt(Some(0)).unwrap();
    assert_ne!(first.epoch, second.epoch);
    assert!(a.current(first));
    assert!(!b.current(first));
    assert!(issue_for_receipts([first, second]).is_some());
    let writer = track(0x1236_0000_0080, Some(0x80)).unwrap();
    drop(writer);
    assert!(!a.current(first));
    assert!(b.current(second));
    assert!(issue_for_receipts([first, second]).is_none());
    assert!(issue_for_receipts([a.clear_receipt(Some(0)).unwrap(), second]).is_some());
}
