//! Conservative address-span exclusion for private texture sources.
//! Independent of the ordinary format-compatible alias-copy registry.
//! No driver calls, resource locks, callbacks, or owner destruction while
//! the index is held. The final native issue takes it nonblocking.
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

const MAX_SPANS: usize = 65_536;
type Span = (u64, u64);

struct Record {
    span: Option<Span>,
    escaped: bool,
    native: usize,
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
            // Never omit an owner and subsequently report a clean span.
            self.sealed = true;
            return None;
        }
        let id = self.advance()?;
        self.records.insert(id, Record { span, escaped: false, native: 0 });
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
        if self.records.get(&id).is_some_and(|r| !r.escaped) {
            self.records.remove(&id);
            let _ = self.advance();
        }
    }

    fn native_changed(&mut self, id: u64, add: bool) {
        let changed = self.records.get_mut(&id).and_then(|record| {
            let next = if add { record.native.checked_add(1) } else { record.native.checked_sub(1) }?;
            record.native = next;
            Some(())
        });
        if changed.is_some() { let _ = self.advance(); }
        else { self.sealed = true; }
    }

    fn clear_epoch(&self, id: u64, native: Option<usize>) -> Option<u64> {
        if self.sealed { return None; }
        let own = self.records.get(&id)?;
        let (start, end) = own.span?;
        if own.escaped || native.is_some_and(|n| n != own.native) { return None; }
        // No fixed lookback: an earlier allocation can contain the whole
        // source. Unknown extents cannot prove disjointness.
        if self.records.iter().any(|(&other, record)| other != id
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
        INDEX.lock().unwrap_or_else(|e| e.into_inner()).native_changed(owner.id, true);
        NativeSpan { owner }
    }
}

/// Each distinct native texture contributes one occurrence, independent
/// of its Arc reference count. Unretired replaced generations therefore
/// cannot masquerade as the only sparse/ordinary pair.
pub(super) struct NativeSpan { owner: Arc<SpanOwner> }

impl NativeSpan {
    pub(super) fn belongs_to(&self, owner: &Arc<SpanOwner>) -> bool {
        Arc::ptr_eq(&self.owner, owner)
    }

    pub(super) fn escaped(&self) {
        INDEX.lock().unwrap_or_else(|e| e.into_inner()).escape(self.owner.id);
    }
}

impl Drop for NativeSpan {
    fn drop(&mut self) {
        INDEX.lock().unwrap_or_else(|e| e.into_inner()).native_changed(self.owner.id, false);
    }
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
