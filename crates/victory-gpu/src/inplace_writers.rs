//! Physical producers that write through HLE-owned views rather than a
//! title VA. This is a capture exclusion, not a general CPU/GPU write barrier.
use super::{capture_section_spans, registered_generation, SectionBytes, SectionIdentity, VIEWS};
use std::sync::Mutex;

const MAX_ACTIVE: usize = 4096;
const HISTORY: usize = 1024;

#[derive(Clone, Copy)]
struct Mutation {
    epoch: u64,
    span: Option<WriteSpan>,
}

#[derive(Clone, Copy)]
enum WriteSpan {
    Physical(SectionBytes),
    // A virtual write may outlive a change of backing. In that case
    // its original physical extent no longer proves disjointness.
    Virtual { at: usize, end: usize, mapping: u64, revision: u64 },
}

struct CaptureGeometry {
    at: usize,
    end: usize,
    mapping: u64,
    revision: u64,
    spans: Vec<SectionBytes>,
}

impl WriteSpan {
    fn conflicts(self, source: &CaptureGeometry) -> bool {
        match self {
            Self::Physical(span) => source.spans.iter().any(|other| other.overlaps(span)),
            Self::Virtual { at, end, mapping, revision } =>
                mapping != source.mapping || revision != source.revision
                    || at < source.end && source.at < end,
        }
    }
}

struct WriterIndex {
    active: Vec<(u64, WriteSpan)>,
    unknown: usize,
    epoch: u64,
    sealed: bool,
    history: [Mutation; HISTORY],
}

#[derive(Clone, Copy)]
enum Registration {
    Known(u64),
    Unknown,
}

impl WriterIndex {
    const fn new() -> Self {
        Self {
            active: Vec::new(),
            unknown: 0,
            epoch: 0,
            sealed: false,
            history: [Mutation { epoch: 0, span: None }; HISTORY],
        }
    }

    fn record(&mut self, span: Option<WriteSpan>) {
        let Some(epoch) = self.epoch.checked_add(1) else {
            self.sealed = true;
            return;
        };
        self.epoch = epoch;
        self.history[(epoch % HISTORY as u64) as usize] = Mutation { epoch, span };
    }

    fn begin(&mut self, spans: Option<&[WriteSpan]>) -> Option<Registration> {
        if self.sealed { return None; }
        if let Some(spans) = spans {
            if spans.is_empty() { return None; }
            if self.active.len().checked_add(spans.len()).is_some_and(|n| n <= MAX_ACTIVE)
                && self.active.try_reserve(spans.len()).is_ok()
            {
                if self.epoch.checked_add(spans.len() as u64).is_none() {
                    self.sealed = true;
                    return None;
                }
                let id = self.epoch + 1;
                for &span in spans {
                    self.record(Some(span));
                    self.active.push((id, span));
                }
                return Some(Registration::Known(id));
            }
        }
        let Some(next) = self.unknown.checked_add(1) else {
            self.sealed = true;
            return None;
        };
        self.unknown = next;
        self.record(None);
        Some(Registration::Unknown)
    }

    fn end(&mut self, registration: Registration) {
        match registration {
            Registration::Known(id) => self.active.retain(|(owner, _)| *owner != id),
            Registration::Unknown => {
                if let Some(next) = self.unknown.checked_sub(1) {
                    self.unknown = next;
                } else {
                    self.sealed = true;
                }
            }
        }
    }

    fn clear(&self, source: &CaptureGeometry) -> bool {
        !self.sealed && self.unknown == 0
            && !self.active.iter().any(|&(_, span)| span.conflicts(source))
    }

    fn unchanged(&self, source: &CaptureGeometry, epoch: u64) -> bool {
        if self.sealed || self.unknown != 0 { return false; }
        let Some(count) = self.epoch.checked_sub(epoch) else { return false; };
        if count > HISTORY as u64 { return false; }
        for delta in 1..=count {
            let expected = epoch + delta;
            let mutation = self.history[(expected % HISTORY as u64) as usize];
            if mutation.epoch != expected { return false; }
            let Some(span) = mutation.span else { return false; };
            if span.conflicts(source) {
                return false;
            }
        }
        true
    }
}

static WRITERS: Mutex<WriterIndex> = Mutex::new(WriterIndex::new());

fn enabled() -> bool {
    cfg!(test) || crate::tiles::sparse_policy_enabled()
}

/// The HLE protection import participates only in the same policy as
/// source receipts. This is not admission for sparse resources.
pub fn source_protection_tracking() -> bool { enabled() }

/// Owns an HLE physical producer registration. The caller must retain it
/// across all writes, including partial writes and their notifications.
/// It owns metadata only; no locks or native mappings remain held.
pub struct PhysicalSectionWrite(Option<Registration>);

impl PhysicalSectionWrite {
    pub fn active(&self) -> bool { self.0.is_some() }
}

impl Drop for PhysicalSectionWrite {
    fn drop(&mut self) {
        if let Some(registration) = self.0.take() {
            match WRITERS.lock() {
                Ok(mut index) => index.end(registration),
                Err(poison) => {
                    let mut index = poison.into_inner();
                    index.sealed = true;
                    index.end(registration);
                }
            }
        }
    }
}

/// The runtime has resolved live physical allocations, not merely page IDs.
/// Invalid identities, ranges, or capacity pressure become unknown writers.
pub fn begin_physical_section_write(ranges: impl IntoIterator<Item = (usize, u64, u64)>)
    -> PhysicalSectionWrite {
    if !enabled() { return PhysicalSectionWrite(None); }
    // Never call a caller-provided iterator while either registry is locked.
    let mut raw = Vec::new();
    let mut complete = true;
    for range in ranges {
        if raw.len() == MAX_ACTIVE || raw.try_reserve(1).is_err() {
            complete = false;
            break;
        }
        raw.push(range);
    }
    let v = match VIEWS.read() {
        Ok(v) => v,
        Err(_) => {
            if let Ok(mut index) = WRITERS.lock() { index.sealed = true; }
            return PhysicalSectionWrite(None);
        }
    };
    let mut spans = Vec::new();
    complete &= spans.try_reserve(raw.len()).is_ok();
    if complete {
        for (handle, offset, len) in raw {
            let span = registered_generation(&v, handle)
                .and_then(|generation| SectionBytes::with_identity(SectionIdentity { handle, generation }, offset, len))
                .filter(|span| v.sections.iter().any(|s| s.0 == handle && span.end <= s.1));
            match span {
                Some(span) => spans.push(WriteSpan::Physical(span)),
                None => { complete = false; break; }
            }
        }
    }
    // Lock order: VIEWS -> WRITERS. Drop takes WRITERS only.
    register(complete.then_some(spans.as_slice()))
}

fn register(spans: Option<&[WriteSpan]>) -> PhysicalSectionWrite {
    let registration = match WRITERS.lock() {
        Ok(mut index) => index.begin(spans),
        Err(poison) => { poison.into_inner().sealed = true; None }
    };
    PhysicalSectionWrite(registration)
}

/// For the renderer's own writes through a title VA (including kernel
/// I/O and readback). Capture the actual physical aliases before writing.
/// A change of mapping while the writer lives invalidates disjointness.
pub(crate) fn begin_virtual_write(at: usize, len: usize) -> PhysicalSectionWrite {
    if !enabled() || len == 0 { return PhysicalSectionWrite(None); }
    let Some(end) = at.checked_add(len).filter(|_| at != 0) else { return register(None); };
    let mapping = crate::watch::changes();
    let Ok(v) = VIEWS.try_read() else { return register(None); };
    if mapping % 2 != 0 || v.view_revision == u64::MAX { return register(None); }
    let Some(physical) = capture_section_spans(&v, at, len) else { return register(None); };
    let mut spans = Vec::new();
    if spans.try_reserve(physical.len() + 1).is_err() { return register(None); }
    spans.push(WriteSpan::Virtual { at, end, mapping, revision: v.view_revision });
    spans.extend(physical.into_iter().map(WriteSpan::Physical));
    if crate::watch::changes() != mapping { return register(None); }
    register(Some(&spans))
}

/// Protection changes cover every touched native page, including the
/// bytes before/after an unaligned requested range. Register before
/// forwarding the protection call, not after its writable state exists.
pub fn begin_source_protection_change(at: usize, len: usize) -> PhysicalSectionWrite {
    if !enabled() || len == 0 { return PhysicalSectionWrite(None); }
    // All supported native hosts are x86-64 Windows/Wine with 4 KiB
    // protection granularity, including within the console's 64 KiB pages.
    const PAGE: usize = 4096;
    let start = at & !(PAGE - 1);
    let Some(end) = at.checked_add(len).and_then(|end| end.checked_next_multiple_of(PAGE)) else {
        return register(None);
    };
    if start == 0 || end <= start { return register(None); }
    begin_virtual_write(start, end - start)
}

/// Native in/out argument slots may be concurrently changed by their
/// caller. Do not assume a probed address is the actual kernel range.
pub fn begin_unknown_source_protection_change() -> PhysicalSectionWrite {
    begin_unknown_write()
}

/// A retained hidden view without a stable mapping lease cannot be
/// identified from a later virtual lookup. Exclude captures instead.
pub(crate) fn begin_unknown_write() -> PhysicalSectionWrite {
    if enabled() { register(None) } else { PhysicalSectionWrite(None) }
}

pub(crate) struct PhysicalSourceReadReceipt {
    tracked: Option<(CaptureGeometry, u64)>,
    native: Option<u64>,
}

impl PhysicalSourceReadReceipt {
    pub(crate) fn section_backed(&self) -> bool {
        self.tracked.as_ref().is_some_and(|(source, _)| !source.spans.is_empty())
            && self.native.is_some()
    }

    pub(crate) fn current(&self) -> bool {
        let Some((source, epoch)) = &self.tracked else { return true; };
        let Ok(v) = VIEWS.try_read() else { return false; };
        let Ok(index) = WRITERS.try_lock() else { return false; };
        v.view_revision == source.revision && crate::watch::changes() == source.mapping
            && index.unchanged(source, *epoch)
            && self.native.is_none_or(|epoch|
                crate::port::physical_capture_current(&source.spans, epoch))
    }
}

/// Call inside the mapping read lease. Neither registry is held across
/// capture/materialization. A transient writer also invalidates the read.
pub(crate) fn physical_source_read_receipt(at: usize, len: usize) -> Option<PhysicalSourceReadReceipt> {
    if !enabled() { return Some(PhysicalSourceReadReceipt { tracked: None, native: None }); }
    let end = at.checked_add(len).filter(|&end| at != 0 && end > at)?;
    let mapping = crate::watch::changes();
    if mapping % 2 != 0 { return None; }
    let v = VIEWS.try_read().ok()?;
    let source = CaptureGeometry { at, end, mapping, revision: v.view_revision,
        spans: capture_section_spans(&v, at, len)? };
    let index = WRITERS.try_lock().ok()?;
    if v.view_revision == u64::MAX || !index.clear(&source)
        || crate::watch::changes() != mapping { return None; }
    let native = if source.spans.is_empty() { None } else {
        Some(crate::port::physical_capture_epoch(&source.spans)?)
    };
    Some(PhysicalSourceReadReceipt {
        tracked: Some((source, index.epoch)),
        native,
    })
}

/// Retain the producer index and, for physical sources, the import leaf
/// through actual native issue. Never take REGIONS or a view writer
/// while holding them. Drop the import leaf before the producer.
pub(crate) struct PrivateProducerIssue {
    _import: Option<crate::port::PhysicalCaptureIssue>,
    _writers: std::sync::MutexGuard<'static, WriterIndex>,
}

pub(crate) fn private_producer_issue<'a>(
    receipts: impl IntoIterator<Item = &'a PhysicalSourceReadReceipt>,
    _mapping: &crate::watch::Reading,
) -> Option<PrivateProducerIssue> {
    let v = VIEWS.try_read().ok()?;
    let index = WRITERS.try_lock().ok()?;
    let mapping = crate::watch::changes();
    let mut any = false;
    let mut import = None;
    for receipt in receipts {
        let (source, epoch) = receipt.tracked.as_ref()?;
        if source.revision != v.view_revision || source.mapping != mapping
            || !index.unchanged(source, *epoch) { return None; }
        if source.spans.is_empty() {
            if receipt.native.is_some() { return None; }
        } else {
            let native = receipt.native?;
            if import.is_none() { import = Some(crate::port::physical_capture_issue()?); }
            if !import.as_ref()?.current(&source.spans, native) { return None; }
        }
        any = true;
    }
    // The mapping lease protects the actual backing. Do not
    // retain the general view registry across native driver calls.
    drop(v);
    (any && mapping % 2 == 0).then_some(PrivateProducerIssue { _import: import, _writers: index })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_b181_private_producer_issue_retains_all_exact_capture_receipts() {
        let a = 0x181400000usize;
        let b = 0x181500000usize;
        let first = physical_source_read_receipt(a, 64).unwrap();
        let second = physical_source_read_receipt(b, 64).unwrap();
        let unrelated = begin_virtual_write(b+64, 16);
        let mapping = crate::watch::title_memory_reading_now().unwrap();
        let issue = private_producer_issue([&first, &second], &mapping).unwrap();
        assert!(WRITERS.try_lock().is_err());
        assert!(private_producer_issue([&first], &mapping).is_none());
        drop(issue);
        drop(mapping);
        drop(unrelated);
        let transient = begin_virtual_write(b+16, 16);
        drop(transient);
        let mapping = crate::watch::title_memory_reading_now().unwrap();
        assert!(private_producer_issue([&first], &mapping).is_some());
        assert!(private_producer_issue([&first, &second], &mapping).is_none());
        assert!(private_producer_issue(std::iter::empty(), &mapping).is_none());
    }

    #[test]
    fn cpu_b181_virtual_producer_receipts_cover_private_and_physical_destinations() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RESERVE, MEM_COMMIT, MEM_RELEASE, PAGE_READWRITE};
        let raw = unsafe { VirtualAlloc(std::ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!raw.is_null());
        let at = raw as usize;
        // The real kernel-write guard spans the actual write, not just
        // the notification that opens a guarded page.
        let write = crate::watch::kernel_writing(at+32, 16);
        assert!(crate::watch::PrivateSourceRead::new(at, 64).is_none());
        assert!(crate::watch::PrivateSourceRead::new(at+4096, 64).is_some());
        unsafe { raw.cast::<u8>().add(32).write_bytes(0x72, 16); }
        drop(write);
        let source = crate::watch::PrivateSourceRead::new(at, 64).unwrap();
        let mut out = [0; 16];
        assert!(source.read(at+32, &mut out));
        assert_eq!(out, [0x72; 16]);
        assert!(source.current());
        drop(source);
        let old = physical_source_read_receipt(at, 64).unwrap();
        crate::host::copy_mapped(raw.cast(), [0x93u8; 16].as_ptr(), 16, true);
        assert!(!old.current(), "completed renderer write invalidates capture");
        let fresh = physical_source_read_receipt(at, 64).unwrap();
        let disjoint = begin_virtual_write(at+4096, 64);
        assert!(fresh.current());
        // A virtual producer can continue at the new VA backing after
        // remapping; its old physical classification is then insufficient.
        { let _change = crate::watch::title_memory_remapping(); }
        assert!(physical_source_read_receipt(at, 64).is_none());
        drop(disjoint);
        assert!(physical_source_read_receipt(at, 64).is_some());
        assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);

        let handle = 0x1810f3;
        let a = 0x181200000usize;
        let b = 0x181300000usize;
        super::super::title_memory_section(handle, 0x10000, true);
        super::super::title_memory_view(a, 0x10000, handle, 0);
        super::super::title_memory_view(b, 0x10000, handle, 0);
        let before = physical_source_read_receipt(b+32, 16).unwrap();
        let write = begin_virtual_write(a+32, 16);
        assert!(physical_source_read_receipt(b+32, 16).is_none());
        assert!(physical_source_read_receipt(b+48, 16).is_some());
        drop(write);
        assert!(!before.current());
        let current = physical_source_read_receipt(b+32, 16).unwrap();
        let unknown = begin_unknown_write();
        assert!(physical_source_read_receipt(b+32, 16).is_none());
        drop(unknown);
        assert!(!current.current());
        super::super::views_gone(a, 0x10000);
        super::super::views_gone(b, 0x10000);
        super::super::title_memory_section_gone(handle);
    }

    #[test]
    fn cpu_b180_physical_writer_capacity_and_history_fail_closed() {
        let mut index = WriterIndex::new();
        let span = WriteSpan::Physical(SectionBytes::new(0x1800f2, 0, 16).unwrap());
        let registration = index.begin(Some(&vec![span; MAX_ACTIVE])).unwrap();
        let overflow = index.begin(Some(&[span])).unwrap();
        assert!(matches!(overflow, Registration::Unknown));
        assert_eq!(index.active.len(), MAX_ACTIVE);
        assert_eq!(index.unknown, 1);
        index.end(overflow);
        index.end(registration);
        assert!(index.active.is_empty());
        assert_eq!(index.unknown, 0);
        let source = CaptureGeometry { at: 0x180100000, end: 0x180100010,
            mapping: 0, revision: 0, spans: Vec::new() };
        let epoch = index.epoch;
        assert!(index.clear(&source));
        for _ in 0..=HISTORY {
            let write = index.begin(Some(&[span])).unwrap();
            index.end(write);
        }
        assert!(!index.unchanged(&source, epoch));
        assert!(index.unchanged(&source, index.epoch));
        index.epoch = u64::MAX;
        assert!(index.begin(Some(&[span])).is_none());
        assert!(index.sealed);
        assert!(!index.clear(&source));
    }

    #[test]
    fn cpu_b180_physical_writer_alias_and_transient_receipts() {
        let handle = 0x1800f1;
        let a = 0x180010000usize;
        let b = 0x180030000usize;
        super::super::title_memory_section(handle, 0x20000, true);
        super::super::title_memory_view(a, 0x10000, handle, 0);
        super::super::title_memory_view(b, 0x10000, handle, 0);
        let old = physical_source_read_receipt(b + 16, 32).unwrap();
        let unrelated = begin_physical_section_write([(handle, 0x10000, 32)]);
        assert!(unrelated.active());
        assert!(old.current());
        let writer = begin_physical_section_write([(handle, 32, 16)]);
        assert!(writer.active());
        assert!(physical_source_read_receipt(a + 16, 32).is_none());
        assert!(physical_source_read_receipt(b + 16, 32).is_none());
        assert!(physical_source_read_receipt(b + 48, 32).is_some());
        drop(writer);
        assert!(!old.current());
        let clean = physical_source_read_receipt(a + 16, 32).unwrap();
        let unknown = begin_physical_section_write([(0, 0, 0)]);
        assert!(unknown.active());
        assert!(physical_source_read_receipt(a + 16, 32).is_none());
        drop(unknown);
        assert!(!clean.current());
        let clean = physical_source_read_receipt(a + 16, 32).unwrap();
        super::super::views_gone(b, 0x10000);
        assert!(!clean.current());
        drop(unrelated);
        super::super::views_gone(a, 0x10000);
        super::super::title_memory_section_gone(handle);
    }
}
