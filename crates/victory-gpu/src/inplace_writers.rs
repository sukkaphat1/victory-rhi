//! Physical producers that write through HLE-owned views rather than a
//! title VA. This is a capture exclusion, not a general CPU/GPU write barrier.
use super::{registered_generation, section_cpu_conflict_matching, SectionBytes, SectionIdentity, VIEWS, Views};
use std::sync::Mutex;

const MAX_ACTIVE: usize = 4096;
const HISTORY: usize = 1024;

#[derive(Clone, Copy)]
struct Mutation {
    epoch: u64,
    span: Option<SectionBytes>,
}

struct WriterIndex {
    active: Vec<(u64, SectionBytes)>,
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

    fn record(&mut self, span: Option<SectionBytes>) {
        let Some(epoch) = self.epoch.checked_add(1) else {
            self.sealed = true;
            return;
        };
        self.epoch = epoch;
        self.history[(epoch % HISTORY as u64) as usize] = Mutation { epoch, span };
    }

    fn begin(&mut self, spans: Option<&[SectionBytes]>) -> Option<Registration> {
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

    fn clear(&self, v: &Views, at: usize, len: usize) -> bool {
        !self.sealed && self.unknown == 0
            && !section_cpu_conflict_matching(&v.views, at, len,
                |view| self.active.iter().any(|&(_, span)| span.overlaps(view)))
    }

    fn unchanged(&self, v: &Views, at: usize, len: usize, epoch: u64) -> bool {
        if self.sealed || self.unknown != 0 { return false; }
        let Some(count) = self.epoch.checked_sub(epoch) else { return false; };
        if count > HISTORY as u64 { return false; }
        for delta in 1..=count {
            let expected = epoch + delta;
            let mutation = self.history[(expected % HISTORY as u64) as usize];
            if mutation.epoch != expected { return false; }
            let Some(span) = mutation.span else { return false; };
            if section_cpu_conflict_matching(&v.views, at, len, |view| span.overlaps(view)) {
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
                Some(span) => spans.push(span),
                None => { complete = false; break; }
            }
        }
    }
    // Lock order: VIEWS -> WRITERS. Drop takes WRITERS only.
    let registration = match WRITERS.lock() {
        Ok(mut index) => index.begin(complete.then_some(spans.as_slice())),
        Err(poison) => { poison.into_inner().sealed = true; None }
    };
    PhysicalSectionWrite(registration)
}

pub(crate) struct PhysicalSourceReadReceipt {
    tracked: Option<(usize, usize, u64, u64, u64)>,
}

impl PhysicalSourceReadReceipt {
    pub(crate) fn current(&self) -> bool {
        let Some((at, len, revision, epoch, mapping)) = self.tracked else { return true; };
        let Ok(v) = VIEWS.try_read() else { return false; };
        let Ok(index) = WRITERS.try_lock() else { return false; };
        v.view_revision == revision && crate::watch::changes() == mapping
            && index.unchanged(&v, at, len, epoch)
    }
}

/// Call inside the mapping read lease. Neither registry is held across
/// capture/materialization. A transient writer also invalidates the read.
pub(crate) fn physical_source_read_receipt(at: usize, len: usize) -> Option<PhysicalSourceReadReceipt> {
    if !enabled() { return Some(PhysicalSourceReadReceipt { tracked: None }); }
    if at == 0 || len == 0 || at.checked_add(len).is_none() { return None; }
    let mapping = crate::watch::changes();
    if mapping % 2 != 0 { return None; }
    let v = VIEWS.try_read().ok()?;
    let index = WRITERS.try_lock().ok()?;
    if v.view_revision == u64::MAX || !index.clear(&v, at, len)
        || crate::watch::changes() != mapping { return None; }
    Some(PhysicalSourceReadReceipt {
        tracked: Some((at, len, v.view_revision, index.epoch, mapping)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_b180_physical_writer_capacity_and_history_fail_closed() {
        let mut index = WriterIndex::new();
        let span = SectionBytes::new(0x1800f2, 0, 16).unwrap();
        let registration = index.begin(Some(&vec![span; MAX_ACTIVE])).unwrap();
        let overflow = index.begin(Some(&[span])).unwrap();
        assert!(matches!(overflow, Registration::Unknown));
        assert_eq!(index.active.len(), MAX_ACTIVE);
        assert_eq!(index.unknown, 1);
        index.end(overflow);
        index.end(registration);
        assert!(index.active.is_empty());
        assert_eq!(index.unknown, 0);
        let v = VIEWS.read().unwrap();
        let epoch = index.epoch;
        assert!(index.clear(&v, 0x180100000, 16));
        for _ in 0..=HISTORY {
            let write = index.begin(Some(&[span])).unwrap();
            index.end(write);
        }
        assert!(!index.unchanged(&v, 0x180100000, 16, epoch));
        assert!(index.unchanged(&v, 0x180100000, 16, index.epoch));
        index.epoch = u64::MAX;
        assert!(index.begin(Some(&[span])).is_none());
        assert!(index.sealed);
        assert!(!index.clear(&v, 0x180100000, 16));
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
