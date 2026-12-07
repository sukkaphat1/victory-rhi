//! Exact deferred section and original ring source ownership.
use super::{Deferred, Step, fail};

impl Deferred {
    pub(super) fn section_access(&self) -> bool {
        !self.ring_fills.is_empty() || crate::port::ordering_used() && self.copies.iter().any(|step| match step {
            Step::Refresh(shadow, ..) | Step::GpuWrite(shadow, ..) => shadow.ordered_section(),
            _ => false,
        })
    }

    pub(super) fn original_ring_access(&self)->bool {
        !self.ring_fills.is_empty() || self.copies.iter().any(|step|match step {
            Step::Refresh(shadow,..)|Step::GpuWrite(shadow,..)=>shadow.ring_occurrence().is_some(),
            _=>false,
        })
    }

    /// Validate the current guest-to-physical identity of every retained
    /// section read/write under the title mapping read guard. Merely
    /// retaining the resource cannot validate a remapped raw address.
    pub(super) fn section_mappings_current(&self) -> bool {
        self.ring_fills.values().all(|source|source.current()) && self.copies.iter().all(|step| match step {
            Step::Refresh(shadow, at, len) | Step::GpuWrite(shadow, at, len)
                if shadow.ordered_section() && *len != 0 =>
                    shadow.section_bytes(*at, *len).is_some_and(|expected|
                        crate::port::canonical_view_matches(*at, *len, expected, &shadow.buffer,
                            shadow.ring_occurrence())),
            _ => true,
        })
    }

    pub(super) fn hold_ring_fill(&mut self, at:usize,len:usize) {
        if len==0 || !crate::port::ring_fill_tracking() {return;}
        let source=crate::port::RingFillSource::record(at,len)
            .unwrap_or_else(||fail(format_args!("unproved raw ring fill source {at:#x}+{len:#x}")));
        if self.ring_fills.get(&(at,len)).is_some_and(|old|*old!=source) {
            fail(format_args!("raw ring fill source changed within a recording {at:#x}+{len:#x}"));
        }
        self.ring_fills.insert((at,len),source);
    }

}
