//! CPU preparation happens before the corresponding GPU list executes.
//! Track conflicts against native storage used earlier in that recording.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Span {
    start: usize,
    end: usize,
}

impl Span {
    pub(super) fn new(start: usize, len: usize) -> Option<Self> {
        (len != 0).then_some(())?;
        Some(Self { start, end: start.checked_add(len)? })
    }

    pub(super) fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }

    fn contains(self, other: Self) -> bool {
        self.start <= other.start && other.end <= self.end
    }
}

/// A table with GPU-dependent bytes cannot reuse an earlier CPU snapshot.
pub(super) fn dependent_range(
    at: usize, len: usize, writes: impl Iterator<Item = (usize, usize)>,
) -> bool {
    let Some(wanted) = Span::new(at, len) else { return len != 0; };
    writes.into_iter().any(|(start, bytes)| {
        bytes != 0 && Span::new(start, bytes).is_none_or(|written| written.overlaps(wanted))
    })
}

/// A private GPU copy of the exact bytes a native-to-ordinary transfer put
/// into a shadow. Only the first subsequent binding in the immediately
/// following recording call can use it. Later shader execution can change
/// the destination without a CPU-visible write.
#[derive(Clone, Copy)]
pub(super) struct CopyTicket {
    owner: usize,
    span: Span,
    call: u64,
    binding: u64,
    pub(super) step_end: usize,
}

impl CopyTicket {
    pub(super) fn new(owner: usize, at: usize, len: usize, call: u64, binding: u64, step_end: usize) -> Option<Self> {
        if owner == 0 || len > 65536 { return None; }
        Some(Self { owner, span: Span::new(at, len)?, call, binding, step_end })
    }

    /// Return the exact offset into the private producer copy. A later
    /// overlapping title write or an unknown write invalidates its bytes.
    pub(super) fn source_offset(
        self, owner: usize, at: usize, len: usize, call: u64, binding: u64,
        later_writes: impl Iterator<Item = Option<Span>>,
    ) -> Option<u64> {
        let wanted = Span::new(at, len)?;
        if owner != self.owner || !self.span.contains(wanted)
            || self.call.checked_add(1) != Some(call)
            || self.binding.checked_add(1) != Some(binding)
            || later_writes.into_iter().any(|write| write.is_none_or(|span| span.overlaps(wanted)))
        {
            return None;
        }
        u64::try_from(wanted.start - self.span.start).ok()
    }
}

#[derive(Default)]
pub(super) struct EarlierGpu {
    reads: Vec<Span>,
    writes: Vec<Span>,
}

/// Ordinary shadow GPU endpoints of mixed copies retain their exact
/// recording owner. A different mirror cannot consume the same guest
/// bytes, even if the CPU address is identical.
pub(super) fn mixed_access(owner: usize, at: usize, len: usize,
    endpoints: impl Iterator<Item=(usize, usize, usize)>) -> (bool, bool) {
    let Some(wanted) = Span::new(at, len) else { return (false, len != 0); };
    let mut exact = false;
    for (held, start, bytes) in endpoints {
        if bytes == 0 { continue; }
        let Some(range) = Span::new(start, bytes) else { return (exact, true); };
        if range.overlaps(wanted) {
            if held != owner { return (exact, true); }
            exact = true;
        }
    }
    (exact, false)
}

impl EarlierGpu {
    pub(super) fn read(&mut self, span: Span) {
        self.reads.push(span);
    }

    pub(super) fn write(&mut self, span: Span) {
        self.writes.push(span);
    }

    pub(super) fn cpu_read_conflicts(&self, span: Span) -> bool {
        self.writes.iter().any(|r| r.overlaps(span))
    }

    pub(super) fn cpu_write_conflicts(&self, span: Span) -> bool {
        self.cpu_read_conflicts(span) || self.reads.iter().any(|r| r.overlaps(span))
    }

    pub(super) fn unknown_cpu_conflicts(&self) -> bool {
        !self.reads.is_empty() || !self.writes.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn span(start: usize, len: usize) -> Span { Span::new(start, len).unwrap() }

    #[test]
    fn b151_mixed_access_requires_exact_shadow_and_tracks_partial_ranges() {
        let endpoints = [(7, 0x1000, 64), (8, 0x2000, 16)];
        let access = |owner, at, len| mixed_access(owner, at, len, endpoints.into_iter());
        assert_eq!(access(7, 0x1030, 32), (true, false));
        assert_eq!(access(9, 0x1030, 32), (false, true));
        assert_eq!(access(7, 0x1040, 16), (false, false));
        assert_eq!(access(7, 0x1000, 0x1010), (true, true));
        assert_eq!(access(7, usize::MAX, 2), (false, true));
    }

    #[test]
    fn gpu_write_then_copy_fill_plane_or_host_read_is_not_cpu_preparable() {
        let mut order = EarlierGpu::default();
        assert!(!order.cpu_read_conflicts(span(0x1000, 32)));
        order.write(span(0x1000, 32));
        assert!(order.cpu_read_conflicts(span(0x1010, 4)));
        assert!(order.cpu_read_conflicts(span(0xfff, 2)));
        assert!(!order.cpu_read_conflicts(span(0x1020, 4)));
        assert!(!order.cpu_read_conflicts(span(0x0ff0, 16)));
    }

    #[test]
    fn table_cbv_dependency_includes_partial_overlap_but_not_adjacent_slots() {
        let writes = [(0x1000, 32), (0x2000, 16)];
        let dependent = |at, len| dependent_range(at, len, writes.into_iter());
        assert!(dependent(0x1010, 16));
        assert!(dependent(0x1018, 32));
        assert!(dependent(0x0ff8, 16));
        assert!(!dependent(0x1020, 16));
        assert!(!dependent(0x1000, 0));
        assert!(dependent(usize::MAX - 1, 16));
        assert!(dependent_range(0x1000, 16, [(usize::MAX, 2)].into_iter()));
        assert!(!dependent_range(0x1000, 16, [(usize::MAX, 0)].into_iter()));
        assert_eq!(mixed_access(7, 0x1000, 16, [(7, usize::MAX, 2)].into_iter()), (false, true));
    }

    #[test]
    fn table_snapshot_before_and_after_copy_keeps_distinct_bytes() {
        let mut writes = Vec::new();
        let address = 0x1000;
        let mut slots = Vec::new();
        let cpu = [0x11u8; 16];
        assert!(!dependent_range(address, 16, writes.iter().copied()));
        slots.push(cpu);
        writes.push((address, 16));
        assert!(dependent_range(address, 16, writes.iter().copied()));
        let ticket = CopyTicket::new(7, address, 16, 10, 2, 1).unwrap();
        let gpu = [0x22u8; 16];
        assert_eq!(ticket.source_offset(7, address, 16, 11, 3, [].into_iter()), Some(0));
        slots.push(gpu);
        assert_eq!(slots, [cpu, gpu]);
        assert!(dependent_range(address, 16, writes.iter().copied()));
        assert_eq!(ticket.source_offset(7, address, 16, 12, 4, [].into_iter()), None);
    }

    #[test]
    fn cpu_destination_cannot_overwrite_earlier_gpu_input() {
        let mut order = EarlierGpu::default();
        order.read(span(0x2000, 64));
        assert!(!order.cpu_read_conflicts(span(0x2010, 4)));
        assert!(order.cpu_write_conflicts(span(0x2010, 4)));
        assert!(!order.cpu_write_conflicts(span(0x2040, 4)));
        assert!(order.unknown_cpu_conflicts());
    }

    #[test]
    fn completed_recording_resets_the_order_boundary() {
        let mut first = EarlierGpu::default();
        first.write(span(0x3000, 16));
        assert!(first.cpu_read_conflicts(span(0x3004, 4)));
        // Only after the first list's confirmed fence may the next list's
        // preparation see the final native bytes.
        let after_fence = EarlierGpu::default();
        assert!(!after_fence.cpu_read_conflicts(span(0x3004, 4)));
        assert!(!after_fence.unknown_cpu_conflicts());
        assert!(Span::new(usize::MAX - 2, 4).is_none());
        assert!(Span::new(0x3000, 0).is_none());
    }

    #[test]
    fn mixed_copy_constant_snapshot_uses_gpu_bytes_at_exact_subrange() {
        let ticket = CopyTicket::new(7, 0x1000, 32, 10, 2, 3).unwrap();
        // CPU title memory has not received the GPU copy yet. The private
        // intermediate is the exact stream that wrote the ordinary shadow.
        let cpu = [0x11; 32];
        let gpu: Vec<u8> = (0..32).map(|n| n + 0x40).collect();
        let offset = ticket.source_offset(7, 0x1010, 16, 11, 3, [].into_iter()).unwrap() as usize;
        let mut cbv = [0u8; 256];
        cbv[..16].copy_from_slice(&gpu[offset..offset + 16]);
        assert_ne!(&cbv[..16], &cpu[16..]);
        assert_eq!(&cbv[..16], &gpu[16..]);
        assert!(cbv[16..].iter().all(|&byte| byte == 0));
        // Re-execution copies the producer again; no old CPU snapshot is
        // reused and both private resources begin/end in COMMON.
        let next: Vec<u8> = gpu.iter().map(|byte| byte ^ 0x20).collect();
        cbv[..16].copy_from_slice(&next[offset..offset + 16]);
        assert_eq!(&cbv[..16], &next[16..]);
    }

    #[test]
    fn mixed_copy_constant_snapshot_refuses_alias_partial_and_later_writes() {
        let ticket = CopyTicket::new(7, 0x1000, 32, 10, 2, 3).unwrap();
        assert_eq!(ticket.source_offset(7, 0x1008, 8, 11, 3, [Some(span(0x1010, 8))].into_iter()), Some(8));
        assert_eq!(ticket.source_offset(8, 0x1008, 8, 11, 3, [].into_iter()), None);
        assert_eq!(ticket.source_offset(7, 0x1018, 16, 11, 3, [].into_iter()), None);
        assert_eq!(ticket.source_offset(7, 0x1008, 8, 12, 3, [].into_iter()), None);
        assert_eq!(ticket.source_offset(7, 0x1008, 8, 11, 4, [].into_iter()), None);
        assert_eq!(ticket.source_offset(7, 0x1008, 8, 11, 3, [Some(span(0x100f, 2))].into_iter()), None);
        assert_eq!(ticket.source_offset(7, 0x1008, 8, 11, 3, [None].into_iter()), None);
        assert!(CopyTicket::new(7, usize::MAX - 3, 8, 10, 2, 3).is_none());
        assert!(CopyTicket::new(7, 0x1000, 65537, 10, 2, 3).is_none());
    }
}
