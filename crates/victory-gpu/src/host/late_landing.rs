//! CPU landing destinations remain pending until their flight's callbacks return.

use super::{Deferred, HostList, Late, Step, fail, join_ranges, line, touches};
#[cfg(test)]
use super::{Arc, Flight, FlightWriteEpochs, LandingReceipt};

/// A conservative checked envelope of all rows actually copied by
/// read_backs. Padding may cause an extra wait, never a missed dependency.
pub(super) fn cpu_readback_range(at: usize, [row, rows, pitch]: [usize; 3]) -> Option<(usize, usize)> {
    if row == 0 || rows == 0 { return Some((at, at)); }
    let len = (rows - 1).checked_mul(pitch)?.checked_add(row)?;
    Some((at, at.checked_add(len)?))
}

impl Deferred {
    pub(super) fn has_cpu_landing(&self) -> bool {
        !self.backs.is_empty() || !self.writes.is_empty()
    }

    pub(super) fn cpu_landing_ranges(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.backs.iter().map(|&(_, at, shape)| cpu_readback_range(at, shape)
            .unwrap_or_else(|| fail(format_args!("invalid deferred buffer readback extent"))))
            .chain(self.writes.iter().map(|&(at, _, bytes)| (at, at.checked_add(bytes)
                .unwrap_or_else(|| fail(format_args!("invalid deferred CPU write extent"))))))
    }

    /// Unlike shader-write ranges, these bytes become visible only after
    /// the CPU callback. Neither the title-fill heuristic nor a GPU copy
    /// from an earlier shadow can establish the callback's result.
    pub(super) fn cpu_landing_conflicts(&self, pending: &[(usize, usize)]) -> bool {
        if pending.is_empty() { return false; }
        let overlaps = |at: usize, len: usize| len != 0
            && at.checked_add(len).is_none_or(|end| touches(pending, at, end));
        if !self.before_submit.is_empty() || !self.prelude_uploads.is_empty() {
            return true;
        }
        self.copies.iter().any(|step| match step {
            Step::Copy(dst, src, len) => overlaps(*src, *len) || overlaps(*dst, *len),
            Step::Fill(_, src, len, _) | Step::Plane((src, len), _) => overlaps(*src, *len),
            Step::Refresh(_, at, len) | Step::GpuWrite(_, at, len) => overlaps(*at, *len),
            Step::Texture(staging) => { let (at, len) = staging.memory(); overlaps(at, len) }
            Step::Placed(p) => overlaps(p.src, p.len) || overlaps(p.dst, p.len),
            // Some host-only callbacks have dynamic title reads; an empty
            // annotation is not a proof that they read no title memory.
            Step::Host(_, (from, to)) => from >= to || touches(pending, *from, *to),
            Step::Run(_) => true,
        })
    }
}

pub(super) fn pending_cpu_landing_ranges(items: &[Late]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    join_ranges(&mut ranges, items.iter().flat_map(|item| match item {
        Late::Run(flight) => flight.cpu_landing_ranges.iter().copied(),
        _ => [].iter().copied(),
    }));
    ranges
}

pub(super) fn cpu_landing_blocked(runs: &[&HostList]) -> bool {
    // Never hold the line lock while taking a recording's deferred lock.
    let pending = line().cpu_landing.clone();
    !pending.is_empty() && (pending.iter().any(|&(from, to)| crate::descriptor::in_shader_heap(from, to - from))
        || runs.iter().any(|run| run.deferred().cpu_landing_conflicts(&pending)))
}

/// A group containing explicit landing effects must not prepare its next
/// recording before the preceding occurrence's callbacks have completed.
pub(super) fn serial_cpu_landing(runs: impl ExactSizeIterator<Item = bool>) -> bool {
    runs.len() > 1 && runs.into_iter().any(|has_landing| has_landing)
}

#[test]
fn cpu_b183_landing_dependencies_cover_callbacks_and_relay_suffix() {
    use crate::queue::Written;
    let mut producer = Deferred::default();
    let mut memory = [0u8; 128];
    let base = memory.as_mut_ptr() as usize;
    producer.writes.push((base + 8, Written::Value(7), 8));
    producer.writes.push((base + 16, Written::Value(9), 4));
    assert!(producer.has_cpu_landing());
    let mut pending = Vec::new();
    join_ranges(&mut pending, producer.cpu_landing_ranges());
    assert_eq!(pending, [(base + 8, base + 20)]);
    let mut consumer = Deferred::default();
    consumer.copies.push(Step::Fill(base + 64, base + 19, 1, None));
    assert!(consumer.cpu_landing_conflicts(&pending));
    consumer.copies.clear();
    consumer.copies.push(Step::Fill(base + 64, base + 20, 4, None));
    assert!(!consumer.cpu_landing_conflicts(&pending));
    consumer.copies.push(Step::Copy(base + 9, base + 64, 4));
    assert!(consumer.cpu_landing_conflicts(&pending));
    consumer.copies.clear();
    consumer.copies.push(Step::Host(Box::new(|| {}), (base + 4, base + 8)));
    assert!(!consumer.cpu_landing_conflicts(&pending));
    consumer.copies.push(Step::Host(Box::new(|| {}), (0, 0)));
    assert!(consumer.cpu_landing_conflicts(&pending));
    assert!(!consumer.cpu_landing_conflicts(&[]));
    assert!(!serial_cpu_landing([true].into_iter()));
    assert!(!serial_cpu_landing([false, false].into_iter()));
    assert!(serial_cpu_landing([false, true].into_iter()));
    // The flight's actual callback destinations survive detachment. A
    // later appended flight remains pending when the drained prefix lands.
    let flight = |number, cpu_landing_ranges| Late::Run(Flight {
        number, fence: number, lists: Vec::new(), order: Vec::new(),
        card: None, back: Vec::new(), write_epochs: FlightWriteEpochs::default(),
        own: None, texture_back_ranges: Vec::new(), cpu_landing_ranges,
        private_reads: None,
    });
    let readback = cpu_readback_range(base + 40, [4, 3, 8]).unwrap();
    assert_eq!(readback, (base + 40, base + 60));
    assert_eq!(cpu_readback_range(base, [4, 0, 8]), Some((base, base)));
    assert_eq!(cpu_readback_range(usize::MAX - 3, [4, 1, 8]), None);
    assert_eq!(cpu_readback_range(base, [4, usize::MAX, 8]), None);
    let mut items = vec![flight(1, pending.clone()),
        Late::Write(base + 8, Written::Value(7), 8),
        Late::Complete(Arc::new(LandingReceipt::new(1))),
        flight(2, vec![readback])];
    assert_eq!(pending_cpu_landing_ranges(&items), [pending[0], readback]);
    let drained: Vec<_> = items.drain(..3).collect();
    assert_eq!(pending_cpu_landing_ranges(&drained), pending);
    // Same pending range check used by CPU preparation during in-hand
    // landing; publication is deferred until the callbacks return.
    consumer.copies.clear();
    consumer.copies.push(Step::Fill(base + 64, base + 8, 8, None));
    assert!(consumer.cpu_landing_conflicts(&pending));
    for item in drained {
        if let Late::Write(at, what, bytes) = item {
            what.write(at as *mut u8, bytes);
        }
    }
    assert_eq!(u64::from_le_bytes(memory[8..16].try_into().unwrap()), 7);
    let remaining = pending_cpu_landing_ranges(&items);
    assert_eq!(remaining, [readback]);
    assert!(!consumer.cpu_landing_conflicts(&remaining));
    consumer.copies.push(Step::Fill(base + 64, base + 56, 4, None));
    assert!(consumer.cpu_landing_conflicts(&remaining));
}
