//! CPU landing destinations remain pending until their flight's callbacks return.

use super::{Deferred, HostList, Late, Line, Step, LINE, fail, join_ranges, line, touches, wait_write_pending};
use crate::inplace::SectionBytes;
use crate::watch::Reading;
#[cfg(test)]
use super::{Arc, Flight, FlightWriteEpochs, LandingReceipt};

/// A conservative checked envelope of all rows actually copied by
/// read_backs. Padding may cause an extra wait, never a missed dependency.
pub(super) fn cpu_readback_range(at: usize, [row, rows, pitch]: [usize; 3]) -> Option<(usize, usize)> {
    if row == 0 || rows == 0 { return Some((at, at)); }
    let len = (rows - 1).checked_mul(pitch)?.checked_add(row)?;
    Some((at, at.checked_add(len)?))
}

/// Resolve the *current* generation-qualified intersections of pending
/// callback destinations, not a guessed alias by address or numeric handle.
/// The snapshot is used only for dependency refusal under a mapping lease;
/// it is not an ownership token for a future remap or a GPU source receipt.
struct PhysicalLanding<'a> {
    spans: Vec<SectionBytes>,
    mapping: &'a Reading,
}

impl<'a> PhysicalLanding<'a> {
    fn capture(pending: &[(usize, usize)], mapping: &'a Reading) -> Option<Self> {
        // The soft-view provider may know backing absent from this registry.
        if crate::watch::soft().is_some() { return None; }
        let mut spans = Vec::new();
        for &(from, to) in pending {
            let len = to.checked_sub(from)?;
            if len == 0 { continue; }
            let physical = crate::inplace::capture_section_spans_now(from, len, mapping)?;
            // Bound scratch for fragmented or unusually long landing lines.
            if spans.len().checked_add(physical.len())? > 4096 { return None; }
            spans.try_reserve(physical.len()).ok()?;
            spans.extend(physical);
        }
        Some(Self { spans, mapping })
    }

    fn conflicts(&self, at: usize, len: usize) -> bool {
        if len == 0 { return false; }
        if at.checked_add(len).is_none() { return true; }
        if self.spans.is_empty() { return false; }
        crate::inplace::capture_section_spans_now(at, len, self.mapping).is_none_or(|consumer| {
            consumer.iter().any(|&span| self.spans.iter().any(|&producer| producer.overlaps(span)))
        })
    }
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
    #[cfg(test)]
    fn cpu_landing_conflicts(&self, pending: &[(usize, usize)]) -> bool {
        self.cpu_landing_conflicts_by(pending, |_, _| false)
    }

    fn cpu_landing_conflicts_by(&self, pending: &[(usize, usize)], physical: impl Fn(usize, usize) -> bool) -> bool {
        if pending.is_empty() { return false; }
        let overlaps = |at: usize, len: usize| len != 0
            && (at.checked_add(len).is_none_or(|end| touches(pending, at, end))
                || physical(at, len));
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
            Step::Host(_, (from, to)) => from >= to || overlaps(*from, to - from),
            Step::Run(_) => true,
        })
    }

    fn pending_cpu_landing_conflicts(&self, pending: &[(usize, usize)]) -> bool {
        if pending.is_empty() { return false; }
        // No LINE lock or materialization callback under the mapping lease.
        // Take it only after the caller has the recording lock.
        let Some(mapping) = crate::watch::title_memory_reading_now() else { return true; };
        let Some(physical) = PhysicalLanding::capture(pending, &mapping) else { return true; };
        self.cpu_landing_conflicts_by(pending, |at, len| physical.conflicts(at, len))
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
        || runs.iter().any(|run| run.deferred().pending_cpu_landing_conflicts(&pending)))
}

fn virtual_wait_pending(state: &Line, from: usize, to: usize) -> bool {
    let writes = state.in_hand.iter().map(|&(at, _, n)| (at, n))
        .chain(state.line.iter().filter_map(|item| match item {
            Late::Write(at, _, n) => Some((*at, *n)),
            _ => None,
        }));
    touches(&state.cpu_landing, from, to) || wait_write_pending(from, to, &state.written, writes)
}

/// Actual strict wait observation. A virtual-only disjoint check can read
/// stale bytes through an alias of a pending callback. Check its current
/// physical identity and retain the mapping lease through the kernel read.
pub(super) fn read_wait_observed(src: *const u8, dst: &mut [u8]) -> bool {
    let from = src as usize;
    let Some(to) = from.checked_add(dst.len()) else { return false; };
    let Ok(state) = LINE.try_lock() else { return false; };
    if virtual_wait_pending(&state, from, to) { return false; }
    if state.cpu_landing.is_empty() { return super::read_into(src, dst); }
    let pending = state.cpu_landing.clone();
    drop(state);
    let Some(mapping) = crate::watch::title_memory_reading_now() else { return false; };
    let Some(physical) = PhysicalLanding::capture(&pending, &mapping) else { return false; };
    if physical.conflicts(from, dst.len()) { return false; }
    // A concurrent append must not slip between the snapshot and the read.
    // Neither the view registry nor the line lock was held while acquiring
    // the mapping lease. This final read must not materialize a soft view.
    let Ok(state) = LINE.try_lock() else { return false; };
    if state.cpu_landing != pending || virtual_wait_pending(&state, from, to) { return false; }
    super::read_private_landing(&mapping, from, dst)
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

#[test]
fn cpu_b184_pending_callback_alias_blocks_actual_wait_and_preparation() {
    use crate::inplace::{title_memory_section, title_memory_section_gone, title_memory_view, views_gone};
    use crate::queue::Written;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        PAGE_READWRITE, UnmapViewOfFile};
    const N: usize = 65536;
    // Real CPU-only aliases of one physical section; no D3D12 object.
    let section = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(),
        PAGE_READWRITE, 0, N as u32, std::ptr::null()) };
    assert!(!section.is_null());
    let a = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, N) };
    let b = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, N) };
    assert!(!a.Value.is_null() && !b.Value.is_null());
    let (at, alias) = (a.Value as usize, b.Value as usize);
    assert_ne!(at, alias);
    title_memory_section(section as usize, N as u64, true);
    title_memory_view(at, N, section as usize, 0);
    title_memory_view(alias, N, section as usize, 0);
    let mut producer = Deferred::default();
    producer.writes.push((at + 16, Written::Value(77), 8));
    let pending: Vec<_> = producer.cpu_landing_ranges().collect();
    let mut consumer = Deferred::default();
    consumer.copies.push(Step::Fill(0, alias + 20, 4, None));
    assert!(consumer.pending_cpu_landing_conflicts(&pending));
    consumer.copies.clear();
    consumer.copies.push(Step::Host(Box::new(|| {}), (alias + 24, alias + 32)));
    assert!(!consumer.pending_cpu_landing_conflicts(&pending));
    consumer.copies.push(Step::Copy(alias + 16, alias + 64, 8));
    assert!(consumer.pending_cpu_landing_conflicts(&pending));

    // The exact wait consumer sees the retained in-hand flight even when
    // its queue item has been taken out of LINE by the relay.
    struct ClearPending;
    impl Drop for ClearPending {
        fn drop(&mut self) { line().cpu_landing.clear(); }
    }
    let _clear = ClearPending;
    {
        let mut state = line();
        assert!(state.line.is_empty() && state.cpu_landing.is_empty());
        state.cpu_landing = pending.clone();
    }
    let mut out = [0xCD; 8];
    assert!(!super::read_wait_observed((alias + 16) as *const u8, &mut out));
    assert_eq!(out, [0xCD; 8]);
    assert!(super::read_wait_observed((alias + 24) as *const u8, &mut out));
    assert_eq!(out, [0; 8]);
    // Removing only the metadata does not remove the real native alias.
    // The unregistered MEM_MAPPED region must not be mistaken for an
    // independent private consumer (even at a disjoint offset).
    views_gone(alias, N);
    assert!(!super::read_wait_observed((alias + 24) as *const u8, &mut out));
    assert!(consumer.pending_cpu_landing_conflicts(&pending));
    title_memory_view(alias, N, section as usize, 0);
    // An ambiguous registration is not a disjointness proof.
    title_memory_section(section as usize, N as u64, true);
    assert!(!super::read_wait_observed((alias + 24) as *const u8, &mut out));
    assert!(consumer.pending_cpu_landing_conflicts(&pending));
    Written::Value(77).write((at + 16) as *mut u8, 8);
    line().cpu_landing.clear();
    assert!(super::read_wait_observed((alias + 16) as *const u8, &mut out));
    assert_eq!(u64::from_le_bytes(out), 77);
    views_gone(at, N);
    views_gone(alias, N);
    title_memory_section_gone(section as usize);
    assert_ne!(unsafe { UnmapViewOfFile(a) }, 0);
    assert_ne!(unsafe { UnmapViewOfFile(b) }, 0);
    assert_ne!(unsafe { CloseHandle(section) }, 0);
}
