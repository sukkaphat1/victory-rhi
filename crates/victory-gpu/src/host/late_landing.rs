//! CPU landing destinations remain pending until their flight's callbacks return.

use super::{Deferred, HostList, Late, Line, Step, LINE, join_ranges, line, touches, wait_write_pending};
use crate::inplace::SectionBytes;
use crate::watch::Reading;
use super::{CardRange, Declared, Flight, COPY_BACK};
use std::sync::atomic::Ordering;
#[cfg(test)]
use super::{Arc, FlightWriteEpochs, LandingReceipt};

/// A conservative checked envelope of all rows actually copied by
/// read_backs. Padding may cause an extra wait, never a missed dependency.
#[cfg(test)]
fn cpu_readback_range(at: usize, [row, rows, pitch]: [usize; 3]) -> Option<(usize, usize)> {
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
        !self.backs.is_empty() || !self.texture_backs.is_empty() || !self.writes.is_empty()
    }

    pub(super) fn cpu_landing_ranges(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.backs.iter().map(crate::texback::BufferBack::range)
            .chain(self.texture_backs.iter().map(crate::texback::Back::range))
            .chain(self.writes.iter().map(super::DeferredStore::range))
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
            Step::Run(_) | Step::CommittedCopy(..) => true,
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

pub(super) fn pending_with_issue(items: &[Late], issuing: Option<&(u64, Vec<(usize, usize)>)>) -> Vec<(usize, usize)> {
    let mut pending = pending_cpu_landing_ranges(items);
    if let Some((_, ranges)) = issuing { join_ranges(&mut pending, ranges.iter().copied()); }
    pending
}

pub(super) fn begin_readback_issue(number: u64, runs: &[&HostList]) {
    let mut ranges = Vec::new();
    for run in runs { join_ranges(&mut ranges, run.deferred().cpu_landing_ranges()); }
    if !register_readback_issue(&mut line(), number, ranges) {
        super::fail(format_args!("strict late readback lost its pre-issue reservation"));
    }
}

fn register_readback_issue(state: &mut Line, number: u64, ranges: Vec<(usize, usize)>) -> bool {
    if number == 0 || ranges.is_empty() || state.issuing_readbacks.is_some() { return false; }
    join_ranges(&mut state.cpu_landing, ranges.iter().copied());
    state.issuing_readbacks = Some((number, ranges));
    true
}

/// Called under LINE while appending the exact accepted flight. Do not
/// remove its pending bytes: the landing thread still owns publication.
pub(super) fn attach_readbacks(state: &mut Line, number: u64, ranges: &[(usize, usize)]) -> bool {
    match &state.issuing_readbacks {
        None => ranges.is_empty(),
        Some((expected, pending)) if *expected == number && pending == ranges => {
            state.issuing_readbacks = None;
            true
        }
        _ => false,
    }
}

pub(super) fn cpu_landing_blocked(runs: &[&HostList], strict: bool, immutable_readbacks: bool) -> bool {
    // Never hold the line lock while taking a recording's deferred lock.
    let pending = line().cpu_landing.clone();
    if pending.is_empty() { return false; }
    if strict {
        // Other strict work may have opaque preparation or direct memory
        // effects. Only another immutable readback producer is allowed to
        // overlap a pending CPU landing, and then only on disjoint bytes.
        if !immutable_readbacks || !pending.iter().all(|&(a, b)| crate::watch::committed_private(a, b - a)) {
            return true;
        }
        return pending.iter().any(|&(from, to)| crate::descriptor::in_shader_heap(from, to - from))
            || runs.iter().any(|run| {
                let deferred = run.deferred();
                strict_readback_conflicts(&deferred, &pending)
            });
    }
    pending.iter().any(|&(from, to)| crate::descriptor::in_shader_heap(from, to - from))
        || runs.iter().any(|run| run.deferred().pending_cpu_landing_conflicts(&pending))
}

fn strict_readback_conflicts(deferred: &Deferred, pending: &[(usize, usize)]) -> bool {
    let Some(mapping) = crate::watch::title_memory_reading_now() else { return true; };
    let Some(physical) = PhysicalLanding::capture(pending, &mapping) else { return true; };
    // A known private producer has no section aliases. Any remap or
    // uncertain current backing takes the old settle path.
    !physical.spans.is_empty()
        || deferred.cpu_landing_ranges().any(|(a, b)| {
            touches(pending, a, b) || physical.conflicts(a, b - a)
        })
        || deferred.cpu_landing_conflicts_by(pending, |at, len| physical.conflicts(at, len))
}

fn virtual_wait_pending(state: &Line, from: usize, to: usize) -> bool {
    let writes = state.in_hand.iter().map(|&(at, _, n)| (at, n))
        .chain(state.line.iter().filter_map(|item| match item {
            Late::Write(store) => { let (at, _, n) = store.metadata(); Some((at, n)) },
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

/// A strict receipt cannot be published from a shared relay fetch: the
/// fetch can observe a later flight and the CPU mirror itself is mutable.
/// Use the fence-confirmed per-occurrence route until immutable GPU
/// snapshots exist for these producer classes.
pub(super) fn strict_boundary(run: &HostList) -> bool {
    if !crate::queue::strict_wait_evidence() { return false; }
    let picked = crate::picked::marked(run);
    let deferred = run.deferred();
    requires_exact_landing(&deferred, picked)
}

fn requires_exact_landing(deferred: &Deferred, picked: bool) -> bool {
    deferred.has_cpu_landing() || picked
        || !deferred.before_submit.is_empty() || !deferred.after_submit.is_empty()
        || !deferred.recorded_host_writes.is_empty()
        || deferred.copies.iter().any(|step| matches!(step, Step::GpuWrite(..) | Step::CommittedCopy(..) | Step::Run(..) | Step::Host(..)))
}

/// A recorded readback buffer captures the bytes at its own GPU copy
/// command, unlike a later fetch from a shared shader shadow. Only the
/// move-owned recording can make its scratch immutable until CPU landing.
pub(super) fn immutable_readback_owner(owner: &crate::list::Detached) -> bool {
    if !owner.exclusive_readback_owner() || !super::relay() || super::two_queues::on()
        || crate::resource::native_title_used() || crate::watch::soft().is_some() {
        return false;
    }
    let run = owner.host();
    let picked = crate::picked::marked(run);
    let ranges = {
        let deferred = run.deferred();
        if !readback_only(&deferred, picked)
            || !deferred.backs.iter().all(crate::texback::BufferBack::private_readback)
            || !deferred.texture_backs.iter().all(crate::texback::Back::private_readback) {
            return false;
        }
        let mut ranges = deferred.cpu_landing_ranges().take(257).collect::<Vec<_>>();
        if ranges.len() > 256 { return false; }
        ranges.sort_unstable();
        ranges
    };
    ranges.into_iter().all(|(a, b)| !crate::descriptor::in_shader_heap(a, b - a))
}

fn readback_only(deferred: &Deferred, picked: bool) -> bool {
    !picked && (!deferred.backs.is_empty() || !deferred.texture_backs.is_empty())
        && deferred.writes.is_empty() && deferred.back_wanted.is_empty()
        && deferred.before_submit.is_empty() && deferred.after_submit.is_empty()
        && deferred.recorded_host_writes.is_empty() && !deferred.one_shot
        && !deferred.detached_replay && !deferred.section_access() && deferred.native_owners.is_empty()
        && deferred.private_spans.is_empty() && deferred.sparse_descriptor_pins.is_empty()
        && deferred.prelude_uploads.is_empty() && deferred.reserved_writes.is_empty()
        && deferred.reserved_preludes.is_empty()
        && deferred.copies.iter().all(|step| matches!(step, Step::Fill(..) | Step::Refresh(..)))
}

pub(super) fn exact_readbacks_current(run: &HostList) -> bool {
    let deferred = run.deferred();
    deferred.backs.iter().all(crate::texback::BufferBack::exact_preflight)
        && deferred.texture_backs.iter().all(crate::texback::Back::exact_preflight)
}

pub(super) fn relay_readback_fence(target: u64, observed: u64, completed: u64, healthy: bool) -> bool {
    healthy && target != 0 && observed != u64::MAX && observed >= target
        && completed != u64::MAX && completed >= observed
}

pub(super) fn read_backs(list: &HostList) {
    let buffers = || {
        for back in &list.deferred().backs {
            if !back.land() {
                super::fail(format_args!("deferred buffer readback lost its destination or publication proof"));
            }
        }
    };
    let textures = || {
        for back in &list.deferred().texture_backs {
            if !crate::texback::land(back) {
                super::fail(format_args!("deferred texture readback lost its destination or publication proof"));
            }
        }
    };
    ordered_readbacks(crate::queue::strict_wait_evidence(), buffers, textures);
}

fn ordered_readbacks(strict: bool, buffers: impl FnOnce(), textures: impl FnOnce()) {
    // Explicit CopyTextureRegion commands run before textures_back records
    // its list-end snapshots. Landing must follow that same order.
    if strict { buffers(); textures(); } else { textures(); buffers(); }
}

#[test]
fn cpu_b194_readback_issue_stays_pending_across_older_relay_prefix() {
    let mut memory = [0u8; 128];
    let at = memory.as_mut_ptr() as usize;
    let first = (at + 8, at + 16);
    let next = (at + 32, at + 40);
    let flight = |number, range| Late::Run(Flight {
        number, fence: number, lists: Vec::new(), order: Vec::new(), card: None,
        receipt: None, writes_count: 0,
        back: Vec::new(), write_epochs: FlightWriteEpochs::default(), own: None,
        texture_back_ranges: Vec::new(), cpu_landing_ranges: vec![range], private_reads: None,
    });
    struct Clear;
    impl Drop for Clear {
        fn drop(&mut self) {
            let mut state = line();
            state.line.clear();
            state.cpu_landing.clear();
            state.issuing_readbacks = None;
        }
    }
    let _clear = Clear;
    {
        let mut state = line();
        assert!(state.line.is_empty() && state.cpu_landing.is_empty() && state.issuing_readbacks.is_none());
        state.line.push(flight(1, first));
        state.cpu_landing = vec![first];
        assert!(register_readback_issue(&mut state, 2, vec![next]));
        assert!(!register_readback_issue(&mut state, 3, vec![first]));
    }
    let mut observed = [0xCC; 8];
    // The new native occurrence has not yet entered the flight vector.
    assert!(!read_wait_observed(next.0 as *const u8, &mut observed));
    assert_eq!(observed, [0xCC; 8]);
    {
        let mut state = line();
        state.line.clear();
        // Production prefix recomputation while the submitter still owns
        // the new flight and its accepted fence is not yet published.
        state.cpu_landing = pending_with_issue(&state.line, state.issuing_readbacks.as_ref());
        assert_eq!(state.cpu_landing, [next]);
        assert!(!attach_readbacks(&mut state, 1, &[next]));
        assert!(!attach_readbacks(&mut state, 2, &[first]));
    }
    memory[8..16].fill(0x11);
    assert!(read_wait_observed(first.0 as *const u8, &mut observed));
    assert_eq!(observed, [0x11; 8]);
    assert!(!read_wait_observed(next.0 as *const u8, &mut observed));
    {
        let mut state = line();
        assert!(attach_readbacks(&mut state, 2, &[next]));
        state.line.push(flight(2, next));
        assert_eq!(pending_with_issue(&state.line, state.issuing_readbacks.as_ref()), [next]);
        state.line.clear(); // relay has taken the accepted flight in hand
    }
    assert!(!read_wait_observed(next.0 as *const u8, &mut observed));
    memory[32..40].fill(0x22);
    line().cpu_landing.clear(); // only after its CPU callback returned
    assert!(read_wait_observed(next.0 as *const u8, &mut observed));
    assert_eq!(observed, [0x22; 8]);
    assert!(relay_readback_fence(2, 3, 4, true));
    assert!(!relay_readback_fence(2, 3, 2, true));
    assert!(!relay_readback_fence(2, 3, u64::MAX, true));
    assert!(!relay_readback_fence(2, 3, 4, false));
}

#[test]
fn cpu_b194_readback_disjoint_preparation_and_list_end_publication_order() {
    use crate::queue::Written;
    let mut memory = [0u8; 128];
    let at = memory.as_mut_ptr() as usize;
    let pending = [(at + 16, at + 32)];
    let mut consumer = Deferred::default();
    consumer.copies.push(Step::Fill(at + 96, at + 32, 8, None));
    consumer.writes.push(super::DeferredStore::legacy(at + 48, Written::Value(1), 8));
    assert!(!strict_readback_conflicts(&consumer, &pending));
    consumer.copies.push(Step::Fill(at + 96, at + 31, 8, None));
    assert!(strict_readback_conflicts(&consumer, &pending));
    consumer.copies.pop();
    consumer.writes.push(super::DeferredStore::legacy(at + 24, Written::Value(2), 8));
    assert!(strict_readback_conflicts(&consumer, &pending));
    // Two immutable source callbacks target the same bytes in this list.
    // The explicit command's data precedes the close-time shader snapshot.
    let output = std::cell::Cell::new(0);
    ordered_readbacks(true, || output.set(1), || { assert_eq!(output.get(), 1); output.set(2); });
    assert_eq!(output.get(), 2);
    ordered_readbacks(false, || { assert_eq!(output.get(), 3); output.set(4); }, || output.set(3));
    assert_eq!(output.get(), 4);
}

/// A compare range may join several declarations, but must name the same
/// retained Shadow generation, cover no holes, and have exactly its
/// original copy offsets. A matching address in another Shadow is not
/// evidence of the source's identity.
fn sources_covered<'a>(ranges: impl Iterator<Item = &'a CardRange>, declarations: &[Declared]) -> bool {
    let mut by_source = std::collections::HashMap::new();
    for (shadow, ranges) in declarations {
        let mut joined = Vec::new();
        join_ranges(&mut joined, ranges.iter().copied());
        by_source.insert(std::sync::Arc::as_ptr(shadow), joined);
    }
    ranges.filter(|r| !r.picked).all(|range| {
        let (from, to) = range.declared;
        if from >= to || range.shadow.card_span(from, to) != Some(range.span) { return false; }
        let Some(joined) = by_source.get(&std::sync::Arc::as_ptr(&range.shadow)) else { return false; };
        let at = joined.partition_point(|&(_, b)| b <= from);
        joined.get(at).is_some_and(|&(a, b)| a <= from && to <= b)
    })
}

pub(super) fn relay_sources_current(flight: &Flight) -> bool {
    flight.back.iter().all(|(shadow, ranges)| shadow.owns_copy_back(flight.number, ranges))
        && flight.card.as_ref().is_none_or(|plan| {
            sources_covered(plan.ranges.iter(), &flight.back)
        })
}

#[test]
fn cpu_b188_relay_compare_source_uses_exact_generation_and_union() {
    let mut data = [0u8; 128];
    let base = data.as_mut_ptr() as usize;
    let source = crate::shadow::Shadow::unbacked(base as u64, data.as_mut_ptr(), 128, true);
    let replacement = crate::shadow::Shadow::unbacked(base as u64, data.as_mut_ptr(), 128, true);
    assert_ne!(source.id(), replacement.id());
    let mut range = CardRange {
        shadow: source.clone(), declared: (base + 8, base + 64),
        span: source.card_span(base + 8, base + 64).unwrap(),
        at: 0, compared: true, picked: false,
    };
    let exact = vec![(base + 32, base + 64), (base + 8, base + 40)];
    assert!(sources_covered(std::iter::once(&range), &[(source.clone(), exact.clone())]));
    assert!(!sources_covered(std::iter::once(&range), &[(replacement, exact.clone())]));
    assert!(!sources_covered(std::iter::once(&range), &[(source.clone(), vec![(base + 8, base + 31), (base + 32, base + 64)])]));
    range.span.to -= 1;
    assert!(!sources_covered(std::iter::once(&range), &[(source, exact)]));
}

#[test]
fn cpu_b188_strict_shader_and_callback_occurrences_refuse_shared_fetch() {
    let mut deferred = Deferred::default();
    assert!(!requires_exact_landing(&deferred, false));
    assert!(requires_exact_landing(&deferred, true));
    let mut data = [0u8; 32];
    let at = data.as_mut_ptr() as usize;
    let shadow = crate::shadow::Shadow::unbacked(at as u64, data.as_mut_ptr(), 32, false);
    deferred.copies.push(Step::Refresh(shadow.clone(), at, 8));
    assert!(!requires_exact_landing(&deferred, false));
    deferred.copies.push(Step::GpuWrite(shadow, at, 8));
    assert!(requires_exact_landing(&deferred, false));
    deferred.copies.pop();
    deferred.writes.push(super::DeferredStore::legacy(at + 8, crate::queue::Written::Value(3), 4));
    assert!(requires_exact_landing(&deferred, false));
}

#[test]
fn cpu_b189_strict_preparation_and_publication_callbacks_preserve_occurrence_boundary() {
    let mut deferred = Deferred::default();
    assert!(!requires_exact_landing(&deferred, false));
    deferred.defer_before_submit(|| {});
    assert!(requires_exact_landing(&deferred, false));
    drop(deferred.take_before_submit());
    assert!(!requires_exact_landing(&deferred, false));
    deferred.after_submit.push(Box::new(|_| {}));
    assert!(requires_exact_landing(&deferred, false));
    drop(deferred.take_after_submit());
    assert!(!requires_exact_landing(&deferred, false));
    deferred.copies.push(Step::Host(Box::new(|| {}), (0, 0)));
    assert!(requires_exact_landing(&deferred, false));
    deferred.copies.clear();
    deferred.copies.push(Step::Run(Box::new(|| {})));
    assert!(requires_exact_landing(&deferred, false));
}

#[test]
fn cpu_b183_landing_dependencies_cover_callbacks_and_relay_suffix() {
    use crate::queue::Written;
    let mut producer = Deferred::default();
    let mut memory = [0u8; 128];
    let base = memory.as_mut_ptr() as usize;
    producer.writes.push(super::DeferredStore::legacy(base + 8, Written::Value(7), 8));
    producer.writes.push(super::DeferredStore::legacy(base + 16, Written::Value(9), 4));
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
        receipt: None, writes_count: 0,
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
        Late::Write(super::DeferredStore::legacy(base + 8, Written::Value(7), 8)),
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
        if let Late::Write(store) = item {
            store.land();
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
    producer.writes.push(super::DeferredStore::legacy(at + 16, Written::Value(77), 8));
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

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
pub(super) fn hand_back(back: &[Declared], write_epoch: Option<u64>, number: Option<u64>) {
    if crate::shadow::wide_back() {
        // Every range first (the pieces that differ, found on several
        // threads), then the merges, in order, as below.
        let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
        for (shadow, declared) in back {
            if shadow.carded() || shadow.in_place() {
                continue;
            }
            let mut sorted = declared.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
        }
        #[cfg(feature = "diagnostics")]
        let scanning = std::time::Instant::now();
        let found = crate::shadow::find_all(&work);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
        for ((shadow, from, to), found) in work.iter().zip(found) {
            let written = shadow.copy_back_with(*from, to - from, Some(found), write_epoch);
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written);
        }
        for (shadow, declared) in back {
            if let Some(number) = number { shadow.copy_back_done(number, declared); }
        }
        return;
    }
    for (shadow, declared) in back {
        if shadow.carded() || shadow.in_place() {
            // Done before (`Host::card_back`).
            if let Some(number) = number { shadow.copy_back_done(number, declared); }
            continue;
        }
        // Each byte compared once: the world declares dozens of views
        // of its 174 MB heap that overlap almost entirely, and comparing
        // every one whole was gigabytes a frame (0.3-0.5 s) for the few
        // MB shaders wrote. Only ranges that overlap or touch are
        // joined: what lies between two was not given to shaders (the
        // snapshot does not hold it).
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        for (from, to) in spans {
            let written = shadow.copy_back(from, to - from, write_epoch);
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
        }
        if let Some(number) = number { shadow.copy_back_done(number, declared); }
    }
}
