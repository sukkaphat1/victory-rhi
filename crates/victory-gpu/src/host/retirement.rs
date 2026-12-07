//! Conservative ordinary retirement boundary shared by object and pool owners.

/// The queue count must be observed first. The asynchronous lane decrements
/// it only after the corresponding host start (and publishes the decrement
/// with release ordering). A transition between reads can double-count a
/// job, which only delays release, but cannot omit that job from both reads.
/// This is not a precise per-recording ownership receipt: joined and split
/// submissions and future recordings still require their own retained owners.
pub(super) fn boundary(queued: impl FnOnce() -> u64, started: impl FnOnce() -> u64) -> u64 {
    let queued = queued();
    started().saturating_add(queued)
}

/// The accepted owned-present occurrence, not a global submission estimate.
/// Its native backing stays owned until this exact landing marker fires.
pub(super) struct PresentUse<T> {
    receipt: super::Landing,
    _owners: T,
}

impl<T> PresentUse<T> {
    pub(super) fn new(receipt: super::Landing, owners: T) -> Self {
        Self { receipt, _owners: owners }
    }
    pub(super) fn landed(&self) -> bool { self.receipt.landed() }
}

pub(super) fn release_present<T>(slot: &mut Option<PresentUse<T>>) -> bool {
    if slot.as_ref().is_some_and(|flight| !flight.landed()) { return false; }
    drop(slot.take());
    true
}

#[test]
fn cpu_b189_present_slot_retains_backing_until_its_own_landing() {
    use std::sync::Arc;
    let first = Arc::new(super::LandingReceipt::new(7));
    let other = Arc::new(super::LandingReceipt::new(8));
    let backing = Arc::new(());
    let weak = Arc::downgrade(&backing);
    let mut slot = Some(PresentUse::new(first.clone(), backing));
    other.complete();
    assert!(!release_present(&mut slot));
    assert!(weak.upgrade().is_some());
    first.complete();
    assert!(release_present(&mut slot));
    assert!(weak.upgrade().is_none());
    assert!(release_present(&mut slot));
    // Reusing the slot does not inherit completion of its old occurrence.
    let next = Arc::new(super::LandingReceipt::new(9));
    slot = Some(PresentUse::new(next.clone(), Arc::new(())));
    assert!(!release_present(&mut slot));
    next.complete();
    assert!(release_present(&mut slot));
}

#[test]
fn cpu_b188_retirement_boundary_cannot_lose_a_dequeued_host_start() {
    use std::cell::Cell;
    // A queued job enters the host between the two observations.
    let started = Cell::new(7u64);
    let queued = Cell::new(1u64);
    let after = boundary(|| {
        let before = queued.get();
        started.set(8);
        queued.set(0);
        before
    }, || started.get());
    assert_eq!(after, 9); // conservative overlap
    assert_eq!(boundary(|| queued.get(), || started.get()), 8);
    // The earlier started-first pool snapshot would have missed this job.
    assert!(after > 7);
}

#[test]
fn cpu_b188_retirement_boundary_preserves_queue_and_overflow() {
    assert_eq!(boundary(|| 3, || 12), 15);
    assert_eq!(boundary(|| 0, || 12), 12);
    assert_eq!(boundary(|| 3, || u64::MAX - 1), u64::MAX);
}
