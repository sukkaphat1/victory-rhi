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
