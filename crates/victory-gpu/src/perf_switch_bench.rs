//! CPU-only model of the five opt-in performance switches.
//!
//! This deliberately does not create a D3D12 device or touch a game process.
//! It runs the same request sizes and submission cadence through the existing
//! ring/pool bookkeeping and records allocation, reuse, and pending-work data.

pub(crate) const SIZES: [u64; 6] = [256, 512, 4096, 65_536, 262_144, 1 << 20];
pub(crate) const SUBMISSIONS: usize = 1024;
pub(crate) const IN_FLIGHT: usize = 8;
pub(crate) const SUBMISSION_MS: u64 = 1000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Metrics {
    pub requests: u64,
    pub requested_bytes: u64,
    pub backing_allocations: u64,
    pub backing_bytes: u64,
    pub reuses: u64,
    pub ring_wraps: u64,
    pub peak_live_bytes: u64,
    pub peak_live_allocations: u64,
    pub peak_pending: u64,
    pub peak_pending_allocations: u64,
    pub peak_pending_bytes: u64,
    pub elapsed_us: u128,
}

pub(crate) fn completed(submitted: u64) -> u64 {
    submitted.saturating_sub(IN_FLIGHT as u64)
}

fn same_workload(left: Metrics, right: Metrics) {
    assert_eq!(left.requests, right.requests);
    assert_eq!(left.requested_bytes, right.requested_bytes);
}

fn median_run(mut run: impl FnMut() -> Metrics) -> Metrics {
    let first = run();
    let mut expected = first;
    expected.elapsed_us = 0;
    let mut samples = Vec::with_capacity(7);
    samples.push(first.elapsed_us);
    for _ in 1..7 {
        let next = run();
        let mut comparable = next;
        comparable.elapsed_us = 0;
        assert_eq!(
            comparable, expected,
            "allocator counters must be deterministic"
        );
        samples.push(next.elapsed_us);
    }
    samples.sort_unstable();
    Metrics {
        elapsed_us: samples[3],
        ..first
    }
}

#[test]
fn individual_performance_switches_use_one_shared_synthetic_workload() {
    let chunks =
        median_run(|| crate::host::synthetic_chunk_workload(&SIZES, SUBMISSIONS, IN_FLIGHT, true));
    let ring =
        median_run(|| crate::host::synthetic_upload_ring_workload(&SIZES, SUBMISSIONS, IN_FLIGHT));
    same_workload(chunks, ring);
    assert_eq!(chunks.backing_allocations, ((IN_FLIGHT + 1) * 2) as u64);
    assert_eq!(
        ring.backing_allocations, 1,
        "the ring has one synthetic backing resource"
    );
    assert!(
        ring.ring_wraps > 0,
        "the workload must exercise ring wrap and reuse"
    );
    assert!(
        ring.peak_live_bytes <= 16 << 20,
        "the workload must fit the production ring capacity"
    );

    let plane_off =
        median_run(|| crate::host::synthetic_chunk_workload(&SIZES, SUBMISSIONS, IN_FLIGHT, false));
    let plane_on =
        median_run(|| crate::pool::synthetic_plane_pool_workload(&SIZES, SUBMISSIONS, IN_FLIGHT));
    same_workload(plane_off, plane_on);
    assert_eq!(
        plane_off.backing_allocations,
        (SIZES.len() * (IN_FLIGHT + 1)) as u64,
        "the old plane path creates one exact-size chunk for each request before the first list completes"
    );
    assert_eq!(
        plane_on.backing_allocations, 1,
        "the pooled plane path uses one 64 MiB staging block"
    );
    assert!(
        plane_on.peak_pending_bytes > 0,
        "the staging pool must exercise its rest interval"
    );

    let fenced_off =
        median_run(|| crate::pool::synthetic_fenced_pool_workload(false, &SIZES, SUBMISSIONS));
    let fenced_on =
        median_run(|| crate::pool::synthetic_fenced_pool_workload(true, &SIZES, SUBMISSIONS));
    same_workload(fenced_off, fenced_on);
    assert!(
        fenced_on.reuses <= fenced_off.reuses,
        "waiting for completion cannot increase early reuse"
    );
    assert!(
        fenced_on.peak_pending >= fenced_off.peak_pending,
        "fencing keeps more returned ranges pending"
    );
    assert!(fenced_on.peak_pending_bytes >= fenced_off.peak_pending_bytes);

    // The two native pools deliberately require a second switch. Testing the
    // native switch alone must prove it stays on the committed fallback.
    assert!(!crate::pool::native_uploads_enabled_for_test(true, false));
    assert!(!crate::pool::native_locals_enabled_for_test(true, false));
    assert!(!crate::pool::native_uploads_enabled_for_test(false, false));
    assert!(!crate::pool::native_locals_enabled_for_test(false, false));
    assert!(!crate::pool::native_switch_enabled_for_test(None));
    assert!(!crate::pool::native_switch_enabled_for_test(Some(
        "0".into()
    )));
    assert!(crate::pool::native_switch_enabled_for_test(Some(
        "1".into()
    )));
    assert!(!crate::host::upload_ring_switch_enabled_for_test(None));
    assert!(!crate::host::upload_ring_switch_enabled_for_test(Some(
        "0".into()
    )));
    assert!(crate::host::upload_ring_switch_enabled_for_test(Some(
        "1".into()
    )));
    assert!(!crate::host::plane_pool_enabled_for_test(false, true));
    assert!(!crate::host::plane_pool_enabled_for_test(true, false));
    assert!(crate::host::plane_pool_enabled_for_test(true, true));
    assert!(!crate::host::plane_switch_enabled_for_test(None));
    assert!(!crate::host::plane_switch_enabled_for_test(Some(
        "0".into()
    )));
    assert!(crate::host::plane_switch_enabled_for_test(Some("1".into())));
    assert!(!crate::pool::fence_switch_enabled_for_test(None));
    assert!(!crate::pool::fence_switch_enabled_for_test(Some(
        "0".into()
    )));
    assert!(crate::pool::fence_switch_enabled_for_test(Some("1".into())));
    assert_eq!(crate::pool::return_after_watermark_for_test(false, 7, 2), 0);
    assert_eq!(crate::pool::return_after_watermark_for_test(true, 7, 2), 9);

    eprintln!("HOST_UPLOAD_RING off/chunks: {chunks:?}");
    eprintln!("HOST_UPLOAD_RING on/ring:   {ring:?}");
    eprintln!("PLANE_POOL off/chunks:      {plane_off:?}");
    eprintln!("PLANE_POOL on/staging:      {plane_on:?}");
    eprintln!("POOL_FENCED_RECLAIM off:    {fenced_off:?}");
    eprintln!("POOL_FENCED_RECLAIM on:     {fenced_on:?}");
    eprintln!("NATIVE_UPLOAD_POOL alone:   gated off by POOL_FENCED_RECLAIM");
    eprintln!("NATIVE_LOCAL_POOL alone:    gated off by POOL_FENCED_RECLAIM");
}
