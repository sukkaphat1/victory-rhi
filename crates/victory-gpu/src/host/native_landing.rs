//! Healthy native fence evidence and exact retained late-flight ownership.
use super::{Host, Late, Flight, fail};
use std::sync::Arc;
use windows::Win32::{
    Foundation::{HANDLE, WAIT_OBJECT_0},
    Graphics::Direct3D12::{ID3D12Device, ID3D12Fence},
    System::Threading::{INFINITE, WaitForSingleObject},
};

/// An event alone cannot prove that the requested GPU work ran.
pub(super) fn completion_confirmed(target: u64, completed: u64, event_signalled: bool) -> bool {
    event_signalled && completed != u64::MAX && completed >= target
}

pub(super) fn healthy_progress(previous: u64, completed: u64, healthy: bool) -> bool {
    healthy && previous != u64::MAX && completed != u64::MAX && completed >= previous
}

fn accepted_wait(target: u64, previous: u64, completed: u64, event: bool, healthy: bool) -> bool {
    target != 0 && target != u64::MAX && completion_confirmed(target, completed, event)
        && healthy_progress(previous, completed, healthy)
}

pub(super) fn next_fence(value: u64) -> u64 {
    value.checked_add(1).filter(|&next| next != u64::MAX)
        .unwrap_or_else(|| fail(format_args!("host native fence sequence exhausted")))
}

/// A successful event is not sufficient: the same live device/fence
/// must remain healthy and its completed value must not regress.
pub(super) fn wait_for_submission(device: &ID3D12Device, fence: &ID3D12Fence,
    target: u64, event: HANDLE, previous: u64) -> u64 {
    unsafe {
        let before = fence.GetCompletedValue();
        if target == 0 || target == u64::MAX
            || !healthy_progress(previous, before, device.GetDeviceRemovedReason().is_ok()) {
            fail(format_args!("invalid or unhealthy host fence before wait {target}"));
        }
        if let Err(e) = fence.SetEventOnCompletion(target, event) {
            fail(format_args!("host fence {target} could not be armed ({e})"));
        }
        let waited = WaitForSingleObject(event, INFINITE);
        let completed = fence.GetCompletedValue();
        if !accepted_wait(target, before, completed, waited == WAIT_OBJECT_0,
            device.GetDeviceRemovedReason().is_ok()) {
            fail(format_args!("host fence {target} completion unproved: wait {waited:?}, completed {completed}"));
        }
        completed
    }
}

/// Validate the entire accepted prefix before any CPU effects are
/// applied, including the marker's Arc identity, original native fence,
/// and exact number of deferred writes. Signal-only tails are legal,
/// but a write or completion cannot be detached from its producer.
fn valid_prefix(items: &[Late], observed: u64, strict: bool) -> bool {
    if observed == u64::MAX { return false; }
    let mut prior = (0, 0);
    let mut i = 0;
    while i < items.len() {
        match &items[i] {
            Late::Signal(..) => i += 1,
            Late::Run(flight) => {
                if flight.number <= prior.0 || flight.fence <= prior.1
                    || flight.fence > observed || (strict && flight.receipt.is_none()) {
                    return false;
                }
                prior = (flight.number, flight.fence);
                i += 1;
                for _ in 0..flight.writes_count {
                    if !matches!(items.get(i), Some(Late::Write(..))) { return false; }
                    i += 1;
                }
                if let Some(receipt) = &flight.receipt {
                    if receipt.leaf_number() != Some(flight.number) || receipt.landed()
                        || !matches!(items.get(i), Some(Late::Complete(marker)) if Arc::ptr_eq(receipt, marker)) {
                        return false;
                    }
                    i += 1;
                }
            }
            _ => return false,
        }
    }
    true
}

pub(super) fn recheck(host: &Host, observed: u64) -> u64 {
    let completed = unsafe { host.fence.GetCompletedValue() };
    if !healthy_progress(observed, completed, unsafe { host.device.GetDeviceRemovedReason() }.is_ok()) {
        fail(format_args!("host native fence lost healthy monotonic landing evidence"));
    }
    completed
}

pub(super) fn confirm_readback(host: &Host, flight: &Flight, observed: u64) -> u64 {
    let completed = unsafe { host.fence.GetCompletedValue() };
    if !super::late_landing::relay_readback_fence(flight.fence, observed, completed,
        unsafe { host.device.GetDeviceRemovedReason() }.is_ok())
        || crate::watch::soft().is_some() {
        fail(format_args!("strict relay readback lost healthy native completion or private landing contract"));
    }
    completed
}

pub(super) fn accept_prefix(host: &Host, items: &[Late], observed: u64) -> u64 {
    if !valid_prefix(items, observed, crate::queue::strict_wait_evidence()) {
        fail(format_args!("host landing prefix lost exact accepted flight, writes or receipt"));
    }
    recheck(host, observed)
}

/// Tables and allocator tickets remain retained through their own
/// deferred writes. No numerical global completion substitutes for
/// the accepted prefix and the last healthy native observation.
pub(super) fn retire(host: &Host, landed: &mut [(Vec<crate::list::Detached>, Vec<usize>)],
    retired: &mut usize, observed: &mut u64) {
    let Some((lists, _)) = landed.get_mut(*retired) else { return; };
    *observed = recheck(host, *observed);
    for detached in lists {
        detached.release_tables();
        detached.allocator_done();
    }
    *retired += 1;
}

#[test]
fn cpu_b197_healthy_wait_requires_monotonic_observation_and_device() {
    assert!(healthy_progress(8, 9, true));
    assert!(healthy_progress(8, 8, true));
    assert!(!healthy_progress(9, 8, true));
    assert!(!healthy_progress(8, 9, false));
    assert!(!healthy_progress(8, u64::MAX, true));
    assert!(!healthy_progress(u64::MAX, 9, true));
    assert!(!completion_confirmed(9, 8, true));
    assert!(!completion_confirmed(9, 9, false));
    assert!(accepted_wait(9, 8, 9, true, true));
    assert!(!accepted_wait(9, 10, 9, true, true));
    assert!(!accepted_wait(9, 8, 9, true, false));
    assert!(!accepted_wait(0, 0, 0, true, true));
    assert_eq!(next_fence(8), 9);
}

#[test]
fn cpu_b197_prefix_requires_exact_retained_receipt_and_all_writes() {
    use super::{Flight, FlightWriteEpochs, LandingReceipt, DeferredStore, Landing};
    use crate::queue::Written;
    let first = Arc::new(LandingReceipt::new(21));
    let foreign = Arc::new(LandingReceipt::new(21));
    let next = Arc::new(LandingReceipt::new(22));
    let run = |number, fence, receipt, writes_count| Late::Run(Flight {
        number, fence, receipt, writes_count, lists: Vec::new(), order: Vec::new(),
        card: None, back: Vec::new(), write_epochs: FlightWriteEpochs::default(),
        own: None, texture_back_ranges: Vec::new(), cpu_landing_ranges: Vec::new(), private_reads: None,
    });
    let write = || Late::Write(DeferredStore::legacy(0x1000, Written::Value(7), 4));
    let marker = |receipt: &Landing| Late::Complete(receipt.clone());
    assert!(valid_prefix(&[run(21, 44, Some(first.clone()), 1), write(), marker(&first)], 44, true));
    assert!(!valid_prefix(&[run(21, 44, Some(first.clone()), 1), write(), marker(&foreign)], 44, true));
    assert!(!valid_prefix(&[run(21, 44, Some(first.clone()), 1), marker(&first)], 44, true));
    assert!(!valid_prefix(&[run(21, 44, Some(first.clone()), 0), write(), marker(&first)], 44, true));
    assert!(!valid_prefix(&[run(21, 44, Some(first.clone()), 1), write()], 44, true));
    assert!(!valid_prefix(&[marker(&first)], 44, true));
    assert!(!valid_prefix(&[run(21, 44, Some(first.clone()), 0), marker(&first)], 43, true));
    assert!(!valid_prefix(&[run(21, 44, Some(first.clone()), 0), marker(&first)], u64::MAX, true));
    assert!(!valid_prefix(&[run(21, 44, None, 0)], 44, true));
    assert!(valid_prefix(&[run(21, 44, None, 1), write()], 44, false));
    assert!(!valid_prefix(&[run(21, 44, Some(first.clone()), 0), marker(&first),
        run(22, 44, Some(next.clone()), 0), marker(&next)], 45, true));
    assert!(valid_prefix(&[run(21, 44, Some(first.clone()), 0), marker(&first),
        run(22, 45, Some(next.clone()), 0), marker(&next)], 45, true));
    assert!(!first.landed() && !foreign.landed() && !next.landed());
    first.complete();
    assert!(!valid_prefix(&[run(21, 44, Some(first.clone()), 0), marker(&first)], 44, true));
}
