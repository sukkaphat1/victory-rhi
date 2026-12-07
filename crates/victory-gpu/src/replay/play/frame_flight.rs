//! Native ownership of an actual replay frame/restore occurrence.
use super::{FrameKeep, Sends};
use crate::texture::ahead::{FlightQuarantine, QuarantineSlot};
use anyhow::{Result, anyhow, bail};
use std::{cell::RefCell, sync::{Arc, Mutex}, time::{Duration, Instant}};
use windows::{core::Interface, Win32::Graphics::Direct3D12::*};

/// Every ExecuteCommandLists contributes one occurrence. A marker is
/// attempted only at a requested wait boundary. Its accepted value is
/// the exact prefix, never a count guessed from the number of lists.
#[derive(Default)]
struct Receipt {
    issued: u64,
    attempted: u64,
    accepted: u64,
    observed: u64,
    drain_accepted: bool,
    drain_seen: u64,
    invalid: bool,
}

impl Receipt {
    fn issue(&mut self) -> Option<()> {
        if self.invalid || self.attempted != self.accepted
            || self.observed != self.accepted { return None; }
        self.issued = self.issued.checked_add(1).filter(|n| *n != u64::MAX)?;
        Some(())
    }

    fn marker(&mut self) -> Option<u64> {
        if self.invalid || self.attempted != self.accepted
            || self.observed != self.accepted || self.issued <= self.attempted { return None; }
        self.attempted = self.issued;
        Some(self.attempted)
    }

    fn observe(&mut self, seen: u64, drain: u64, healthy: bool) -> bool {
        // Only the previously observed marker and the current attempted
        // marker could have been written. A rejected marker's value may
        // appear but never makes that marker accepted.
        if !healthy || seen < self.observed || (seen != self.observed && seen != self.attempted)
            || drain > 1 || drain < self.drain_seen || (!self.drain_accepted && drain != 0) {
            self.invalid = true;
        }
        if self.invalid { return false; }
        self.observed = seen;
        self.drain_seen = drain;
        self.completed() || (self.drain_accepted && drain == 1 && seen >= self.accepted)
    }

    fn completed(&self) -> bool {
        !self.invalid && self.issued == self.accepted && self.observed == self.accepted
    }
}

/// Build-time owners rather than a lookup from the current Player. The
/// comparison and probe paths can replace native objects between builds.
pub(super) enum Owner {
    Frame { _frame: Arc<Sends> },
    Recording {
        _list: (ID3D12CommandAllocator, ID3D12GraphicsCommandList),
        _keep: FrameKeep,
    },
    Readback {
        _list: (ID3D12CommandAllocator, ID3D12GraphicsCommandList),
        _source: ID3D12Resource,
        _heap: Option<ID3D12Heap>,
        _back: ID3D12Resource,
    },
}

struct Native {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    drain: ID3D12Fence,
    _owner: Owner,
    receipt: RefCell<Receipt>,
}

// SAFETY: a flight is used on the replay thread or under the quarantine
// mutex. The held native objects and Arc's immutable frame are never
// mutated by the collector; D3D12 interfaces are free-threaded.
unsafe impl Send for Native {}

impl Native {
    fn landed(&self) -> bool {
        unsafe {
            self.receipt.borrow_mut().observe(self.fence.GetCompletedValue(),
                self.drain.GetCompletedValue(), self.device.GetDeviceRemovedReason().is_ok())
        }
    }
}

static PENDING: Mutex<FlightQuarantine<Native>> = Mutex::new(FlightQuarantine::new());

fn collect() {
    let complete = PENDING.lock().unwrap_or_else(|e| e.into_inner())
        .landed_exact::<1>(|flight| (u64::from(flight.landed()), 1));
    drop(complete);
}

pub(super) struct Flight {
    native: Option<Native>,
    reservation: Option<QuarantineSlot<Native>>,
}

impl Flight {
    pub(super) fn new(device: &ID3D12Device, queue: &ID3D12CommandQueue, owner: Owner) -> Result<Self> {
        collect();
        let reservation = QuarantineSlot::reserve_bounded(&PENDING, 1)
            .ok_or_else(|| anyhow!("previous replay frame has unretired native owners"))?;
        unsafe {
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let drain: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            if fence.as_raw() == drain.as_raw() { bail!("replay frame requires distinct fences"); }
            device.GetDeviceRemovedReason()?;
            Ok(Self { native: Some(Native { device: device.clone(), queue: queue.clone(),
                fence, drain, _owner: owner, receipt: RefCell::new(Receipt::default()) }),
                reservation: Some(reservation) })
        }
    }

    /// SAFETY: every list belongs to the retained owner, is closed, and
    /// has no other outstanding occurrence.
    pub(super) unsafe fn execute(&mut self, lists: &[Option<ID3D12CommandList>]) -> Result<()> {
        if lists.is_empty() { return Ok(()); }
        let native = self.native.as_mut().unwrap();
        native.receipt.get_mut().issue().ok_or_else(|| anyhow!("replay frame cannot issue after unproved work"))?;
        unsafe { native.queue.ExecuteCommandLists(lists); }
        Ok(())
    }

    pub(super) fn wait(&mut self) -> Result<()> {
        let native = self.native.as_mut().unwrap();
        let receipt = native.receipt.get_mut();
        if receipt.completed() { return Ok(()); }
        let marker = receipt.marker().ok_or_else(|| anyhow!("replay frame cannot signal after unproved work"))?;
        unsafe { native.queue.Signal(&native.fence, marker)?; }
        receipt.accepted = marker;
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            native.landed();
            let receipt = native.receipt.borrow();
            if receipt.completed() { return Ok(()); }
            if receipt.invalid || Instant::now() >= deadline {
                bail!("replay frame fence did not prove accepted completion");
            }
            drop(receipt);
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

impl Drop for Flight {
    fn drop(&mut self) {
        let Some(mut native) = self.native.take() else { return; };
        let receipt = native.receipt.get_mut();
        if receipt.issued == 0 || receipt.completed() { return; }
        if receipt.issued != receipt.accepted && !receipt.invalid {
            // A rejected marker or unwound unsignalled group has possible
            // native work. Never retry or wait on the rejected marker.
            unsafe {
                if native.device.GetDeviceRemovedReason().is_ok() {
                    receipt.drain_accepted = native.queue.Signal(&native.drain, 1).is_ok();
                }
            }
        }
        if native.landed() { return; }
        self.reservation.take().unwrap().park(native);
    }
}

#[test]
fn cpu_b192_frame_receipt_exact_groups_and_failed_tail() {
    let mut receipt = Receipt::default();
    receipt.issue().unwrap();
    receipt.issue().unwrap();
    assert_eq!(receipt.marker(), Some(2));
    receipt.accepted = 2;
    assert!(receipt.issue().is_none());
    assert!(receipt.observe(2, 0, true));
    receipt.issue().unwrap();
    receipt.issue().unwrap();
    assert_eq!(receipt.marker(), Some(4));
    assert!(!receipt.observe(4, 0, true)); // rejected signal is not accepted
    assert!(!receipt.completed());
    assert!(receipt.issue().is_none());
    receipt.drain_accepted = true;
    assert!(receipt.observe(4, 1, true));
    assert!(!receipt.completed());
    assert!(!receipt.observe(2, 1, true));
    assert!(!receipt.observe(4, 1, true));
    let mut receipt = Receipt::default();
    receipt.issue().unwrap();
    receipt.issue().unwrap();
    assert_eq!(receipt.marker(), Some(2));
    receipt.accepted = 2;
    assert!(!receipt.observe(1, 0, true)); // no signal ever named 1
    assert!(!receipt.observe(2, 0, true));
}

#[test]
fn cpu_b192_frame_unsignalled_group_retains_all_owners_until_drain() {
    struct Fixture { receipt: RefCell<Receipt>, _owners: [Arc<()>; 7] }
    static PENDING: Mutex<FlightQuarantine<Fixture>> = Mutex::new(FlightQuarantine::new());
    let owners = std::array::from_fn(|_| Arc::new(()));
    let weak = owners.each_ref().map(Arc::downgrade);
    let mut receipt = Receipt::default();
    receipt.issue().unwrap();
    receipt.issue().unwrap();
    receipt.drain_accepted = true; // unwind before original signal
    let slot = QuarantineSlot::reserve_bounded(&PENDING, 1).unwrap();
    slot.park(Fixture { receipt: RefCell::new(receipt), _owners: owners });
    let collect = |seen, drain, healthy| {
        let complete = PENDING.lock().unwrap().landed_exact::<1>(|flight|
            (u64::from(flight.receipt.borrow_mut().observe(seen, drain, healthy)), 1));
        drop(complete);
    };
    collect(0, 0, true);
    assert!(weak.iter().all(|owner| owner.upgrade().is_some()));
    assert!(QuarantineSlot::reserve_bounded(&PENDING, 1).is_none());
    collect(0, 1, true);
    assert!(weak.iter().all(|owner| owner.upgrade().is_none()));
    assert!(QuarantineSlot::reserve_bounded(&PENDING, 1).is_some());
    let mut removed = Receipt { issued: 1, attempted: 1, accepted: 1, ..Default::default() };
    assert!(!removed.observe(u64::MAX, 0, false));
    assert!(!removed.observe(1, 0, true));
}

#[test]
fn cpu_b192_frame_accepted_timeout_needs_its_exact_marker() {
    let mut receipt = Receipt::default();
    receipt.issue().unwrap();
    assert_eq!(receipt.marker(), Some(1));
    receipt.accepted = 1;
    assert!(receipt.observe(1, 0, true));
    receipt.issue().unwrap();
    receipt.issue().unwrap();
    assert_eq!(receipt.marker(), Some(3));
    receipt.accepted = 3;
    assert!(!receipt.observe(1, 0, true));
    assert!(!receipt.completed());
    assert!(receipt.issue().is_none());
    assert!(receipt.marker().is_none());
    assert!(receipt.observe(3, 0, true));
    assert!(receipt.completed());
    assert!(receipt.issue().is_some());
    let mut invalid = Receipt { issued: 1, attempted: 1, accepted: 1, ..Default::default() };
    assert!(!invalid.observe(0, 1, true)); // no accepted drain
    assert!(!invalid.observe(1, 0, true));
}
