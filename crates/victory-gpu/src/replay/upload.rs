//! Replay file uploads own their actual native recording and endpoints.
//! A rejected signal is not completion, even when its value appears.
use super::gpu;
use crate::texture::ahead::{FlightQuarantine, QuarantineSlot};
use anyhow::{Result, anyhow, bail};
use std::{cell::RefCell, collections::HashMap, sync::Mutex, time::{Duration, Instant}};
use windows::{core::Interface, Win32::Graphics::Direct3D12::*};

#[derive(Default)]
struct Receipt {
    issued: u64,
    accepted: u64,
    seen: u64,
    drain_accepted: bool,
    drain_seen: u64,
    invalid: bool,
}

impl Receipt {
    fn next(&self) -> Option<u64> {
        if self.invalid || self.issued != self.accepted { return None; }
        self.issued.checked_add(1).filter(|&n| n != u64::MAX)
    }

    fn observe(&mut self, seen: u64, drain: u64, healthy: bool) -> bool {
        if !healthy || seen > self.issued || seen < self.seen || drain > 1
            || drain < self.drain_seen || (!self.drain_accepted && drain != 0) {
            self.invalid = true;
        }
        if self.invalid { return false; }
        self.seen = seen;
        self.drain_seen = drain;
        if self.issued == self.accepted {
            seen == self.issued
        } else {
            self.drain_accepted && drain == 1 && seen >= self.accepted
        }
    }

    fn completed(&self, value: u64) -> bool {
        !self.invalid && value <= self.accepted && value <= self.seen
    }
}

/// References to exactly the destinations recorded in one batch. A
/// placed resource also needs the actual heap, not just its COM wrapper.
#[derive(Default)]
pub(super) struct Keep {
    resources: HashMap<usize, ID3D12Resource>,
    heaps: HashMap<usize, ID3D12Heap>,
}

impl Keep {
    pub(super) fn resource(&mut self, resource: &ID3D12Resource) {
        self.resources.entry(resource.as_raw() as usize).or_insert_with(|| resource.clone());
    }

    pub(super) fn heap(&mut self, heap: &ID3D12Heap) {
        self.heaps.entry(heap.as_raw() as usize).or_insert_with(|| heap.clone());
    }
}

struct Slot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    staging: ID3D12Resource,
    mapping: usize,
    keep: Keep,
    last: u64,
}

struct Owners {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    drain: ID3D12Fence,
    slots: Vec<Slot>,
    receipt: RefCell<Receipt>,
}

// SAFETY: exclusively used by the replay thread or under the quarantine
// mutex. Native interfaces are free-threaded; no mapping writes in quarantine.
unsafe impl Send for Owners {}

impl Owners {
    fn landed(&self) -> bool {
        unsafe {
            self.receipt.borrow_mut().observe(self.fence.GetCompletedValue(),
                self.drain.GetCompletedValue(), self.device.GetDeviceRemovedReason().is_ok())
        }
    }

    fn wait(&self, value: u64) -> Result<()> {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            self.landed();
            let receipt = self.receipt.borrow();
            if receipt.completed(value) { return Ok(()); }
            if receipt.invalid || value > receipt.accepted || Instant::now() >= deadline {
                bail!("replay upload fence did not prove accepted completion");
            }
            drop(receipt);
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

static QUARANTINE: Mutex<FlightQuarantine<Owners>> = Mutex::new(FlightQuarantine::new());

fn collect() {
    let done = {
        let mut pending = QUARANTINE.lock().unwrap_or_else(|e| e.into_inner());
        pending.landed_exact::<1>(|owners| (u64::from(owners.landed()), 1))
    };
    drop(done);
}

/// One file upload uses at most the original two staging allocations.
/// A reserved failure slot makes unwinding safe without a fallible
/// allocation after ExecuteCommandLists.
pub(super) struct Upload {
    owners: Option<Owners>,
    reservation: Option<QuarantineSlot<Owners>>,
}

impl Upload {
    pub(super) fn new(device: &ID3D12Device, queue: &ID3D12CommandQueue, count: usize, size: u64) -> Result<Self> {
        if !(1..=2).contains(&count) || size == 0 || usize::try_from(size).is_err() {
            bail!("invalid replay upload staging geometry");
        }
        collect();
        let reservation = QuarantineSlot::reserve_bounded(&QUARANTINE, 1)
            .ok_or_else(|| anyhow!("previous replay upload has unretired native owners"))?;
        let mut slots = Vec::with_capacity(count);
        unsafe {
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let drain: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            if fence.as_raw() == drain.as_raw() { bail!("replay upload requires distinct fences"); }
            for _ in 0..count {
                let (staging, mapping) = gpu::buffer(device, D3D12_HEAP_TYPE_UPLOAD, size, D3D12_RESOURCE_FLAG_NONE)?;
                if mapping.is_null() || (mapping as usize).checked_add(size as usize).is_none() {
                    bail!("invalid replay upload staging mapping");
                }
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                slots.push(Slot { allocator, list, staging, mapping: mapping as usize, keep: Keep::default(), last: 0 });
            }
            device.GetDeviceRemovedReason()?;
            Ok(Self { owners: Some(Owners { device: device.clone(), queue: queue.clone(),
                fence, drain, slots, receipt: RefCell::new(Receipt::default()) }), reservation: Some(reservation) })
        }
    }

    /// Never overwrite a mapped staging allocation before its own
    /// accepted occurrence finishes.
    pub(super) fn prepare(&mut self, k: usize) -> Result<usize> {
        let owners = self.owners.as_mut().unwrap();
        if owners.receipt.borrow().next().is_none() {
            bail!("replay upload cannot overwrite staging after unproved work");
        }
        owners.wait(owners.slots[k].last)?;
        let slot = &mut owners.slots[k];
        slot.keep = Keep::default();
        Ok(slot.mapping)
    }

    pub(super) fn send(&mut self, k: usize,
        record: impl FnOnce(&ID3D12GraphicsCommandList, &ID3D12Resource, &mut Keep) -> Result<()>) -> Result<()> {
        let owners = self.owners.as_mut().unwrap();
        owners.wait(owners.slots[k].last)?;
        let value = owners.receipt.borrow().next().ok_or_else(|| anyhow!("replay upload cannot issue after unproved work"))?;
        let slot = &mut owners.slots[k];
        unsafe {
            slot.allocator.Reset()?;
            slot.list.Reset(&slot.allocator, None)?;
            record(&slot.list, &slot.staging, &mut slot.keep)?;
            slot.list.Close()?;
            let command = Some(slot.list.cast::<ID3D12CommandList>()?);
            owners.device.GetDeviceRemovedReason()?;
            owners.receipt.get_mut().issued = value;
            slot.last = value;
            owners.queue.ExecuteCommandLists(&[command]);
            owners.queue.Signal(&owners.fence, value)?;
            owners.receipt.get_mut().accepted = value;
        }
        Ok(())
    }

    pub(super) fn finish(&self) -> Result<()> {
        let owners = self.owners.as_ref().unwrap();
        let value = owners.receipt.borrow().issued;
        owners.wait(value)
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        let Some(mut owners) = self.owners.take() else { return; };
        let receipt = owners.receipt.get_mut();
        if receipt.issued == 0 { return; }
        if receipt.issued != receipt.accepted && !receipt.invalid {
            // The original signal was rejected. A distinct accepted marker
            // can physically retire the possible tail; it never authorizes
            // successful upload or a retry.
            unsafe {
                if owners.device.GetDeviceRemovedReason().is_ok() {
                    receipt.drain_accepted = owners.queue.Signal(&owners.drain, 1).is_ok();
                }
            }
        }
        if owners.landed() { return; }
        self.reservation.take().unwrap().park(owners);
    }
}

#[test]
fn cpu_b191_replay_upload_requires_accepted_slot_and_exact_failed_tail_drain() {
    let mut r = Receipt { issued: 2, accepted: 2, ..Default::default() };
    assert!(!r.observe(1, 0, true));
    assert!(r.completed(1));
    assert!(!r.completed(2));
    assert_eq!(r.next(), Some(3));
    r.issued = 3; // Execute ran, Signal rejected
    assert!(r.next().is_none());
    assert!(!r.observe(3, 0, true));
    assert!(!r.completed(3));
    r.drain_accepted = true;
    assert!(r.observe(3, 1, true));
    assert!(!r.completed(3)); // physical retirement isn't successful upload
    assert!(!r.observe(2, 1, true)); // regression is sticky
    assert!(!r.observe(3, 1, true));
    let mut r = Receipt { issued: 3, accepted: 2, drain_accepted: true, ..Default::default() };
    assert!(!r.observe(1, 1, true));
    assert!(r.observe(2, 1, true));
    assert!(!r.observe(u64::MAX, 1, false));
    assert!(!r.observe(2, 1, true));
}

#[test]
fn cpu_b191_replay_upload_quarantine_retains_whole_batch_until_proof() {
    use std::sync::Arc;
    struct Fixture { receipt: RefCell<Receipt>, _owners: [Arc<()>; 4] }
    static PENDING: Mutex<FlightQuarantine<Fixture>> = Mutex::new(FlightQuarantine::new());
    let owners = std::array::from_fn(|_| Arc::new(()));
    let weak = owners.each_ref().map(Arc::downgrade);
    let slot = QuarantineSlot::reserve_bounded(&PENDING, 1).unwrap();
    slot.park(Fixture { receipt: RefCell::new(Receipt { issued: 2, accepted: 1,
        drain_accepted: true, ..Default::default() }), _owners: owners });
    let collect = |seen, drain| {
        let complete = PENDING.lock().unwrap().landed_exact::<1>(|flight|
            (u64::from(flight.receipt.borrow_mut().observe(seen, drain, true)), 1));
        drop(complete);
    };
    collect(2, 0);
    assert!(weak.iter().all(|owner| owner.upgrade().is_some()));
    assert!(QuarantineSlot::reserve_bounded(&PENDING, 1).is_none());
    collect(2, 1);
    assert!(weak.iter().all(|owner| owner.upgrade().is_none()));
    assert!(QuarantineSlot::reserve_bounded(&PENDING, 1).is_some());
}
