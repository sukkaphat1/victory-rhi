//! Keeps the card's clocks up between submissions (`VICTORY_CARD_AWAKE=1`; off
//! by default). The card stands idle half of every frame, some thirty times for
//! a millisecond or two each, while the CPU prepares the next submission. The
//! driver takes that for a light load and lowers the clocks, and what comes
//! next starts slow: a captured frame whose lists take 30 ms sent in one go
//! takes 38-40 ms with waits of 1.2-2.4 ms between its submissions
//! (`victory replay --pace`).
//!
//! One group of 64 threads counts on a compute queue, over and
//! over: it takes one or two of the card's few thousand wave slots, and the
//! card is never idle. Nothing is sent once no submission has gone out for
//! a quarter of a second (a title that stands still; not a menu, which goes on
//! drawing: the system's counter shows the compute queue at 100 % there too).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use windows::Win32::Foundation::{CloseHandle, E_FAIL, HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

/// About 2 ms at full clocks: 500 sends a second.
const COUNT: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer sum : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint x = id.x;
    [loop] for (uint i = 0; i < 400000u; i++) x = x * 1664525u + 1013904223u;
    sum.Store(id.x * 4u, x);
}
"#;

/// Quiet this long after the last submission.
const QUIET_MS: u64 = 250;

fn now_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// When a submission was last sent ([`now_ms`] plus one; 0: never).
static LAST: AtomicU64 = AtomicU64::new(0);

fn wanted() -> bool {
    let (last, now) = (LAST.load(Ordering::Relaxed), now_ms());
    last != 0 && now + 1 < last + QUIET_MS && (mode() != Mode::ByTurns || now / TURN_MS % 2 == 1)
}

/// With `VICTORY_CARD_AWAKE=turns`: this long on, this long off.
const TURN_MS: u64 = 20_000;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Off,
    On,
    /// On and off by turns, to compare the two in one run (the log says when).
    ByTurns,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_CARD_AWAKE").as_deref() {
        Ok("1") => Mode::On,
        Ok("turns") => Mode::ByTurns,
        _ => Mode::Off,
    })
}

/// A submission of the title's goes to `device`'s drawing queue.
pub(super) fn sent(device: &ID3D12Device) {
    if mode() == Mode::Off {
        return;
    }
    let now = now_ms();
    let before = LAST.swap(now + 1, Ordering::Relaxed);
    if mode() == Mode::ByTurns && before.saturating_sub(1) / TURN_MS != now / TURN_MS {
        tracing::info!(on = now / TURN_MS % 2 == 1, "the card is kept awake, by turns");
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        // Runs as long as the process does.
        std::mem::forget(start(device, wanted));
    });
}

/// The thread that keeps the card busy; it ends when this is dropped.
pub(crate) struct Awake {
    stop: std::sync::Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Awake {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Keeps the card of `device` busy while `wanted`.
pub(crate) fn start(device: &ID3D12Device, wanted: impl Fn() -> bool + Send + 'static) -> Option<Awake> {
    collect();
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let (device, ended) = (device.clone(), stop.clone());
    let thread = std::thread::Builder::new()
        .name("victory-card-awake".into())
        .spawn(move || {
            if let Err(e) = run(&device, &wanted, &ended) {
                tracing::warn!(error = %e, "the card is not kept awake");
            }
        })
        .ok()?;
    Some(Awake {
        stop,
        thread: Some(thread),
    })
}

// A signal failure closes this queue's issuance, even if the original
// fence later happens to show the attempted value. Only an independent
// same-queue drain may retire that suffix. Never use the removal sentinel.
#[derive(Default)]
struct Progress {
    issued: u64,
    accepted: u64,
    observed: u64,
    drain_accepted: bool,
    drain_seen: bool,
    invalid: bool,
}

impl Progress {
    fn next(&mut self) -> Option<u64> {
        if self.invalid || self.issued != self.accepted { return None; }
        let next = self.issued.checked_add(1).filter(|&n| n != u64::MAX)?;
        self.issued = next;
        Some(next)
    }

    fn observe(&mut self, seen: u64, drain: u64, healthy: bool) -> bool {
        if !healthy || seen == u64::MAX || seen < self.observed || seen > self.issued
            || drain > 1 || (!self.drain_accepted && drain != 0)
            || (self.drain_seen && drain != 1) {
            self.invalid = true;
        }
        if self.invalid { return false; }
        self.observed = seen;
        self.drain_seen = drain == 1;
        if self.issued == self.accepted { seen == self.accepted }
        else { self.drain_accepted && self.drain_seen && seen >= self.accepted }
    }
}

struct Owners {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    lists: Vec<Option<ID3D12CommandList>>,
    fence: ID3D12Fence,
    drain: ID3D12Fence,
    event: HANDLE,
    // The event must survive an unproved registration or pending wait.
    armed: std::cell::Cell<Option<u64>>,
    event_uncertain: std::cell::Cell<bool>,
    progress: std::cell::RefCell<Progress>,
    _keep: (ID3D12RootSignature, ID3D12PipelineState, ID3D12Resource, ID3D12CommandAllocator),
}

// SAFETY: the worker owns these free-threaded D3D12 objects exclusively
// until they move into the serialized quarantine.
unsafe impl Send for Owners {}

impl Drop for Owners {
    fn drop(&mut self) {
        unsafe { let _ = CloseHandle(self.event); }
    }
}

impl Owners {
    fn landed(&self) -> bool {
        // Consume an armed event first: a completion may arrive between
        // sampling the fence and checking the event.
        let event = self.armed.get().map(|target| (target, unsafe { WaitForSingleObject(self.event, 0) }));
        let (seen, drain, healthy) = unsafe {
            (self.fence.GetCompletedValue(), self.drain.GetCompletedValue(),
                self.device.GetDeviceRemovedReason().is_ok())
        };
        let complete = self.progress.borrow_mut().observe(seen, drain, healthy);
        if self.event_uncertain.get() { return false; }
        if let Some((target, event)) = event {
            match event {
                WAIT_OBJECT_0 if seen != u64::MAX && seen >= target => self.armed.set(None),
                WAIT_TIMEOUT => return false,
                _ => { self.event_uncertain.set(true); return false; }
            }
        }
        complete
    }

    fn wait(&self, target: u64, ms: u32) -> windows::core::Result<()> {
        let error = || windows::core::Error::from_hresult(E_FAIL);
        if self.event_uncertain.get() { return Err(error()); }
        if self.armed.get().is_none() {
            self.armed.set(Some(target));
            if let Err(e) = unsafe { self.fence.SetEventOnCompletion(target, self.event) } {
                self.event_uncertain.set(true);
                return Err(e);
            }
        }
        match unsafe { WaitForSingleObject(self.event, ms) } {
            WAIT_OBJECT_0 => {
                let seen = unsafe { self.fence.GetCompletedValue() };
                if seen == u64::MAX || seen < self.armed.get().unwrap() {
                    self.event_uncertain.set(true);
                    return Err(error());
                }
                self.armed.set(None);
                Ok(())
            }
            WAIT_TIMEOUT => Ok(()),
            _ => {
                self.event_uncertain.set(true);
                Err(error())
            }
        }
    }
}

use crate::texture::ahead::{FlightQuarantine, QuarantineSlot};
static QUARANTINE: std::sync::Mutex<FlightQuarantine<Owners>> =
    std::sync::Mutex::new(FlightQuarantine::new());

pub(super) fn collect() {
    let complete = {
        let Ok(mut pending) = QUARANTINE.try_lock() else { return; };
        pending.landed_exact::<4>(|owner| (u64::from(owner.landed()), 1))
    };
    drop(complete);
}

#[test]
fn cpu_b188_awake_failed_signal_requires_independent_drain_and_exact_prefix() {
    let mut p = Progress::default();
    assert_eq!(p.next(), Some(1));
    p.accepted = 1;
    assert_eq!(p.next(), Some(2));
    assert_eq!(p.next(), None);
    assert!(!p.observe(1, 0, true));
    assert!(!p.observe(2, 0, true)); // failed signal is not proof
    p.drain_accepted = true;
    assert!(p.observe(2, 1, true));
    assert!(!p.observe(2, 0, true)); // regression is terminal
    assert!(!p.observe(2, 1, true));
    let mut p = Progress { issued: 2, accepted: 1, drain_accepted: true, ..Default::default() };
    assert!(!p.observe(0, 1, true)); // prior accepted fence has not landed
    assert!(p.observe(1, 1, true));
}

#[test]
fn cpu_b188_awake_accepted_tail_retires_only_on_healthy_completion() {
    for seen in [0, 2, u64::MAX] {
        let mut p = Progress { issued: 1, accepted: 1, ..Default::default() };
        assert!(!p.observe(seen, 0, true));
    }
    let mut p = Progress { issued: 1, accepted: 1, ..Default::default() };
    assert!(!p.observe(1, 0, false));
    assert!(!p.observe(1, 0, true));
    let mut p = Progress { issued: 1, accepted: 1, ..Default::default() };
    assert!(p.observe(1, 0, true));
    assert!(!p.observe(0, 0, true));
}

fn run(device: &ID3D12Device, wanted: &dyn Fn() -> bool, stop: &AtomicBool) -> windows::core::Result<()> {
    let code = super::compile(COUNT, windows::core::s!("main"), windows::core::s!("cs_5_1"))?;
    // SAFETY: plain object creation; the code lives through the calls, the
    // root signature is inside it. Two closed lists, sent in turn, whose
    // objects live until what was sent last has run.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })?;
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
            ..Default::default()
        })?;
        let mut sum: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut sum,
        )?;
        let sum = sum.ok_or_else(windows::core::Error::empty)?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
        let mut lists = Vec::new();
        for _ in 0..2 {
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, &pso)?;
            list.SetComputeRootSignature(&root);
            list.SetComputeRootUnorderedAccessView(0, sum.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.Close()?;
            lists.push(Some(list.cast::<ID3D12CommandList>()?));
        }
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let drain: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let error = || windows::core::Error::from_hresult(E_FAIL);
        if fence.as_raw() == drain.as_raw() { return Err(error()); }
        let slot = QuarantineSlot::reserve_bounded(&QUARANTINE, 8).ok_or_else(error)?;
        let event = CreateEventW(None, false, false, None)?;
        let owners = Owners { device: device.clone(), queue, lists, fence, drain, event,
            armed: std::cell::Cell::new(None), event_uncertain: std::cell::Cell::new(false),
            progress: std::cell::RefCell::new(Progress::default()), _keep: (root, pso, sum, allocator) };
        let mut result = Ok(());
        while !stop.load(Ordering::Relaxed) && result.is_ok() {
            if !wanted() {
                std::thread::sleep(Duration::from_millis(2));
                continue;
            }
            // Observe the actual accepted prefix, including removal and
            // regression checks, before reusing either command list.
            owners.landed();
            let (value, seen, invalid) = {
                let p = owners.progress.borrow();
                (p.accepted, p.observed, p.invalid)
            };
            if invalid || owners.event_uncertain.get() {
                result = Err(error());
                break;
            }
            if value.saturating_sub(seen) >= 2 {
                result = owners.wait(value - 1, 1000);
                continue;
            }
            let Some(next) = owners.progress.borrow_mut().next() else {
                result = Err(error());
                break;
            };
            owners.queue.ExecuteCommandLists(&owners.lists[(value % 2) as usize..][..1]);
            result = owners.queue.Signal(&owners.fence, next);
            if result.is_ok() {
                owners.progress.borrow_mut().accepted = next;
            } else if device.GetDeviceRemovedReason().is_ok() {
                // One independent marker, no replay and no waits on the
                // possibly unsignalled original value.
                owners.progress.borrow_mut().drain_accepted = owners.queue.Signal(&owners.drain, 1).is_ok();
            }
        }
        if result.is_ok() && !owners.landed() {
            let (target, invalid) = {
                let p = owners.progress.borrow();
                (p.accepted, p.invalid)
            };
            if invalid || owners.event_uncertain.get() {
                result = Err(error());
            } else if target != 0 {
                result = owners.wait(target, 1000);
            }
        }
        if !owners.landed() {
            slot.park(owners);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Card memory the CPU maps holds what the CPU wrote, with the card kept
    /// awake meanwhile; the thread ends when it is let go.
    #[test]
    fn mapped_card_memory_is_written_by_the_cpu_and_read_by_the_card() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let awake = start(&host.device, || true);
        assert!(awake.is_some());
        let Some((buffer, data)) = host.mapped_card_buffer(4096, true) else {
            return;
        };
        let (seen, back) = host.shared_buffer(4096).unwrap();
        // SAFETY: mappings of 4096 bytes; a list, a queue and a fence of the
        // test's own, and nothing is read before the copy has run.
        let read = unsafe {
            for i in 0..4096 {
                data.add(i).write((i * 7 + i / 251) as u8);
            }
            let device = &host.device;
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            list.CopyBufferRegion(&seen, 0, &buffer, 0, 4096);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            // No event: returns when the fence is there.
            fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            std::slice::from_raw_parts(back, 4096).to_vec()
        };
        assert!(read.iter().enumerate().all(|(i, &b)| b == (i * 7 + i / 251) as u8));
        drop(awake);
    }
}
