//! Exact deferred title-queue signal ownership and relay admission.
use super::{Late, LATE_STATS, LINE_MOVED, RELAY_MOVED, late, line, relay};
use std::sync::{Mutex, atomic::Ordering};

/// Deferred title signals are independent progress obligations only after
/// they have entered the actual relay landing line. A queue job that has
/// not been admitted (or is held at a wait) never creates this receipt.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SignalPhase { Pending, Landed, Abandoned }

struct SignalState {
    fence: crate::fence::FenceRef,
    value: u64,
    phase: Mutex<SignalPhase>,
    changed: std::sync::Condvar,
}

type SignalRegistry = Mutex<Vec<std::sync::Weak<SignalState>>>;
static SIGNALS: SignalRegistry = Mutex::new(Vec::new());

pub(super) struct SignalProducer(std::sync::Arc<SignalState>);
impl SignalProducer {
    pub(super) fn new(fence: &crate::fence::FenceRef, value: u64) -> Self {
        let state = std::sync::Arc::new(SignalState {
            fence: fence.clone(), value, phase: Mutex::new(SignalPhase::Pending),
            changed: std::sync::Condvar::new(),
        });
        let mut all = SIGNALS.lock().unwrap_or_else(|e| e.into_inner());
        all.retain(|s| s.strong_count() != 0);
        all.push(std::sync::Arc::downgrade(&state));
        Self(state)
    }
    fn finish(&self) {
        let mut phase = self.0.phase.lock().unwrap_or_else(|e| e.into_inner());
        if *phase == SignalPhase::Pending {
            *phase = SignalPhase::Landed;
            self.0.changed.notify_all();
        }
    }
}
impl Drop for SignalProducer {
    fn drop(&mut self) {
        let mut phase = self.0.phase.lock().unwrap_or_else(|e| e.into_inner());
        if *phase == SignalPhase::Pending {
            *phase = SignalPhase::Abandoned;
            self.0.changed.notify_all();
            drop(phase);
            // A lost accepted producer must wake the consumer to fail
            // closed, not silently strand its exact queue successors.
            crate::queue::landing_moved();
        }
    }
}

/// Holds the exact live fence and one actual deferred signal, not the
/// queue or a raw address that could later name a replacement fence.
pub struct FenceLandingWait(std::sync::Arc<SignalState>);
impl FenceLandingWait {
    pub(crate) fn outcome(&self) -> Option<bool> {
        match *self.0.phase.lock().unwrap_or_else(|e| e.into_inner()) {
            SignalPhase::Pending => None,
            SignalPhase::Landed => Some(true),
            SignalPhase::Abandoned => Some(false),
        }
    }
    #[cfg(test)]
    pub(crate) fn landed(&self) -> bool {
        self.outcome() == Some(true)
    }
    pub fn wait(self) -> bool {
        self.wait_inner(None)
    }
    pub fn wait_until(self, deadline: std::time::Instant) -> bool {
        self.wait_inner(Some(deadline))
    }
    fn wait_inner(self, deadline: Option<std::time::Instant>) -> bool {
        let mut phase = self.0.phase.lock().unwrap_or_else(|e| e.into_inner());
        while *phase == SignalPhase::Pending {
            phase = if let Some(deadline) = deadline {
                let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
                    return false;
                };
                if remaining.is_zero() { return false; }
                self.0.changed.wait_timeout(phase, remaining)
                    .unwrap_or_else(|e| e.into_inner()).0
            } else {
                self.0.changed.wait(phase).unwrap_or_else(|e| e.into_inner())
            };
        }
        *phase == SignalPhase::Landed
    }
}

/// Nonblocking snapshot of an actual relay-admitted signal, including
/// signals already taken by the landing thread. Callers must recheck
/// their original fence/token and allocation generation after the wait.
/// Never dereferences a caller-supplied fence address.
pub fn pending_fence_landing(
    fence: usize,
    meets: impl Fn(u64) -> bool,
) -> Option<FenceLandingWait> {
    if fence == 0 { return None; }
    let registry = SIGNALS.try_lock().ok()?;
    registry.iter().filter_map(std::sync::Weak::upgrade)
        .find(|s| s.fence.this() as usize == fence && meets(s.value)
            && s.phase.try_lock().is_ok_and(|p| *p == SignalPhase::Pending))
        .map(FenceLandingWait)
}

pub(super) fn land_signal(fence: crate::fence::FenceRef, value: u64, receipt: Option<SignalProducer>) {
    crate::fence::set(fence.this(), value);
    if let Some(receipt) = receipt {
        // Publish only after the exact fence value and event wakeups.
        receipt.finish();
    }
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    enqueue_signal(fence, value, false).is_some()
}

/// Return the exact relay-accepted signal, not a numerical fence proxy.
/// Non-relay signals cannot promise independent landing progress.
pub(crate) fn late_signal_for_queue(fence: &crate::fence::FenceRef, value: u64) -> Option<FenceLandingWait> {
    if !relay() { return None; }
    enqueue_signal(fence.this() as usize, value, true).flatten()
}

fn enqueue_signal(fence: usize, value: u64, exact: bool) -> Option<Option<FenceLandingWait>> {
    if !late() { return None; }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return None;
    }
    let fence = crate::fence::FenceRef::new(fence as crate::object::This);
    // Reserve before registration. Once the receipt is visible the
    // real signal must be in the line before the relay can consume it.
    line.line.reserve(1);
    let receipt = (relay() && (exact || crate::queue::strict_wait_evidence()))
        .then(|| SignalProducer::new(&fence, value));
    let wait = receipt.as_ref().map(|producer| FenceLandingWait(producer.0.clone()));
    line.line.push(Late::Signal(fence, value, receipt));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    Some(wait)
}

#[cfg(test)]
pub(crate) fn test_signal_receipt(fence: &crate::fence::FenceRef, value: u64) -> (FenceLandingWait, impl FnOnce()) {
    let producer = SignalProducer::new(fence, value);
    let receipt = FenceLandingWait(producer.0.clone());
    let pin = fence.clone();
    (receipt, move || land_signal(pin, value, Some(producer)))
}
