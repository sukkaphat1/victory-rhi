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
        let mut phase = self.0.phase.lock().unwrap_or_else(|e| e.into_inner());
        while *phase == SignalPhase::Pending {
            phase = self.0.changed.wait(phase).unwrap_or_else(|e| e.into_inner());
        }
        *phase == SignalPhase::Landed
    }

    /// Optional pressure callers may still own unrelated original locks.
    /// A timed Condvar wait would block on initial mutex acquisition and
    /// again on reacquisition after timeout. Poll only this exact receipt;
    /// contention, timeout or poison is not evidence of fence completion.
    pub fn wait_until(self, deadline: std::time::Instant) -> bool {
        loop {
            match self.0.phase.try_lock() {
                Ok(phase) => match *phase {
                    SignalPhase::Landed => return true,
                    SignalPhase::Abandoned => return false,
                    SignalPhase::Pending => {}
                },
                Err(std::sync::TryLockError::Poisoned(_)) => return false,
                Err(std::sync::TryLockError::WouldBlock) => {}
            }
            // Preserve the existing completion-before-wait semantics:
            // even an expired deadline admits an immediately observable
            // landed receipt, but never waits for a contended one.
            if std::time::Instant::now() >= deadline { return false; }
            std::thread::yield_now();
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn fence() -> crate::fence::FenceRef {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 1, 0,
            &crate::fence::FENCE_IIDS[0], &mut f), crate::object::S_OK);
        let pin = crate::fence::FenceRef::new(f);
        crate::object::slot::<extern "system" fn(crate::object::This)->u32>(f,0x10)(f);
        pin
    }

    #[test]
    fn b200_bounded_fence_wait_never_blocks_on_held_phase() {
        let fence = fence();
        let producer = SignalProducer::new(&fence, 7);
        let wait = FenceLandingWait(producer.0.clone());
        let held = producer.0.phase.lock().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            tx.send(wait.wait_until(Instant::now()+Duration::from_millis(2))).unwrap();
        });
        // Keep the mutex held until the result is observed. The old
        // blocking path cannot return before release, regardless of its
        // deadline; the generous watchdog avoids a timing-only assertion.
        let result = rx.recv_timeout(Duration::from_secs(2));
        drop(held);
        thread.join().unwrap();
        assert_eq!(result, Ok(false));
        assert_eq!(crate::fence::completed(fence.this()), 1);
        let next = FenceLandingWait(producer.0.clone());
        land_signal(fence, 7, Some(producer));
        assert!(next.wait_until(Instant::now()));
    }

    #[test]
    fn b200_bounded_fence_wait_requires_landed_not_abandoned_or_poisoned() {
        let fence = fence();
        let producer = SignalProducer::new(&fence, 7);
        let wait = FenceLandingWait(producer.0.clone());
        drop(producer);
        assert!(!wait.wait_until(Instant::now()+Duration::from_secs(1)));
        let producer = SignalProducer::new(&fence, 8);
        let wait = FenceLandingWait(producer.0.clone());
        let state = producer.0.clone();
        assert!(std::thread::spawn(move || {
            let _phase = state.phase.lock().unwrap();
            panic!("poison synthetic receipt phase");
        }).join().is_err());
        assert!(!wait.wait_until(Instant::now()+Duration::from_secs(1)));
        assert_eq!(crate::fence::completed(fence.this()), 1);
    }
}
