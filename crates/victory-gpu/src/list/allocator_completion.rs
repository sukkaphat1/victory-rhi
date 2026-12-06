//! The title allocator is distinct from a host list's private allocators.
//! Track its recording epoch and outstanding submissions without draining
//! queues or reporting a queued operation as completed.
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

#[derive(Default)]
struct Counts {
    epoch: u64,
    open: usize,
    // A closed but never admitted recording is not evidence of a
    // completed submission. Keep it in the exact epoch until admission,
    // abandonment, or an ordinary explicit allocator Reset.
    unclaimed: usize,
    translating: usize,
    queued: usize,
    executing: usize,
    // Subset of executing: a synchronous detached occurrence has issued
    // its last signal and completed submission callbacks. This is bounded
    // progress evidence only; the ordinary Reset must still refuse it.
    sync_signalled: usize,
    landing: usize,
    poisoned: bool,
    producer: Option<Producer>,
}

struct ProducerIdentity {
    thread: std::thread::ThreadId,
    list: AtomicUsize,
}

/// One ResetX invocation carries this receipt until its actual reset
/// work returns successfully. It is not published at ResetX admission.
pub(super) struct ProducerResetReceipt(Arc<ProducerIdentity>);
impl ProducerResetReceipt {
    pub(super) fn complete(self, list: usize) -> bool {
        list != 0 && self.0.thread == std::thread::current().id()
            && self.0.list.compare_exchange(0,list,Ordering::AcqRel,Ordering::Acquire).is_ok()
    }
}

struct Producer {
    identity: Arc<ProducerIdentity>,
    consumed: bool,
}

#[derive(Default)]
pub(super) struct Owner {
    counts: Mutex<Counts>,
    changed: Condvar,
}

impl Owner {
    fn lock(&self) -> std::sync::MutexGuard<'_, Counts> {
        self.counts.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(test)]
    pub(super) fn begin(self: &Arc<Self>) -> Recording {
        self.begin_checked(false).expect("valid recording")
    }

    pub(super) fn begin_checked(self: &Arc<Self>, reset_x: bool) -> Option<Recording> {
        let mut state = self.lock();
        if state.poisoned { return None; }
        let producer = if let Some(producer) = &mut state.producer {
            // Only the checked cache helper's ResetX call can consume the
            // popped slot. Ordinary Reset/CreateCommandList, another
            // thread, and a second ResetX must not inherit the claim.
            if !reset_x || producer.consumed || producer.identity.thread != std::thread::current().id() {
                return None;
            }
            producer.consumed = true;
            Some(producer.identity.clone())
        } else { None };
        state.open += 1;
        state.unclaimed += 1;
        self.changed.notify_all();
        Some(Recording {
            owner: self.clone(),
            epoch: state.epoch,
            open: true,
            claim: Claim::Fresh,
            producer,
        })
    }

    /// Reset may wait on independently landing submissions, but never on
    /// a recording, translator or a held/preparing queue job. That job
    /// might need a signal from the very title thread asking for Reset.
    pub(super) fn reset(&self) -> bool {
        let mut state = self.lock();
        loop {
            if state.poisoned || state.producer.is_some()
                || state.open != 0
                || state.translating != 0
                || state.queued != 0
                || state.executing != 0
            {
                return false;
            }
            if state.landing == 0 {
                break;
            }
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        let Some(next) = state.epoch.checked_add(1) else {
            return false;
        };
        state.epoch = next;
        state.unclaimed = 0;
        true
    }
}

/// Opaque identity of an exact recording epoch, independent of reuse of
/// either COM pointer. Merely observing an idle current epoch does not
/// prove retirement: it may still accept a subsequent recording.
#[derive(Clone)]
pub struct AllocatorEpoch {
    owner: Arc<Owner>,
    epoch: u64,
}

impl AllocatorEpoch {
    pub fn same_epoch(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.owner, &other.owner) && self.epoch == other.epoch
    }

    /// A single closed, unclaimed recording on this exact allocator is
    /// the only work preventing completion. Match the actual registered
    /// list, not an address or a fence alone. Nonblocking snapshot only.
    pub fn sole_closed_list(&self, allocator: usize, list: usize) -> bool {
        let Some(owner) = registry().try_lock().ok().and_then(|r| r.get(&allocator)?.upgrade()) else { return false; };
        if !Arc::ptr_eq(&owner, &self.owner) { return false; }
        let Some(cell) = list_registry().try_lock().ok().and_then(|r| r.get(&list)?.upgrade()) else { return false; };
        let Ok(recording) = cell.try_lock() else { return false; };
        let Some(recording) = recording.as_ref() else { return false; };
        if !Arc::ptr_eq(&recording.owner, &owner) || recording.epoch != self.epoch
            || recording.open || !matches!(recording.claim, Claim::Fresh) { return false; }
        owner.counts.try_lock().is_ok_and(|s| s.epoch == self.epoch
            && !s.poisoned && s.producer.is_none() && s.open == 0 && s.unclaimed == 1
            && s.translating == 0 && s.queued == 0 && s.executing == 0 && s.landing == 0)
    }

    /// Combined exact Reset and producer admission. The caller owns the
    /// native slot lock, and must perform an irrevocable native transfer
    /// in claim without exposing this slot as free. False means no title
    /// or owner mutation. No lock is retained across the native list tail.
    pub fn try_retire_reserve(&self, allocator: usize, claim: impl FnOnce() -> bool) -> AllocatorPoolClaim {
        let Ok(registry) = registry().try_lock() else { return AllocatorPoolClaim::Contended; };
        let Some(owner) = registry.get(&allocator).and_then(Weak::upgrade) else { return AllocatorPoolClaim::Refused; };
        if !Arc::ptr_eq(&owner, &self.owner) { return AllocatorPoolClaim::Refused; }
        let Ok(mut state) = owner.counts.try_lock() else { return AllocatorPoolClaim::Contended; };
        if state.epoch != self.epoch || !quiescent(&state) { return AllocatorPoolClaim::Refused; }
        let Some(epoch) = state.epoch.checked_add(1) else { return AllocatorPoolClaim::Refused; };
        let identity = Arc::new(ProducerIdentity { thread: std::thread::current().id(), list: AtomicUsize::new(0) });
        if !claim() { return AllocatorPoolClaim::Contended; }
        state.epoch = epoch;
        state.producer = Some(Producer { identity: identity.clone(), consumed: false });
        owner.changed.notify_all();
        drop(state);
        AllocatorPoolClaim::Reserved(AllocatorProducer {
            owner, address: allocator, epoch, identity, finished: false, _thread: Default::default(),
        })
    }

    /// Nonblocking positive proof only after the actual allocator Reset
    /// advanced the epoch. Contention, current epoch and poison refuse.
    pub fn retired(&self) -> bool {
        self.owner
            .counts
            .try_lock()
            .is_ok_and(|state| !state.poisoned && state.epoch > self.epoch)
    }

    /// A pre-selection probe, not a reservation or completion credit.
    /// The actual retirement below rechecks everything under the same
    /// mutex as submission admission. Never wait on a queue here.
    pub fn ready_to_retire(&self, allocator: usize) -> bool {
        let Some(owner) = registry()
            .try_lock()
            .ok()
            .and_then(|r| r.get(&allocator)?.upgrade())
        else {
            return false;
        };
        Arc::ptr_eq(&owner, &self.owner)
            && owner
                .counts
                .try_lock()
                .is_ok_and(|s| s.epoch == self.epoch && quiescent(&s) && s.epoch < u64::MAX)
    }

    /// Capture a wait obligation only for this exact epoch's independently
    /// landing host flights. Never wait for a held recording, translator,
    /// not-yet-sent submission or unknown owner. This probe is safe under
    /// the original ring lock; the returned ticket must be waited outside
    /// that lock and outside the pool/chain lifetime guards.
    pub fn landing_wait(&self, allocator: usize) -> Option<AllocatorLandingWait> {
        self.capture_wait(allocator, false)
    }

    pub fn bounded_landing_wait(&self, allocator: usize) -> Option<AllocatorLandingWait> {
        self.capture_wait(allocator, true)
    }

    fn capture_wait(&self, allocator: usize, bounded: bool) -> Option<AllocatorLandingWait> {
        let owner = registry().try_lock().ok()?.get(&allocator)?.upgrade()?;
        if !Arc::ptr_eq(&owner, &self.owner) {
            return None;
        }
        let state = owner.counts.try_lock().ok()?;
        if state.epoch != self.epoch || !(if bounded { bounded_landing(&state) } else { only_landing(&state) }) {
            return None;
        }
        Some(AllocatorLandingWait(self.clone(), bounded))
    }

    /// The exact synthetic allocator Reset, only for a current epoch with
    /// no open, unclaimed, translating, queued, executing or landing work.
    /// This is used under the original allocator slot lock before the
    /// caller publishes the completed serial or returns the slot to its pool.
    /// No HRESULT is fabricated and no old recording can admit work after
    /// the epoch transition.
    pub fn try_retire(&self, allocator: usize) -> bool {
        self.try_retire_with(allocator, || true)
    }

    /// Linearize the synthetic reset and actual title free-slot
    /// publication under the same allocator owner lock. The callback
    /// must be a nonblocking publication of the already validated slot,
    /// not an original title call or anything that acquires this owner.
    /// A failed publication after reset poisons the owner; it cannot be
    /// returned as a successful retirement or reused by a stale record.
    pub fn try_retire_with(&self, allocator: usize, publish: impl FnOnce() -> bool) -> bool {
        let Ok(registry) = registry().try_lock() else {
            return false;
        };
        let Some(owner) = registry.get(&allocator).and_then(Weak::upgrade) else {
            return false;
        };
        if !Arc::ptr_eq(&owner, &self.owner) {
            return false;
        }
        let Ok(mut s) = owner.counts.try_lock() else {
            return false;
        };
        if s.epoch != self.epoch || !quiescent(&s) {
            return false;
        }
        let Some(next) = s.epoch.checked_add(1) else {
            return false;
        };
        s.epoch = next;
        let published = publish();
        if !published {
            s.poisoned = true;
        }
        owner.changed.notify_all();
        published
    }
}

/// Exact independent completion obligation, not a slot reservation.
/// Creation and wait recheck the epoch and all non-landing owners. The
/// Condvar shares the mutex that protects completion, so completion before
/// entering the wait cannot lose a wake-up.
pub struct AllocatorLandingWait(AllocatorEpoch, bool);

impl AllocatorLandingWait {
    pub fn wait(self) -> bool {
        if self.1 { return false; } // never promote bounded-only evidence
        self.wait_inner(None)
    }

    /// A title-side pressure assist must never park indefinitely when
    /// ownership of unrelated title locks has not been established.
    /// Timeout is refusal, not completion or a free allocator credit.
    pub fn wait_until(self, deadline: std::time::Instant) -> bool {
        // A timed Condvar wait still blocks to acquire/reacquire the
        // mutex. The original pressure caller has an unknown outer lock
        // set; do not make even that lock acquisition an unbounded wait.
        let owner = &self.0.owner;
        loop {
            if let Ok(state) = owner.counts.try_lock() {
                if state.poisoned || state.epoch < self.0.epoch { return false; }
                if state.epoch > self.0.epoch || quiescent(&state) { return true; }
                if !(if self.1 { bounded_landing(&state) } else { only_landing(&state) }) { return false; }
            }
            if std::time::Instant::now() >= deadline { return false; }
            std::thread::yield_now();
        }
    }

    fn wait_inner(self, deadline: Option<std::time::Instant>) -> bool {
        let owner = &self.0.owner;
        let mut state = owner.lock();
        loop {
            if state.poisoned || state.epoch < self.0.epoch {
                return false;
            }
            if state.epoch > self.0.epoch {
                return true; // Another caller performed the actual reset.
            }
            if quiescent(&state) {
                return true;
            }
            if !only_landing(&state) {
                return false;
            }
            state = if let Some(deadline) = deadline {
                let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
                    return false;
                };
                if remaining.is_zero() { return false; }
                owner.changed.wait_timeout(state, remaining)
                    .unwrap_or_else(|e| e.into_inner()).0
            } else {
                owner.changed.wait(state).unwrap_or_else(|e| e.into_inner())
            };
        }
    }
}

fn only_landing(s: &Counts) -> bool {
    !s.poisoned && s.producer.is_none() && s.open == 0 && s.unclaimed == 0 && s.translating == 0
        && s.queued == 0 && s.executing == 0 && s.landing != 0
}

fn bounded_landing(s: &Counts) -> bool {
    !s.poisoned && s.producer.is_none() && s.open == 0 && s.unclaimed == 0 && s.translating == 0
        && s.queued == 0 && s.executing == s.sync_signalled
        && (s.landing != 0 || s.sync_signalled != 0)
}

fn quiescent(s: &Counts) -> bool {
    !s.poisoned
        && s.producer.is_none()
        && s.open == 0
        && s.unclaimed == 0
        && s.translating == 0
        && s.queued == 0
        && s.executing == 0
        && s.landing == 0
}

pub(super) struct Recording {
    owner: Arc<Owner>,
    epoch: u64,
    open: bool,
    claim: Claim,
    producer: Option<Arc<ProducerIdentity>>,
}

enum Claim {
    Fresh,
    Moved,
    Synchronous {
        replayable: bool,
        last: Weak<Ticket>,
    },
}

impl Recording {
    /// Retain the exact one-use ResetX producer across the actual reset.
    /// The caller may publish its list identity only after success.
    pub(super) fn producer_reset_receipt(&self) -> Option<ProducerResetReceipt> {
        self.producer.as_ref().map(|p| ProducerResetReceipt(p.clone()))
    }
    fn claim_fresh(&mut self) {
        if matches!(self.claim, Claim::Fresh) {
            // The reserved/admitted ticket prevents a concurrent Reset
            // from invalidating this epoch between submit and this update.
            let mut s = self.owner.lock();
            debug_assert_eq!(s.epoch, self.epoch);
            s.unclaimed -= 1;
            self.owner.changed.notify_all();
        }
    }
    fn epoch_for(&self, owner: &Arc<Owner>) -> Option<AllocatorEpoch> {
        if !Arc::ptr_eq(owner, &self.owner) {
            return None;
        }
        let state = owner.counts.try_lock().ok()?;
        if state.poisoned || state.epoch != self.epoch {
            return None;
        }
        Some(AllocatorEpoch {
            owner: owner.clone(),
            epoch: self.epoch,
        })
    }

    pub(super) fn close(&mut self) {
        if self.open {
            self.owner.lock().open -= 1;
            self.open = false;
            self.owner.changed.notify_all();
        }
    }

    pub(super) fn submit(&self) -> Option<Arc<Ticket>> {
        let mut state = self.owner.lock();
        if self.open || self.epoch != state.epoch || state.poisoned || state.producer.is_some() {
            return None;
        }
        state.queued += 1;
        self.owner.changed.notify_all();
        Some(Arc::new(Ticket::queued(self.owner.clone())))
    }

    /// The current host recording is move-only on detachment. Its
    /// descriptor slots and scratch are also retired after execution.
    /// Until replay owns an immutable recording, a second submission
    /// cannot be represented by another ticket for a fresh empty list.
    pub(super) fn claim_submission(&mut self) -> Option<Arc<Ticket>> {
        if !matches!(self.claim, Claim::Fresh) {
            return None;
        }
        let ticket = self.submit()?;
        ticket.accept();
        self.claim_fresh();
        self.claim = Claim::Moved;
        Some(ticket)
    }

    /// Synchronous submissions retain the actual closed host recording.
    /// A second execution is a new obligation, never a second credit for
    /// the previous one. No reuse while the previous execution is pending.
    pub(super) fn claim_synchronous(&mut self, replayable: bool) -> Option<Arc<Ticket>> {
        match &self.claim {
            Claim::Fresh => {}
            Claim::Synchronous {
                replayable: true,
                last,
            } if replayable && last.upgrade().is_none_or(|ticket| ticket.done()) => {}
            _ => return None,
        }
        let ticket = self.submit()?;
        ticket.accept();
        self.claim_fresh();
        self.claim = Claim::Synchronous {
            replayable,
            last: Arc::downgrade(&ticket),
        };
        Some(ticket)
    }

    pub(super) fn retain_synchronous_recording(&self) -> bool {
        matches!(
            self.claim,
            Claim::Synchronous {
                replayable: true,
                ..
            }
        )
    }

    /// A thin translator can still read the original bytes of an abandoned
    /// recording. Its lease follows the recording, not the front wrapper.
    pub(super) fn translating(&self) -> Translation {
        self.owner.lock().translating += 1;
        self.owner.changed.notify_all();
        Translation(self.owner.clone())
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        self.close();
        if matches!(self.claim, Claim::Fresh) {
            let mut s = self.owner.lock();
            // An explicit Reset may already have invalidated this closed
            // unclaimed recording; never debit the new epoch.
            if s.epoch == self.epoch {
                s.unclaimed -= 1;
                self.owner.changed.notify_all();
            }
        }
    }
}

/// A submitted recording may have several wait-cut parts. Each owns its
/// own ticket against the same allocator epoch. Only an unaccepted
/// reservation can be cancelled by dropping it. Losing accepted queued
/// work is a failure too, even if it never reached ExecuteCommandLists.
const RESERVED: u8 = 0;
const QUEUED: u8 = 1;
const EXECUTING: u8 = 2;
const LANDING: u8 = 3;
const DONE: u8 = 4;
const DELEGATED: u8 = 5;
const SYNC_SIGNALLED: u8 = 6;

pub(crate) struct Ticket {
    owner: Arc<Owner>,
    phase: AtomicU8,
    forked: AtomicBool,
}

impl Ticket {
    fn done(&self) -> bool {
        let _state = self.owner.lock();
        self.phase.load(Ordering::Relaxed) == DONE
    }

    fn queued(owner: Arc<Owner>) -> Self {
        Self {
            owner,
            phase: AtomicU8::new(RESERVED),
            forked: AtomicBool::new(false),
        }
    }

    fn accept(&self) {
        let _state = self.owner.lock();
        assert_eq!(self.phase.load(Ordering::Relaxed), RESERVED);
        self.phase.store(QUEUED, Ordering::Relaxed);
    }

    /// Each detached cut has a separate progress state. The parent ticket
    /// covers the interval before all parts are published to the queue.
    pub(super) fn fork(&self) -> Arc<Self> {
        let mut state = self.owner.lock();
        let phase = self.phase.load(Ordering::Relaxed);
        assert!(matches!(phase, RESERVED | QUEUED));
        state.queued += 1;
        self.forked.store(true, Ordering::Relaxed);
        let child = Arc::new(Self::queued(self.owner.clone()));
        child.phase.store(phase, Ordering::Relaxed);
        self.owner.changed.notify_all();
        child
    }

    /// The thin front's admitted job was replaced by its detached pieces.
    /// This is not GPU completion. At least one real child must have been
    /// issued, and each child independently retains its obligation.
    pub(super) fn delegated(&self) -> bool {
        let mut state = self.owner.lock();
        if !matches!(self.phase.load(Ordering::Relaxed), RESERVED | QUEUED)
            || !self.forked.load(Ordering::Relaxed)
        {
            return false;
        }
        state.queued -= 1;
        self.phase.store(DELEGATED, Ordering::Relaxed);
        self.owner.changed.notify_all();
        true
    }

    /// Before any host submission operation, stop treating a drop as a
    /// harmless cancellation. Synchronous and non-relay paths are not
    /// independently waitable by an allocator-reset caller.
    pub(super) fn started(&self) {
        let mut state = self.owner.lock();
        if matches!(self.phase.load(Ordering::Relaxed), RESERVED | QUEUED) {
            self.phase.store(EXECUTING, Ordering::Relaxed);
            state.queued -= 1;
            state.executing += 1;
        }
        self.owner.changed.notify_all();
    }

    /// Called only after successful signal and admission to the independent
    /// relay landing path. A queued or merely preparing part is not waitable.
    pub(super) fn sent_to_relay(&self) {
        let mut state = self.owner.lock();
        if self.phase.load(Ordering::Relaxed) == EXECUTING {
            self.phase.store(LANDING, Ordering::Relaxed);
            state.executing -= 1;
            state.landing += 1;
        }
        self.owner.changed.notify_all();
    }

    /// Only the exact synchronous detached path after its final successful
    /// Signal and callbacks may publish this bounded progress observation.
    /// Keep executing nonzero: an ordinary Reset is not allowed to wait.
    pub(super) fn sync_signalled(&self) {
        let mut state = self.owner.lock();
        if self.phase.load(Ordering::Relaxed) == EXECUTING {
            self.phase.store(SYNC_SIGNALLED, Ordering::Relaxed);
            state.sync_signalled += 1;
        }
        self.owner.changed.notify_all();
    }

    /// The actual host completion path has landed all memory effects.
    pub(super) fn completed(&self) {
        let mut state = self.owner.lock();
        match self.phase.load(Ordering::Relaxed) {
            EXECUTING => state.executing -= 1,
            SYNC_SIGNALLED => {
                state.executing -= 1;
                state.sync_signalled -= 1;
            }
            LANDING => state.landing -= 1,
            // An unused list is not evidence that work completed.
            RESERVED | QUEUED | DONE | DELEGATED => return,
            _ => unreachable!(),
        }
        self.phase.store(DONE, Ordering::Relaxed);
        self.owner.changed.notify_all();
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut state = self.owner.lock();
        match self.phase.load(Ordering::Relaxed) {
            RESERVED => state.queued -= 1,
            QUEUED => {
                state.queued -= 1;
                state.poisoned = true;
            }
            EXECUTING => {
                state.executing -= 1;
                state.poisoned = true;
            }
            SYNC_SIGNALLED => {
                state.executing -= 1;
                state.sync_signalled -= 1;
                state.poisoned = true;
            }
            LANDING => {
                state.landing -= 1;
                state.poisoned = true;
            }
            DONE | DELEGATED => return,
            _ => unreachable!(),
        }
        self.owner.changed.notify_all();
    }
}

pub(super) struct Translation(Arc<Owner>);
impl Drop for Translation {
    fn drop(&mut self) {
        self.0.lock().translating -= 1;
        self.0.changed.notify_all();
    }
}

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ALLOCATOR_COMPLETION").is_some_and(|v| v == "1"))
}

// Only actual objects returned by create_allocator enter this registry.
// Internal thin back-list resets do not dereference a dummy COM pointer.
fn registry() -> &'static Mutex<std::collections::HashMap<usize, Weak<Owner>>> {
    static REGISTRY: std::sync::OnceLock<Mutex<std::collections::HashMap<usize, Weak<Owner>>>> =
        std::sync::OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}

pub(super) fn register(address: usize, owner: &Arc<Owner>) {
    registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(address, Arc::downgrade(owner));
}

pub(super) fn forget(address: usize) {
    registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&address);
}

pub(super) fn lookup(address: usize) -> Option<Arc<Owner>> {
    registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&address)?
        .upgrade()
}

/// Free-pool admission is only an observation of the real synthetic
/// allocator; the title's tagged head CAS transfers the slot ownership.
/// Never use this as completion or a substitute for that CAS.
pub(super) fn pool_idle(address: usize) -> bool {
    let Some(owner) = registry().try_lock().ok().and_then(|r| r.get(&address)?.upgrade()) else {
        return false;
    };
    owner.counts.try_lock().is_ok_and(|s| quiescent(&s) && s.epoch < u64::MAX)
}

/// Actual checked head-CAS result, not a credit or idle observation.
pub enum AllocatorPoolClaim {
    Reserved(AllocatorProducer),
    Contended,
    Refused,
}

/// A one-use producer obligation following the successful original tagged
/// head CAS through the synchronous list reset and provenance publication.
/// It is deliberately not Send: only the original publishing thread may
/// consume it. No owner/registry mutex is held across an original helper.
pub struct AllocatorProducer {
    owner: Arc<Owner>,
    address: usize,
    epoch: u64,
    identity: Arc<ProducerIdentity>,
    finished: bool,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

pub(super) fn reserve_pool(address: usize, claim: impl FnOnce() -> bool) -> AllocatorPoolClaim {
    let Ok(registry) = registry().try_lock() else { return AllocatorPoolClaim::Contended; };
    let Some(owner) = registry.get(&address).and_then(Weak::upgrade) else {
        return AllocatorPoolClaim::Refused;
    };
    let Ok(mut state) = owner.counts.try_lock() else { return AllocatorPoolClaim::Contended; };
    if !quiescent(&state) || state.epoch == u64::MAX { return AllocatorPoolClaim::Refused; }
    // Construct before the real ownership transfer. After a successful
    // CAS there is no fallible allocation or independent idle observation.
    let identity = Arc::new(ProducerIdentity { thread: std::thread::current().id(), list: AtomicUsize::new(0) });
    if !claim() { return AllocatorPoolClaim::Contended; }
    state.producer = Some(Producer { identity: identity.clone(), consumed: false });
    let epoch = state.epoch;
    owner.changed.notify_all();
    drop(state);
    AllocatorPoolClaim::Reserved(AllocatorProducer {
        owner, address, epoch, identity, finished: false, _thread: Default::default(),
    })
}

impl AllocatorProducer {
    /// Complete the direct-retirement native tail without a second
    /// contended registry observation. Only the successful same-thread
    /// ResetX binds this exact list. The caller has returned from the
    /// checked native tail and holds no native ring/slot/ledger mutex.
    pub fn finish_native_tail(mut self, list: usize) -> Option<AllocatorEpoch> {
        let mut state = self.owner.lock();
        if list == 0 || self.identity.list.load(Ordering::Acquire) != list
            || state.poisoned || state.epoch != self.epoch || state.open != 1 || state.unclaimed != 1
            || !state.producer.as_ref().is_some_and(|p| p.consumed && Arc::ptr_eq(&p.identity,&self.identity)) {
            return None;
        }
        state.producer=None;
        self.owner.changed.notify_all();
        self.finished=true;
        Some(AllocatorEpoch { owner:self.owner.clone(), epoch:self.epoch })
    }
    /// Validate the actual registered list after ResetX. Merely naming
    /// another list of the same allocator/epoch is insufficient.
    pub fn recording_epoch(&self, list: usize) -> Option<AllocatorEpoch> {
        let registry = registry().try_lock().ok()?;
        let owner = registry.get(&self.address)?.upgrade()?;
        if !Arc::ptr_eq(&owner, &self.owner) { return None; }
        let cell = list_registry().try_lock().ok()?.get(&list)?.upgrade()?;
        let recording = cell.try_lock().ok()?;
        let recording = recording.as_ref()?;
        let state = owner.counts.try_lock().ok()?;
        if !self.matches(recording, &state) { return None; }
        Some(AllocatorEpoch { owner: owner.clone(), epoch: self.epoch })
    }

    fn matches(&self, recording: &Recording, state: &Counts) -> bool {
        !state.poisoned && state.epoch == self.epoch
            && state.producer.as_ref().is_some_and(|p| p.consumed && Arc::ptr_eq(&p.identity, &self.identity))
            && Arc::ptr_eq(&recording.owner, &self.owner)
            && recording.epoch == self.epoch && recording.open
            && matches!(recording.claim, Claim::Fresh)
            && recording.producer.as_ref().is_some_and(|p| Arc::ptr_eq(p, &self.identity))
    }

    /// Called only after the exact chain stamp was published. Transfer
    /// the producer obligation to the real open recording. All other
    /// owners continue to be tracked by the existing counts.
    pub fn finish(mut self, list: usize) -> bool {
        let success = (|| {
            let registry = registry().try_lock().ok()?;
            let owner = registry.get(&self.address)?.upgrade()?;
            if !Arc::ptr_eq(&owner, &self.owner) { return None; }
            let cell = list_registry().try_lock().ok()?.get(&list)?.upgrade()?;
            let recording = cell.try_lock().ok()?;
            let mut state = owner.counts.try_lock().ok()?;
            if !self.matches(recording.as_ref()?, &state) { return None; }
            state.producer = None;
            owner.changed.notify_all();
            Some(())
        })().is_some();
        self.finished = success;
        success
    }
}

impl Drop for AllocatorProducer {
    fn drop(&mut self) {
        if self.finished { return; }
        // No rollback of the original head CAS and no fabricated free
        // slot. A lost producer is terminal for this allocator.
        let mut state = self.owner.lock();
        if state.producer.as_ref().is_some_and(|p| Arc::ptr_eq(&p.identity, &self.identity)) {
            state.poisoned = true;
            state.producer = None;
            self.owner.changed.notify_all();
        }
    }
}

// Store weak handles to the actual title list's recording, not a raw
// dereference of an arbitrary COM address. Reset changes the recording in
// the same cell; final list release removes the registry entry.
pub(super) type RecordingCell = Arc<Mutex<Option<Recording>>>;
type ListRegistry = Mutex<std::collections::HashMap<usize, Weak<Mutex<Option<Recording>>>>>;
fn list_registry() -> &'static ListRegistry {
    static LISTS: std::sync::OnceLock<ListRegistry> = std::sync::OnceLock::new();
    LISTS.get_or_init(Default::default)
}

pub(super) fn register_list(address: usize, recording: &RecordingCell) {
    list_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(address, Arc::downgrade(recording));
}

pub(super) fn forget_list(address: usize) {
    list_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&address);
}

/// Both identities must still be live and name the same actual recording.
/// Locks are taken one at a time, and none of them may block the renderer.
pub(super) fn capture_epoch(allocator: usize, list: usize) -> Option<AllocatorEpoch> {
    let owner = registry().try_lock().ok()?.get(&allocator)?.upgrade()?;
    let cell = list_registry().try_lock().ok()?.get(&list)?.upgrade()?;
    let recording = cell.try_lock().ok()?;
    recording.as_ref()?.epoch_for(&owner)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b183_free_pool_native_tail_receipt_transfers_current_epoch_without_reset() {
        use std::sync::atomic::{AtomicU64,Ordering::*};
        let owner=Arc::new(Owner::default());
        let address=0xb18301;
        let list=0xb18311;
        register(address,&owner);
        let prior=owner.begin();
        let epoch=prior.epoch_for(&owner).unwrap();
        drop(prior);
        let head=AtomicU64::new(0x100000000);
        let AllocatorPoolClaim::Reserved(producer)=reserve_pool(address,||
            head.compare_exchange(0x100000000,0x200000001,AcqRel,Acquire).is_ok())
            else { panic!("ordinary free slot must reserve"); };
        assert!(!epoch.retired()); // native pool retirement already reset it
        assert!(!owner.reset());
        let recording=owner.begin_checked(true).unwrap();
        assert!(recording.producer_reset_receipt().unwrap().complete(list));
        let actual=producer.finish_native_tail(list).unwrap();
        assert!(actual.same_epoch(&epoch));
        assert!(!actual.ready_to_retire(address));
        assert_eq!(head.load(Acquire),0x200000001);
        drop(recording);
        assert!(actual.ready_to_retire(address));
        forget(address);
    }

    #[test]
    fn b181_exact_closed_epoch_completes_into_one_new_native_producer() {
        use std::sync::atomic::{AtomicU64,Ordering::*};
        let owner=Arc::new(Owner::default());
        let address=0xb18101;
        let list=0xb18111;
        register(address,&owner);
        let old=Arc::new(Mutex::new(Some(owner.begin())));
        register_list(list,&old);
        let epoch=capture_epoch(address,list).unwrap();
        assert!(!epoch.sole_closed_list(address,list));
        old.lock().unwrap().as_mut().unwrap().close();
        assert!(epoch.sole_closed_list(address,list));
        assert!(!epoch.sole_closed_list(address,list+1));
        let held=owner.begin();
        assert!(!epoch.sole_closed_list(address,list));
        drop(held);
        assert!(epoch.sole_closed_list(address,list));
        assert!(matches!(epoch.try_retire_reserve(address,||panic!("unclaimed")),AllocatorPoolClaim::Refused));
        let ticket=old.lock().unwrap().as_mut().unwrap().claim_submission().unwrap();
        assert!(!epoch.sole_closed_list(address,list));
        assert!(matches!(epoch.try_retire_reserve(address,||panic!("queued")),AllocatorPoolClaim::Refused));
        ticket.started();
        ticket.sent_to_relay();
        assert!(matches!(epoch.try_retire_reserve(address,||panic!("landing")),AllocatorPoolClaim::Refused));
        ticket.completed();
        let head=AtomicU64::new(0xffffffff00000002);
        assert!(matches!(epoch.try_retire_reserve(address,||false),AllocatorPoolClaim::Contended));
        assert!(epoch.ready_to_retire(address));
        let AllocatorPoolClaim::Reserved(producer)=epoch.try_retire_reserve(address,|| {
            assert!(owner.counts.try_lock().is_err());
            head.compare_exchange(0xffffffff00000002,2,AcqRel,Acquire).is_ok()
        }) else { panic!("completed source must reserve"); };
        assert_eq!(head.load(Acquire),2); // empty, never published the selected slot
        assert!(epoch.retired());
        assert!(!pool_idle(address));
        assert!(matches!(epoch.try_retire_reserve(address,||panic!("stale epoch")),AllocatorPoolClaim::Refused));
        assert!(old.lock().unwrap().as_mut().unwrap().claim_synchronous(true).is_none());
        let next=owner.begin_checked(true).unwrap();
        assert!(next.producer_reset_receipt().unwrap().complete(list+1));
        assert!(!next.producer_reset_receipt().unwrap().complete(list+2));
        let new=producer.finish_native_tail(list+1).unwrap();
        assert!(!new.same_epoch(&epoch));
        assert!(!new.ready_to_retire(address));
        assert!(!epoch.try_retire(address)); // old node cannot release the new owner
        drop(next);
        assert!(new.ready_to_retire(address));
        forget_list(list);
        forget(address);
    }

    #[test]
    fn b181_native_tail_cannot_finish_unbound_or_wrong_reset_list() {
        for (address,bound) in [(0xb18102,false),(0xb18103,true)] {
            let owner=Arc::new(Owner::default());
            register(address,&owner);
            let old=owner.begin();
            let epoch=old.epoch_for(&owner).unwrap();
            drop(old);
            let AllocatorPoolClaim::Reserved(producer)=epoch.try_retire_reserve(address,||true)
                else { panic!("reserve"); };
            let next=owner.begin_checked(true).unwrap();
            if bound { assert!(next.producer_reset_receipt().unwrap().complete(address+1)); }
            assert!(producer.finish_native_tail(address+2).is_none());
            assert!(!owner.reset());
            assert!(!pool_idle(address));
            drop(next);
            forget(address);
        }
    }

    #[test]
    fn b153_free_head_claim_is_atomic_and_consumed_by_exact_reset_x() {
        use std::sync::atomic::{AtomicU64, Ordering::*};
        let owner = Arc::new(Owner::default());
        let address = 0x15301;
        register(address, &owner);
        let head = AtomicU64::new(0x100000000);
        let AllocatorPoolClaim::Reserved(producer) = reserve_pool(address, || {
            assert!(owner.counts.try_lock().is_err());
            assert!(registry().try_lock().is_err());
            head.compare_exchange(0x100000000, 0x200000001, AcqRel, Acquire).is_ok()
        }) else { panic!("real CAS must reserve"); };
        assert_eq!(head.load(Acquire), 0x200000001);
        assert!(!pool_idle(address));
        assert!(!owner.reset());
        assert!(owner.begin_checked(false).is_none());
        std::thread::scope(|s| {
            assert!(s.spawn(|| owner.begin_checked(true).is_none()).join().unwrap());
        });
        assert!(matches!(reserve_pool(address, || panic!("duplicate head claim")), AllocatorPoolClaim::Refused));
        let cell = Arc::new(Mutex::new(Some(owner.begin_checked(true).unwrap())));
        register_list(0x15311, &cell);
        assert!(owner.begin_checked(true).is_none());
        assert!(producer.recording_epoch(0x15312).is_none());
        let epoch = producer.recording_epoch(0x15311).unwrap();
        assert!(!epoch.ready_to_retire(address));
        assert!(producer.finish(0x15311));
        assert!(capture_epoch(address, 0x15311).unwrap().same_epoch(&epoch));
        assert!(!pool_idle(address));
        drop(cell);
        assert!(epoch.try_retire(address));
        forget_list(0x15311);
        forget(address);
    }

    #[test]
    fn b153_failed_cas_and_busy_owner_never_create_producer() {
        let owner = Arc::new(Owner::default());
        let address = 0x15302;
        register(address, &owner);
        assert!(matches!(reserve_pool(address, || false), AllocatorPoolClaim::Contended));
        assert!(pool_idle(address));
        {
            let state = owner.lock();
            assert!(matches!(reserve_pool(address, || panic!("contended owner")), AllocatorPoolClaim::Contended));
            assert!(state.producer.is_none());
        }
        let mut recording = owner.begin();
        assert!(matches!(reserve_pool(address, || panic!("open owner")), AllocatorPoolClaim::Refused));
        recording.close();
        assert!(matches!(reserve_pool(address, || panic!("unclaimed owner")), AllocatorPoolClaim::Refused));
        let ticket = recording.claim_submission().unwrap();
        assert!(matches!(reserve_pool(address, || panic!("queued owner")), AllocatorPoolClaim::Refused));
        ticket.started();
        ticket.sent_to_relay();
        assert!(matches!(reserve_pool(address, || panic!("landing owner")), AllocatorPoolClaim::Refused));
        ticket.completed();
        assert!(pool_idle(address));
        forget(address);
    }

    #[test]
    fn b153_lost_or_wrong_producer_never_returns_free_slot() {
        for (address, list, wrong) in [(0x15303, 0x15313, false), (0x15304, 0x15314, true)] {
            let owner = Arc::new(Owner::default());
            register(address, &owner);
            let AllocatorPoolClaim::Reserved(producer) = reserve_pool(address, || true)
                else { panic!("reserve"); };
            if wrong {
                let cell = Arc::new(Mutex::new(Some(owner.begin_checked(true).unwrap())));
                register_list(list, &cell);
                assert!(producer.recording_epoch(list).is_some());
                assert!(!producer.finish(list + 1));
                drop(cell);
                forget_list(list);
            } else { drop(producer); }
            assert!(!pool_idle(address));
            assert!(!owner.reset());
            assert!(owner.begin_checked(true).is_none());
            assert!(matches!(reserve_pool(address, || panic!("poisoned producer")), AllocatorPoolClaim::Refused));
            forget(address);
        }
    }

    #[test]
    fn b151_allocator_reset_and_slot_publication_share_owner_transaction() {
        let owner = Arc::new(Owner::default());
        let addr = 0x15101;
        register(addr, &owner);
        let mut recording = owner.begin();
        let epoch = recording.epoch_for(&owner).unwrap();
        assert!(!epoch.try_retire_with(addr, || panic!("open recording")));
        recording.close();
        assert!(!epoch.try_retire_with(addr, || panic!("unclaimed recording")));
        let ticket = recording.claim_submission().unwrap();
        assert!(!epoch.try_retire_with(addr, || panic!("queued recording")));
        ticket.started();
        ticket.sent_to_relay();
        ticket.completed();
        assert!(epoch.try_retire_with(addr, || {
            assert!(owner.counts.try_lock().is_err());
            assert!(registry().try_lock().is_err());
            true
        }));
        assert!(epoch.retired());
        assert!(pool_idle(addr));
        assert!(!epoch.try_retire_with(addr, || panic!("old epoch")));
        forget(addr);
    }

    #[test]
    fn b151_failed_allocator_slot_publication_poisoned_not_reusable() {
        let owner = Arc::new(Owner::default());
        let addr = 0x15102;
        register(addr, &owner);
        let recording = owner.begin();
        let epoch = recording.epoch_for(&owner).unwrap();
        drop(recording);
        assert!(!epoch.try_retire_with(addr, || false));
        assert!(!epoch.retired());
        assert!(!pool_idle(addr));
        assert!(!owner.reset());
        forget(addr);
    }

    #[test]
    fn pressure51_completion_before_sleep_cannot_lose_wakeup() {
        let owner = Arc::new(Owner::default());
        register(0x5101, &owner);
        let mut recording = owner.begin();
        let epoch = recording.epoch_for(&owner).unwrap();
        recording.close();
        let ticket = recording.claim_submission().unwrap();
        assert!(epoch.landing_wait(0x5101).is_none());
        ticket.started();
        assert!(epoch.landing_wait(0x5101).is_none());
        ticket.sent_to_relay();
        let wait = epoch.landing_wait(0x5101).unwrap();
        ticket.completed();
        assert!(wait.wait());
        assert!(epoch.ready_to_retire(0x5101));
        assert!(epoch.try_retire(0x5101));
        assert!(epoch.retired());
        forget(0x5101);
    }

    #[test]
    fn pressure51_exact_owner_waits_until_all_its_landing_parts_finish() {
        use std::sync::mpsc;
        use std::time::Duration;
        let owner = Arc::new(Owner::default());
        let other = Arc::new(Owner::default());
        register(0x5102, &owner);
        register(0x5103, &other);
        let mut recording = owner.begin();
        let epoch = recording.epoch_for(&owner).unwrap();
        recording.close();
        let first = recording.claim_submission().unwrap();
        let second = first.fork();
        first.started();
        first.sent_to_relay();
        assert!(epoch.landing_wait(0x5102).is_none()); // held tail
        second.started();
        second.sent_to_relay();
        assert!(epoch.landing_wait(0x5103).is_none()); // wrong owner
        let wait = epoch.landing_wait(0x5102).unwrap();
        let (tx, rx) = mpsc::channel();
        let thread = std::thread::spawn(move || tx.send(wait.wait()).unwrap());
        let mut unrelated = other.begin();
        unrelated.close();
        let held = unrelated.claim_submission().unwrap();
        first.completed();
        assert!(rx.recv_timeout(Duration::from_millis(20)).is_err());
        second.completed();
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), true);
        thread.join().unwrap();
        assert!(epoch.ready_to_retire(0x5102));
        assert!(!other.reset()); // unrelated held work stays held
        drop(held);
        forget(0x5102);
        forget(0x5103);
    }

    #[test]
    fn b145_bounded_landing_timeout_does_not_retire_pending_epoch() {
        use std::time::{Duration, Instant};
        let owner = Arc::new(Owner::default());
        let addr = 0x5145;
        register(addr, &owner);
        let mut recording = owner.begin();
        let epoch = recording.epoch_for(&owner).unwrap();
        recording.close();
        let ticket = recording.claim_submission().unwrap();
        ticket.started();
        ticket.sent_to_relay();
        let wait = epoch.landing_wait(addr).unwrap();
        assert!(!wait.wait_until(Instant::now() + Duration::from_millis(1)));
        assert!(!epoch.try_retire(addr));
        let next = epoch.landing_wait(addr).unwrap();
        ticket.completed();
        assert!(next.wait_until(Instant::now()));
        assert!(epoch.try_retire(addr));
        forget(addr);
    }

    #[test]
    fn b148_sync_signal_is_bounded_only_until_real_landing() {
        use std::time::Instant;
        let owner = Arc::new(Owner::default());
        let addr = 0x5148;
        register(addr, &owner);
        let mut recording = owner.begin();
        let epoch = recording.epoch_for(&owner).unwrap();
        recording.close();
        let ticket = recording.claim_submission().unwrap();
        assert!(epoch.bounded_landing_wait(addr).is_none());
        ticket.started();
        assert!(epoch.bounded_landing_wait(addr).is_none());
        ticket.sync_signalled();
        ticket.sync_signalled(); // same occurrence cannot publish twice
        assert!(epoch.landing_wait(addr).is_none());
        assert!(!owner.reset());
        assert!(!epoch.try_retire(addr));
        assert!(!epoch.bounded_landing_wait(addr).unwrap().wait());
        let wait = epoch.bounded_landing_wait(addr).unwrap();
        let held = owner.lock();
        assert!(!wait.wait_until(Instant::now())); // no mutex wait
        drop(held);
        let wait = epoch.bounded_landing_wait(addr).unwrap();
        ticket.completed();
        assert!(wait.wait_until(Instant::now()));
        assert!(epoch.try_retire(addr));
        forget(addr);
    }

    #[test]
    fn b148_sync_signal_never_hides_held_or_lost_work() {
        let owner = Arc::new(Owner::default());
        let addr = 0x5149;
        register(addr, &owner);
        let mut recording = owner.begin();
        let epoch = recording.epoch_for(&owner).unwrap();
        recording.close();
        let first = recording.claim_submission().unwrap();
        let second = first.fork();
        first.started();
        first.sync_signalled();
        assert!(epoch.bounded_landing_wait(addr).is_none());
        second.started();
        assert!(epoch.bounded_landing_wait(addr).is_none());
        second.sync_signalled();
        let wait = epoch.bounded_landing_wait(addr).unwrap();
        first.completed();
        drop(second);
        assert!(!wait.wait_until(std::time::Instant::now()));
        assert!(!epoch.try_retire(addr));
        forget(addr);
    }

    #[test]
    fn pressure51_lost_flight_and_new_held_work_refuse_wait() {
        for lose in [false, true] {
            let addr = if lose { 0x5104 } else { 0x5105 };
            let owner = Arc::new(Owner::default());
            register(addr, &owner);
            let mut recording = owner.begin();
            let epoch = recording.epoch_for(&owner).unwrap();
            recording.close();
            let ticket = recording.claim_submission().unwrap();
            ticket.started();
            ticket.sent_to_relay();
            let wait = epoch.landing_wait(addr).unwrap();
            if lose {
                drop(ticket);
                assert!(!wait.wait());
                assert!(!epoch.try_retire(addr));
            } else {
                let open = owner.begin();
                assert!(!wait.wait());
                ticket.completed();
                assert!(!epoch.ready_to_retire(addr));
                drop(open);
                assert!(epoch.ready_to_retire(addr));
            }
            forget(addr);
        }
    }

    #[test]
    fn pressure51_old_wait_does_not_name_reused_allocator_address() {
        let owner = Arc::new(Owner::default());
        register(0x5106, &owner);
        let mut recording = owner.begin();
        let epoch = recording.epoch_for(&owner).unwrap();
        recording.close();
        let ticket = recording.claim_submission().unwrap();
        ticket.started();
        ticket.sent_to_relay();
        let wait = epoch.landing_wait(0x5106).unwrap();
        forget(0x5106);
        let replacement = Arc::new(Owner::default());
        register(0x5106, &replacement);
        assert!(epoch.landing_wait(0x5106).is_none());
        ticket.completed();
        assert!(wait.wait()); // old owner really completed, not replacement
        assert!(!epoch.try_retire(0x5106));
        forget(0x5106);
    }

    #[test]
    fn serial40_retirement_needs_exact_current_epoch_and_real_completion() {
        let owner = Arc::new(Owner::default());
        let other = Arc::new(Owner::default());
        register(0x4001, &owner);
        register(0x4002, &other);
        let mut recording = owner.begin();
        let epoch = recording.epoch_for(&owner).unwrap();
        assert!(!epoch.try_retire(0x4001));
        recording.close();
        assert!(!epoch.ready_to_retire(0x4001)); // closed, not admitted
        let ticket = recording.claim_submission().unwrap();
        assert!(!epoch.try_retire(0x4001)); // accepted but held
        ticket.started();
        assert!(!epoch.try_retire(0x4001));
        ticket.sent_to_relay();
        assert!(!epoch.try_retire(0x4001));
        ticket.completed();
        assert!(epoch.ready_to_retire(0x4001));
        assert!(!epoch.try_retire(0x4002));
        let lock = owner.lock();
        assert!(!epoch.try_retire(0x4001)); // no wait on owner mutex
        drop(lock);
        assert!(epoch.try_retire(0x4001));
        assert!(epoch.retired());
        assert!(!epoch.try_retire(0x4001));
        assert!(recording.claim_synchronous(true).is_none());
        let mut next = owner.begin();
        let new_epoch = next.epoch_for(&owner).unwrap();
        next.close();
        assert!(!new_epoch.ready_to_retire(0x4001));
        drop(next); // genuine abandonment
        assert!(new_epoch.try_retire(0x4001));
        forget(0x4001);
        forget(0x4002);
    }

    #[test]
    fn serial40_old_abandonment_cannot_debit_new_epoch() {
        let owner = Arc::new(Owner::default());
        register(0x4003, &owner);
        let mut old = owner.begin();
        old.close();
        assert!(owner.reset());
        let mut next = owner.begin();
        next.close();
        let epoch = next.epoch_for(&owner).unwrap();
        drop(old);
        assert!(!epoch.try_retire(0x4003));
        let ticket = next.claim_submission().unwrap();
        drop(ticket); // admitted but lost, poison
        assert!(!epoch.try_retire(0x4003));
        forget(0x4003);
    }

    #[test]
    fn serial38_epoch_requires_exact_live_list_and_completed_reset() {
        let owner = Arc::new(Owner::default());
        let other = Arc::new(Owner::default());
        let cell = Arc::new(Mutex::new(Some(owner.begin())));
        register(0x3801, &owner);
        register(0x3802, &other);
        register_list(0x3803, &cell);
        let stamp = capture_epoch(0x3801, 0x3803).unwrap();
        assert!(stamp.same_epoch(&capture_epoch(0x3801, 0x3803).unwrap()));
        assert!(capture_epoch(0x3802, 0x3803).is_none());
        assert!(capture_epoch(0x3801, 0x3804).is_none());
        let mut recording = cell.lock().unwrap();
        assert!(capture_epoch(0x3801, 0x3803).is_none()); // no lock wait
        recording.as_mut().unwrap().close();
        let ticket = recording.as_mut().unwrap().claim_submission().unwrap();
        drop(recording);
        assert!(!stamp.retired());
        ticket.started();
        ticket.completed();
        assert!(!stamp.retired()); // idle is not retired
        assert!(owner.reset());
        assert!(stamp.retired());
        assert!(capture_epoch(0x3801, 0x3803).is_none()); // old recording
        *cell.lock().unwrap() = Some(owner.begin());
        let next = capture_epoch(0x3801, 0x3803).unwrap();
        assert!(!stamp.same_epoch(&next));
        assert!(!next.retired());
        forget(0x3801);
        register(0x3801, &other);
        assert!(capture_epoch(0x3801, 0x3803).is_none()); // COM ABA
        forget_list(0x3803);
        forget(0x3801);
        forget(0x3802);
    }

    #[test]
    fn serial38_lost_work_and_contended_owner_never_retired() {
        let owner = Arc::new(Owner::default());
        let mut recording = owner.begin();
        let stamp = recording.epoch_for(&owner).unwrap();
        recording.close();
        let ticket = recording.claim_submission().unwrap();
        drop(ticket); // admitted work lost
        assert!(!owner.reset());
        assert!(!stamp.retired());
        let locked = owner.lock();
        assert!(!stamp.retired());
        drop(locked);
    }

    #[test]
    fn allocator34_abandon_and_epoch_invalidate() {
        let owner = Arc::new(Owner::default());
        let mut recording = owner.begin();
        assert!(!owner.reset());
        assert!(recording.submit().is_none());
        recording.close();
        assert!(owner.reset());
        assert!(recording.submit().is_none());
        let open = owner.begin();
        drop(open);
        assert!(owner.reset());
    }

    #[test]
    fn allocator34_cut_and_repeated_submissions() {
        let owner = Arc::new(Owner::default());
        let mut recording = owner.begin();
        recording.close();
        let first = recording.submit().unwrap();
        let cut = first.fork();
        let repeated = recording.submit().unwrap();
        drop(recording);
        drop(first);
        assert!(!owner.reset());
        drop(repeated);
        assert!(!owner.reset());
        drop(cut);
        assert!(owner.reset());
    }

    #[test]
    fn allocator34_independent_owner_and_address_reuse() {
        let old = Arc::new(Owner::default());
        let new = Arc::new(Owner::default());
        let address = 0x1234;
        register(address, &old);
        let selected = lookup(address).unwrap();
        assert!(Arc::ptr_eq(&selected, &old));
        let mut recording = old.begin();
        recording.close();
        let queued = recording.submit().unwrap();
        drop(recording);
        forget(address);
        assert!(lookup(address).is_none());
        register(address, &new);
        assert!(Arc::ptr_eq(&lookup(address).unwrap(), &new));
        assert!(new.reset());
        assert!(!old.reset());
        drop(queued);
        assert!(old.reset());
        forget(address);
    }

    #[test]
    fn allocator34_abandoned_translation_retains_old_epoch() {
        let owner = Arc::new(Owner::default());
        let recording = owner.begin();
        let translator = recording.translating();
        drop(recording);
        assert!(!owner.reset());
        drop(translator);
        assert!(owner.reset());
    }

    #[test]
    fn allocator34_held_cut_refuses_wait_even_with_landing_part() {
        let owner = Arc::new(Owner::default());
        let mut recording = owner.begin();
        recording.close();
        let first = recording.submit().unwrap();
        let held = first.fork();
        first.started();
        first.sent_to_relay();
        assert!(!owner.reset());
        drop(held);
        first.completed();
        drop(first);
        assert!(owner.reset());
    }

    #[test]
    fn allocator34_reset_waits_for_only_its_independent_landing() {
        let owner = Arc::new(Owner::default());
        let other = Arc::new(Owner::default());
        let mut recording = owner.begin();
        recording.close();
        let flight = recording.submit().unwrap();
        flight.started();
        flight.sent_to_relay();
        let mut unrelated = other.begin();
        unrelated.close();
        let held = unrelated.submit().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let waiting = owner.clone();
        let worker = std::thread::spawn(move || {
            tx.send(waiting.reset()).unwrap();
        });
        assert!(
            rx.recv_timeout(std::time::Duration::from_millis(20))
                .is_err()
        );
        flight.completed();
        drop(flight);
        assert!(rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap());
        worker.join().unwrap();
        assert!(!other.reset());
        drop(held);
    }

    #[test]
    fn allocator34_lost_submitted_ticket_is_not_completion() {
        let owner = Arc::new(Owner::default());
        let mut recording = owner.begin();
        recording.close();
        // Unsubmitted abandoned work is cancellable.
        drop(recording.submit().unwrap());
        let flight = recording.submit().unwrap();
        flight.started();
        assert!(!owner.reset());
        drop(flight); // Lost without host completion.
        assert!(!owner.reset());
        assert!(recording.submit().is_none());
    }

    #[test]
    fn allocator34_nonrelay_completion_never_waits_or_fakes_success() {
        let owner = Arc::new(Owner::default());
        let mut recording = owner.begin();
        recording.close();
        let flight = recording.submit().unwrap();
        flight.started();
        assert!(!owner.reset());
        flight.completed();
        assert!(owner.reset());
        // Releasing an already completed ticket cannot affect a new epoch.
        let mut next = owner.begin();
        next.close();
        let active = next.submit().unwrap();
        drop(flight);
        assert!(!owner.reset());
        drop(active);
        assert!(owner.reset());
    }

    #[test]
    fn allocator37_move_only_recording_cannot_claim_empty_replay() {
        let owner = Arc::new(Owner::default());
        let mut recording = owner.begin();
        assert!(recording.claim_submission().is_none());
        recording.close();
        let first = recording.claim_submission().unwrap();
        assert!(recording.claim_submission().is_none());
        first.started();
        first.completed();
        drop(first);
        assert!(recording.claim_submission().is_none());
        assert!(owner.reset());
        let mut new = owner.begin();
        new.close();
        assert!(new.claim_submission().is_some());
    }

    #[test]
    fn allocator37_lost_accepted_queued_work_is_not_cancellation() {
        let owner = Arc::new(Owner::default());
        let mut recording = owner.begin();
        recording.close();
        drop(recording.submit().unwrap());
        let admitted = recording.claim_submission().unwrap();
        assert!(!owner.reset());
        // An accidental completion callback before a host send is not
        // proof and does not clear the queued obligation.
        admitted.completed();
        assert!(!owner.reset());
        // Queue destruction or a missing host must not turn submitted
        // work into a successful idle epoch.
        drop(admitted);
        assert!(!owner.reset());
    }

    #[test]
    fn allocator37_thin_delegation_keeps_all_accepted_children() {
        let owner = Arc::new(Owner::default());
        let mut recording = owner.begin();
        recording.close();
        let parent = recording.claim_submission().unwrap();
        assert!(!parent.delegated());
        let first = parent.fork();
        let second = parent.fork();
        assert!(parent.delegated());
        drop(parent);
        first.started();
        first.completed();
        drop(first);
        assert!(!owner.reset());
        second.started();
        second.completed();
        drop(second);
        assert!(owner.reset());
    }

    #[test]
    fn allocator37_delegated_child_loss_poisoned() {
        let owner = Arc::new(Owner::default());
        let mut recording = owner.begin();
        recording.close();
        let parent = recording.claim_submission().unwrap();
        let child = parent.fork();
        assert!(parent.delegated());
        drop(parent);
        drop(child);
        assert!(!owner.reset());
    }

    #[test]
    fn allocator38_sync_reexecution_requires_exact_previous_completion() {
        let owner = Arc::new(Owner::default());
        let mut recording = owner.begin();
        recording.close();
        let first = recording.claim_synchronous(true).unwrap();
        assert!(recording.retain_synchronous_recording());
        assert!(recording.claim_synchronous(true).is_none());
        first.started();
        assert!(recording.claim_synchronous(true).is_none());
        first.completed();
        let second = recording.claim_synchronous(true).unwrap();
        assert!(!owner.reset());
        second.started();
        // Completing the old ticket again must not credit the new run.
        first.completed();
        assert!(!owner.reset());
        second.completed();
        assert!(owner.reset());
        assert!(recording.claim_synchronous(true).is_none());
    }

    #[test]
    fn allocator38_replay_refuses_one_shot_moved_and_lost_work() {
        for mode in 0..3 {
            let owner = Arc::new(Owner::default());
            let mut recording = owner.begin();
            recording.close();
            let ticket = match mode {
                0 => recording.claim_synchronous(false).unwrap(),
                1 => recording.claim_submission().unwrap(),
                _ => recording.claim_synchronous(true).unwrap(),
            };
            if mode != 2 {
                ticket.started();
                ticket.completed();
            }
            drop(ticket);
            assert!(recording.claim_synchronous(true).is_none());
            assert!(recording.claim_submission().is_none());
            assert_eq!(owner.reset(), mode != 2);
        }
    }
}
