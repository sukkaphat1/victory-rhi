//! Submissions prepared and sent by a thread of ours, in order, instead of by
//! the thread of the title that submits them (`VICTORY_ASYNC_SUBMIT=1`).
//!
//! The idea and the argument are fxceless/victory-fork's, commit f85101b6
//! (GPL-3.0-or-later, as this): a profile had the title's render thread inside
//! `queue::execute` for 202 of 292 ms of a frame while its recording threads
//! and the card stood idle, and the title does nothing with the result of that
//! work: it only has to be done before the lists run, in order. (Here, at
//! 77-79 ms a frame: 58 ms of it in the submit calls, the card idle for 37 ms
//! behind them.) What differs from that commit: one line for all queues, kept
//! in the order of the title's calls; the present stands in it too; nobody but
//! our thread runs what is in it.
//!
//! With the switch a submission's lists are taken from the title's lists (as
//! they are for every flight, `crate::list::detach`) and put in the [`Lane`],
//! with what they wait for, the queues' fence waits and signals, and the
//! presents. [`Lane::serve`], on a thread of ours, takes from it whatever is
//! free to run, the oldest first; within a queue the order is the title's,
//! always. What tells the title that work is done (fence values,
//! bottom-of-pipe writes) is told by the flights as before, when the card has
//! run them: later than the title's call by more than before, never earlier.
//!
//! What the title may do between its submit call and the moment our thread
//! prepares the lists, and why that is all right:
//!
//! - Reset or release the lists and allocators: their host sides, upload
//!   memory and draw state were taken out of them.
//! - Write upload memory, descriptors, constants for later lists: those of
//!   lists submitted are the card's to read until a fence behind them is
//!   reached, on the console as here; no fence behind them is reached before
//!   the lists have run ([`signal`] goes into the line behind them).
//! - Signal, wait, present on the queue: in the line behind them.
//! - Write a fence or a value in memory by the CPU: at once; our thread looks
//!   at what it stands at again ([`wake`], and every millisecond).
//! - Map pages (`CopyPageMappingsBatchX`): at once, as before, where the lists
//!   on the card may be reading them too; the bytes of uploads were read when
//!   the lists were recorded.
//! - Ask for something that has to see earlier submissions done (a read-back,
//!   a fence waited for without an event): [`drain`] first.
//! - Release a texture or a view's memory: what is retired waits for what is
//!   in the line too ([`queued`]).
//!
//! The line is bounded: a present returns when the one before it was shown
//! ([`frames_most`]), and a submission when at most [`runs_most`] are in the
//! line.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, AcqRel, Relaxed, Release}};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::{This, WaitingPin};

/// One thing in the line: what it stands at, if it does, and what it does.
pub(super) trait Work: Send {
    /// What has to be met before it goes.
    type Ask;
    fn ask(&self) -> Option<Self::Ask>;
    fn met(ask: &Self::Ask) -> bool;
    /// Whether it is a present: everything before it goes first, met or not.
    fn shows(&self) -> bool;
    /// Whether it is a submission.
    fn runs(&self) -> bool;
    /// Whether it stands for other work, which takes its place in the line
    /// once it is free to go ([`Work::unfold`]).
    fn folded(&self) -> bool {
        false
    }
    fn unfold(self) -> Vec<Self>
    where
        Self: Sized,
    {
        vec![self]
    }
    /// Waits until a folded one is free to go.
    fn settle(_: &Self::Ask) {}
    /// Takes `next`, what its queue was given behind it, along to be done with
    /// it; or gives it back. Whether it is a submission that was taken.
    fn take_along(&mut self, next: Self) -> Result<bool, Self>
    where
        Self: Sized,
    {
        Err(next)
    }
    /// Whether the consumer may even inspect/unfold a following entry
    /// before this one issues.
    fn may_join(&self) -> bool { true }
    /// Does it. `forced`: its wait was not met.
    fn go(self, forced: bool);
    /// A mark taken when an entry that runs is put in the line (by the thread
    /// that puts it, before the line's lock): the round of the heaps' records
    /// begun after that (`crate::heap_marks`). 0: none.
    fn mark_now() -> u64 {
        0
    }
    /// A mark taken when a wait goes or is taken along (on our thread): a
    /// round that begins after.
    fn mark_later() -> u64 {
        0
    }
    /// Whether what its queue has behind this wait may have been written
    /// only just before the wait was met (by the CPU, which writes, then
    /// meets the wait): it was met in memory. A wait met by a bottom-of-pipe
    /// write of a flight or of the submission it is taken along with is the
    /// card's order, not the CPU's.
    fn raises(&self) -> bool {
        true
    }
    /// Told just before [`Work::go`] of a submission: the highest mark of
    /// what it is made of and of the waits its queue went past.
    fn marked(&mut self, _mark: u64) {}
}

struct Entry<W> {
    number: u64,
    queue: usize,
    what: W,
    /// [`Work::mark_now`] when it was put in the line.
    mark: u64,
}

struct State<W> {
    /// In the order of the title's calls, whatever queue they were made on.
    items: VecDeque<Entry<W>>,
    /// The number the next entry gets.
    next: u64,
    /// The queue whose entry is being done now (it is no longer in `items`;
    /// what that queue is given stays behind it all the same).
    running: Option<usize>,
    /// A caller-driven consumer owns the lane, not its mutex, while
    /// executing jobs. Reentrant wakeups request another pass.
    manual_active: bool,
    /// Exact live caller recording identities presently being detached.
    /// Claimed atomically with the strict reservation; no lock is retained
    /// while the caller moves the actual recording owners.
    captures: Vec<usize>,
    /// A lost admitted payload is fatal even if an earlier wait would
    /// otherwise keep its reservation from becoming the queue head.
    terminal: Option<&'static str>,
    /// Times a look at the line was asked for, and the last of them that a
    /// whole look has followed.
    asked: u64,
    served: u64,
    /// Presents and submissions in the line or being done.
    presents: usize,
    runs: usize,
    /// Per queue, the highest [`Work::mark_later`] of the waits it went past:
    /// what is behind a wait may have been written only before the wait was
    /// met, not before it was put in the line.
    floors: Vec<(usize, u64)>,
}

impl<W> State<W> {
    fn floor(&self, queue: usize) -> u64 {
        self.floors.iter().find(|f| f.0 == queue).map_or(0, |f| f.1)
    }

    fn raise(&mut self, queue: usize, mark: u64) {
        match self.floors.iter_mut().find(|f| f.0 == queue) {
            Some(f) => f.1 = f.1.max(mark),
            None => self.floors.push((queue, mark)),
        }
    }
}

/// See the module's text.
pub(super) struct Lane<W: Work> {
    state: Mutex<State<W>>,
    /// Something to look at.
    work: Condvar,
    /// Something was done, or a look at the line ended.
    moved: Condvar,
}

impl<W: Work> Lane<W> {
    pub(super) const fn new() -> Self {
        Lane {
            state: Mutex::new(State {
                items: VecDeque::new(),
                next: 0,
                running: None,
                manual_active: false,
                captures: Vec::new(),
                terminal: None,
                asked: 0,
                served: 0,
                presents: 0,
                runs: 0,
                floors: Vec::new(),
            }),
            work: Condvar::new(),
            moved: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(state: &mut State<W>, queue: usize, what: W, mark: u64) {
        state.presents += usize::from(what.shows());
        state.runs += usize::from(what.runs());
        let number = state.next;
        state.next += 1;
        state.items.push_back(Entry { number, queue, what, mark });
    }

    /// Adds to the end of the line, and has it looked at.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) {
        let what: Vec<W> = what.into_iter().collect();
        let mark = if what.iter().any(W::runs) { W::mark_now() } else { 0 };
        let mut state = self.lock();
        for what in what {
            Self::put(&mut state, queue, what, mark);
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        let mut state = self.lock();
        if always || state.running == Some(queue) || state.items.iter().any(|e| e.queue == queue) {
            Self::put(&mut state, queue, what, 0);
        } else {
            now();
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Has the line looked at: something an entry stands at may have moved.
    pub(super) fn wake(&self) {
        let mut state = self.lock();
        if state.items.is_empty() {
            return;
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Waits until everything in the line that is free to run has been done
    /// (what comes in after this call may not be).
    pub(super) fn drain(&self) {
        let folded: Vec<W::Ask> =
            self.lock().items.iter().filter(|e| e.what.folded()).filter_map(|e| e.what.ask()).collect();
        folded.iter().for_each(W::settle);
        let mut state = self.lock();
        if state.items.is_empty() && state.running.is_none() {
            return;
        }
        state.asked += 1;
        let ticket = state.asked;
        self.work.notify_one();
        while state.served < ticket {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` presents are in the line.
    pub(super) fn wait_presents(&self, most: usize) {
        let mut state = self.lock();
        while state.presents > most {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Strict waits may deliberately keep a present blocked. Backpressure
    /// cannot demand an operation that the caller has not yet supplied.
    fn wait_ready_presents(&self, most: usize) {
        let mut state = self.lock();
        while state.presents > most && state.served < state.asked {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` submissions are in the line, or what is
    /// left of it stands at something.
    pub(super) fn wait_runs(&self, most: usize) {
        let mut state = self.lock();
        while state.runs > most && state.served < state.asked {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Looks at the line for as long as the process runs.
    fn serve(&self) -> ! {
        loop {
            let (asked, limit) = {
                let mut state = self.lock();
                while state.asked == state.served {
                    if state.items.is_empty() {
                        state = self.work.wait(state).unwrap_or_else(|e| e.into_inner());
                    } else {
                        // It stands at something the CPU may write without
                        // a call of ours.
                        let (back, out) =
                            self.work.wait_timeout(state, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner());
                        state = back;
                        if out.timed_out() {
                            break;
                        }
                    }
                }
                (state.asked, state.next)
            };
            self.look(limit);
            let mut state = self.lock();
            state.served = state.served.max(asked);
            drop(state);
            self.moved.notify_all();
        }
    }

    /// Does what is free to run of the entries before number `limit`.
    pub(super) fn look(&self, limit: u64) {
        while self.step(limit) {}
    }

    /// The strict synchronous consumer uses the same queue ordering as
    /// the background consumer. Never wait for another caller to finish:
    /// it may be inside a host callback that reenters this very lane.
    fn look_manual(&self) {
        let mut state = self.lock();
        state.asked += 1;
        if state.manual_active { return; }
        state.manual_active = true;
        let _consumer = NoInline::enter();
        loop {
            let (asked, limit) = (state.asked, state.next);
            drop(state);
            self.look(limit);
            state = self.lock();
            state.served = state.served.max(asked);
            if state.asked == asked {
                state.manual_active = false;
                drop(state);
                self.moved.notify_all();
                return;
            }
        }
    }

    /// The parts of `entry`, which stands for them, in place `at`.
    fn insert_parts(state: &mut State<W>, at: usize, number: u64, queue: usize,
        runs: usize, shows: bool, mark: u64, parts: Vec<W>) {
        state.runs -= runs;
        state.runs += parts.iter().filter(|p| p.runs()).count();
        state.presents -= usize::from(shows);
        state.presents += parts.iter().filter(|p| p.shows()).count();
        for (i, what) in parts.into_iter().enumerate() {
            state.items.insert(at + i, Entry { number, queue, what, mark });
        }
    }

    /// Does one entry: the oldest that is the first of its queue and free to
    /// run. Whether there was one. Only one thread calls this.
    fn step(&self, limit: u64) -> bool {
        // Each queue's first entry, oldest first.
        let mut heads: Vec<(u64, usize, Option<W::Ask>, bool)> = Vec::new();
        // Whether one of them stands for others not known yet.
        let mut folded = false;
        {
            let state = self.lock();
            if let Some(reason) = state.terminal {
                drop(state);
                crate::host::fail(format_args!("{reason}"));
            }
            for e in state.items.iter().take_while(|e| e.number < limit) {
                if !heads.iter().any(|h| h.1 == e.queue) {
                    heads.push((e.number, e.queue, e.what.ask(), e.what.shows()));
                    folded |= e.what.folded();
                }
            }
        }
        let Some(&(first, ..)) = heads.first() else {
            return false;
        };
        let ready = heads.iter().find(|(number, _, ask, shows)| match ask {
            Some(ask) => W::met(ask),
            // A present comes behind everything given before it.
            None => !shows || *number == first || !super::forces(),
        });
        let (number, forced) = match ready {
            Some(head) => (head.0, false),
            None => {
                // Nothing is free to run. With a present in the line the
                // oldest goes on regardless: a wait is not kept across
                // frames (`super::present`). (Not while there is work whose
                // parts are not known: it may be what is waited for.)
                if folded {
                    return false;
                }
                let state = self.lock();
                if !super::forces() || !state.items.iter().any(|e| e.number < limit && e.what.shows()) {
                    return false;
                }
                (first, true)
            }
        };
        let mut entry = {
            let mut state = self.lock();
            let Some(at) = state.items.iter().position(|e| e.number == number) else {
                return false;
            };
            let Some(entry) = state.items.remove(at) else {
                return false;
            };
            state.running = Some(entry.queue);
            entry
        };
        let (shows, mut runs) = (entry.what.shows(), usize::from(entry.what.runs()));
        // The highest mark of what it is made of (`crate::heap_marks`).
        let mut mark = entry.mark;
        if entry.what.ask().is_some() && !entry.what.folded() && entry.what.raises() {
            // A wait that goes: what its queue has behind it was written
            // before it was met, which is now at the latest.
            let later = W::mark_later();
            self.lock().raise(entry.queue, later);
        }
        if entry.what.folded() {
            // Its parts take its place: behind everything before it, before
            // everything after it (they share its number; the first of them
            // is found first).
            let began = Instant::now();
            let (number, queue, mark) = (entry.number, entry.queue, entry.mark);
            // Keep running set while translating or moving recording
            // ownership, but release the lane mutex before doing that work.
            let parts = entry.what.unfold();
            STATS[UNFOLDING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            let mut state = self.lock();
            let at = state.items.iter().position(|e| e.number >= number).unwrap_or(state.items.len());
            Self::insert_parts(&mut state, at, number, queue, runs, shows, mark, parts);
            state.running = None;
            drop(state);
            self.moved.notify_all();
            return true;
        }
        // What follows it in its queue, if that can go with it. (Nobody else
        // takes anything out, and what comes in goes to the end.)
        while runs > 0 && !forced && entry.what.may_join() {
            let next = {
                let mut state = self.lock();
                let at = state.items.iter().position(|e| e.queue == entry.queue && e.number < limit);
                at.and_then(|at| Some((at, state.items.remove(at)?)))
            };
            let Some((at, next)) = next else {
                break;
            };
            // (Back where it was: parts of one submission share a number.)
            if next.what.folded() {
                let free = next.what.ask().is_none_or(|ask| W::met(&ask));
                if free {
                    let began = Instant::now();
                    let (number, queue, mark, runs, shows) = (next.number, next.queue, next.mark, usize::from(next.what.runs()), next.what.shows());
                    let parts = next.what.unfold();
                    STATS[UNFOLDING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
                    Self::insert_parts(&mut self.lock(), at, number, queue, runs, shows, mark, parts);
                    continue;
                }
                self.lock().items.insert(at, next);
                break;
            }
            let Entry { number, queue, what, mark: theirs } = next;
            let waits = what.ask().is_some() && what.raises();
            match entry.what.take_along(what) {
                Ok(run) => {
                    runs += usize::from(run);
                    mark = mark.max(theirs);
                    if waits {
                        let later = W::mark_later();
                        self.lock().raise(queue, later);
                    }
                }
                Err(what) => {
                    self.lock().items.insert(at, Entry { number, queue, what, mark: theirs });
                    break;
                }
            }
        }
        if runs > 0 {
            let floor = self.lock().floor(entry.queue);
            entry.what.marked(mark.max(floor));
        }
        entry.what.go(forced);
        {
            let mut state = self.lock();
            state.running = None;
            state.presents -= usize::from(shows);
            state.runs -= runs;
        }
        self.moved.notify_all();
        true
    }
}

type Recordings = std::sync::Arc<[std::sync::Arc<crate::list::thin::Recording>]>;

/// The exact strict call accepted before detaching its recordings.
/// The unique capture token transfers through the reservation/translation
/// to the consumer. An absent outcome is not a successful empty call.
pub(super) struct AcceptedSubmission {
    queue: usize,
    expected: usize,
    outcome: OnceLock<AcceptedOutcome>,
}

pub(super) enum AcceptedOutcome {
    NoWork,
    Native(crate::host::Landing),
}

impl AcceptedSubmission {
    pub(super) fn queue(&self) -> usize { self.queue }
    pub(super) fn outcome(&self) -> Option<&AcceptedOutcome> { self.outcome.get() }
}

struct AcceptedCapture(Arc<AcceptedSubmission>);
struct AcceptedRun(Arc<AcceptedSubmission>, Option<CutPart>);

/// Owned only by the validated run tokens of one cut call. No waits,
/// queue positions or unrelated submissions can fill this accumulator.
struct CutProgress {
    total: usize,
    receipts: Mutex<Vec<crate::host::Landing>>,
}
struct CutPart {
    index: usize,
    progress: Arc<CutProgress>,
}

fn all_owners_named(owners: usize, order: &[usize]) -> bool {
    let mut named = vec![false; owners];
    for &i in order {
        let Some(owner) = named.get_mut(i) else { return false; };
        *owner = true;
    }
    named.into_iter().all(|named| named)
}

/// The prefix has one occurrence per nonnull input. The suffix counts
/// come from the actual per-input append in detach_parts, not from the
/// number of waits or the number of resulting queue jobs.
fn exact_cut_capture(expected: usize, lists: &[This], first: usize,
    counts: &[usize], runs: &[(usize, &[usize])]) -> bool {
    if expected == 0 || first >= lists.len()
        || lists.iter().filter(|l| !l.is_null()).count() != expected
        || counts.len() != lists.len() - first {
        return false;
    }
    let suffix = if first > 0 {
        let Some(((owners, order), suffix)) = runs.split_first() else { return false; };
        let prefix_count = lists[..first].iter().filter(|l| !l.is_null()).count();
        if order.len() != prefix_count || !all_owners_named(*owners, order) {
            return false;
        }
        suffix
    } else { runs };
    if counts.iter().zip(&lists[first..]).any(|(&count, list)| (count == 0) != list.is_null())
        || suffix.is_empty()
        || suffix.iter().any(|(owners, order)| order.is_empty() || !all_owners_named(*owners, order)) {
        return false;
    }
    let pieces = counts.iter().try_fold(0usize, |sum, count| sum.checked_add(*count));
    let orders = suffix.iter().try_fold(0usize, |sum, (_, order)| sum.checked_add(order.len()));
    match (pieces, orders) {
        (Some(pieces), Some(orders)) => pieces != 0 && pieces == orders,
        _ => false,
    }
}

impl AcceptedCapture {
    fn new(queue: usize, expected: usize) -> Self {
        Self(Arc::new(AcceptedSubmission { queue, expected, outcome: OnceLock::new() }))
    }

    fn validates(&self, nonnull: usize, owners: usize, order: &[usize]) -> bool {
        if nonnull != self.0.expected || order.len() != nonnull || owners > nonnull {
            return false;
        }
        all_owners_named(owners, order)
    }

    fn captured(self, nonnull: usize, owners: usize, order: &[usize]) -> Result<AcceptedRun, &'static str> {
        if !self.validates(nonnull, owners, order) {
            return Err("accepted uncut submission lost captured occurrences");
        }
        Ok(AcceptedRun(self.0, None))
    }

    fn captured_cut(self, lists: &[This], first: usize, counts: &[usize],
        runs: &[(usize, &[usize])]) -> Result<Vec<AcceptedRun>, &'static str> {
        if !exact_cut_capture(self.0.expected, lists, first, counts, runs) {
            return Err("accepted cut submission lost original occurrences");
        }
        let total = runs.iter().filter(|(_, order)| !order.is_empty()).count();
        let progress = Arc::new(CutProgress { total, receipts: Mutex::new(Vec::with_capacity(total)) });
        Ok((0..total).map(|index| AcceptedRun(self.0.clone(),
            Some(CutPart { index, progress: progress.clone() }))).collect())
    }
}

impl AcceptedRun {
    fn finish(self, queue: &WaitingPin, receipt: Option<crate::host::Landing>) -> Result<(), &'static str> {
        if self.0.queue != queue.key() { return Err("accepted submission changed queue identity"); }
        if let Some(part) = self.1 {
            let receipt = receipt.ok_or("accepted cut part lost its native receipt")?;
            let all = {
                let mut receipts = part.progress.receipts.lock().unwrap_or_else(|e| e.into_inner());
                if part.index != receipts.len() || part.index >= part.progress.total {
                    return Err("accepted cut parts completed out of order");
                }
                receipts.push(receipt.clone());
                if receipts.len() == part.progress.total {
                    Some(crate::host::LandingReceipt::ordered(&receipts)
                        .ok_or("accepted cut parts lost ordered native occurrence identity")?)
                } else { None }
            };
            if let Some(all) = all {
                self.0.outcome.set(AcceptedOutcome::Native(all))
                    .map_err(|_| "accepted submission completed twice")?;
                queue.record_accepted_landing(self.0);
            } else {
                // Strict successors still wait on this exact issued
                // receipt. The whole call is not yet a pending predecessor
                // because its remaining runs must be allowed to issue.
                queue.record_landing(Some(receipt));
            }
            return Ok(());
        }
        let outcome = match (self.0.expected, receipt) {
            (0, None) => AcceptedOutcome::NoWork,
            (0, Some(_)) => return Err("empty accepted submission unexpectedly issued native work"),
            (_, Some(receipt)) => AcceptedOutcome::Native(receipt),
            (_, None) => return Err("nonempty accepted submission lost its native receipt"),
        };
        self.0.outcome.set(outcome).map_err(|_| "accepted submission completed twice")?;
        queue.record_accepted_landing(self.0);
        Ok(())
    }
}

/// Validate the complete transfer at the existing reservation boundary.
/// A cut call transfers one token per nonempty run, in original order.
fn valid_run_transfer(identity: Option<&Arc<AcceptedSubmission>>, runs: &[&AcceptedRun]) -> bool {
    if runs.is_empty() { return true; }
    if runs.iter().any(|run| identity.is_none_or(|call| !Arc::ptr_eq(call, &run.0))) {
        return false;
    }
    match &runs[0].1 {
        None => runs.len() == 1,
        Some(first) => first.progress.total == runs.len()
            && runs.iter().enumerate().all(|(index, run)| run.1.as_ref().is_some_and(|part|
                part.index == index && Arc::ptr_eq(&part.progress, &first.progress))),
    }
}

enum Reservation {
    Capturing(Option<Arc<AcceptedSubmission>>),
    Ready(Vec<Job>, Option<AcceptedRun>),
    Consumed,
    Abandoned,
}
type ReservedJobs = Arc<Mutex<Reservation>>;

impl Reservation {
    fn ready_to_consume(&self) -> bool {
        // Abandonment is a terminal failure at this exact queue position,
        // not an empty successful submission. Do not silently hang.
        matches!(self, Self::Ready(..) | Self::Abandoned)
    }

    fn take(&mut self) -> Result<(Vec<Job>, Option<AcceptedRun>), &'static str> {
        match std::mem::replace(self, Self::Consumed) {
            Self::Ready(jobs, empty) => Ok((jobs, empty)),
            other => {
                let reason = match other {
                    Self::Capturing(_) => "strict queue reservation still capturing",
                    Self::Abandoned => "strict queue reservation abandoned before publication",
                    Self::Consumed => "strict queue reservation consumed twice",
                    Self::Ready(..) => unreachable!(),
                };
                *self = other;
                Err(reason)
            }
        }
    }
}

/// What the title's queues put in the line.
enum Job {
    /// A queue call has been admitted, but its exact detached owners are
    /// still being prepared. Later calls must not pass this slot.
    Reserved(WaitingPin, ReservedJobs, bool),
    /// The queue waits for the fence (its address) to reach the value.
    Wait(WaitingPin, crate::fence::FenceRef, u64),
    /// A part of a submission to the queue (its address) waits for a memory
    /// value.
    Value(WaitingPin, crate::list::ValueWait),
    /// A submission, or a part of one: the lists' host sides and the order
    /// they run in.
    Run(WaitingPin, Vec<crate::list::Detached>, Vec<usize>, Option<AcceptedRun>),
    /// A submission whose lists are being translated ([`crate::list::thin`]):
    /// the parts of it are known when they are.
    Lists(WaitingPin, Recordings, Vec<Option<crate::list::AllocatorTicket>>, Option<AcceptedCapture>),
    /// Parts taken along with a submission ([`crate::host::joins`]): where they
    /// begin in the order, and the signals given behind them.
    Joined(WaitingPin, Vec<crate::list::Detached>, Vec<usize>, Vec<usize>, Vec<(crate::fence::FenceRef, u64)>),
    /// A signal of the queue's.
    Signal(WaitingPin, crate::fence::FenceRef, u64),
    /// Strict signals publish only after all earlier exact native receipts
    /// on this title queue have landed.
    StrictSignal(WaitingPin, crate::fence::FenceRef, u64),
    /// A frame is shown: the base texture (and optional overlay plane) and the states their lists leave them in.
    Present(
        WaitingPin,
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        super::Shown,
    ),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever put it
// in the line and then, once it is taken out, by our thread alone (the flights
// it becomes are handed to other threads the same way).
unsafe impl Send for Job {}

enum Ask {
    Reserved(ReservedJobs),
    Wait(WaitingPin, crate::fence::FenceRef, u64),
    Value(WaitingPin, crate::list::ValueWait),
    Landing(WaitingPin),
    Signals(WaitingPin),
    SignalAdmission(WaitingPin),
    Lists(WaitingPin, Recordings, bool),
}

impl Job {
    fn ask_for(&self, strict: bool) -> Option<Ask> {
        match self {
            Job::Reserved(_, slot, _) => Some(Ask::Reserved(slot.clone())),
            Job::Wait(queue, fence, value) => Some(Ask::Wait(queue.clone(),fence.clone(), *value)),
            Job::Value(queue, wait) => Some(Ask::Value(queue.clone(),*wait)),
            Job::Lists(queue, lists, ..) => Some(Ask::Lists(queue.clone(), lists.clone(), strict)),
            Job::Present(queue,..) if strict => Some(Ask::Landing(queue.clone())),
            Job::StrictSignal(queue,..) => Some(Ask::SignalAdmission(queue.clone())),
            Job::Run(queue,..) | Job::Joined(queue,..) if strict =>
                Some(Ask::Landing(queue.clone())),
            _ => None,
        }
    }
}

impl Work for Job {
    type Ask = Ask;

    fn ask(&self) -> Option<Ask> { self.ask_for(super::strict_wait_evidence()) }

    fn folded(&self) -> bool {
        matches!(self, Job::Lists(..) | Job::Reserved(..))
    }

    fn unfold(self) -> Vec<Self> {
        if let Job::Reserved(queue, slot, _) = self {
            let jobs = { slot.lock().unwrap_or_else(|e| e.into_inner()).take() };
            let (jobs, empty) = jobs.unwrap_or_else(|reason| crate::host::fail(format_args!("{reason}")));
            if let Some(empty) = empty {
                if !jobs.is_empty() || empty.0.expected != 0 {
                    crate::host::fail(format_args!("invalid empty accepted reservation"));
                }
                empty.finish(&queue, None).unwrap_or_else(|reason| crate::host::fail(format_args!("{reason}")));
            }
            let count = jobs.iter().filter(|job| job.runs() || job.shows()).count() as u64;
            QUEUED.fetch_add(count, AcqRel);
            QUEUED.fetch_sub(1, AcqRel);
            return jobs;
        }
        let Job::Lists(queue, recordings, tickets, accepted) = self else {
            return vec![self];
        };
        let lists: Vec<This> = recordings.iter().map(|r| r.back()).collect();
        for (&list, ticket) in lists.iter().zip(tickets) {
            crate::list::transfer_allocator_ticket(list, ticket);
        }
        let mut jobs = jobs_of(&queue, &lists, accepted);
        for &list in &lists {
            crate::list::clear_allocator_transfer(list);
        }
        // The front may reset as soon as the recording is submitted. Keep
        // resource owners in each detached part, not in the reusable wrapper.
        let resources = crate::list::thin::submission_resources(&recordings);
        for job in &mut jobs {
            if let Job::Run(_, lists, ..) = job {
                for list in lists {
                    list.keep_thin_resources(resources.clone());
                }
            }
        }
        // It stood for one submission not begun.
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        QUEUED.fetch_add(runs, AcqRel);
        QUEUED.fetch_sub(1, AcqRel);
        STATS[RUNS].fetch_add(runs, Relaxed);
        jobs
    }

    fn settle(ask: &Ask) {
        if let Ask::Lists(_, recordings, _) = ask {
            recordings.iter().for_each(|r| r.wait());
        }
    }

    fn mark_now() -> u64 {
        if crate::heap_marks::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn mark_later() -> u64 {
        // (Asked for now: the round runs while the line does what is before
        // the part behind the wait.)
        if crate::heap_marks::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn raises(&self) -> bool {
        if super::strict_wait_evidence() && !matches!(self, Job::Wait(..) | Job::Value(..)) {
            return false;
        }
        // (Without the switch no mark is taken: the memory is not read.)
        if !crate::heap_marks::on() {
            return true;
        }
        match self {
            Job::Value(_, wait) => wait.met(),
            _ => true,
        }
    }

    fn marked(&mut self, mark: u64) {
        crate::heap_marks::set_mark(mark);
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            Ask::Reserved(slot) => slot.lock().unwrap_or_else(|e| e.into_inner()).ready_to_consume(),
            Ask::Wait(queue,fence, value) => queue.prior_landed() && crate::fence::completed(fence.this()) >= *value,
            Ask::Value(queue,wait) => queue.prior_landed() && super::value_met(wait),
            Ask::Landing(queue)=>super::queue(queue.0).prior_landed_for(true),
            Ask::Signals(queue) => queue.prior_signals_landed(),
            Ask::SignalAdmission(queue) => queue.prior_signals_landed()
                && ((crate::host::relay() && crate::host::late())
                    || super::queue(queue.0).prior_landed_for(true)),
            Ask::Lists(queue, recordings, strict) => super::queue(queue.0).prior_landed_for(*strict) && recordings.iter().all(|r| r.done()),
        }
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..) | Job::Reserved(_, _, true))
    }

    fn runs(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..) | Job::Lists(..) | Job::Reserved(_, _, false))
    }

    fn may_join(&self) -> bool { !super::strict_wait_evidence() }

    fn take_along(&mut self, next: Job) -> Result<bool, Job> {
        // A value observed before the preceding recording runs is not
        // evidence of the value after that recording. Do not fold a
        // wait or signal boundary into predicted work in strict mode.
        if super::strict_wait_evidence() && matches!(next, Job::Value(..)|Job::Wait(..)|Job::Signal(..)) {
            return Err(next);
        }
        let (most, most_lists) = crate::host::joins();
        if most < 2 {
            return Err(next);
        }
        // Nothing but waits and signals that a submission may follow.
        let (queue, count, lists, signals) = match self {
            Job::Run(queue, lists, order, None) => (queue.clone(), 1, (&*lists, &*order), &[][..]),
            Job::Joined(queue, lists, order, parts, signals) => (queue.clone(), 1 + parts.len(), (&*lists, &*order), &signals[..]),
            _ => return Err(next),
        };
        let hosts = || lists.1.iter().map(|&i| lists.0[i].host());
        match &next {
            Job::Value(_, wait) => {
                let met = wait.met();
                let ahead = !met && crate::host::late_met_known(wait) == Some(true);
                if !met && !ahead && !hosts().any(|list| crate::host::will_meet(list, wait)) {
                    return Err(next);
                }
                // Met by a flight in the air: on a queue of its own the
                // submission would wait for it.
                if ahead && crate::host::two_queues::on() && !hosts().any(|list| crate::host::will_meet(list, wait)) {
                    crate::host::two_queues::value_passed(queue.key(), wait);
                }
            }
            Job::Wait(_,fence, value) => {
                if crate::fence::completed(fence.this()) < *value && !signals.iter().any(|(f, v)| f.this() == fence.this() && *v >= *value) {
                    return Err(next);
                }
            }
            Job::Signal(..) => {}
            Job::Run(_, more, order, None) => {
                let runs: Vec<&crate::host::HostList> = order.iter().map(|&i| more[i].host()).collect();
                if count >= most || lists.1.len() + runs.len() > most_lists || !crate::host::joinable(hosts(), &runs) {
                    return Err(next);
                }
            }
            Job::Run(..) | Job::Joined(..) | Job::Present(..) | Job::Lists(..) | Job::Reserved(..) | Job::StrictSignal(..) => return Err(next),
        }
        let taken = std::mem::replace(self, Job::Run(queue, Vec::new(), Vec::new(), None));
        let (queue, mut lists, mut order, mut parts, mut signals) = match taken {
            Job::Run(queue, lists, order, None) => (queue, lists, order, Vec::new(), Vec::new()),
            Job::Joined(queue, lists, order, parts, signals) => (queue, lists, order, parts, signals),
            other => {
                *self = other;
                return Err(next);
            }
        };
        let run = matches!(next, Job::Run(..));
        match next {
            Job::Run(_, more, then, None) => {
                parts.push(order.len());
                order.extend(then.into_iter().map(|i| i + lists.len()));
                lists.extend(more);
                STATS[JOINED].fetch_add(1, Relaxed);
            }
            Job::Signal(_,fence, value) => signals.push((fence, value)),
            _ => {}
        }
        *self = Job::Joined(queue, lists, order, parts, signals);
        Ok(run)
    }

    fn go(self, forced: bool) {
        if forced && crate::list::allocator_tracking() {
            crate::list::allocator_fault("tracked queue attempted to force an unmet dependency");
        }
        let began = Instant::now();
        let _doing = crate::timeline::span(match self {
            Job::Run(..) => "the line: a submission",
            Job::Joined(..) => "the line: submissions joined",
            Job::Present(..) => "the line: a present",
            Job::Signal(..) | Job::StrictSignal(..) => "the line: a signal",
            _ => "the line: a wait that is met",
        });
        if forced {
            STATS[FORCED].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a queue still stood at a wait at a present: it was not met"));
        }
        match self {
            // (A folded one is unfolded, never done.)
            Job::Wait(..) | Job::Lists(..) => {}
            Job::Reserved(..) => crate::host::fail(format_args!("strict reservation executed without unfolding")),
            Job::Value(queue, wait) => {
                if !forced && !super::strict_wait_evidence() {
                    crate::host::two_queues::value_passed(queue.key(), &wait);
                }
            }
            Job::Run(queue, lists, order, accepted) => {
                let nonempty = !order.is_empty();
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue.at(), || format!("RUN submission of {} lists (its thread's)", order.len()));
                let after = crate::host::two_queues::take_after(queue.key());
                let receipt=crate::host::two_queues::for_title(Some(queue.kind()), after, || match crate::host::host() {
                    Some(host) => host.execute_late(lists, order),
                    None => {
                        if super::strict_wait_evidence(){crate::host::fail(format_args!("strict queue has no host"));}
                        drop(lists);None
                    },
                });
                if nonempty && super::strict_wait_evidence() && receipt.is_none() {
                    crate::host::fail(format_args!("strict nonempty queue run returned no exact landing"));
                }
                if let Some(accepted) = accepted {
                    accepted.finish(&queue, receipt)
                        .unwrap_or_else(|reason| crate::host::fail(format_args!("{reason}")));
                } else {
                    queue.record_landing(receipt);
                }
                QUEUED.fetch_sub(1, AcqRel);
            }
            Job::Joined(queue, lists, order, parts, signals) => {
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue.at(), || {
                    format!("RUN {} parts of submissions in one, {} lists (its thread's)", 1 + parts.len(), order.len())
                });
                let after = crate::host::two_queues::take_after(queue.key());
                let receipt=crate::host::two_queues::for_title(Some(queue.kind()), after, || match crate::host::host() {
                    Some(host) => host.execute_parts(lists, order, &parts),
                    None => {
                        if super::strict_wait_evidence(){crate::host::fail(format_args!("strict joined queue has no host"));}
                        drop(lists);None
                    },
                });
                queue.record_landing(receipt);
                // (A part that had no list is one all the same.)
                QUEUED.fetch_sub(1 + parts.len() as u64, AcqRel);
                for (fence, value) in signals {
                    if !crate::host::late_signal(fence.this() as usize, value) {
                        crate::fence::set(fence.this(), value);
                    }
                }
            }
            Job::Signal(queue,fence, value) => {
                if !crate::host::late_signal(fence.this() as usize, value) {
                    crate::fence::set(fence.this(), value);
                }
                drop(queue);
            }
            Job::StrictSignal(queue, fence, value) => {
                // The lane still owns the queue position. Either observe
                // all earlier effects or admit this exact fence signal to
                // the independently progressing relay behind them.
                if super::queue(queue.0).prior_landed_for(true) {
                    crate::fence::set(fence.this(), value);
                } else if let Some(receipt) = crate::host::late_signal_for_queue(&fence, value) {
                    queue.record_signal(receipt);
                } else if super::queue(queue.0).prior_landed_for(true) {
                    // Landing may have won the race with relay admission.
                    crate::fence::set(fence.this(), value);
                } else {
                    crate::host::fail(format_args!("strict signal lost exact predecessor/relay ownership"));
                }
                drop(queue);
            }
            Job::Present(_,texture, overlay, shown) => {
                if let Some((texture, state)) = texture {
                    // (Where its lists were not translated when the title
                    // presented: the state they left it in.)
                    let state = if state == u32::MAX { texture.state.load(Relaxed) } else { state };
                    let over = overlay.as_ref().map(|(ov, ov_state)| {
                        let st = if *ov_state == u32::MAX { ov.state.load(Relaxed) } else { *ov_state };
                        (ov, st)
                    });
                    super::show_planes(&texture, state, over, shown);
                }
                QUEUED.fetch_sub(1, AcqRel);
            }
        }
        // (The mark was this submission's alone.)
        crate::heap_marks::set_mark(0);
        STATS[BUSY].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

static LANE: Lane<Job> = Lane::new();

/// One exact queue call position, reserved before detaching the caller's
/// recordings or resolving its present resource. The slot holds the
/// actual detached jobs, not a guessed progress number.
pub(super) struct Admission<'a> {
    queue: WaitingPin,
    slot: ReservedJobs,
    lane: &'a Lane<Job>,
    captures: Vec<usize>,
    accepted: Option<AcceptedCapture>,
    finished: bool,
    _local: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl Admission<'static> {
    pub(super) fn new(this: This, present: bool, lists: &[This]) -> Self {
        ensure_progress();
        Self::reserve(&LANE, this, present, lists)
            .unwrap_or_else(|_| crate::host::fail(format_args!("strict submission overlaps another active recording capture")))
    }
}

impl<'a> Admission<'a> {
    fn reserve(lane: &'a Lane<Job>, this: This, present: bool, lists: &[This]) -> Result<Self, ()> {
        let queue = WaitingPin::new(this);
        // The title owns live list references for the duration of this
        // call. Reject simultaneous mutation of any of those exact objects
        // rather than aliasing their raw mutable recording storage.
        let mut captures: Vec<_> = lists.iter().filter(|l| !l.is_null()).map(|&l| l as usize).collect();
        captures.sort_unstable();
        captures.dedup();
        let mark = if present { 0 } else { Job::mark_now() };
        let accepted = (!present).then(|| AcceptedCapture::new(queue.key(),
            lists.iter().filter(|l| !l.is_null()).count()));
        let slot = Arc::new(Mutex::new(Reservation::Capturing(accepted.as_ref().map(|call| call.0.clone()))));
        let mut state = lane.lock();
        if captures.iter().any(|at| state.captures.contains(at)) { return Err(()); }
        state.captures.extend(captures.iter().copied());
        // Retirement sees a pending obligation before ownership transfer.
        QUEUED.fetch_add(1, AcqRel);
        Lane::put(&mut state, queue.key(), Job::Reserved(queue.clone(), slot.clone(), present), mark);
        state.asked += 1;
        drop(state);
        lane.work.notify_one();
        ADMISSION_DEPTH.set(ADMISSION_DEPTH.get() + 1);
        Ok(Self { queue, slot, lane, captures, accepted, finished: false, _local: std::marker::PhantomData })
    }

    fn publish(self, jobs: Vec<Job>) {
        self.publish_with_empty(jobs, None);
    }

    fn publish_with_empty(mut self, jobs: Vec<Job>, empty: Option<AcceptedRun>) {
        // Borrow the immutable payload before taking either lock. Only
        // the exact reservation identity check needs the admission lock.
        let captures: Vec<_> = jobs.iter().filter_map(|job| match job {
            Job::Lists(_, _, _, Some(capture)) => Some(&capture.0),
            _ => None,
        }).collect();
        let runs: Vec<_> = jobs.iter().filter_map(|job| match job {
            Job::Run(_, _, _, Some(run)) => Some(run),
            _ => None,
        }).chain(empty.iter()).collect();
        // Publish the payload and release the exact mutable capture claim
        // under the same admission lock. A successor cannot observe a
        // ready slot while the prior caller still owns the capture.
        let mut state = self.lane.lock();
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let Reservation::Capturing(identity) = &*slot else {
            drop(slot);
            drop(state);
            crate::host::fail(format_args!("strict queue reservation published twice"));
        };
        let valid = if captures.is_empty() {
            valid_run_transfer(identity.as_ref(), &runs)
        } else {
            captures.len() == 1 && runs.is_empty()
                && identity.as_ref().is_some_and(|original| Arc::ptr_eq(original, captures[0]))
        };
        if !valid {
            drop(slot);
            drop(state);
            crate::host::fail(format_args!("accepted identity lost its exact reservation"));
        }
        state.captures.retain(|at| !self.captures.contains(at));
        *slot = Reservation::Ready(jobs, empty);
        self.finished = true;
        drop(slot);
        drop(state);
        self.lane.wake();
    }
}

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let mut state = self.lane.lock();
            let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            state.captures.retain(|at| !self.captures.contains(at));
            if matches!(*slot, Reservation::Capturing(_)) {
                *slot = Reservation::Abandoned;
                state.terminal = Some("strict queue reservation abandoned before publication");
            }
            drop(slot);
            drop(state);
            self.lane.wake();
            // Production abandonment must be observed even with no
            // further title calls. Never execute while unwinding.
            if std::ptr::eq(self.lane, &LANE) { strict_notify(); }
        }
        ADMISSION_DEPTH.set(ADMISSION_DEPTH.get() - 1);
    }
}

/// Submissions and presents in the line that have not been given to the host
/// yet.
static QUEUED: AtomicU64 = AtomicU64::new(0);

/// Since the last frame-rate line: submissions put in the line, presents, the
/// times they found things in it (the sum of their numbers) and the most; what
/// threads of the title waited, in microseconds, for room in the line, at a
/// present, and for a drain, and the drains; what our thread worked; waits
/// not met at a present; parts joined; what our thread spent taking the
/// lists of submissions whose translation was done out of the line.
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const RUNS: usize = 0;
const PRESENTS: usize = 1;
const DEPTH: usize = 2;
const DEEPEST: usize = 3;
const ROOM: usize = 4;
const AT_PRESENT: usize = 5;
const DRAINING: usize = 6;
const DRAINS: usize = 7;
const BUSY: usize = 8;
const FORCED: usize = 9;
/// Parts prepared together with the one before them.
const JOINED: usize = 10;
/// Microseconds of [`Lane::unfold`] (the lists detached, new host lists
/// given to the title's lists), under the line's lock and not in [`BUSY`].
const UNFOLDING: usize = 11;

/// How many submissions may be in the line when a submit call returns
/// (`VICTORY_SUBMIT_DEPTH`; 64: about two frames of the title's).
fn runs_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_DEPTH").unwrap_or(64).max(1))
}

/// How many presents may be in the line when a present call returns
/// (`VICTORY_SUBMIT_FRAMES`; 1: the frame before is sent, this one may not be;
/// 0: both are).
fn frames_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_FRAMES").unwrap_or(1))
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

thread_local! {
    /// This is the thread that does what is in the line.
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ADMISSION_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static NO_INLINE_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Scope of host work that can invoke arbitrary title/CPU callbacks. A
/// nested queue call may publish a job, but must not drain or execute the
/// lane while its caller still holds a native submission lock.
pub(crate) struct NoInline {
    active: bool,
    _local: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl NoInline {
    fn enter() -> Self {
        NO_INLINE_DEPTH.set(NO_INLINE_DEPTH.get() + 1);
        Self { active: true, _local: std::marker::PhantomData }
    }
    pub(crate) fn strict() -> Self {
        if super::strict_wait_evidence() { Self::enter() }
        else { Self { active: false, _local: std::marker::PhantomData } }
    }
}
impl Drop for NoInline {
    fn drop(&mut self) {
        if self.active { NO_INLINE_DEPTH.set(NO_INLINE_DEPTH.get() - 1); }
    }
}
pub(super) fn may_inline() -> bool {
    !OURS.get() && ADMISSION_DEPTH.get() == 0 && NO_INLINE_DEPTH.get() == 0
}

/// A sticky wake, not a completion watermark. Landing threads must never
/// acquire the lane/host locks or execute its jobs: the wake dispatcher
/// owns those operations. unpark's token closes the sleep race and the
/// atomic flag also preserves a request before the worker registers.
struct ProgressWake {
    pending: AtomicBool,
    thread: OnceLock<std::thread::Thread>,
}
impl ProgressWake {
    const fn new() -> Self {
        Self { pending: AtomicBool::new(false), thread: OnceLock::new() }
    }
    fn register(&self) {
        assert!(self.thread.set(std::thread::current()).is_ok());
    }
    fn notify(&self) {
        self.pending.store(true, Release);
        if let Some(thread) = self.thread.get() { thread.unpark(); }
    }
    fn wait(&self) {
        while !self.pending.swap(false, AcqRel) { std::thread::park(); }
    }
    fn drive<W: Work>(&self, lane: &Lane<W>, background: bool) {
        self.wait();
        if background { lane.wake(); } else { lane.look_manual(); }
    }
}
static PROGRESS_WAKE: ProgressWake = ProgressWake::new();

fn ensure_progress() {
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        let background = on();
        if let Err(e) = std::thread::Builder::new().name("victory-strict-progress".into()).spawn(move || {
            OURS.set(true);
            PROGRESS_WAKE.register();
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loop {
                PROGRESS_WAKE.drive(&LANE, background);
            }));
            if ended.is_err() {
                crate::host::fail(format_args!("strict queue progress worker panicked"));
            }
        }) {
            crate::host::fail(format_args!("cannot start strict queue progress worker: {e}"));
        }
    });
}

/// Whether submissions are prepared by a thread of ours
/// (`VICTORY_ASYNC_SUBMIT=1`; needs flights with the present sent ahead, as
/// the relay has them, and lists cut at their waits).
pub(super) fn on() -> bool {
    // The strict consumer must never migrate between a background and a
    // caller-driven lane while an exact reservation is live.
    if super::strict_wait_evidence() {
        static STRICT: OnceLock<bool> = OnceLock::new();
        return *STRICT.get_or_init(requested);
    }
    requested()
}

fn requested() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`).
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ASYNC_SUBMIT") {
        return on && started();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        (std::env::var_os("VICTORY_ASYNC_SUBMIT").is_some_and(|v| v == "1") || crate::list::thin::wanted()) && started()
    })
}

/// The line is about to be left for the way without it: everything in it is
/// done first. (At a present, by the title's thread that submits.)
#[cfg(feature = "diagnostics")]
pub(super) fn leave() {
    LANE.wait_presents(0);
    LANE.drain();
}

/// Starts the thread, once: whether there is one.
fn started() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::host::late_free_present() || !super::cuts() {
            tracing::warn!("VICTORY_ASYNC_SUBMIT=1 needs the relay and lists cut at their waits: submissions are prepared by the thread that makes them");
            return false;
        }
        let worker = || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            crate::cores::keep_on_fast_cores("victory-submit");
            OURS.set(true);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve()));
            if ended.is_err() {
                // Nothing would ever be sent again, and the title's thread
                // would stand at its next present for good.
                crate::host::fail(format_args!("the thread that prepares and sends submissions panicked"));
            }
        };
        match std::thread::Builder::new().name("victory-submit".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!(
                    frames = frames_most(),
                    runs = runs_most(),
                    "submissions are prepared and sent by a thread of ours, not by the thread that submits (VICTORY_ASYNC_SUBMIT=1)"
                );
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread to prepare submissions: the threads that make them do");
                false
            }
        }
    })
}

/// Submissions in the line that the host has not begun
/// (`crate::host::retire` waits for them too).
pub(super) fn queued() -> u64 {
    // Retirement reads this before STARTED. Seeing a completed dequeue
    // must also observe the host starts that preceded that decrement.
    QUEUED.load(Acquire)
}

/// Something a queue may stand at moved.
pub(super) fn wake() {
    LANE.wake();
}

pub(super) fn strict_progress() {
    ensure_progress();
    if on() || !may_inline() { strict_notify(); }
    else { LANE.look_manual(); }
}

/// Safe from native landing/callback paths, even under a host lock.
pub(super) fn strict_notify() {
    PROGRESS_WAKE.notify();
}

/// This thread does work the line waits for.
pub(super) fn no_drain_here() {
    OURS.set(true);
}

/// Before something that has to see the submissions made so far sent: they
/// are, as far as they are free to run. Not on our own thread, which is
/// inside one of them.
pub(super) fn drain() {
    if OURS.get() || (super::strict_wait_evidence() && !may_inline()) {
        return;
    }
    let began = Instant::now();
    LANE.drain();
    STATS[DRAINING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    STATS[DRAINS].fetch_add(1, Relaxed);
}

/// A submission of `lists` to queue `this`.
pub(super) fn submit(this: This, lists: &[This]) {
    if super::strict_wait_evidence() {
        let mut admission = Admission::new(this, false, lists);
        crate::list::require_distinct_lists(lists);
        if crate::host::host().is_none() {
            crate::host::fail(format_args!("strict admitted submission has no host"));
        }
        let accepted = admission.accepted.take().expect("accepted strict submission");
        let queue = &admission.queue;
        let (jobs, empty) = if crate::list::thin::on() {
            let (recordings, tickets) = crate::list::thin::submitted(lists);
            if recordings.len() != lists.iter().filter(|l| !l.is_null()).count() {
                crate::host::fail(format_args!("strict thin capture lost a submitted recording"));
            }
            if recordings.is_empty() {
                (Vec::new(), Some(accepted.captured(0, 0, &[])
                    .unwrap_or_else(|reason| crate::host::fail(format_args!("{reason}")))))
            }
            else { (vec![Job::Lists(queue.clone(), recordings, tickets, Some(accepted))], None) }
        } else if lists.is_empty() {
            (Vec::new(), Some(accepted.captured(0, 0, &[])
                .unwrap_or_else(|reason| crate::host::fail(format_args!("{reason}")))))
        } else {
            (jobs_of(queue, lists, Some(accepted)), None)
        };
        if jobs.is_empty() && lists.iter().any(|l| !l.is_null()) {
            crate::host::fail(format_args!("strict nonempty admission captured no jobs"));
        }
        let runs = jobs.iter().filter(|job| job.runs()).count() as u64;
        STATS[RUNS].fetch_add(runs, Relaxed);
        admission.publish_with_empty(jobs, empty);
        strict_progress();
        if on() && may_inline() { room(queued()); }
        return;
    }
    let queue = WaitingPin::new(this);
    if crate::list::thin::on() {
        let (recordings, tickets) = crate::list::thin::submitted(lists);
        if recordings.is_empty() {
            return;
        }
        let before = QUEUED.fetch_add(1, AcqRel);
        STATS[DEPTH].fetch_add(before, Relaxed);
        STATS[DEEPEST].fetch_max(before + 1, Relaxed);
        LANE.push(queue.key(), [Job::Lists(queue, recordings, tickets, None)]);
        room(before + 1);
        return;
    }
    let jobs = jobs_of(&queue, lists, None);
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    let before = QUEUED.fetch_add(runs, AcqRel);
    STATS[RUNS].fetch_add(runs, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Relaxed);
    LANE.push(queue.key(), jobs);
    room(before + runs);
}

/// Waits for room in the line, with `queued` submissions in it.
fn room(queued: u64) {
    if queued > runs_most() as u64 {
        let began = Instant::now();
        let _waiting = crate::timeline::span("a submission waits for room in the line");
        LANE.wait_runs(runs_most());
        STATS[ROOM].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

/// What a submission of `lists` is in the line.
fn jobs_of(queue: &WaitingPin, lists: &[This], accepted: Option<AcceptedCapture>) -> Vec<Job> {
    // In one piece up to the first list that waits for a memory value, as
    // `super::submit_cut` runs them; the rest part by part.
    let first = lists.iter().position(|&l| crate::list::cut_list(l)).unwrap_or(lists.len());
    let (uncut, cut) = if first == lists.len() { (accepted, None) } else { (None, accepted) };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue.at(), || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {} lists {named:?} to the line (the first {first} in one piece)",
            queue.kind()
        )
    });
    let mut jobs: Vec<Job> = Vec::new();
    if first > 0 {
        let (taken, order) = crate::list::detach(&lists[..first]);
        if super::strict_wait_evidence() && order.len() != lists[..first].iter().filter(|l| !l.is_null()).count() {
            crate::host::fail(format_args!("strict detached prefix lost a submitted recording"));
        }
        let accepted = uncut.map(|call| call.captured(
            lists.iter().filter(|l| !l.is_null()).count(), taken.len(), &order)
            .unwrap_or_else(|reason| crate::host::fail(format_args!("{reason}"))));
        jobs.push(Job::Run(queue.clone(), taken, order, accepted));
    }
    if first < lists.len() {
        let (parts, counts) = if cut.is_some() {
            crate::list::detach_parts_counted(&lists[first..], &lists[..first])
        } else {
            (crate::list::detach_parts(&lists[first..]), Vec::new())
        };
        for (waits, taken, order) in parts {
            jobs.extend(waits.into_iter().map(|wait| Job::Value(queue.clone(), wait)));
            jobs.push(Job::Run(queue.clone(), taken, order, None));
        }
        if let Some(call) = cut {
            let runs: Vec<_> = jobs.iter().filter_map(|job| match job {
                Job::Run(_, taken, order, _) => Some((taken.len(), order.as_slice())),
                _ => None,
            }).collect();
            let tokens = call.captured_cut(lists, first, &counts, &runs)
                .unwrap_or_else(|reason| crate::host::fail(format_args!("{reason}")));
            let mut tokens = tokens.into_iter();
            for job in &mut jobs {
                if let Job::Run(_, _, order, accepted) = job && !order.is_empty() {
                    *accepted = Some(tokens.next().expect("validated cut run token"));
                }
            }
            assert!(tokens.next().is_none());
        }
    }
    jobs
}

/// A signal of queue `this`: behind what it has in the line; if that is
/// nothing, behind the flights in the air, or now.
pub(super) fn signal(this: This, fence: This, value: u64) {
    let queue=WaitingPin::new(this);
    if super::strict_wait_evidence() {
        LANE.push(queue.key(), [Job::StrictSignal(queue, crate::fence::FenceRef::new(fence), value)]);
        strict_progress();
        return;
    }
    LANE.push_behind(queue.key(), false, Job::Signal(queue,crate::fence::FenceRef::new(fence), value), || {
        if !crate::host::late_signal(fence as usize, value) {
            crate::fence::set(fence, value);
        }
    });
}

/// Queue `this` waits for `fence`: nothing if it has nothing in the line and
/// the fence is there already.
pub(super) fn wait(this: This, fence: This, value: u64) {
    let queue=WaitingPin::new(this);
    if super::strict_wait_evidence() {
        LANE.push(queue.key(), [Job::Wait(queue, crate::fence::FenceRef::new(fence), value)]);
        strict_progress();
        return;
    }
    let always = crate::fence::completed(fence) < value || !queue.prior_landed();
    LANE.push_behind(queue.key(), always, Job::Wait(queue,crate::fence::FenceRef::new(fence), value), || {});
}

/// A present on queue `this` of `texture`, in the state the lists recorded so
/// far leave it in.
pub(super) fn present(
    this: This,
    admission: Option<Admission<'static>>,
    texture: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    overlay: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    shown: super::Shown,
) {
    if let Some(admission) = admission {
        STATS[PRESENTS].fetch_add(1, Relaxed);
        let queue = admission.queue.clone();
        admission.publish(vec![Job::Present(queue, texture, overlay, shown)]);
        strict_progress();
        if on() && may_inline() { LANE.wait_ready_presents(frames_most()); }
        return;
    }
    QUEUED.fetch_add(1, AcqRel);
    STATS[PRESENTS].fetch_add(1, Relaxed);
    let queue=WaitingPin::new(this);
    LANE.push(queue.key(), [Job::Present(queue,texture, overlay, shown)]);
    let began = Instant::now();
    let _waiting = crate::timeline::span("a present waits for the one before it to be sent");
    LANE.wait_presents(frames_most());
    STATS[AT_PRESENT].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let ms = |i: usize| s[i] / 1000.0 / frames;
    tracing::info!(
        "submissions prepared by a thread of ours, per frame (VICTORY_ASYNC_SUBMIT): {:.1} in {:.1} presents, {:.1} in the line \
         when one was added (at most {:.0}); that thread worked {:.1} ms, and {:.2} ms more taking translated lists out of the \
         line (under its lock); threads of the title waited {:.1} ms for room in the \
         line, {:.1} ms at presents, {:.1} ms in {:.1} drains; waits not met at a present {:.2}; {:.1} of the \
         submissions were prepared together with the one before them (VICTORY_JOIN_PARTS)",
        s[RUNS] / frames,
        s[PRESENTS] / frames,
        s[DEPTH] / s[RUNS].max(1.0),
        s[DEEPEST],
        ms(BUSY),
        ms(UNFOLDING),
        ms(ROOM),
        ms(AT_PRESENT),
        ms(DRAINING),
        s[DRAINS] / frames,
        s[FORCED] / frames,
        s[JOINED] / frames
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn test_queue() -> This {
        let mut q = std::ptr::null();
        let desc = super::super::QueueDesc { kind: 2, priority: 0, flags: 0, nodes: 0 };
        assert_eq!(super::super::create(std::ptr::null(), &desc,
            &super::super::QUEUE_IIDS[0], &mut q), crate::object::S_OK);
        q
    }

    fn release_fence(f: usize) {
        let f = f as This;
        assert_eq!(crate::object::slot::<extern "system" fn(This)->u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn cpu_b191_idle_manual_driver_wakes_on_exact_landing_without_title_call() {
        let lane = Lane::<Job>::new();
        let wake = ProgressWake::new();
        let q = test_queue();
        let pin = WaitingPin::new(q);
        let f = fence();
        let next = fence();
        let fpin = crate::fence::FenceRef::new(f as This);
        let (receipt, land) = crate::host::test_signal_receipt(&fpin, 5);
        pin.record_signal(receipt);
        lane.push(pin.key(), [Job::StrictSignal(pin.clone(),
            crate::fence::FenceRef::new(next as This), 9)]);
        // A wake even before the dispatcher registers must survive.
        wake.notify();
        let (before, after) = std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel();
            let (w, l) = (&wake, &lane);
            scope.spawn(move || {
                w.register();
                w.drive(l, false);
                tx.send(()).unwrap();
                w.drive(l, false);
                tx.send(()).unwrap();
            });
            rx.recv().unwrap();
            let before = value(next);
            // Exact landing + notification, no new title queue call.
            land();
            wake.notify();
            rx.recv().unwrap();
            (before, value(next))
        });
        assert_eq!(before, 0);
        assert_eq!(after, 9);
        assert!(lane.lock().items.is_empty());
        drop(fpin);
        drop(pin);
        assert_eq!(super::super::release(q), 0);
        release_fence(f);
        release_fence(next);
    }

    #[test]
    fn cpu_b191_abandoned_reservation_is_terminal_not_an_empty_submission() {
        let lane = Lane::<Job>::new();
        let q = test_queue();
        let pin = WaitingPin::new(q);
        let f = fence();
        let admission = Admission::reserve(&lane, q, false, &[q]).unwrap();
        let accepted = admission.accepted.as_ref().unwrap().0.clone();
        let slot = admission.slot.clone();
        lane.push(pin.key(), [Job::StrictSignal(pin.clone(),
            crate::fence::FenceRef::new(f as This), 9)]);
        assert!(!Job::met(&Ask::Reserved(slot.clone())));
        lane.look_manual();
        assert_eq!(value(f), 0);
        drop(admission);
        assert!(lane.lock().captures.is_empty());
        assert_eq!(lane.lock().terminal, Some("strict queue reservation abandoned before publication"));
        assert!(Job::met(&Ask::Reserved(slot.clone())));
        let mut state = slot.lock().unwrap();
        assert!(matches!(&*state, Reservation::Abandoned));
        assert!(accepted.outcome().is_none());
        assert!(matches!(state.take(), Err("strict queue reservation abandoned before publication")));
        assert!(matches!(&*state, Reservation::Abandoned));
        drop(state);
        // The original obligation remains at the queue head until the
        // production consumer invokes its terminal failure path.
        assert_eq!(lane.lock().items.len(), 2);
        assert_eq!(lane.lock().runs, 1);
        assert_eq!(value(f), 0);
        drop(lane);
        drop(pin);
        assert_eq!(super::super::release(q), 0);
        release_fence(f);
    }

    #[test]
    fn cpu_b212_accepted_uncut_capture_requires_exact_occurrences_and_landing() {
        let q = test_queue();
        let other = test_queue();
        let pin = WaitingPin::new(q);
        let foreign_pin = WaitingPin::new(other);
        // CPU-only capture shapes; use the same consuming validator as
        // jobs_of before publishing a detached uncut run.
        for (nonnull, owners, order) in [
            (2, 0, vec![]), (2, 1, vec![0]), (1, 1, vec![0]),
            (2, 2, vec![0, 0]), (2, 2, vec![0, 2]),
        ] {
            let capture = AcceptedCapture::new(pin.key(), 2);
            let identity = capture.0.clone();
            assert!(capture.captured(nonnull, owners, &order).is_err());
            assert!(identity.outcome().is_none());
        }
        let capture = AcceptedCapture::new(pin.key(), 1);
        let missing = capture.0.clone();
        let run = capture.captured(1, 1, &[0]).unwrap();
        assert!(run.finish(&pin, None).is_err());
        assert!(missing.outcome().is_none());

        let capture = AcceptedCapture::new(pin.key(), 1);
        let wrong = capture.0.clone();
        let run = capture.captured(1, 1, &[0]).unwrap();
        assert!(run.finish(&foreign_pin, Some(crate::host::test_landing(21))).is_err());
        assert!(wrong.outcome().is_none());

        let capture = AcceptedCapture::new(pin.key(), 2);
        let identity = capture.0.clone();
        let run = capture.captured(2, 2, &[0, 1]).unwrap();
        let landing = crate::host::test_landing(21);
        let foreign = crate::host::test_landing(21);
        run.finish(&pin, Some(landing.clone())).unwrap();
        assert!(matches!(identity.outcome(), Some(AcceptedOutcome::Native(r)) if Arc::ptr_eq(r, &landing)));
        {
            let pending = super::super::lock(&super::super::queue(q).pending_landings);
            assert!(matches!(pending.as_slice(), [super::super::QueueLanding::Accepted(call)] if Arc::ptr_eq(call, &identity)));
        }
        crate::host::test_complete_landing(&foreign);
        assert!(!super::super::queue(q).prior_landed_for(true));
        crate::host::test_complete_landing(&landing);
        assert!(super::super::queue(q).prior_landed_for(true));
        drop(foreign_pin);
        drop(pin);
        assert_eq!(super::super::release(other), 0);
        assert_eq!(super::super::release(q), 0);
    }

    #[test]
    fn cpu_b213_cut_capture_requires_every_original_occurrence_and_order() {
        // Opaque CPU-only list identities; the validator never reads them.
        let a = 0x1000usize as This;
        let b = 0x2000usize as This;
        let c = 0x3000usize as This;
        let lists = [a, b, std::ptr::null(), b, c];
        // One ordinary prefix, two pieces of a retained recording, its
        // second occurrence and a following list. Counts are input order.
        let runs: [(usize, &[usize]); 4] = [(1, &[0]), (1, &[0]), (3, &[0, 1, 2]), (1, &[0])];
        assert!(exact_cut_capture(4, &lists, 1, &[2, 0, 2, 1], &runs));
        // Matching flattened totals do not excuse an omitted nonnull
        // occurrence or a fabricated occurrence for null input.
        assert!(!exact_cut_capture(4, &lists, 1, &[0, 0, 4, 1], &runs));
        assert!(!exact_cut_capture(4, &lists, 1, &[1, 1, 2, 1], &runs));
        assert!(!exact_cut_capture(4, &lists, 1, &[2, 0, 1, 1], &runs));
        assert!(!exact_cut_capture(5, &lists, 1, &[2, 0, 2, 1], &runs));
        assert!(!exact_cut_capture(4, &lists, 1, &[2, 0, 2, 1], &runs[1..]));
        let omitted: [(usize, &[usize]); 4] = [(1, &[0]), (1, &[0]), (3, &[0, 0, 2]), (1, &[0])];
        assert!(!exact_cut_capture(4, &lists, 1, &[2, 0, 2, 1], &omitted));
        // A null-only prefix is not a native occurrence. The suffix
        // still must have all of its actual pieces.
        let null_prefix: [(usize, &[usize]); 3] = [(0, &[]), (1, &[0]), (1, &[0])];
        assert!(exact_cut_capture(1, &[std::ptr::null(), b], 1, &[2], &null_prefix));
        assert!(!exact_cut_capture(0, &[std::ptr::null()], 0, &[0], &[]));
        assert!(!exact_cut_capture(1, &[b], 0, &[0], &[]));
    }

    #[test]
    fn cpu_b213_cut_call_transfers_all_runs_and_requires_each_native_receipt() {
        let q = test_queue();
        let other = test_queue();
        let pin = WaitingPin::new(q);
        let foreign_pin = WaitingPin::new(other);
        let a = 0x1000usize as This;
        let b = 0x2000usize as This;
        let lists = [a, b];
        let runs: [(usize, &[usize]); 3] = [(1, &[0]), (1, &[0]), (1, &[0])];
        let new_cut = || {
            let capture = AcceptedCapture::new(pin.key(), 2);
            let identity = capture.0.clone();
            (identity, capture.captured_cut(&lists, 1, &[2], &runs).unwrap())
        };
        let (identity, mut tokens) = new_cut();
        let refs: Vec<_> = tokens.iter().collect();
        assert!(valid_run_transfer(Some(&identity), &refs));
        assert!(!valid_run_transfer(Some(&identity), &refs[..2]));
        assert!(!valid_run_transfer(Some(&identity), &[refs[1], refs[0], refs[2]]));
        let (foreign, others) = new_cut();
        assert!(!valid_run_transfer(Some(&foreign), &refs));
        assert!(!valid_run_transfer(Some(&identity), &[refs[0], &others[1], refs[2]]));
        drop(refs);
        let first = crate::host::test_landing(21);
        let second = crate::host::test_landing(24);
        let third = crate::host::test_landing(30);
        let same_number = crate::host::test_landing(30);
        tokens.remove(0).finish(&pin, Some(first.clone())).unwrap();
        assert!(identity.outcome().is_none());
        assert!(!super::super::queue(q).prior_landed_for(true));
        crate::host::test_complete_landing(&first);
        assert!(super::super::queue(q).prior_landed_for(true));
        tokens.remove(0).finish(&pin, Some(second.clone())).unwrap();
        assert!(identity.outcome().is_none());
        assert!(!super::super::queue(q).prior_landed_for(true));
        // Even if a later receipt returns, the aggregate is not
        // completed by the receipt's number or another receipt.
        tokens.remove(0).finish(&pin, Some(third.clone())).unwrap();
        let Some(AcceptedOutcome::Native(whole)) = identity.outcome() else { panic!("missing cut outcome"); };
        assert!(!Arc::ptr_eq(whole, &third));
        crate::host::test_complete_landing(&same_number);
        crate::host::test_complete_landing(&third);
        assert!(!whole.landed());
        assert!(!super::super::queue(q).prior_landed_for(true));
        crate::host::test_complete_landing(&second);
        assert!(whole.landed());
        assert!(super::super::queue(q).prior_landed_for(true));

        let (missing, mut tokens) = new_cut();
        assert!(tokens.remove(0).finish(&pin, None).is_err());
        assert!(tokens.remove(0).finish(&pin, Some(crate::host::test_landing(41))).is_err());
        assert!(missing.outcome().is_none());
        let (wrong, mut tokens) = new_cut();
        assert!(tokens.remove(0).finish(&foreign_pin, Some(crate::host::test_landing(41))).is_err());
        assert!(wrong.outcome().is_none());
        let (reversed, mut tokens) = new_cut();
        assert!(tokens.remove(2).finish(&pin, Some(crate::host::test_landing(41))).is_err());
        assert!(reversed.outcome().is_none());
        assert!(crate::host::LandingReceipt::ordered(&[third.clone(), first.clone()]).is_none());
        assert!(crate::host::LandingReceipt::ordered(&[third, same_number]).is_none());
        drop(foreign_pin);
        drop(pin);
        assert_eq!(super::super::release(other), 0);
        assert_eq!(super::super::release(q), 0);
    }

    #[test]
    fn cpu_b212_all_null_reservation_finishes_only_at_its_own_consumption() {
        let lane = Lane::<Job>::new();
        let q = test_queue();
        let pin = WaitingPin::new(q);
        let mut first = Admission::reserve(&lane, q, false, &[std::ptr::null()]).unwrap();
        let second = Admission::reserve(&lane, q, false, &[]).unwrap();
        let capture = first.accepted.take().unwrap();
        let identity = capture.0.clone();
        {
            let state = first.slot.lock().unwrap();
            assert!(matches!(&*state, Reservation::Capturing(Some(call)) if Arc::ptr_eq(call, &identity)));
        }
        let empty = capture.captured(0, 0, &[]).unwrap();
        assert!(identity.outcome().is_none());
        // Even an already published following reservation cannot
        // complete this identity while it is still capturing.
        second.publish(Vec::new());
        lane.look_manual();
        assert!(identity.outcome().is_none());
        first.publish_with_empty(Vec::new(), Some(empty));
        assert!(identity.outcome().is_none());
        lane.look_manual();
        assert!(matches!(identity.outcome(), Some(AcceptedOutcome::NoWork)));
        assert!(lane.lock().items.is_empty());
        assert!(super::super::lock(&super::super::queue(q).pending_landings).is_empty());
        let capture = AcceptedCapture::new(pin.key(), 0);
        let invalid = capture.0.clone();
        assert!(capture.captured(0, 0, &[]).unwrap()
            .finish(&pin, Some(crate::host::test_landing(1))).is_err());
        assert!(invalid.outcome().is_none());
        drop(pin);
        assert_eq!(super::super::release(q), 0);
    }

    #[test]
    fn cpu_b191_publication_consumes_once_and_releases_capture_before_ready() {
        let lane = Lane::<Job>::new();
        let q = test_queue();
        let admission = Admission::reserve(&lane, q, false, &[q]).unwrap();
        let slot = admission.slot.clone();
        admission.publish(Vec::new());
        assert!(lane.lock().captures.is_empty());
        assert!(Job::met(&Ask::Reserved(slot.clone())));
        lane.look_manual();
        assert!(lane.lock().items.is_empty());
        let mut state = slot.lock().unwrap();
        assert!(matches!(&*state, Reservation::Consumed));
        assert!(matches!(state.take(), Err("strict queue reservation consumed twice")));
        drop(state);
        assert_eq!(super::super::release(q), 0);
    }

    #[test]
    fn cpu_b191_actual_run_translation_and_present_require_exact_predecessor() {
        let q = test_queue();
        let pin = WaitingPin::new(q);
        let f = fence();
        let fpin = crate::fence::FenceRef::new(f as This);
        let landing = crate::host::test_landing(21);
        let foreign = crate::host::test_landing(21);
        pin.record_landing(Some(landing.clone()));
        let jobs = [
            Job::Run(pin.clone(), Vec::new(), Vec::new(), None),
            Job::Lists(pin.clone(), Vec::new().into(), Vec::new(), None),
            Job::Present(pin.clone(), None, None, super::super::Shown { frame: 1, resource: 0 }),
        ];
        let asks: Vec<_> = jobs.iter().map(|j| j.ask_for(true).unwrap()).collect();
        crate::host::test_complete_landing(&foreign);
        assert!(asks.iter().all(|ask| !Job::met(ask)));
        assert!(jobs[0].ask_for(false).is_none());
        assert!(Job::met(&jobs[1].ask_for(false).unwrap()));
        assert!(jobs[2].ask_for(false).is_none());
        let (signal, land) = crate::host::test_signal_receipt(&fpin, 4);
        pin.record_signal(signal);
        crate::host::test_complete_landing(&landing);
        assert!(asks.iter().all(|ask| !Job::met(ask)));
        land();
        assert!(asks.iter().all(Job::met));
        drop(asks);
        drop(jobs);
        drop(pin);
        drop(fpin);
        assert_eq!(super::super::release(q), 0);
        release_fence(f);
    }

    #[test]
    fn cpu_b191_host_scope_and_abandoned_signal_refuse_inline_and_false_progress() {
        assert!(may_inline());
        let guard = NoInline::enter();
        assert!(!may_inline());
        let nested = NoInline::enter();
        drop(nested);
        assert!(!may_inline());
        drop(guard);
        assert!(may_inline());
        let f = fence();
        let fpin = crate::fence::FenceRef::new(f as This);
        let (receipt, abandoned) = crate::host::test_signal_receipt(&fpin, 5);
        let (other, land) = crate::host::test_signal_receipt(&fpin, 5);
        let mut pending = vec![receipt, other];
        assert_eq!(super::super::signal_receipts_ready(&mut pending), Ok(false));
        drop(abandoned);
        land();
        assert_eq!(value(f), 5);
        assert_eq!(super::super::signal_receipts_ready(&mut pending), Err(()));
        assert_eq!(pending.len(), 1);
        drop(pending);
        drop(fpin);
        release_fence(f);
    }

    #[test]
    fn cpu_b190_exact_reservations_keep_wait_and_signal_behind_unpublished_call() {
        let lane = Lane::<Job>::new();
        let q = test_queue();
        let other = test_queue();
        let qpin = WaitingPin::new(q);
        let opin = WaitingPin::new(other);
        let f = fence();
        let gate = fence();
        let independent = fence();
        // The first caller reserves before transferring its recording.
        // A concurrent caller may publish first but cannot overtake it.
        let first = Admission::reserve(&lane, q, false, &[]).unwrap();
        let second = Admission::reserve(&lane, q, false, &[]).unwrap();
        let signal = |pin: &WaitingPin, f: usize, v| Job::StrictSignal(
            pin.clone(), crate::fence::FenceRef::new(f as This), v);
        second.publish(vec![signal(&qpin, f, 2)]);
        lane.push(qpin.key(), [
            Job::Wait(qpin.clone(), crate::fence::FenceRef::new(gate as This), 1),
            signal(&qpin, f, 3),
        ]);
        lane.push(opin.key(), [signal(&opin, independent, 7)]);
        lane.look_manual();
        assert_eq!(value(f), 0);
        assert_eq!(value(independent), 7);
        first.publish(vec![signal(&qpin, f, 1)]);
        lane.look_manual();
        assert_eq!(value(f), 2);
        crate::fence::set(gate as This, 1);
        lane.look_manual();
        assert_eq!(value(f), 3);
        assert!(lane.lock().items.is_empty());
        assert_eq!(lane.lock().runs, 0);
        drop(qpin);
        drop(opin);
        assert_eq!(super::super::release(q), 0);
        assert_eq!(super::super::release(other), 0);
        for f in [f, gate, independent] { release_fence(f); }
    }

    #[test]
    fn cpu_b190_exact_signal_receipt_blocks_successor_until_actual_publication() {
        let lane = Lane::<Job>::new();
        let q = test_queue();
        let pin = WaitingPin::new(q);
        let f = fence();
        let next = fence();
        let fpin = crate::fence::FenceRef::new(f as This);
        let (receipt, land) = crate::host::test_signal_receipt(&fpin, 5);
        let (foreign, foreign_land) = crate::host::test_signal_receipt(&fpin, 5);
        pin.record_signal(receipt);
        assert!(!Job::met(&Ask::Signals(pin.clone())));
        assert!(!Job::met(&Ask::Landing(pin.clone())));
        lane.push(pin.key(), [Job::StrictSignal(pin.clone(),
            crate::fence::FenceRef::new(next as This), 9)]);
        // Equal numeric fence values do not prove this admitted signal.
        foreign_land();
        assert!(foreign.landed());
        lane.look_manual();
        assert_eq!(value(f), 5);
        assert_eq!(value(next), 0);
        land();
        lane.look_manual();
        assert_eq!(value(next), 9);
        assert!(Job::met(&Ask::Signals(pin.clone())));
        assert!(Job::met(&Ask::Landing(pin.clone())));
        drop(foreign);
        drop(fpin);
        drop(pin);
        assert_eq!(super::super::release(q), 0);
        release_fence(f);
        release_fence(next);
    }

    #[test]
    fn cpu_b190_concurrent_capture_reservation_cannot_be_bypassed_or_aliased() {
        let lane = Lane::<Job>::new();
        let q = test_queue();
        let pin = WaitingPin::new(q);
        let f = fence();
        // CPU-only opaque live object identity; the capture claim does
        // not inspect the object or perform GPU list creation.
        let identity = q as usize;
        std::thread::scope(|scope| {
            let (ready_tx, ready_rx) = std::sync::mpsc::channel();
            let (go_tx, go_rx) = std::sync::mpsc::channel();
            let lane_ref = &lane;
            scope.spawn(move || {
                let q = identity as This;
                let first = Admission::reserve(lane_ref, q, false, &[q]).unwrap();
                ready_tx.send(()).unwrap();
                go_rx.recv().unwrap();
                first.publish(vec![Job::StrictSignal(WaitingPin::new(q),
                    crate::fence::FenceRef::new(f as This), 1)]);
            });
            ready_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            assert!(Admission::reserve(&lane, q, false, &[q]).is_err());
            lane.push(pin.key(), [Job::StrictSignal(pin.clone(),
                crate::fence::FenceRef::new(f as This), 2)]);
            lane.look_manual();
            assert_eq!(value(f), 0);
            go_tx.send(()).unwrap();
        });
        lane.look_manual();
        assert_eq!(value(f), 2);
        assert!(lane.lock().captures.is_empty());
        let next = Admission::reserve(&lane, q, false, &[q]).unwrap();
        next.publish(Vec::new());
        lane.look_manual();
        assert!(lane.lock().items.is_empty());
        drop(pin);
        assert_eq!(super::super::release(q), 0);
        release_fence(f);
    }

    #[test]
    fn landing49_actual_wait_ask_retains_queue_and_fence(){
        let mut q=std::ptr::null();
        let mut f=std::ptr::null();
        let desc=super::super::QueueDesc{kind:2,priority:0,flags:0,nodes:0};
        assert_eq!(super::super::create(std::ptr::null(),&desc,&super::super::QUEUE_IIDS[0],&mut q),crate::object::S_OK);
        assert_eq!(crate::fence::create(std::ptr::null(),0,0,&crate::fence::FENCE_IIDS[0],&mut f),crate::object::S_OK);
        let job=Job::Wait(WaitingPin::new(q),crate::fence::FenceRef::new(f),5);
        let ask=job.ask().unwrap();
        assert_eq!(super::super::release(q),2);
        let release=crate::object::slot::<extern "system" fn(This)->u32>(f,0x10);
        assert_eq!(release(f),2);
        drop(job);
        let Ask::Wait(queue,fence,value)=&ask else{panic!("wrong ask")};
        assert_eq!(queue.kind(),2);
        assert_eq!(*value,5);
        assert!(!Job::met(&ask));
        crate::fence::set(fence.this(),5);
        assert!(Job::met(&ask));
        let key=queue.key();
        drop(ask);
        let mut next=std::ptr::null();
        assert_eq!(super::super::create(std::ptr::null(),&desc,&super::super::QUEUE_IIDS[0],&mut next),crate::object::S_OK);
        assert_ne!(super::super::queue(next).identity,key);
        assert_eq!(super::super::release(next),0);
    }

    type Log = Arc<Mutex<Vec<String>>>;

    /// A job of a test: what it stands at, and what it does.
    enum T {
        /// Stands until the fence has the value.
        Wait(usize, u64),
        Run(&'static str, Log),
        /// Runs once the gate is open: a submission that takes long.
        Slow(&'static str, Log, Arc<(Mutex<bool>, Condvar)>),
        Signal(usize, u64, Log),
        Present(&'static str, Log),
        /// Takes others of its kind, waits that are met, and signals along.
        Group(Vec<&'static str>, Log, Vec<(usize, u64)>),
        Reenter(Arc<Lane<T>>, Log, bool),
    }

    impl Work for T {
        type Ask = (usize, u64);
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &T::Wait(fence, value) => Some((fence, value)),
                _ => None,
            }
        }
        fn met(ask: &(usize, u64)) -> bool {
            crate::fence::completed(ask.0 as This) >= ask.1
        }
        fn shows(&self) -> bool {
            matches!(self, T::Present(..))
        }
        fn runs(&self) -> bool {
            matches!(self, T::Run(..) | T::Slow(..) | T::Group(..) | T::Reenter(..))
        }
        fn folded(&self) -> bool { matches!(self, T::Reenter(_, _, true)) }
        fn unfold(self) -> Vec<Self> {
            match self {
                T::Reenter(lane, log, true) => {
                    log.lock().unwrap().push("unfold".into());
                    lane.push(1, [T::Run("from unfold", log.clone())]);
                    lane.look_manual();
                    vec![T::Reenter(lane, log, false)]
                }
                other => vec![other],
            }
        }
        fn take_along(&mut self, next: T) -> Result<bool, T> {
            let T::Group(names, _, signals) = self else {
                return Err(next);
            };
            match next {
                T::Group(more, ..) if names.len() < 3 => {
                    names.extend(more);
                    Ok(true)
                }
                T::Wait(f, v) if crate::fence::completed(f as This) >= v || signals.contains(&(f, v)) => Ok(false),
                T::Signal(f, v, _) => {
                    signals.push((f, v));
                    Ok(false)
                }
                other => Err(other),
            }
        }
        fn go(self, forced: bool) {
            match self {
                T::Wait(..) => {
                    if forced {
                        FORCED_HERE.with(|f| f.set(f.get() + 1));
                    }
                }
                T::Run(name, log) | T::Present(name, log) => log.lock().unwrap().push(name.into()),
                T::Slow(name, log, gate) => {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Signal(fence, value, log) => {
                    log.lock().unwrap().push(format!("signal {value}"));
                    crate::fence::set(fence as This, value);
                }
                T::Group(names, log, signals) => {
                    log.lock().unwrap().push(names.join("+"));
                    for (fence, value) in signals {
                        crate::fence::set(fence as This, value);
                    }
                }
                T::Reenter(lane, log, _) => {
                    log.lock().unwrap().push("begin".into());
                    lane.push(1, [T::Run("from execute", log.clone())]);
                    lane.look_manual();
                    log.lock().unwrap().push("end".into());
                }
            }
        }
        fn mark_now() -> u64 {
            NOW.get()
        }
        fn mark_later() -> u64 {
            LATER.get()
        }
        fn marked(&mut self, mark: u64) {
            let name = match self {
                T::Run(name, _) | T::Slow(name, ..) => name.to_string(),
                T::Group(names, ..) => names.join("+"),
                _ => "?".into(),
            };
            MARKS.with(|m| m.borrow_mut().push((name, mark)));
        }
    }

    thread_local! {
        static FORCED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// What [`Work::mark_now`] and [`Work::mark_later`] give in a test.
        static NOW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        static LATER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// The marks submissions were done with, by name.
        static MARKS: std::cell::RefCell<Vec<(String, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// (Ported from Belobug/VIctory-Belobug-AMD 673be0e.) A submission is
    /// done with the mark taken when it was put in the line, or, behind a
    /// wait of its queue, at least the one taken when that wait went (what
    /// is behind a wait may be written only before it is met); one taken
    /// along with others, the highest of all.
    #[test]
    fn a_submission_needs_what_was_written_before_it_and_its_queues_waits() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        NOW.set(5);
        lane.push(1, [run("a")]);
        NOW.set(6);
        lane.push(1, [T::Wait(f, 1), run("b")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("a".to_string(), 5)], "b stands at its wait");
        // The wait is met later; what b reads may have been written just
        // before that.
        LATER.set(9);
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(MARKS.take(), [("b".to_string(), 9)]);
        // Another queue went past no wait; this one did, for good.
        NOW.set(7);
        lane.push(2, [run("c")]);
        NOW.set(3);
        lane.push(1, [run("d")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("c".to_string(), 7), ("d".to_string(), 9)]);
        // Taken along: a met wait between two parts raises them both.
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        NOW.set(10);
        LATER.set(12);
        lane.push(3, [part("x"), T::Wait(f, 1), part("y")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("x+y".to_string(), 12)]);
        // A present is no submission: it is told no mark.
        lane.push(3, [T::Present("present", log.clone())]);
        look(&lane);
        assert!(MARKS.take().is_empty());
        assert_eq!(*log.lock().unwrap(), ["a", "b", "c", "d", "x+y", "present"]);
    }

    fn fence() -> usize {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), super::super::S_OK);
        f as usize
    }

    fn value(f: usize) -> u64 {
        crate::fence::completed(f as This)
    }

    fn look(lane: &Lane<T>) {
        let limit = lane.lock().next;
        lane.look(limit);
    }

    #[test]
    fn cpu_b190_manual_lane_unfold_and_execute_reenter_without_overtaking() {
        let lane = Arc::new(Lane::new());
        let log: Log = Default::default();
        lane.push(1, [T::Reenter(lane.clone(), log.clone(), true)]);
        lane.push(1, [T::Run("already queued", log.clone())]);
        lane.look_manual();
        assert_eq!(*log.lock().unwrap(),
            ["unfold", "begin", "end", "already queued", "from unfold", "from execute"]);
        let state = lane.lock();
        assert!(!state.manual_active);
        assert!(state.running.is_none());
        assert_eq!((state.runs, state.items.len()), (0, 0));
    }

    /// A queue's order is kept, a wait for another queue's signal holds only
    /// what is behind it on its own queue, and the oldest goes first.
    #[test]
    fn queues_keep_their_order_and_wait_for_each_others_fences() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        // The compute queue waits for what the graphics queue signals later.
        lane.push(2, [T::Wait(f, 1), run("compute")]);
        lane.push(1, [run("draw 1")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("the queue is not empty"));
        lane.push(1, [run("draw 2")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw 1", "signal 1", "compute", "draw 2"]);
        assert_eq!(value(f), 1);
        // Nothing in the line: a signal is at once.
        let mut done = false;
        lane.push_behind(1, false, T::Signal(f, 2, log.clone()), || done = true);
        assert!(done);
    }

    /// A submission takes what follows it in its queue along, up to what it
    /// cannot take, which stays at its place; the counts come out even.
    #[test]
    fn submissions_take_those_behind_them_along() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), T::Wait(f, 0), part("b")]);
        lane.push(2, [part("other queue"), T::Wait(f, 1), part("behind a's signal")]);
        lane.push(1, [T::Signal(f, 1, log.clone()), T::Wait(f, 1), part("c"), part("d")]);
        lane.push(1, [T::Wait(f, 9), part("held"), T::Present("present", log.clone()), part("next frame")]);
        // What came after the look was asked for is not touched.
        let limit = lane.lock().next;
        lane.push(1, [part("later")]);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            ["a+b+c", "other queue+behind a's signal", "d", "held", "present", "next frame"],
            "{:?}",
            lane.lock().items.len()
        );
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "later");
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// A wait that nothing meets holds its queue until a present, which
    /// comes behind everything given before it and before what comes after.
    #[test]
    fn a_present_goes_behind_everything_before_it_met_or_not() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        lane.push(2, [T::Wait(f, 9), run("held")]);
        lane.push(1, [run("draw")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw"], "the wait holds its queue and no other");
        lane.push(1, [T::Present("present", log.clone())]);
        lane.push(1, [run("next frame")]);
        lane.push(2, [T::Wait(f, 10), run("held again")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw", "held", "present", "next frame"]);
        assert_eq!(FORCED_HERE.get(), 1);
        // The second wait is met by a signal of the CPU.
        crate::fence::set(f as This, 10);
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "held again");
        assert_eq!(FORCED_HERE.get(), 1);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// With the thread: a fence behind a submission is not reached before the
    /// submission has been done, presents hold the title back a frame later,
    /// and a drain comes back when everything was done.
    #[test]
    fn the_title_goes_on_and_is_told_in_order() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("behind the submission"));
        lane.push(1, [T::Present("present 1", log.clone())]);
        // One present may be in the line: this returns with it there.
        lane.wait_presents(1);
        assert_eq!(value(f), 0);
        assert!(log.lock().unwrap().is_empty());
        // A fence behind a submission being done (no longer in the line).
        while lane.lock().running.is_none() {
            std::thread::yield_now();
        }
        lane.push(1, [T::Run("second", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
            })
        };
        lane.wait_presents(1);
        assert!(value(f) == 1, "the first frame was done");
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["slow", "signal 1", "present 1", "second", "present 2"]);
        opener.join().unwrap();
        // A wait the CPU meets without telling anybody; a drain does not
        // stand at it.
        lane.push(1, [T::Wait(f, 5), T::Run("after the wait", log.clone())]);
        lane.drain();
        assert_eq!(log.lock().unwrap().len(), 5);
        lane.wait_runs(0);
        crate::fence::set(f as This, 5);
        while log.lock().unwrap().len() < 6 {
            std::thread::yield_now();
        }
    }
}
