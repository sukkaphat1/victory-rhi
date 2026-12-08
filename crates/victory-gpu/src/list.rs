//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
pub(crate) mod thin;
#[cfg(windows)]
pub mod fixed;
#[cfg(windows)]
mod enhanced;
mod allocator_completion;
pub use allocator_completion::{AllocatorEpoch, AllocatorLandingWait, AllocatorPoolClaim, AllocatorProducer};

/// Capture only a registered synthetic list whose actual allocator
/// association matches the supplied COM allocator. No title-memory reads.
pub fn capture_allocator_epoch(allocator: usize, list: usize) -> Option<AllocatorEpoch> {
    if !allocator_completion::enabled() {
        return None;
    }
    allocator_completion::capture_epoch(allocator, list)
}

pub fn allocator_completion_enabled() -> bool {
    allocator_completion::enabled()
}

/// Observe the registered synthetic allocator before an exact title
/// free-pool pop. The caller must still reserve the slot atomically.
pub fn allocator_pool_idle(allocator: usize) -> bool {
    allocator_completion::enabled() && allocator_completion::pool_idle(allocator)
}

/// The exact free-head CAS runs inside the current owner admission lock;
/// only a successful CAS creates a producer obligation.
pub fn reserve_allocator_pool(allocator: usize, claim: impl FnOnce() -> bool) -> AllocatorPoolClaim {
    if !allocator_completion::enabled() { return AllocatorPoolClaim::Refused; }
    allocator_completion::reserve_pool(allocator, claim)
}

pub(crate) type AllocatorTicket = std::sync::Arc<allocator_completion::Ticket>;

pub(crate) fn allocator_tracking() -> bool {
    allocator_completion::enabled()
}

/// A title-private reset caller can ignore a failed HRESULT. In this
/// experimental mode a refusal must not return to that caller, nor can a
/// dropped submission be followed by a successful title queue signal.
pub(crate) fn allocator_fault(reason: &str) -> ! {
    #[cfg(windows)]
    crate::host::fail(format_args!("allocator completion contract: {reason}"));
    #[cfg(not(windows))]
    {
        tracing::error!(reason, "allocator completion contract");
        std::process::abort();
    }
}

#[cfg(windows)]
pub(crate) fn require_distinct_lists(lists: &[This]) {
    if allocator_tracking() && !distinct_lists(lists) {
        allocator_fault("null or repeated list in tracked submission; immutable replay is not implemented");
    }
}

#[cfg(windows)]
fn distinct_lists(lists: &[This]) -> bool {
    let mut seen = std::collections::HashSet::new();
    lists.iter().all(|&list| !list.is_null() && seen.insert(list as usize))
}

#[cfg(all(test, windows))]
#[test]
fn allocator37_distinct_list_admission() {
    let first = 0x1000usize as This;
    let second = 0x2000usize as This;
    assert!(distinct_lists(&[]));
    assert!(distinct_lists(&[first, second]));
    assert!(!distinct_lists(&[first, second, first]));
    assert!(!distinct_lists(&[first, std::ptr::null()]));
}

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
    completion: std::sync::Arc<allocator_completion::Owner>,
}

impl Drop for Allocator {
    fn drop(&mut self) {
        if allocator_completion::enabled() {
            allocator_completion::forget(self as *const Self as usize);
        }
    }
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// Four inline-state flag bytes at 0x140..0x144, before either root header table.
    inline_flags: [u8; 4],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Upload>>,
    #[cfg(windows)]
    host: Option<crate::host::HostList>,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    #[cfg(windows)]
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    #[cfg(windows)]
    gate: Vec<ValueWait>,
    /// Closed sparse/private recording retained by the guest list until
    /// Reset or final Release. Each detached occurrence owns a separate
    /// Arc to the same immutable command/descriptor/upload recording.
    #[cfg(windows)]
    retained: Option<RetainedRecording>,
    /// A failed allocation while cutting a memory wait moved it ahead of
    /// already-recorded commands (legacy approximation). Do not silently
    /// reuse that approximation for an exact private recording.
    #[cfg(windows)]
    degraded_cut: bool,
    /// With `VICTORY_THIN=1`, of a list the title has: what it wrote down
    /// ([`thin`]; then there is no `host`).
    #[cfg(windows)]
    thin: thin::Front,
    // Drop this after the recording's host, cut parts and thin front.
    allocator_recording: allocator_completion::RecordingCell,
    // A thin front's submission ticket moves to its private back list only
    // while the queue unfolds it. It is never attached to the pooled list.
    #[cfg(windows)]
    allocator_transfer: std::sync::Mutex<Option<AllocatorTicket>>,
    /// Exact closed, repeatable recording detached from this title list.
    /// Reset abandons this reference, not an in-flight submission's.
    #[cfg(windows)]
    detached_replay: Option<std::sync::Arc<HostCut>>,
}

impl Drop for List {
    fn drop(&mut self) {
        if allocator_completion::enabled() {
            allocator_completion::forget_list(self as *const Self as usize);
        }
        let address = self as *const Self as usize;
        VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner())
            .retain(|&(list, _)| list != address);
    }
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
#[cfg(windows)]
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, inline_flags) == 0x140);
const _: () = assert!(offset_of!(List, graphics_root_headers) == 0x144);
const _: () = assert!(offset_of!(List, compute_root_headers) == 0x344);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x564);

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    with_state_on(host_list(this), this, f);
}

/// As [`with_state`], for a call that only changes what the next draw or
/// dispatch binds, which records nothing until then: not counted as a title
/// call ([`crate::host::HostList::title_call`]); an indirect execution held
/// back may still be joined if the binding stays as it was
/// ([`crate::indirect::merge`]).
#[cfg(windows)]
fn with_binding(this: This, f: impl FnOnce(&mut crate::draw::State)) {
    with_state_on(host_list_held(this), this, |_, s| f(s));
}

/// As [`with_state`], with `list`, the host list of `this` as it was taken.
#[cfg(windows)]
fn with_state_on(
    list: Option<&crate::host::HostList>,
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    let Some(list) = list else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(list, &mut state.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Work of ours at a place in a title list (DLSS in place of the title's
/// FidelityFX upscaling, `crate::streamline`): it is given the host list
/// there and says whether it recorded into it; if it did, what the title set
/// is set again before the title's next draw or dispatch.
#[cfg(windows)]
pub(crate) type External = Box<dyn FnOnce(&crate::host::HostList) -> bool + Send>;

/// Runs `work` at this place of title list `this`: now, or, with
/// `VICTORY_THIN=1`, when the list's calls are translated (in their order).
/// False if the list records nowhere.
#[cfg(windows)]
pub(crate) fn external(this: This, work: External) -> bool {
    if this.is_null() {
        return false;
    }
    let work = match thin::put_external(this, work) {
        Ok(()) => return true,
        Err(work) => work,
    };
    if host_list(this).is_none() {
        return false;
    }
    run_external(this, work);
    true
}

/// [`external`]'s work on the list that records `this`'s calls.
#[cfg(windows)]
fn run_external(this: This, work: External) {
    with_state(this, |host, state| {
        host.forbid_synchronous_replay();
        if work(host) {
            state.replay(host);
        }
    });
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
#[cfg(windows)]
pub(crate) fn tables_done(lists: &[This]) {
    // Only the synchronous path leaves the same recording available for
    // another submission. Detached lists still return tables on completion.
    static RETAIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *RETAIN.get_or_init(|| std::env::var_os("VICTORY_RETAIN_DYNAMIC_TABLES").is_some_and(|v| v == "1")) {
        return;
    }
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists.
        let list = unsafe { &*this.cast::<List>() };
        // Retained draw state is owned by the recording, not the empty
        // guest placeholder. Never return its table slots at a fence.
        if list.retained.is_some() || (allocator_tracking() && list.allocator_recording.lock().unwrap_or_else(|e| e.into_inner())
            .as_ref().is_some_and(|r| r.retain_synchronous_recording())) {
            continue;
        }
        if list.earlier.is_empty() {
            let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
            if !state.retains_native_tables() {
                state.tables_done();
            }
        }
    }
}

/// The host list behind a title list, if there is a host GPU, for a call
/// that records into it: counted as a title call, which records an
/// indirect execution held back first ([`crate::host::HostList::title_call`]).
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    let list = host_list_held(this)?;
    // A later synchronous Execute may name an already-detached recording.
    // It is closed and potentially still queued elsewhere: do not flush
    // recording-time work or count a diagnostic lookup as a new call.
    if unsafe { (*this.cast::<List>()).retained.is_some() } {
        return Some(list);
    }
    list.title_call();
    Some(list)
}

/// As [`host_list`], not counted as a title call and recording nothing:
/// for an indirect execution, which may join the one held back
/// ([`crate::indirect::merge`]), and for calls that only change the binding
/// ([`with_binding`]).
#[cfg(windows)]
fn host_list_held<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    if let Some(retained) = &list.retained {
        // The synchronous uncut queue path can follow an earlier held
        // submission. It must execute the retained recording, not the
        // empty host list reserved for Reset.
        if retained.group.hosts.len() == 1 {
            return retained.group.hosts.first();
        }
    }
    list.host.as_ref()
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
#[cfg(windows)]
pub(crate) struct Detached {
    body: DetachedBody,
    thin_resources: Option<thin::SubmissionResources>,
    allocator: Option<AllocatorTicket>,
}

#[cfg(windows)]
enum DetachedBody {
    Single {
        host: crate::host::HostList,
        uploads: Vec<Upload>,
        state: crate::draw::State,
    },
    Cut {
        group: std::sync::Arc<HostCut>,
        piece: usize,
    },
}

/// Every cut piece owns the entire recording. Neither a completed
/// head nor an abandoned tail can recycle another piece's scratch,
/// title uploads, or shared descriptor state while a consumer exists.
#[cfg(windows)]
struct CutRecording<H, U, S> {
    hosts: Vec<H>,
    uploads: U,
    state: S,
    ran: Vec<std::sync::atomic::AtomicBool>,
}

#[cfg(windows)]
type HostCut = CutRecording<crate::host::HostList, Vec<Upload>, crate::draw::State>;

#[cfg(windows)]
struct RetainedRecording {
    group: std::sync::Arc<HostCut>,
    waits: Vec<Vec<ValueWait>>,
}

#[cfg(windows)]
impl RetainedRecording {
    fn new(hosts: Vec<crate::host::HostList>, uploads: Vec<Upload>,
        state: crate::draw::State, waits: Vec<Vec<ValueWait>>) -> Self {
        assert_eq!(hosts.len(), waits.len());
        // Even ordinary siblings of a sparse cut recording can be
        // submitted more than once. Use the established per-occurrence
        // host path for every piece, not only the sparse piece.
        for host in &hosts {
            host.retain_detached_replay();
        }
        Self { group: CutRecording::new(hosts, uploads, state), waits }
    }

    fn pieces(&self, ticket: Option<AllocatorTicket>) -> Vec<(Vec<ValueWait>, Detached)> {
        self.waits.iter().cloned().enumerate().map(|(piece, waits)| {
            let part_ticket = if piece + 1 == self.waits.len() {
                ticket.clone()
            } else { ticket.as_ref().map(|t| t.fork()) };
            (waits, Detached::cut(self.group.clone(), piece, part_ticket))
        }).collect()
    }

    fn cut(&self) -> bool {
        self.waits.len() > 1 || self.waits.iter().any(|waits| !waits.is_empty())
    }
}

#[cfg(windows)]
impl<H, U, S> CutRecording<H, U, S> {
    fn new(hosts: Vec<H>, uploads: U, state: S) -> std::sync::Arc<Self> {
        assert!(!hosts.is_empty());
        let ran = (0..hosts.len()).map(|_| std::sync::atomic::AtomicBool::new(false)).collect();
        std::sync::Arc::new(Self { hosts, uploads, state, ran })
    }

    /// Called only by the existing completed-flight recycling path.
    /// A last reference with any unrun piece is discarded, not pooled.
    fn finish(group: std::sync::Arc<Self>, piece: usize, ran: bool) -> Option<Self> {
        use std::sync::atomic::Ordering::{Acquire, Release};
        if ran {
            group.ran[piece].store(true, Release);
        }
        let group = std::sync::Arc::try_unwrap(group).ok()?;
        group.ran.iter().all(|p| p.load(Acquire)).then_some(group)
    }
}

#[cfg(windows)]
fn cut_recording_owners() -> bool {
    if crate::queue::strict_wait_evidence() { return true; }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CUT_RECORDING_OWNERS").is_some_and(|v| v == "1"))
}

#[cfg(all(test, windows))]
mod cut_owner42_tests {
    use super::CutRecording;
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

    struct Held(Arc<AtomicUsize>, usize);
    impl Drop for Held {
        fn drop(&mut self) {
            self.0.fetch_or(self.1, Ordering::Relaxed);
        }
    }

    #[test]
    fn cut_owner42_recycle_waits_for_every_piece() {
        let dropped = Arc::new(AtomicUsize::new(0));
        let group = CutRecording::new(
            vec![Held(dropped.clone(), 1), Held(dropped.clone(), 2)],
            Held(dropped.clone(), 4), Held(dropped.clone(), 8));
        let head = group.clone();
        let tail = group;
        assert!(CutRecording::finish(head, 0, true).is_none());
        assert_eq!(dropped.load(Ordering::Relaxed), 0);
        // The tail owns the exact earlier host and descriptor state.
        assert_eq!(tail.hosts[0].1, 1);
        assert_eq!(tail.hosts[1].1, 2);
        let finished = CutRecording::finish(tail, 1, true).unwrap();
        assert_eq!(finished.hosts.len(), 2);
        assert_eq!(dropped.load(Ordering::Relaxed), 0);
        drop(finished);
        assert_eq!(dropped.load(Ordering::Relaxed), 15);
    }

    #[test]
    fn cut_owner42_abandoned_tail_does_not_free_head_or_allow_pooling() {
        let dropped = Arc::new(AtomicUsize::new(0));
        let group = CutRecording::new(
            vec![Held(dropped.clone(), 1), Held(dropped.clone(), 2)],
            Held(dropped.clone(), 4), Held(dropped.clone(), 8));
        let head = group.clone();
        // A held tail is removed without executing.
        drop(group);
        assert_eq!(dropped.load(Ordering::Relaxed), 0);
        assert!(CutRecording::finish(head, 0, true).is_none());
        assert_eq!(dropped.load(Ordering::Relaxed), 15);
    }

    #[test]
    fn cut_owner42_late_recycle_and_unrun_piece_do_not_credit_each_other() {
        let group = CutRecording::new(vec![10, 20, 30], (), ());
        let first = group.clone();
        let second = group.clone();
        // A later flight may be reaped first. Keep the exact indices.
        assert!(CutRecording::finish(second, 1, true).is_none());
        assert!(CutRecording::finish(group, 2, false).is_none());
        assert!(CutRecording::finish(first, 0, true).is_none());
        let group = CutRecording::new(vec![10, 20, 30], (), ());
        let first = group.clone();
        let second = group.clone();
        assert!(CutRecording::finish(second, 1, true).is_none());
        assert!(CutRecording::finish(group, 2, true).is_none());
        let done = CutRecording::finish(first, 0, true).unwrap();
        assert_eq!(done.hosts, [10, 20, 30]);
    }

    #[test]
    fn cpu_b82_detached_replay_preserves_exact_ordinary_owner_until_reset_and_last_flight() {
        // A retained guest owner keeps the same immutable recording across
        // separate Execute calls, including an occurrence held behind a wait.
        // Its descriptor state owns the ordinary fallback independently of
        // the sparse generation, just like the real HostList fallback pair.
        let ordinary = Arc::new(123);
        let weak = Arc::downgrade(&ordinary);
        let guest = CutRecording::new(vec![10], vec![20], ordinary.clone());
        let first = guest.clone();
        let pending = guest.clone();
        assert!(Arc::ptr_eq(&first, &pending));
        assert!(CutRecording::finish(first, 0, true).is_none());
        assert_eq!(guest.hosts, [10]);
        assert_eq!(guest.uploads, [20]);
        assert!(Arc::ptr_eq(&guest.state, &ordinary));
        let repeated = guest.clone();
        // Guest Reset can occur while both occurrences are queued.
        drop(guest);
        drop(ordinary);
        assert_eq!(weak.strong_count(), 1);
        assert!(CutRecording::finish(pending, 0, true).is_none());
        assert_eq!(weak.strong_count(), 1);
        let landed = CutRecording::finish(repeated, 0, true).unwrap();
        assert_eq!(landed.hosts, [10]);
        drop(landed);
        assert_eq!(weak.strong_count(), 0);
    }

    #[test]
    fn cpu_b82_cut_replay_keeps_all_siblings_until_every_occurrence_lands() {
        let dropped = Arc::new(AtomicUsize::new(0));
        let guest = CutRecording::new(
            vec![Held(dropped.clone(), 1), Held(dropped.clone(), 2)],
            Held(dropped.clone(), 4), Held(dropped.clone(), 8));
        let first_head = guest.clone();
        let first_tail = guest.clone();
        let second_head = guest.clone();
        let second_tail = guest.clone();
        assert!(CutRecording::finish(first_head, 0, true).is_none());
        assert!(CutRecording::finish(first_tail, 1, true).is_none());
        drop(guest);
        assert!(CutRecording::finish(second_head, 0, true).is_none());
        assert_eq!(dropped.load(Ordering::Relaxed), 0);
        let landed = CutRecording::finish(second_tail, 1, true).unwrap();
        drop(landed);
        assert_eq!(dropped.load(Ordering::Relaxed), 15);
    }

    #[test]
    fn cpu_b82_retained_cut_occurrences_reapply_wait_boundaries_in_order() {
        let mut parts = vec![(Vec::<u32>::new(), Vec::new(), Vec::new())];
        // The first and second executions of the same two-piece recording
        // are separated by the actual second-piece wait on each occurrence.
        // An intervening uncut command must not be lost or moved ahead.
        assert_eq!(super::append_retained_pieces(&mut parts, vec![(vec![], 10), (vec![7], 20)]), 2);
        assert_eq!(super::append_retained_pieces(&mut parts, vec![(vec![], 30)]), 1);
        assert_eq!(super::append_retained_pieces(&mut parts, vec![(vec![], 10), (vec![7], 20)]), 2);
        assert_eq!(parts, [
            (vec![], vec![10], vec![0]),
            (vec![7], vec![20, 30, 10], vec![0, 1, 2]),
            (vec![7], vec![20], vec![0]),
        ]);
        // A wait before the first piece is also reapplied, even when the
        // preceding submission's final piece has the same wait.
        assert_eq!(super::append_retained_pieces(&mut parts, vec![(vec![7], 40)]), 1);
        assert_eq!(parts.last(), Some(&(vec![7], vec![40], vec![0])));
        let (empty, counts) = super::detach_parts_counted(&[], &[]);
        assert!(empty.is_empty() && counts.is_empty());
        let a = 0x1000usize as crate::object::This;
        let b = 0x2000usize as crate::object::This;
        assert!(!super::exact_suffix_source(&[a], a, false));
        assert!(super::exact_suffix_source(&[a], a, true));
        assert!(super::exact_suffix_source(&[a], b, false));
    }

    #[test]
    fn cpu_b82_private_detach_refuses_lost_recording_or_wait_without_changing_baseline() {
        use super::private_detach_problem;
        assert!(private_detach_problem(true, false, true, true, true).is_none());
        assert!(private_detach_problem(true, false, false, false, true).is_none());
        assert!(private_detach_problem(true, false, false, true, true).is_some());
        assert!(private_detach_problem(true, true, true, true, true).is_some());
        assert!(private_detach_problem(true, false, true, false, false).is_some());
        assert!(private_detach_problem(false, true, false, true, false).is_none());
    }
}

#[cfg(windows)]
impl Detached {
    /// Only a move-owned recording can promise that its private readback
    /// buffers cannot be issued again before the relay has consumed them.
    pub(crate) fn exclusive_readback_owner(&self) -> bool {
        matches!(&self.body, DetachedBody::Single { .. })
    }

    fn single(host: crate::host::HostList, uploads: Vec<Upload>, state: crate::draw::State, allocator: Option<AllocatorTicket>) -> Self {
        Self { body: DetachedBody::Single { host, uploads, state }, thin_resources: None, allocator }
    }

    fn cut(group: std::sync::Arc<HostCut>, piece: usize, allocator: Option<AllocatorTicket>) -> Self {
        Self { body: DetachedBody::Cut { group, piece }, thin_resources: None, allocator }
    }
    pub(crate) fn keep_thin_resources(&mut self, resources: thin::SubmissionResources) {
        self.thin_resources = Some(resources);
    }

    pub(crate) fn host(&self) -> &crate::host::HostList {
        match &self.body {
            DetachedBody::Single { host, .. } => host,
            DetachedBody::Cut { group, piece } => &group.hosts[*piece],
        }
    }

    /// Releases this list's dynamic descriptor slots once its GPU submission
    /// has completed, without waiting for the full `bury_lag` allocator delay.
    pub(crate) fn release_tables(&mut self) {
        if let DetachedBody::Single { state, .. } = &mut self.body {
            state.tables_done();
        }
    }

    /// Called after the exact host submission has completed and readbacks
    /// have landed, before publishing the corresponding title signals.
    pub(crate) fn allocator_done(&mut self) {
        if let Some(ticket) = self.allocator.take() {
            ticket.completed();
        }
    }

    pub(crate) fn allocator_started(&self) {
        if let Some(ticket) = &self.allocator {
            ticket.started();
        }
    }

    pub(crate) fn allocator_sent_to_relay(&self) {
        if let Some(ticket) = &self.allocator {
            ticket.sent_to_relay();
        }
    }

    pub(crate) fn allocator_sync_signalled(&self) {
        if let Some(ticket) = &self.allocator {
            ticket.sync_signalled();
        }
    }
}

/// A host list that has run and waits to be used again, and the bytes of
/// upload memory it keeps.
#[cfg(windows)]
struct Idle(crate::host::HostList, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
#[cfg(windows)]
static IDLE: std::sync::Mutex<(Vec<Idle>, u64)> = std::sync::Mutex::new((Vec::new(), 0));

/// The most host lists kept idle (128 were too few: flights land several at
/// a time, so lists were thrown away and others made in the same frame, with
/// their preludes and buffers, 12 % of the submitting thread in the opening,
/// profile cpu-1), and the most upload memory they may keep
/// between them (a list keeps scratch chunks over a reset only while lists
/// do not share them, `VICTORY_SCRATCH_POOL=0`).
#[cfg(windows)]
const IDLE_MOST: (usize, u64) = (512, 256 << 20);

/// Whether host lists that have run are used again (on by default;
/// `VICTORY_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_POOL").is_none_or(|v| v != "0"))
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one.
#[cfg(windows)]
fn fresh_list() -> Option<crate::host::HostList> {
    let idle = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = idle.0.pop();
        if let Some(Idle(_, bytes)) = &taken {
            idle.1 -= bytes;
        }
        taken
    };
    match idle {
        Some(Idle(list, _)) => Some(list),
        None => crate::host::host().and_then(|h| h.new_list().ok()),
    }
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are reset and
/// kept for [`fresh_list`].
#[cfg(windows)]
pub(crate) fn recycle(mut lists: Vec<Detached>, ran: &[usize]) {
    for &i in ran {
        lists[i].allocator_done();
    }
    if !pools() {
        return;
    }
    for (i, Detached { body, thin_resources, allocator }) in lists.into_iter().enumerate() {
        drop(allocator);
        match body {
            DetachedBody::Single { host, uploads, state } => {
                drop(state);
                drop(uploads);
                drop(thin_resources);
                if ran.contains(&i) {
                    recycle_host(host);
                }
            }
            DetachedBody::Cut { group, piece } => {
                // Earlier pieces may already have landed, but none is
                // reset until the complete recording has no other owner.
                if let Some(CutRecording { hosts, uploads, state, .. }) =
                    CutRecording::finish(group, piece, ran.contains(&i))
                {
                    drop(state);
                    drop(uploads);
                    drop(thin_resources);
                    for host in hosts {
                        recycle_host(host);
                    }
                }
            }
        }
    }
}

#[cfg(windows)]
fn recycle_host(host: crate::host::HostList) {
    if IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len() >= IDLE_MOST.0 {
        return;
    }
    // Only after actual completion, with no other recording owner.
    host.reset();
    let bytes = host.scratch_kept();
    let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    if idle.0.len() < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1 {
        idle.0.push(Idle(host, bytes));
        idle.1 += bytes;
    }
}

/// Repeated execution of a detached single-part recording uses its actual
/// closed host list and the original resource/descriptor owners, not the
/// empty replacement list left for Reset. Each execution claims a new
/// allocator ticket after the previous one has completed.
#[cfg(windows)]
fn claim_retained_body<T>(
    recording: &mut allocator_completion::Recording,
    cached: Option<std::sync::Arc<T>>,
    first: impl FnOnce() -> std::sync::Arc<T>,
) -> Option<(std::sync::Arc<T>, AllocatorTicket)> {
    let ticket = recording.claim_synchronous(true)?;
    Some((cached.unwrap_or_else(first), ticket))
}

#[cfg(windows)]
fn detached_replay(list: &mut List) -> Option<Detached> {
    if !allocator_tracking() || !list.earlier.is_empty() || !list.gate.is_empty()
        || list.allocator_transfer.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
        return None;
    }
    let cached = list.detached_replay.clone();
    if cached.as_ref().is_some_and(|body| !body.hosts[0].synchronous_replayable()) {
        allocator_fault("retained recording is no longer replayable");
    }
    if cached.is_none() && !list.host.as_ref().is_some_and(|h|
        !h.needs_serial_execution() && h.synchronous_replayable()) {
        return None;
    }
    let fresh = if cached.is_none() {
        Some(fresh_list().unwrap_or_else(|| allocator_fault("no replacement list for retained recording")))
    } else { None };
    let cell = list.allocator_recording.clone();
    let mut recording = cell.lock().unwrap_or_else(|e| e.into_inner());
    let admitted = recording.as_mut().and_then(|r| claim_retained_body(r, cached, || {
        let fresh = fresh.expect("first detached recording");
        fresh.leave_open();
        let host = list.host.replace(fresh).expect("checked host recording");
        host.close_if_left_open();
        let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
        let state = std::mem::take(&mut *list.state.lock().unwrap_or_else(|e| e.into_inner()));
        CutRecording::new(vec![host], uploads, state)
    }));
    drop(recording);
    let Some((body, ticket)) = admitted else {
        allocator_fault("repeated detached recording is open, stale or still in flight");
    };
    list.detached_replay = Some(body.clone());
    Some(Detached::cut(body, 0, Some(ticket)))
}

#[cfg(all(test, windows))]
#[test]
fn serial41_detached_replay_retains_exact_body_and_distinct_execution() {
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
    struct Body(Arc<AtomicUsize>);
    impl Drop for Body {
        fn drop(&mut self) { self.0.fetch_add(1, Ordering::Relaxed); }
    }
    let dropped = Arc::new(AtomicUsize::new(0));
    let owner = Arc::new(allocator_completion::Owner::default());
    let mut recording = owner.begin();
    recording.close();
    let (mut first, a) = claim_retained_body(&mut recording, None,
        || Arc::new(Body(dropped.clone()))).unwrap();
    let cache = first.clone();
    assert!(Arc::get_mut(&mut first).is_none());
    assert!(claim_retained_body(&mut recording, Some(cache.clone()), || panic!("rebuild")).is_none());
    a.started();
    a.sent_to_relay();
    assert!(claim_retained_body(&mut recording, Some(cache.clone()), || panic!("rebuild")).is_none());
    a.completed();
    let (second, b) = claim_retained_body(&mut recording, Some(cache.clone()),
        || panic!("rebuild")).unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    assert!(!Arc::ptr_eq(&a, &b));
    // Simulate reset of the title list while the next flight is held.
    drop(cache);
    assert!(Arc::try_unwrap(first).is_err());
    assert_eq!(dropped.load(Ordering::Relaxed), 0);
    a.completed();
    assert!(!owner.reset());
    b.started();
    b.completed();
    assert!(owner.reset());
    assert!(claim_retained_body(&mut recording, Some(second.clone()), || panic!("stale rebuild")).is_none());
    drop(second);
    assert_eq!(dropped.load(Ordering::Relaxed), 1);
}

#[cfg(all(test, windows))]
#[test]
fn serial41_detached_replay_refuses_one_shot_and_lost_admission() {
    use std::sync::Arc;
    for lost in [false, true] {
        let owner = Arc::new(allocator_completion::Owner::default());
        let mut recording = owner.begin();
        recording.close();
        let body = Arc::new(17u32);
        let ticket = if lost {
            claim_retained_body(&mut recording, Some(body.clone()), || panic!("rebuild")).unwrap().1
        } else {
            recording.claim_submission().unwrap()
        };
        if !lost {
            ticket.started();
            ticket.completed();
        }
        drop(ticket);
        assert!(claim_retained_body(&mut recording, Some(body), || panic!("rebuild")).is_none());
        assert_eq!(owner.reset(), !lost);
    }
}

#[cfg(all(test, windows))]
#[test]
fn serial42_cut_group_retains_all_pieces_and_shared_owners() {
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
    struct Held(Arc<AtomicUsize>, usize);
    impl Drop for Held {
        fn drop(&mut self) { self.0.fetch_or(self.1, Ordering::Relaxed); }
    }
    let dropped = Arc::new(AtomicUsize::new(0));
    let group = CutRecording::new(
        vec![Held(dropped.clone(), 1), Held(dropped.clone(), 2)],
        Held(dropped.clone(), 4), Held(dropped.clone(), 8));
    let owner = Arc::new(allocator_completion::Owner::default());
    let mut recording = owner.begin();
    recording.close();
    let tail_ticket = recording.claim_submission().unwrap();
    let head_ticket = tail_ticket.fork();
    let head = group.clone();
    let tail = group;
    // Earlier piece lands; the tail remains held at a queue wait.
    head_ticket.started();
    head_ticket.completed();
    drop(head);
    drop(head_ticket);
    assert_eq!(dropped.load(Ordering::Relaxed), 0);
    assert_eq!(tail.hosts.len(), 2);
    assert!(!owner.reset());
    tail_ticket.started();
    tail_ticket.completed();
    drop(tail);
    assert_eq!(dropped.load(Ordering::Relaxed), 15);
    assert!(owner.reset());
}

#[cfg(all(test, windows))]
#[test]
fn serial42_abandoned_tail_cannot_release_earlier_inflight_scratch() {
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
    struct Held(Arc<AtomicUsize>);
    impl Drop for Held {
        fn drop(&mut self) { self.0.fetch_add(1, Ordering::Relaxed); }
    }
    let dropped = Arc::new(AtomicUsize::new(0));
    let group = CutRecording::new(vec![Held(dropped.clone()), Held(dropped.clone())],
        Held(dropped.clone()), Held(dropped.clone()));
    let head = group.clone();
    let owner = Arc::new(allocator_completion::Owner::default());
    let mut recording = owner.begin();
    recording.close();
    let tail = recording.claim_submission().unwrap();
    let first = tail.fork();
    first.started();
    first.sent_to_relay();
    drop(group);
    drop(tail); // admitted tail lost, not completion
    assert_eq!(dropped.load(Ordering::Relaxed), 0);
    assert!(!owner.reset());
    first.completed();
    drop(head);
    assert_eq!(dropped.load(Ordering::Relaxed), 4);
    assert!(!owner.reset()); // loss of the tail still poisons this epoch
}

/// A wait for a memory value recorded into list `this`, with waits cut
/// into lists (`crate::queue::cuts`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
/// shortcut: a bottom-of-pipe write is done when its part has run, not at
/// its place in the part: a queue waiting for it starts later than on the
/// console, never earlier, and nothing can wait for itself that way (a
/// part has no wait after its first work).
#[cfg(windows)]
fn cut(this: This, wait: ValueWait) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = fresh_list() else {
        if crate::queue::strict_wait_evidence() || has_private_recording(list) {
            crate::host::fail(format_args!("cannot split a recording at its actual memory wait"));
        }
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no host list for the part after a wait: the wait moves to the part's start"));
        list.degraded_cut = true;
        list.gate.push(wait);
        return;
    };
    current.close();
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(parts = list.earlier.len() + 2, "a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: done });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay(host);
    }
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
#[cfg(windows)]
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    let list = unsafe { &*this.cast::<List>() };
    list.retained.as_ref().is_some_and(RetainedRecording::cut)
        || !list.earlier.is_empty() || !list.gate.is_empty()
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
#[cfg(windows)]
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

#[cfg(windows)]
fn has_private_recording(list: &List) -> bool {
    list.retained.is_some()
        || list.host.as_ref().is_some_and(|host| host.needs_serial_execution())
        || list.earlier.iter().any(|part| part.host.needs_serial_execution())
}

/// A private recording cannot be silently discarded if making its next
/// recording placeholder fails, nor can an approximated memory wait be
/// presented as an exact cut. Preserve legacy behavior for ordinary lists.
#[cfg(windows)]
fn private_detach_problem(private: bool, degraded_cut: bool, cut_path: bool,
    has_cut: bool, placeholder: bool) -> Option<&'static str> {
    if !private { return None; }
    if degraded_cut { return Some("private recording has an unrecordable memory wait cut"); }
    if has_cut && !cut_path { return Some("cut private recording must execute through its retained waits"); }
    if !placeholder { return Some("cannot allocate a reset placeholder for a required private recording"); }
    None
}

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a new, closed host list for its next reset, as
/// [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has one part and that part is in the entry being filled; otherwise
/// the second naming is dropped (logged once).
#[cfg(windows)]
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    detach_parts_inner(lists, None, &[])
}

/// One count per original occurrence, in input order. Zero for a null
/// input or for a nonnull occurrence that was not actually captured.
/// The accepted-call consumer distinguishes these before publishing.
#[cfg(windows)]
pub(crate) fn detach_parts_counted(lists: &[This], prefix: &[This]) -> (Parts, Vec<usize>) {
    let mut counts = vec![0; lists.len()];
    let parts = detach_parts_inner(lists, Some(&mut counts), prefix);
    (parts, counts)
}

/// Prefix detachment replaces ordinary host lists with fresh placeholders.
/// Only an actual retained original can prove another occurrence after
/// that separate detachment. Same-entry replay within the suffix is
/// handled by the existing seen/order path.
#[cfg(windows)]
fn exact_suffix_source(prefix: &[This], this: This, retained: bool) -> bool {
    !prefix.contains(&this) || retained
}

#[cfg(windows)]
fn detach_parts_inner(lists: &[This], mut counts: Option<&mut [usize]>, prefix: &[This]) -> Parts {
    require_distinct_lists(lists);
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    // The lists taken: where its one host list is (entry, place), or none
    // for a list of several parts.
    let mut seen: Vec<(This, Option<(usize, usize)>)> = Vec::new();
    for (occurrence, &this) in lists.iter().enumerate() {
        // Report only after the actual ordered append succeeds. Legacy
        // callers retain their existing behavior without this allocation.
        let mut captured = |n| {
            if let Some(counts) = counts.as_deref_mut() { counts[occurrence] = n; }
        };
        if this.is_null() {
            continue;
        }
        if !prefix.is_empty() {
            // SAFETY: same live submitted list contract as below. A
            // fresh placeholder cannot prove the original repeated use.
            let retained = unsafe { &*this.cast::<List>() }.retained.is_some();
            if !exact_suffix_source(prefix, this, retained) { continue; }
        }
        if let Some(&(_, at)) = seen.iter().find(|(t, _)| *t == this) {
            match at {
                Some((entry, place)) if entry + 1 == parts.len() => {
                    parts[entry].2.push(place);
                    captured(1);
                }
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!("a list named twice by a submission that waits for memory values runs once")
                    });
                }
            }
            continue;
        }
        // Retained recordings can cross wait boundaries and Execute calls.
        // Unlike ordinary detached lists, every naming has a live owner.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        if let Some(retained) = &list.retained {
            // A tracked move-only private recording cannot be replayed by
            // borrowing a completed ticket from its earlier occurrence.
            let Ok(ticket) = submission_ticket(list) else { continue };
            captured(append_retained_pieces(&mut parts, retained.pieces(ticket)));
            continue;
        }
        if let Some(detached) = detached_replay(list) {
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            seen.push((this, Some((entry, place))));
            captured(1);
            continue;
        }
        let private = has_private_recording(list);
        let fresh = fresh_list();
        if let Some(problem) = private_detach_problem(private, list.degraded_cut, true,
            !list.earlier.is_empty() || !list.gate.is_empty(), fresh.is_some()) {
            crate::host::fail(format_args!("{problem}"));
        }
        let Some(fresh) = fresh else {
            if allocator_tracking() { allocator_fault("could not allocate replacement for cut list"); }
            continue;
        };
        // A new host list is open; the title's next call on its list is a
        // reset, which finds it so (or wants it closed).
        fresh.leave_open();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let Ok(ticket) = submission_ticket(list) else { continue };
        let Some(host) = list.host.replace(fresh) else {
            if allocator_tracking() {
                allocator_fault("cut recording had no actual host list");
            }
            continue;
        };
        // (Submitted again without a reset: it runs closed, empty.)
        host.close_if_left_open();
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
        let state = std::mem::take(&mut *list.state.lock().unwrap_or_else(|e| e.into_inner()));
        if host.needs_serial_execution() || earlier.iter().any(|part| part.host.needs_serial_execution()) {
            let (mut waits, mut hosts): (Vec<_>, Vec<_>) =
                earlier.into_iter().map(|part| (part.waits, part.host)).unzip();
            waits.push(gate);
            hosts.push(host);
            let retained = RetainedRecording::new(hosts, uploads, state, waits);
            captured(append_retained_pieces(&mut parts, retained.pieces(ticket)));
            list.retained = Some(retained);
            continue;
        }
        let single = earlier.is_empty() && gate.is_empty();
        let pieces: Vec<(Vec<ValueWait>, Detached)> =
            if cut_recording_owners() && !earlier.is_empty() {
                let (mut waits, mut hosts): (Vec<_>, Vec<_>) =
                    earlier.into_iter().map(|p| (p.waits, p.host)).unzip();
                waits.push(gate);
                hosts.push(host);
                let group = CutRecording::new(hosts, uploads, state);
                waits.into_iter().enumerate().map(|(i, waits)| {
                    let part_ticket = if i + 1 == group.hosts.len() { ticket.clone() } else { ticket.as_ref().map(|t| t.fork()) };
                    (waits, Detached::cut(group.clone(), i, part_ticket))
                }).collect()
            } else {
                let mut pieces: Vec<_> = earlier.into_iter().map(|part| {
                    (part.waits, Detached::single(part.host, Vec::new(), Default::default(), ticket.as_ref().map(|t| t.fork())))
                }).collect();
                pieces.push((gate, Detached::single(host, uploads, state, ticket)));
                pieces
            };
        let mut last = None;
        let mut count = 0;
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            count += 1;
            last = Some((entry, place));
        }
        seen.push((this, if single { last } else { None }));
        captured(count);
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

#[cfg(windows)]
fn append_retained_pieces<W, D>(
    parts: &mut Vec<(Vec<W>, Vec<D>, Vec<usize>)>,
    pieces: Vec<(Vec<W>, D)>,
) -> usize {
    let mut count = 0;
    for (waits, detached) in pieces {
        if !waits.is_empty() {
            parts.push((waits, Vec::new(), Vec::new()));
        }
        let (_, taken, order) = parts.last_mut().expect("initial queue part");
        order.push(taken.len());
        taken.push(detached);
        count += 1;
    }
    count
}

/// Takes the host sides of submitted lists (each once, however often the
/// submission names it) and leaves each list a new, closed host list for
/// its next reset: what was taken, and which of them run in what order.
#[cfg(windows)]
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    require_distinct_lists(lists);
    let mut taken: Vec<(This, Detached)> = Vec::new();
    let mut order = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(i) = taken.iter().position(|(t, _)| *t == this) {
            order.push(i);
            continue;
        }
        // A previous detached Execute may still be queued. Reuse its
        // immutable owner without touching the fresh recording placeholder.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        if let Some(retained) = &list.retained {
            if retained.cut() {
                crate::host::fail(format_args!("cut private recording must execute through its retained waits"));
            }
            let Ok(ticket) = submission_ticket(list) else { continue };
            order.push(taken.len());
            taken.push((this, Detached::cut(retained.group.clone(), 0, ticket)));
            continue;
        }
        if let Some(detached) = detached_replay(list) {
            order.push(taken.len());
            taken.push((this, detached));
            continue;
        }
        let private = has_private_recording(list);
        let fresh = fresh_list();
        if let Some(problem) = private_detach_problem(private, list.degraded_cut, false,
            !list.earlier.is_empty() || !list.gate.is_empty(), fresh.is_some()) {
            crate::host::fail(format_args!("{problem}"));
        }
        let Some(fresh) = fresh else {
            if allocator_tracking() { allocator_fault("could not allocate replacement for detached list"); }
            continue;
        };
        // A new host list is open; the title's next call on its list is a
        // reset, which finds it so (or wants it closed).
        fresh.leave_open();
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let (host, uploads, state, ticket) = {
            let Ok(ticket) = submission_ticket(list) else { continue };
            let Some(host) = list.host.replace(fresh) else {
                if allocator_tracking() {
                    allocator_fault("detached recording had no actual host list");
                }
                continue;
            };
            // (Submitted again without a reset: it runs closed, empty.)
            host.close_if_left_open();
            let uploads =
                std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
            let state =
                std::mem::take(&mut *list.state.lock().unwrap_or_else(|e| e.into_inner()));
            (host, uploads, state, ticket)
        };
        order.push(taken.len());
        let detached = if host.needs_serial_execution() {
            let retained = RetainedRecording::new(vec![host], uploads, state, vec![Vec::new()]);
            let detached = Detached::cut(retained.group.clone(), 0, ticket);
            list.retained = Some(retained);
            detached
        } else {
            Detached::single(host, uploads, state, ticket)
        };
        taken.push((this, detached));
    }
    (taken.into_iter().map(|(_, d)| d).collect(), order)
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
        completion: Default::default(),
    });
    if allocator_completion::enabled() {
        allocator_completion::register(std::ptr::from_ref(&*allocator) as usize, &allocator.completion);
    }
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let Ok(recording) = allocator_recording(allocator) else { return E_INVALIDARG };
    tracing::debug!(kind, "command list");
    #[cfg(windows)]
    let thin = thin::on();
    #[cfg(windows)]
    let list = if thin {
        let mut list = boxed(kind, pipeline, true);
        list.thin.begin(kind, pipeline);
        if let Some(recording) = &recording {
            list.thin.retain_translation(recording.translating());
        }
        list
    } else {
        boxed(kind, pipeline, false)
    };
    #[cfg(not(windows))]
    let list = boxed(kind, pipeline, false);
    *list.allocator_recording.lock().unwrap_or_else(|e| e.into_inner()) = recording;
    if allocator_completion::enabled() {
        allocator_completion::register_list(std::ptr::from_ref(&*list) as usize, &list.allocator_recording);
    }
    let hr = object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    #[cfg(all(windows, feature = "diagnostics"))]
    if hr == S_OK && !out.is_null() {
        // SAFETY: `out` was written by `hand_out`.
        crate::census::list_created(unsafe { *out } as usize);
    }
    hr
}

/// A list; with `thin` one whose calls are written down (it has no host list).
fn boxed(kind: u32, pipeline: This, thin: bool) -> Box<List> {
    #[cfg(not(windows))]
    let _ = thin;
    let list = Box::new(List {
        object: match (crate::device::newer(), thin) {
            (true, false) => Object::new(&NEWER_LIST_FUNCTIONS),
            (false, false) => Object::new(&LIST_FUNCTIONS),
            #[cfg(windows)]
            (true, true) => Object::new(&NEWER_THIN_FUNCTIONS),
            #[cfg(windows)]
            (false, true) => Object::new(&THIN_FUNCTIONS),
            #[cfg(not(windows))]
            _ => Object::new(&LIST_FUNCTIONS),
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        inline_flags: [0; 4],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        allocator_recording: Default::default(),
        #[cfg(windows)]
        allocator_transfer: Default::default(),
        #[cfg(windows)]
        detached_replay: None,
        #[cfg(windows)]
        host: crate::host::host().filter(|_| !thin).and_then(|h| match h.new_list() {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::warn!(error = %e, "no host command list");
                None
            }
        }),
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(windows)]
        earlier: Vec::new(),
        #[cfg(windows)]
        gate: Vec::new(),
        #[cfg(windows)]
        retained: None,
        #[cfg(windows)]
        degraded_cut: false,
        #[cfg(windows)]
        thin: Default::default(),
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(table) = crate::census::list_table(crate::device::newer(), thin) {
        list.object.set_table(table);
    }
    list
}

/// The plain function table of a list of this kind, for the call census to copy.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census_source(newer: bool, thin: bool) -> &'static [*const (); 160] {
    match (newer, thin) {
        (true, false) => &NEWER_LIST_FUNCTIONS.0,
        (false, false) => &LIST_FUNCTIONS.0,
        (true, true) => &NEWER_THIN_FUNCTIONS.0,
        (false, true) => &THIN_FUNCTIONS.0,
    }
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Do not pretend a submitted or currently recording allocator is idle.
/// This experimental contract deliberately does not wait for held queues.
/// The title's private reset caller may advance its serial even on a failed
/// HRESULT, so failure must be terminal rather than allowing unsafe reuse.
extern "system" fn allocator_reset(this: This) -> HRESULT {
    if !allocator_completion::enabled() {
        return S_OK;
    }
    let Some(owner) = allocator_completion::lookup(this as usize) else {
        allocator_fault("reset of unknown allocator");
    };
    if owner.reset() {
        S_OK
    } else {
        allocator_fault("reset refused: recording or submission still owns the epoch; title may ignore HRESULT");
    }
}

fn allocator_recording(allocator: This) -> Result<Option<allocator_completion::Recording>, ()> {
    allocator_recording_for_reset(allocator, false)
}

fn allocator_recording_for_reset(allocator: This, reset_x: bool) -> Result<Option<allocator_completion::Recording>, ()> {
    if !allocator_completion::enabled() { return Ok(None); }
    allocator_completion::lookup(allocator as usize).and_then(|owner| owner.begin_checked(reset_x)).map(Some).ok_or(())
}

fn close_allocator(list: &List) {
    if let Some(recording) = list.allocator_recording.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        recording.close();
    }
}

#[cfg(windows)]
fn submission_ticket(list: &List) -> Result<Option<AllocatorTicket>, ()> {
    if let Some(ticket) = list.allocator_transfer.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        return Ok(Some(ticket.fork()));
    }
    let mut recording = list.allocator_recording.lock().unwrap_or_else(|e| e.into_inner());
    if allocator_tracking() {
        let ticket = recording.as_mut().and_then(|r| r.claim_submission());
        // Never call the terminal reporter with the recording lock held.
        drop(recording);
        return match ticket {
            Some(ticket) => Ok(Some(ticket)),
            None => allocator_fault("submission has no current closed allocator recording, or is a repeated recording"),
        };
    }
    match recording.as_ref() {
        Some(recording) => recording.submit().map(Some).ok_or_else(|| {
            tracing::warn!("command list submission refused: open or stale allocator epoch");
        }),
        None => Ok(None),
    }
}

/// The thin front already acquired a ticket at queue entry. Pass it to
/// the actual translated back list for the duration of detachment.
#[cfg(windows)]
pub(crate) fn transfer_allocator_ticket(this: This, ticket: Option<AllocatorTicket>) {
    if this.is_null() {
        if allocator_tracking() { allocator_fault("thin translation yielded no back list"); }
        return;
    }
    if ticket.is_none() && allocator_tracking() {
        allocator_fault("thin translation lost the original allocator admission");
    }
    let list = unsafe { &*this.cast::<List>() };
    let mut current = list.allocator_transfer.lock().unwrap_or_else(|e| e.into_inner());
    if current.is_some() && allocator_tracking() {
        drop(current);
        allocator_fault("thin back list received multiple tracked recording transfers");
    }
    if current.is_none() { *current = ticket; }
}

#[cfg(windows)]
pub(crate) fn clear_allocator_transfer(this: This) {
    if this.is_null() { return; }
    let list = unsafe { &*this.cast::<List>() };
    let parent = list.allocator_transfer.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(parent) = parent {
        if !parent.delegated() && allocator_tracking() {
            allocator_fault("thin admitted recording did not transfer to a detached submission");
        }
    } else if allocator_tracking() {
        allocator_fault("thin back list lost allocator transfer");
    }
}

/// Synchronous queue entry points keep each exact recording's ticket until
/// Host::execute has returned from its confirmed-completion path.
#[cfg(windows)]
pub(crate) fn execute_tracked(host: &crate::host::Host, lists: &[This]) {
    if !allocator_completion::enabled() {
        let runs: Vec<_> = lists.iter().filter_map(|&l| host_list(l)).collect();
        host.execute(&runs);
        return;
    }
    require_distinct_lists(lists);
    if lists.is_empty() { return; }
    let mut tickets = Vec::new();
    let mut runs = Vec::new();
    for &this in lists {
        if this.is_null() { continue; }
        let list = unsafe { &*this.cast::<List>() };
        if list.retained.as_ref().is_some_and(|r| r.cut()) {
            allocator_fault("tracked synchronous submission cannot omit retained cut waits");
        }
        let run = list.detached_replay.as_ref().map(|body| &body.hosts[0]).or_else(|| host_list(this));
        let Some(run) = run else {
            allocator_fault("tracked synchronous recording has no host list");
        };
        let mut recording = list.allocator_recording.lock().unwrap_or_else(|e| e.into_inner());
        let replayable = run.synchronous_replayable() && list.earlier.is_empty() && list.gate.is_empty();
        let ticket = recording.as_mut().and_then(|r| r.claim_synchronous(replayable));
        drop(recording);
        let Some(ticket) = ticket else {
            allocator_fault("synchronous submission has no current closed allocator recording, or unsupported replay");
        };
        tickets.push(Some(ticket));
        runs.push(run);
    }
    for ticket in tickets.iter().flatten() {
        ticket.started();
    }
    host.execute(&runs);
    for ticket in tickets.iter().flatten() {
        ticket.completed();
    }
    drop(tickets);
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    let _called = crate::timeline::span("the title's Close");
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        host.close();
    }
    close_allocator(unsafe { &*this.cast::<List>() });
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let Ok(recording) = allocator_recording(allocator) else { return E_INVALIDARG };
    reset_recording(this, recording, pipeline)
}

fn reset_recording(this: This, recording: Option<allocator_completion::Recording>, pipeline: This) -> HRESULT {
    let list = unsafe { &*this.cast::<List>() };
    let old = std::mem::replace(&mut *list.allocator_recording.lock().unwrap_or_else(|e| e.into_inner()), recording);
    let _called = crate::timeline::span("the title's list Reset");
    // A wait recorded and never submitted goes with the recording.
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&(list, _)| list != this as usize);
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    #[cfg(windows)]
    {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        // Existing queued/flight owners still own their original group.
        // Reset only releases the guest list's reference.
        drop(list.retained.take());
        list.degraded_cut = false;
        list.earlier.clear();
        list.gate.clear();
        list.detached_replay = None;
    }
    #[cfg(windows)]
    with_state(this, |host, state| {
        host.reset();
        state.reset(pipeline);
    });
    crate::pipeline::bound(pipeline);
    drop(old);
    #[cfg(not(windows))]
    let _ = this;
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    let host = |r: This| crate::resource::host_resource(r).map(|h| h.as_raw().cast_const().cast());
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(b.last as u32);
            let (texture, before) = list.transition(b.first, wanted)?;
            Some(Barrier {
                kind: 0,
                flags: 0,
                first: texture.as_raw().cast_const().cast(),
                second: 0xffff_ffff | (u64::from(before) << 32),
                last: u64::from(crate::host::legal_state(texture, wanted)),
            })
        }
        1 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            second: if b.second == 0 {
                0
            } else {
                host(b.second as This)? as u64
            },
            ..*b
        }),
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write.
                match crate::resource::twin_resource(b.first) {
                    Some(twin) => twin.as_raw().cast_const().cast(),
                    None => host(b.first)?,
                }
            },
            ..*b
        }),
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

// Shared by the actual host dispatch and CPU-only regression fixtures.
#[cfg(any(windows, test))]
fn collect_host_barriers(
    barriers: &[Barrier],
    mut map: impl FnMut(&Barrier) -> Option<Barrier>,
    mut needs_buffer_wait: impl FnMut(&Barrier) -> bool,
) -> (Vec<Barrier>, u64) {
    let mut host = Vec::with_capacity(barriers.len());
    let mut waits = 0;
    let mut previous_fallback = false;
    for b in barriers {
        if let Some(mapped) = map(b) {
            host.push(mapped);
            previous_fallback = false;
        }
        // Keep the conservative buffer wait at this barrier's position.
        // Moving it to the end can move it across a later alias or texture
        // transition. Only combine adjacent fallback waits with no mapped
        // barrier between them.
        if needs_buffer_wait(b) && !previous_fallback {
            host.push(UAV_BARRIER);
            waits += 1;
            previous_fallback = true;
        }
    }
    (host, waits)
}

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        if count > 0 {
            with_state(this, |_, state| state.synced());
        }
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for every shader write before it.
        let (host, _waits) = collect_host_barriers(barriers, |b| host_barrier(list, b), |b| {
            b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
        });
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WaitsForBuffers, _waits);
        if !host.is_empty() {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    host.len(),
                )
            };
            // SAFETY: an open list and live resources.
            unsafe { list.list.ResourceBarrier(host) };
        }
    }
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    if let Some(copy) = crate::resource::host_copy(resource) {
        ensure_state_copy(list, copy, state);
    }
}

/// Moves the exact native identity already held by the caller to `state`.
#[cfg(windows)]
pub(crate) fn ensure_state_copy(
    list: &crate::host::HostList,
    copy: std::sync::Arc<crate::resource::HostTexture>,
    state: u32,
) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    if let Some((texture, before)) = list.transition_copy(copy, state) {
        let state = crate::host::legal_state(texture, state);
        let barrier = crate::host::transition(texture, State(before as i32), State(state as i32));
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
    }
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A copy of title memory that `list` records: on the card at its place in
/// the list ([`crate::host::HostList::place_copy`]), or at submission.
#[cfg(windows)]
fn buffer_copy(this: This, list: &crate::host::HostList, to: *mut u8, from: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    if list.place_copy(to as usize, from as usize, len) {
        with_state(this, |_, state| state.copied());
    } else {
        list.defer_copy(to, from, len);
    }
}

/// Buffer to buffer: both are host memory, copied at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        if list.place_native_copy(dst, to as usize, src, from as usize, len as usize) {
            with_state_on(Some(list), this, |_, state| state.copied());
        } else if len != 0 && (crate::resource::ordered_shared_buffer(dst) || crate::resource::ordered_shared_buffer(src)
            || list.native_copy_requires_order(to as usize, from as usize, len as usize)) {
            crate::host::fail(format_args!("unsupported native CopyBufferRegion; CPU fallback would change command order"));
        } else {
            buffer_copy(this, list, to, from, len as usize);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
#[cfg(windows)]
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copy between a stand-in target and title-format texels skipped")
        });
    }
    unlike
}

/// Copies left out because both sides were one host texture
/// ([`copy_resource`], [`copy_texture_region`]), since the start.
#[cfg(windows)]
pub(crate) static SELF_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        if let (Some(to_copy), Some(from_copy)) = (
            crate::resource::host_copy(dst),
            crate::resource::host_copy(src),
        ) {
            let (to, from) = (&to_copy.texture, &from_copy.texture);
            if unlike(dst, src) {
                return;
            }
            // Two title textures over the same memory have one host
            // texture between them: the copy would be of that texture onto
            // itself, which the host does not allow, and it would change
            // nothing. It was recorded all the same, with the texture left
            // in the source state as the copy's destination (run 205's
            // debug layer: "CopyResource with its destination in the
            // COPY_SOURCE state", 37 times, a 2560x1440 depth texture).
            // Only the two state changes and the copy are left out: what
            // is noted of the textures stays as it was. After
            // triippywhale 6e502b3b.
            let same = windows::core::Interface::as_raw(to) == windows::core::Interface::as_raw(from);
            // A source the title fills itself is uploaded first (upstream
            // PR #671): a copy read whatever the host texture held.
            if (crate::texture::ahead::publication_deferred(&from_copy) || crate::texture::title_written(from))
                && !crate::texture::upload(list, src, from)
            {
                return;
            }
            // Depth textures shaders also write: what they wrote, first.
            list.twin_use(dst, false, true);
            list.twin_use(src, false, false);
            // A destination made level by level gets its levels' memory
            // ahead of this list (`crate::tiles`).
            if same {
                SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!(
                        ?dst,
                        ?src,
                        "a copy between two title textures that share one host texture is left out: the first one"
                    );
                });
                return;
            }
            crate::texture::card_writes(list, &to_copy, None);
            if crate::texture::ahead::publication_deferred(&to_copy)
                && !crate::texture::upload(list, dst, to)
            {
                return;
            }
            ensure_state_copy(list, to_copy.clone(), COPY_DEST);
            ensure_state_copy(list, from_copy.clone(), COPY_SOURCE);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            // SAFETY: an open list and live textures.
            unsafe { list.list.CopyResource(to, from) };
            crate::texture::full_host_write(list, dst, &to_copy);
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            let len = a.min(b) as usize;
            if list.place_native_copy(dst, to as usize, src, from as usize, len) {
                with_state_on(Some(list), this, |_, state| state.copied());
            } else if len != 0 && (crate::resource::ordered_shared_buffer(dst) || crate::resource::ordered_shared_buffer(src)
                || list.native_copy_requires_order(to as usize, from as usize, len)) {
                crate::host::fail(format_args!("unsupported native CopyResource; CPU fallback would change command order"));
            } else {
                buffer_copy(this, list, to, from, len);
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

#[cfg(windows)]
fn texture_subresource_dimensions(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    subresource: u32,
) -> Option<[u32; 3]> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    // SAFETY: the command's source/destination resource is live.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels).max(1);
    let mip = subresource % mips;
    let width = u32::try_from((desc.Width >> mip).max(1)).ok()?;
    let height = (u32::from(desc.Height) >> mip).max(1);
    let depth = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        (u32::from(desc.DepthOrArraySize) >> mip).max(1)
    } else {
        1
    };
    Some([width, height, depth])
}

#[cfg(windows)]
fn texture_write_coverage(
    destination: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    subresource: u32,
    x: u32,
    y: u32,
    z: u32,
    source_dimensions: Option<[u32; 3]>,
    source_box: *const [u32; 6],
) -> crate::host::TextureWrite {
    let Some(destination_dimensions) = texture_subresource_dimensions(destination, subresource) else {
        return crate::host::TextureWrite::UnknownSubresource(subresource);
    };
    let Some(source_dimensions) = source_dimensions else {
        return crate::host::TextureWrite::UnknownSubresource(subresource);
    };
    // D3D12_BOX uses exclusive right/bottom/back coordinates.
    let [left, top, front, right, bottom, back] = unsafe { source_box.as_ref() }
        .copied()
        .unwrap_or([0, 0, 0, source_dimensions[0], source_dimensions[1], source_dimensions[2]]);
    if right <= left || bottom <= top || back <= front {
        return crate::host::TextureWrite::UnknownSubresource(subresource);
    }
    let Some(write_right) = x.checked_add(right - left) else {
        return crate::host::TextureWrite::UnknownSubresource(subresource);
    };
    let Some(write_bottom) = y.checked_add(bottom - top) else {
        return crate::host::TextureWrite::UnknownSubresource(subresource);
    };
    let Some(write_back) = z.checked_add(back - front) else {
        return crate::host::TextureWrite::UnknownSubresource(subresource);
    };
    if right > source_dimensions[0] || bottom > source_dimensions[1] || back > source_dimensions[2]
        || write_right > destination_dimensions[0]
        || write_bottom > destination_dimensions[1]
        || write_back > destination_dimensions[2]
    {
        return crate::host::TextureWrite::UnknownSubresource(subresource);
    }
    if x == 0 && y == 0 && z == 0
        && write_right == destination_dimensions[0]
        && write_bottom == destination_dimensions[1]
        && write_back == destination_dimensions[2]
    {
        crate::host::TextureWrite::Subresource(subresource)
    } else {
        crate::host::TextureWrite::Region(crate::host::TextureWriteRegion {
            subresource,
            left: x,
            top: y,
            front: z,
            right: write_right,
            bottom: write_bottom,
            back: write_back,
        })
    }
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
        use windows::core::Interface;
        const FOOTPRINT: u32 = 1;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        let Some(to_copy) = crate::resource::host_copy(dst.resource) else {
            // Texture to buffer: a read back. The list copies the texels
            // into a host buffer of ours; once it has run they go to the
            // title's buffer (`HostList::defer_read_back`).
            // The title reads two tiny float targets back every frame (5x1
            // and 1x1 RGBA32F, 80 and 16 bytes: run 90), and read a buffer
            // nobody wrote. `VICTORY_READ_BACK=0` leaves them unmade, as
            // before.
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let made = read_back(list, dst, x, y, z, src, source_box);
            if (crate::resource::ordered_shared_buffer(dst.resource) || crate::queue::strict_wait_evidence())
                && let Err(reason) = made {
                crate::host::fail(format_args!("unsupported native texture readback: {reason}"));
            }
            if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
                static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                    return;
                }
                let source = crate::resource::host_resource(src.resource).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
                });
                tracing::info!(
                    copies = n,
                    made = ?made,
                    source = ?source,
                    source_kind = src.kind,
                    destination_kind = dst.kind,
                    destination_offset = dst.footprint.offset,
                    destination_bytes = ?dst.footprint.bytes(),
                    "a texture to buffer copy (a read back)"
                );
            }
            return;
        };
        let to = &to_copy.texture;
        if unlike(dst.resource, src.resource) {
            if crate::resource::ordered_shared_buffer(src.resource) || crate::resource::ordered_shared_buffer(dst.resource) {
                crate::host::fail(format_args!("unsupported native texture transfer between unlike formats"));
            }
            return;
        }
        let mut from = src;
        // Both sides are the same subresource of one host texture (set below).
        let mut same = false;
        let source_dimensions;
        let _upload; // keeps the source alive while this call records it
        let mut native_source = None;
        let is_native_source = crate::resource::ordered_shared_buffer(src.resource);
        if is_native_source && src.kind != FOOTPRINT {
            crate::host::fail(format_args!("native texture source has no placed footprint"));
        }
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        if src.kind == FOOTPRINT {
            let (width, height, depth) = src.footprint.dimensions();
            source_dimensions = Some([width, height, depth]);
            let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
                if is_native_source { crate::host::fail(format_args!("invalid native texture source footprint")); }
                return;
            };
            let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
                if is_native_source { crate::host::fail(format_args!("native texture source footprint exceeds its resource")); }
                return;
            };
            // A mixed ordinary shadow can also hold the only current
            // bytes of a preceding native GPU producer. Use the exact
            // resource and row layout, never an address-only CPU snapshot.
            let ordered_source = is_native_source || list.native_gpu_dependent(data as u64, bytes);
            let native = if dst.kind == 0 && ordered_source {
                use windows::Win32::Graphics::Direct3D12::*;
                let desc = unsafe { to.GetDesc() };
                let mut info = D3D12_FEATURE_DATA_FORMAT_INFO { Format: desc.Format, PlaneCount: 0 };
                let known = unsafe { host.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, (&raw mut info).cast(), size_of::<D3D12_FEATURE_DATA_FORMAT_INFO>() as u32) }.is_ok();
                let layers = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
                let count = u32::from(desc.MipLevels).checked_mul(layers).and_then(|n|n.checked_mul(u32::from(info.PlaneCount)));
                let subresource = dst.footprint.offset as u32;
                if known && desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
                    && desc.SampleDesc.Count == 1 && count.is_some_and(|n|subresource<n) {
                    let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                    let mut rows = 0;
                    let mut row = 0;
                    let mut total = 0;
                    unsafe { host.device.GetCopyableFootprints(&desc,subresource,1,0,Some(&mut layout),Some(&mut rows),Some(&mut row),Some(&mut total)) };
                    if layout.Offset == 0 && total != 0 && total != u64::MAX {
                        let whole_only = desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) || info.PlaneCount > 1;
                        src.footprint.native_upload_rows(&layout.Footprint,rows,row,[x,y,z],unsafe { source_box.as_ref() }.copied(),whole_only)
                            .and_then(|(packed,plan)|list.place_native_texture_source(src.resource,data as usize,src.footprint,packed,plan))
                    } else { None }
                } else { None }
            } else { None };
            let (buffer, base) = if let Some((buffer, footprint, private)) = native {
                from.footprint = footprint;
                native_source = Some((buffer.clone(),private));
                (buffer,footprint.offset)
            } else if ordered_source {
                crate::host::fail(format_args!("unsupported native-dependent texture source footprint; CPU staging would read stale bytes"))
            } else {
                // Both ordinary routes can read the explicit buffer's
                // title bytes at submission, after its caller releases it.
                if !list.retain_texture_source(src.resource, data as usize, bytes as usize) {
                    return;
                }
                match list.place_source_owned(src.resource, data as usize, bytes as usize) {
                // What shaders wrote to it, at this place of the list.
                Some(buffer) => (buffer, 0),
                None => {
                    let Some((buffer, base, staging)) = list.copy_upload(host, bytes) else {
                        return;
                    };
                    // The list owns this mapped D3D12 upload buffer. Wine can
                    // report its address as MEM_FREE, so use the host-upload
                    // path.
                    list.defer_fill_buffer(&buffer, staging, data, bytes as usize);
                    (buffer, base)
                }
            }};
            from.resource = buffer.as_raw().cast_const().cast();
            from.footprint.offset = base;
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer.
                read = Some((unsafe { buffer.GetGPUVirtualAddress() } + base, from.footprint.bytes().unwrap_or(bytes)));
            }
            _upload = buffer;
        } else {
            let Some(texture_copy) = crate::resource::host_copy(src.resource) else {
                return;
            };
            let texture = &texture_copy.texture;
            source_dimensions = texture_subresource_dimensions(texture, src.footprint.offset as u32);
            // The same subresource of one host texture on both sides (two
            // title textures over one memory): not a copy the host allows.
            // The states and the copy are left out below; the rest is
            // noted as before.
            same = texture.as_raw() == to.as_raw()
                && src.kind != FOOTPRINT
                && dst.kind != FOOTPRINT
                && src.footprint.offset as u32 == dst.footprint.offset as u32;
            list.twin_use(src.resource, false, false);
            if (crate::texture::ahead::publication_deferred(&texture_copy) || crate::texture::title_written(texture))
                && !crate::texture::upload(list, src.resource, texture)
            {
                return;
            }
            if !same {
                ensure_state_copy(list, texture_copy.clone(), COPY_SOURCE);
            }
            from.resource = texture.as_raw().cast_const().cast();
        }
        // A depth texture shaders also write: what they wrote, first (the
        // source above too).
        list.twin_use(dst.resource, false, true);
        // The first copy into a texture of the title's: what it does not
        // write is zeros, as in a texture that was an allocation of its own
        // (`VICTORY_COPY_OVER_TITLE=title`: what title memory holds, which
        // may be another texture's: specks on the waitress's forehead were
        // left in run n04). (The host
        // copy is cut from a block and held whatever lay there, and no
        // upload is made once a copy wrote it: the atlas the title copies
        // its baked decorations into, a 2048x2048 BC3 texture of which a
        // bake writes 256x256 at most, was drawn over a character's face
        // with other textures' bytes wherever nothing was baked, runs n01 and
        // textures-1.)
        static OVER: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let over = *OVER.get_or_init(|| match std::env::var("VICTORY_COPY_OVER_TITLE").as_deref() {
            Ok("0") => 0,
            Ok("title") => 1,
            _ => 2,
        });
        if crate::texture::ahead::publication_deferred(&to_copy)
            && !crate::texture::upload(list, dst.resource, to)
        {
            if let Some((buffer, private)) = native_source.take() {
                list.finish_native_texture_source(&buffer, private);
            }
            return;
        }
        if over != 0
            && crate::texture::title_written(to)
            && !list.has_whole_texture_write(to_copy.serial)
            && !crate::texture::host_wrote_exact(dst.resource as usize, &to_copy)
        {
            // One a list uploaded, or a draw sampled, holds the title's.
            if over == 2 && !list.used(dst.resource as usize) && !crate::texture::is_staged(dst.resource) {
                if let Some(host) = crate::host::host() {
            ensure_state_copy(list, to_copy.clone(), COPY_DEST);
                    let _ = list.first_use(dst.resource as usize);
                    crate::texture::zeros(list, host, dst.resource, &to_copy);
                }
            } else {
                if !crate::texture::upload(list, dst.resource, to) {
                    if let Some((buffer, private)) = native_source.take() {
                        list.finish_native_texture_source(&buffer, private);
                    }
                    return;
                }
            }
            // (Done before the title's copy writes over it.)
            if list.used(dst.resource as usize) {
                ensure_state_copy(list, to_copy.clone(), COPY_SOURCE);
            }
        }
        // A destination made level by level gets the level's memory ahead
        // of this list (`crate::tiles`): the title's bake copies each level
        // of its result into a block-compressed texture of that kind, and
        // a copy into a level without memory is dropped.
        if same {
            SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        crate::texture::card_writes(list, &to_copy, Some(dst.footprint.offset as u32));
        ensure_state_copy(list, to_copy.clone(), COPY_DEST);
        let mut to_location = dst;
        to_location.resource = to.as_raw().cast_const().cast();
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's or null.
                let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint)
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        const _: () =
            assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        // SAFETY: an open list; both locations in the host's layout, naming
        // live resources; the box is the title's (same layout).
        unsafe {
            list.list.CopyTextureRegion(
                (&raw const to_location).cast(),
                x,
                y,
                z,
                (&raw const from).cast(),
                host_box,
            )
        };
        if let Some((buffer, private)) = native_source {
            list.finish_native_texture_source(&buffer, private);
        }
        let coverage = texture_write_coverage(
            to,
            dst.footprint.offset as u32,
            x,
            y,
            z,
            source_dimensions,
            source_box,
        );
        if coverage == crate::host::TextureWrite::Subresource(0)
            && crate::resource::texture_subresources(dst.resource) == Some(1)
        {
            crate::texture::full_host_write(list, dst.resource, &to_copy);
        } else {
            crate::texture::host_written_on_list(list, dst.resource, &to_copy, coverage);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_READ_BACK").is_none_or(|v| v != "0")) {
        return Err("switched off");
    }
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    // Native buffers are the title's actual storage. The selected source
    // plane and destination footprint govern which bytes are written.
    if crate::resource::ordered_shared_buffer(dst.resource) && src.kind == 0 {
        let host = crate::host::host().ok_or("no host")?;
        let texture_copy = crate::resource::host_copy(src.resource).ok_or("no host texture")?;
        let texture = &texture_copy.texture;
        use windows::Win32::Graphics::Direct3D12::*;
        let desc = unsafe { texture.GetDesc() };
        let mut info = D3D12_FEATURE_DATA_FORMAT_INFO { Format: desc.Format, PlaneCount: 0 };
        let known = unsafe { host.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, (&raw mut info).cast(), size_of::<D3D12_FEATURE_DATA_FORMAT_INFO>() as u32) }.is_ok();
        let layers = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
        let count = u32::from(desc.MipLevels).checked_mul(layers).and_then(|n| n.checked_mul(u32::from(info.PlaneCount)));
        let subresource = src.footprint.offset as u32;
        if known && desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            && desc.SampleDesc.Count == 1 && count.is_some_and(|n| subresource < n)
        {
            let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut host_rows = 0u32;
            let mut host_row = 0u64;
            let mut total = 0u64;
            unsafe {
                host.device.GetCopyableFootprints(&desc, subresource, 1, 0,
                    Some(&mut layout), Some(&mut host_rows), Some(&mut host_row), Some(&mut total));
            }
            let source_box_value = unsafe { source_box.as_ref() }.copied();
            let whole_only = desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) || info.PlaneCount > 1;
            if layout.Offset == 0 && total != 0 && total != u64::MAX
                && let Some((footprint, plan)) = dst.footprint.native_readback_rows(&layout.Footprint, host_rows, host_row, [x,y,z], source_box_value, whole_only)
                && let Some(data) = buffer_range(dst.resource, dst.footprint.offset, plan.span)
            {
                // Use the same exact source preparation as the ordinary
                // readback. No native row writes are recorded or announced
                // if the worker upload cannot be prepared.
                list.twin_use(src.resource, false, false);
                if (crate::texture::ahead::publication_deferred(&texture_copy) || crate::texture::title_written(texture))
                    && !crate::texture::upload(list, src.resource, texture)
                {
                    return Err("source texture upload not prepared");
                }
                ensure_state_copy(list, texture_copy.clone(), COPY_SOURCE);
                if list.place_native_readback(dst.resource, data as usize, plan, |buffer, offset| {
                        let mut from = src;
                        from.resource = texture.as_raw().cast_const().cast();
                        from.footprint.offset = u64::from(subresource);
                        let mut to = dst;
                        to.resource = buffer.as_raw().cast_const().cast();
                        to.footprint = footprint;
                        to.footprint.offset = offset;
                        unsafe { list.list.CopyTextureRegion(
                            (&raw const to).cast(), x, y, z, (&raw const from).cast(),
                            (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>())
                        ) };
                    }) {
                    return Ok(());
                }
            }
        }
    }
    if crate::resource::ordered_shared_buffer(dst.resource) {
        return Err("native destination requires a supported command-position readback");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    // Select compatibility or exact ordered ownership before emission.
    let target = crate::texback::BufferDestination::for_recording(dst.resource, dst.footprint.offset,
        [row as usize, rows as usize, pitch as usize]).ok_or("unproved read-back destination")?;
    if !target.fits_source(size) { return Err("read-back source extent overflow"); }
    let texture_copy = crate::resource::host_copy(src.resource).ok_or("no host texture")?;
    let texture = &texture_copy.texture;
    if target.exact() {
        // The CPU callback copies all rows. Do not accept an uninitialized
        // portion of the scratch buffer from a partial or incompatible copy.
        use windows::Win32::Graphics::Direct3D12::*;
        let desc = unsafe { texture.GetDesc() };
        let mut info = D3D12_FEATURE_DATA_FORMAT_INFO { Format: desc.Format, PlaneCount: 0 };
        let known = unsafe { host.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO,
            (&raw mut info).cast(), size_of::<D3D12_FEATURE_DATA_FORMAT_INFO>() as u32) }.is_ok();
        let count = u32::from(desc.MipLevels).checked_mul(u32::from(desc.DepthOrArraySize));
        // The subresource member of the copy-location union is a u32.
        let sub = src.footprint.offset as u32;
        if !known || info.PlaneCount != 1 || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || desc.SampleDesc.Count != 1 || src.kind != 0 || !source_box.is_null()
            || count.is_none_or(|n| sub >= n) { return Err("unsupported exact full readback"); }
        let mut layout = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut native_rows = 0u32;
        let mut native_row = 0u64;
        let mut total = 0u64;
        unsafe { host.device.GetCopyableFootprints(&desc, sub, 1, 0, Some(&mut layout),
            Some(&mut native_rows), Some(&mut native_row), Some(&mut total)); }
        if layout.Offset != 0 || total == 0 || total == u64::MAX || total > size
            || !dst.footprint.matches_host_shape(&layout.Footprint)
            || native_row != row || u64::from(native_rows) != rows
            || u64::from(layout.Footprint.RowPitch) != row.max(1).next_multiple_of(256) {
            return Err("exact full readback footprint mismatch");
        }
    }
    let buffer = host.read_back_buffer(size).ok_or("no read-back buffer")?;
    // As a texture source of any copy: what shaders wrote to a depth twin
    // and what the title wrote itself first, then the state.
    list.twin_use(src.resource, false, false);
    if (crate::texture::ahead::publication_deferred(&texture_copy) || crate::texture::title_written(texture))
        && !crate::texture::upload(list, src.resource, texture)
    {
        return Err("source texture upload not prepared");
    }
    ensure_state_copy(list, texture_copy.clone(), COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    if target.exact() { from.footprint.offset = u64::from(src.footprint.offset as u32); }
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list
            .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
    };
    list.defer_read_back(buffer, target, texture_copy);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to_copy), Some(from_copy)) = (
            crate::resource::host_copy(dst),
            crate::resource::host_copy(src),
        )
    {
        let (to, from) = (&to_copy.texture, &from_copy.texture);
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOLVE_MODE_AVERAGE, ID3D12GraphicsCommandList1,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        use windows::core::Interface;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        if crate::texture::ahead::publication_deferred(&to_copy)
            && !crate::texture::upload(list, dst, to)
        {
            return;
        }
        if (crate::texture::ahead::publication_deferred(&from_copy) || crate::texture::title_written(&from))
            && !crate::texture::upload(list, src, &from)
        {
            return;
        }
        // Depth textures shaders also write: what they wrote, first.
        list.twin_use(dst, false, true);
        list.twin_use(src, false, false);
        ensure_state_copy(list, to_copy.clone(), RESOLVE_DEST);
        ensure_state_copy(list, from_copy.clone(), RESOLVE_SOURCE);
        let destination_dimensions = texture_subresource_dimensions(to, dst_sub);
        let source_dimensions = texture_subresource_dimensions(from, src_sub);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        // SAFETY: an open list and live textures; the region is inside both.
        let resolved = unsafe {
            let a = to.GetDesc();
            let format = if crate::resource::stands_in(dst) { a.Format } else { DXGI_FORMAT(format as i32) };
            if destination_dimensions.zip(source_dimensions).is_some_and(|(a, b)| a[0] == b[0] && a[1] == b[1]) {
                list.list
                    .ResolveSubresource(to, dst_sub, from, src_sub, format);
                true
            } else if let (Some(a), Some(b), Ok(list1)) = (destination_dimensions, source_dimensions, list.list.cast::<ID3D12GraphicsCommandList1>()) {
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: a[0].min(b[0]) as i32,
                    bottom: a[1].min(b[1]) as i32,
                };
                list1.ResolveSubresourceRegion(
                    to,
                    dst_sub,
                    0,
                    0,
                    from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                );
                true
            } else {
                false
            }
        };
        if !resolved {
            return;
        }
        crate::texture::card_writes(list, &to_copy, Some(dst_sub));
        let coverage = match (destination_dimensions, source_dimensions) {
            (Some(destination), Some(source)) => {
                let right = destination[0].min(source[0]);
                let bottom = destination[1].min(source[1]);
                if right == destination[0] && bottom == destination[1] {
                    crate::host::TextureWrite::Subresource(dst_sub)
                } else {
                    crate::host::TextureWrite::Region(crate::host::TextureWriteRegion {
                        subresource: dst_sub,
                        left: 0,
                        top: 0,
                        front: 0,
                        right,
                        bottom,
                        back: 1,
                    })
                }
            }
            _ => crate::host::TextureWrite::UnknownSubresource(dst_sub),
        };
        if coverage == crate::host::TextureWrite::Subresource(0)
            && crate::resource::texture_subresources(dst) == Some(1)
        {
            crate::texture::full_host_write(list, dst, &to_copy);
        } else {
            crate::texture::host_written_on_list(list, dst, &to_copy, coverage);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource)
                .filter(|_| !crate::resource::ahead_publication_deferred(record.resource)),
            crate::host::host(),
        ) else {
            return;
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const RENDER_TARGET: u32 = 0x4;
        let rtv = host.rtv(Some(texture), record.desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            if let Some((_, before)) = list.transition(record.resource, RENDER_TARGET) {
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
                list.list.ResourceBarrier(&[crate::host::transition(
                    texture,
                    State(before as i32),
                    State(RENDER_TARGET as i32),
                )]);
            }
            list.list.ClearRenderTargetView(rtv, color, rects);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource)
                .filter(|_| !crate::resource::ahead_publication_deferred(record.resource)),
            crate::host::host(),
        ) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        // A depth texture shaders also write: what they wrote, first (the
        // clear may be of one slice or of some rectangles).
        list.twin_use(record.resource, false, true);
        ensure_state(list, record.resource, DEPTH_WRITE);
        if crate::resource::depth_and_unordered(record.resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let dsv = host.dsv(texture, record.depth_desc().as_ref());
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list
                .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(flags as i32 & 3), depth, stencil, rects)
        };
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory. Native dependencies require two exact live endpoints
/// and a GPU-ordered copy; other ranges retain the mapped CPU fallback.
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        let len = len as usize;
        match list.place_raw_native_copy(dst as usize, src as usize, len) {
            Some(true) => {
                with_state_on(Some(list), this, |_, state| state.copied());
                return;
            }
            Some(false) => crate::host::fail(format_args!("unsupported native CopyMemoryToMemoryX; raw CPU fallback would change command order")),
            None => {}
        }
        if list.place_copy(dst as usize, src as usize, len) {
            with_state(this, |_, state| state.copied());
            return;
        }
        list.defer_committed_copy(dst as usize, src as usize, len);
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw.rs`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    count_dispatch();
    #[cfg(windows)]
    with_state(this, |list, s| s.dispatch(list, x, y, z, flags));
    #[cfg(not(windows))]
    let _ = (this, x, y, z, flags);
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "system" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    let mut exact = false;
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            exact |= defer_write(this, at as u64, what, 8, Some(buffer));
        }
    }
    #[cfg(windows)]
    if exact { cut_after_store(this, true); }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    crate::note_list!(crate::calllog::ls::SET_PIPELINE, this, pipeline);

    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    with_binding(this, |state| state.set_pipeline(pipeline));
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. The host orders
/// nothing between dispatches by itself: what shaders wrote is waited for
/// here as at the title's barriers (the ray-tracing structure builder has
/// no other wait between its stages).
/// (Arguments may be what earlier shaders wrote from here on:
/// `State::synced`.)
extern "system" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    #[cfg(windows)]
    {
        with_state(this, |_, state| state.synced());
        if let Some(list) = host_list(this) {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            #[cfg(feature = "diagnostics")]
            {
                // The shapes of the title's calls, each once.
                static SEEN: std::sync::Mutex<Vec<(u32, u32, bool)>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let shape = (flags, control, address == 0);
                if seen.len() < 64 && !seen.contains(&shape) {
                    seen.push(shape);
                    tracing::info!(
                        flags = format_args!("{flags:#x}"),
                        control = format_args!("{control:#x}"),
                        address = format_args!("{address:#x}"),
                        size = format_args!("{size:#x}"),
                        "a pipeline sync"
                    );
                }
                crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
            }
            // SAFETY: the same layout; no resource named.
            let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
            // SAFETY: an open list.
            unsafe { list.list.ResourceBarrier(&[barrier]) };
        }
    }
    let _ = (this, flags, control, address, size);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    if allocator.is_null() { return E_INVALIDARG; }
    let Ok(recording) = allocator_recording_for_reset(allocator, true) else { return E_INVALIDARG };
    let receipt=recording.as_ref().and_then(|r|r.producer_reset_receipt());
    let hr=reset_recording(this, recording, pipeline);
    if hr==S_OK && !receipt.is_none_or(|r|r.complete(this as usize)) { return E_INVALIDARG; }
    hr
}

#[cfg(windows)]
use crate::upload::Upload;

/// The memory of [`allocate_upload`] where no host GPU reads it by address.
#[cfg(not(windows))]
struct Upload(Vec<u8>);

#[cfg(not(windows))]
impl Upload {
    fn new(len: usize) -> Option<Upload> {
        Some(Upload(vec![0; len]))
    }
    fn start(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
#[cfg_attr(windows, allow(dead_code))]
extern "system" fn ignored_state(_: This) {}
/// Ignored methods whose calls the shadow log still names: the root signature setters and `0x470` (one argument),
/// the pixel-shader depth order (none).
extern "system" fn logged1<const SLOT: u16>(this: This, a: u64) {
    crate::note_list!(SLOT, this, a);
}
extern "system" fn logged0<const SLOT: u16>(this: This) {
    crate::note_list!(SLOT, this);
}
/// `SetShadingRate(base rate, combiners)`: ignored; the shadow log names it with its base rate.
extern "system" fn shading_rate(this: This, rate: u32) {
    crate::note_list!(crate::calllog::ls::SHADING_RATE, this, rate);
}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{This, with_binding, with_state};
    use crate::calllog::ls;
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        crate::note_list!(ls::TOPOLOGY, this, topology);

        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_state(this, |list, s| s.set_viewports(list, items(viewports, count)));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_state(this, |list, s| s.set_scissors(list, items(rects, count)));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        crate::calllog::note_list_bytes(ls::BLEND_FACTOR, this as u64, &[], factor.cast(), 16);

        with_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        crate::note_list!(ls::STENCIL_REF, this, reference);

        with_state(this, |list, s| s.set_stencil_ref(list, reference));
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        crate::note_list!(ls::DEPTH_BOUNDS, this, min.to_bits(), max.to_bits());

        with_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        with_binding(this, |s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        crate::note_list!(ls::COMPUTE_TABLE, this, slot, handle);

        with_binding(this, |s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        crate::note_list!(ls::GRAPHICS_TABLE, this, slot, handle);

        with_binding(this, |s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        crate::note_list!(ls::COMPUTE_CONSTANT, this, slot, value, offset);

        with_binding(this, |s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        crate::note_list!(ls::GRAPHICS_CONSTANT, this, slot, value, offset);
        with_binding(this, |s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        crate::calllog::note_list_bytes(ls::COMPUTE_CONSTANTS, this as u64, &[u64::from(slot), u64::from(count), u64::from(offset)], values.cast(), count as usize * 4);
        with_binding(this, |s| s.set_constants(true, slot, items(values, count), offset));
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        crate::calllog::note_list_bytes(ls::GRAPHICS_CONSTANTS, this as u64, &[u64::from(slot), u64::from(count), u64::from(offset)], values.cast(), count as usize * 4);
        with_binding(this, |s| s.set_constants(false, slot, items(values, count), offset));
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view_at<const SLOT: u16>(this: This, slot: u32, address: u64) {
        crate::note_list!(SLOT, this, slot, address);
        compute_view(this, slot, address);
    }
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        with_binding(this, |s| s.set_view_direct(true, slot, address));
    }
    pub(super) extern "system" fn compute_view_unowned(this: This, slot: u32, address: u64) {
        with_binding(this, |s| s.set_view(true, slot, address));
    }
    pub(super) extern "system" fn graphics_view_at<const SLOT: u16>(this: This, slot: u32, address: u64) {
        crate::note_list!(SLOT, this, slot, address);
        graphics_view(this, slot, address);
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        with_binding(this, |s| s.set_view_direct(false, slot, address));
    }
    pub(super) extern "system" fn graphics_view_unowned(this: This, slot: u32, address: u64) {
        with_binding(this, |s| s.set_view(false, slot, address));
    }
    pub(super) fn view_owned(this: This, compute: bool, slot: u32, address: u64, key: Option<crate::shadow::BufferKey>) {
        with_binding(this, |s| s.set_view_owned(compute, slot, address, key));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        index_buffer_owned(this, view, None);
    }
    pub(super) fn index_buffer_owned(this: This, view: *const IndexView, key: Option<crate::shadow::BufferKey>) {
        crate::calllog::note_list_bytes(ls::INDEX_BUFFER, this as u64, &[], view.cast(), 16);

        // SAFETY: the title passes a view or null.
        with_binding(this, |s| s.set_index_buffer_owned(unsafe { view.as_ref() }, key));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        vertex_buffers_owned(this, start, count, views, &[]);
    }
    pub(super) fn vertex_buffers_owned(
        this: This, start: u32, count: u32, views: *const VertexView, keys: &[Option<crate::shadow::BufferKey>],
    ) {
        crate::calllog::note_list_bytes(ls::VERTEX_BUFFERS, this as u64, &[u64::from(start), u64::from(count)], views.cast(), count as usize * 16);
        with_binding(this, |s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers_owned(start, items(views, count), keys);
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            (0..u64::from(count)).map(|i| first + 128 * i).collect()
        } else {
            items(handles, count).to_vec()
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_state(this, |list, s| s.set_targets(list, &handles, depth));
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        crate::note_list!(ls::DRAW, this, vertices, instances, first, first_instance);
        super::count_draw();
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        crate::note_list!(ls::DISPATCH, this, x, y, z);

        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z, 0));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        crate::note_list!(ls::DISPATCH_MESH, this, x, y, z);

        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        crate::note_list!(ls::DRAW_INDEXED, this, indices, instances, first, base, first_instance);
        super::count_draw();
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) extern "system" fn compute_view_at<const SLOT: u16>(_: This) {}
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) extern "system" fn graphics_view_at<const SLOT: u16>(_: This) {}
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), the Xbox mesh dispatch (type 0x69, stride 12), and the standard
/// mesh dispatch (type 0xA, stride 12). The Xbox mesh signature is normalized
/// to the host's mesh kind (10), so it reaches the same checked mesh path as
/// the standard mesh signature. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    crate::note_list!(
        crate::calllog::ls::EXECUTE_INDIRECT,
        this,
        signature,
        max,
        arguments,
        offset,
        count,
        count_offset
    );
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    if max == 0 {
        return;
    }
    let raw_kind = args.first().map(|a| a[0]).unwrap_or(u32::MAX);
    let allowed = indirect_kind_allowed(raw_kind, xbox_mesh_indirect_enabled());
    let prepared = if allowed {
        prepare_indirect_inputs(stride, args, max, arguments, offset, count, count_offset)
    } else {
        None
    };
    let mut ran = false;
    #[cfg(windows)]
    if let Some((kind, address, counter)) = prepared {
        with_state_on(host_list_held(this), this, |list, s| {
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
        });
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: disabled mesh path, unsupported layout, or argument/count range"
        ));
    }
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?prepared.map(|(_, a, _)| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// The title map identifies 0x69 (105) as the Xbox mesh signature and 0xA
/// (10) as the standard mesh signature. State::execute_indirect uses the
/// host's PC numbering, where 10 selects the mesh path. Do not turn the
/// Xbox mesh signature into kind 2 (compute): that rejects mesh pipelines.
pub const fn indirect_host_kind(kind: u32) -> Option<u32> {
    match kind {
        0 | 1 | 2 | 10 => Some(kind),
        105 => Some(10),
        _ => None,
    }
}

/// The Xbox mesh path stays opt-in until its full draw/visual path is checked
/// on hardware. Batch3's preflight retains the original title function until
/// this is explicitly enabled.
fn xbox_mesh_indirect_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_XBOX_MESH_INDIRECT").as_deref() == Ok("1"))
}

const fn indirect_kind_allowed(raw: u32, xbox_mesh_enabled: bool) -> bool {
    // Only argument-only consumers are translated. In particular no
    // root-descriptor-changing or ray-dispatch signature may reach the
    // host list and rely on the preceding descriptor binding.
    indirect_host_kind(raw).is_some() && (raw != 0x69 || xbox_mesh_enabled)
}

#[test]
fn cpu_indirect74_unknown_and_ray_consumers_refused_before_binding() {
    for kind in [0, 1, 2, 10] { assert!(indirect_kind_allowed(kind, false)); }
    assert!(indirect_kind_allowed(105, true));
    assert!(!indirect_kind_allowed(105, false));
    for kind in [3, 4, 5, 6, 7, 8, 9, 11, u32::MAX] {
        assert!(!indirect_kind_allowed(kind, true));
    }
}

fn indirect_record_bytes(kind: u32, stride: u32, max: u32) -> Option<u64> {
    let min = match kind {
        0 => 16,
        1 => 20,
        2 | 10 => 12,
        _ => return None,
    };
    if max == 0 || stride < min || !stride.is_multiple_of(4) {
        return None;
    }
    // The existing clamp reads stride * records and its scratch size is
    // limited to u32::MAX. Validate before opening or changing a list.
    let bytes = u64::from(stride) * u64::from(max);
    (bytes <= u64::from(u32::MAX)).then_some(bytes)
}

fn indirect_buffer_address(buffer: This, offset: u64, bytes: u64) -> Option<u64> {
    let (data, len) = crate::resource::buffer_bytes(buffer)?;
    if data.is_null() || !offset.is_multiple_of(4) || offset.checked_add(bytes)? > len {
        return None;
    }
    let address = (data as u64).checked_add(offset)?;
    if !address.is_multiple_of(4) {
        return None;
    }
    address.checked_add(bytes)?;
    Some(address)
}

fn prepare_indirect_inputs(
    stride: u32,
    args: &[[u32; 4]],
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) -> Option<(u32, u64, Option<u64>)> {
    let [[raw, ..]] = args else { return None; };
    let kind = indirect_host_kind(*raw)?;
    let bytes = indirect_record_bytes(kind, stride, max)?;
    let address = indirect_buffer_address(arguments, offset, bytes)?;
    let counter = if count.is_null() {
        None
    } else {
        Some(indirect_buffer_address(count, count_offset, 4)?)
    };
    Some((kind, address, counter))
}

/// Preflight the known single-dispatch argument path for the RHI wrapper.
/// No resource is created, mapped, copied or retained by this query.
///
/// # Safety
/// The recording thread must own live references to both console objects
/// until its list method has consumed them, as for ExecuteIndirect itself.
#[cfg(windows)]
pub unsafe fn single_dispatch_arguments_fit(
    signature: usize,
    buffer: usize,
    offset: u64,
    mesh: bool,
) -> bool {
    let signature = signature as This;
    let buffer = buffer as This;
    if offset & 3 != 0 || !crate::signature::is_signature(signature) || !crate::resource::is_resource(buffer) {
        return false;
    }
    let Some((12, [[kind, ..]])) = crate::signature::layout(signature) else { return false; };
    if *kind != if mesh { 0x69 } else { 2 } { return false; }
    if mesh && !xbox_mesh_indirect_enabled() { return false; }
    // Share the same range and classification check as the actual list
    // method. This checks a single record, without reading its contents.
    prepare_indirect_inputs(
        12,
        &[[*kind, 0, 0, 0]],
        1,
        buffer,
        offset,
        std::ptr::null(),
        0,
    )
    .is_some()
}

/// The original graphics wrappers use the retail, newer list table and
/// expect the inline put/limit area to be disabled. A foreign or older
/// table must remain on the title's own path.
///
/// # Safety
/// The caller owns a live recording-thread list, as for its draw methods.
#[cfg(windows)]
pub unsafe fn graphics_wrapper_list(address: usize) -> bool {
    unsafe { recording_wrapper_list(address, 0) }
}

/// The same known retail recording layout for the original compute
/// wrappers. Only admit an exact requested list kind; the no-inline
/// packet invariant is shared with graphics.
#[cfg(windows)]
pub unsafe fn recording_wrapper_list(address: usize, kind: u32) -> bool {
    let this = address as This;
    let mut table = [0; size_of::<usize>()];
    if !crate::host::read_into(this.cast(), &mut table) { return false; }
    let table = usize::from_ne_bytes(table);
    if table != NEWER_LIST_FUNCTIONS.0.as_ptr() as usize
        && table != NEWER_THIN_FUNCTIONS.0.as_ptr() as usize {
        return false;
    }
    let list = unsafe { &*this.cast::<List>() };
    list.kind == kind && list.put.iter().all(|&v| v == 0)
}

/// Read the optional argument object for preflight without dereferencing
/// a potentially unreadable pointer on a draw the title would suppress.
#[cfg(windows)]
pub fn graphics_wrapper_object(address: usize) -> Option<(u16, u32, usize)> {
    let mut flags = [0; 2];
    let mut extra = [0; 4];
    let mut resource = [0; size_of::<usize>()];
    address.checked_add(0x28)?;
    if address == 0 || !crate::host::read_into((address + 0x10) as *const u8, &mut flags) {
        return None;
    }
    let flags = u16::from_ne_bytes(flags);
    if flags & 0x2040 != 0 && !crate::host::read_into((address + 0x14) as *const u8, &mut extra) {
        return None;
    }
    if !crate::host::read_into((address + 0x20) as *const u8, &mut resource) {
        return None;
    }
    Some((flags, u32::from_ne_bytes(extra), usize::from_ne_bytes(resource)))
}

/// Check a single original graphics indirect record without opening a
/// list, reading argument bytes, or changing any descriptor state.
///
/// # Safety
/// Both console objects are live through the original wrapper's call.
#[cfg(windows)]
pub unsafe fn single_graphics_arguments_fit(
    signature: usize, buffer: usize, offset: u64, kind: u32,
) -> bool {
    let stride = match kind { 0 => 16, 1 => 20, 10 => 12, _ => return false };
    let signature = signature as This;
    let buffer = buffer as This;
    if !crate::signature::is_signature(signature) || !crate::resource::is_resource(buffer) {
        return false;
    }
    let Some((actual_stride, [[raw, ..]])) = crate::signature::layout(signature) else { return false; };
    actual_stride == stride && *raw == kind
        && prepare_indirect_inputs(stride, &[[kind, 0, 0, 0]], 1, buffer, offset, std::ptr::null(), 0).is_some()
}

#[cfg(all(windows, test))]
#[test]
fn graphics37_actual_signature_and_resource_preflight() {
    let buffer = crate::resource::test_buffer(64);
    let release = |o: This| crate::object::slot::<extern "system" fn(This)->u32>(o,0x10)(o);
    for (kind, stride) in [(0,16), (1,20), (10,12)] {
        let sig = crate::signature::test_single_signature(kind, stride);
        let fit = |offset, wanted| unsafe {
            single_graphics_arguments_fit(sig as usize, buffer as usize, offset, wanted)
        };
        assert!(fit(64-u64::from(stride), kind));
        assert!(!fit(68-u64::from(stride), kind));
        assert!(!fit(1, kind));
        assert!(!fit(0, 2));
        assert!(!unsafe { single_graphics_arguments_fit(sig as usize, 0, 0, kind) });
        assert_eq!(release(sig), 0);
        let padded = crate::signature::test_single_signature(kind, stride+4);
        assert!(!unsafe { single_graphics_arguments_fit(padded as usize, buffer as usize, 0, kind) });
        assert_eq!(release(padded), 0);
    }
    let xbox = crate::signature::test_single_signature(0x69,12);
    assert!(!unsafe { single_graphics_arguments_fit(xbox as usize,buffer as usize,0,10) });
    assert_eq!(release(xbox),0);
    assert_eq!(release(buffer),0);
}

#[cfg(all(windows, test))]
#[test]
fn graphics37_live_list_and_object_preflight() {
    let mut list = boxed(0, std::ptr::null(), true);
    list.object = Object::new(&NEWER_THIN_FUNCTIONS);
    let at = std::ptr::from_ref(&*list) as usize;
    assert!(unsafe { graphics_wrapper_list(at) });
    list.put[2] = 4;
    assert!(!unsafe { graphics_wrapper_list(at) });
    list.put[2] = 0;
    list.kind = 2;
    assert!(!unsafe { graphics_wrapper_list(at) });
    list.kind = 0;
    list.object = Object::new(&THIN_FUNCTIONS);
    assert!(!unsafe { graphics_wrapper_list(at) });
    let mut arg = [0u64; 5];
    arg[2] = (24u64 << 32) | 0x40;
    arg[4] = 0x1234;
    assert_eq!(graphics_wrapper_object(arg.as_ptr() as usize), Some((0x40,24,0x1234)));
    arg[2] = 24u64 << 32;
    assert_eq!(graphics_wrapper_object(arg.as_ptr() as usize), Some((0,0,0x1234)));
    assert_eq!(graphics_wrapper_object(0),None);
    assert_eq!(graphics_wrapper_object(usize::MAX),None);
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `VICTORY_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        #[cfg(all(windows, feature = "diagnostics"))]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        if crate::queue::strict_wait_evidence() {
            #[cfg(windows)]
            return self.holds_observed(|address,out|
                crate::host::read_wait_observed(address as *const u8,out));
            #[cfg(not(windows))]
            return self.holds_observed(|address,out|
                crate::host::read_into(address as *const u8,out));
        }
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 {
            return true;
        }
        static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ASK.get_or_init(|| std::env::var_os("VICTORY_WAIT_ASK").is_some_and(|v| v == "1"))
            && !crate::texture::committed(self.address as *const u8, bytes)
        {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(self.address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// Exact observation of the requested width. An unreadable or
    /// unknown wait is not proof that the value was produced. Explicit
    /// NEVER/ALWAYS retain their documented unconditional semantics.
    fn holds_observed(&self,read:impl FnOnce(u64,&mut [u8])->bool)->bool{
        match self.comparison{
            1=>return false,
            8=>return true,
            2..=7=>{},
            _=>return false,
        }
        let bytes=if self.wide{8}else{4};
        if self.address==0 || self.address%bytes as u64!=0
            || self.address.checked_add(bytes as u64).is_none(){return false;}
        let mut raw=[0u8;8];
        read(self.address,&mut raw[..bytes]) && self.holds_for(u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    #[cfg(windows)]
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.wide { 8 } else { 4 })
    }

    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let (value, reference) = if self.wide {
            (value, self.reference)
        } else {
            (value & 0xFFFF_FFFF, self.reference & 0xFFFF_FFFF)
        };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

#[cfg(test)]
#[test]
fn wait47_observed_comparisons_require_readable_exact_width() {
    let mut wait=ValueWait{address:0x1000,comparison:3,reference:0x100000007,wide:false};
    assert!(wait.holds_observed(|at,out|{
        assert_eq!((at,out.len()),(0x1000,4));
        out.copy_from_slice(&7u32.to_le_bytes());
        true
    }));
    assert!(!wait.holds_observed(|_,out|{out.copy_from_slice(&7u32.to_le_bytes());false}));
    wait.wide=true;
    assert!(!wait.holds_observed(|_,out|{out.copy_from_slice(&7u64.to_le_bytes());true}));
    assert!(wait.holds_observed(|_,out|{out.copy_from_slice(&0x100000007u64.to_le_bytes());true}));
    for (address,comparison) in [(0,3),(0x1004,3),(u64::MAX-7,3),(0x1000,0),(0x1000,9),(0x1000,1)] {
        wait.address=address;wait.comparison=comparison;
        assert!(!wait.holds_observed(|_,_|panic!("invalid wait must not read")));
    }
    wait.comparison=8;
    assert!(wait.holds_observed(|_,_|panic!("unconditional wait must not read")));
}

/// The waits lists recorded since their last reset, by list.
static VALUE_WAITS: std::sync::Mutex<Vec<(usize, ValueWait)>> = std::sync::Mutex::new(Vec::new());

/// The waits of the submitted `lists` that are not met yet (taken from
/// them): what the console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    let retained = replay_wait_owners(lists);
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut unmet = Vec::new();
    waits.retain(|&(list, wait)| {
        if !lists.iter().any(|&l| l as usize == list) {
            return true;
        }
        if !wait.met() {
            unmet.push(wait);
        }
        retained.contains(&list)
    });
    unmet
}

/// The waits each of the submitted `lists` recorded (taken from them),
/// met or not, at the list's first place in the submission.
#[cfg(windows)]
pub(crate) fn waits_by_list(lists: &[This]) -> Vec<Vec<ValueWait>> {
    let retained = replay_wait_owners(lists);
    let mut waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let mut by = vec![Vec::new(); lists.len()];
    waits.retain(|&(list, wait)| {
        match lists.iter().position(|&l| l as usize == list) {
            Some(i) => {
                by[i].push(wait);
                retained.contains(&list)
            }
            None => true,
        }
    });
    by
}

/// Whole-list wait modes historically consume the wait registry at Execute.
/// Private replay must reevaluate its recorded waits on every Execute,
/// until Reset or final Release, without changing ordinary-list behavior.
fn replay_wait_owners(lists: &[This]) -> Vec<usize> {
    #[cfg(windows)]
    {
        lists.iter().copied().filter(|&this| {
            if this.is_null() { return false; }
            // SAFETY: the caller supplies live, closed guest lists.
            let list = unsafe { &*this.cast::<List>() };
            list.retained.is_some() || list.host.as_ref().is_some_and(|host| host.needs_serial_execution())
        }).map(|this| this as usize).collect()
    }
    #[cfg(not(windows))]
    {
        let _ = lists;
        Vec::new()
    }
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    let wait = ValueWait {
        address,
        comparison,
        reference,
        wide,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            met = wait.met(),
            "a list waits for a memory value"
        );
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} wide {wide} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    #[cfg(windows)]
    if crate::queue::cuts() {
        cut(this, wait);
        return;
    }
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((this as usize, wait));
}
extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    crate::note_list!(crate::calllog::ls::WAIT32, this, address, comparison, reference);
    wait_for(this, address, comparison, reference, false);
}
extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    crate::note_list!(crate::calllog::ls::WAIT64, this, address, comparison, reference);
    wait_for(this, address, comparison, reference, true);
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: one barrier on every shader
/// write (the title's buffer barriers order compute passes).
extern "system" fn barrier_groups(this: This, count: u32, _groups: *const u8) {
    crate::calllog::note_barrier_groups(this as u64, count, _groups);
    #[cfg(windows)]
    let captured = enhanced::enabled().then(|| enhanced::capture(count, _groups)).flatten();
    #[cfg(windows)]
    barrier_groups_recorded(this, count, captured.as_ref().map(|s| s.words.as_slice()));
    #[cfg(not(windows))]
    let _ = (this, count);
}

#[cfg(windows)]
fn barrier_groups_recorded(this: This, count: u32, words: Option<&[u64]>) {
    // Diagnostics: counted, and left out under `VICTORY_BARRIER_TEST=groups`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
        if crate::copystat::barrier_test() & 1 != 0 {
            return;
        }
    }
    #[cfg(windows)]
    if count > 0
        && let Some(list) = host_list(this)
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
        with_state(this, |_, state| state.synced());
        // SAFETY: the same layout; no resource named.
        let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        let wait = || {
            // SAFETY: an open list.
            unsafe { list.list.ResourceBarrier(std::slice::from_ref(&barrier)) }
        };
        if !words.is_some_and(|w| enhanced::execute(list, count, w, wait)) {
            wait();
        }
    }
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    crate::note_list!(crate::calllog::ls::WRITE32, this, address, value, _flush, _flags);
    let exact = defer_write(this, address, Written::Value(u64::from(value)), 4, None);
    value_written(this, address, u64::from(value), exact);
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    crate::note_list!(crate::calllog::ls::WRITE64, this, address, value, _flush, flags);
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    let exact = defer_write(this, address, what, 8, None);
    if let Written::Value(value) = what {
        value_written(this, address, value, exact);
    }
    #[cfg(windows)]
    if exact && !matches!(what, Written::Value(_)) { cut_after_store(this, true); }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `VICTORY_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64, exact: bool) {
    #[cfg(windows)]
    {
        if address == 0 || this.is_null() {
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = value;
        #[cfg(feature = "diagnostics")]
        if let Some(host) = host_list(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!("WRITE VALUE at {address:#x} value {value:#x}")
            });
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !exact && (!*ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WRITES").is_some_and(|v| v == "1"))
            || !crate::queue::cuts()) {
            return;
        }
        cut_after_store(this, exact);
    }
    #[cfg(not(windows))]
    let _ = (this, address, value, exact);
}

/// Ordered CPU callbacks must finish before any later native command
/// in this recording can execute; queries cut once after the whole batch.
#[cfg(windows)]
fn cut_after_store(this: This, exact: bool) {
    if this.is_null() { return; }
    if exact && !crate::queue::cuts() {
        crate::host::fail(format_args!("ordered value store requires actual recording cut execution"));
    }
    // SAFETY: the title passes one of our lists; a list is recorded by
    // one thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        if exact { crate::host::fail(format_args!("ordered value store lost its recording before cut")); }
        return;
    };
    let Some(fresh) = fresh_list() else {
        if exact { crate::host::fail(format_args!("cannot split at ordered value store")); }
        return;
    };
    current.close();
    if let Some(done) = list.host.replace(fresh) {
        // The part so far keeps its waits; nothing stands before the
        // next one but this part itself.
        let waits = std::mem::take(&mut list.gate);
        list.earlier.push(Part { waits, host: done });
    }
    if let Some(host) = list.host.as_ref() {
        list.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay(host);
    }
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize, resource: Option<This>) -> bool {
    if address == 0 {
        return false;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        return list.defer_write(address as *mut u8, what, bytes, resource);
    }
    #[cfg(windows)]
    if crate::host::ordered_value_stores() {
        crate::host::fail(format_args!("ordered value store has no recording owner"));
    }
    let _ = (this, resource);
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
    false
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, logged1::<0x108> as *const ()),             // 0x108 compute root signature
    (34, logged1::<0x110> as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view_at::<0x148> as *const ()),       // 0x148 CBV
    (42, state::graphics_view_at::<0x150> as *const ()),      // 0x150 CBV
    (43, state::compute_view_at::<0x158> as *const ()),       // 0x158 SRV
    (44, state::graphics_view_at::<0x160> as *const ()),      // 0x160 SRV
    (45, state::compute_view_at::<0x168> as *const ()),       // 0x168 UAV
    (46, state::graphics_view_at::<0x170> as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, logged0::<0x258> as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, shading_rate as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, query_mark as *const ()),             // 0xe0 BeginQuery
    (29, query_mark as *const ()),             // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`,
/// called from the title's state flush with its result unused.
/// shortcut: 0x470's purpose is unknown; ignored until a title shows it
/// matters.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, logged1::<0x470> as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));
/// Of lists whose calls are written down.
#[cfg(windows)]
static THIN_FUNCTIONS: Table<160> = Table(thin::table(false));
#[cfg(windows)]
static NEWER_THIN_FUNCTIONS: Table<160> = Table(thin::table(true));

#[cfg(test)]
mod tests {
    #[test]
    fn indirect14_exact_resource_extent_and_signature() {
        use super::*;
        let buffer = crate::resource::test_buffer(64);
        let count = crate::resource::test_buffer(4);
        let null = std::ptr::null();
        let base = crate::resource::buffer_bytes(buffer).unwrap().0 as u64;
        let count_base = crate::resource::buffer_bytes(count).unwrap().0 as u64;
        for (raw, kind, stride) in [
            (0, 0, 16),
            (1, 1, 20),
            (2, 2, 12),
            (10, 10, 12),
            (105, 10, 12),
        ] {
            let sig = [[raw, 0, 0, 0]];
            assert_eq!(
                prepare_indirect_inputs(
                    stride,
                    &sig,
                    1,
                    buffer,
                    64 - u64::from(stride),
                    count,
                    0,
                ),
                Some((kind, base + 64 - u64::from(stride), Some(count_base)))
            );
            assert_eq!(
                prepare_indirect_inputs(stride, &sig, 1, buffer, 68 - u64::from(stride), count, 0),
                None
            );
            assert_eq!(
                prepare_indirect_inputs(stride, &sig, 1, buffer, u64::MAX - 3, null, 0),
                None
            );
            assert_eq!(prepare_indirect_inputs(stride, &sig, 1, buffer, 1, null, 0), None);
            assert_eq!(prepare_indirect_inputs(stride, &sig, 1, buffer, 0, count, 4), None);
            assert_eq!(prepare_indirect_inputs(stride, &sig, 0, buffer, 0, null, 0), None);
            assert_eq!(prepare_indirect_inputs(stride - 4, &sig, 1, buffer, 0, null, 0), None);
        }
        assert_eq!(
            prepare_indirect_inputs(16, &[[2, 0, 0, 0]], 4, buffer, 0, null, 0),
            Some((2, base, None))
        );
        assert_eq!(prepare_indirect_inputs(16, &[[2, 0, 0, 0]], 5, buffer, 0, null, 0), None);
        assert_eq!(
            prepare_indirect_inputs(12, &[[2, 0, 0, 0]], u32::MAX, buffer, 0, null, 0),
            None
        );
        assert_eq!(prepare_indirect_inputs(12, &[[3, 0, 0, 0]], 1, buffer, 0, null, 0), None);
        assert_eq!(
            prepare_indirect_inputs(12, &[[2, 0, 0, 0]; 2], 1, buffer, 0, null, 0),
            None
        );
        assert_eq!(
            indirect_host_kind(0x69),
            Some(10),
            "Xbox mesh maps to host mesh"
        );
        assert_eq!(
            indirect_host_kind(0x0A),
            Some(10),
            "standard mesh stays mesh"
        );
        assert_eq!(indirect_host_kind(2), Some(2), "compute stays compute");
        assert_eq!(
            indirect_host_kind(3),
            None,
            "unknown signature remains unsupported"
        );
        assert!(
            !indirect_kind_allowed(0x69, false),
            "Xbox mesh remains off by default"
        );
        assert!(
            indirect_kind_allowed(0x69, true),
            "Xbox mesh can be opted in after validation"
        );
        assert!(
            indirect_kind_allowed(2, false),
            "compute is not affected by the mesh switch"
        );
        let release = |o: This| crate::object::slot::<extern "system" fn(This)->u32>(o,0x10)(o);
        assert_eq!(release(buffer),0);
        assert_eq!(release(count),0);
    }
    #[test]
    fn barrier_fallback_order14_preserves_alias_and_transition_order() {
        let mk = |kind, id| super::Barrier {
            kind, flags: 0, first: id as super::This, second: 0, last: 0,
        };
        // Two consecutive buffer barriers can share a global wait. The alias
        // and texture transition must remain between the two wait runs.
        let input = [mk(2, 1), mk(0, 2), mk(1, 3), mk(0, 4), mk(2, 5)];
        let (host, waits) = super::collect_host_barriers(
            &input,
            |b| match b.first as usize { 1 | 2 | 5 => None, _ => Some(*b) },
            |b| matches!(b.first as usize, 1 | 2 | 5),
        );
        let actual: Vec<_> = host.iter().map(|b| (b.kind, b.first as usize)).collect();
        assert_eq!(actual, [(2, 0), (1, 3), (0, 4), (2, 0)]);
        assert_eq!(waits, 2);
    }

    #[test]
    fn barrier_fallback_order14_controls_keep_existing_mapping() {
        let input = [
            super::Barrier { kind: 1, flags: 0, first: 3usize as super::This, second: 4, last: 0 },
            super::Barrier { kind: 0, flags: 0, first: 4usize as super::This, second: 0, last: 0 },
        ];
        let (host, waits) = super::collect_host_barriers(&input, |b| Some(*b), |_| false);
        assert_eq!(waits, 0);
        assert_eq!(host.iter().map(|b| (b.kind, b.first as usize, b.second)).collect::<Vec<_>>(),
            [(1, 3, 4), (0, 4, 0)]);
        let (host, waits) = super::collect_host_barriers(&input, |_| None, |_| true);
        assert_eq!(waits, 1);
        assert_eq!(host.len(), 1);
        assert_eq!((host[0].kind, host[0].first as usize), (2, 0));
    }
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    #[ignore = "requires physical D3D12 and opt-in ring and table retention"]
    fn repeated_constant_submission_keeps_dynamic_table_until_reset() {
        use windows::Win32::Graphics::Direct3D::{Fxc::D3DCompile, ID3DBlob};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::s;
        let host = crate::host::host().expect("D3D12 required");
        let title_heap = crate::descriptor::test_visible_heap();
        let heap = crate::descriptor::heap(title_heap).host().unwrap();
        let mut object = boxed(0, std::ptr::null(), false);
        let this = std::ptr::addr_of_mut!(*object).cast::<Object>().cast_const();
        let list = object.host.as_ref().unwrap();
        let first = heap.dynamic(1).unwrap();
        let (buffer, gpu, data, owner) = list.scratch_held(256).unwrap();
        assert!(owner.is_some(), "ring must be enabled");
        heap.constant_at_with_upload(first, &buffer, gpu, 256, owner);
        object.state.get_mut().unwrap().test_hold_table(title_heap as usize, heap.id(), first);
        let mut input = [11u32, 22, 33, 44];
        list.defer_fill(data, input.as_mut_ptr().cast(), 16);
        let output = host.uav_buffer(256).unwrap();
        let read = host.read_back_buffer(16).unwrap();
        const SOURCE: &str = "#define RS \"DescriptorTable(CBV(b0)),UAV(u0)\"\ncbuffer C:register(b0){uint4 value;}\nRWByteAddressBuffer result:register(u0);\n[RootSignature(RS)] [numthreads(1,1,1)] void main(){result.Store4(0,value);}";
        let mut code: Option<ID3DBlob> = None;
        unsafe {
            D3DCompile(SOURCE.as_ptr().cast(), SOURCE.len(), s!("repeat-test"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None).unwrap();
            let code = code.unwrap();
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, bytes).unwrap();
            let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len()},
                ..Default::default()
            }).unwrap();
            list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.ResourceBarrier(&[crate::host::transition(&output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.list.SetComputeRootDescriptorTable(0, heap.gpu_handle(first));
            list.list.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
            list.list.Dispatch(1,1,1);
            list.list.ResourceBarrier(&[crate::host::transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.list.CopyBufferRegion(&read, 0, &output, 0, 16);
            list.list.ResourceBarrier(&[crate::host::transition(&output, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
            list.close();
            for cycle in 0..3 {
                input[0] = 11 + cycle;
                std::hint::black_box(&input);
                host.execute_sync_internal(list);
                let mut mapped = std::ptr::null_mut();
                read.Map(0, None, Some(&mut mapped)).unwrap();
                assert_eq!(std::slice::from_raw_parts(mapped.cast::<u32>(), 4), &input);
                read.Unmap(0, None);
                tables_done(&[this]);
                assert!(object.state.lock().unwrap().test_has_table(), "still-submittable recording lost its table");
                if cycle == 0 {
                    // A full-ring request cannot evict the retained CBV.
                    let pressure = host.new_list().unwrap();
                    let (other, _) = pressure.scratch(16 << 20).unwrap();
                    assert_ne!(other, gpu);
                    pressure.close();
                }
            }
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
        list.reset();
        object.state.get_mut().unwrap().reset(std::ptr::null());
        assert!(!object.state.get_mut().unwrap().test_has_table());
        let next = host.new_list().unwrap();
        let (reused, _) = next.scratch(16 << 20).unwrap();
        assert_eq!(reused, unsafe { buffer.GetGPUVirtualAddress() }, "reset must free the entire ring");
        next.close();
        drop(object);
        assert_eq!(slot::<extern "system" fn(This)->u32>(title_heap, 0x10)(title_heap), 0);
        eprintln!("three repeated constant shader submissions matched 12 words");
    }

    #[test]
    fn inline_state_fields_match_the_documented_offsets() {
        assert_eq!(offset_of!(List, inline_flags), 0x140);
        assert_eq!(offset_of!(List, graphics_root_headers), 0x144);
        assert_eq!(offset_of!(List, compute_root_headers), 0x344);
        assert_eq!(offset_of!(List, pipeline_shadow), 0x544);
        assert_eq!(offset_of!(List, pipeline_shadow) + 32, 0x564);
        assert!(offset_of!(List, uploads) >= 0x564);
    }

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).uploads }.lock().unwrap().is_empty());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }
}
