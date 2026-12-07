//! List calls that only write down their arguments (`VICTORY_THIN=1`); what
//! they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title makes 45,000 to 60,000 list calls a frame. Each was
//! translated inside the call, 3.5 us of it, 160 to 190 ms of processor time a
//! frame on the title's five recording threads; its own code between the calls
//! is a tenth of that. Nothing else of the title's frame could go on
//! meanwhile: recording took 55 of 65 ms, and behind it the card stood idle
//! for half the frame (timeline waits-3). On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a list
//! of ours ([`Recording::back`]) that the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), several
//! lists at a time. A submission goes into the line of submissions
//! (`crate::queue::behind`) as it was made, by the recordings' names; the
//! thread that serves the line goes on with it when they are translated.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the card of the console looks at when the list runs (descriptor heaps,
//! constants, upload memory, indirect arguments): it must stay as it is until
//! the list has run, and no fence behind the list is set before. What D3D12
//! reads at the call is copied at the call: the arrays and structures passed,
//! and the render target and depth views, whose slots may be written again
//! right after. Objects named (pipelines, resources) must live until the list
//! has run; a recording the title resets or releases without submitting it is
//! not run any further.

use super::*;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads.
const CHUNK: usize = 1024;

/// Whether list calls are only written down (`VICTORY_THIN=1`; needs the line
/// of submissions, which it turns on).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted() && crate::host::host().is_some() && crate::queue::line_on() && {
            start();
            true
        }
    })
}

/// Whether it is asked for.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN").is_some_and(|v| v == "1"))
}

/// What a title list keeps: the recording being written and the words of it
/// not handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    closed: bool,
    submitted: bool,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Lets go of the recording there is: one never submitted is not run any
    /// further.
    fn leave(&mut self) {
        let recording = self.recording.take();
        if let Some(recording) = &recording
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        // These words have never been handed over; their owned arguments
        // have not been taken by a translator.
        discard_pending(&self.words);
        self.words.clear();
        // Keep the recording's object references until the pending owned
        // arguments have been destroyed as well.
        drop(recording);
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        self.recording = Some(Arc::new(Recording::new(kind)));
        self.closed = false;
        self.submitted = false;
        self.put(RESET, &[pipeline as u64]);
    }

    pub(super) fn retain_translation(&self, lease: super::allocator_completion::Translation) {
        if let Some(recording) = &self.recording {
            *held(&recording.allocator_translation) = Some(lease);
        }
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        if op == Plain::COMPUTE_VIEW as u64 || op == Plain::GRAPHICS_VIEW as u64 {
            if let Some(key) = self.pin_buffer(args[1], None) {
                let owned = if op == Plain::COMPUTE_VIEW as u64 { COMPUTE_VIEW_OWNED } else { GRAPHICS_VIEW_OWNED };
                self.put(owned, &[args[0], args[1], key.start, key.resource as u64]);
                return;
            }
        }
        // These argument positions are resource objects, not GPU addresses.
        let positions: &[usize] = match op {
            n if n == Plain::COPY_BUFFER as u64 || n == Plain::RESOLVE as u64 => &[0, 2],
            n if n == Plain::COPY_RESOURCE as u64 || n == Plain::COPY_RESOURCE_X as u64 => &[0, 1],
            n if n == Plain::RESOLVE_QUERIES as u64 => &[4],
            n if n == Plain::EXECUTE_INDIRECT as u64 => &[2, 4],
            _ => &[],
        };
        if !positions.is_empty() {
            self.keep_resources(positions.iter().map(|&i| args[i] as This));
        }
        // These are also pointers to live objects, not GPU addresses.
        // RESET carries the initial pipeline; a later SET_PIPELINE may
        // replace it before the translator has read either one.
        if op == RESET || op == Plain::SET_PIPELINE as u64 {
            self.keep_objects(std::iter::once(args[0] as This), crate::pipeline::release);
        } else if op == Plain::EXECUTE_INDIRECT as u64 {
            self.keep_objects(std::iter::once(args[0] as This), crate::signature::release);
        }
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    /// Take references before handing a packet to the translator. Only
    /// accepted packets acquire references.
    fn keep_resources(&self, resources: impl IntoIterator<Item = This>) {
        self.keep_objects(resources, crate::resource::resource_release);
    }

    fn pin_buffer(&self, address: u64, len: Option<u64>) -> Option<crate::shadow::BufferKey> {
        if self.closed { return None; }
        self.recording.as_ref()?.resources.pin_buffer(address, len)
    }

    fn keep_objects(&self, objects: impl IntoIterator<Item = This>, release: ReleaseObject) {
        if !self.closed && let Some(recording) = &self.recording {
            recording.resources.keep(objects, release);
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: the words just made hold the bytes; plain data.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len())
            };
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | len << 16;
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = held(&WORDS).pop().unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
        let words = std::mem::replace(&mut self.words, fresh);
        CHUNKS.fetch_add(1, Relaxed);
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if schedule {
            held(&READY).push_back(recording.clone());
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.put(CLOSE, &[]);
        self.closed = true;
        self.hand_over();
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
/// Recordings with words to translate.
static READY: Mutex<VecDeque<Arc<Recording>>> = Mutex::new(VecDeque::new());
static WORK: Condvar = Condvar::new();
/// Lists of ours nobody uses, closed.
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Since the last line of the log: streams handed over; calls translated and
/// the microseconds that took (all threads), recordings translated, and
/// recordings let go of in the middle.
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One recording of a title list: what was written of it and not translated
/// yet, and the list of ours it goes to.
pub(crate) struct Recording {
    kind: u32,
    resources: Arc<ResourceRefs>,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
    allocator_translation: Mutex<Option<super::allocator_completion::Translation>>,
}

type ReleaseObject = extern "system" fn(This) -> u32;

/// One reference to each explicitly named or proven address owner in a recording. The
/// producer and translator share the recording; the detached submission
/// shares this set independently of the reusable back-list wrapper.
/// Each object uses its own final-release implementation.
#[derive(Default)]
pub(crate) struct ResourceRefs(Mutex<HashMap<usize, ReleaseObject>>);

impl ResourceRefs {
    fn pin_buffer(&self, address: u64, len: Option<u64>) -> Option<crate::shadow::BufferKey> {
        let key = crate::shadow::pin_buffer(address, len)?;
        // The registry already took one live reference. Transfer it into
        // the same submission owner set as explicitly named resources.
        let mut owned = held(&self.0);
        if let std::collections::hash_map::Entry::Vacant(entry) = owned.entry(key.resource) {
            entry.insert(crate::resource::resource_release);
        } else {
            drop(owned);
            crate::resource::resource_release(key.resource as This);
        }
        Some(key)
    }

    fn keep(&self, objects: impl IntoIterator<Item = This>, release: ReleaseObject) {
        let mut owned = held(&self.0);
        for object in objects {
            // The typed list methods receive live runtime objects or null.
            if !object.is_null() && let std::collections::hash_map::Entry::Vacant(entry) = owned.entry(object as usize) {
                object::add_ref(object);
                entry.insert(release);
            }
        }
    }
}

impl Drop for ResourceRefs {
    fn drop(&mut self) {
        for (object, release) in self.0.get_mut().unwrap_or_else(|e| e.into_inner()).drain() {
            release(object as This);
        }
    }
}

pub(crate) type SubmissionResources = Arc<[Arc<ResourceRefs>]>;

/// A submission may be cut into several jobs. Each detached part shares
/// these owners until its existing completion/recycling path releases it.
pub(crate) fn submission_resources(recordings: &[Arc<Recording>]) -> SubmissionResources {
    recordings.iter().map(|r| r.resources.clone()).collect()
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// That list was closed by the stream.
    closed: bool,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            resources: Arc::new(ResourceRefs::default()),
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            allocator_translation: Mutex::default(),
        }
    }

    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Waits until it is translated.
    pub(crate) fn wait(&self) {
        let mut inner = held(&self.inner);
        while !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The list of ours it went to (null: it was never begun).
    pub(crate) fn back(&self) -> This {
        held(&self.inner).back as This
    }

    /// Translates what there is.
    fn run(&self) {
        loop {
            let (chunk, back) = {
                let mut inner = held(&self.inner);
                let Some(chunk) = inner.chunks.pop_front() else {
                    inner.scheduled = false;
                    return;
                };
                if inner.back == 0 {
                    inner.back = back_list(self.kind) as usize;
                }
                (chunk, inner.back as This)
            };
            let began = std::time::Instant::now();
            let (calls, closed) = translate(back, &chunk, || self.abandoned.load(Acquire));
            STATS[0].fetch_add(calls, Relaxed);
            STATS[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            let mut inner = held(&self.inner);
            inner.kept.push(chunk);
            if closed {
                inner.closed = true;
                let kept = std::mem::take(&mut inner.kept);
                // No translation can touch the old recording after CLOSE.
                // Submitted GPU work has its own ticket; abandoned work
                // retains the lease until the recording itself is dropped.
                drop(held(&self.allocator_translation).take());
                self.done.store(true, Release);
                self.moved.notify_all();
                drop(inner);
                give_back(kept);
                STATS[2].fetch_add(1, Relaxed);
                crate::queue::line_moved();
            }
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        // Only queued chunks still own their UPLOAD and EXTERNAL arguments.
        // Kept chunks have been translated and contain the old addresses,
        // not ownership. Do not consume those addresses a second time.
        for chunk in &inner.chunks {
            discard_pending(chunk);
        }
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            if !inner.closed {
                // Left in the middle.
                STATS[3].fetch_add(1, Relaxed);
                super::close(inner.back as This);
            }
            if self.abandoned.load(Acquire) {
                // No submission took this recording. Its private back list
                // can still hold translated uploads, dynamic descriptor
                // slots and wait-cut parts. Dispose of them while the
                // recording's ResourceRefs are live, rather than keeping
                // them in BACKS until an unrelated recording resets it.
                // A legacy wait is keyed by the wrapper's address, so it
                // must be removed before that address can be reused.
                held(&super::VALUE_WAITS).retain(|&(list, _)| list != inner.back);
                // SAFETY: back_list transfers the Box to the recording
                // without handing it to the title (its COM count is zero).
                // This is the last recording reference, and abandonment
                // excludes submission, so no translator or queue uses it.
                drop(unsafe { Box::from_raw(inner.back as *mut List) });
            } else {
                held(&BACKS).push(inner.back);
            }
        }
    }
}

fn give_back(streams: Vec<Vec<u64>>) {
    let mut words = held(&WORDS);
    for mut s in streams {
        if words.len() < 1024 && s.capacity() <= 16 * CHUNK {
            s.clear();
            words.push(s);
        }
    }
}

/// A list of ours, closed.
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    let list: This = Box::into_raw(super::boxed(kind, std::ptr::null(), false)).cast_const().cast();
    super::close(list);
    list
}

fn start() {
    let threads = std::env::var("VICTORY_THIN_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8usize).clamp(1, 32);
    for i in 0..threads {
        let worker = move || {
            crate::cores::keep_many_on_fast_cores("victory-list");
            crate::queue::no_drain_here();
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        match ready.pop_front() {
                            Some(r) => break r,
                            None => ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner()),
                        }
                    }
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run())).is_err() {
                    crate::host::fail(format_args!("a thread that translates lists panicked"));
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("victory-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    tracing::info!(threads, "list calls are written down and translated by threads of ours (VICTORY_THIN=1)");
}

/// The recordings of submitted lists, in order (one that was not begun is left
/// out).
pub(crate) fn submitted(lists: &[This]) -> (Arc<[Arc<Recording>]>, Vec<Option<super::AllocatorTicket>>) {
    super::require_distinct_lists(lists);
    let mut recordings = Vec::new();
    let mut tickets = Vec::new();
    for &this in lists {
        if this.is_null() { continue; }
        // SAFETY: the title passes its lists, which nobody records into now.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        if super::allocator_tracking() && (!list.thin.closed || list.thin.submitted) {
            super::allocator_fault("thin submission is open or has already been submitted");
        }
        list.thin.close();
        super::close_allocator(list);
        if let Some(recording) = list.thin.recording.clone() {
            let Ok(ticket) = super::submission_ticket(list) else { continue };
            list.thin.submitted = true;
            recordings.push(recording);
            tickets.push(ticket);
        } else if super::allocator_tracking() {
            super::allocator_fault("thin submission has no recording");
        }
    }
    (recordings.into(), tickets)
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !wanted() || !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "list calls translated by threads of ours per frame (VICTORY_THIN): {:.0} in {:.1} ms (all threads), {:.1} lists, {:.1} pieces; left in the middle {:.2}",
        s[0],
        s[1] / 1000.0,
        s[2],
        CHUNKS.swap(0, Relaxed) as f64 / frames,
        s[3]
    );
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title calls,
/// and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        /// Whether `op` was one of them; done on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    COMPUTE_TABLE compute_table = state::compute_table, (slot: u32, handle: u64);
    GRAPHICS_TABLE graphics_table = state::graphics_table, (slot: u32, handle: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view_unowned, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view_unowned, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u64);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64);
    SYNC sync = super::sync, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
/// Work of ours (`super::external`), boxed.
const EXTERNAL: u64 = after(17);
const BARRIER_GROUPS_SNAPSHOT: u64 = after(18);
const INDEX_BUFFER_OWNED: u64 = after(19);
const VERTEX_BUFFERS_OWNED: u64 = after(20);
const COMPUTE_VIEW_OWNED: u64 = after(21);
const GRAPHICS_VIEW_OWNED: u64 = after(22);

fn key_words(key: Option<crate::shadow::BufferKey>) -> [u64; 2] {
    key.map_or([0; 2], |k| [k.start, k.resource as u64])
}

fn key_from_words(words: &[u64]) -> Option<crate::shadow::BufferKey> {
    (words[1] != 0).then_some(crate::shadow::BufferKey { start: words[0], resource: words[1] as usize })
}

/// The owned arguments of the two commands that transfer a Box rather than
/// copy plain words. Both replay and discard take exactly the same ownership.
enum Owned {
    Upload(Upload),
    External(super::External),
}

/// Take an owned argument once, from a command that has not been translated.
///
/// # Safety
/// For an owned opcode the payload must contain its unique, still-live
/// Box::into_raw address, produced by allocate_upload or put_external.
unsafe fn take_owned(op: u64, w: &[u64]) -> Option<Owned> {
    match op {
        UPLOAD => Some(Owned::Upload(*unsafe { Box::from_raw(w[0] as *mut Upload) })),
        EXTERNAL => Some(Owned::External(*unsafe { Box::from_raw(w[0] as *mut super::External) })),
        _ => None,
    }
}

/// Release owned arguments in an unhanded or queued stream, without running
/// any commands. These streams are assembled by Front, not external bytes.
/// Advance by whole packets, so payload words that look like opcodes are
/// never interpreted as another owner.
fn discard_pending(mut stream: &[u64]) {
    while let Some(&header) = stream.first() {
        let len = (header >> 16) as usize;
        let (packet, rest) = stream.split_at(1 + len);
        // SAFETY: callers pass only unconsumed streams, and each owned
        // command is named once. Kept (translated) streams never enter here.
        drop(unsafe { take_owned(header & 0xffff, &packet[1..]) });
        stream = rest;
    }
}

/// Writes down work of ours at this place of a title list's stream
/// ([`super::external`]); gives it back if the list is not written down.
pub(super) fn put_external(this: This, work: super::External) -> Result<(), super::External> {
    if !wanted() || !on() {
        return Err(work);
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return Err(work);
    }
    front.put(EXTERNAL, &[Box::into_raw(Box::new(work)) as u64]);
    Ok(())
}

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A view's record as it is now (zeros for no view), so that its slot may be
/// written again: the copy stands for the handle.
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a descriptor slot the title passes (they are larger).
        unsafe {
            std::ptr::copy_nonoverlapping(handle as *const u8, words.as_mut_ptr().cast(), size_of::<RtvRecord>())
        };
    }
    words
}
const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

/// The resource in the exact copied view, not a second read of its mutable
/// descriptor slot. Accept only the expected tag and our resource table.
/// As with explicit resource arguments, a valid view must name a live
/// resource when the caller records the command; this is not a stale-pointer
/// recovery mechanism.
fn view_resource(words: &[u64], depth: bool) -> Option<This> {
    debug_assert_eq!(words.len(), RECORD);
    let handle = words.as_ptr() as u64;
    let view = if depth {
        crate::descriptor::dsv_record(handle)
    } else {
        crate::descriptor::rtv_record(handle)
    }?;
    let resource = view.resource;
    (!resource.is_null() && crate::resource::is_resource(resource)).then_some(resource)
}

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    super::close_allocator(unsafe { &*this.cast::<List>() });
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    list_reset_impl(this, allocator, pipeline, false)
}
fn list_reset_impl(this: This, allocator: This, pipeline: This, reset_x: bool) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let Ok(recording) = super::allocator_recording_for_reset(allocator, reset_x) else { return E_INVALIDARG };
    let receipt=recording.as_ref().and_then(|r|r.producer_reset_receipt());
    let list = unsafe { &*this.cast::<List>() };
    let translation = recording.as_ref().map(|r| r.translating());
    let old = std::mem::replace(&mut *list.allocator_recording.lock().unwrap_or_else(|e| e.into_inner()), recording);
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    if let Some(translation) = translation {
        front(this).retain_translation(translation);
    }
    drop(old);
    if !receipt.is_none_or(|r|r.complete(this as usize)) { return E_INVALIDARG; }
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset_impl(this, allocator, pipeline, true)
}
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    front.put(UPLOAD, &[Box::into_raw(Box::new(block)) as u64]);
    place
}
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        let f = front(this);
        // SAFETY: the same valid barrier array copied below. Only alias
        // barriers interpret the second word as a resource pointer.
        let items = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        f.keep_resources(items.iter().flat_map(|b| [
            if b.kind <= 2 { b.first } else { std::ptr::null() },
            if b.kind == 1 { b.second as This } else { std::ptr::null() },
        ]));
        f.put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}
extern "system" fn barrier_groups(this: This, count: u32, _groups: *const u8) {
    record_groups(this, count, _groups, super::enhanced::enabled());
}
fn record_groups(this: This, count: u32, groups: *const u8, enabled: bool) {
    let f = front(this);
    if f.closed || f.recording.is_none() { return; }
    if enabled && let Some(snapshot) = super::enhanced::capture(count, groups) {
        f.keep_resources(snapshot.resources);
        crate::calllog::note_barrier_groups(this as u64, count, groups);
        let mut args = Vec::with_capacity(1 + snapshot.words.len());
        args.push(u64::from(count));
        args.extend(snapshot.words);
        f.put(BARRIER_GROUPS_SNAPSHOT, &args);
    } else {
        f.put(BARRIER_GROUPS, &[u64::from(count)]);
    }
}
extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    let f = front(this);
    if count != 0 {
        // SAFETY: the same live heap pointers copied into the packet below.
        let heaps = unsafe { std::slice::from_raw_parts(items, count as usize) };
        f.keep_objects(heaps.iter().copied(), crate::descriptor::release);
    }
    f.put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    let f = front(this);
    if f.closed || f.recording.is_none() { return; }
    // Read and copy the same view; the original input need not be aligned.
    let value = given.then(|| unsafe { view.read_unaligned() });
    if let Some(v) = value && let Some(key) = f.pin_buffer(v.address, Some(u64::from(v.size))) {
        let key = key_words(Some(key));
        f.put_with(INDEX_BUFFER_OWNED, &[1], &[bytes_of(&v, 1), bytes_of(key.as_ptr(), 2)]);
    } else {
        let view = value.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
        f.put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
    }
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    let f = front(this);
    let mut keys = [[0u64; 2]; 32];
    let mut captured = [VertexView::default(); 32];
    let n = (count as usize).min(32usize.saturating_sub(start as usize));
    if f.closed || f.recording.is_none() { return; }
    if given {
        // Only the slots that the back draw state can bind acquire owners.
        for (i, key) in keys[..n].iter_mut().enumerate() {
            let view = unsafe { views.add(i).read_unaligned() };
            captured[i] = view;
            *key = key_words(f.pin_buffer(view.address, Some(u64::from(view.size))));
        }
    }
    let owned = keys[..n].iter().any(|key| key[1] != 0);
    let copied = if given { n } else { 0 };
    // Preserve the old full packet, including ignored out-of-range slots;
    // for bound slots the bytes and ownership come from the same snapshot.
    let tail = if given { unsafe { views.add(copied) } } else { views };
    f.put_with(
        if owned { VERTEX_BUFFERS_OWNED } else { VERTEX_BUFFERS },
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(captured.as_ptr(), copied), bytes_of(tail, count as usize - copied),
          bytes_of(keys.as_ptr(), if owned { n } else { 0 })],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views of 128 bytes.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    let f = front(this);
    f.keep_resources(
        records[..count * RECORD].chunks_exact(RECORD).filter_map(|v| view_resource(v, false))
            .chain(std::iter::once(&records[count * RECORD..]).filter_map(|v| view_resource(v, true))),
    );
    f.put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    let f = front(this);
    f.keep_resources(std::iter::once(&view[..]).filter_map(|v| view_resource(v, false)));
    f.put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    let f = front(this);
    f.keep_resources(std::iter::once(&view[..]).filter_map(|v| view_resource(v, true)));
    f.put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    let f = front(this);
    // SAFETY: both locations were checked non-null and are copied below.
    f.keep_resources(unsafe { [(*dst).resource, (*src).resource] });
    f.put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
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

/// Reconstruct the temporary descriptor handles for the target bind.
/// The receiving state must copy the records while this packet is live.
fn target_args(w: &[u64]) -> ([u64; 8], usize, u64) {
    let n = w[0] as usize;
    let mut handles = [0u64; 8];
    let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
    for (k, h) in handles.iter_mut().enumerate().take(n) {
        if w[1] >> k & 1 != 0 {
            *h = place(k);
        }
    }
    let depth = if w[2] != 0 { place(n) } else { 0 };
    (handles, n, depth)
}

/// Makes the calls of a stream on `list`: how many, and whether the last one
/// closed it. Once `left` says so only what must not be lost is done.
fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = left();
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        calls += 1;
        if calls % 64 == 0 {
            skip = left();
        }
        // SAFETY: translate consumes each queued command exactly once.
        if let Some(owned) = unsafe { take_owned(op, w) } {
            match owned {
                Owned::Upload(block) => {
                    // SAFETY: a list of ours. Keep uploads with the back
                    // list even when abandoning, as before.
                    let uploads = unsafe { &(*list.cast::<List>()).uploads };
                    held(uploads).push(block);
                }
                Owned::External(work) => {
                    // A recording let go of drops it unrun.
                    if !skip {
                        super::run_external(list, work);
                    }
                }
            }
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        if run_plain(op, list, w) {
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            RESET => {
                // This private translation list has no title allocator;
                // the front's submission ticket is transferred at unfold.
                super::reset_recording(list, None, w[0] as This);
            }
            CLOSE => {
                super::close(list);
                closed = true;
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => super::barrier_groups(list, n as u32, std::ptr::null()),
            BARRIER_GROUPS_SNAPSHOT => super::barrier_groups_recorded(list, n as u32, Some(&w[1..])),
            VIEWPORTS => state::viewports(list, n as u32, at(w, 1, n)),
            SCISSORS => state::scissors(list, n as u32, at(w, 1, n)),
            BLEND_FACTOR => state::blend_factor(list, at(w, 1, n)),
            HEAPS => state::heaps(list, n as u32, at(w, 1, n)),
            COMPUTE_CONSTANTS => {
                state::compute_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            GRAPHICS_CONSTANTS => {
                state::graphics_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            INDEX_BUFFER => state::index_buffer(list, at(w, 1, n)),
            INDEX_BUFFER_OWNED => state::index_buffer_owned(list, at(w, 1, n), key_from_words(&w[3..5])),
            VERTEX_BUFFERS => {
                let views = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
                state::vertex_buffers(list, w[0] as u32, (w[0] >> 32) as u32, views);
            }
            VERTEX_BUFFERS_OWNED => {
                let start = w[0] as u32;
                let count = (w[0] >> 32) as u32;
                let keys = w[2 + 2 * count as usize..].chunks_exact(2).map(key_from_words).collect::<Vec<_>>();
                state::vertex_buffers_owned(list, start, count, at_or(w, 2), &keys);
            }
            COMPUTE_VIEW_OWNED | GRAPHICS_VIEW_OWNED => {
                state::view_owned(list, op == COMPUTE_VIEW_OWNED, w[0] as u32, w[1], key_from_words(&w[2..4]));
            }
            TARGETS => {
                let (handles, n, depth) = target_args(w);
                state::targets(list, n as u32, handles.as_ptr(), 0, &depth);
            }
            CLEAR_RTV => {
                super::clear_rtv(
                    list,
                    w[1..].as_ptr() as u64,
                    at_or(w, 1 + RECORD),
                    n as u32,
                    at(w, 1 + RECORD + 2, n),
                );
            }
            CLEAR_DSV => {
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            _ => {}
        }
    }
    (calls, closed)
}

/// The table of a list whose calls are written down: that of the others with
/// the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 50] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_view as *const ()),
    (44, graphics_view as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, list_reset_x as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn command_replay_list(table: &'static Table<160>) -> List {
        // Construct a recording without boxed(), which would ask for a
        // host adapter. No worker is scheduled: this stream is below CHUNK.
        List {
            object: Object::new(table),
            kind: 0,
            put: [0; 5],
            reserved: [0; 64],
            inline_flags: [0; 4],
            graphics_root_headers: [0; 128],
            compute_root_headers: [0; 128],
            pipeline_shadow: [0; 8],
            newer: [0; 256],
            uploads: Default::default(),
            allocator_recording: Default::default(),
            allocator_transfer: Default::default(),
            detached_replay: None,
            host: None,
            state: Default::default(),
            earlier: Vec::new(),
            gate: Vec::new(),
            retained: None,
            degraded_cut: false,
            thin: Front::default(),
        }
    }

    fn command_replay_commands() -> Vec<super::super::fixed::Command> {
        use super::super::fixed::Command;
        let index = IndexView { address: 0x1000, size: 40, format: 0x39 };
        let vertex = VertexView { address: 0x2000, size: 128, stride: 16 };
        vec![
            Command::Topology(6), Command::Stencil(0x12), Command::Index(index),
            Command::Vertices(vec![vertex]),
            Command::Draw { vertices: 3, instances: 2, first: 1 },
            Command::DrawIndexed { indices: 4, instances: 3, first: 2, base: -7 },
        ]
    }

    #[test]
    fn recording17_barrier_order_and_reset_use_real_thin_table() {
        let mut list = command_replay_list(&super::super::NEWER_THIN_FUNCTIONS);
        let this = std::ptr::addr_of_mut!(list).cast::<Object>().cast_const();
        let null = std::ptr::null();
        let allocator = std::ptr::NonNull::<Object>::dangling().as_ptr().cast_const();
        let reset = object::slot::<extern "system" fn(This, This, This) -> HRESULT>(this, 0x50);
        let close = object::slot::<extern "system" fn(This) -> HRESULT>(this, 0x48);
        let groups = object::slot::<extern "system" fn(This, u32, *const u8)>(this, 0x490);
        let draw = object::slot::<extern "system" fn(This, u32, u32, u32, u32)>(this, 0x60);
        let dispatch = object::slot::<extern "system" fn(This, u32, u32, u32)>(this, 0x70);
        assert_eq!(reset(this, allocator, null), S_OK);
        let old = list.thin.recording.clone().unwrap();
        // Simulate an already scheduled translator without starting any
        // worker. Close still transfers the exact stream to the recording.
        held(&old.inner).scheduled = true;
        let mut source = [0u64; 4];
        draw(this, 3, 1, 0, 0);
        groups(this, 2, source.as_ptr().cast());
        source.fill(u64::MAX);
        dispatch(this, 4, 5, 6);
        groups(this, 0, null.cast());
        assert_eq!(close(this), S_OK);
        // A closed front does not accept another draw or group.
        draw(this, 99, 1, 0, 0);
        groups(this, 1, source.as_ptr().cast());
        let expected = [
            RESET | 1 << 16, 0,
            Plain::DRAW as u64 | 4 << 16, 3, 1, 0, 0,
            BARRIER_GROUPS | 1 << 16, 2,
            Plain::DISPATCH as u64 | 3 << 16, 4, 5, 6,
            BARRIER_GROUPS | 1 << 16, 0,
            CLOSE,
        ];
        assert_eq!(held(&old.inner).chunks.front().unwrap(), &expected);
        // The group's temporary address was not retained. The supported
        // host operation is the existing count-only ordering barrier.
        let (queued, _tickets) = submitted(&[this]);
        assert!(Arc::ptr_eq(&queued[0], &old));
        assert_eq!(reset(this, allocator, null), S_OK);
        assert!(!old.abandoned.load(Acquire));
        assert_eq!(held(&queued[0].inner).chunks.front().unwrap(), &expected);
        assert_eq!(list.thin.words, [RESET | 1 << 16, 0]);
        // Reset without submission discards that recording instead.
        let abandoned = list.thin.recording.clone().unwrap();
        groups(this, 1, null.cast());
        assert_eq!(reset(this, allocator, null), S_OK);
        assert!(abandoned.abandoned.load(Acquire));
        assert_eq!(list.thin.words, [RESET | 1 << 16, 0]);
        assert_eq!(list.put, [0; 5]);
    }

    #[test]
    fn command_replay_uses_the_real_thin_table_and_keeps_views() {
        use super::super::fixed;
        let mut list = command_replay_list(&super::super::THIN_FUNCTIONS);
        list.thin.begin(0, std::ptr::null());
        let this = std::ptr::addr_of_mut!(list).cast::<Object>().cast_const();
        let commands = command_replay_commands();
        stencil_ref(this, 0x55);
        // SAFETY: synthetic live list with the actual thin table and no host.
        // The list only copies the view descriptors and scalar arguments.
        unsafe { fixed::record(this, &commands) };
        drop(commands);
        stencil_ref(this, 0x66);
        let words = &list.thin.words;
        let expected = [
            RESET | 1 << 16, 0,
            Plain::STENCIL_REF as u64 | 1 << 16, 0x55,
            Plain::TOPOLOGY as u64 | 1 << 16, 6,
            Plain::STENCIL_REF as u64 | 1 << 16, 0x12,
            INDEX_BUFFER | 3 << 16, 1, 0x1000, 40 | (0x39 << 32),
            VERTEX_BUFFERS | 4 << 16, 1 << 32, 1, 0x2000, 128 | (16 << 32),
            Plain::DRAW as u64 | 4 << 16, 3, 2, 1, 0,
            Plain::DRAW_INDEXED as u64 | 5 << 16, 4, 3, 2, (-7i32) as u64, 0,
            Plain::STENCIL_REF as u64 | 1 << 16, 0x66,
        ];
        assert_eq!(words, &expected);
        assert_eq!(list.put, [0; 5]);
    }

    #[test]
    fn command_replay_uses_the_real_immediate_table_in_order() {
        use super::super::fixed;
        use crate::calllog::{ANY, ls, list_call, scope};
        let mut list = command_replay_list(&super::super::NEWER_LIST_FUNCTIONS);
        let this = std::ptr::addr_of_mut!(list).cast::<Object>().cast_const();
        ANY.store(true, Relaxed);
        // SAFETY: a synthetic live list with the real immediate table;
        // host=None keeps all work on the CPU, including draws.
        let (_, calls) = scope(|| {
            state::stencil_ref(this, 0x55);
            unsafe { fixed::record(this, &command_replay_commands()) };
            state::stencil_ref(this, 0x66);
        });
        let id = this as u64;
        let bytes = |address: u64, size: u32, extra: u32| {
            [address.to_le_bytes().as_slice(), size.to_le_bytes().as_slice(), extra.to_le_bytes().as_slice()].concat()
        };
        assert_eq!(calls, vec![
            list_call(ls::STENCIL_REF, id, &[0x55], &[]),
            list_call(ls::TOPOLOGY, id, &[6], &[]),
            list_call(ls::STENCIL_REF, id, &[0x12], &[]),
            list_call(ls::INDEX_BUFFER, id, &[], &bytes(0x1000, 40, 0x39)),
            list_call(ls::VERTEX_BUFFERS, id, &[0, 1], &bytes(0x2000, 128, 16)),
            list_call(ls::DRAW, id, &[3, 2, 1, 0], &[]),
            list_call(ls::DRAW_INDEXED, id, &[4, 3, 2, (-7i32) as u64, 0], &[]),
            list_call(ls::STENCIL_REF, id, &[0x66], &[]),
        ]);
        assert_eq!(list.put, [0; 5]);
    }

    /// Every method of the tables that records is written down too: what is
    /// left in both tables alike records nothing.
    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 28, 29, 33, 34, 73, 99, 124];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(
                METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot),
                "slot {slot} is written down and not there"
            );
        }
    }

    /// Arguments come out of a stream as they went in.
    #[test]
    fn a_stream_gives_back_what_was_written() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, Word::word(-7i32), 5]);
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        f.put_with(COMPUTE_CONSTANTS, &[4 | 2 << 32, 3], &[bytes_of([7u32, 8, 9].as_ptr(), 3)]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (Plain::DRAW_INDEXED as u64, 5));
        assert_eq!(<i32 as Word>::unword(s[4]), -7);
        let w = &s[6..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16, w[1]), (VIEWPORTS, 4, 1));
        // SAFETY: what was written just now.
        assert_eq!(unsafe { *at::<[f32; 6]>(&w[1..], 1, 1) }, viewport);
        let w = &w[5..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16), (COMPUTE_CONSTANTS, 4));
        // SAFETY: as above.
        assert_eq!(unsafe { *at::<[u32; 3]>(&w[1..], 2, 3) }, [7, 8, 9]);
        assert!(at::<u32>(&w[1..], 2, 0).is_null());
    }

    /// Work of ours written down in a stream is taken out of it once: run
    /// on the list the stream is translated on, or dropped unrun when the
    /// recording was let go of (or there is no host list).
    #[test]
    fn external_work_is_taken_out_once() {
        use std::sync::atomic::AtomicUsize;
        struct Counted(Arc<AtomicUsize>);
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_add(1, Relaxed);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        let ran = Arc::new(AtomicUsize::new(0));
        let make = || -> super::super::External {
            let guard = Counted(dropped.clone());
            let ran = ran.clone();
            Box::new(move |_| {
                let _kept = &guard;
                ran.fetch_add(1, Relaxed);
                true
            })
        };
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        f.put(Plain::TOPOLOGY as u64, &[4]);
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        let s = std::mem::take(&mut f.words);
        let (calls, closed) = translate(std::ptr::null(), &s, || true);
        assert_eq!((calls, closed), (3, false));
        assert_eq!((ran.load(Relaxed), dropped.load(Relaxed)), (0, 2));
        // Not let go of, but without a host list behind it: dropped unrun.
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        let s = std::mem::take(&mut f.words);
        assert_eq!(translate(std::ptr::null(), &s, || false), (1, false));
        assert_eq!((ran.load(Relaxed), dropped.load(Relaxed)), (0, 3));
        f.recording = None;
    }

    fn counted_work(dropped: &Arc<std::sync::atomic::AtomicUsize>) -> super::super::External {
        struct Guard(Arc<std::sync::atomic::AtomicUsize>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.fetch_add(1, Relaxed);
            }
        }
        let guard = Guard(dropped.clone());
        Box::new(move |_| {
            let _kept = &guard;
            panic!("abandoned work must not run")
        })
    }

    #[test]
    fn recording_lifetime_reset_and_release_discard_unhanded_work() {
        let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut f = Front::default();
        f.begin(0, std::ptr::null());
        let previous = f.recording.clone().unwrap();
        f.put(EXTERNAL, &[Box::into_raw(Box::new(counted_work(&dropped))) as u64]);
        f.put(Plain::TOPOLOGY as u64, &[4]);
        f.begin(0, std::ptr::null());
        assert!(previous.abandoned.load(Acquire));
        assert_eq!(dropped.load(Relaxed), 1, "reset releases the unhanded owner");
        f.put(EXTERNAL, &[Box::into_raw(Box::new(counted_work(&dropped))) as u64]);
        drop(f);
        assert_eq!(dropped.load(Relaxed), 2, "release releases the new owner");
    }

    #[test]
    fn recording_lifetime_queued_owners_drop_but_translated_ones_do_not_repeat() {
        let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut f = Front::default();
        let recording = Arc::new(Recording::new(0));
        f.recording = Some(recording.clone());
        f.put(EXTERNAL, &[Box::into_raw(Box::new(counted_work(&dropped))) as u64]);
        let translated = std::mem::take(&mut f.words);
        assert_eq!(translate(std::ptr::null(), &translated, || true), (1, false));
        assert_eq!(dropped.load(Relaxed), 1);
        // A translated chunk still contains the old raw address, but no owner.
        held(&recording.inner).kept.push(translated);
        f.put(EXTERNAL, &[Box::into_raw(Box::new(counted_work(&dropped))) as u64]);
        f.put(Plain::TOPOLOGY as u64, &[4]);
        // Simulate the actual handover queue without scheduling a GPU worker.
        held(&recording.inner).chunks.push_back(std::mem::take(&mut f.words));
        f.put(EXTERNAL, &[Box::into_raw(Box::new(counted_work(&dropped))) as u64]);
        drop(f);
        assert_eq!(dropped.load(Relaxed), 2, "front releases only its unhanded owner");
        drop(recording);
        assert_eq!(dropped.load(Relaxed), 3, "queued owner released exactly once");
    }

    #[test]
    fn recording_lifetime_abandoned_upload_returns_its_cpu_blocks() {
        let mut f = Front::default();
        f.begin(0, std::ptr::null());
        let recording = f.recording.clone().unwrap();
        let mut upload = Upload::new(128).unwrap();
        let a = upload.start() as usize;
        assert!(crate::upload::block(a).is_some(), "run with VICTORY_UPLOAD_LOW=1");
        f.put(UPLOAD, &[Box::into_raw(Box::new(upload)) as u64]);
        held(&recording.inner).chunks.push_back(std::mem::take(&mut f.words));
        let mut upload = Upload::new(128).unwrap();
        let b = upload.start() as usize;
        assert_ne!(a, b);
        f.put(UPLOAD, &[Box::into_raw(Box::new(upload)) as u64]);
        drop(f);
        assert!(crate::upload::block(b).is_none(), "unhanded upload returned");
        assert!(crate::upload::block(a).is_some(), "queued upload remains owned");
        drop(recording);
        assert!(crate::upload::block(a).is_none(), "queued upload returned");
    }

    #[test]
    fn auto_recording25_abandoned_translated_back_releases_upload_and_wait() {
        let mut front_list = command_replay_list(&super::super::NEWER_THIN_FUNCTIONS);
        let this = std::ptr::addr_of_mut!(front_list).cast::<Object>().cast_const();
        let null = std::ptr::null();
        let allocator = std::ptr::NonNull::<Object>::dangling().as_ptr().cast_const();
        assert_eq!(list_reset(this, allocator, null), S_OK);
        let recording = front_list.thin.recording.clone().unwrap();
        let upload = allocate_upload(this, 128, 16) as usize;
        assert_ne!(upload, 0);
        assert!(crate::upload::block(upload).is_some(), "run with VICTORY_UPLOAD_LOW=1");
        let back = Box::into_raw(Box::new(command_replay_list(&super::super::NEWER_LIST_FUNCTIONS)));
        let back_this = back.cast::<Object>().cast_const();
        // As the actual translator does, consume the first handed-over
        // chunk and transfer the allocation into the private back list.
        let chunk = std::mem::take(&mut front_list.thin.words);
        assert_eq!(translate(back_this, &chunk, || false), (2, false));
        {
            let mut inner = held(&recording.inner);
            inner.back = back as usize;
            inner.kept.push(chunk);
        }
        // Exercise the legacy wait registration, independently of the
        // process-wide wait mode (cut lists instead own their waits).
        let wait = super::ValueWait { address: upload as u64, comparison: 3, reference: 1, wide: false };
        held(&super::VALUE_WAITS).push((back as usize, wait));
        assert_eq!(list_reset(this, allocator, null), S_OK);
        assert!(recording.abandoned.load(Acquire));
        assert!(crate::upload::block(upload).is_some(), "translator still owns recording");
        drop(recording);
        assert!(crate::upload::block(upload).is_none(), "translated upload released before an unrelated reset");
        assert!(!held(&super::VALUE_WAITS).iter().any(|&(list, _)| list == back as usize));
        assert!(!held(&BACKS).contains(&(back as usize)), "abandoned back is not pooled");
    }

    #[test]
    fn auto_recording25_unhanded_work_drops_before_recorded_resource_owners() {
        struct ObserveOwner {
            buffer: usize,
            observed: Arc<std::sync::atomic::AtomicU32>,
        }
        impl Drop for ObserveOwner {
            fn drop(&mut self) {
                let buffer = self.buffer as This;
                // The fixture retains the caller's reference throughout.
                self.observed.store(object::add_ref(buffer), Relaxed);
                release_object(buffer);
            }
        }
        let mut list = cpu_front_list();
        let this = std::ptr::addr_of_mut!(list).cast::<Object>().cast_const();
        list.thin.begin(0, std::ptr::null());
        let buffer = crate::resource::test_buffer(64);
        copy_resource(this, buffer, buffer);
        let observed = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let guard = ObserveOwner { buffer: buffer as usize, observed: observed.clone() };
        let work: super::super::External = Box::new(move |_| {
            let _kept = &guard;
            panic!("discarded work must not execute");
        });
        list.thin.put(EXTERNAL, &[Box::into_raw(Box::new(work)) as u64]);
        list.thin.begin(0, std::ptr::null());
        assert_eq!(observed.load(Relaxed), 3, "caller, recording, and probe references at work drop");
        assert_eq!(object::add_ref(buffer), 2, "only the caller remains after reset");
        assert_eq!(release_object(buffer), 1);
        assert_eq!(release_object(buffer), 0);
    }

    /// A view's record is the one at the call, also if its slot is written
    /// again right after.
    #[test]
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [0x5256_5476u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let kept = record(slot.as_ptr() as u64);
        slot[1] = 99;
        assert_eq!(kept[1], 2);
        assert_eq!(record(0), [0; RECORD]);
    }

    #[test]
    fn target_replay_actual_thin_stream_survives_recycling() {
        use crate::descriptor::{create_dsv, create_rtv};
        use crate::draw::TargetBindings;
        let mut list = List {
            object: Object::new(&super::super::THIN_FUNCTIONS),
            kind: 0,
            put: [0; 5],
            reserved: [0; 64],
            inline_flags: [0; 4],
            graphics_root_headers: [0; 128],
            compute_root_headers: [0; 128],
            pipeline_shadow: [0; 8],
            newer: [0; 256],
            uploads: Default::default(),
            allocator_recording: Default::default(),
            allocator_transfer: Default::default(),
            detached_replay: None,
            host: None,
            state: Default::default(),
            earlier: Vec::new(),
            gate: Vec::new(),
            retained: None,
            degraded_cut: false,
            thin: Front::default(),
        };
        list.thin.begin(0, std::ptr::null());
        let this = std::ptr::addr_of_mut!(list).cast::<Object>().cast_const();
        let mut slots = [[0u64; 16]; 3];
        let a = slots[0].as_mut_ptr() as u64;
        let b = slots[1].as_mut_ptr() as u64;
        let d = slots[2].as_mut_ptr() as u64;
        let null = std::ptr::null();
        let desc = [28, 4, 0, 0, 0, 0];
        let depth_desc = [40, 3, 0, 0, 0, 0];
        create_rtv(null, 0x1000usize as _, &desc, a);
        create_rtv(null, null, &desc, b);
        create_dsv(null, 0x2000usize as _, &depth_desc, d);
        let keys = |s: &TargetBindings| {
            (s.records().map(|(_, r)| r.map(|r| r.key())).collect::<Vec<_>>(),
             s.depth_record().map(|r| r.key()))
        };
        let mut direct = TargetBindings::default();
        direct.remember(&[a, b], d);
        let expected = keys(&direct);
        // Actual thin list method with a contiguous descriptor range.
        targets(this, 2, &a, 1, &d);
        create_rtv(null, 0x3000usize as _, &desc, a);
        create_dsv(null, 0x4000usize as _, &depth_desc, d);
        let mut stream = std::mem::take(&mut list.thin.words);
        assert_eq!(stream[0] & 0xffff, RESET);
        assert_eq!(stream[2] & 0xffff, TARGETS);
        let (handles, n, depth) = target_args(&stream[3..]);
        let mut recorded = TargetBindings::default();
        recorded.remember(&handles[..n], depth);
        assert_eq!(keys(&recorded), expected, "the stream copied the original views");
        stream.fill(0);
        assert_eq!(keys(&recorded), expected, "state replay must survive stream reuse");
        assert_eq!(keys(&direct), expected, "direct and recorded snapshots agree");
    }

    #[test]
    fn thin_target_ownership_bind_and_clear_survive_slot_rewrite_and_reset() {
        use crate::descriptor::{create_dsv, create_rtv};
        let mut list = cpu_front_list();
        let null = std::ptr::null();
        list.thin.begin(0, null);
        let this = (&mut list as *mut List).cast::<Object>().cast_const();
        let a = crate::resource::test_buffer(64);
        let b = crate::resource::test_buffer(64);
        let c = crate::resource::test_buffer(64);
        let replacement = crate::resource::test_buffer(64);
        let mut slots = [[0u64; 16]; 3];
        let h = slots[0].as_mut_ptr() as u64;
        let d = slots[1].as_mut_ptr() as u64;
        let only_clear = slots[2].as_mut_ptr() as u64;
        create_rtv(null, a, null.cast(), h);
        create_dsv(null, b, null.cast(), d);
        create_rtv(null, c, null.cast(), only_clear);
        targets(this, 1, &h, 0, &d);
        clear_rtv(this, h, &[0.0; 4], 0, null.cast());
        clear_dsv(this, d, 1, 1.0, 0, 0, null.cast());
        clear_rtv(this, only_clear, &[0.0; 4], 0, null.cast());
        // The explicit resource path shares the same deduplication set.
        copy_resource(this, c, a);
        create_rtv(null, replacement, null.cast(), h);
        create_dsv(null, replacement, null.cast(), d);
        create_rtv(null, replacement, null.cast(), only_clear);
        let release = |r| crate::object::slot::<extern "system" fn(This) -> u32>(r, 0x10)(r);
        assert_eq!(object::add_ref(b), 3, "depth bind/clear owns exactly one reference");
        assert_eq!(release(b), 2);
        assert_eq!(object::add_ref(a), 3);
        assert_eq!(release(a), 2);
        assert_eq!(object::add_ref(c), 3);
        assert_eq!(release(c), 2);
        assert_eq!(release(replacement), 0, "rewritten descriptor is not owned");
        let recording = list.thin.recording.clone().unwrap();
        list.thin.submitted = true;
        let first = submission_resources(&[recording.clone()]);
        let last = first.clone();
        list.thin.begin(0, null);
        drop(recording);
        for r in [a, b, c] {
            assert_eq!(release(r), 1, "submission owns original view");
        }
        drop(first);
        for r in [a, b, c] {
            assert_eq!(object::add_ref(r), 2, "last part keeps original view");
        }
        drop(last);
        for r in [a, b, c] {
            assert_eq!(release(r), 0);
        }
    }

    #[test]
    fn thin_target_ownership_clear_only_and_abandonment() {
        use crate::descriptor::{create_dsv, create_rtv};
        let mut list = cpu_front_list();
        let null = std::ptr::null();
        list.thin.begin(0, null);
        let this = (&mut list as *mut List).cast::<Object>().cast_const();
        let a = crate::resource::test_buffer(64);
        let b = crate::resource::test_buffer(64);
        let mut slots = [[0u64; 16]; 2];
        let h = slots[0].as_mut_ptr() as u64;
        let d = slots[1].as_mut_ptr() as u64;
        create_rtv(null, a, null.cast(), h);
        create_dsv(null, b, null.cast(), d);
        clear_rtv(this, h, &[0.0; 4], 0, null.cast());
        clear_dsv(this, d, 1, 1.0, 0, 0, null.cast());
        let release = |r| crate::object::slot::<extern "system" fn(This) -> u32>(r, 0x10)(r);
        assert_eq!(object::add_ref(a), 3, "clear alone retains color");
        assert_eq!(release(a), 2);
        assert_eq!(object::add_ref(b), 3, "clear alone retains depth");
        assert_eq!(release(b), 2);
        list.thin.begin(0, null);
        assert_eq!(release(a), 0);
        assert_eq!(release(b), 0);
    }

    #[test]
    fn thin_target_ownership_rejects_wrong_tag_null_unknown_and_closed() {
        use crate::descriptor::{create_dsv, create_rtv};
        let mut list = cpu_front_list();
        let null = std::ptr::null();
        list.thin.begin(0, null);
        let this = (&mut list as *mut List).cast::<Object>().cast_const();
        let a = crate::resource::test_buffer(64);
        let b = crate::resource::test_buffer(64);
        let mut slots = [[0u64; 16]; 5];
        let h = slots[0].as_mut_ptr() as u64;
        let d = slots[1].as_mut_ptr() as u64;
        let unknown = slots[2].as_mut_ptr() as u64;
        let typed_null = slots[3].as_mut_ptr() as u64;
        let non_resource = slots[4].as_mut_ptr() as u64;
        create_rtv(null, a, null.cast(), h);
        create_dsv(null, b, null.cast(), d);
        create_rtv(null, 0x1000usize as This, null.cast(), unknown);
        create_rtv(null, null, null.cast(), typed_null);
        // A valid readable object with a different table is not a resource.
        create_rtv(null, this, null.cast(), non_resource);
        targets(this, 4, [d, unknown, typed_null, non_resource].as_ptr(), 0, &h);
        clear_rtv(this, d, &[0.0; 4], 0, null.cast());
        clear_dsv(this, h, 1, 1.0, 0, 0, null.cast());
        list.thin.closed = true;
        targets(this, 1, &h, 0, &d);
        clear_rtv(this, h, &[0.0; 4], 0, null.cast());
        clear_dsv(this, d, 1, 1.0, 0, 0, null.cast());
        assert_eq!(object::add_ref(this), 1, "foreign object was never retained");
        object::release(this);
        drop(list);
        let release = |r| crate::object::slot::<extern "system" fn(This) -> u32>(r, 0x10)(r);
        assert_eq!(release(a), 0);
        assert_eq!(release(b), 0);
    }

    fn cpu_front_list() -> List {
        List {
            object: Object::new(&super::super::THIN_FUNCTIONS),
            kind: 0,
            put: [0; 5],
            reserved: [0; 64],
            inline_flags: [0; 4],
            graphics_root_headers: [0; 128],
            compute_root_headers: [0; 128],
            pipeline_shadow: [0; 8],
            newer: [0; 256],
            uploads: Default::default(),
            allocator_recording: Default::default(),
            allocator_transfer: Default::default(),
            detached_replay: None,
            host: None,
            state: Default::default(),
            earlier: Vec::new(),
            gate: Vec::new(),
            retained: None,
            degraded_cut: false,
            thin: Front::default(),
        }
    }

    #[test]
    fn allocator34_thin_submit_and_cut_transfer_are_exact() {
        let owner = Arc::new(super::super::allocator_completion::Owner::default());
        let recording = owner.begin();
        let mut list = cpu_front_list();
        list.thin.begin(0, std::ptr::null());
        list.thin.retain_translation(recording.translating());
        *held(&list.allocator_recording) = Some(recording);
        let stream = list.thin.recording.clone().unwrap();
        // Keep this CPU fixture from scheduling a translator/host adapter.
        held(&stream.inner).scheduled = true;
        let this = (&mut list as *mut List).cast::<Object>().cast_const();
        let (queued, mut tickets) = submitted(&[this, this]);
        assert_eq!(queued.len(), 2);
        assert!(Arc::ptr_eq(&queued[0], &stream));
        assert!(Arc::ptr_eq(&queued[1], &stream));
        assert_eq!(tickets.len(), 2);
        assert!(tickets.iter().all(Option::is_some));
        assert!(!owner.reset());
        // The front is reusable, but its queued submissions own the old
        // allocator. Simulate the translator's CLOSE without a host GPU.
        list.thin.leave();
        drop(held(&stream.allocator_translation).take());
        drop(held(&list.allocator_recording).take());
        assert!(!owner.reset());

        let mut back = cpu_front_list();
        let back_this = (&mut back as *mut List).cast::<Object>().cast_const();
        super::super::transfer_allocator_ticket(back_this, tickets[0].take());
        let first = super::super::submission_ticket(&back).unwrap().unwrap();
        let second = super::super::submission_ticket(&back).unwrap().unwrap();
        super::super::clear_allocator_transfer(back_this);
        drop(tickets);
        first.started();
        first.sent_to_relay();
        // A later held cut still prevents Reset, even though the first
        // cut is on an independently landing queue.
        assert!(!owner.reset());
        first.completed();
        drop(first);
        assert!(!owner.reset());
        second.started();
        second.completed();
        drop(second);
        assert!(owner.reset());
    }

    #[test]
    fn thin_resource_ownership_copy_deduplicates_and_reset_releases() {
        let mut list = cpu_front_list();
        list.thin.begin(0, std::ptr::null());
        let this = (&mut list as *mut List).cast::<Object>().cast_const();
        let a = crate::resource::test_buffer(64);
        let b = crate::resource::test_buffer(64);
        copy_buffer_region(this, a, 0, b, 0, 16);
        copy_resource(this, b, a);
        copy_resource_x(this, a, a, 0);
        // Keep the caller's reference until the test knows retention worked.
        let count = object::add_ref(a);
        object::release(a);
        assert_eq!(count, 3, "exactly one recording reference per resource");
        assert_eq!(object::add_ref(b), 3);
        object::release(b);
        list.thin.begin(0, std::ptr::null());
        assert_eq!(object::add_ref(a), 2, "reset releases abandoned ownership");
        assert_eq!(object::add_ref(b), 2);
        object::release(a);
        object::release(b);
        let release = |r| crate::object::slot::<extern "system" fn(This) -> u32>(r, 0x10)(r);
        assert_eq!(release(a), 0);
        assert_eq!(release(b), 0);
    }

    #[test]
    fn thin_resource_ownership_query_translation_after_caller_release() {
        let mut list = cpu_front_list();
        list.thin.begin(0, std::ptr::null());
        let this = (&mut list as *mut List).cast::<Object>().cast_const();
        let buffer = crate::resource::test_buffer(64);
        let release = |r| crate::object::slot::<extern "system" fn(This) -> u32>(r, 0x10)(r);
        resolve_queries(this, std::ptr::null(), 1, 0, 1, buffer, 8);
        resolve_queries(this, std::ptr::null(), 0, 0, 1, buffer, 16);
        // On the old recorder this frees the buffer; fail before replay.
        assert_eq!(release(buffer), 1, "queued commands keep the actual buffer alive");
        let stream = std::mem::take(&mut list.thin.words);
        assert_eq!(translate(this, &stream[2..], || false), (2, false));
        let (data, len) = crate::resource::buffer_bytes(buffer).unwrap();
        assert_eq!(len, 64);
        // SAFETY: the recording still holds the buffer, offsets fit.
        assert_eq!(unsafe { data.add(8).cast::<u64>().read_unaligned() }, 1);
        assert_eq!(unsafe { data.add(16).cast::<u64>().read_unaligned() }, 1 << 20);
        // Dropping the front now releases the last reference.
    }

    #[test]
    fn thin_resource_ownership_submission_parts_outlive_front_and_recording() {
        let mut list = cpu_front_list();
        list.thin.begin(0, std::ptr::null());
        let this = (&mut list as *mut List).cast::<Object>().cast_const();
        let a = crate::resource::test_buffer(64);
        let b = crate::resource::test_buffer(64);
        let release = |r| crate::object::slot::<extern "system" fn(This) -> u32>(r, 0x10)(r);
        // Copy locations and legacy alias barriers must retain both resource
        // objects, not the temporary arrays containing the pointers.
        let dst = CopyLocation { resource: a, kind: 0, footprint: unsafe { std::mem::zeroed() } };
        let src = CopyLocation { resource: b, ..dst };
        copy_texture_region(this, &dst, 0, 0, 0, &src, std::ptr::null());
        let barriers = [Barrier { kind: 1, flags: 0, first: b, second: a as u64, last: 0 }];
        barrier(this, 1, barriers.as_ptr());
        let recording = list.thin.recording.clone().unwrap();
        // Simulate the queue's ownership handoff without creating a host
        // list or scheduling a translating thread.
        list.thin.submitted = true;
        let first = submission_resources(&[recording.clone()]);
        let last = first.clone();
        list.thin.begin(0, std::ptr::null());
        drop(recording);
        assert_eq!(release(a), 1);
        assert_eq!(release(b), 1);
        drop(first);
        assert_eq!(object::add_ref(a), 2, "last part retains both resources");
        assert_eq!(release(a), 1);
        assert_eq!(object::add_ref(b), 2);
        assert_eq!(release(b), 1);
        // Keep one caller ref so the final refcount can be checked safely.
        object::add_ref(a);
        object::add_ref(b);
        drop(last);
        assert_eq!(release(a), 0);
        assert_eq!(release(b), 0);
    }

    fn release_object(r: This) -> u32 {
        object::slot::<extern "system" fn(This) -> u32>(r, 0x10)(r)
    }

    #[test]
    fn enhanced_groups19_thin_snapshot_survives_rewrite_and_submission() {
        let mut list = cpu_front_list();
        list.thin.begin(0, std::ptr::null());
        let this = (&mut list as *mut List).cast::<Object>().cast_const();
        let buffer = crate::resource::test_buffer(64);
        let tag = 2u64 | 1 << 32;
        let mut record = [1u64, 2, buffer as u64, 0, u64::MAX];
        let mut header = [tag, record.as_ptr() as u64];
        record_groups(this, 1, header.as_ptr().cast(), true);
        let expected = [BARRIER_GROUPS_SNAPSHOT | 7 << 16, 1, tag, 1, 2, buffer as u64, 0, u64::MAX];
        record.fill(0);
        header.fill(0);
        assert_eq!(&list.thin.words[2..], &expected);
        let refs = object::add_ref(buffer);
        release_object(buffer);
        assert_eq!(refs, 3, "recorded groups must retain their resource");
        let stream = std::mem::take(&mut list.thin.words);
        assert_eq!(translate(this, &stream[2..], || false), (1, false));
        list.thin.submitted = true;
        let recording = list.thin.recording.clone().unwrap();
        let owners = submission_resources(&[recording.clone()]);
        list.thin.begin(0, std::ptr::null());
        drop(recording);
        assert_eq!(object::add_ref(buffer), 3);
        assert_eq!(release_object(buffer), 2);
        drop(owners);
        assert_eq!(release_object(buffer), 0);
    }

    #[test]
    fn enhanced_groups19_thin_invalid_or_disabled_groups_keep_old_command() {
        let mut list = cpu_front_list();
        let this = (&mut list as *mut List).cast::<Object>().cast_const();
        let buffer = crate::resource::test_buffer(64);
        let record = [1u64, 2, buffer as u64, 0, u64::MAX];
        let valid = [2u64 | 1 << 32, record.as_ptr() as u64];
        let invalid = [9u64 | 1 << 32, record.as_ptr() as u64];
        record_groups(this, 1, valid.as_ptr().cast(), true);
        assert!(list.thin.words.is_empty());
        list.thin.begin(0, std::ptr::null());
        record_groups(this, 1, valid.as_ptr().cast(), false);
        record_groups(this, 1, invalid.as_ptr().cast(), true);
        record_groups(this, 1, std::ptr::null(), true);
        assert_eq!(&list.thin.words[2..], &[BARRIER_GROUPS | 1 << 16, 1, BARRIER_GROUPS | 1 << 16, 1, BARRIER_GROUPS | 1 << 16, 1]);
        assert_eq!(object::add_ref(buffer), 2);
        assert_eq!(release_object(buffer), 1);
        assert_eq!(release_object(buffer), 0);
    }

    #[test]
    fn thin_object_ownership_pipeline_reset_and_set_survive_caller_release() {
        let mut list = cpu_front_list();
        let this = (&mut list as *mut List).cast::<Object>().cast_const();
        let a = crate::pipeline::test_empty_pipeline();
        let b = crate::pipeline::test_empty_pipeline();
        let allocator = std::ptr::NonNull::<Object>::dangling().as_ptr().cast_const();
        assert_eq!(list_reset(this, allocator, a), S_OK);
        set_pipeline(this, b);
        set_pipeline(this, a);
        assert_eq!(release_object(a), 1, "reset and repeated set deduplicate");
        assert_eq!(release_object(b), 1, "replaced pipeline is still queued");
        let stream = std::mem::take(&mut list.thin.words);
        assert_eq!(translate(this, &stream, || false), (3, false));
        object::add_ref(a);
        object::add_ref(b);
        list.thin.begin(0, std::ptr::null());
        assert_eq!(release_object(a), 0);
        assert_eq!(release_object(b), 0);
    }

    #[test]
    fn thin_object_ownership_heap_array_copy_and_submission_parts() {
        let mut list = cpu_front_list();
        list.thin.begin(0, std::ptr::null());
        let this = (&mut list as *mut List).cast::<Object>().cast_const();
        let heap = crate::descriptor::test_recording_heap();
        let mut array = [heap, std::ptr::null(), heap];
        heaps(this, array.len() as u32, array.as_ptr());
        array.fill(std::ptr::null());
        heaps(this, array.len() as u32, array.as_ptr());
        assert_eq!(release_object(heap), 1, "binding retains one heap reference");
        let stream = &list.thin.words[2..];
        assert_eq!(stream[0] & 0xffff, HEAPS);
        assert_eq!(stream[2..5], [heap as u64, 0, heap as u64]);
        let recording = list.thin.recording.clone().unwrap();
        list.thin.submitted = true;
        let first = submission_resources(&[recording.clone()]);
        let last = first.clone();
        list.thin.begin(0, std::ptr::null());
        drop(recording);
        drop(first);
        assert_eq!(object::add_ref(heap), 2);
        drop(last);
        assert_eq!(release_object(heap), 0);
    }

    #[test]
    fn thin_object_ownership_signature_kept_and_closed_calls_ignored() {
        let mut list = cpu_front_list();
        let this = (&mut list as *mut List).cast::<Object>().cast_const();
        let signature = crate::signature::test_recording_signature();
        let unused = crate::signature::test_recording_signature();
        // An unbegun front does not keep anything.
        execute_indirect(this, unused, 1, std::ptr::null(), 0, std::ptr::null(), 0);
        assert_eq!(object::add_ref(unused), 2);
        assert_eq!(release_object(unused), 1);
        list.thin.begin(0, std::ptr::null());
        execute_indirect(this, signature, 1, std::ptr::null(), 0, std::ptr::null(), 0);
        execute_indirect(this, signature, 1, std::ptr::null(), 0, std::ptr::null(), 0);
        assert_eq!(release_object(signature), 1, "signature stays readable until translation");
        let stream = std::mem::take(&mut list.thin.words);
        assert_eq!(translate(this, &stream[2..], || false), (2, false));
        assert_eq!(crate::signature::layout(signature), Some((12, &[[2, 0, 0, 0]][..])));
        list.thin.closed = true;
        execute_indirect(this, unused, 1, std::ptr::null(), 0, std::ptr::null(), 0);
        assert_eq!(release_object(unused), 0);
        object::add_ref(signature);
        list.thin.begin(0, std::ptr::null());
        assert_eq!(release_object(signature), 0);
    }

    #[test]
    fn thin_address22_recorded_bindings_keep_exact_objects_through_submission() {
        let mut list = cpu_front_list();
        let this = (&mut list as *mut List).cast::<Object>().cast_const();
        let null = std::ptr::null();
        let allocator = std::ptr::NonNull::<Object>::dangling().as_ptr().cast_const();
        let reset = object::slot::<extern "system" fn(This, This, This) -> HRESULT>(this, 10 * 8);
        let index = object::slot::<extern "system" fn(This, *const IndexView)>(this, 47 * 8);
        let vertex = object::slot::<extern "system" fn(This, u32, u32, *const VertexView)>(this, 48 * 8);
        let compute = object::slot::<extern "system" fn(This, u32, u64)>(this, 41 * 8);
        let graphics = object::slot::<extern "system" fn(This, u32, u64)>(this, 44 * 8);
        let a = crate::resource::test_buffer(256);
        let b = crate::resource::test_buffer(256);
        let c = crate::resource::test_buffer(256);
        let at = crate::resource::buffer_bytes(a).unwrap().0 as u64;
        let bt = crate::resource::buffer_bytes(b).unwrap().0 as u64;
        let ct = crate::resource::buffer_bytes(c).unwrap().0 as u64;
        assert_eq!(reset(this, allocator, null), S_OK);
        let i = IndexView { address: at + 16, size: 32, format: 0x39 };
        let mut v = [
            VertexView { address: at + 32, size: 64, stride: 16 },
            VertexView { address: bt + 8, size: 32, stride: 8 },
            VertexView { address: 1, size: 16, stride: 4 },
        ];
        index(this, &i);
        vertex(this, 2, 3, v.as_ptr());
        v.fill(VertexView::default());
        compute(this, 3, bt + 255); // unsized root: interior last byte
        graphics(this, 4, at + 8);
        graphics(this, 4, ct + 8); // rebind retains the earlier object too
        let expected = [
            RESET | 1 << 16, 0,
            INDEX_BUFFER_OWNED | 5 << 16, 1, at + 16, 32 | 0x39 << 32, at, a as u64,
            VERTEX_BUFFERS_OWNED | 14 << 16, 2 | 3 << 32, 1,
            at + 32, 64 | 16 << 32, bt + 8, 32 | 8 << 32, 1, 16 | 4 << 32,
            at, a as u64, bt, b as u64, 0, 0,
            COMPUTE_VIEW_OWNED | 4 << 16, 3, bt + 255, bt, b as u64,
            GRAPHICS_VIEW_OWNED | 4 << 16, 4, at + 8, at, a as u64,
            GRAPHICS_VIEW_OWNED | 4 << 16, 4, ct + 8, ct, c as u64,
        ];
        assert_eq!(list.thin.words, expected);
        // An overlap appearing after the first bind cannot retroactively
        // change its key. A new ambiguous bind keeps the old raw path.
        crate::shadow::register(1, at + 8, 64);
        index(this, &i);
        graphics(this, 4, at + 8);
        crate::shadow::unregister(1, at + 8);
        assert_eq!(&list.thin.words[..expected.len()], &expected);
        assert_eq!(&list.thin.words[expected.len()..], &[
            INDEX_BUFFER | 3 << 16, 1, at + 16, 32 | 0x39 << 32,
            Plain::GRAPHICS_VIEW as u64 | 2 << 16, 4, at + 8,
        ]);
        // Explicit-object operations share the same reference set.
        copy_resource(this, a, b);
        for r in [a, b, c] { assert_eq!(release_object(r), 1); }
        let old = list.thin.recording.clone().unwrap();
        assert_eq!(held(&old.resources.0).len(), 3);
        // Prevent the CPU fixture from starting a translator. Submission
        // still closes the actual front, hands off its stream and owners.
        held(&old.inner).scheduled = true;
        let (queued, _tickets) = submitted(&[this]);
        assert!(Arc::ptr_eq(&queued[0], &old));
        assert_eq!(held(&old.inner).chunks.front().unwrap().last(), Some(&CLOSE));
        let first = submission_resources(&queued);
        let last = first.clone();
        assert_eq!(reset(this, allocator, null), S_OK);
        assert!(!old.abandoned.load(Acquire));
        drop(queued);
        drop(old);
        drop(first);
        for r in [a, b, c] { assert_eq!(object::add_ref(r), 2); }
        drop(last);
        for r in [a, b, c] { assert_eq!(release_object(r), 0); }
        for address in [at, bt, ct] { assert!(crate::shadow::pin_buffer(address, None).is_none()); }
    }

    #[test]
    fn thin_address22_rejects_unknown_alias_and_out_of_bounds_bindings() {
        let mut list = cpu_front_list();
        let this = (&mut list as *mut List).cast::<Object>().cast_const();
        let a = crate::resource::test_buffer(256);
        let at = crate::resource::buffer_bytes(a).unwrap().0 as u64;
        let valid = IndexView { address: at + 16, size: 16, format: 0x39 };
        index_buffer(this, &valid); // before reset
        list.thin.begin(0, std::ptr::null());
        for (address, size) in [(0, 1), (at, 0), (at + 255, 2), (u64::MAX, 2), (at + 256, 1)] {
            let v = IndexView { address, size, ..valid };
            index_buffer(this, &v);
            assert_eq!(list.thin.words[list.thin.words.len() - 4] & 0xffff, INDEX_BUFFER);
        }
        compute_view(this, 0, at + 256);
        compute_view(this, 0, u64::MAX);
        assert!(held(&list.thin.recording.as_ref().unwrap().resources.0).is_empty());
        // A non-resource upload-arena key is not a pointer. Partial alias
        // outside a sized view still makes the unsized root ambiguous.
        crate::shadow::register(1, at + 128, 64);
        graphics_view(this, 0, at + 16);
        assert_eq!(list.thin.words[list.thin.words.len() - 3] & 0xffff, Plain::GRAPHICS_VIEW as u64);
        index_buffer(this, &IndexView { address: at + 96, size: 64, ..valid });
        assert!(held(&list.thin.recording.as_ref().unwrap().resources.0).is_empty());
        index_buffer(this, &valid);
        assert_eq!(list.thin.words[list.thin.words.len() - 6] & 0xffff, INDEX_BUFFER_OWNED);
        crate::shadow::unregister(1, at + 128);
        assert_eq!(object::add_ref(a), 3);
        assert_eq!(release_object(a), 2);
        list.thin.begin(0, std::ptr::null());
        assert_eq!(object::add_ref(a), 2, "abandoned recording released its pin");
        assert_eq!(release_object(a), 1);
        list.thin.closed = true;
        index_buffer(this, &valid);
        graphics_view(this, 0, at);
        vertex_buffers(this, 0, 1, &VertexView { address: at, size: 32, stride: 8 });
        assert_eq!(release_object(a), 0, "closed calls acquired nothing");
        // A raw registry key, even when it fully contains the ask, is
        // never treated as a resource object.
        crate::shadow::register(1, 0x1000, 256);
        assert!(crate::shadow::pin_buffer(0x1001, Some(1)).is_none());
        assert!(crate::shadow::pin_buffer(0x1001, None).is_none());
        crate::shadow::unregister(1, 0x1000);
    }
}
