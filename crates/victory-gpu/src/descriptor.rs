//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
/// The descriptor notification map: the public side is [`notify::enable`], [`notify::written_at`] and
/// [`split_main_heap`], which the title-specific hooks (`victory-rhi`) call; the layer reads the map itself.
pub mod notify;

thread_local! {
    /// Set while this thread runs the pass over textures picked by index
    /// (`crate::draw::State::heap_textures`): its waits for the locks below
    /// are counted apart from other threads' ([`LOCK_WAITS`]).
    pub(crate) static IN_TEXTURE_PASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Nanoseconds threads waited for a lock another thread held, since the
/// last 5-second line: the queue of textures picked by index's
/// (`host::TextureQueue`) by the texture pass's thread and by the others
/// (the threads that note slot writes in it), then the table of views'
/// ([`VIEWS`]) likewise. Only waits are counted: a lock taken at once costs
/// nothing here (`try_lock` first).
pub(crate) static LOCK_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A wait for lock `which` (0: the texture queue's, 1: the views table's)
/// that began at `started` is over: counted in [`LOCK_WAITS`].
pub(crate) fn waited(which: usize, started: std::time::Instant) -> u64 {
    let other = usize::from(!IN_TEXTURE_PASS.get());
    let ns = started.elapsed().as_nanos() as u64;
    LOCK_WAITS[2 * which + other].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    ns
}

/// The places that take the lock of the queue of textures picked by index
/// (`host::TextureQueue`), counted apart in [`QUEUE_LOCK`].
pub(crate) mod queue_site {
    /// The pass asks what is known of a slot, or tells what came of it.
    pub(crate) const TELL: usize = 0;
    /// The pass takes the slots due and the queue's counts.
    pub(crate) const DUE: usize = 1;
    /// Slots made due by memory mapped, unmapped or written, by room on
    /// the card again, by levels waiting for it.
    pub(crate) const MADE_DUE: usize = 2;
    /// A slot's record made, copied in or made by a draw or the pass: the
    /// slot queued, kept, or taken out.
    pub(crate) const WRITE: usize = 3;
    /// A draw read the slot through a table: taken out.
    pub(crate) const TABLE: usize = 4;
    /// Slots made stale by a newer view of other memory: taken out.
    pub(crate) const STALE: usize = 5;
    /// Anything else (counts for the lines, the bakes' news).
    pub(crate) const OTHER: usize = 6;
    pub(crate) const COUNT: usize = 7;
}

/// Since the last 5-second line, by [`queue_site`]: the times the texture
/// queue's lock was taken; the nanoseconds threads waited for it; the
/// nanoseconds it was held by the places that hold it for many slots at a
/// time (the slots due, slots made due, stale views); and the times it was
/// not taken because what was asked would have changed nothing
/// (`host::QueueMarks`).
pub(crate) static QUEUE_LOCK: [[std::sync::atomic::AtomicU64; queue_site::COUNT]; 4] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; queue_site::COUNT] }; 4];

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: std::sync::OnceLock<crate::watch::Tracked>,
    /// Layer 1 (`VICTORY_LAYER_DESCRIPTORS`): the records the title's writers told us they wrote.
    #[cfg(windows)]
    notes: Option<&'static notify::Notes>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

#[cfg(all(test, windows))]
pub(crate) fn test_visible_heap() -> This {
    #[repr(C)]
    struct Extended(HeapDesc, Placement);
    let desc = Extended(HeapDesc { kind: VIEWS_KIND, count: 4, flags: SHADER_VISIBLE, nodes: 0 }, Placement { address: 0, size: 0 });
    let mut out = std::ptr::null();
    assert_eq!(create_heap(std::ptr::null(), &desc.0, &HEAP_IIDS[0], &mut out), crate::object::S_OK);
    out
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
#[cfg(windows)]
///
/// Held shared while a heap found here is used (by every thread that writes
/// descriptors, and by [`sync_heaps`]), alone only where heaps come and go.
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// Copy the title's documented raw descriptor branch, not the device-copy
/// path: the existing heap sync consumes the same writer notification.
/// Only whole records in a live, notification-covered placed view heap
/// are eligible. The original caller still owns the record contents.
///
/// # Safety
/// The caller must own the original writer's live-pointer and concurrent
/// descriptor-access contract. `after` may only perform the original
/// type-zero flush (or nothing), never acquire the heap/mapping locks.
#[cfg(windows)]
pub unsafe fn copy_inline_record(dst: usize, src: usize, site: usize, after: impl FnOnce()) -> bool {
    // Do not wait behind a mapping change or take the heap lock in the
    // opposite order from a remapper. Unsupported/contended paths fall back.
    let Some(_mapping) = crate::watch::title_memory_reading_now() else { return false };
    let Ok(heaps) = SHADER_HEAPS.try_read() else { return false };
    if !notify::on() || dst == 0 || src == 0 {
        return false;
    }
    let record = |at: usize| {
        let end = at.checked_add(32)? as u64;
        let at = at as u64;
        let mut candidates = heaps.iter().filter(|&&(start, stop, _)| start < end && at < stop);
        let &(start, stop, ptr) = candidates.next()?;
        if candidates.next().is_some() || at < start || end > stop || at % 16 != 0 || (at - start) % 32 != 0 {
            return None;
        }
        // SAFETY: the registry's read guard keeps the heap alive.
        let heap = unsafe { &*(ptr as *const Heap) };
        if heap.desc.kind != VIEWS_KIND || heap.memory.is_some() {
            return None;
        }
        let notes = heap.notes?;
        let index = ((at - start) / 32) as usize;
        (index < notes.hook.limit()).then_some((ptr, notes, index))
    };
    let Some((dst_heap, notes, dst_index)) = record(dst) else { return false };
    let Some((src_heap, _, src_index)) = record(src) else { return false };
    // One heap's handoff lock pins its notification prefix. Cross-heap
    // and ring copies stay with the original rather than guessing lock
    // order or a second heap's lifetime/notification contract.
    if src_heap != dst_heap {
        return false;
    }
    let Ok(_handoff) = notes.handoff.try_lock() else { return false };
    if dst_index >= notes.hook.limit() || src_index >= notes.hook.limit() {
        return false;
    }
    let writable = |at: usize| {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery};
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
            && (info.BaseAddress as usize).checked_add(info.RegionSize).is_some_and(|end| at + 32 <= end)
    };
    if !writable(src) || !writable(dst) {
        return false;
    }
    // SAFETY: live whole records, the caller's original ownership contract,
    // and the remapping/heap guards above. Snapshot all bytes before storing.
    unsafe {
        let bytes = (src as *const [u8; 32]).read_unaligned();
        (dst as *mut [u8; 32]).write_unaligned(bytes);
    }
    after();
    notify::written_at(site, dst, 32);
    true
}

/// The supported scratch SRV create-and-copy transaction on our synthetic
/// device. Both slots must belong to the same live, notification-covered
/// placed view heap. Pin the mapping and heap while building and publishing
/// the exact descriptor bytes; never re-enter a device method under those
/// locks. No original/device fallback is permitted after the first store.
///
/// # Safety
/// The original writer owns the two descriptor slots for this call.
/// The caller supplies the checked placed-buffer descriptions.
#[cfg(windows)]
pub unsafe fn scratch_placed_copy(
    device: usize,
    resource: [u32; 14],
    desc: [u32; 16],
    scratch: usize,
    destination: usize,
) -> bool {
    if device != crate::device::device() as usize || !notify::on()
        || resource[0] != 1 || desc[1] != 1
        || scratch == 0 || destination == 0
    {
        return false;
    }
    // Only the actual synthetic device methods, not census or foreign
    // wrappers. Preserve those methods by using the original on refusal.
    let this = crate::device::device();
    if unsafe { object::method::<usize>(this, 0x230) } != create_placed_srv as *const () as usize
        || unsafe { object::method::<usize>(this, 0xC0) } != copy_simple as *const () as usize
    {
        return false;
    }
    let Some(mapping) = crate::watch::title_memory_reading_now() else { return false };
    let Ok(heaps) = SHADER_HEAPS.try_read() else { return false };
    let record = |at: usize| {
        let end = at.checked_add(32)? as u64;
        let address = at as u64;
        let mut matching = heaps.iter().filter(|&&(start, stop, _)| start < end && address < stop);
        let &(start, stop, ptr) = matching.next()?;
        if matching.next().is_some() || address < start || end > stop
            || at % 32 != 0 || (address - start) % 32 != 0
        {
            return None;
        }
        let heap = unsafe { &*(ptr as *const Heap) };
        if heap.desc.kind != VIEWS_KIND || heap.memory.is_some() {
            return None;
        }
        let notes = heap.notes?;
        let index = ((address - start) / 32) as usize;
        (index < notes.hook.limit()).then_some((ptr, notes, index))
    };
    let Some((src_heap, notes, src_index)) = record(scratch) else { return false };
    let Some((dst_heap, _, dst_index)) = record(destination) else { return false };
    if src_heap != dst_heap { return false; }
    let Ok(_handoff) = notes.handoff.try_lock() else { return false };
    if src_index >= notes.hook.limit() || dst_index >= notes.hook.limit() {
        return false;
    }
    let writable = |at: usize| {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery};
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
            && (info.BaseAddress as usize).checked_add(info.RegionSize).is_some_and(|end| at + 32 <= end)
    };
    if !writable(scratch) || !writable(destination) {
        return false;
    }

    // The ordinary synthetic create writes only the first three words;
    // CopyDescriptorsSimple copies all 32 bytes, including the old tail.
    // Snapshot the entire resulting record before either destination
    // store, so even a reused scratch slot cannot substitute another view.
    let [i, generation] = words_for(View::Placed(false, resource, desc));
    let words = [VIEW_TAG, i, generation];
    let mut bytes = unsafe { (scratch as *const [u8; 32]).read_unaligned() };
    for (n, word) in words.into_iter().enumerate() {
        bytes[n * 4..n * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    crate::calllog::note2(crate::calllog::PLACED_SRV, [0; 3], scratch as u64,
        resource.as_ptr().cast(), 56, desc.as_ptr().cast(), 64);
    unsafe {
        (scratch as *mut [u32; 3]).write_unaligned(words);
    }
    crate::calllog::note(crate::calllog::COPY_SIMPLE,
        [1, destination as u64, scratch as u64, 0], 0, std::ptr::null(), 0);
    unsafe { (destination as *mut [u8; 32]).write_unaligned(bytes) };
    notify::written_at(6, scratch, 32);
    notify::written_at(6, destination, 32);
    // Like sync_heaps, keep the heap and handoff alive while mirroring.
    // No mapping guard crosses the host mirror's potential allocation
    // path, and the exact words, not a potentially remapped address, are
    // supplied to that mirror.
    drop(mapping);
    let heap = unsafe { &*(src_heap as *const Heap) };
    for (index, handle) in [(src_index, scratch), (dst_index, destination)] {
        let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
        match heap.host.get() {
            None => pending.push(index as u32),
            Some(host) => {
                drop(pending);
                if let Some(host) = host {
                    let _ = host.mirror_snapshot(index as u32, handle as u64, words);
                }
            }
        }
    }
    true
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap. Keeps `SHADER_HEAPS` locked for the duration
/// so `Heap::drop` cannot free the heap concurrently.
#[cfg(windows)]
fn mirror(handle: u64) {
    mirror_written(handle, None);
}

#[cfg(windows)]
fn mirror_written(handle: u64, snapshot: Option<[u32; 3]>) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let Some(&(_, _, at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps stay alive until `Heap::drop`, which takes
    // the `SHADER_HEAPS` lock we hold here.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    if notify::checking() {
        notify::device_wrote(handle as usize);
    }
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                if let Some(words) = snapshot {
                    host.mirror_snapshot(index, handle, words);
                } else {
                    host.mirror(index, handle, false);
                }
            }
        }
    }
}

/// Layer 1: the main heap of the title is made of the descriptor part (regions A and B, `ab_bytes` from its start) and
/// the constant ring after it. The descriptor part is told by the writers (with `1`: not write-watched); the ring part
/// carries constants as well as tables, and stays write-watched in both modes where possible. In replacement mode
/// the consumer scans the ring if watching fails. Called when the init of the title returns.
#[cfg(windows)]
pub fn split_main_heap(start: u64, ab_bytes: u64) {
    let _=split_main_heap_impl(start,ab_bytes,None);
}

/// The same descriptor handoff, but only for one exact A/B/C heap.
/// Refuse ambiguous heap identity or a changed extent before touching
/// the writer notification boundary.
#[cfg(windows)]
pub fn split_main_heap_exact(start:u64,ab_bytes:u64,ring_bytes:u64)->bool {
    let Some(end)=start.checked_add(ab_bytes).and_then(|at|at.checked_add(ring_bytes)) else {return false;};
    if ring_bytes==0 {return false;}
    split_main_heap_impl(start,ab_bytes,Some(end))
}

#[cfg(windows)]
fn split_main_heap_impl(start:u64,ab_bytes:u64,expected_end:Option<u64>)->bool {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if let Some(end)=expected_end {
        let mut matching=heaps.iter().filter(|&&(from,_,_)|from==start);
        if !matching.next().is_some_and(|&(_,to,_)|to==end) || matching.next().is_some() {
            return false;
        }
    }
    let mut matched=false;
    for &(from, end, at) in heaps.iter() {
        if from != start {
            continue;
        }
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(notes), Some(step)) = (heap.notes, increment(heap.desc.kind)) else {
            continue;
        };
        // The documented base is the beginning of the main view heap. A
        // partial record or a different extent cannot define its ring.
        if heap.desc.kind != VIEWS_KIND || ab_bytes == 0 || ab_bytes >= end - from
            || !ab_bytes.is_multiple_of(u64::from(step))
        {
            continue;
        }
        let _handoff = notes.handoff.lock().unwrap_or_else(|e| e.into_inner());
        let records = (ab_bytes / u64::from(step)) as usize;
        if notes.hook.limit() != heap.desc.count as usize {
            if notes.hook.limit() != records {
                tracing::warn!("layer 1: ignoring a changed ring boundary after initialization");
            } else {
                matched=true;
            }
            continue;
        }
        let ab = ab_bytes;
        if notify::on() {
            let ring = (from + ab, end);
            if let Some(t) = crate::watch::track(ring.0 as usize, (ring.1 - ring.0) as usize, true) {
                let _ = heap.written.set(t);
            } else {
                tracing::warn!("layer 1: ring write watch unavailable; scanning the ring each sync");
            }
            notify::UNWATCHED_PAGES.fetch_add(ab / 4096, std::sync::atomic::Ordering::Relaxed);
        }
        // In replacement mode the consumer now has either a watch or a
        // full-scan path for the entire tail.
        notes.split(records);
        matched=true;
        eprintln!("VIctory: layer 1: the main heap has {records} descriptor records ({ab:#x} bytes); the ring after it uses {}",
            if heap.written.get().is_some() { "write watch" } else if notify::on() { "full scans" } else { "no available write watch" });
    }
    matched
}

/// Whether [`sync_heaps`] is done (`VICTORY_HEAP_SYNC=0`: not).
#[cfg(windows)]
fn sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0"))
}

/// Whether a submission's [`sync_heaps`] is done by a thread of its own
/// beside the rest of the preparing (`VICTORY_HEAP_SYNC_ASIDE=0`: in front of
/// it, as before).
///
/// It took 13 ms a frame of the submitting thread (session play-1125-0203:
/// 230 changed heap pages and 470,000 slots in 30 submissions). What it makes
/// are the host heap's descriptors, which the card reads: it has to be done
/// before the lists go to the queue, and nothing of the preparing looks at
/// them (what a draw reads through a table it made itself, when recorded).
#[cfg(windows)]
fn sync_aside() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| sync_on() && std::env::var_os("VICTORY_HEAP_SYNC_ASIDE").is_none_or(|v| v != "0"))
}

/// How long that thread waits for a submission before it makes a round of its
/// own (`VICTORY_HEAP_SYNC_EARLY=<ms>`, 4 if not given; `0`: none). The title
/// copies its records while it records, and the first submission of a frame
/// found all of them: 8 ms waited for (run cpu-2). A round made meanwhile
/// leaves it those written since.
#[cfg(windows)]
fn sync_early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("VICTORY_HEAP_SYNC_EARLY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4u64);
        (ms > 0).then(|| std::time::Duration::from_millis(ms))
    })
}

/// The thread's work: rounds asked for, rounds done.
#[cfg(windows)]
static SYNC_ROUNDS: (std::sync::Mutex<(u64, u64)>, std::sync::Condvar) = (std::sync::Mutex::new((0, 0)), std::sync::Condvar::new());

/// [`sync_heaps`], begun; done when it is dropped (with [`sync_aside`]), or
/// when this returns.
#[cfg(windows)]
pub(crate) struct SyncedHeaps(Option<u64>);

#[cfg(windows)]
pub(crate) fn begin_sync_heaps() -> SyncedHeaps {
    if !sync_aside() {
        sync_heaps();
        return SyncedHeaps(None);
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("victory-heap-sync".into()).spawn(|| {
            crate::cores::keep_on_fast_cores("victory-heap-sync");
            let rounds = || SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
            /// A round is over, however it ends.
            struct Over;
            impl Drop for Over {
                fn drop(&mut self) {
                    SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner()).1 += 1;
                    SYNC_ROUNDS.1.notify_all();
                }
            }
            // Between the rounds asked for, while submissions come.
            let mut last = std::time::Instant::now();
            loop {
                let mut r = rounds();
                let mut asked = r.0 != r.1;
                while !asked {
                    let Some(every) = sync_early().filter(|_| last.elapsed().as_millis() < 500) else {
                        r = SYNC_ROUNDS.1.wait(r).unwrap_or_else(|e| e.into_inner());
                        asked = r.0 != r.1;
                        continue;
                    };
                    let (back, over) = SYNC_ROUNDS.1.wait_timeout(r, every).unwrap_or_else(|e| e.into_inner());
                    r = back;
                    asked = r.0 != r.1;
                    if over.timed_out() {
                        break;
                    }
                }
                drop(r);
                let _over = asked.then(|| {
                    last = std::time::Instant::now();
                    Over
                });
                let _round =
                    crate::timeline::span(if asked { "the heaps' records, for a submission" } else { "the heaps' records, early" });
                let _ = std::panic::catch_unwind(sync_heaps);
            }
        });
        THREAD.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if !THREAD.load(std::sync::atomic::Ordering::Acquire) {
        sync_heaps();
        return SyncedHeaps(None);
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    rounds.0 += 1;
    let mine = rounds.0;
    drop(rounds);
    SYNC_ROUNDS.1.notify_all();
    SyncedHeaps(Some(mine))
}

/// [`begin_sync_heaps`] for a submission that needs round `mark` (one that
/// began after what it reads was written, `crate::heap_marks`): asked for if
/// it has not been. 0: as [`begin_sync_heaps`]. Ported from
/// Belobug/VIctory-Belobug-AMD 673be0e and a609a2f.
#[cfg(windows)]
pub(crate) fn begin_sync_heaps_after(mark: u64) -> SyncedHeaps {
    if mark == 0 || !sync_aside() {
        return begin_sync_heaps();
    }
    // (The thread is started by the first `begin_sync_heaps`.)
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        drop(rounds);
        return begin_sync_heaps();
    }
    let asked = rounds.0 < mark;
    rounds.0 = rounds.0.max(mark);
    drop(rounds);
    use crate::heap_marks::{EARLY_ROUNDS, LATE_ROUNDS, STATS};
    if asked {
        SYNC_ROUNDS.1.notify_all();
        STATS[LATE_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        STATS[EARLY_ROUNDS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    SyncedHeaps(Some(mark))
}

/// The number of a round of the heaps' records that begins after this call,
/// asked for if none is waiting to begin (at the title's submit: the round
/// runs while the submission waits in the line). 0 if the records are not
/// synced by a thread of their own (or it has not started yet).
#[cfg(windows)]
pub(crate) fn round_after_now() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    let (round, ask) = crate::heap_marks::round_after(rounds.0, rounds.1);
    if ask {
        rounds.0 = round;
        drop(rounds);
        SYNC_ROUNDS.1.notify_all();
        crate::heap_marks::STATS[crate::heap_marks::ROUNDS_ASKED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    round
}

/// The number of the first round that begins after this call, not asked for
/// ([`begin_sync_heaps_after`] asks for it if nobody did).
#[cfg(windows)]
pub(crate) fn round_mark() -> u64 {
    if !sync_aside() {
        return 0;
    }
    let rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
    if rounds.1 == 0 && rounds.0 == 0 {
        return 0;
    }
    rounds.0 + 1
}

/// Whether `[at, at + len)` touches the title memory of a placed
/// shader-visible heap of descriptors.
#[cfg(windows)]
pub(crate) fn in_shader_heap(at: usize, len: usize) -> bool {
    let (from, to) = (at as u64, at as u64 + len as u64);
    SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|&(start, end, _)| from < end && start < to)
}

#[cfg(windows)]
impl Drop for SyncedHeaps {
    fn drop(&mut self) {
        let Some(mine) = self.0 else {
            return;
        };
        let began = std::time::Instant::now();
        let mut rounds = SYNC_ROUNDS.0.lock().unwrap_or_else(|e| e.into_inner());
        while rounds.1 < mine {
            rounds = SYNC_ROUNDS.1.wait(rounds).unwrap_or_else(|e| e.into_inner());
        }
        drop(rounds);
        SYNCED[6].fetch_add(began.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    #[cfg(all(windows, feature = "diagnostics"))]
    let _census = crate::heapcensus::scope(crate::heapcensus::Sub::DescriptorSync);
    use std::sync::atomic::Ordering::Relaxed;
    if !sync_on() {
        return;
    }
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored, mut tabled, mut later) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut views, mut bytes) = (0u64, 0u64);
    let mut spent = [0u64; 3];
    let since = |at: std::time::Instant| at.elapsed().as_nanos() as u64;
    let mut kinds = [0u64; 5];
    let mut short = 0u64;
    let mut wait: Vec<u32> = Vec::new();
    let frame = crate::frame::current();
    let (pages_a_job, records_a_job) = sync_jobs();
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(step)) = (heap.host.get(), increment(heap.desc.kind)) else {
            continue;
        };
        // The watch's pages, or (layer 1) the writers' notifications, or both (check).
        if heap.written.get().is_none() && heap.notes.is_none() {
            continue;
        }
        let _handoff = heap.notes.map(|n| n.handoff.lock().unwrap_or_else(|e| e.into_inner()));
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        // The records of some frames ago that no draw read through a table
        // since: a shader may pick them by index.
        let before = host.copied_before(frame);
        let of_tables = std::sync::atomic::AtomicU64::new(0);
        crate::land::each_view(true, before.len().div_ceil(records_a_job), &|n| {
            for &index in before.chunks(records_a_job).nth(n).unwrap_or_default() {
                if host.copied_tabled(index, frame) {
                    of_tables.fetch_add(1, Relaxed);
                } else {
                    host.mirror(index, start + u64::from(index) * step, false);
                }
            }
        });
        let of_tables = of_tables.into_inner();
        tabled += of_tables;
        mirrored += before.len() as u64 - of_tables;
        kinds[4] += before.len() as u64 - of_tables;
        // Those of the changed pages, made together at the end.
        let mut make: Vec<u32> = Vec::new();
        let began = std::time::Instant::now();
        // Notifications first: a write the watch flags after this take has its notification in this round or the
        // next (check judges with both).
        let hook_now: Vec<u32> = heap.notes.map(|n| n.hook.take()).unwrap_or_default();
        let dev_now: Vec<u32> =
            if notify::checking() { heap.notes.map(|n| n.dev.take()).unwrap_or_default() } else { Vec::new() };
        // The watch's pages (all of the heap; with the layer on, the ring part alone), and with the layer on the
        // descriptor part's records from the writers.
        let taken = sync_ranges(heap, start as usize, end as usize, step as usize, &hook_now);
        let mut all_changed: Vec<u32> = Vec::new();
        spent[0] += since(began);
        let parts = sync_parts(taken, start as usize, step as usize, mirrored_count);
        // A few pages a thread at a time: read, compared with what was last
        // seen there and sorted out, beside one another (14 ms a frame of one
        // thread at 160 pages, run faults-6).
        let began = std::time::Instant::now();
        let copied = host.copied_begin(step as usize);
        let samplers = heap.samplers();
        let in_place = sync_in_place() && step == 32 && crate::safecopy::on();
        let found: Vec<std::sync::Mutex<SyncPart>> = parts.chunks(pages_a_job).map(|_| Default::default()).collect();
        let notes = heap.notes;
        crate::land::each_view(true, found.len(), &|n| {
            let mut out = SyncPart::default();
            let checking = notify::checking();
            let mut page_bytes: Vec<u8> = Vec::new();
            let mut changed: Vec<u32> = Vec::new();
            let mut bits: Vec<u64> = Vec::new();
            for &(from, to) in parts.chunks(pages_a_job).nth(n).unwrap_or_default() {
                let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                // sync_parts assigns complete records to disjoint jobs.
                // Keep the host-count bounds in the consumer as well.
                let first = ((from - start as usize) as u64).div_ceil(step).max(slots.start);
                let lead = (start + first * step) as usize;
                let records: &[u8] = if in_place {
                    // Read where they are, each record once, and compared
                    // as it is read (`host::Copied::changes_in_place`).
                    let count = (to.saturating_sub(lead) as u64 / step).min(slots.end.saturating_sub(first));
                    changed.clear();
                    // SAFETY: as below; title memory is read by a copy that
                    // fails where a page is not there.
                    let whole =
                        unsafe { copied.changes_in_place(first as u32, lead as *const u8, count as usize, &mut bits, &mut changed) };
                    if !whole {
                        retry_sync_range(notes, from, to);
                    }
                    out.pages += 1;
                    out.views += u64::from(crate::watch::guarded(from, to));
                    out.bytes += (to - from) as u64;
                    out.looked += count;
                    out.short += u64::from(!whole);
                    // What was read of the changed records is in the records
                    // last seen now.
                    // SAFETY: this part's records alone, which nothing else
                    // writes meanwhile.
                    unsafe { copied.seen(first as u32, count as usize) }
                } else {
                    // The page's records are read through the kernel, into a
                    // copy: a page the title unmaps meanwhile fails the read
                    // where 2,048 reads in place would fault.
                    page_bytes.resize(to - from, 0);
                    if !read_sync_range(notes, from, &mut page_bytes) {
                        continue;
                    }
                    out.pages += 1;
                    out.views += u64::from(crate::watch::guarded(from, to));
                    out.bytes += (to - from) as u64;
                    let Some(records) = page_bytes.get(lead.wrapping_sub(from)..) else {
                        continue;
                    };
                    let count = (records.len() as u64 / step).min(slots.end.saturating_sub(first));
                    out.looked += count;
                    // Only the records that are not the ones last seen
                    // there (`host::Copied::changes`).
                    changed.clear();
                    // SAFETY: the parts are ranges of the heap apart from one
                    // another, and only records that lie whole in one are its.
                    unsafe { copied.changes(first as u32, &records[..(count * step) as usize], &mut changed) };
                    records
                };
                if checking {
                    out.seen.extend_from_slice(&changed);
                }
                for &index in &changed {
                    let at = (u64::from(index) - first) as usize * step as usize;
                    let word = |n: usize| {
                        records
                            .get(at + 4 * n..at + 4 * n + 4)
                            .and_then(|b| b.try_into().ok())
                            .map_or(0, u32::from_le_bytes)
                    };
                    if !samplers && word(0) == VIEW_TAG {
                        // A draw's own table: the draw makes what it
                        // reads of it (`draw.rs` `tables`).
                        if host.copied_tabled(index, frame) {
                            out.tabled += 1;
                            continue;
                        }
                        // Buffer views and placed textures get no host
                        // slot from this anyway, they wait for a draw
                        // or a pass: noted some frames on, unless a
                        // draw's table turns out to hold them.
                        if matches!(word(2) >> KIND_SHIFT, CONSTANT | PLACED) && host.copied_waits() {
                            out.wait.push(index);
                            continue;
                        }
                    }
                    // No view, in a slot that shows none: nothing to make or
                    // unmake (32,000 of 41,000 a frame on the water, run
                    // b2-water).
                    if word(0) != VIEW_TAG && host.shows_none(index) {
                        out.nothing += 1;
                        continue;
                    }
                    out.make.push(index);
                    out.kinds[if samplers {
                        3
                    } else if word(0) != VIEW_TAG {
                        0
                    } else if word(2) >> KIND_SHIFT == 0 {
                        1
                    } else {
                        2
                    }] += 1;
                }
            }
            *found[n].lock().unwrap_or_else(|e| e.into_inner()) = out;
        });
        drop(copied);
        for part in found {
            let mut part = part.into_inner().unwrap_or_else(|e| e.into_inner());
            pages += part.pages;
            views += part.views;
            bytes += part.bytes;
            looked += part.looked;
            short += part.short;
            tabled += part.tabled;
            kinds[0] += part.nothing;
            later += part.wait.len() as u64;
            mirrored += part.make.len() as u64;
            wait.append(&mut part.wait);
            make.append(&mut part.make);
            all_changed.append(&mut part.seen);
            for (kind, n) in kinds.iter_mut().zip(part.kinds) {
                *kind += n;
            }
        }
        spent[1] += since(began);
        if notify::checking()
            && let Some(notes) = heap.notes
        {
            all_changed.sort_unstable();
            all_changed.dedup();
            let name = if samplers { "samplers" } else { "views" };
            notify::check_round(notes, &hook_now, &dev_now, &all_changed, start as usize, step as usize, name);
        }
        let began = std::time::Instant::now();
        crate::land::each_view(true, make.len().div_ceil(records_a_job), &|n| {
            for &index in make.chunks(records_a_job).nth(n).unwrap_or_default() {
                host.mirror(index, start + u64::from(index) * step, false);
            }
        });
        spent[2] += since(began);
        if !wait.is_empty() {
            host.copied_wait(frame, std::mem::take(&mut wait));
        }
    }
    drop(heaps);
    let micros = started.elapsed().as_micros() as u64;
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, micros, tabled, later]) {
        count.fetch_add(n, Relaxed);
    }
    let [taking, reading, making] = spent;
    for (count, n) in SYNC_SPLIT.iter().zip([views, bytes, taking, reading, making]) {
        count.fetch_add(n, Relaxed);
    }
    for (count, n) in SYNCED_KINDS.iter().zip(kinds) {
        count.fetch_add(n, Relaxed);
    }
    SYNC_SHORT.fetch_add(short, Relaxed);
}

/// Pages [`sync_heaps`] read in place of which a part could not be read
/// ([`sync_in_place`]), since the last frame line.
#[cfg(windows)]
static SYNC_SHORT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether [`sync_heaps`] reads a changed page's records where they are, each
/// once, and compares each with the one last seen as it reads it, 32 bytes at
/// a time (`VICTORY_SYNC_IN_PLACE=1`; off by default: into a copy of the page
/// first, through the kernel, then compared, as before).
///
/// Ported from Belobug/VIctory-Belobug-AMD 15ab94e (measured there: the copy
/// and the compare were each a pass over all of the page, 7.4 and 5.3 ms a
/// frame of the six threads for 35 MB, run heapsync-ab1; on by default there
/// since 8822ed4). Here the round's "reading and comparing" was 2.6-3.1 ms a
/// frame (release run 233354), and the submitting thread waits for the
/// round. A page the title unmaps meanwhile fails where the copy failed; the
/// records before the place are taken as they were read.
#[cfg(windows)]
fn sync_in_place() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SYNC_IN_PLACE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_IN_PLACE").is_some_and(|v| v != "0"))
}

/// Of those mirrored, since the last frame line: no view, a view of an object,
/// another, a sampler; waited and no draw came.
#[cfg(windows)]
static SYNCED_KINDS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[cfg(windows)]
#[derive(Default)]
struct SyncPart {
    pages: u64,
    views: u64,
    bytes: u64,
    looked: u64,
    tabled: u64,
    nothing: u64,
    make: Vec<u32>,
    wait: Vec<u32>,
    kinds: [u64; 5],
    /// Pages read in place not all there ([`SYNC_SHORT`]).
    short: u64,
    /// (check) every record found changed.
    seen: Vec<u32>,
}

/// Pages [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_PAGES: usize = 8;

/// Records [`sync_heaps`] gives a thread at a time.
#[cfg(windows)]
const SYNC_AT_A_TIME: usize = 256;

/// With `VICTORY_SYNC_FINE=1`: pages and records [`sync_heaps`] gives a thread
/// at a time.
#[cfg(windows)]
const SYNC_PAGES_FINE: usize = 2;
#[cfg(windows)]
const SYNC_AT_A_TIME_FINE: usize = 64;

/// Pages and records [`sync_heaps`] gives a thread at a time
/// (`VICTORY_SYNC_FINE=1`: [`SYNC_PAGES_FINE`] and [`SYNC_AT_A_TIME_FINE`];
/// off by default: [`SYNC_PAGES`] and [`SYNC_AT_A_TIME`], as before).
///
/// Ported from Belobug/VIctory-Belobug-AMD a284ca7: a round for a submission
/// finds a dozen pages or so; by eight a job that was two jobs, on two of the
/// six threads, while the submission waited for the round (2 to 3.4 ms at a
/// time, their run city4).
#[cfg(windows)]
fn sync_jobs() -> (usize, usize) {
    #[cfg(feature = "diagnostics")]
    if let Some(fine) = crate::ab::pick("VICTORY_SYNC_FINE") {
        return if fine { (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE) } else { (SYNC_PAGES, SYNC_AT_A_TIME) };
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_FINE").is_some_and(|v| v != "0")) {
        (SYNC_PAGES_FINE, SYNC_AT_A_TIME_FINE)
    } else {
        (SYNC_PAGES, SYNC_AT_A_TIME)
    }
}

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen and was mirrored, the microseconds it took; then
/// new records left to the draws that read them through a table, and new
/// records that waited for one ([`host::HostHeap::copied_wait`]); and the
/// microseconds submissions waited for it ([`sync_aside`]).
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// The same, of [`SYNCED`]'s pages: those in view memory that was guarded;
/// bytes read; nanoseconds asking what was written, reading it and comparing
/// it with what was last seen, making views.
#[cfg(windows)]
static SYNC_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    let [twins, moved, lost] = [0, 1, 2].map(|i| host::TWINS[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if twins > 0 {
        tracing::info!(
            "raw twins of buffer views made per frame (VICTORY_RAW_VIEWS=0: none): {:.0}, of them {:.1} that do not begin on 16 bytes ({:.1} null)",
            twins as f64 / frames,
            moved as f64 / frames,
            lost as f64 / frames
        );
    }
    let [pages, looked, mirrored, micros, tabled, later, waited] = [0, 1, 2, 3, 4, 5, 6].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    let split = [0, 1, 2, 3, 4].map(|i| SYNC_SPLIT[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64);
    let kinds = [0, 1, 2, 3, 4].map(|i| SYNCED_KINDS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    let short = SYNC_SHORT.swap(0, std::sync::atomic::Ordering::Relaxed);
    let quick = [0, 1].map(|i| host::SPANS_QUICK[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if quick[0] > 0.0 || sync_jobs().0 == SYNC_PAGES_FINE {
        tracing::info!(
            "writes of view slots per frame (VICTORY_SPANS_QUICK=1): {:.0} leaving the placed views' spans alone, {:.0} under \
             their lock; the heaps' records in jobs of {} pages (VICTORY_SYNC_FINE)",
            quick[0],
            quick[1],
            sync_jobs().0
        );
    }
    notify::line(frames, micros as f64 / 1000.0 / frames);
    if pages == 0 {
        return;
    }
    if sync_in_place() {
        tracing::info!(
            "the heaps' records read where they are (VICTORY_SYNC_IN_PLACE=1): {:.1} pages per frame, {short} of them not all \
             there since the last line",
            pages as f64 / frames
        );
    }
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.1} new ones of \
         draws' tables left to the draws, {:.1} that waited for a draw first, {:.2} ms ({:.2} ms waited for); of the mirrored \
         {:.0} no views (with those of slots that show none), {:.0} of objects, {:.0} others, {:.0} samplers, {:.0} that waited and no draw came; \
         {:.1} of the pages guarded views, {:.1} MB read; {:.2} ms asking, {:.2} reading and comparing, {:.2} making",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        tabled as f64 / frames,
        later as f64 / frames,
        micros as f64 / 1000.0 / frames,
        waited as f64 / 1000.0 / frames,
        kinds[0],
        kinds[1],
        kinds[2],
        kinds[3],
        kinds[4],
        split[0] / frames,
        split[1] / (1 << 20) as f64 / frames,
        split[2] / 1e6 / frames,
        split[3] / 1e6 / frames,
        split[4] / 1e6 / frames
    );
}

#[cfg(windows)]
fn sync_ranges(heap: &Heap, start: usize, end: usize, step: usize, hook_now: &[u32]) -> Vec<(usize, usize)> {
    let mut taken = heap.written.get().map(|w| w.take(start, end)).unwrap_or_default();
    if notify::on() {
        if let Some(ring) = heap.notes.and_then(|n| n.ring_scan(heap.written.get().is_some())) {
            // The replacement-mode watch covers the ring only. Drain it,
            // then replace its ranges with the full scan to avoid overlapping
            // writes to the parallel consumer's last-seen records.
            taken.clear();
            taken.push(ring);
        }
        notify::took(hook_now.len());
        taken.extend(notify::page_ranges(hook_now, start, step, 4096));
    }
    taken
}

#[cfg(windows)]
fn retry_sync_range(notes: Option<&notify::Notes>, from: usize, to: usize) {
    if notify::on() && let Some(notes) = notes {
        notes.retry(from, to);
    }
}

#[cfg(windows)]
fn read_sync_range(notes: Option<&notify::Notes>, from: usize, bytes: &mut [u8]) -> bool {
    let read = crate::host::read_into(from as *const u8, bytes);
    if !read {
        retry_sync_range(notes, from, from + bytes.len());
    }
    read
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// Assign complete, disjoint descriptor records to the parallel sync jobs.
/// The watch reports byte ranges, and a notified record can cross a physical
/// page boundary. Round outwards in heap-relative record coordinates before
/// combining ranges, then divide the result near physical page boundaries.
#[cfg(windows)]
fn sync_parts(mut taken: Vec<(usize, usize)>, start: usize, step: usize, count: u32) -> Vec<(usize, usize)> {
    let Some(end) = (count as usize).checked_mul(step).and_then(|len| start.checked_add(len)) else {
        return Vec::new();
    };
    if step == 0 || count == 0 {
        return Vec::new();
    }
    taken.retain_mut(|(from, to)| {
        let (a, b) = ((*from).max(start), (*to).min(end));
        if a >= b {
            return false;
        }
        *from = (a - start) / step;
        *to = (b - start).div_ceil(step);
        true
    });
    taken.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (first, last) in taken {
        match merged.last_mut() {
            Some((_, past)) if first <= *past => *past = (*past).max(last),
            _ => merged.push((first, last)),
        }
    }
    let mut parts = Vec::new();
    for (mut first, last) in merged {
        while first < last {
            let from = start + first * step;
            let page_end = (from & !(crate::watch::PAGE - 1)).saturating_add(crate::watch::PAGE);
            // Assign a straddling record to the job containing its first
            // byte. Never cut a record or assign it to another job as well.
            let past = (page_end - start).div_ceil(step).min(last);
            parts.push((from, start + past * step));
            first = past;
        }
    }
    parts
}

/// The title's view heap that shaders of a list without one get their views
/// from (`draw.rs`, `bind`): the title's structure builder binds root views
/// only, and the host shows those, and memory by address, through heap slots.
/// The biggest there is. `VICTORY_LENT_HEAP=0`: none, such a dispatch is
/// dropped, as before.
#[cfg(windows)]
pub(crate) fn lent_heap() -> Option<usize> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_LENT_HEAP").is_none_or(|v| v != "0")) {
        return None;
    }
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, h)| (h, unsafe { &*(h as *const Heap) }))
        .filter(|(_, heap)| !heap.samplers() && matches!(heap.host.get(), Some(Some(_))))
        .max_by_key(|(_, heap)| heap.desc.count)
        .map(|(h, _)| h)
}

/// `f` of the title heap at `heap`, if that heap still exists; it stays
/// until `f` is done.
#[cfg(windows)]
pub(crate) fn with_heap<T>(heap: usize, f: impl FnOnce(&Heap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: registered heaps are live (removed when dropped).
    heaps.iter().any(|&(_, _, h)| h == heap).then(|| f(unsafe { &*(heap as *const Heap) }))
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that host heap instance (`id`) still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, id: u64, first: u32, n: u32, version: Option<u64>) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release_versioned(id, first, n, version);
    }
}

/// Runs `f` with the host heap of the title's largest view heap, if there is
/// one (nothing is waited for).
#[cfg(windows)]
pub(crate) fn with_view_heap<T>(f: impl FnOnce(&host::HostHeap) -> T) -> Option<T> {
    let heaps = SHADER_HEAPS.try_read().ok()?;
    let host = heaps
        .iter()
        // SAFETY: registered heaps are live (removed when dropped).
        .map(|&(_, _, at)| unsafe { &*(at as *const Heap) })
        .filter(|heap| !heap.samplers())
        .filter_map(|heap| heap.host.get()?.as_ref())
        .max_by_key(|host| host.count())?;
    Some(f(host))
}

/// Makes dynamic slot `index` of the host heap behind the title heap at
/// `heap`, if that heap still exists, the constant buffer view of `size`
/// bytes of `buffer` at `gpu`.
#[cfg(windows)]
pub(crate) fn constant_slot(
    heap: usize,
    index: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    gpu: u64,
    size: u32,
) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.constant_at(index, buffer, gpu, size);
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
        if let Some(notes) = self.notes {
            notify::unregister(notes);
        }
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// All the view it records is made from: records with equal keys have
    /// equal views (of the same host texture).
    #[cfg(windows)]
    pub(crate) fn key(&self) -> (usize, [u32; 7]) {
        let mut words = [self.described; 7];
        words[1..].copy_from_slice(&self.desc);
        (self.resource as usize, words)
    }

    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    crate::calllog::note(crate::calllog::CREATE_RTV, [resource as u64, 0, 0, 0], handle, desc.cast(), 24);
    write_target_view(resource, desc, handle);
}

/// What `create_rtv` and `create_dsv` do to the handle's slot.
fn write_target_view(resource: This, desc: *const [u32; 6], handle: u64) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    let _ = this;
    crate::calllog::note(crate::calllog::CREATE_DSV, [resource as u64, 0, 0, 0], handle, desc.cast(), 24);
    write_target_view(resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Live entries naming each resource, once per entry even when a UAV
    /// names the same object as its resource and counter.
    by_resource: std::collections::BTreeMap<usize, std::collections::BTreeSet<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: std::collections::BTreeMap<Shape, u32>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    shapes: Vec::new(),
    shape_index: std::collections::BTreeMap::new(),
});
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
// A source-side address view of native memory carries an allocation identity
// in its copied record. Zero is reserved for refused records.
#[cfg(windows)]
const NATIVE: u32 = 3;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

#[cfg(windows)]
struct NativeRecord {
    view: View,
    owner: std::sync::Weak<crate::resource::NativeTitleBuffer>,
    generation: u64,
}

#[cfg(windows)]
#[derive(Default)]
struct NativeRecords {
    next: u64,
    by_id: std::collections::BTreeMap<u64, NativeRecord>,
    by_view: std::collections::BTreeMap<(u64, View), u64>,
}

#[cfg(windows)]
fn native_records() -> &'static std::sync::Mutex<NativeRecords> {
    static RECORDS: std::sync::OnceLock<std::sync::Mutex<NativeRecords>> = std::sync::OnceLock::new();
    RECORDS.get_or_init(Default::default)
}

#[cfg(windows)]
fn address_view_range(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Constant(address, size) => Some((*address, u64::from(*size).max(1))),
        View::Placed(_, resource, desc) => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let size = if resource[0] == 1 {
                u64::from(resource[4]) | u64::from(resource[5]) << 32
            } else {
                crate::resource::placed_bytes(resource).unwrap_or(u64::MAX)
            };
            Some((address, size.max(1)))
        }
        _ => None,
    }
}

#[cfg(windows)]
fn native_words(view: &View) -> Option<[u32; 2]> {
    use crate::resource::NativeRange;
    if !crate::resource::native_title_used() { return None; }
    let (address, len) = address_view_range(view)?;
    let owner = match crate::resource::native_title_lease(address, len) {
        NativeRange::Unknown => return None,
        NativeRange::Conflict => return Some(kind_words(NATIVE, 0)),
        NativeRange::Owned(owner, _) => owner,
    };
    let mut records = native_records().lock().unwrap_or_else(|e| e.into_inner());
    // Retirement closes accessibility before removing records. Do not insert
    // a late source record once a destructor has closed this generation.
    if !owner.accessible() { return Some(kind_words(NATIVE, 0)); }
    let key = (owner.generation, view.clone());
    if let Some(id) = records.by_view.get(&key) { return Some(kind_words(NATIVE, *id)); }
    let Some(id) = records.next.checked_add(1).filter(|&id| id < (1u64 << 62)) else {
        return Some(kind_words(NATIVE, 0));
    };
    records.next = id;
    records.by_id.insert(id, NativeRecord { view: view.clone(), owner: std::sync::Arc::downgrade(&owner), generation: owner.generation });
    records.by_view.insert(key, id);
    Some(kind_words(NATIVE, id))
}

#[cfg(windows)]
pub(crate) fn forget_native_records(generation: u64) {
    let mut records = native_records().lock().unwrap_or_else(|e| e.into_inner());
    records.by_id.retain(|_, record| record.generation != generation);
    records.by_view.retain(|(owner, _), _| *owner != generation);
}

#[cfg(windows)]
fn native_record(id: u64) -> Option<(View, std::sync::Arc<crate::resource::NativeTitleBuffer>)> {
    // Release the records lock before entering the allocator registry.
    let (view, owner, generation) = {
        let records = native_records().lock().unwrap_or_else(|e| e.into_inner());
        let record = records.by_id.get(&id)?;
        (record.view.clone(), record.owner.upgrade()?, record.generation)
    };
    let (address, len) = address_view_range(&view)?;
    match crate::resource::native_title_lease(address, len) {
        crate::resource::NativeRange::Owned(live, _)
            if live.generation == generation && std::sync::Arc::ptr_eq(&live, &owner) => Some((view, owner)),
        _ => None,
    }
}

#[cfg(windows)]
fn ordinary_address_view(view: View) -> Option<View> {
    if !crate::resource::native_title_used() { return Some(view); }
    // An inline record made before a native allocation must never silently
    // become a view of that new allocation.
    if let Some((address, len)) = address_view_range(&view)
        && !matches!(crate::resource::native_title_lease(address, len), crate::resource::NativeRange::Unknown)
    {
        return None;
    }
    Some(view)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().insert(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    #[cfg(windows)]
    if let Some(words) = native_words(&view) {
        return words;
    }
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before.
                    let known = views_read().shape_index.get(&shape).copied();
                    let shape = known.or_else(|| views_write().shape(shape));
                    if let Some(shape) = shape {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    views_write().entry(view)
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    match VIEWS.try_read() {
        Ok(views) => views,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
            waited(1, started);
            views
        }
    }
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    match VIEWS.try_write() {
        Ok(views) => views,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
            waited(1, started);
            views
        }
    }
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // This only admits/creates a native identity; it does not expose its
        // contents. make_waiting -> HostHeap::mirror uses static_copy, which
        // rejects REFUSED/PENDING until the ordinary list's fence completes.
        // Actual shader reads go through draw::readable and its upload gate.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            // (The heap stays while the lock is held: `mirror`.)
            let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
            let Some(&(_, _, at)) = heaps.iter().find(|&&(start, end, _)| (start..end).contains(&handle)) else {
                continue;
            };
            // SAFETY: a registered heap, live while the lock is held.
            let heap = unsafe { &*(at as *const Heap) };
            let Some(index) = heap.index(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Only live entries naming this resource are eligible for release.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        // A UAV may also name a surviving resource or counter. Unlink
        // this entry from that object before the slot can be reused.
        for other in view.resources().into_iter().filter(|&r| r != 0 && r != resource) {
            if let Some(links) = views.by_resource.get_mut(&other) {
                links.remove(&i);
                if links.is_empty() {
                    views.by_resource.remove(&other);
                }
            }
        }
        views.free.push(i);
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at_unchecked_address(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let views = views_read();
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| view.clone())
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => views_read().placed_of(i, generation),
        _ => None,
    }
}

fn view_at(i: u32, generation: u32) -> Option<View> {
    #[cfg(windows)]
    {
        if generation >> KIND_SHIFT == NATIVE {
            // This legacy API returns a naked View, so its caller cannot
            // retain the allocation through binding or a deferred read.
            // Only the pinned decoder may expose native address records.
            return None;
        }
        return ordinary_address_view(view_at_unchecked_address(i, generation)?);
    }
    #[cfg(not(windows))]
    view_at_unchecked_address(i, generation)
}

/// Capture the native allocation lease along with the exact copied record.
/// Recording callers keep this lease until the resource/descriptor holds
/// have been installed, preventing reuse between decoding and binding.
#[cfg(windows)]
pub(crate) fn view_record_pinned([tag, i, generation]: [u32; 3]) -> Option<(View, Option<std::sync::Arc<crate::resource::NativeTitleBuffer>>)> {
    if tag != VIEW_TAG { return None; }
    if generation >> KIND_SHIFT == NATIVE {
        let (view, owner) = native_record(payload(i, generation))?;
        return Some((view, Some(owner)));
    }
    Some((view_at(i, generation)?, None))
}

#[cfg(windows)]
pub(crate) fn native_record_words([tag, _, generation]: [u32; 3]) -> bool {
    tag == VIEW_TAG && generation >> KIND_SHIFT == NATIVE
}

/// The words of the record at `handle`, if they are a view's.
pub(crate) fn record_at(handle: u64) -> Option<[u32; 3]> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    (words[0] == VIEW_TAG).then_some(words)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    view_record(unsafe { (handle as *const [u32; 3]).read_unaligned() })
}

/// Decode exactly the record words that a recording captured for a table.
/// Do not reread a descriptor slot after classifying its dependency.
pub(crate) fn view_record([tag, i, generation]: [u32; 3]) -> Option<View> {
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    crate::calllog::note(crate::calllog::CREATE_CBV, [0; 4], handle, desc.cast(), 16);
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    crate::calllog::note(crate::calllog::CREATE_SRV, [resource as u64, 0, 0, 0], handle, desc.cast(), 40);
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    crate::calllog::note(crate::calllog::CREATE_UAV, [resource as u64, counter as u64, 0, 0], handle, desc.cast(), 40);
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    crate::calllog::note2(crate::calllog::PLACED_SRV, [0; 3], handle, resource.cast(), 56, desc.cast(), 64);
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    crate::calllog::note2(crate::calllog::PLACED_UAV, [0; 3], handle, resource.cast(), 56, desc.cast(), 64);
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    crate::calllog::note(crate::calllog::CREATE_SAMPLER, [0; 4], handle, desc.cast(), 52);
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    crate::calllog::note(crate::calllog::CREATE_SAMPLER_X, [0; 4], handle, desc.cast(), 108);
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    crate::calllog::note(crate::calllog::COPY_SIMPLE, [u64::from(count), dst, src, u64::from(kind)], 0, std::ptr::null(), 0);
    let Some(step) = increment(kind).map(u64::from) else {
        return;
    };
    let len = u64::from(count) * step;
    if copy_extent(dst, count, step as u32).is_some()
        && copy_extent(src, count, step as u32).is_some() && len != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        #[cfg(windows)]
        unsafe {
            crate::titlewrite::put(dst as *mut u8, src as *const u8, len as usize)
        };
        // SAFETY: as above.
        #[cfg(not(windows))]
        unsafe {
            std::ptr::copy(src as *const u8, dst as *mut u8, len as usize)
        };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            let at = dst + i * step;
            if matches!(kind, VIEWS_KIND | SAMPLERS) {
                // SAFETY: a whole destination descriptor. Mirror this
                // copy's record only if it remains the live record.
                let words = unsafe { (at as *const [u32; 3]).read_unaligned() };
                mirror_written(at, Some(words));
            } else {
                mirror(at);
            }
        }
    }
}

/// Checked descriptor-range extent. Invalid ranges must not partially
/// rewrite a destination before an overflow or null handle is noticed.
fn copy_extent(start: u64, count: u32, step: u32) -> Option<std::ops::Range<u64>> {
    let bytes = u64::from(count).checked_mul(u64::from(step))?;
    let end = start.checked_add(bytes)?;
    if bytes > isize::MAX as u64 || end > usize::MAX as u64 || (start == 0 && bytes != 0) {
        return None;
    }
    Some(start..end)
}

fn copy_ranges_overlap(src: &[(u64, u32)], dst: &[(u64, u32)], step: u32) -> Option<bool> {
    let mut source: Vec<_> = src.iter().map(|&(start, n)| copy_extent(start, n, step)).collect::<Option<_>>()?;
    let mut target: Vec<_> = dst.iter().map(|&(start, n)| copy_extent(start, n, step)).collect::<Option<_>>()?;
    let total = |ranges: &[(u64, u32)]| ranges.iter().try_fold(0u64, |n, &(_, count)| n.checked_add(u64::from(count)));
    if total(src)? != total(dst)? {
        return None;
    }
    source.retain(|r| !r.is_empty());
    target.retain(|r| !r.is_empty());
    source.sort_unstable_by_key(|r| r.start);
    target.sort_unstable_by_key(|r| r.start);
    let (mut i, mut j) = (0, 0);
    while let (Some(a), Some(b)) = (source.get(i), target.get(j)) {
        if a.end <= b.start { i += 1; }
        else if b.end <= a.start { j += 1; }
        else { return Some(true); }
    }
    Some(false)
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let dst = ranges(dst_ranges, dst_starts, dst_sizes);
    let Some(overlap) = copy_ranges_overlap(&src, &dst, step) else { return };
    // A segmented copy must consume the original source records, even if
    // an earlier destination aliases a later source. Snapshot all source
    // bytes before touching any destination in that case. Copy the record
    // verbatim: re-encoding a View could bind a new allocation generation.
    if overlap {
        let total = src.iter().try_fold(0usize, |n, &(_, count)| {
            n.checked_add((count as usize).checked_mul(step as usize)?)
        });
        let Some(total) = total.filter(|&n| n <= isize::MAX as usize) else { return };
        let mut snapshot = Vec::<u8>::new();
        if snapshot.try_reserve_exact(total).is_err() { return; }
        for &(from, count) in &src {
            let bytes = count as usize * step as usize;
            if bytes == 0 { continue; }
            // SAFETY: the device caller owns the validated source range.
            snapshot.extend_from_slice(unsafe { std::slice::from_raw_parts(from as *const u8, bytes) });
        }
        let mut offset = 0usize;
        for &(to, count) in &dst {
            let bytes = count as usize * step as usize;
            if bytes == 0 { continue; }
            // SAFETY: the caller owns the validated destination range;
            // the snapshot is complete and independent of its memory.
            #[cfg(windows)]
            unsafe { crate::titlewrite::put(to as *mut u8, snapshot.as_ptr().add(offset), bytes) };
            #[cfg(not(windows))]
            unsafe { std::ptr::copy_nonoverlapping(snapshot.as_ptr().add(offset), to as *mut u8, bytes) };
            offset += bytes;
        }
        #[cfg(windows)]
        {
            let mut offset = 0usize;
            for (to, count) in dst {
                for i in 0..u64::from(count) {
                    let at = to + i * u64::from(step);
                    if matches!(kind, VIEWS_KIND | SAMPLERS) {
                        let words = std::array::from_fn(|j| {
                            let start = offset + j * 4;
                            u32::from_le_bytes(snapshot[start..start + 4].try_into().unwrap())
                        });
                        mirror_written(at, Some(words));
                    } else {
                        mirror(at);
                    }
                    offset += step as usize;
                }
            }
        }
        return;
    }
    let mut dst = dst.into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        if placement.address.checked_add(size).is_none() {
            return E_INVALIDARG;
        }
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    #[cfg(windows)]
    let notes = (placed && visible && notify::active()).then(|| {
        notify::Notes::new(
            start as usize,
            increment(desc.kind).unwrap_or(32) as usize,
            desc.count as usize,
        )
    });
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: {
            let written = std::sync::OnceLock::new();
            if placed && visible && !notify::on() {
                if let Some(t) = crate::watch::track(start as usize, size as usize, true) {
                    let _ = written.set(t);
                }
            }
            written
        },
        #[cfg(windows)]
        notes: None,
    });
    #[cfg(windows)]
    let mut heap = heap;
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        let requested = notes.is_some();
        heap.notes = notes.and_then(notify::register);
        if requested && heap.notes.is_none() {
            // No writer can find this map. Keep the old watch for this heap,
            // including the ring, and do not compare against an empty map.
            if heap.written.get().is_none() {
                let Some(t) = crate::watch::track(start as usize, size as usize, true) else {
                    tracing::warn!(
                        start,
                        size,
                        "descriptor notification registry full and heap cannot be write-watched"
                    );
                    return crate::object::E_OUTOFMEMORY;
                };
                let _ = heap.written.set(t);
            }
            tracing::warn!(
                start,
                size,
                "descriptor notification registry full; keeping heap write-watched"
            );
        }
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}

#[cfg(test)]
pub(crate) fn test_recording_heap() -> This {
    #[repr(C)]
    struct Extended(HeapDesc, Placement);
    let desc = Extended(
        HeapDesc { kind: VIEWS_KIND, count: 8, flags: SHADER_VISIBLE, nodes: 0 },
        Placement { address: 0, size: 0 },
    );
    let mut out = std::ptr::null();
    assert_eq!(create_heap(std::ptr::null(), &desc.0, &object::IUNKNOWN, &mut out), object::S_OK);
    out
}
pub(crate) extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn scratch_transaction53_matches_real_device_create_copy_and_notifies() {
        const CHILD: &str = "VICTORY_TEST_SCRATCH_TRANSACTION53";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "descriptor::tests::scratch_transaction53_matches_real_device_create_copy_and_notifies", "--nocapture"])
                .env(CHILD, "1").output().unwrap();
            assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return;
        }
        #[repr(align(32))]
        struct Records([[u8; 32]; 8]);
        let mut records = Records([[0x77; 32]; 8]);
        records.0[0] = std::array::from_fn(|i| i as u8);
        records.0[2] = records.0[0];
        let start = records.0.as_mut_ptr() as usize;
        notify::enable(false);
        let mk = |at: usize, count| {
            let mut h = std::ptr::null();
            assert_eq!(create(HeapDesc { kind: VIEWS_KIND, count, flags: SHADER_VISIBLE, nodes: 1 },
                Placement { address: at as u64, size: u64::from(count) * 32 }, &mut h), S_OK);
            h
        };
        let a = mk(start, 4);
        let b = mk(start + 128, 4);
        let notes = heap(a).notes.unwrap();
        let other = heap(b).notes.unwrap();
        let device = crate::device::device();
        let resource = [1, 0, 0, 0, 0x7fc, 0, 1, 0x10001, 0, 0, 0, 0, 0, 0];
        let desc = [0, 1, 0x1688, 0, 0, 0, 1, 0x7fc, 0, 0, 0x12340000, 0, 0, 0, 0, 0];
        create_placed_srv(device, &resource, &desc, start as u64);
        copy_simple(device, 1, (start + 32) as u64, start as u64, 0);
        let expected = records.0[1];
        assert_eq!(records.0[0], expected);
        heap(a).pending.lock().unwrap().clear();
        let execute = |src, dst| unsafe { scratch_placed_copy(device as usize, resource, desc, src, dst) };
        crate::calllog::ANY.store(true, std::sync::atomic::Ordering::Relaxed);
        let (handled, log) = crate::calllog::scope(|| execute(start + 64, start + 96));
        assert!(handled);
        assert_eq!(records.0[2], expected);
        assert_eq!(records.0[3], expected);
        assert_eq!(notes.hook.take(), vec![2, 3]);
        assert!(other.hook.take().is_empty());
        assert_eq!(*heap(a).pending.lock().unwrap(), vec![2, 3]);
        assert_eq!(log.len(), 2);
        assert_eq!(log[0].slot, crate::calllog::PLACED_SRV);
        assert_eq!(log[0].handle, (start + 64) as u64);
        assert_eq!(log[1].slot, crate::calllog::COPY_SIMPLE);
        assert_eq!(log[1].args, [1, (start + 96) as u64, (start + 64) as u64, 0]);
        assert_eq!(view((start + 96) as u64), Some(View::Placed(false, resource, desc)));
        let saved = records.0;
        for (src, dst) in [(start + 1, start + 32), (start, start + 128), (start + 128, start),
            (start, start + 127), (start, start + 256), (0, start), (start, usize::MAX - 15)] {
            assert!(!execute(src, dst));
        }
        assert!(!unsafe { scratch_placed_copy(1, resource, desc, start, start + 32) });
        {
            let _handoff = notes.handoff.lock().unwrap();
            assert!(!execute(start, start + 32));
            notes.split(2);
        }
        assert!(!execute(start, start + 64));
        assert!(!execute(start + 64, start));
        assert_eq!(records.0, saved);
        assert!(notes.hook.take().is_empty());
        assert!(other.hook.take().is_empty());
        release(a);
        assert!(!execute(start, start + 32));
        release(b);
        assert_eq!(records.0, saved);
    }

    #[cfg(windows)]
    #[test]
    fn inline_writer20_live_bounds_and_notifications() {
        const CHILD: &str = "VICTORY_TEST_INLINE_BOUNDS20_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "descriptor::tests::inline_writer20_live_bounds_and_notifications", "--nocapture"])
                .env(CHILD, "1").output().unwrap();
            assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return;
        }
        #[repr(align(32))]
        struct Records([[u8; 32]; 8]);
        let mut records = Records([[0x77; 32]; 8]);
        records.0[0] = std::array::from_fn(|i| i as u8);
        records.0[1] = [0xB7; 32];
        let start = records.0.as_mut_ptr() as usize;
        notify::enable(false);
        let mk = |at: usize, count| {
            let mut h = std::ptr::null();
            assert_eq!(create(HeapDesc { kind: VIEWS_KIND, count, flags: SHADER_VISIBLE, nodes: 1 },
                Placement { address: at as u64, size: u64::from(count) * 32 }, &mut h), S_OK);
            h
        };
        let a = mk(start, 4);
        let b = mk(start + 128, 4);
        let notes = heap(a).notes.unwrap();
        let other = heap(b).notes.unwrap();
        let copy = |dst, src| unsafe { copy_inline_record(dst, src, 4, || {}) };
        assert!(copy(start + 64, start));
        assert_eq!(records.0[2], records.0[0]);
        assert_eq!(notes.hook.take(), vec![2]);
        assert!(other.hook.take().is_empty());
        let mut flushed = false;
        assert!(unsafe { copy_inline_record(start + 96, start + 32, 5, || {
            assert!(notes.hook.take().is_empty(), "notification must follow the flush");
            flushed = true;
        }) });
        assert!(flushed);
        assert_eq!(notes.hook.take(), vec![3]);
        assert_eq!(records.0[3], records.0[1]);
        assert!(copy(start + 96, start + 96)); // exact self-copy
        assert_eq!(notes.hook.take(), vec![3]);
        let saved = records.0;
        for (dst, src) in [
            (start + 1, start), (start + 64, start + 1),
            (start + 128, start), (start, start + 128),
            (start + 127, start), (start + 256, start),
            (usize::MAX - 15, start), (start, 0),
        ] {
            assert!(!copy(dst, src));
        }
        {
            let _handoff = notes.handoff.lock().unwrap();
            assert!(!copy(start + 64, start));
            notes.split(2);
        }
        assert!(!copy(start + 64, start), "ring destination stays original");
        assert!(!copy(start, start + 64), "ring source stays original");
        assert!(notes.hook.take().is_empty());
        assert!(other.hook.take().is_empty());
        assert_eq!(records.0, saved);
        release(a);
        assert!(!copy(start + 32, start), "heap no longer registered");
        release(b);
        assert_eq!(records.0, saved);
    }

    #[cfg(windows)]
    #[test]
    fn range_notification_covers_adjacent_placed_heaps() {
        const CHILD: &str = "VICTORY_TEST_DESCRIPTOR_RANGE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "descriptor::tests::range_notification_covers_adjacent_placed_heaps", "--nocapture"])
                .env(CHILD, "1").output().unwrap();
            assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            return;
        }
        notify::enable(false);
        let mut memory = vec![0u64; 20];
        let start = memory.as_mut_ptr() as usize + 16;
        let desc = HeapDesc { kind: SAMPLERS, count: 4, flags: SHADER_VISIBLE, nodes: 1 };
        let mut a = std::ptr::null();
        let mut b = std::ptr::null();
        assert_eq!(create(desc, Placement { address: start as u64, size: 64 }, &mut a), S_OK);
        assert_eq!(create(desc, Placement { address: (start + 64) as u64, size: 64 }, &mut b), S_OK);
        let notes_a = heap(a).notes.unwrap();
        let notes_b = heap(b).notes.unwrap();
        let source = [0x5au8; 32];
        let copy = |at: usize, len: usize| {
            // SAFETY: both ranges are within the authored buffers.
            unsafe { std::ptr::copy_nonoverlapping(source.as_ptr(), at as *mut u8, len) };
            notify::written_at(0, at, len);
            let records = (notes_a.hook.take(), notes_b.hook.take());
            // Same page-range construction as the production sync.
            let ranges = (notify::page_ranges(&records.0, start, 16, 4096),
                notify::page_ranges(&records.1, start + 64, 16, 4096));
            (records, ranges)
        };
        let across = copy(start + 56, 32);
        let entering = copy(start - 8, 16);
        notes_b.hook.split(1);
        let split = copy(start + 56, 32);
        release(a);
        release(b);
        assert_eq!(across, ((vec![3], vec![0, 1]), (vec![(start + 48, start + 64)], vec![(start + 64, start + 96)])));
        assert_eq!(entering.0, (vec![0], vec![]));
        assert_eq!(split.0, (vec![3], vec![0]), "ring remains excluded");
    }

    #[cfg(windows)]
    #[test]
    fn descriptor_registry_full_keeps_write_watch() {
        // The mode and registry are process-wide. Run this fixture in a separate
        // test process so it cannot change the settings of parallel unit tests.
        const CHILD: &str = "VICTORY_TEST_DESCRIPTOR_REGISTRY_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "descriptor::tests::descriptor_registry_full_keeps_write_watch",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        registry_full_fixture(1);
        registry_full_fixture(2);
    }

    #[cfg(windows)]
    fn registry_full_fixture(mode: u8) {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let old = notify::MODE.swap(mode, std::sync::atomic::Ordering::SeqCst);
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let mut allocations = Vec::new();
        let mut heaps = Vec::new();
        for _ in 0..5 {
            // SAFETY: ordinary test allocation with kernel write watching.
            let p = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    crate::watch::PAGE,
                    MEM_RESERVE | MEM_COMMIT | 0x20_0000,
                    PAGE_READWRITE,
                )
            };
            assert!(!p.is_null());
            allocations.push(p);
            let mut h = std::ptr::null();
            assert_eq!(
                create(desc, Placement { address: p as u64, size: 64 * 16 }, &mut h),
                S_OK
            );
            heaps.push(h);
        }
        let first_registered = heaps[..4].iter().all(|&h| {
            heap(h).notes.is_some() && heap(h).written.get().is_some() == (mode == 2)
        });
        let last_fallback =
            heap(heaps[4]).notes.is_none() && heap(heaps[4]).written.get().is_some();
        let watched = heap(heaps[4]).written.get();
        let start = allocations[4] as usize;
        let end = start + 64 * 16;
        // A direct byte write to the fallback heap must reach the consumer's
        // ordinary watched range, even if no writer notification was received.
        let raw_write_found = watched.is_some_and(|w| {
            let _ = w.take(start, end);
            // SAFETY: the test owns the allocated writable memory.
            unsafe { (start as *mut u8).add(5 * 16).write(42) };
            w.take(start, end)
                .iter()
                .any(|&(from, to)| from <= start + 5 * 16 && start + 5 * 16 < to)
        });
        // Ordinary private memory (not a write-watch allocation or mapped
        // view) cannot provide the fallback. Do not publish an untracked heap.
        let plain = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!plain.is_null());
        let mut untracked = std::ptr::null();
        let refused = create(
            desc,
            Placement { address: plain as u64, size: 64 * 16 },
            &mut untracked,
        );
        if !untracked.is_null() {
            slot::<extern "system" fn(This) -> u32>(untracked, 0x10)(untracked);
        }
        unsafe { VirtualFree(plain, 0, MEM_RELEASE) };
        for h in heaps {
            slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        }
        for p in allocations {
            // SAFETY: test owns these allocations and the heaps were released.
            unsafe { VirtualFree(p, 0, MEM_RELEASE) };
        }
        notify::MODE.store(old, std::sync::atomic::Ordering::SeqCst);
        assert!(first_registered, "registered heaps use notifications");
        assert!(last_fallback, "unregistered heap must retain the write watch");
        assert!(raw_write_found, "the fallback watch detects a raw descriptor write");
        assert_eq!(refused, crate::object::E_OUTOFMEMORY, "no usable tracking path");
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    #[cfg(windows)]
    #[test]
    fn sync_partition_preserves_cross_page_notification() {
        // A placed heap accepts a base not aligned to its record stride.
        // Put slot zero across a real 64 KiB page boundary.
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, MEM_RELEASE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let page = crate::watch::PAGE;
        let memory = unsafe { VirtualAlloc(std::ptr::null(), 2 * page, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!memory.is_null());
        let start = memory as usize + page - 16;
        let step = 32;
        let count = 4;
        let mut h = std::ptr::null();
        assert_eq!(create(
            HeapDesc { kind: VIEWS_KIND, count, flags: SHADER_VISIBLE, nodes: 1 },
            Placement { address: start as u64, size: (step * count as usize) as u64 },
            &mut h,
        ), S_OK);
        let heap_start = heap(h).start as usize;
        assert_eq!(heap_start, start);
        let map = notify::NotifyMap::new(heap_start, step, count as usize);
        unsafe { std::ptr::write_bytes(start as *mut u8, 0x5a, step) };
        assert!(map.set(start + 16, 1));
        let taken = notify::page_ranges(&map.take(), heap_start, step, 4096);
        let parts = sync_parts(taken, heap_start, step, count);
        // Execute the same whole-record bounds arithmetic as sync_heaps.
        let mut read = Vec::new();
        for (from, to) in parts {
            let slots = changed_slots(from, to, start, step as u64, count);
            let first = ((from - start) as u64).div_ceil(step as u64).max(slots.start);
            let lead = start + first as usize * step;
            let n = (to.saturating_sub(lead) / step).min(slots.end.saturating_sub(first) as usize);
            let mut bytes = vec![0; n * step];
            if n != 0 {
                assert!(crate::host::read_into(lead as *const u8, &mut bytes));
                read.extend(bytes);
            }
        }
        release(h);
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
        assert_eq!(read, vec![0x5a; step], "a notified record crossing the page must be read whole");
    }

    #[cfg(windows)]
    #[test]
    fn sync_partition_unions_dirty_ranges_and_respects_host_cap() {
        let start = 0x20000;
        let step = 32;
        let count = 5;
        let taken = vec![(start + 32, start + 128), (start, start + 96), (start + 95, start + 224)];
        assert_eq!(sync_parts(taken, start, step, count), vec![(start, start + 160)],
            "overlapping records must have one worker and capped slots must not be visited");
    }

    #[cfg(windows)]
    #[test]
    fn sync_partition_keeps_aligned_disjoint_pages() {
        let start = 0x20000;
        let page = crate::watch::PAGE;
        let count = (2 * page / 32) as u32;
        let taken = vec![(start + 32, start + 64), (start + page - 32, start + page + 32)];
        assert_eq!(sync_parts(taken, start, 32, count), vec![
            (start + 32, start + 64),
            (start + page - 32, start + page),
            (start + page, start + page + 32),
        ]);
    }

    #[cfg(windows)]
    #[test]
    fn sync_partition_matches_record_coverage_oracle() {
        let page = crate::watch::PAGE;
        let mut seed = 0x1234_5678_u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize
        };
        for step in [16, 32] {
            for offset in 0..step {
                let start = 2 * page - 2 * step + offset;
                let count = 16;
                let end = start + count * step;
                let mut taken = Vec::new();
                for _ in 0..12 {
                    let from = start - step + next() % ((count + 2) * step);
                    let to = from + next() % (4 * step + 1);
                    taken.push((from, to));
                }
                let expected: Vec<_> = (0..count).filter(|&i| {
                    let a = start + i * step;
                    taken.iter().any(|&(from, to)| from < to && from < a + step && a < to)
                }).collect();
                let parts = sync_parts(taken, start, step, count as u32);
                let mut actual = Vec::new();
                for (from, to) in parts {
                    assert!(start <= from && from < to && to <= end);
                    assert_eq!((from - start) % step, 0);
                    assert_eq!((to - start) % step, 0);
                    actual.extend((from - start) / step..(to - start) / step);
                }
                assert_eq!(actual, expected, "stride {step}, heap offset {offset}");
            }
        }
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[cfg(windows)]
    #[test]
    fn layer1_ring_handoff_and_retry() {
        // Process-global layer mode and registry must not affect parallel tests.
        const CHILD: &str = "VICTORY_TEST_RING_HANDOFF_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let mut failures = Vec::new();
            for case in ["invalid", "repeat", "fallback", "initial", "retry", "check", "ring-retry"] {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "descriptor::tests::layer1_ring_handoff_and_retry", "--nocapture"])
                    .env(CHILD, case)
                    .output()
                    .unwrap();
                if !output.status.success() {
                    failures.push(format!("{case}: {}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr)));
                }
            }
            assert!(failures.is_empty(), "{}", failures.join("\n"));
            return;
        }
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, PAGE_NOACCESS,
            VirtualAlloc, VirtualFree, VirtualProtect,
        };
        let case = std::env::var(CHILD).unwrap();
        notify::enable(case == "check");
        let step = 32;
        let size = crate::watch::PAGE;
        let watch_flag = if case == "fallback" { 0 } else { 0x20_0000 };
        let memory = unsafe {
            VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT | watch_flag, PAGE_READWRITE)
        };
        assert!(!memory.is_null());
        let start = memory as usize;
        let mut h = std::ptr::null();
        assert_eq!(create(
            HeapDesc { kind: VIEWS_KIND, count: (size / step) as u32, flags: SHADER_VISIBLE, nodes: 1 },
            Placement { address: start as u64, size: size as u64 },
            &mut h,
        ), S_OK);
        let heap = heap(h);
        let notes = heap.notes.unwrap();
        let split = |base: usize, bytes: usize| split_main_heap(base as u64, bytes as u64);
        let ranges = || sync_ranges(heap, start, start + size, step, &notes.hook.take());
        let half = size / 2;
        match case.as_str() {
            "invalid" => {
                split(start + step, half);
                assert_eq!(notes.hook.limit(), size / step, "interior start is not the heap base");
                split(start, half + 1);
                assert_eq!(notes.hook.limit(), size / step, "partial descriptor split is invalid");
                split(start, size + step);
                assert_eq!(notes.hook.limit(), size / step);
                assert!(heap.written.get().is_none());
            }
            "repeat" => {
                split(start, half);
                assert_eq!(notes.hook.limit(), half / step);
                assert!(heap.written.get().is_some());
                split(start, half / 2);
                assert_eq!(notes.hook.limit(), half / step, "cannot move an installed ring boundary");
                split(start, half);
                assert_eq!(notes.hook.limit(), half / step);
            }
            "fallback" => {
                split(start, half);
                assert!(heap.written.get().is_none(), "private memory has no write watch");
                assert_eq!(notes.hook.limit(), half / step);
                assert_eq!(ranges(), vec![(start + half, start + size)]);
                assert_eq!(ranges(), vec![(start + half, start + size)], "fallback remains active");
            }
            "initial" => {
                split(start, half);
                assert!(heap.written.get().is_some());
                // No notifications or dirty pages are required for the first
                // ring scan; later rounds use the actual watch again.
                assert_eq!(ranges(), vec![(start + half, start + size)]);
                assert!(ranges().is_empty());
                unsafe { memory.cast::<u8>().add(half).write(1) };
                assert!(ranges().iter().any(|&(a, b)| a <= start + half && start + half < b));
            }
            "retry" => {
                notify::written_at(0, start, step);
                assert_eq!(notes.hook.take(), vec![0]);
                let mut old = 0;
                assert_ne!(unsafe { VirtualProtect(memory, size, PAGE_NOACCESS, &mut old) }, 0);
                let mut bytes = [0u8; 32];
                assert!(!read_sync_range(heap.notes, start, &mut bytes));
                assert_eq!(notes.hook.take(), vec![0], "failed read must restore the notification");
                assert_ne!(unsafe { VirtualProtect(memory, size, PAGE_READWRITE, &mut old) }, 0);
                unsafe { memory.cast::<u8>().write(42) };
                assert!(read_sync_range(heap.notes, start, &mut bytes));
                assert_eq!(bytes[0], 42);
                assert!(notes.hook.take().is_empty(), "successful read does not retry");
            }
            "check" => {
                split(start, half);
                assert_eq!(notes.hook.limit(), half / step);
                assert!(heap.written.get().is_some());
                // Check mode must still observe raw writes on both sides of
                // the split; it does not use notifications as evidence.
                let _ = ranges();
                unsafe {
                    memory.cast::<u8>().write(1);
                    memory.cast::<u8>().add(half).write(2);
                }
                let actual = ranges();
                for at in [start, start + half] {
                    assert!(actual.iter().any(|&(a, b)| a <= at && at < b));
                }
            }
            "ring-retry" => {
                split(start, half);
                assert_eq!(ranges(), vec![(start + half, start + size)]);
                assert!(ranges().is_empty());
                // The same retry helper is called on an incomplete in-place
                // comparison and on a failed copied read. No ring record
                // should be inserted into the descriptor notification map.
                retry_sync_range(heap.notes, start + half, start + half + step);
                assert!(notes.hook.take().is_empty());
                assert_eq!(ranges(), vec![(start + half, start + size)]);
                assert!(ranges().is_empty());
                // A simultaneous descriptor notification remains separate
                // from a forced ring scan.
                retry_sync_range(heap.notes, start + half, start + half + step);
                notify::written_at(0, start, step);
                assert_eq!(ranges(), vec![(start + half, start + size), (start, start + step)]);
            }
            _ => unreachable!(),
        }
        release(h);
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[cfg(windows)]
    #[test]
    fn cpu_b187_exact_main_heap_handoff_rejects_wrong_extent() {
        // Isolate the actual global notify mode, as in the ring handoff
        // test above. Only this exact CPU test is launched.
        const CHILD:&str="VICTORY_TEST_B187_HEAP_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","descriptor::tests::cpu_b187_exact_main_heap_handoff_rejects_wrong_extent","--nocapture"])
                .env(CHILD,"1").output().unwrap();
            assert!(output.status.success(),"{}\n{}",String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
            return;
        }
        use windows_sys::Win32::System::Memory::{VirtualAlloc,VirtualFree,MEM_COMMIT,MEM_RESERVE,MEM_RELEASE,PAGE_READWRITE};
        notify::enable(false);
        let size=crate::watch::PAGE;
        let memory=unsafe {VirtualAlloc(std::ptr::null(),size,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE)};
        assert!(!memory.is_null());
        let start=memory as u64;
        let mut h=std::ptr::null();
        assert_eq!(create(HeapDesc {kind:VIEWS_KIND,count:(size/32) as u32,flags:SHADER_VISIBLE,nodes:1},
            Placement {address:start,size:size as u64},&mut h),S_OK);
        let notes=heap(h).notes.unwrap();
        let half=(size/2) as u64;
        assert!(!split_main_heap_exact(start,half,half-32));
        assert_eq!(notes.hook.limit(),size/32);
        assert!(split_main_heap_exact(start,half,half));
        assert_eq!(notes.hook.limit(),size/64);
        assert!(!split_main_heap_exact(start,half-32,half+32));
        assert_eq!(notes.hook.limit(),size/64);
        assert!(split_main_heap_exact(start,half,half));
        release(h);
        assert_ne!(unsafe {VirtualFree(memory,0,MEM_RELEASE)},0);
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        let captured = record_at(s0).unwrap();
        // The exact captured record decodes independently of a later
        // rewrite of the title descriptor slot.
        create_cbv(null, &[0x2000, 1, 128, 0], s0);
        assert_eq!(view_record(captured), Some(View::Constant(0x1_0000_1000, 256)));
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_2000, 128)));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    #[test]
    fn cpu_copy73_overlapping_scatter_preserves_original_records_and_tails() {
        let null = std::ptr::null();
        let mut slots = [[0u32; 8]; 3];
        let base = slots.as_mut_ptr() as u64;
        let at = |i: u64| base + i * 32;
        for i in 0..3 {
            create_cbv(null, &[0x1000 + i * 0x100, 1, 256, 0], at(u64::from(i)));
            slots[i as usize][3..].fill(100 + i);
        }
        let original = slots;
        let src = [at(0), at(1)];
        let dst = [at(1), at(2)];
        copy(null, 2, dst.as_ptr(), std::ptr::null(), 2, src.as_ptr(), std::ptr::null(), VIEWS_KIND);
        assert_eq!(slots[0], original[0]);
        assert_eq!(slots[1], original[0]);
        assert_eq!(slots[2], original[1]);
        assert_eq!(view(at(2)), Some(View::Constant(0x1_0000_1100, 256)));
    }

    #[test]
    fn cpu_copy73_malformed_ranges_refuse_before_any_write() {
        let null = std::ptr::null();
        let mut slots = [[0u32; 8]; 2];
        let base = slots.as_mut_ptr() as u64;
        create_cbv(null, &[0x1000, 1, 256, 0], base);
        let original = slots;
        let src = [base, u64::MAX - 15];
        let dst = [base + 32, base];
        copy(null, 2, dst.as_ptr(), std::ptr::null(), 2, src.as_ptr(), std::ptr::null(), VIEWS_KIND);
        assert_eq!(slots, original);
        assert_eq!(copy_ranges_overlap(&[(base, 1)], &[(base + 32, 2)], 32), None);
        assert_eq!(copy_extent(0, 1, 32), None);
        assert_eq!(copy_ranges_overlap(&[(base, 1)], &[(base + 32, 1)], 32), Some(false));
        assert_eq!(copy_ranges_overlap(&[(base, 2)], &[(base + 32, 2)], 32), Some(true));
    }

    #[test]
    fn cpu_copy73_stale_generation_is_not_reencoded_by_copy() {
        // Use registry entries directly: synthetic object identities need
        // not be dereferenced and no native host/device is created.
        let resource = 0x73_0010usize;
        let words = views_write().entry(View::Shader(resource, None));
        let mut slots = [[0u32; 8]; 2];
        slots[0][..3].copy_from_slice(&[VIEW_TAG, words[0], words[1]]);
        let base = slots.as_mut_ptr() as u64;
        forget(resource);
        let newer = views_write().entry(View::Shader(resource, None));
        assert_ne!(words, newer);
        assert!(view_record([VIEW_TAG, words[0], words[1]]).is_none());
        copy_simple(std::ptr::null(), 1, base + 32, base, VIEWS_KIND);
        assert_eq!(slots[0], slots[1]);
        assert!(view(base + 32).is_none());
        forget(resource);
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || VIEWS.read().unwrap().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == resource).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    #[cfg(windows)]
    #[test]
    fn resource_links_counter_churn_does_not_accumulate() {
        let null = std::ptr::null();
        let release = |r: This| assert_eq!(slot::<extern "system" fn(This) -> u32>(r, 0x10)(r), 0);
        let buffer = crate::resource::test_buffer(256);
        let mut slots = [[0u32; 8]; 3];
        let at = slots.as_mut_ptr() as u64;
        // The SRV is a permanent positive control alongside transient UAVs.
        create_srv(null, buffer, null.cast(), at);
        let baseline = views_read().by_resource[&(buffer as usize)].len();
        for _ in 0..64 {
            let counter = crate::resource::test_buffer(256);
            create_uav(null, buffer, counter, null.cast(), at + 32);
            copy_simple(null, 1, at + 64, at + 32, VIEWS_KIND);
            assert_eq!(view(at + 64), Some(View::Unordered(buffer as usize, counter as usize, None)));
            assert_eq!(views_read().by_resource[&(buffer as usize)].len(), baseline + 1);
            release(counter);
            assert_eq!(view(at + 32), None);
            assert_eq!(view(at + 64), None);
            assert_eq!(view(at), Some(View::Shader(buffer as usize, None)));
            assert_eq!(views_read().by_resource[&(buffer as usize)].len(), baseline,
                "counter release must unlink the dead UAV from the surviving buffer");
        }
        release(buffer);
        assert_eq!(view(at), None);
    }

    #[cfg(windows)]
    #[test]
    fn resource_links_same_resource_is_indexed_once() {
        let null = std::ptr::null();
        let buffer = crate::resource::test_buffer(256);
        let mut record = [0u32; 8];
        let at = record.as_mut_ptr() as u64;
        create_uav(null, buffer, buffer, null.cast(), at);
        assert_eq!(view(at), Some(View::Unordered(buffer as usize, buffer as usize, None)));
        assert_eq!(views_read().by_resource[&(buffer as usize)].len(), 1,
            "the resource and its counter may name the same object");
        assert_eq!(slot::<extern "system" fn(This) -> u32>(buffer, 0x10)(buffer), 0);
        assert_eq!(view(at), None);
    }

    #[cfg(windows)]
    #[test]
    fn resource_links_release_primary_preserves_other_views() {
        let null = std::ptr::null();
        let release = |r: This| assert_eq!(slot::<extern "system" fn(This) -> u32>(r, 0x10)(r), 0);
        let a = crate::resource::test_buffer(256);
        let b = crate::resource::test_buffer(256);
        let c = crate::resource::test_buffer(256);
        let mut slots = [[0u32; 8]; 3];
        let at = slots.as_mut_ptr() as u64;
        create_uav(null, a, b, null.cast(), at);
        create_uav(null, c, b, null.cast(), at + 32);
        release(a);
        assert_eq!(view(at), None);
        assert_eq!(view(at + 32), Some(View::Unordered(c as usize, b as usize, None)));
        assert_eq!(views_read().by_resource[&(b as usize)].len(), 1,
            "primary release must remove only its own reverse link");
        create_srv(null, c, null.cast(), at + 64);
        release(b);
        assert_eq!(view(at + 32), None);
        assert_eq!(view(at + 64), Some(View::Shader(c as usize, None)));
        assert_eq!(views_read().by_resource[&(c as usize)].len(), 1);
        release(c);
        assert_eq!(view(at + 64), None);
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }
}
