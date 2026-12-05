//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at % 4 == 0 && len % 4 == 0
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    reusable: bool,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);
static SPARE_BYTES: AtomicU64 = AtomicU64::new(0);
static KEEP_LIMIT: AtomicU64 = AtomicU64::new(u64::MAX);

impl Memory {
    fn new(buffer: ID3D12Resource, data: *mut u8, size: u64, reusable: bool) -> Self {
        LIVE_BYTES.fetch_add(size, Ordering::Relaxed);
        Self { buffer, data: data as usize, size, reusable }
    }
}

impl Drop for Memory {
    fn drop(&mut self) { LIVE_BYTES.fetch_sub(self.size, Ordering::Relaxed); }
}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    let base = if on_card() { 256 << 20 } else { 768 << 20 };
    base.min(KEEP_LIMIT.load(Ordering::Relaxed))
}

fn adaptive_pressure() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HYDRA_SEND_PRESSURE").is_some_and(|v| v == "1"))
}

/// Soft cache retention only. Never interpret free logical buffer space
/// as additional physical budget for a required allocation.
fn pressure_keep(base: u64, local: bool, headroom: Option<u64>, memory: Option<[u64; 4]>, pressure: bool) -> u64 {
    const MIB: u64 = 1 << 20;
    let mut cap = base;
    if let Some(room) = headroom {
        cap = cap.min(if room < 1536 * MIB { 0 } else { room / 16 });
    }
    if pressure { cap = cap.min(64 * MIB); }
    if let Some([local_budget, local_used, shared_budget, shared_used]) = memory {
        if local && local_budget != 0 {
            cap = cap.min(local_budget.saturating_sub(local_used) / 4);
        }
        // Local GPU_UPLOAD can fall back to an ordinary upload; unknown
        // segments do not establish physical headroom.
        if shared_budget != 0 {
            cap = cap.min(shared_budget.saturating_sub(shared_used) / 4);
        }
    }
    cap / MIB * MIB
}

pub(super) fn budget_tick(memory: Option<[u64; 4]>) {
    if !adaptive_pressure() { return; }
    let base = if on_card() { 256 << 20 } else { 768 << 20 };
    let cap = pressure_keep(base, on_card(), crate::residency::headroom(), memory, crate::residency::pressured());
    KEEP_LIMIT.store(cap, Ordering::Relaxed);
    trim_completed(cap);
}

pub(super) fn memory_stats() -> [u64; 3] {
    [LIVE_BYTES.load(Ordering::Relaxed), SPARE_BYTES.load(Ordering::Relaxed), kept()]
}

fn trim_completed(cap: u64) {
    let retired = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        trim_spare_locked(&mut spare, cap)
    };
    // No native resource release under the spare mutex.
    let changed = !retired.is_empty();
    drop(retired);
    if changed { crate::residency::note_host_commit_changed(); }
}

/// Required recovery may release already completed snapshot storage
/// without waiting behind a concurrent send allocator.
pub(super) fn trim_for_recovery() -> u64 {
    let (bytes, retired) = {
        let Ok(mut spare) = SPARE.try_lock() else { return 0; };
        let bytes = SPARE_BYTES.swap(0, Ordering::Relaxed);
        (bytes, std::mem::take(&mut *spare))
    };
    drop(retired);
    if bytes != 0 { crate::residency::note_host_commit_changed(); }
    bytes
}

fn trim_spare_locked(spare: &mut Vec<Memory>, cap: u64) -> Vec<Memory> {
    let mut bytes = SPARE_BYTES.load(Ordering::Relaxed);
    if bytes <= cap { return Vec::new(); }
    if cap == 0 {
        SPARE_BYTES.store(0, Ordering::Relaxed);
        return std::mem::take(spare);
    }
    spare.sort_unstable_by_key(|m| m.size);
    let mut retired = Vec::new();
    while bytes > cap {
        let Some(memory) = spare.pop() else { break; };
        bytes -= memory.size;
        retired.push(memory);
    }
    SPARE_BYTES.store(bytes, Ordering::Relaxed);
    retired
}

fn take_spare(size: u64) -> Option<Memory> {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i)?;
    let memory = spare.swap_remove(fit);
    SPARE_BYTES.fetch_sub(memory.size, Ordering::Relaxed);
    Some(memory)
}

#[test]
fn cpu_b103_send_retention_follows_host_and_adapter_headroom() {
    const MIB: u64 = 1 << 20;
    let base = 768 * MIB;
    assert_eq!(pressure_keep(base, false, None, None, false), base);
    assert_eq!(pressure_keep(base, false, Some(1535*MIB), None, true), 0);
    assert_eq!(pressure_keep(base, false, Some(4*1024*MIB), None, true), 64*MIB);
    for budget in [4, 8, 12, 24].map(|n| n * 1024*MIB) {
        assert_eq!(pressure_keep(256*MIB, true, None,
            Some([budget, budget-128*MIB, 0, 0]), false), 32*MIB);
        assert_eq!(pressure_keep(base, false, None,
            Some([budget, budget, 4*1024*MIB, 4*1024*MIB-256*MIB]), false), 64*MIB);
    }
    assert_eq!(pressure_keep(base, true, None, Some([1024*MIB, 2048*MIB, 0, 0]), false), 0);
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn reclaim_on_failure() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_RECLAIM").is_some_and(|v| v == "1"))
}

fn allocate_snapshot<T>(size: u64, recover: bool,
    mut allocate: impl FnMut(u64) -> Option<T>,
    release_completed: impl FnOnce() -> bool) -> Option<(T, u64)> {
    if size == 0 { return None; }
    let rounded = size.max(8 << 20).checked_next_power_of_two()?;
    if let Some(made) = allocate(rounded) { return Some((made, rounded)); }
    if !recover { return None; }
    let released = release_completed();
    if !released && rounded == size { return None; }
    Some((allocate(size)?, size))
}

#[test]
fn cpu_b95_upload_retry_releases_only_after_failure_and_is_bounded() {
    use std::cell::{Cell, RefCell};
    let requested = 9 << 20;
    let calls = RefCell::new(Vec::new());
    let released = Cell::new(false);
    let result = allocate_snapshot(requested, true, |size| {
        calls.borrow_mut().push(size);
        released.get().then_some(size)
    }, || { released.set(true); true });
    assert_eq!(result, Some((requested, requested)));
    assert_eq!(*calls.borrow(), vec![16 << 20, requested]);
    let result = allocate_snapshot(8 << 20, true, |_| None::<u64>, || false);
    assert_eq!(result, None);
    assert_eq!(allocate_snapshot(requested, false, |_| None::<u64>,
        || panic!("disabled reclaim")), None);
    assert_eq!(allocate_snapshot(requested, true, Some,
        || panic!("successful initial allocation")), Some((16 << 20, 16 << 20)));
    assert_eq!(allocate_snapshot(u64::MAX, true, Some,
        || panic!("overflow")), None);
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    if let Some(memory) = take_spare(size) { return Some(memory); }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let allocate = |bytes| {
        let mapped = if on_card() { host.mapped_card_buffer(bytes, false) } else { None };
        mapped.or_else(|| host.upload_buffer(bytes))
    };
    let ((buffer, data), size) = allocate_snapshot(size, reclaim_on_failure(),
        allocate, || {
            // Only completed submissions return memory here. Release those
            // snapshots outside the mutex, before retrying the allocation.
            let retired = {
                let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
                SPARE_BYTES.store(0, Ordering::Relaxed);
                std::mem::take(&mut *spare)
            };
            let released = !retired.is_empty();
            let retired_bytes: u64 = retired.iter().map(|memory| memory.size).sum();
            drop(retired);
            tracing::debug!(retired_bytes, requested_bytes = size, "retrying a submission upload allocation");
            released
        })?;
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory::new(buffer, data, size, true))
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    if !memory.reusable || memory.size > kept() { return; }
    let retired = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        SPARE_BYTES.fetch_add(memory.size, Ordering::Relaxed);
        spare.push(memory);
        trim_spare_locked(&mut spare, kept())
    };
    drop(retired);
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)]) -> Option<Own> {
    pass(host)?;
    take_inner(host, dirty, true)
}

/// If a private CPU mirror has no persistent GPU-visible source, a
/// failed scatter/snapshot allocation may still use one compact exact
/// copy-only upload. Do not need the scatter pipeline or round to 8 MiB.
pub(super) fn take_direct(host: &Host, dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)]) -> Option<Own> {
    // Do not turn a failed scatter allocation into unbounded command recording.
    if dirty.iter().try_fold(0usize, |n, (_, ranges)| n.checked_add(ranges.len()))? > 32768 {
        return None;
    }
    take_inner(host, dirty, false)
}

fn snapshot_layout(ranges: &[(usize, usize)], at: &mut u64, scatter: bool) -> Option<Copy> {
    let mut runs = Vec::new();
    let mut words = 0u64;
    for &(a,b) in ranges {
        let len = b.checked_sub(a)?;
        if len == 0 { continue; }
        if scatter && short(a, len) {
            words = words.checked_add((len / 4) as u64)?;
        } else {
            runs.push((a, *at, len));
            *at = at.checked_add((len as u64).checked_add(15)? & !15)?;
        }
    }
    let pairs = (*at, u32::try_from(words).ok()?);
    *at = at.checked_add(words.checked_mul(8)?.checked_add(15)? & !15)?;
    Some(Copy { runs, pairs })
}

#[test]
fn cpu_b99_copy_only_snapshot_preserves_exact_dirty_ranges_without_scatter() {
    let ranges = [(0, 4), (12, 19), (32, 288)];
    let mut at = 0;
    let direct = snapshot_layout(&ranges, &mut at, false).unwrap();
    assert_eq!(direct.runs, vec![(0,0,4), (12,16,7), (32,32,256)]);
    assert_eq!(direct.pairs, (288,0));
    assert_eq!(at, 288);
    let mut at = 0;
    let scatter = snapshot_layout(&ranges, &mut at, true).unwrap();
    assert_eq!(scatter.runs, vec![(12,0,7)]);
    assert_eq!(scatter.pairs, (16,65));
    assert_eq!(at, 544);
    assert!(snapshot_layout(&[(4,3)], &mut at, false).is_none());
    let mut overflow = u64::MAX;
    assert!(snapshot_layout(&[(0,4)], &mut overflow, false).is_none());
}

fn take_inner(host: &Host, dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)], scatter: bool) -> Option<Own> {
    let began = std::time::Instant::now();
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| scatter && short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    for (shadow, ranges) in dirty {
        if ranges.iter().any(|&(a,b)| a > b || b as u64 > shadow.span().1) { return None; }
        copies.push(snapshot_layout(ranges, &mut at, scatter)?);
    }
    if at == 0 {
        return None;
    }
    let memory = if scatter { memory(host, at)? } else if let Some(memory) = take_spare(at) {
        // Even if the scatter pipeline was unavailable, completed upload
        // storage is an exact legal copy source.
        memory
    } else {
        // Only the failed required send uses this exact allocation path.
        // A bounded fresh commit check protects other required memory.
        if adaptive_pressure() { trim_completed(0); }
        let (buffer, data) = host.upload_buffer_protected_send(at)?;
        name(&buffer, || "exact required card send".into());
        Memory::new(buffer, data, at, false)
    };
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut work: Vec<(usize, &[(usize, usize)], usize)> = Vec::new();
    // Keep every CPU access pin alive through both joined worker passes.
    let mut pins = Vec::with_capacity(dirty.len());
    for ((shadow, ranges), copy) in dirty.iter().zip(&copies) {
        let access = shadow.card_data(ranges);
        let from = access.ptr() as usize;
        pins.push(access);
        moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut to = memory.data + copy.pairs.0 as usize;
        for ranges in ranges.chunks(RUNS_AT_A_TIME) {
            let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
            if words > 0 {
                work.push((from, ranges, to));
                to += words * 8;
            }
        }
    }
    let one = |i: usize| {
        let (from, ranges, to) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    crate::land::each_under(work.len(), &one);
    STATS[0].fetch_add(moves.iter().map(|m| m.2 as u64).sum(), Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.1)).sum(), Ordering::Relaxed);
    crate::shadow::copy_all(moves);
    drop(pins);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, copies })
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)],
        looked: impl Fn(&Shadow) -> bool,
    ) {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, &self.memory.buffer, from, n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, self.memory.buffer.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}
