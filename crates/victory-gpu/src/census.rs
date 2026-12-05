//! Diagnostics: a census of what the title calls on the layer's command lists and device
//! (`VICTORY_CALL_CENSUS=1`, read once, before the title runs).
//!
//! Answers the runtime questions of `docs/rhi-map.md` 8.8: which slots the title really calls and from where (the
//! return address, as an offset in the title's image), which root signatures it sets on lists and what the header
//! tables of the list hold, and where the lists of the title's per-context pool come from.
//!
//! How: with the switch on, the function tables of the device and of every list made afterwards are copies whose
//! entries are small machine-code stubs ([`assemble`]), one per slot. A stub saves the argument registers, calls
//! [`note`] with (slot id, return address, `this`, first argument), restores them and jumps to the layer's method,
//! so the method sees the title's own arguments and return address and the call costs a function call and a hash
//! map increment (no stack walk). With the switch unset nothing is instrumented: the tables are the plain static
//! ones and a call costs nothing; list creation reads one flag.
//!
//! Counts are kept per thread (a map of (slot id, caller offset) to a count behind a mutex only the logging thread
//! ever contends for) and merged every ~5 s, when [`log`] runs with the other summary lines.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};

/// A caller outside the title's image.
pub(crate) const OUTSIDE: u32 = u32::MAX;
/// Id of a slot: bits 8-15 name the table (0 device, 1 list, 2 newer list), bits 0-7 the slot's index.
pub(crate) const DEVICE: u16 = 0;
pub(crate) const LIST: u16 = 1;
pub(crate) const LIST_NEWER: u16 = 2;
/// Where the title keeps the pointer to its per-context list pool (offset in the image, rhi-map 8.6).
const POOL_RVA: usize = 0x75E_7360;
const POOL_ENTRIES: usize = 512;

static ON: AtomicBool = AtomicBool::new(false);
static BASE: AtomicUsize = AtomicUsize::new(0);
static SIZE: AtomicUsize = AtomicUsize::new(0);

/// Is the census running?
pub(crate) fn on() -> bool {
    ON.load(Relaxed)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn id(table: u16, index: usize) -> u16 {
    table << 8 | index as u16
}

// ---------------------------------------------------------------------------------------------------------------
// Aggregation (pure)

/// Counts per (slot id, caller offset).
#[derive(Default, Clone, Debug)]
pub(crate) struct Tally {
    by: HashMap<(u16, u32), u64>,
}

impl Tally {
    pub(crate) fn add(&mut self, id: u16, rva: u32, n: u64) {
        *self.by.entry((id, rva)).or_insert(0) += n;
    }

    /// Moves everything of `other` into `self`.
    pub(crate) fn merge_from(&mut self, other: &mut Tally) {
        for (k, n) in other.by.drain() {
            *self.by.entry(k).or_insert(0) += n;
        }
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.by.is_empty()
    }

    pub(crate) fn total_of(&self, id: u16) -> u64 {
        self.by.iter().filter(|((i, _), _)| *i == id).map(|(_, n)| n).sum()
    }

    /// Per slot totals, the most called first.
    pub(crate) fn slot_totals(&self) -> Vec<(u16, u64)> {
        let mut m: BTreeMap<u16, u64> = BTreeMap::new();
        for ((i, _), n) in &self.by {
            *m.entry(*i).or_insert(0) += n;
        }
        let mut v: Vec<_> = m.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    }

    /// The `n` most frequent (slot, caller) pairs, ties by slot and caller.
    pub(crate) fn top(&self, n: usize) -> Vec<(u16, u32, u64)> {
        let mut v: Vec<_> = self.by.iter().map(|(&(i, r), &c)| (i, r, c)).collect();
        v.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
        v.truncate(n);
        v
    }

    /// The `n` most frequent callers of one slot.
    pub(crate) fn callers_of(&self, id: u16, n: usize) -> Vec<(u32, u64)> {
        let mut v: Vec<_> = self.by.iter().filter(|((i, _), _)| *i == id).map(|((_, r), &c)| (*r, c)).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(n);
        v
    }
}

fn rva_text(rva: u32) -> String {
    if rva == OUTSIDE { "outside the image".to_string() } else { format!("{rva:#x}") }
}

// ---------------------------------------------------------------------------------------------------------------
// Names

const DEVICE_NAMES: &[(usize, &str)] = &[
    (0, "QueryInterface"),
    (7, "GetNodeCount"),
    (8, "CreateCommandQueue"),
    (9, "CreateCommandAllocator"),
    (10, "CreateGraphicsPipelineState"),
    (11, "CreateComputePipelineState"),
    (12, "CreateCommandList"),
    (13, "CheckFeatureSupport"),
    (14, "CreateDescriptorHeap"),
    (15, "GetDescriptorHandleIncrementSize"),
    (16, "CreateRootSignature"),
    (17, "CreateConstantBufferView"),
    (18, "CreateShaderResourceView"),
    (19, "CreateUnorderedAccessView"),
    (20, "CreateRenderTargetView"),
    (21, "CreateDepthStencilView"),
    (22, "CreateSampler"),
    (23, "CopyDescriptors"),
    (24, "CopyDescriptorsSimple"),
    (25, "GetResourceAllocationInfo"),
    (26, "GetCustomHeapProperties"),
    (27, "CreateCommittedResource"),
    (28, "CreateHeap"),
    (29, "CreatePlacedResource"),
    (36, "CreateFence"),
    (37, "GetDeviceRemovedReason"),
    (38, "GetCopyableFootprints"),
    (39, "CreateQueryHeap"),
    (41, "CreateCommandSignature"),
    (48, "CreateCommandQueueX"),
    (57, "unknown_pipeline_1c8"),
    (61, "CreateSamplerX"),
    (62, "CreateComputePipelineStateX"),
    (67, "unknown_pipeline_218"),
    (69, "ignored debug error filter"),
    (70, "CreatePlacedShaderResourceView"),
    (71, "CreatePlacedUnorderedAccessView"),
    (73, "CreateCommandListX"),
    (74, "RegisterPagePool"),
    (75, "UnregisterPagePool"),
    (76, "CreateCommittedResourceX"),
    (78, "SetFrameInterval"),
    (79, "ScheduleFrame"),
    (80, "WaitFrame"),
    (81, "FrameStatistics"),
    (86, "CreatePipelineStateFromStream"),
    (108, "GetResourceAllocationInfo2"),
    (127, "CreateCommittedResource3"),
    (133, "CreateResourceAtAddress"),
];

/// The list methods by their index in older titles' lists (the layer's `METHODS`, `MORE_METHODS`).
const LIST_NAMES: &[(usize, &str)] = &[
    (0, "QueryInterface"),
    (7, "GetDevice"),
    (8, "GetType"),
    (9, "Close"),
    (10, "Reset"),
    (12, "DrawInstanced"),
    (13, "DrawIndexedInstanced"),
    (14, "Dispatch"),
    (15, "CopyBufferRegion"),
    (16, "CopyTextureRegion"),
    (17, "CopyResource"),
    (19, "ResolveSubresource"),
    (20, "IASetPrimitiveTopology"),
    (21, "RSSetViewports"),
    (22, "RSSetScissorRects"),
    (23, "OMSetBlendFactor"),
    (24, "OMSetStencilRef"),
    (25, "SetPipelineState"),
    (26, "ResourceBarrier"),
    (28, "BeginQuery"),
    (29, "EndQuery"),
    (30, "ResolveQueryData"),
    (32, "SetDescriptorHeaps"),
    (33, "SetComputeRootSignature"),
    (34, "SetGraphicsRootSignature"),
    (35, "SetComputeRootDescriptorTable"),
    (36, "SetGraphicsRootDescriptorTable"),
    (37, "SetComputeRoot32BitConstant"),
    (38, "SetGraphicsRoot32BitConstant"),
    (39, "SetComputeRoot32BitConstants"),
    (40, "SetGraphicsRoot32BitConstants"),
    (41, "SetComputeRootCBV"),
    (42, "SetGraphicsRootCBV"),
    (43, "SetComputeRootSRV"),
    (44, "SetGraphicsRootSRV"),
    (45, "SetComputeRootUAV"),
    (46, "SetGraphicsRootUAV"),
    (47, "IASetIndexBuffer"),
    (48, "IASetVertexBuffers"),
    (50, "OMSetRenderTargets"),
    (51, "ClearDepthStencilView"),
    (52, "ClearRenderTargetView"),
    (59, "ExecuteIndirect"),
    (60, "CopyMemory"),
    (68, "OMSetDepthBounds"),
    (69, "WriteValue32"),
    (70, "WriteValue64"),
    (71, "WaitValue32"),
    (72, "WaitValue64"),
    (73, "pixel shader depth order (ignored)"),
    (78, "DispatchX"),
    (83, "CopyTextureRegionX"),
    (84, "CopyResourceX"),
    (98, "DispatchMeshX"),
    (99, "driver hint"),
    (124, "SetShadingRate (ignored)"),
    (127, "DispatchMesh"),
    (129, "sync (top of pipe)"),
    (130, "sync (bottom of pipe)"),
    (137, "ResetX"),
];

/// What the newer layout adds (the layer's `NEWER_METHODS`), by index in the newer table.
const NEWER_ONLY: &[(usize, &str)] = &[(142, "unknown 0x470 (ignored)"), (146, "BarrierGroups"), (148, "AllocateUpload")];

/// The layer's method at `index` of the table named by `table`; `None`: nothing there (the "missing" logger).
pub(crate) fn method_name(table: u16, index: usize) -> Option<&'static str> {
    let find = |names: &'static [(usize, &'static str)], i: usize| names.iter().find(|(s, _)| *s == i).map(|(_, n)| *n);
    match table {
        DEVICE => find(DEVICE_NAMES, index),
        LIST => find(LIST_NAMES, index),
        _ => find(NEWER_ONLY, index).or_else(|| {
            // The layer's `newer_slot`: every older index from 59 up sits two later.
            if index < 59 { find(LIST_NAMES, index) } else { index.checked_sub(2).and_then(|i| find(LIST_NAMES, i)) }
        }),
    }
}

/// "list+0x108 SetComputeRootSignature" for a slot id.
pub(crate) fn slot_label(id: u16) -> String {
    let (table, index) = (id >> 8, usize::from(id & 0xFF));
    let side = if table == DEVICE { "device" } else { "list" };
    let offset = index * 8;
    match method_name(table, index) {
        Some(n) => format!("{side}+{offset:#x} {n}"),
        None => format!("{side}+{offset:#x} (not implemented: logs)"),
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The stubs

/// Bytes reserved per stub.
const STUB: usize = 160;

/// The machine code of one stub: saves rcx, rdx, r8, r9 and xmm0-3, calls `note(id, return address, rcx, rdx)`,
/// restores them and jumps to `target`. Entered with the return address at `[rsp]`; the stack stays as the title
/// left it for the method (the 0x88 bytes taken are given back before the jump).
pub(crate) fn assemble(id: u32, note: usize, target: usize) -> Vec<u8> {
    let mut c: Vec<u8> = Vec::with_capacity(STUB);
    c.extend([0x48, 0x81, 0xEC, 0x88, 0, 0, 0]); // sub rsp, 0x88
    c.extend([0x48, 0x89, 0x4C, 0x24, 0x20]); // mov [rsp+0x20], rcx
    c.extend([0x48, 0x89, 0x54, 0x24, 0x28]); // mov [rsp+0x28], rdx
    c.extend([0x4C, 0x89, 0x44, 0x24, 0x30]); // mov [rsp+0x30], r8
    c.extend([0x4C, 0x89, 0x4C, 0x24, 0x38]); // mov [rsp+0x38], r9
    for (i, modrm) in [0x44u8, 0x4C, 0x54, 0x5C].into_iter().enumerate() {
        c.extend([0xF3, 0x0F, 0x7F, modrm, 0x24, 0x40 + 0x10 * i as u8]); // movdqu [rsp+0x40+16i], xmm_i
    }
    c.extend([0x49, 0x89, 0xC8]); // mov r8, rcx   (this)
    c.extend([0x49, 0x89, 0xD1]); // mov r9, rdx   (first argument)
    c.push(0xB9); // mov ecx, id
    c.extend(id.to_le_bytes());
    c.extend([0x48, 0x8B, 0x94, 0x24, 0x88, 0, 0, 0]); // mov rdx, [rsp+0x88]  (return address)
    c.extend([0x48, 0xB8]); // mov rax, note
    c.extend((note as u64).to_le_bytes());
    c.extend([0xFF, 0xD0]); // call rax
    c.extend([0x48, 0x8B, 0x4C, 0x24, 0x20]); // mov rcx, [rsp+0x20]
    c.extend([0x48, 0x8B, 0x54, 0x24, 0x28]); // mov rdx, [rsp+0x28]
    c.extend([0x4C, 0x8B, 0x44, 0x24, 0x30]); // mov r8, [rsp+0x30]
    c.extend([0x4C, 0x8B, 0x4C, 0x24, 0x38]); // mov r9, [rsp+0x38]
    for (i, modrm) in [0x44u8, 0x4C, 0x54, 0x5C].into_iter().enumerate() {
        c.extend([0xF3, 0x0F, 0x6F, modrm, 0x24, 0x40 + 0x10 * i as u8]); // movdqu xmm_i, [rsp+0x40+16i]
    }
    c.extend([0x48, 0x81, 0xC4, 0x88, 0, 0, 0]); // add rsp, 0x88
    c.extend([0x48, 0xB8]); // mov rax, target
    c.extend((target as u64).to_le_bytes());
    c.extend([0xFF, 0xE0]); // jmp rax
    assert!(c.len() <= STUB);
    c
}

/// A copy of `source` whose entries are stubs that count (leaked: tables live as long as the process). Entries of
/// `source` that are null stay null. `table` is the id's table part.
pub(crate) fn instrument(source: &[*const (); 160], table: u16) -> *const *const () {
    // SAFETY: a fresh read-write-execute region; the stubs are written before anything points at them.
    let code = unsafe {
        VirtualAlloc(std::ptr::null(), STUB * source.len(), MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
    }
    .cast::<u8>();
    assert!(!code.is_null(), "no memory for the census stubs");
    let mut out: Vec<*const ()> = Vec::with_capacity(source.len());
    for (i, &target) in source.iter().enumerate() {
        if target.is_null() {
            out.push(target);
            continue;
        }
        let bytes = assemble(u32::from(id(table, i)), note as *const () as usize, target as usize);
        // SAFETY: inside the region: slot `i` owns `STUB` bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), code.add(i * STUB), bytes.len()) };
        out.push(code.wrapping_add(i * STUB).cast());
    }
    // SAFETY: flushes what was just written.
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            code.cast(),
            STUB * source.len(),
        )
    };
    Box::leak(out.into_boxed_slice()).as_ptr()
}

// ---------------------------------------------------------------------------------------------------------------
// Per-thread recording

struct Local {
    tally: Arc<Mutex<Tally>>,
    /// Root signatures this thread has set (graphics: false, compute: true), so that the global book is asked once.
    seen_roots: RefCell<HashSet<(bool, usize)>>,
    /// A root signature just set for the first time anywhere: the list's header tables are read at the next call.
    pending: Cell<Option<(usize, usize, bool)>>,
    /// Slot and caller of the last list creation call on this thread.
    last_create: Cell<Option<(u16, u32)>>,
}

static REGISTRY: Mutex<Vec<Arc<Mutex<Tally>>>> = Mutex::new(Vec::new());

thread_local! {
    static LOCAL: Local = {
        let tally = Arc::new(Mutex::new(Tally::default()));
        lock(&REGISTRY).push(tally.clone());
        Local {
            tally,
            seen_roots: RefCell::new(HashSet::new()),
            pending: Cell::new(None),
            last_create: Cell::new(None),
        }
    };
}

fn rva_of(address: usize) -> u32 {
    let (base, size) = (BASE.load(Relaxed), SIZE.load(Relaxed));
    let off = address.wrapping_sub(base);
    if off < size && off < OUTSIDE as usize { off as u32 } else { OUTSIDE }
}

/// Called by the stubs: `(slot id, the title's return address, this, the call's first argument)`.
pub(crate) extern "system" fn note(id: u32, ret: usize, this: usize, arg: usize) {
    let id = id as u16;
    let rva = rva_of(ret);
    let _ = LOCAL.try_with(|l| {
        if let Some((list, rs, compute)) = l.pending.take() {
            dump_root(list, rs, compute);
        }
        lock(&l.tally).add(id, rva, 1);
        let (table, index) = (id >> 8, usize::from(id & 0xFF));
        if table != DEVICE && (index == 33 || index == 34) {
            let compute = index == 33;
            if l.seen_roots.borrow_mut().insert((compute, arg)) && new_root(compute, arg) {
                l.pending.set(Some((this, arg, compute)));
            }
        } else if table == DEVICE && (index == 12 || index == 73) {
            l.last_create.set(Some((id, rva)));
        }
    });
}

/// Moves every thread's counts into one tally.
fn drain_all() -> Tally {
    let mut all = Tally::default();
    let mut registry = lock(&REGISTRY);
    for t in registry.iter() {
        all.merge_from(&mut lock(t));
    }
    // Threads that have ended hold the only other reference.
    registry.retain(|t| Arc::strong_count(t) > 1);
    all
}

// ---------------------------------------------------------------------------------------------------------------
// Root signatures

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Param {
    /// 0 table, 1 constants, 2 CBV, 3 SRV, 4 UAV.
    pub ty: u32,
    pub visibility: u32,
    /// Ranges of a table, 32-bit values of constants.
    pub n: u32,
}

impl Param {
    fn text(&self) -> String {
        match self.ty {
            0 => format!("table({})", self.n),
            1 => format!("consts({})", self.n),
            2 => "CBV".into(),
            3 => "SRV".into(),
            4 => "UAV".into(),
            t => format!("type{t}"),
        }
    }
}

/// The parameters of a serialized root signature (version 1.0 or 1.1 blob: six header dwords, then per parameter
/// type, visibility and the payload's offset). `None` if the blob is not that.
pub(crate) fn parse_root(blob: &[u8]) -> Option<Vec<Param>> {
    let dw = |at: usize| blob.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let version = dw(0)?;
    if !(1..=2).contains(&version) {
        return None;
    }
    let (count, offset) = (dw(4)? as usize, dw(8)? as usize);
    if count > 128 {
        return None;
    }
    let mut v = Vec::with_capacity(count);
    for i in 0..count {
        let at = offset.checked_add(i * 12)?;
        let (ty, visibility, payload) = (dw(at)?, dw(at + 4)?, dw(at + 8)? as usize);
        let n = match ty {
            0 => dw(payload)?,
            1 => dw(payload + 8)?,
            2..=4 => 0,
            _ => return None,
        };
        v.push(Param { ty, visibility, n });
    }
    Some(v)
}

#[derive(Default)]
struct RootBook {
    /// Root signature objects the layer made (by address) and their parameters (none: not understood).
    made: HashMap<usize, Option<Vec<Param>>>,
    /// Distinct objects set on a list: (compute, object).
    set: HashSet<(bool, usize)>,
    /// How many had each parameter layout.
    layouts: HashMap<Vec<Param>, usize>,
    /// The first dump's explanation was printed.
    explained: bool,
}

static ROOTS: Mutex<Option<RootBook>> = Mutex::new(None);

fn with_roots<R>(f: impl FnOnce(&mut RootBook) -> R) -> R {
    f(lock(&ROOTS).get_or_insert_with(RootBook::default))
}

/// Called from `root::create` once the object exists.
pub(crate) fn root_created(object: usize, blob: &[u8]) {
    if on() {
        let params = parse_root(blob);
        with_roots(|b| b.made.insert(object, params));
    }
}

/// Is this the first time anywhere that `object` is set (`compute`: on a compute slot)?
fn new_root(compute: bool, object: usize) -> bool {
    with_roots(|b| b.set.insert((compute, object)))
}

/// Logs once per distinct root signature: its parameters, what the layer's list holds in the header tables the title
/// reads (`list + 0x144 + 4 i` graphics, `list + 0x344 + 4 i` compute), and what an inline path would need.
fn dump_root(list: usize, object: usize, compute: bool) {
    let base = if compute { 0x344 } else { 0x144 };
    let params = with_roots(|b| b.made.get(&object).cloned());
    let n = params.as_ref().and_then(|p| p.as_ref()).map_or(8, Vec::len).min(128);
    // SAFETY: `list` is one of the layer's lists (0x560+ bytes) that the title just passed to a list method.
    let headers: Vec<u32> = (0..n).map(|i| unsafe { ((list + base + 4 * i) as *const u32).read_unaligned() }).collect();
    // SAFETY: the same list; the whole table, to see if anything at all is written there.
    let any_nonzero = (0..128).any(|i| unsafe { ((list + base + 4 * i) as *const u32).read_unaligned() } != 0);
    let (distinct, first) = with_roots(|b| {
        if let Some(Some(p)) = b.made.get(&object) {
            *b.layouts.entry(p.clone()).or_insert(0) += 1;
        }
        (b.set.len(), !std::mem::replace(&mut b.explained, true))
    });
    let what = match &params {
        Some(Some(p)) => p.iter().enumerate().map(|(i, x)| format!("{i}:{}", x.text())).collect::<Vec<_>>().join(" "),
        Some(None) => "(blob not in the 1.0/1.1 layout)".into(),
        None => "(not made by the layer's CreateRootSignature)".into(),
    };
    tracing::info!(
        "call census, root signature {object:#x} set on a {} slot (distinct so far: {distinct}): parameters {what}; the layer's \
         header dwords at list+{base:#x}.. for them: {} ({})",
        if compute { "compute (0x108)" } else { "graphics (0x110)" },
        headers.iter().map(|h| format!("{h:#x}")).collect::<Vec<_>>().join(" "),
        if any_nonzero { "something is written in the table" } else { "the whole 128-dword table is zero: the layer writes nothing" },
    );
    if first {
        tracing::info!(
            "call census, an inline path needs one header dword per root parameter, written when the root signature is set \
             (the title reads list+0x144+4i graphics, list+0x344+4i compute; below 0x40000000 it sets the state flag and \
             writes the header as it is): a descriptor table the set-table packet header (8 B with the 32-bit address), \
             consts(n) the constants header (the title adds (n-1)<<16, graphics also 0x100/0x200/0x300 for n 2/4/other), \
             SRV and UAV the 12 B address packet header (graphics +0x100); the real values are the runtime's and are not \
             known from the layer (it keeps none)"
        );
    }
}

// ---------------------------------------------------------------------------------------------------------------
// List creation and the title's pool

static LISTS: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
static CREATED: Mutex<Option<Tally>> = Mutex::new(None);

/// A list was handed to the title by `CreateCommandList` / `CreateCommandListX`.
pub(crate) fn list_created(list: usize) {
    if !on() {
        return;
    }
    let by = LOCAL.try_with(|l| l.last_create.take()).ok().flatten();
    lock(&LISTS).get_or_insert_with(HashSet::new).insert(list);
    let (i, rva) = by.unwrap_or((0xFFFF, OUTSIDE));
    lock(&CREATED).get_or_insert_with(Tally::default).add(i, rva, 1);
}

fn read_process<T: Copy + Default>(address: usize, count: usize) -> Option<Vec<T>> {
    let mut v = vec![T::default(); count];
    let mut got = 0usize;
    // SAFETY: reads this process's memory into `v`; a bad address fails instead of faulting.
    let ok = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            address as *const _,
            v.as_mut_ptr().cast(),
            count * size_of::<T>(),
            &mut got,
        )
    };
    (ok != 0 && got == count * size_of::<T>()).then_some(v)
}

/// How the title's list pool relates to the lists the layer made: as an array of lists, and as an array of objects
/// that hold a list at `+0x48`.
fn pool_report() -> String {
    let base = BASE.load(Relaxed);
    if base == 0 || POOL_RVA + 8 > SIZE.load(Relaxed) {
        return "pool address outside the image".into();
    }
    let lists = lock(&LISTS).clone().unwrap_or_default();
    let Some(&[pointer]) = read_process::<u64>(base + POOL_RVA, 1).as_deref() else {
        return "pool pointer unreadable".into();
    };
    let mut out = format!("[{POOL_RVA:#x}] = {pointer:#x}");
    for (label, at) in [("the pointer's target", pointer as usize), ("the slot itself", base + POOL_RVA)] {
        let Some(entries) = (at != 0).then(|| read_process::<u64>(at, POOL_ENTRIES)).flatten() else {
            let _ = write!(out, "; {label} not readable as {POOL_ENTRIES} qwords");
            continue;
        };
        let nonzero = entries.iter().filter(|&&e| e != 0).count();
        let direct = entries.iter().filter(|&&e| lists.contains(&(e as usize))).count();
        let inside = entries
            .iter()
            .filter(|&&e| e != 0)
            .filter(|&&e| read_process::<u64>(e as usize + 0x48, 1).is_some_and(|v| lists.contains(&(v[0] as usize))))
            .count();
        let _ = write!(
            out,
            "; {label} as {POOL_ENTRIES} qwords: {nonzero} non-zero, {direct} are layer lists, {inside} hold a layer list at +0x48"
        );
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// Start and the log

static TOTAL: Mutex<Option<Tally>> = Mutex::new(None);
static TABLES: [OnceLock<usize>; 4] = [const { OnceLock::new() }; 4];

/// Switches the census on when `VICTORY_CALL_CENSUS=1`: remembers the title's image and puts the stubs into the
/// device's table. Called before the title runs.
pub fn init(base: usize, size: usize) {
    if !std::env::var_os("VICTORY_CALL_CENSUS").is_some_and(|v| v == "1") {
        return;
    }
    BASE.store(base, Relaxed);
    SIZE.store(size, Relaxed);
    crate::device::census_hook(|source| instrument(source, DEVICE));
    ON.store(true, Relaxed);
    tracing::info!(
        "call census on (VICTORY_CALL_CENSUS=1): the device's and every list's methods count calls by caller offset \
         in the title's image ({base:#x}, {size:#x} bytes); lines every ~5 s"
    );
}

/// The function table a new list gets: the stubs' when the census is on, else none (the plain static table).
pub(crate) fn list_table(newer: bool, thin: bool) -> Option<*const *const ()> {
    if !on() {
        return None;
    }
    let n = usize::from(newer) * 2 + usize::from(thin);
    let t = TABLES[n].get_or_init(|| {
        instrument(crate::list::census_source(newer, thin), if newer { LIST_NEWER } else { LIST }) as usize
    });
    Some(*t as *const *const ())
}

/// The lines for the last interval of `frames` frames: all slots, the top `top` pairs, and the slots the rhi-map
/// asks about. Pure.
pub(crate) fn lines(interval: &Tally, total: &Tally, frames: f64, newer: bool, top: usize) -> Vec<String> {
    let frames = frames.max(1.0);
    let mut out = Vec::new();
    let slots = interval.slot_totals();
    out.push(format!(
        "call census, {frames:.0} frames, list layout {} ({} slots with calls); per slot per frame: {}",
        if newer { "newer (slots from 0x1D8 are +0x10 against the older offsets)" } else { "older" },
        slots.len(),
        slots
            .iter()
            .map(|&(i, n)| format!("{} {:.2}", slot_label(i), n as f64 / frames))
            .collect::<Vec<_>>()
            .join("; ")
    ));
    let pairs = interval.top(top);
    for chunk in pairs.chunks(6) {
        out.push(format!(
            "call census, top (slot, caller offset, per frame): {}",
            chunk
                .iter()
                .map(|&(i, r, n)| format!("{} @ {} {:.2}", slot_label(i), rva_text(r), n as f64 / frames))
                .collect::<Vec<_>>()
                .join("; ")
        ));
    }
    let table = if newer { LIST_NEWER } else { LIST };
    let watched: [usize; 8] = [0x70, 0x80, 0x88, 0x98, 0x108, 0x110, 0x3F8, 0x400];
    let mut w = Vec::new();
    for off in watched {
        let i = id(table, off / 8);
        let callers = total.callers_of(i, 4);
        w.push(format!(
            "{}: {:.2}/frame, {} since the start{}",
            slot_label(i),
            interval.total_of(i) as f64 / frames,
            total.total_of(i),
            if callers.is_empty() {
                String::new()
            } else {
                format!(
                    " (from {})",
                    callers.iter().map(|&(r, n)| format!("{} x{n}", rva_text(r))).collect::<Vec<_>>().join(", ")
                )
            }
        ));
    }
    out.push(format!("call census, watched slots: {}", w.join("; ")));
    out
}

/// Merges the threads' counts and logs the census (called with the other summary lines, every ~5 s).
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let interval = drain_all();
    {
        let mut total = lock(&TOTAL);
        total.get_or_insert_with(Tally::default).merge_from(&mut interval.clone());
    }
    let total = lock(&TOTAL).clone().unwrap_or_default();
    for line in lines(&interval, &total, frames, crate::device::newer(), 60) {
        tracing::info!("{line}");
    }
    let (made, set_compute, set_graphics, layouts) = with_roots(|b| {
        (
            b.made.len(),
            b.set.iter().filter(|(c, _)| *c).count(),
            b.set.iter().filter(|(c, _)| !*c).count(),
            b.layouts.len(),
        )
    });
    tracing::info!(
        "call census, root signatures: {made} made by the layer, {set_compute} distinct set on compute (0x108), \
         {set_graphics} on graphics (0x110), {layouts} distinct parameter layouts among them"
    );
    let created = lock(&CREATED).clone().unwrap_or_default();
    let n = created.by.values().sum::<u64>();
    tracing::info!(
        "call census, lists handed out so far: {n}, by (call, caller): {}; the title's pool: {}",
        created
            .top(8)
            .iter()
            .map(|&(i, r, c)| format!("{} @ {} x{c}", if i == 0xFFFF { "(unknown)".into() } else { slot_label(i) }, rva_text(r)))
            .collect::<Vec<_>>()
            .join("; "),
        pool_report()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tallies_merge_and_rank() {
        let mut a = Tally::default();
        let mut b = Tally::default();
        a.add(0x101, 0x10, 3);
        a.add(0x101, 0x20, 1);
        a.add(0x102, 0x10, 2);
        b.add(0x101, 0x10, 4);
        b.add(0x103, OUTSIDE, 9);
        a.merge_from(&mut b);
        assert!(b.is_empty());
        assert_eq!(a.total_of(0x101), 8);
        assert_eq!(a.slot_totals(), vec![(0x103, 9), (0x101, 8), (0x102, 2)]);
        assert_eq!(a.top(2), vec![(0x103, OUTSIDE, 9), (0x101, 0x10, 7)]);
        assert_eq!(a.callers_of(0x101, 5), vec![(0x10, 7), (0x20, 1)]);
        assert_eq!(a.callers_of(0x777, 5), vec![]);
    }

    #[test]
    fn names_follow_the_layer_layout() {
        // 0x1E8 is ExecuteIndirect in the newer layout, 0x1D8 in the older one.
        assert_eq!(method_name(LIST_NEWER, 0x1E8 / 8), Some("ExecuteIndirect"));
        assert_eq!(method_name(LIST, 0x1D8 / 8), Some("ExecuteIndirect"));
        assert_eq!(method_name(LIST_NEWER, 0x3F0 / 8), Some("SetShadingRate (ignored)"));
        assert_eq!(method_name(LIST_NEWER, 0x3F8 / 8), None);
        assert_eq!(method_name(LIST_NEWER, 0x408 / 8), Some("DispatchMesh"));
        assert_eq!(method_name(LIST_NEWER, 0x490 / 8), Some("BarrierGroups"));
        assert_eq!(method_name(LIST, 0x70 / 8), Some("Dispatch"));
        assert_eq!(method_name(DEVICE, 0x60 / 8), Some("CreateCommandList"));
        assert!(slot_label(id(LIST_NEWER, 0x110 / 8)).starts_with("list+0x110 SetGraphicsRootSignature"));
        assert!(slot_label(id(LIST_NEWER, 0x400 / 8)).contains("not implemented"));
    }

    #[test]
    fn lines_report_watched_slots_even_when_silent() {
        let mut interval = Tally::default();
        interval.add(id(LIST_NEWER, 0x110 / 8), 0x32520, 100);
        interval.add(id(LIST_NEWER, 0x1E8 / 8), 0x248D000, 10);
        let l = lines(&interval, &interval, 10.0, true, 60);
        let all = l.join("\n");
        assert!(all.contains("list+0x110 SetGraphicsRootSignature @ 0x32520 10.00"), "{all}");
        assert!(all.contains("list+0x70 Dispatch: 0.00/frame, 0 since the start"), "{all}");
        assert!(all.contains("list+0x400 (not implemented: logs): 0.00/frame"), "{all}");
        assert!(all.contains("(from 0x32520 x100)"), "{all}");
    }

    #[test]
    fn root_blobs_parse() {
        // header: version 2, 3 params at 24, 0 samplers; params {table, vis 0, payload}, {consts}, {SRV}
        let mut b = Vec::new();
        for v in [2u32, 3, 24, 0, 60, 0] {
            b.extend(v.to_le_bytes());
        }
        // params at 24: three of 12 bytes, payloads after at 60
        for (ty, payload) in [(0u32, 60u32), (1, 68), (3, 80)] {
            b.extend([ty, 0, payload].iter().flat_map(|v| v.to_le_bytes()));
        }
        assert_eq!(b.len(), 60);
        b.extend([2u32, 0].iter().flat_map(|v| v.to_le_bytes())); // table: 2 ranges at 0
        b.extend([0u32, 0, 12, 0].iter().flat_map(|v| v.to_le_bytes())); // constants: register 0, space 0, 12 values
        b.extend([5u32, 0, 0].iter().flat_map(|v| v.to_le_bytes())); // SRV
        let p = parse_root(&b).unwrap();
        assert_eq!(p.iter().map(|x| (x.ty, x.n)).collect::<Vec<_>>(), vec![(0, 2), (1, 12), (3, 0)]);
        assert!(parse_root(&b[..30]).is_none());
        assert!(parse_root(&[9, 0, 0, 0]).is_none());
        assert_eq!(p[1].text(), "consts(12)");
    }

    #[test]
    fn threads_are_merged() {
        const TEST_ID: u32 = 0x7F05;
        let threads: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..250 {
                        note(TEST_ID, 0x1, 0, 0);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let all = drain_all();
        assert_eq!(all.total_of(TEST_ID as u16), 1000);
        // ended threads no longer hold registry entries
        assert!(drain_all().total_of(TEST_ID as u16) == 0);
    }

    extern "system" fn target(this: usize, a: usize, x: f32, y: f32) -> f32 {
        this as f32 + a as f32 + x * 2.0 + y
    }

    #[test]
    fn a_stub_counts_and_passes_everything_through() {
        let mut source = [std::ptr::null::<()>(); 160];
        source[3] = target as *const ();
        let table = instrument(&source, 0x7F);
        // SAFETY: slot 3 holds a stub for `target`.
        let f = unsafe { std::mem::transmute::<*const (), extern "system" fn(usize, usize, f32, f32) -> f32>(*table.add(3)) };
        assert_eq!(f(10, 20, 1.5, 0.25), 10.0 + 20.0 + 3.0 + 0.25);
        let all = drain_all();
        assert_eq!(all.total_of(id(0x7F, 3)), 1);
        // the caller is this test, outside the (unset) image
        assert_eq!(all.callers_of(id(0x7F, 3), 1), vec![(OUTSIDE, 1)]);
        // the unfilled slots stay null
        assert!(unsafe { *table.add(4) }.is_null());
    }

    /// Measures what a counted call costs; prints it (run with `--nocapture`).
    #[test]
    fn a_stub_is_cheap() {
        extern "system" fn plain(this: usize, a: usize, _x: f32, _y: f32) -> f32 {
            (this ^ a) as f32
        }
        let mut source = [std::ptr::null::<()>(); 160];
        source[0] = plain as *const ();
        let table = instrument(&source, 0x7E);
        // SAFETY: slot 0 is a stub for `plain`.
        let stub = unsafe { std::mem::transmute::<*const (), extern "system" fn(usize, usize, f32, f32) -> f32>(*table) };
        let direct: extern "system" fn(usize, usize, f32, f32) -> f32 = std::hint::black_box(plain);
        const N: u32 = 2_000_000;
        let time = |f: extern "system" fn(usize, usize, f32, f32) -> f32| {
            let t = std::time::Instant::now();
            let mut s = 0.0;
            for i in 0..N {
                s += f(std::hint::black_box(i as usize), 3, 0.0, 0.0);
            }
            std::hint::black_box(s);
            t.elapsed().as_nanos() as f64 / f64::from(N)
        };
        let (a, b) = (time(direct), time(stub));
        println!("call census: {a:.1} ns a plain call, {b:.1} ns through a counting stub");
        assert!(b < 2_000.0);
        drain_all();
    }
}
