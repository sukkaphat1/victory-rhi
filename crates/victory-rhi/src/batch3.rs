//! The third batch of shadowed functions (`VICTORY_HOOK_<NAME>=check`, or `VICTORY_HOOK_SHADOW_ALL=1`): the rest of
//! the descriptor writers that keep their state in the recording context (placed buffer views, the scratch view
//! copy, the raw constant-buffer records), the buffer barrier builder and its flush, the two compute state flushes
//! and the dispatch and indirect-dispatch wrappers that call them (rhi-map 6.3, 8.1, 8.3, 9 and 10).
//!
//! In check mode the same method as `batch2.rs`: the title's function runs (through its trampoline) with the device and list
//! call logs open (`calllog.rs`); the regions of the title's memory it may write are copied before; ours computes
//! what they must hold and what it would call, in a scratch copy and a second log; the three are compared
//! (`snap.rs`). What is new here is the list-call log (the layer's list methods note their slot and arguments: root
//! parameter index, GPU addresses and handles, the pipeline and root-signature objects, ExecuteIndirect's signature,
//! count and offset, the enhanced-barrier groups with their buffer barriers, constants with their values) and models
//! that read the memory they write through a view of the snapshot ([`Mem`]), so that a model which calls another
//! model (a wrapper that flushes first) sees what the inner one wrote.
//!
//! What a model skips (counted as skipped, not as a match): the paths that allocate or bump shared state in the
//! original, namely a table pointer that is not yet resolved (the flush then allocates a ring-resident copy of the
//! descriptors, `0x2484AA0`/`0x248CA60`), the pre-draw callback (`[ctx + 0x122C0]`, it bumps a shared counter around
//! the call), the lazy creation of a context's list (`0x188430`/`0x2474A90`), a barrier builder whose arrays are full
//! (it flushes), a thread's first use of the scratch view slot, and the inline packet paths (the layer gives the put
//! pointer no room, so they are not taken; a list that has room is skipped, not modelled).
//!
//! Every model was written from the disassembly of the retail build. The doc comments say what each function takes,
//! what it writes, what it calls, and why running both is safe. Not in this batch (not shadow-safe or too large; see
//! rhi-map 10): the ring-bumping constant writers `0x4D9F200`, `0x4D9F510`, `0x4EECCB0`, the slot allocators and the
//! give-back, the graphics state flushes `0x32130`/`0x32520` and the draw wrappers that call them.

use super::{Site, StaticTlsInfo};
use super::batch::remap;
use super::batch2::{usage_access, usage_sync};
use victory_gpu::calllog::{self, Call, ls};
use super::shadow::{self, Shadow, base};
use super::snap::{self, Expect};
use super::tramp::{Jump, ShadowSite};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
static REPLACE_DISPATCH_C: AtomicBool = AtomicBool::new(false);
static DISPATCH_C_REPLACED: AtomicU64 = AtomicU64::new(0);
static DISPATCH_C_FALLBACK: AtomicU64 = AtomicU64::new(0);
static REPLACE_DISPATCH_G: AtomicBool = AtomicBool::new(false);
static DISPATCH_G_REPLACED: AtomicU64 = AtomicU64::new(0);
static DISPATCH_G_FALLBACK: AtomicU64 = AtomicU64::new(0);
static REPLACE_FLUSH: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
static FLUSH_REPLACED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static FLUSH_FALLBACK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static REPLACE_INDIRECT: [AtomicBool; 3] = [const { AtomicBool::new(false) }; 3];
static INDIRECT_REPLACED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static INDIRECT_FALLBACK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static REPLACE_BARRIER: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
static BARRIER_REPLACED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static BARRIER_FALLBACK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[path = "barrier_recording.rs"]
mod barrier_recording;

/// The tracker has fingerprinted the flush wrapper and leaf.
/// Returning false guarantees that no virtual call or array write occurred.
#[cfg(test)]
pub(super) unsafe fn flush_tracker_overflow(obj: usize) -> bool {
    (unsafe { flush_tracker_overflow_with_lazy(obj, None::<fn(usize)>, |_| panic!("unexpected lazy tail")) })
        == TrackerFlush::Replaced
}
pub(super) use barrier_recording::TrackerFlush;

pub(super) fn resolver_groups_valid(obj: usize) -> Option<u32> {
    barrier_recording::tracker_group_count(obj, true)
}

pub(super) fn resolver_append_site() -> &'static Site {
    &BARRIER_ADD.site.site
}

pub(super) fn job_final_flush_ready(obj: usize, list: usize) -> bool {
    barrier_recording::job_final_flush_ready(obj, list)
}

pub(super) unsafe fn flush_tracker_overflow_with_lazy(
    obj: usize,
    lazy: Option<impl FnOnce(usize)>,
    original_tail: impl FnOnce(usize),
) -> TrackerFlush {
    unsafe { barrier_recording::tracker_overflow(obj, lazy, original_tail) }
}
#[path = "compute_continuation.rs"]
mod compute_continuation;
#[cfg(test)]
#[path = "barrier_recording_test.rs"]
mod barrier_recording_test;
static TITLE_TLS_SLOT: AtomicUsize = AtomicUsize::new(usize::MAX);
static TITLE_TLS_BLOCK_SIZE: AtomicUsize = AtomicUsize::new(0);

// ---- the title's globals (offsets in the image) ----

const INCREMENT: usize = 0x75E_7000; // u32: bytes per CBV/SRV/UAV descriptor
const DEVICE: usize = 0x875_9D00; // the runtime device object; byte `+0x18` is the flag the layer sets
pub(super) const REMAP_CPU: usize = 0x9E1_DAC0;
pub(super) const REMAP_SIZE: usize = 0x9E1_DAC8;
pub(super) const REMAP_GPU: usize = 0x9E1_DAD0;
pub(super) const FORMAT_ELEMS: usize = 0x61E_DB9C; // dwords by format code (1-based), the table of `0x4D9DEB0`
pub(super) const FORMAT_SIZES: usize = 0x61E_D5B8; // dwords by format code (1-based): the element bits, the table of `0x4D9F3C0`
pub(super) const FORMAT_PAIR: usize = 0x615_C080; // a qword the placed buffer descriptions repeat in two lanes
const TLS_INDEX_RVA: usize = 0x6E0_8B2C; // AddressOfIndex in the public RHI map
const SCRATCH_SLOTS: usize = 0x75E_75A0; // handles of the per-thread scratch SRV slots
const DIRTY_MASKS: usize = 0x615_C3A0; // 16 bytes: the two lanes the indirect wrappers AND the dirty bits with
const SIG_DISPATCH: usize = 0x75E_75F0; // the DISPATCH ExecuteIndirect signature
const SIG_MESH: usize = 0x75E_75E8; // the Xbox mesh dispatch signature
const RING_CURSOR_BASE: usize = 0x75D_F140; // the ring's CPU base (pointer to ring offset)
const RING_RESOURCE: usize = 0x75D_F108; // the ring's resource
const RING_SIZE: usize = 0x75D_F1D0; // total size, not the resource's adjacent regions
const RING_BLOCK_BASE: usize = 0x75D_F1B8; // base used by the existing ring-membership check

// ---- a view of the title's memory with the snapshot laid over it ----

/// What a model sees: the regions it may write (with the "before" bytes, which the model changes into the "after"
/// bytes), and the title's own memory everywhere else. Reads of a region see what the model wrote there.
pub struct Mem<'a> {
    regions: &'a [(usize, usize)],
    scratch: &'a mut [Vec<u8>],
    real: &'a dyn Fn(usize, usize) -> Vec<u8>,
    base: usize,
    /// Set when the model wrote outside its regions (a mistake in the plan: the call is then skipped, not judged).
    pub stray: bool,
}

impl<'a> Mem<'a> {
    pub fn new(
        regions: &'a [(usize, usize)],
        scratch: &'a mut [Vec<u8>],
        real: &'a dyn Fn(usize, usize) -> Vec<u8>,
        base: usize,
    ) -> Mem<'a> {
        Mem { regions, scratch, real, base, stray: false }
    }

    fn locate(&self, addr: usize, n: usize) -> Option<(usize, usize)> {
        self.regions
            .iter()
            .position(|&(a, len)| addr >= a && addr + n <= a + len)
            .map(|i| (i, addr - self.regions[i].0))
    }

    /// `n` bytes at `addr`.
    pub fn bytes(&self, addr: usize, n: usize) -> Vec<u8> {
        match self.locate(addr, n) {
            Some((i, off)) => self.scratch[i][off..off + n].to_vec(),
            None => (self.real)(addr, n),
        }
    }

    /// A little-endian value of 1, 2, 4 or 8 bytes.
    pub fn rd(&self, addr: usize, n: usize) -> u64 {
        self.bytes(addr, n).iter().rev().fold(0u64, |v, b| v << 8 | u64::from(*b))
    }

    pub fn r64(&self, addr: usize) -> usize {
        self.rd(addr, 8) as usize
    }

    /// The title's global at image offset `off`.
    pub fn g(&self, off: usize, n: usize) -> u64 {
        self.rd(self.base + off, n)
    }

    pub fn put(&mut self, addr: usize, bytes: &[u8]) {
        match self.locate(addr, bytes.len()) {
            Some((i, off)) => self.scratch[i][off..off + bytes.len()].copy_from_slice(bytes),
            None => self.stray = true,
        }
    }

    pub fn wr(&mut self, addr: usize, n: usize, v: u64) {
        self.put(addr, &v.to_le_bytes()[..n]);
    }

    /// The layer's device flag (`[device + 0x18]`): descriptor copies go through the device when it is set.
    pub fn device_flag(&self) -> bool {
        self.rd(self.r64(self.base + DEVICE) + 0x18, 1) != 0
    }

    /// The title's CPU-to-GPU address remap.
    pub fn to_gpu(&self, p: usize) -> usize {
        remap(p, self.g(REMAP_CPU, 8) as usize, self.g(REMAP_SIZE, 8) as usize, self.g(REMAP_GPU, 8) as usize)
    }
}

/// The regions of a call: each one `(address, length)`, never overlapping (a repeated one is kept once).
#[derive(Default)]
pub struct Plan(pub Vec<(usize, usize)>);

impl Plan {
    pub fn add(&mut self, addr: usize, len: usize) {
        if self.0.contains(&(addr, len)) {
            return;
        }
        debug_assert!(
            self.0.iter().all(|&(a, l)| addr + len <= a || a + l <= addr),
            "regions overlap: {addr:#x}+{len:#x}"
        );
        self.0.push((addr, len));
    }
}

/// How a model ended.
#[derive(Debug, PartialEq, Eq)]
pub enum Out {
    Done,
    /// Ours leaves this call out (see the module doc).
    Skip,
}

fn real_bytes(addr: usize, n: usize) -> Vec<u8> {
    snap::read(addr, n)
}

/// A view with no regions: the title's memory as it is now (for the plans).
fn probe() -> Mem<'static> {
    Mem::new(&[], &mut [], &real_bytes, base())
}

fn real_u32(addr: usize) -> u32 {
    u32::from_le_bytes(snap::read(addr, 4).try_into().unwrap())
}

/// Runs `orig` between the snapshots of `plan`, runs `model` on the scratch copy, compares (`snap::shadow_snap`).
fn run<R: Copy + PartialEq + std::fmt::Debug>(
    s: &Shadow,
    plan: Plan,
    orig: impl FnOnce() -> R,
    model: impl FnOnce(&mut Mem, &mut Vec<Call>) -> Out,
    inputs: impl FnOnce() -> String,
) -> R {
    let regions = plan.0;
    snap::shadow_snap(
        &s.stats,
        &regions,
        orig,
        |scratch, log| {
            let mut m = Mem::new(&regions, scratch, &real_bytes, base());
            match model(&mut m, log) {
                Out::Done if !m.stray => Expect::Written,
                Out::Done => {
                    // A mistake in the plan, not a difference of the title: said out loud, then left out.
                    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if SAID.fetch_add(1, Relaxed) < 8 {
                        eprintln!("VIctory: shadow {}: the model wrote outside its regions {:x?}", s.name, regions);
                    }
                    Expect::Skip
                }
                Out::Skip => Expect::Skip,
            }
        },
        inputs,
    )
}

macro_rules! args {
    ($($a:expr),* $(,)?) => { || format!(concat!($(stringify!($a), " {:#x}, "),*), $($a as u64),*) };
}

// ---- the sites ----

macro_rules! site {
    ($name:literal, $rva:literal, $expected:expr, $insns:expr) => {
        Shadow::new($name, ShadowSite { site: Site { name: $name, rva: $rva, expected: $expected }, insns: $insns, jump: Jump::Near5 })
    };
}

const P3: &[&[u8]] = &[&[0x41, 0x57], &[0x41, 0x56], &[0x41, 0x55]];
const P4: &[&[u8]] = &[&[0x41, 0x56], &[0x56], &[0x57], &[0x53]];

/// `0x4D9DCE0 (L, slot, cpu address, size, stride, format byte)`, `L` the graphics list object of the context (`ctx +
/// 0x12780`): makes the placed SRV of a buffer region and records it in the context. `idx = (slot & 0xFFFF) >> 2`;
/// the slot record is `L + idx * 32 + 0x1FA20` (its descriptor handle at `+0x18`); `[L + idx * 8 - 0x12740]` (ctx
/// `+0x40`) gets the record's address; the device is called with `CreatePlacedShaderResourceView` (slot `0x230`) for
/// a buffer description (width = size, row-major, the format pair of `[0x615C080]` repeated) and a buffer view of
/// `size / element` elements (the element is the stride, or the format's bits / 8 when the stride is 0, 1 element
/// for formats under 8 bits, from the table `0x4D9F3C0` reads; the raw flag when the stride is 0 and the format is `0x27`) at the remapped address;
/// then bit `slot & 3` of the dirty mask `[L - 0x12760]` (ctx `+0x20`) is set. Writes: the two qwords and the device
/// call, nothing else. Shadow-safe: the device call only records the view in the handle's slot.
pub(super) static PLACED_BUF_SRV: Shadow = site!(
    "PLACED_BUF_SRV",
    0x4D9_DCE0,
    &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xA0, 0x00],
    P3
);
/// `0x4E32500`: `PLACED_BUF_SRV` for the compute list object (`ctx + 0x12300`): the pointer table at `[L - 0x122C0]`
/// (ctx `+0x40`) and the dirty mask `[L - 0x122E0]` (ctx `+0x20`).
pub(super) static PLACED_BUF_SRV_C: Shadow = site!(
    "PLACED_BUF_SRV_C",
    0x4E3_2500,
    &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xA0, 0x00],
    P3
);
/// `0x4E31BB0 (table owner, packed index*, cpu address)`: a placed SRV of a one-element buffer at the address, made on
/// the thread's scratch slot (the handle at `[0x75E75A0 + (byte [tls0 + 0x1294] + bit 2 of [tls0 + 0x12D8]) * 8]`), then
/// copied to the owner's table: destination `[owner + 0x10] + ((word [packed + 2] & 0x3FF) * [0x75E7000])`;
/// `CopyDescriptorsSimple(1, dest, scratch, 0)` with the device flag set (else 32 bytes). A thread's first use
/// (`byte [[tls + [0x6E08B2C] * 8] + 8] == 0`) first initialises the thread (`0x55DB994`): skipped. Writes the 32-byte
/// destination only when the flag is clear.
pub(super) static SCRATCH_SRV_COPY: Shadow = site!(
    "SCRATCH_SRV_COPY",
    0x4E3_1BB0,
    &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xA8, 0x00, 0x00, 0x00, 0x48, 0x89, 0xD7, 0x8B],
    P4
);
/// `0x4DA8E70 (L, slot, base, offset, size)`: records a raw constant-buffer view of `size` bytes at `base + offset`
/// in the context: record `rec = L + ((slot & 0xFFFF) >> 2) * 64 - 0xB340` gets `+8` = size >> 4 (dword), `+0xC` =
/// `(word & 0xF000) | 0x10`, `+0x14` = offset, `+0x20` = 0; the descriptor handle `[rec + 0x38]` receives the CBV
/// (the device's `CreateConstantBufferView` with `{address, (size + 15) & ~15}` with the flag set; the 16 bytes
/// `{address + (1 << 52), 0x2403C00000000 | (size + 15) >> 4}` with it clear); bit `0x1000 << (slot & 3)` is set in
/// `[L - 0x12760]` (ctx `+0x20`) and `[L + idx * 8 - 0xD240]` gets `rec`. Per-context writes only, no ring bump.
pub(super) static CBV_RECORD: Shadow = site!(
    "CBV_RECORD",
    0x4DA_8E70,
    &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x38, 0x0F, 0xB7, 0xFA, 0x89, 0xD6, 0x48, 0x8B],
    P4
);
/// `0x4E6D0A0`: `CBV_RECORD` for the compute list object: `rec = L + idx * 64 - 0xAEC0`, dirty mask `[L - 0x122E0]`,
/// pointer table `[L + idx * 8 - 0xCDC0]`.
pub(super) static CBV_RECORD_C: Shadow = site!(
    "CBV_RECORD_C",
    0x4E6_D0A0,
    &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x38, 0x0F, 0xB7, 0xFA, 0x89, 0xD6, 0x48, 0x8B],
    P4
);
/// `0x4D9DEB0 (format code in cl) -> dword`: `0` for codes at or below 0 (as a signed byte), else the table dword at
/// `[0x61EDB9C + (code - 1) * 4]` (the element bits of the placed buffer views). Pure.
static FORMAT_ELEM: Shadow = site!(
    "FORMAT_ELEM",
    0x4D9_DEB0,
    &[0x84, 0xC9, 0x7E, 0x10, 0xFE, 0xC9, 0x48, 0x8D, 0x15, 0xDF, 0xFC, 0x44, 0x01, 0x0F, 0xB6, 0xC1],
    &[&[0x84, 0xC9], &[0x7E, 0x10], &[0xFE, 0xC9]]
);
/// `0x95E0 (L, pointer to the barrier description)`: adds one buffer barrier to the list object's arrays: the
/// group count is `[L + 0x1B1A0]`, groups (16 bytes `{type, count, pointer}`) at `L + 0xA0`, the barrier count
/// `[L + 0x1B1AC]`, barriers (40 bytes) at `L + 0x11178 + n * 40`. The last group is used when it is a buffer group
/// (type 2), else a new one is started; the barrier is `{sync(before), sync(after), access(before), access(after),
/// resource, 0, -1}` from the description's words at `+0` and `+0x10` (usage ids), the byte `[[desc + 8] + 0x12295]`
/// and the resource `[[desc + 0x18] + 0x20]`; `ctx + 0x24` gets bit 1. A full array (0x100 groups, 0x400 barriers)
/// flushes first: skipped. Per-list writes only.
static BARRIER_ADD: Shadow = site!(
    "BARRIER_ADD",
    0x95E0,
    &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28],
    P3
);
/// `0x320E0 (L)`: sends the list object's barrier groups: `list->0x490(count [L + 0x1B1A0], L + 0xA0)` on `[L +
/// 0x48]`, then clears `[L + 0x1B1A0]` (16 bytes) and `[L + 0x1B1B0]`. A list not made yet (`[L + 0x48] == 0`) is
/// created first (`0x188430`): skipped.
static BARRIER_FLUSH: Shadow = site!(
    "BARRIER_FLUSH",
    0x3_20E0,
    &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCE, 0x48, 0x8B, 0x49, 0x48, 0x48, 0x85, 0xC9, 0x75],
    &[&[0x56], &[0x48, 0x83, 0xEC, 0x20]]
);
/// `0x248C2A0 (ctx)`: the compute state flush on the context's main list (`[ctx + 0x127C8]`): see `flush`.
static COMPUTE_FLUSH: Shadow = site!(
    "COMPUTE_FLUSH",
    0x248_C2A0,
    &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x38],
    P3
);
/// `0x248C6B0 (ctx)`: the same flush for the context's compute list (`[ctx + 0x12348]`).
static COMPUTE_FLUSH_L: Shadow = site!(
    "COMPUTE_FLUSH_L",
    0x248_C6B0,
    &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x38],
    P3
);
/// `0x56A20 (ctx, x, y, z)`: a direct `Dispatch` on the main list: merges the dirty bits (`dispatch_g`), flushes,
/// then tail-calls the list's slot `0x70` `(list, x, y, z)`. Skipped with the pre-draw callback set or a list with
/// room (inline packet).
static DISPATCH_G: Shadow = site!(
    "DISPATCH_G",
    0x5_6A20,
    &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28],
    P3
);
/// `0x13E340 (ctx, x, y, z)`: a direct `Dispatch` on the compute list (`[ctx + 0x12348]`), flush `0x248C6B0` first.
static DISPATCH_C: Shadow = site!(
    "DISPATCH_C",
    0x13_E340,
    &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x4C, 0x8B, 0xB1],
    &[&[0x41, 0x57], &[0x41, 0x56], &[0x41, 0x54]]
);
/// `0x248CA90 (ctx, argument object, offset)`: an indirect compute dispatch on the main list: dirty bits merged,
/// flush `0x248C2A0`, then `ExecuteIndirect(list, [0x75E75F0], 1, [arg + 0x20], offset', 0, 0)` with `offset' = offset
/// + ([arg + 0x14] if word [arg + 0x10] & 0x2040 else 0)`.
static INDIRECT_G: Shadow = site!(
    "INDIRECT_G",
    0x248_CA90,
    &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x40, 0x48],
    P3
);
/// `0x248CBE0 (ctx, ring pointer, offset)`: as `INDIRECT_G` with the arguments in the constant ring: the resource is
/// `[0x75DF108]` and the offset `pointer + offset - [0x75DF140]`.
static INDIRECT_G_RING: Shadow = site!(
    "INDIRECT_G_RING",
    0x248_CBE0,
    &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x40, 0x48],
    P3
);
/// `0x248CD20 (ctx, ring pointer)`: the mesh dispatch on the compute list: flush `0x248C6B0`, then `ExecuteIndirect(list,
/// [0x75E75E8], 1, [0x75DF108], pointer - [0x75DF140], 0, 0)`.
static INDIRECT_MESH: Shadow = site!(
    "INDIRECT_MESH",
    0x248_CD20,
    &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x38, 0x48, 0x8B, 0xB9, 0x48, 0x23, 0x01, 0x00],
    P4
);

/// All of them, with their wrappers.
fn all() -> [(&'static Shadow, usize); 15] {
    [
        (&PLACED_BUF_SRV, placed_buf_w as *const () as usize),
        (&PLACED_BUF_SRV_C, placed_buf_c_w as *const () as usize),
        (&SCRATCH_SRV_COPY, scratch_w as *const () as usize),
        (&CBV_RECORD, cbv_w as *const () as usize),
        (&CBV_RECORD_C, cbv_c_w as *const () as usize),
        (&FORMAT_ELEM, format_elem_w as *const () as usize),
        (&BARRIER_ADD, barrier_add_w as *const () as usize),
        (&BARRIER_FLUSH, barrier_flush_w as *const () as usize),
        (&COMPUTE_FLUSH, flush_g_w as *const () as usize),
        (&COMPUTE_FLUSH_L, flush_l_w as *const () as usize),
        (&DISPATCH_G, dispatch_g_w as *const () as usize),
        (&DISPATCH_C, dispatch_c_w as *const () as usize),
        (&INDIRECT_G, indirect_g_w as *const () as usize),
        (&INDIRECT_G_RING, indirect_ring_w as *const () as usize),
        (&INDIRECT_MESH, indirect_mesh_w as *const () as usize),
    ]
}

fn indirect_index(name: &str) -> Option<usize> {
    match name { "INDIRECT_G" => Some(0), "INDIRECT_G_RING" => Some(1), "INDIRECT_MESH" => Some(2), _ => None }
}

fn barrier_index(name: &str) -> Option<usize> {
    match name { "BARRIER_ADD" => Some(0), "BARRIER_FLUSH" => Some(1), _ => None }
}

/// Installs check wrappers and optional typed recording replacements. Called once, before the title runs.
pub(super) fn install(base: usize, size: usize, tls: Option<StaticTlsInfo>) {
    shadow::BASE.store(base, Relaxed);
    compute_continuation::configure(base,size);
    if let Some(tls) = tls.filter(|t| t.index_rva as usize == TLS_INDEX_RVA) {
        TITLE_TLS_SLOT.store(tls.index as usize, Relaxed);
        TITLE_TLS_BLOCK_SIZE.store(tls.block_size, Relaxed);
    } else {
        TITLE_TLS_SLOT.store(usize::MAX, Relaxed);
        TITLE_TLS_BLOCK_SIZE.store(0, Relaxed);
    }
    for (s, wrapper) in all() {
        if s.name == FORMAT_ELEM.name && super::Mode::of(s.name) == super::Mode::On {
            super::format_lookup::install(base, size, s, super::format_lookup::Kind::Element);
            continue;
        }
        let flush_index = match s.name {
            "COMPUTE_FLUSH" => Some(0),
            "COMPUTE_FLUSH_L" => Some(1),
            _ => None,
        };
        let replace = (s.name == DISPATCH_C.name || s.name == DISPATCH_G.name || flush_index.is_some()
            || indirect_index(s.name).is_some() || barrier_index(s.name).is_some())
            && super::Mode::of(s.name) == super::Mode::On;
        if !replace && !shadow::wanted(s.name) {
            continue;
        }
        if shadow::install(base, size, s, wrapper).is_ok() {
            if replace {
                if let Some(i) = barrier_index(s.name) {
                    REPLACE_BARRIER[i].store(true, Relaxed);
                } else if let Some(i) = flush_index {
                    REPLACE_FLUSH[i].store(true, Relaxed);
                } else if let Some(i) = indirect_index(s.name) {
                    REPLACE_INDIRECT[i].store(true, Relaxed);
                } else if s.name == DISPATCH_G.name {
                    REPLACE_DISPATCH_G.store(true, Relaxed);
                } else {
                    REPLACE_DISPATCH_C.store(true, Relaxed);
                }
            }
            eprintln!("VIctory: VICTORY_HOOK_{}={}", s.name, if replace { "1" } else { "check" });
        }
    }
}

/// The shadow summary of this batch: one line of per-function figures (none when nothing is installed).
#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    let parts: Vec<String> =
        all().iter().filter(|(s, _)| s.stats.installed.load(Relaxed) &&
            !(s.name == FORMAT_ELEM.name && super::format_lookup::installed(super::format_lookup::Kind::Element))).map(|(s, _)| {
            if s.name == DISPATCH_C.name && REPLACE_DISPATCH_C.load(Relaxed) {
                format!("DISPATCH_C {} replaced, {} original fallback",
                    DISPATCH_C_REPLACED.load(Relaxed), DISPATCH_C_FALLBACK.load(Relaxed))
            } else if s.name == DISPATCH_G.name && REPLACE_DISPATCH_G.load(Relaxed) {
                format!("DISPATCH_G {} replaced, {} original fallback",
                    DISPATCH_G_REPLACED.load(Relaxed), DISPATCH_G_FALLBACK.load(Relaxed))
            } else if let Some(i) = indirect_index(s.name) && REPLACE_INDIRECT[i].load(Relaxed) {
                format!("{} {} replaced, {} original fallback", s.name,
                    INDIRECT_REPLACED[i].load(Relaxed), INDIRECT_FALLBACK[i].load(Relaxed))
            } else if let Some(i) = barrier_index(s.name) && REPLACE_BARRIER[i].load(Relaxed) {
                format!("{} {} replaced, {} original fallback", s.name,
                    BARRIER_REPLACED[i].load(Relaxed), BARRIER_FALLBACK[i].load(Relaxed))
            } else if let Some(i) = match s.name {
                "COMPUTE_FLUSH" => Some(0),
                "COMPUTE_FLUSH_L" => Some(1),
                _ => None,
            } && REPLACE_FLUSH[i].load(Relaxed) {
                format!("{} {} replaced, {} original fallback", s.name,
                    FLUSH_REPLACED[i].load(Relaxed), FLUSH_FALLBACK[i].load(Relaxed))
            } else { s.stats.line() }
        }).collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

// ---- format element bits ----

/// `FORMAT_ELEM`: the table's dword for a format code (a signed byte at or below 0 gives 0).
pub fn format_elem(code: u8, table: impl Fn(usize) -> u32) -> u32 {
    if (code as i8) <= 0 { 0 } else { table(usize::from(code - 1)) }
}

fn elem_bits(m: &Mem, code: u8) -> u32 {
    format_elem(code, |i| m.g(FORMAT_ELEMS + i * 4, 4) as u32)
}

extern "win64" fn format_elem_w(code: u32) -> u32 {
    // SAFETY: the stub is the title's function with this signature.
    let orig: extern "win64" fn(u32) -> u32 = unsafe { std::mem::transmute(FORMAT_ELEM.original()) };
    snap::shadow_snap(
        &FORMAT_ELEM.stats,
        &[],
        || orig(code),
        |_, _| Expect::Ret(format_elem(code as u8, |i| real_u32(base() + FORMAT_ELEMS + i * 4))),
        args!(code),
    )
}

// ---- the placed buffer views ----

/// The two descriptions the placed buffer SRV functions hand to the device (resource 56 bytes, view 64 bytes), and
/// the bytes of them the title leaves unwritten (padding; not compared).
#[allow(clippy::too_many_arguments)]
pub fn buffer_srv_call(
    handle: u64,
    numel: u32,
    stride: u32,
    raw: u32,
    format: u32,
    gpu: u64,
    elem_bits: u32,
    pair: u64,
    width_field: u64,
    first_element: u64,
) -> Call {
    let (resource, view) = buffer_srv_words(numel, stride, raw, format, gpu, elem_bits, pair, width_field, first_element);
    let d: Vec<u8> = resource.into_iter().chain(view).flat_map(u32::to_le_bytes).collect();
    Call::new(calllog::PLACED_SRV, [0, 0, 0, 56], handle, Some(&d)).ignoring(&[4..8, 52..56, 56 + 12..56 + 16, 56 + 36..56 + 40])
}

/// The same two ABI descriptions as the public shadow model, without allocating.
#[allow(clippy::too_many_arguments)]
pub(super) fn buffer_srv_words(
    numel: u32, stride: u32, raw: u32, format: u32, gpu: u64,
    elem_bits: u32, pair: u64, width_field: u64, first_element: u64,
) -> ([u32; 14], [u32; 16]) {
    let resource = [
        1, 0, 0, 0, width_field as u32, (width_field >> 32) as u32,
        1, 0x0001_0001, pair as u32, (pair >> 32) as u32,
        pair as u32, (pair >> 32) as u32, 0, 0,
    ];
    let view = [
        format, 1, 0x1688, 0, first_element as u32, (first_element >> 32) as u32,
        numel, stride, raw, 0, gpu as u32, (gpu >> 32) as u32, elem_bits, 0, 0, 0,
    ];
    (resource, view)
}

/// The element count of a placed buffer view: `size / stride`, or with no stride `size / (bits / 8)` of the format
/// (one element for formats under 8 bits).
pub fn buffer_elements(size: u64, stride: u64, bits: u32) -> u32 {
    if stride != 0 {
        (size / stride) as u32
    } else if bits < 8 {
        1
    } else {
        (size / u64::from(bits >> 3)) as u32
    }
}

/// `PLACED_BUF_SRV` and its compute twin: `table_off` and `dirty_off` are the offsets below `L` of the pointer table
/// and of the dirty mask.
fn model_placed_buf(
    m: &mut Mem,
    log: &mut Vec<Call>,
    l: usize,
    slot: u32,
    ptr: usize,
    size: u64,
    stride: u64,
    fmt: u8,
    table_off: usize,
    dirty_off: usize,
) -> Out {
    let idx = usize::from((slot as u16) >> 2);
    let rec = l.wrapping_add(idx * 32).wrapping_add(0x1FA20);
    m.wr(l.wrapping_add(idx * 8).wrapping_sub(table_off), 8, rec as u64);
    let handle = m.r64(rec + 0x18);
    let bits = elem_bits(m, fmt);
    let numel = buffer_elements(size, stride, format_elem(fmt, |i| m.g(FORMAT_SIZES + i * 4, 4) as u32));
    let raw = u32::from(stride == 0 && fmt == 0x27);
    let pair = m.g(FORMAT_PAIR, 8);
    log.push(buffer_srv_call(
        handle as u64,
        numel,
        stride as u32,
        raw,
        u32::from(fmt),
        m.to_gpu(ptr) as u64,
        bits,
        pair,
        size,
        0,
    ));
    let dirty = l.wrapping_sub(dirty_off);
    let mask = m.rd(dirty, 8) | (1u64 << (slot & 3));
    m.wr(dirty, 8, mask);
    Out::Done
}

fn placed_buf_plan(l: usize, slot: u32, table_off: usize, dirty_off: usize) -> Plan {
    let idx = usize::from((slot as u16) >> 2);
    let mut p = Plan::default();
    p.add(l.wrapping_add(idx * 8).wrapping_sub(table_off), 8);
    p.add(l.wrapping_sub(dirty_off), 8);
    p
}

extern "win64" fn placed_buf_w(l: usize, slot: u32, ptr: usize, size: u64, stride: u64, fmt: u8) {
    // SAFETY: the stub is the title's function with this signature (the last two arguments are on the stack).
    let orig: extern "win64" fn(usize, u32, usize, u64, u64, u8) =
        unsafe { std::mem::transmute(PLACED_BUF_SRV.original()) };
    run(
        &PLACED_BUF_SRV,
        placed_buf_plan(l, slot, 0x12740, 0x12760),
        || orig(l, slot, ptr, size, stride, fmt),
        |m, log| model_placed_buf(m, log, l, slot, ptr, size, stride, fmt, 0x12740, 0x12760),
        args!(l, slot, ptr, size, stride, fmt),
    );
}

extern "win64" fn placed_buf_c_w(l: usize, slot: u32, ptr: usize, size: u64, stride: u64, fmt: u8) {
    // SAFETY: as `placed_buf_w`.
    let orig: extern "win64" fn(usize, u32, usize, u64, u64, u8) =
        unsafe { std::mem::transmute(PLACED_BUF_SRV_C.original()) };
    run(
        &PLACED_BUF_SRV_C,
        placed_buf_plan(l, slot, 0x122C0, 0x122E0),
        || orig(l, slot, ptr, size, stride, fmt),
        |m, log| model_placed_buf(m, log, l, slot, ptr, size, stride, fmt, 0x122C0, 0x122E0),
        args!(l, slot, ptr, size, stride, fmt),
    );
}

// ---- the scratch view copy ----

/// The thread's TLS pointer array (`gs:[0x58]`).
#[cfg(all(windows, target_arch = "x86_64"))]
fn tls_array() -> usize {
    let r: usize;
    // SAFETY: reads the thread environment block's TLS pointer, as the title does.
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) r, options(nostack, readonly, preserves_flags)) };
    r
}
#[cfg(not(all(windows, target_arch = "x86_64")))]
fn tls_array() -> usize {
    0
}

/// The destination of the scratch copy: `[owner + 0x10] + (word [packed + 2] & 0x3FF) * increment` (32-bit product).
fn scratch_dest(m: &Mem, owner: usize, packed_ptr: usize) -> usize {
    let index = (m.rd(packed_ptr + 2, 2) as u32) & 0x3FF;
    let step = (index.wrapping_mul(m.g(INCREMENT, 4) as u32)) as usize;
    step.wrapping_add(m.r64(owner + 0x10))
}

#[derive(Clone, Copy, Debug)]
struct ScratchTlsSnapshot {
    block: usize,
    initialized: bool,
    selector: usize,
    carry: usize,
    slot: usize,
    handle: usize,
}

/// Captures the current thread's title TLS block before the original call.
/// The loader supplies the real static TLS index because it clears the PE
/// `_tls_index` after installing its `gs:[0x58]` redirect thunks.
fn scratch_tls_snapshot(
    probe: &Mem,
    tls_array: usize,
    tls_slot: usize,
    block_size: usize,
) -> Option<ScratchTlsSnapshot> {
    const TLS_FIELDS_END: usize = 0x12DC;
    const SCRATCH_SLOT_COUNT: usize = 7;
    if tls_array == 0 || block_size < TLS_FIELDS_END {
        return None;
    }
    let tls_entry = tls_array.checked_add(tls_slot.checked_mul(8)?)?;
    let block = probe.r64(tls_entry);
    if block == 0 || block.checked_add(TLS_FIELDS_END).is_none() || block.checked_add(block_size).is_none() {
        return None;
    }
    let initialized = probe.rd(block + 8, 1) != 0;
    let selector = probe.rd(block + 0x1294, 1) as usize;
    let carry = ((probe.rd(block + 0x12D8, 4) >> 2) & 1) as usize;
    let slot = selector.checked_add(carry)?;
    if slot >= SCRATCH_SLOT_COUNT {
        return None;
    }
    let handle = probe.g(SCRATCH_SLOTS + slot * 8, 8) as usize;
    if handle == 0 || handle.checked_add(32).is_none() {
        return None;
    }
    Some(ScratchTlsSnapshot { block, initialized, selector, carry, slot, handle })
}

fn model_scratch(
    m: &mut Mem,
    log: &mut Vec<Call>,
    tls: Option<ScratchTlsSnapshot>,
    dest: usize,
    gpu: u64,
    pair: u64,
    device_flag: bool,
) -> Out {
    let Some(tls) = tls else { return Out::Skip };
    if !tls.initialized {
        return Out::Skip; // the title's first-use initializer owns this call
    }
    let _snapshot_evidence = (tls.block, tls.selector, tls.carry, tls.slot);
    let call = buffer_srv_call(tls.handle as u64, 1, 0x7FC, 0, 0, gpu, 0, pair, 0x7FC, 0);
    log.push(call);
    if device_flag {
        log.push(Call::new(calllog::COPY_SIMPLE, [1, dest as u64, tls.handle as u64, 0], 0, None));
    } else {
        let src = m.bytes(tls.handle, 32);
        m.put(dest, &src);
    }
    Out::Done
}

extern "win64" fn scratch_w(owner: usize, packed_ptr: usize, ptr: usize) {
    // SAFETY: the stub is the title's function with this signature.
    let orig: extern "win64" fn(usize, usize, usize) = unsafe { std::mem::transmute(SCRATCH_SRV_COPY.original()) };
    let tls = tls_array();
    let tls_slot = TITLE_TLS_SLOT.load(Relaxed);
    let block_size = TITLE_TLS_BLOCK_SIZE.load(Relaxed);
    let mut plan = Plan::default();
    let probe = probe();
    let tls_snapshot = scratch_tls_snapshot(&probe, tls, tls_slot, block_size);
    let dest = scratch_dest(&probe, owner, packed_ptr);
    let gpu = probe.to_gpu(ptr) as u64;
    let pair = probe.g(FORMAT_PAIR, 8);
    let device_flag = probe.device_flag();
    if !device_flag {
        plan.add(dest, 32);
    }
    run(
        &SCRATCH_SRV_COPY,
        plan,
        || orig(owner, packed_ptr, ptr),
        |m, log| model_scratch(m, log, tls_snapshot, dest, gpu, pair, device_flag),
        args!(owner, packed_ptr, ptr),
    );
}

// ---- the raw constant-buffer records ----

/// `CBV_RECORD`: `rec_off`, `dirty_off` and `table_off` are the offsets below `L` of the record array, the dirty mask
/// and the pointer table.
fn model_cbv(
    m: &mut Mem,
    log: &mut Vec<Call>,
    l: usize,
    slot: u32,
    base_addr: u64,
    offset: u32,
    size: u64,
    (rec_off, dirty_off, table_off): (usize, usize, usize),
) -> Out {
    let idx = usize::from((slot as u16) >> 2);
    let rec = l.wrapping_add(((idx as u32) << 6) as usize).wrapping_sub(rec_off);
    m.wr(rec + 8, 4, size >> 4);
    let word = (m.rd(rec + 0xC, 2) as u32 & 0xF000) | 0x10;
    m.wr(rec + 0xC, 2, u64::from(word));
    m.wr(rec + 0x14, 4, u64::from(offset));
    m.wr(rec + 0x20, 8, 0);
    let addr = u64::from(offset).wrapping_add(base_addr);
    let size32 = size as u32;
    let handle = m.r64(rec + 0x38);
    if m.device_flag() {
        let mut desc = [0u8; 16];
        desc[..8].copy_from_slice(&addr.to_le_bytes());
        desc[8..12].copy_from_slice(&(size32.wrapping_add(15) & !15).to_le_bytes());
        log.push(Call::new(calllog::CREATE_CBV, [0; 4], handle as u64, Some(&desc)).caring(&[0..12]));
    } else {
        m.wr(handle, 8, addr.wrapping_add(1 << 52));
        m.wr(handle + 8, 8, 0x2_403C_0000_0000 | u64::from(size32.wrapping_add(15) >> 4));
    }
    let dirty = l.wrapping_sub(dirty_off);
    let mask = m.rd(dirty, 8) | (0x1000u64 << (slot & 3));
    m.wr(dirty, 8, mask);
    m.wr(l.wrapping_add(idx * 8).wrapping_sub(table_off), 8, rec as u64);
    Out::Done
}

fn cbv_plan(probe: &Mem, l: usize, slot: u32, (rec_off, dirty_off, table_off): (usize, usize, usize)) -> Plan {
    let idx = usize::from((slot as u16) >> 2);
    let rec = l.wrapping_add(((idx as u32) << 6) as usize).wrapping_sub(rec_off);
    let mut p = Plan::default();
    p.add(rec + 8, 4);
    p.add(rec + 0xC, 2);
    p.add(rec + 0x14, 4);
    p.add(rec + 0x20, 8);
    p.add(l.wrapping_sub(dirty_off), 8);
    p.add(l.wrapping_add(idx * 8).wrapping_sub(table_off), 8);
    if !probe.device_flag() {
        p.add(probe.r64(rec + 0x38), 16);
    }
    p
}

pub(super) const CBV_G: (usize, usize, usize) = (0xB340, 0x12760, 0xD240);
pub(super) const CBV_C: (usize, usize, usize) = (0xAEC0, 0x122E0, 0xCDC0);

extern "win64" fn cbv_w(l: usize, slot: u32, base_addr: u64, offset: u32, size: u64) {
    // SAFETY: the stub is the title's function with this signature (the fifth argument is on the stack).
    let orig: extern "win64" fn(usize, u32, u64, u32, u64) = unsafe { std::mem::transmute(CBV_RECORD.original()) };
    run(
        &CBV_RECORD,
        cbv_plan(&probe(), l, slot, CBV_G),
        || orig(l, slot, base_addr, offset, size),
        |m, log| model_cbv(m, log, l, slot, base_addr, offset, size, CBV_G),
        args!(l, slot, base_addr, offset, size),
    );
}

extern "win64" fn cbv_c_w(l: usize, slot: u32, base_addr: u64, offset: u32, size: u64) {
    // SAFETY: as `cbv_w`.
    let orig: extern "win64" fn(usize, u32, u64, u32, u64) = unsafe { std::mem::transmute(CBV_RECORD_C.original()) };
    run(
        &CBV_RECORD_C,
        cbv_plan(&probe(), l, slot, CBV_C),
        || orig(l, slot, base_addr, offset, size),
        |m, log| model_cbv(m, log, l, slot, base_addr, offset, size, CBV_C),
        args!(l, slot, base_addr, offset, size),
    );
}

// ---- the buffer barrier builder and its flush ----

/// Where `BARRIER_ADD` puts the barrier: `(group entry, its address, barrier index)`, or none when an array is full.
pub fn barrier_slot(groups: u32, last_type: u32, barriers: u32) -> Option<(u32, bool, u32)> {
    if groups > 0x100 || barriers >= 0x400 {
        return None;
    }
    let (group, fresh) = if groups != 0 && last_type == 2 {
        (groups, false)
    } else {
        let g = groups + 1;
        if g >= 0x101 {
            return None;
        }
        (g.max(1), true)
    };
    let n = barriers + 1;
    Some((group, fresh, n))
}

fn barrier_plan(probe: &Mem, obj: usize) -> Option<(Plan, usize, usize, bool)> {
    let groups = probe.rd(obj + 0x1B1A0, 4) as u32;
    let n = probe.rd(obj + 0x1B1AC, 4) as u32;
    if groups > 0x100 || n >= 0x400 { return None; }
    let last = if groups != 0 { probe.rd(obj + 0xA0 + (groups as usize - 1) * 16, 4) as u32 } else { 0 };
    let (group, fresh, bn) = barrier_slot(groups, last, n)?;
    let group_at = obj + 0xA0 + (group as usize - 1) * 16;
    let rec = obj + 0x11178 + bn as usize * 40;
    let mut p = Plan::default();
    p.add(obj + 0x1B1A0, 4);
    p.add(obj + 0x1B1AC, 4);
    p.add(group_at, 16);
    p.add(rec, 40);
    p.add(obj.wrapping_sub(0x12780) + 0x24, 1);
    Some((p, group_at, rec, fresh))
}

fn model_barrier_add(m: &mut Mem, obj: usize, desc_ptr: usize, group_at: usize, rec: usize, fresh: bool) -> Out {
    let groups = m.rd(obj + 0x1B1A0, 4) as u32;
    let barriers = m.rd(obj + 0x1B1AC, 4) as u32;
    let Some((group, _, bn)) = barrier_slot(groups, if groups != 0 { m.rd(obj + 0xA0 + (groups as usize - 1) * 16, 4) as u32 } else { 0 }, barriers)
    else {
        return Out::Skip;
    };
    let _ = group;
    if fresh {
        m.wr(group_at, 8, 2);
    }
    let seen = m.rd(group_at + 4, 4) as u32;
    m.wr(group_at + 4, 4, u64::from(seen.wrapping_add(1)));
    if seen == 0 {
        m.wr(group_at + 8, 8, rec as u64);
    }
    let d = m.r64(desc_ptr);
    let before = m.rd(d, 2) as u16;
    let after = m.rd(d + 0x10, 2) as u16;
    let bl = m.rd(m.r64(d + 8) + 0x12295, 1) != 0;
    m.wr(rec, 4, u64::from(usage_sync(before, bl, false)));
    m.wr(rec + 4, 4, u64::from(usage_sync(after, bl, false)));
    m.wr(rec + 8, 4, u64::from(usage_access(before, false)));
    m.wr(rec + 12, 4, u64::from(usage_access(after, false)));
    let resource = m.r64(m.r64(d + 0x18) + 0x20);
    m.wr(rec + 0x10, 8, resource as u64);
    m.wr(rec + 0x18, 8, 0);
    m.wr(rec + 0x20, 8, u64::MAX);
    m.wr(obj + 0x1B1AC, 4, u64::from(bn));
    m.wr(obj + 0x1B1A0, 4, u64::from(group));
    let ctx_flags = obj.wrapping_sub(0x12780) + 0x24;
    let f = m.rd(ctx_flags, 1) | 2;
    m.wr(ctx_flags, 1, f);
    Out::Done
}

extern "win64" fn barrier_add_w(obj: usize, desc_ptr: usize) {
    // SAFETY: the stub is the title's function with this signature.
    let orig: extern "win64" fn(usize, usize) = unsafe { std::mem::transmute(BARRIER_ADD.original()) };
    if REPLACE_BARRIER[0].load(Relaxed) {
        // SAFETY: the original's live context and descriptor argument contract.
        if unsafe { barrier_recording::append(obj, desc_ptr) } {
            BARRIER_REPLACED[0].fetch_add(1, Relaxed);
        } else {
            BARRIER_FALLBACK[0].fetch_add(1, Relaxed);
            orig(obj, desc_ptr);
        }
        return;
    }
    let Some((plan, group_at, rec, fresh)) = barrier_plan(&probe(), obj) else {
        // An array is full: the original flushes first, which ours leaves out.
        BARRIER_ADD.stats.calls.fetch_add(1, Relaxed);
        BARRIER_ADD.stats.skip();
        return orig(obj, desc_ptr);
    };
    run(
        &BARRIER_ADD,
        plan,
        || orig(obj, desc_ptr),
        |m, _| model_barrier_add(m, obj, desc_ptr, group_at, rec, fresh),
        args!(obj, desc_ptr),
    );
}

/// `BARRIER_FLUSH` on the list object `obj`: the call `list->0x490(count, groups)` and the cleared counters.
fn model_barrier_flush(m: &mut Mem, log: &mut Vec<Call>, obj: usize) -> Out {
    let list = m.r64(obj + 0x48);
    if list == 0 {
        return Out::Skip;
    }
    let count = m.rd(obj + 0x1B1A0, 4) as u32;
    let blob = calllog::barrier_blob_with(&|a, n| m.bytes(a, n), count, obj + 0xA0);
    log.push(calllog::list_call(ls::BARRIER_GROUPS, list as u64, &[u64::from(count)], &blob));
    m.put(obj + 0x1B1A0, &[0u8; 16]);
    m.wr(obj + 0x1B1B0, 8, 0);
    Out::Done
}

fn barrier_flush_plan(p: &mut Plan, obj: usize) {
    p.add(obj + 0x1B1A0, 16);
    p.add(obj + 0x1B1B0, 8);
}

extern "win64" fn barrier_flush_w(obj: usize) {
    // SAFETY: the stub is the title's function with this signature.
    let orig: extern "win64" fn(usize) = unsafe { std::mem::transmute(BARRIER_FLUSH.original()) };
    if REPLACE_BARRIER[1].load(Relaxed) {
        // SAFETY: the original's live, single-threaded list-object contract.
        if let Some(plan) = unsafe { barrier_recording::prepare_flush(obj) } {
            unsafe { barrier_recording::execute_flush(plan) };
            BARRIER_REPLACED[1].fetch_add(1, Relaxed);
        } else {
            BARRIER_FALLBACK[1].fetch_add(1, Relaxed);
            orig(obj);
        }
        return;
    }
    let mut plan = Plan::default();
    barrier_flush_plan(&mut plan, obj);
    run(&BARRIER_FLUSH, plan, || orig(obj), |m, log| model_barrier_flush(m, log, obj), args!(obj));
}

// ---- the compute state flushes ----

/// Where one flush keeps things in the context (offsets from `ctx`).
#[derive(Clone, Copy)]
pub struct Flavor {
    /// The list pointer.
    pub list_at: usize,
    /// The list object the barrier arrays live in.
    pub obj_at: usize,
    /// The pipeline and root signature last set.
    pub pso_at: usize,
    pub rs_at: usize,
    /// The four table addresses last sent, and the four pending ones.
    pub cur_tables: usize,
    pub pend_tables: usize,
    /// The dirty mask (one qword) and where the constants wait.
    pub mask_at: usize,
    pub consts_at: usize,
    /// The main-list flush also resets two fields at a pipeline change and ignores pipelines with some state bits.
    pub main: bool,
}

pub const FLAVOR_MAIN: Flavor = Flavor {
    list_at: 0x127C8,
    obj_at: 0x12780,
    pso_at: 0x32148,
    rs_at: 0x32150,
    cur_tables: 0x479E0,
    pend_tables: 0x32160,
    mask_at: 0x12528,
    consts_at: 0x475A0,
    main: true,
};
pub const FLAVOR_LIST: Flavor = Flavor {
    list_at: 0x12348,
    obj_at: 0x12300,
    pso_at: 0x31CC8,
    rs_at: 0x31CD0,
    cur_tables: 0x31D00,
    pend_tables: 0x31CE0,
    mask_at: 0x20,
    consts_at: 0x47120,
    main: false,
};

/// The regions a flush may write, or none when its list does not exist yet.
fn flush_plan(probe: &Mem, p: &mut Plan, ctx: usize, f: Flavor) -> bool {
    let list = probe.r64(ctx + f.list_at);
    if list == 0 {
        return false;
    }
    p.add(ctx + f.pso_at, 8);
    p.add(ctx + f.rs_at, 8);
    p.add(list + 0x544, 32);
    p.add(ctx + f.cur_tables, 32);
    if f.main {
        p.add(ctx + 0x123B0, 8);
        p.add(ctx + 0x12520, 16); // lane 0 and the mask
    } else {
        p.add(ctx + f.mask_at, 8);
    }
    barrier_flush_plan(p, ctx + f.obj_at);
    true
}

/// What a compute flush does, from the disassembly of `0x248C2A0` and `0x248C6B0`:
///
/// 1. a new pipeline (`[[ctx + 0x10] + 0x120]` against the cache) is copied to `list + 0x544` (32 bytes from the
///    pipeline object's `+0x10`), sent with slot `0xC8`; the main flush also clears `[ctx + 0x123B0]`, sets lane 0 of
///    the dirty pair to `0x3FFFFFDFFFF`, and keeps the pipeline when its state bits (`[state + 0x50] & 3 << 56`) are 2;
/// 2. a new root signature goes out with slot `0x108` and sets dirty bits 36-38;
/// 3. the barrier groups go out (`BARRIER_FLUSH`) when there are any;
/// 4. each of the four tables (`param = byte [state + 0x108 + i]`, 0xFF for none) that is dirty (`mask >> i & 0x1011`),
///    not yet sent, or (bit 17 of the mask) always resent, goes out with slot `0x118` `(param, address)`; a pending
///    address of 0 means a ring-resident copy of the table, built by the original through the ring: skipped;
/// 5. root SRVs (mask bit 36), UAVs (bit 37) and constants (bit 38) go out with slots `0x158`, `0x168`, `0x138`;
/// 6. the mask is cleared.
///
/// With the list's put pointer below its limit the original writes inline packets: skipped.
pub fn flush(m: &mut Mem, log: &mut Vec<Call>, ctx: usize, f: Flavor) -> Out {
    let list = m.r64(ctx + f.list_at);
    if list == 0 || m.rd(list + 0x18, 8) < m.rd(list + 0x30, 8) {
        return Out::Skip;
    }
    let this = list as u64;
    let state = m.r64(ctx + 0x10);
    let pso = m.r64(state + 0x120);
    if m.r64(ctx + f.pso_at) != pso {
        let go = !f.main || m.rd(state + 0x50, 8) & 0x300000000000000 != 0x200000000000000;
        if go {
            m.wr(ctx + f.pso_at, 8, pso as u64);
            let bytes = m.bytes(pso + 0x10, 32);
            m.put(list + 0x544, &bytes);
            log.push(calllog::list_call(ls::SET_PIPELINE, this, &[pso as u64], &[]));
            if f.main {
                m.wr(ctx + 0x123B0, 8, 0);
                m.wr(ctx + 0x12520, 8, 0x3fffffdffff);
            }
        }
    }
    let rs = m.r64(state + 0x118);
    if m.r64(ctx + f.rs_at) != rs {
        log.push(calllog::list_call(ls::COMPUTE_ROOT_SIGNATURE, this, &[rs as u64], &[]));
        m.wr(ctx + f.rs_at, 8, rs as u64);
        let b = m.rd(ctx + f.mask_at + 4, 1) | 0x70;
        m.wr(ctx + f.mask_at + 4, 1, b);
    }
    let obj = ctx + f.obj_at;
    if m.rd(obj + 0x1B1A0, 4) != 0 && model_barrier_flush(m, log, obj) == Out::Skip {
        return Out::Skip;
    }
    if m.rd(state + 0x108, 4) as u32 != u32::MAX {
        for i in 0..4usize {
            let param = m.rd(state + 0x108 + i, 1);
            if param == 0xFF {
                continue;
            }
            let mask = m.rd(ctx + f.mask_at, 8);
            let pending = m.r64(ctx + f.pend_tables + i * 8);
            let cur_at = ctx + f.cur_tables + i * 8;
            let cur = m.r64(cur_at);
            let send = if (mask >> i) & 0x1011 != 0 || cur == 0 {
                if pending == 0 {
                    return Out::Skip; // a ring-resident table copy: the original allocates it from the ring
                }
                m.wr(cur_at, 8, pending as u64);
                Some(pending)
            } else if mask & (1 << 17) != 0 {
                Some(cur)
            } else {
                None
            };
            if let Some(address) = send {
                log.push(calllog::list_call(ls::COMPUTE_TABLE, this, &[param, address as u64], &[]));
            }
        }
    }
    let mask = m.rd(ctx + f.mask_at, 8);
    for (bit, first, count, saved, slot) in
        [(36, 0x110, 0x111, 0xDAC0, ls::COMPUTE_SRV), (37, 0x112, 0x113, 0xDB00, ls::COMPUTE_UAV)]
    {
        let n = m.rd(state + count, 1);
        if mask >> bit & 1 != 0 && n != 0 {
            let first = m.rd(state + first, 1);
            for k in 0..n {
                let address = m.rd(ctx + saved + k as usize * 8, 8);
                log.push(calllog::list_call(slot, this, &[first + k, address], &[]));
            }
        }
    }
    let n = m.rd(state + 0x10F, 1);
    if mask >> 38 & 1 != 0 && n != 0 {
        let param = m.rd(state + 0x10E, 1);
        let values = m.bytes(ctx + f.consts_at, n as usize * 4);
        log.push(calllog::list_call(ls::COMPUTE_CONSTANTS, this, &[param, n, 0], &values));
    }
    m.wr(ctx + f.mask_at, 8, 0);
    Out::Done
}

/// Preflight the whole supported vtable path before making a write or call.
/// This keeps the original allocator/callback/inline paths available without
/// ever replaying a partially executed flush. Objects are live and owned by
/// the recording thread as required by the original entrypoint.
#[derive(Clone, Copy)]
enum FlushOp {
    Write(usize, u64),
    Pipeline(usize, usize, usize),
    Signature(usize, usize),
    Barriers(barrier_recording::Flush),
    Root(usize, u32, u64),
    Constants(usize, u32, u32, usize),
}

/// Bounded by four tables, two eight-entry root-view arrays, one constant
/// write, pipeline/signature/barrier operations and their state stores.
/// Avoid a heap allocation on every draw/dispatch state flush.
struct FlushPlan {
    ops: [Option<FlushOp>; 40],
    len: usize,
}

impl FlushPlan {
    fn new() -> Self { Self { ops: [None; 40], len: 0 } }
    fn push(&mut self, op: FlushOp) {
        self.ops[self.len] = Some(op);
        self.len += 1;
    }
}

fn prepare_flush(ctx: usize, f: Flavor, merged_mask: Option<u64>) -> Option<FlushPlan> {
    if ctx == 0 { return None; }
    // SAFETY: documented fields of the live context, state, pipeline and list.
    unsafe {
        let q = |a: usize| (a as *const u64).read_unaligned();
        let b = |a: usize| (a as *const u8).read();
        let list = q(ctx + f.list_at) as usize;
        let state = q(ctx + 0x10) as usize;
        if list == 0 || state == 0 || q(list + 0x18) < q(list + 0x30) {
            return None;
        }
        let table = q(list) as usize;
        if table == 0 { return None; }
        let method = |slot: u16| {
            let at = q(table + usize::from(slot)) as usize;
            (at != 0).then_some(at)
        };
        let mut ops = FlushPlan::new();
        let mut mask = merged_mask.unwrap_or_else(|| q(ctx + f.mask_at));
        let pso = q(state + 0x120) as usize;
        if q(ctx + f.pso_at) != pso as u64 &&
            (!f.main || q(state + 0x50) & 0x300000000000000 != 0x200000000000000) {
            if pso == 0 { return None; }
            ops.push(FlushOp::Write(ctx + f.pso_at, pso as u64));
            ops.push(FlushOp::Pipeline(method(ls::SET_PIPELINE)?, list, pso));
            if f.main {
                ops.push(FlushOp::Write(ctx + 0x123B0, 0));
                ops.push(FlushOp::Write(ctx + 0x12520, 0x3fffffdffff));
            }
        }
        let rs = q(state + 0x118) as usize;
        if q(ctx + f.rs_at) != rs as u64 {
            if rs == 0 { return None; }
            ops.push(FlushOp::Signature(method(ls::COMPUTE_ROOT_SIGNATURE)?, rs));
            ops.push(FlushOp::Write(ctx + f.rs_at, rs as u64));
            mask |= 0x70u64 << 32;
            ops.push(FlushOp::Write(ctx + f.mask_at, mask));
        }
        let obj = ctx + f.obj_at;
        let count = (obj.wrapping_add(0x1B1A0) as *const u32).read_unaligned();
        if count != 0 {
            // The model describes 256 entries. Require the already-created
            // list to match, rather than guessing a lazy creation contract.
            let barriers = barrier_recording::prepare_flush(obj)?;
            if barriers.list != list { return None; }
            ops.push(FlushOp::Barriers(barriers));
        }
        for i in 0..4usize {
            let param = b(state + 0x108 + i);
            if param == 0xff { continue; }
            let cur_at = ctx + f.cur_tables + i * 8;
            let cur = q(cur_at);
            let send = if (mask >> i) & 0x1011 != 0 || cur == 0 {
                let pending = q(ctx + f.pend_tables + i * 8);
                if pending == 0 { return None; } // title ring allocation
                ops.push(FlushOp::Write(cur_at, pending));
                Some(pending)
            } else if mask & (1 << 17) != 0 { Some(cur) } else { None };
            if let Some(address) = send {
                ops.push(FlushOp::Root(method(ls::COMPUTE_TABLE)?, u32::from(param), address));
            }
        }
        for (bit, first, count, saved, slot) in [
            (36, 0x110, 0x111, 0xDAC0, ls::COMPUTE_SRV),
            (37, 0x112, 0x113, 0xDB00, ls::COMPUTE_UAV),
        ] {
            if mask >> bit & 1 == 0 { continue; }
            let n = u32::from(b(state + count));
            // Only the documented eight-qword arrays, not adjoining fields.
            if n > 8 { return None; }
            if n != 0 {
                let first = u32::from(b(state + first));
                let entry = method(slot)?;
                for k in 0..n {
                    ops.push(FlushOp::Root(entry, first + k, q(ctx + saved + k as usize * 8)));
                }
            }
        }
        let n = u32::from(b(state + 0x10F));
        if mask >> 38 & 1 != 0 && n != 0 {
            ops.push(FlushOp::Constants(method(ls::COMPUTE_CONSTANTS)?,
                u32::from(b(state + 0x10E)), n, ctx + f.consts_at));
        }
        ops.push(FlushOp::Write(ctx + f.mask_at, 0));
        Some(ops)
    }
}

fn execute_flush(list: usize, ops: FlushPlan) {
    // SAFETY: the preflight obtained every entry from this live list's table.
    // Execute in model order; no fallback is possible after the first write.
    unsafe {
        for op in ops.ops[..ops.len].iter().flatten().copied() {
            match op {
                FlushOp::Write(at, v) => (at as *mut u64).write_unaligned(v),
                FlushOp::Pipeline(entry, list, pso) => {
                    std::ptr::copy_nonoverlapping((pso + 0x10) as *const u8,
                        (list + 0x544) as *mut u8, 32);
                    let call: extern "win64" fn(usize, usize) = std::mem::transmute(entry);
                    call(list, pso);
                }
                FlushOp::Signature(entry, rs) => {
                    let call: extern "win64" fn(usize, usize) = std::mem::transmute(entry);
                    call(list, rs);
                }
                FlushOp::Barriers(plan) => barrier_recording::execute_flush(plan),
                FlushOp::Root(entry, param, address) => {
                    let call: extern "win64" fn(usize, u32, u64) = std::mem::transmute(entry);
                    call(list, param, address);
                }
                FlushOp::Constants(entry, param, n, values) => {
                    let call: extern "win64" fn(usize, u32, u32, usize, u32) = std::mem::transmute(entry);
                    call(list, param, n, values, 0);
                }
            }
        }
    }
}

fn replace_flush(ctx: usize, f: Flavor) -> bool {
    let Some(ops) = prepare_flush(ctx, f, None) else { return false; };
    let list = unsafe { ((ctx + f.list_at) as *const usize).read_unaligned() };
    execute_flush(list, ops);
    true
}

extern "win64" fn flush_g_w(ctx: usize) {
    // SAFETY: the stub is the title's function with this signature.
    let orig: extern "win64" fn(usize) = unsafe { std::mem::transmute(COMPUTE_FLUSH.original()) };
    if REPLACE_FLUSH[0].load(Relaxed) {
        if replace_flush(ctx, FLAVOR_MAIN) {
            FLUSH_REPLACED[0].fetch_add(1, Relaxed);
        } else {
            FLUSH_FALLBACK[0].fetch_add(1, Relaxed);
            orig(ctx);
        }
        return;
    }
    let mut plan = Plan::default();
    if !flush_plan(&probe(), &mut plan, ctx, FLAVOR_MAIN) {
        COMPUTE_FLUSH.stats.calls.fetch_add(1, Relaxed);
        COMPUTE_FLUSH.stats.skip();
        return orig(ctx);
    }
    run(&COMPUTE_FLUSH, plan, || orig(ctx), |m, log| flush(m, log, ctx, FLAVOR_MAIN), args!(ctx));
}

extern "win64" fn flush_l_w(ctx: usize) {
    // SAFETY: as `flush_g_w`.
    let orig: extern "win64" fn(usize) = unsafe { std::mem::transmute(COMPUTE_FLUSH_L.original()) };
    if REPLACE_FLUSH[1].load(Relaxed) {
        if replace_flush(ctx, FLAVOR_LIST) {
            FLUSH_REPLACED[1].fetch_add(1, Relaxed);
        } else {
            FLUSH_FALLBACK[1].fetch_add(1, Relaxed);
            orig(ctx);
        }
        return;
    }
    let mut plan = Plan::default();
    if !flush_plan(&probe(), &mut plan, ctx, FLAVOR_LIST) {
        COMPUTE_FLUSH_L.stats.calls.fetch_add(1, Relaxed);
        COMPUTE_FLUSH_L.stats.skip();
        return orig(ctx);
    }
    run(&COMPUTE_FLUSH_L, plan, || orig(ctx), |m, log| flush(m, log, ctx, FLAVOR_LIST), args!(ctx));
}

// ---- the dispatch wrappers ----

/// The bits of the dirty mask that call the pre-draw callback.
const CALLBACK_BITS: u64 = 0x30000000000;
/// Dirty bits (lane 1 of the main pair) that set `0x700000F0FF` in lane 0.
const LANE0_BITS: u64 = 0x700000f0ff;

/// The prologue of the main-list wrappers: lane 0 and the mask become `(ctx[0x20] & masks) | old`, `ctx[0x20]` is
/// cleared, and the flush runs when anything is dirty (bits 40-41 with a callback: skipped). Returns lane 1 as it was
/// stored (before the flush cleared it), or none to skip.
fn main_prologue(m: &mut Mem, log: &mut Vec<Call>, ctx: usize) -> Option<u64> {
    let list = m.r64(ctx + 0x127C8);
    if list == 0 {
        return None;
    }
    let (c0, c1) = (m.g(DIRTY_MASKS, 8), m.g(DIRTY_MASKS + 8, 8));
    let pending = m.rd(ctx + 0x20, 8);
    let lane0 = (pending & c0) | m.rd(ctx + 0x12520, 8);
    let lane1 = (pending & c1) | m.rd(ctx + 0x12528, 8);
    m.wr(ctx + 0x12520, 8, lane0);
    m.wr(ctx + 0x12528, 8, lane1);
    m.wr(ctx + 0x20, 8, 0);
    let flush_now = if lane1 & CALLBACK_BITS != 0 {
        if m.rd(ctx + 0x122C0, 8) != 0 {
            return None;
        }
        true
    } else {
        lane1 != 0
    };
    if flush_now && flush(m, log, ctx, FLAVOR_MAIN) == Out::Skip {
        return None;
    }
    if lane1 & LANE0_BITS != 0 {
        let v = m.rd(ctx + 0x12520, 8) | LANE0_BITS;
        m.wr(ctx + 0x12520, 8, v);
    }
    Some(lane1)
}

/// The prologue of the compute-list wrappers: the flush runs when anything is dirty (callback bits with a callback:
/// skipped); the list must exist.
fn list_prologue(m: &mut Mem, log: &mut Vec<Call>, ctx: usize) -> Option<usize> {
    let list = m.r64(ctx + 0x12348);
    if list == 0 {
        return None;
    }
    let pending = m.rd(ctx + 0x20, 8);
    let flush_now = if pending & CALLBACK_BITS != 0 {
        if m.rd(ctx + 0x122C0, 8) != 0 {
            return None;
        }
        true
    } else {
        pending != 0
    };
    if flush_now && flush(m, log, ctx, FLAVOR_LIST) == Out::Skip {
        return None;
    }
    Some(list)
}

fn main_plan(probe: &Mem, ctx: usize) -> Option<Plan> {
    let mut p = Plan::default();
    p.add(ctx + 0x20, 8);
    p.add(ctx + 0x12520, 16);
    flush_plan(probe, &mut p, ctx, FLAVOR_MAIN).then_some(p)
}

fn list_plan(probe: &Mem, ctx: usize) -> Option<Plan> {
    let mut p = Plan::default();
    p.add(ctx + 0x20, 8);
    // The flush of the compute list keeps its mask in the same qword.
    if probe.r64(ctx + 0x12348) == 0 {
        return None;
    }
    flush_plan(probe, &mut p, ctx, FLAVOR_LIST).then_some(p)
}

/// A call whose plan cannot be made (the list does not exist yet): the original runs, ours leaves it out.
fn left_out<R>(s: &Shadow, orig: impl FnOnce() -> R) -> R {
    s.stats.calls.fetch_add(1, Relaxed);
    s.stats.skip();
    orig()
}

/// `DISPATCH_G` / `DISPATCH_C`: the prologue, then `Dispatch(list, x, y, z)` unless the list has room (inline packet).
pub fn model_dispatch(m: &mut Mem, log: &mut Vec<Call>, ctx: usize, main: bool, xyz: [u32; 3]) -> Out {
    let list = if main {
        if main_prologue(m, log, ctx).is_none() {
            return Out::Skip;
        }
        m.r64(ctx + 0x127C8)
    } else {
        match list_prologue(m, log, ctx) {
            Some(list) => list,
            None => return Out::Skip,
        }
    };
    if m.rd(list + 0x18, 8) < m.rd(list + 0x28, 8) {
        return Out::Skip; // an inline packet
    }
    log.push(calllog::list_call(ls::DISPATCH, list as u64, &xyz.map(u64::from), &[]));
    Out::Done
}

extern "win64" fn dispatch_g_w(ctx: usize, x: u32, y: u32, z: u32) {
    // SAFETY: the stub is the title's function with this signature (it ends in a tail call of the list's Dispatch).
    let orig: extern "win64" fn(usize, u32, u32, u32) = unsafe { std::mem::transmute(DISPATCH_G.original()) };
    if REPLACE_DISPATCH_G.load(Relaxed) {
        if replace_dispatch(ctx, FLAVOR_MAIN, x, y, z, REPLACE_FLUSH[0].load(Relaxed)) {
            DISPATCH_G_REPLACED.fetch_add(1, Relaxed);
        } else {
            DISPATCH_G_FALLBACK.fetch_add(1, Relaxed);
            orig(ctx, x, y, z);
        }
        return;
    }
    let Some(plan) = main_plan(&probe(), ctx) else {
        return left_out(&DISPATCH_G, || orig(ctx, x, y, z));
    };
    run(&DISPATCH_G, plan, || orig(ctx, x, y, z), |m, log| model_dispatch(m, log, ctx, true, [x, y, z]), args!(ctx, x, y, z));
}

/// The no-inline-room path of both documented dispatch models, including
/// supported dirty-state flushes when that replacement is also enabled.
/// Preflight the entire call before changing the pending mask or issuing work.
struct DispatchPlan {
    list: usize,
    entry: usize,
    lane0: u64,
    mask: u64,
    flush: Option<FlushPlan>,
}

fn prepare_dispatch(ctx: usize, f: Flavor, slot: u16, allow_flush: bool) -> Option<DispatchPlan> {
    if ctx == 0 { return None; }
    // SAFETY: live title context and list at the documented offsets; the
    // same ownership and synchronization contract as the original wrapper.
    unsafe {
        let read = |p: usize, offset: usize| (p.wrapping_add(offset) as *const usize).read_unaligned();
        let pending = read(ctx, 0x20) as u64;
        let list = read(ctx, f.list_at);
        if list == 0 || read(list, 0x18) < read(list, 0x28) { return None; }
        let table = read(list, 0);
        if table == 0 { return None; }
        let entry = read(table, usize::from(slot));
        if entry == 0 { return None; }
        let (lane0, mask) = if f.main {
            // A clean pending word does not need to read the image's masks.
            let (c0, c1) = if pending == 0 { (0, 0) } else {
                if base() == 0 { return None; }
                (read(base(), DIRTY_MASKS) as u64, read(base(), DIRTY_MASKS + 8) as u64)
            };
            ((pending & c0) | read(ctx, 0x12520) as u64,
             (pending & c1) | read(ctx, 0x12528) as u64)
        } else { (0, pending) };
        if mask & CALLBACK_BITS != 0 && read(ctx, 0x122C0) != 0 { return None; }
        let ops = if mask != 0 {
            if !allow_flush { return None; }
            let ops = prepare_flush(ctx, f, Some(mask))?;
            Some(ops)
        } else { None };
        Some(DispatchPlan { list, entry, lane0, mask, flush: ops })
    }
}

fn execute_dispatch_prologue(ctx: usize, f: Flavor, plan: DispatchPlan) -> (usize, usize) {
    let DispatchPlan { list, entry, lane0, mask, flush } = plan;
    // SAFETY: entire plan preflighted against live recording-thread objects.
    unsafe {
        let write = |at: usize, v: u64| (at as *mut u64).write_unaligned(v);
        if f.main {
            write(ctx + 0x12520, lane0);
            write(ctx + 0x12528, mask);
            write(ctx + 0x20, 0);
        }
        if let Some(ops) = flush {
            execute_flush(list, ops);
            FLUSH_REPLACED[usize::from(!f.main)].fetch_add(1, Relaxed);
        }
        if f.main && mask & LANE0_BITS != 0 {
            write(ctx + 0x12520, ((ctx + 0x12520) as *const u64).read_unaligned() | LANE0_BITS);
        }
        (list, entry)
    }
}

fn replace_dispatch(ctx: usize, f: Flavor, x: u32, y: u32, z: u32, allow_flush: bool) -> bool {
    if compute_continuation::enabled() {
        return compute_continuation::dispatch(ctx,f,x,y,z);
    }
    let Some(plan) = prepare_dispatch(ctx, f, ls::DISPATCH, allow_flush) else { return false; };
    let (list, entry) = execute_dispatch_prologue(ctx, f, plan);
    unsafe {
        let dispatch: extern "win64" fn(usize, u32, u32, u32) = std::mem::transmute(entry);
        dispatch(list, x, y, z);
        true
    }
}

extern "win64" fn dispatch_c_w(ctx: usize, x: u32, y: u32, z: u32) {
    // SAFETY: as `dispatch_g_w`.
    let orig: extern "win64" fn(usize, u32, u32, u32) = unsafe { std::mem::transmute(DISPATCH_C.original()) };
    if REPLACE_DISPATCH_C.load(Relaxed) {
        if replace_dispatch(ctx, FLAVOR_LIST, x, y, z, REPLACE_FLUSH[1].load(Relaxed)) {
            DISPATCH_C_REPLACED.fetch_add(1, Relaxed);
        } else {
            DISPATCH_C_FALLBACK.fetch_add(1, Relaxed);
            orig(ctx, x, y, z);
        }
        return;
    }
    let Some(plan) = list_plan(&probe(), ctx) else {
        return left_out(&DISPATCH_C, || orig(ctx, x, y, z));
    };
    run(&DISPATCH_C, plan, || orig(ctx, x, y, z), |m, log| model_dispatch(m, log, ctx, false, [x, y, z]), args!(ctx, x, y, z));
}

/// The `ExecuteIndirect(list, signature, 1, resource, offset, 0, 0)` of the wrappers.
fn indirect_call(list: usize, signature: usize, resource: usize, offset: u64) -> Call {
    calllog::list_call(ls::EXECUTE_INDIRECT, list as u64, &[signature as u64, 1, resource as u64, offset, 0, 0], &[])
}

/// `INDIRECT_G`: the prologue, then ExecuteIndirect on the argument object's resource.
pub fn model_indirect_g(m: &mut Mem, log: &mut Vec<Call>, ctx: usize, arg: usize, offset: u32) -> Out {
    if main_prologue(m, log, ctx).is_none() {
        return Out::Skip;
    }
    let list = m.r64(ctx + 0x127C8);
    let extra = if m.rd(arg + 0x10, 2) & 0x2040 != 0 { m.rd(arg + 0x14, 4) as u32 } else { 0 };
    let at = u64::from(extra.wrapping_add(offset));
    log.push(indirect_call(list, m.g(SIG_DISPATCH, 8) as usize, m.r64(arg + 0x20), at));
    Out::Done
}

/// `INDIRECT_G_RING`: the same with the arguments in the constant ring.
pub fn model_indirect_ring(m: &mut Mem, log: &mut Vec<Call>, ctx: usize, ptr: usize, offset: u32) -> Out {
    if main_prologue(m, log, ctx).is_none() {
        return Out::Skip;
    }
    let list = m.r64(ctx + 0x127C8);
    let at = (ptr as u64).wrapping_add(u64::from(offset)).wrapping_sub(m.g(RING_CURSOR_BASE, 8));
    log.push(indirect_call(list, m.g(SIG_DISPATCH, 8) as usize, m.g(RING_RESOURCE, 8) as usize, at));
    Out::Done
}

/// `INDIRECT_MESH`: the compute-list prologue, then the mesh signature's ExecuteIndirect.
pub fn model_indirect_mesh(m: &mut Mem, log: &mut Vec<Call>, ctx: usize, ptr: usize) -> Out {
    let Some(list) = list_prologue(m, log, ctx) else {
        return Out::Skip;
    };
    let at = (ptr as u64).wrapping_sub(m.g(RING_CURSOR_BASE, 8));
    log.push(indirect_call(list, m.g(SIG_MESH, 8) as usize, m.g(RING_RESOURCE, 8) as usize, at));
    Out::Done
}

/// Compute only checked offsets; do not dereference ring argument data here.
fn indirect_arguments(image: usize, kind: usize, arg: usize, offset: u32) -> Option<(usize, usize, u64)> {
    if image == 0 || arg == 0 { return None; }
    unsafe {
        let g = |o: usize| ((image + o) as *const usize).read_unaligned();
        let signature = g(if kind == 2 { SIG_MESH } else { SIG_DISPATCH });
        let (resource, at) = if kind == 0 {
            let flags = ((arg + 0x10) as *const u16).read_unaligned();
            let extra = if flags & 0x2040 != 0 { ((arg + 0x14) as *const u32).read_unaligned() } else { 0 };
            (((arg + 0x20) as *const usize).read_unaligned(), u64::from(extra.checked_add(offset)?))
        } else {
            let cpu = g(RING_CURSOR_BASE);
            let size = g(RING_SIZE);
            if cpu == 0 || g(RING_BLOCK_BASE) != cpu || cpu.checked_add(size).is_none() { return None; }
            let relative = arg.checked_sub(cpu)?;
            let at = relative.checked_add(offset as usize)?;
            if at.checked_add(12)? > size { return None; }
            let resource=g(RING_RESOURCE);
            if !super::ring_backing::indirect_ready(image,resource,at as u64,12) {return None;}
            (resource, at as u64)
        };
        (signature != 0 && resource != 0 && at & 3 == 0).then_some((signature, resource, at))
    }
}

fn replace_indirect(ctx: usize, kind: usize, arg: usize, offset: u32, allow_flush: bool) -> bool {
    if compute_continuation::enabled() {
        return compute_continuation::indirect(ctx,kind,arg,offset);
    }
    let Some((signature, resource, at)) = indirect_arguments(base(), kind, arg, offset) else { return false; };
    // SAFETY: live argument/signature objects are required by the original call.
    if !unsafe { victory_gpu::list::single_dispatch_arguments_fit(signature, resource, at, kind == 2) } {
        return false;
    }
    let f = if kind == 2 { FLAVOR_LIST } else { FLAVOR_MAIN };
    let Some(plan) = prepare_dispatch(ctx, f, ls::EXECUTE_INDIRECT, allow_flush) else { return false; };
    let (list, entry) = execute_dispatch_prologue(ctx, f, plan);
    unsafe {
        let call: extern "win64" fn(usize, usize, u32, usize, u64, usize, u64) = std::mem::transmute(entry);
        call(list, signature, 1, resource, at, 0, 0);
    }
    true
}

extern "win64" fn indirect_g_w(ctx: usize, arg: usize, offset: u32) {
    // SAFETY: the stub is the title's function with this signature.
    let orig: extern "win64" fn(usize, usize, u32) = unsafe { std::mem::transmute(INDIRECT_G.original()) };
    if REPLACE_INDIRECT[0].load(Relaxed) {
        if replace_indirect(ctx, 0, arg, offset, REPLACE_FLUSH[0].load(Relaxed)) {
            INDIRECT_REPLACED[0].fetch_add(1, Relaxed);
        } else {
            INDIRECT_FALLBACK[0].fetch_add(1, Relaxed);
            orig(ctx, arg, offset);
        }
        return;
    }
    let Some(plan) = main_plan(&probe(), ctx) else {
        return left_out(&INDIRECT_G, || orig(ctx, arg, offset));
    };
    run(&INDIRECT_G, plan, || orig(ctx, arg, offset), |m, log| model_indirect_g(m, log, ctx, arg, offset), args!(ctx, arg, offset));
}

extern "win64" fn indirect_ring_w(ctx: usize, ptr: usize, offset: u32) {
    // SAFETY: as `indirect_g_w`.
    let orig: extern "win64" fn(usize, usize, u32) = unsafe { std::mem::transmute(INDIRECT_G_RING.original()) };
    if REPLACE_INDIRECT[1].load(Relaxed) {
        if replace_indirect(ctx, 1, ptr, offset, REPLACE_FLUSH[0].load(Relaxed)) {
            INDIRECT_REPLACED[1].fetch_add(1, Relaxed);
        } else {
            INDIRECT_FALLBACK[1].fetch_add(1, Relaxed);
            orig(ctx, ptr, offset);
        }
        return;
    }
    let Some(plan) = main_plan(&probe(), ctx) else {
        return left_out(&INDIRECT_G_RING, || orig(ctx, ptr, offset));
    };
    run(
        &INDIRECT_G_RING,
        plan,
        || orig(ctx, ptr, offset),
        |m, log| model_indirect_ring(m, log, ctx, ptr, offset),
        args!(ctx, ptr, offset),
    );
}

extern "win64" fn indirect_mesh_w(ctx: usize, ptr: usize) {
    // SAFETY: as `indirect_g_w`.
    let orig: extern "win64" fn(usize, usize) = unsafe { std::mem::transmute(INDIRECT_MESH.original()) };
    if REPLACE_INDIRECT[2].load(Relaxed) {
        if replace_indirect(ctx, 2, ptr, 0, REPLACE_FLUSH[1].load(Relaxed)) {
            INDIRECT_REPLACED[2].fetch_add(1, Relaxed);
        } else {
            INDIRECT_FALLBACK[2].fetch_add(1, Relaxed);
            orig(ctx, ptr);
        }
        return;
    }
    let Some(plan) = list_plan(&probe(), ctx) else {
        return left_out(&INDIRECT_MESH, || orig(ctx, ptr));
    };
    run(&INDIRECT_MESH, plan, || orig(ctx, ptr), |m, log| model_indirect_mesh(m, log, ctx, ptr), args!(ctx, ptr));
}

#[cfg(test)]
#[path = "compute_flush_gpu_test.rs"]
mod compute_flush_gpu_test;

#[cfg(test)]
#[path = "compute_indirect_test.rs"]
mod compute_indirect_test;

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    /// The fake image base the globals sit at.
    const B: usize = 0x1000_0000;

    /// Sparse fake memory: unset bytes read as zero.
    struct Fake(RefCell<BTreeMap<usize, u8>>, usize);

    impl Fake {
        fn new() -> Fake {
            Fake(RefCell::new(BTreeMap::new()), B)
        }
        fn with_base(base: usize) -> Fake {
            Fake(RefCell::new(BTreeMap::new()), base)
        }
        fn set(&self, addr: usize, n: usize, v: u64) {
            self.setb(addr, &v.to_le_bytes()[..n]);
        }
        fn setb(&self, addr: usize, bytes: &[u8]) {
            for (i, b) in bytes.iter().enumerate() {
                self.0.borrow_mut().insert(addr + i, *b);
            }
        }
        fn global(&self, off: usize, n: usize, v: u64) {
            self.set(self.1 + off, n, v);
        }
        fn read(&self, addr: usize, n: usize) -> Vec<u8> {
            (0..n).map(|i| self.0.borrow().get(&(addr + i)).copied().unwrap_or(0)).collect()
        }
        /// Runs `model` over `plan`'s regions as the snapshot method does; returns the result, the log and what the
        /// regions hold afterwards. The fake memory itself is not changed.
        fn exec(&self, plan: &Plan, model: impl FnOnce(&mut Mem, &mut Vec<Call>) -> Out) -> (Out, Vec<Call>, After) {
            let mut scratch: Vec<Vec<u8>> = plan.0.iter().map(|&(a, n)| self.read(a, n)).collect();
            let real = |a: usize, n: usize| self.read(a, n);
            let mut log = Vec::new();
            let (out, stray) = {
                let mut m = Mem::new(&plan.0, &mut scratch, &real, self.1);
                let out = model(&mut m, &mut log);
                (out, m.stray)
            };
            assert!(!stray, "the model wrote outside its regions");
            (out, log, After { regions: plan.0.clone(), scratch })
        }
        /// Runs `f` with a view of this memory that has no regions (what the plans use).
        fn with_probe<R>(&self, f: impl FnOnce(&Mem) -> R) -> R {
            let real = |a: usize, n: usize| self.read(a, n);
            let m = Mem::new(&[], &mut [], &real, self.1);
            f(&m)
        }
    }

    struct After {
        regions: Vec<(usize, usize)>,
        scratch: Vec<Vec<u8>>,
    }

    impl After {
        fn bytes(&self, addr: usize, n: usize) -> Vec<u8> {
            let i = self.regions.iter().position(|&(a, l)| addr >= a && addr + n <= a + l).expect("in a region");
            let off = addr - self.regions[i].0;
            self.scratch[i][off..off + n].to_vec()
        }
        fn rd(&self, addr: usize, n: usize) -> u64 {
            self.bytes(addr, n).iter().rev().fold(0, |v, b| v << 8 | u64::from(*b))
        }
    }

    fn word(d: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(d[at..at + 4].try_into().unwrap())
    }

    fn qword(d: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(d[at..at + 8].try_into().unwrap())
    }

    /// The globals the models read, and a device object whose flag byte is `flag`.
    fn globals(f: &Fake, flag: u8) {
        f.global(DEVICE, 8, 0x5000_0000);
        f.set(0x5000_0000 + 0x18, 1, u64::from(flag));
        f.global(REMAP_CPU, 8, 0x8000_0000);
        f.global(REMAP_SIZE, 8, 0x1000);
        f.global(REMAP_GPU, 8, 0xC000_0000);
        f.global(FORMAT_PAIR, 8, 0x0000_0001_0000_0000);
        f.global(INCREMENT, 4, 32);
        // element bits of the layout table: code 1 -> 8, 0x27 -> 32, 0x30 -> 4; the view field table holds other numbers
        f.global(FORMAT_SIZES, 4, 8);
        f.global(FORMAT_SIZES + 0x26 * 4, 4, 32);
        f.global(FORMAT_SIZES + 0x2F * 4, 4, 4);
        f.global(FORMAT_ELEMS + 0x26 * 4, 4, 0x55);
        f.global(FORMAT_ELEMS + 0x1B * 4, 4, 0x66);
    }

    #[test]
    fn format_elements_and_counts() {
        let table = |i: usize| (i as u32 + 1) * 10;
        assert_eq!(format_elem(0, table), 0);
        assert_eq!(format_elem(0x80, table), 0, "a negative byte");
        assert_eq!(format_elem(1, table), 10);
        assert_eq!(format_elem(0x7F, table), 1270);
        assert_eq!(buffer_elements(0x100, 16, 8), 16, "the stride decides");
        assert_eq!(buffer_elements(0x100, 0, 32), 0x40, "bits / 8 bytes an element");
        assert_eq!(buffer_elements(0x100, 0, 4), 1, "under 8 bits: one element");
        assert_eq!(buffer_elements(0x1_0000_0100, 1, 0), 0x100, "the low dword of the quotient");
    }

    #[test]
    fn a_model_that_writes_outside_its_regions_is_caught() {
        let f = Fake::new();
        let mut plan = Plan::default();
        plan.add(0x100, 8);
        let real = |a: usize, n: usize| f.read(a, n);
        let mut scratch = vec![vec![0u8; 8]];
        let mut m = Mem::new(&plan.0, &mut scratch, &real, B);
        m.wr(0x100, 8, 7);
        assert!(!m.stray);
        assert_eq!(m.rd(0x104, 4), 0, "reads see the writes");
        assert_eq!(m.rd(0x100, 2), 7);
        m.wr(0x200, 8, 7);
        assert!(m.stray);
    }

    // The check is a debug assertion: not there in release-based profiles (diag).
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "regions overlap")]
    fn overlapping_regions_are_refused() {
        let mut p = Plan::default();
        p.add(0x100, 16);
        p.add(0x108, 8);
    }

    #[test]
    fn a_placed_buffer_view_with_a_stride() {
        let f = Fake::new();
        globals(&f, 1);
        let l = 0x4000_0000;
        let slot = 0x1B; // index 6, bit 3
        let rec = l + 6 * 32 + 0x1FA20;
        f.set(rec + 0x18, 8, 0xDEAD_0000);
        f.set(l - 0x12760, 8, 0x100); // the dirty mask so far
        let plan = placed_buf_plan(l, slot, 0x12740, 0x12760);
        let (out, log, after) =
            f.exec(&plan, |m, log| model_placed_buf(m, log, l, slot, 0x8000_0100, 0x100, 16, 0x1C, 0x12740, 0x12760));
        assert_eq!(out, Out::Done);
        assert_eq!(after.rd(l + 6 * 8 - 0x12740, 8), rec as u64, "the record's address goes in the table");
        assert_eq!(after.rd(l - 0x12760, 8), 0x108, "bit 3 of the mask");
        let [c] = &log[..] else { panic!("one device call") };
        assert_eq!((c.slot, c.handle, c.args), (calllog::PLACED_SRV, 0xDEAD_0000, [0, 0, 0, 56]));
        let d = c.desc.as_ref().unwrap();
        assert_eq!(d.len(), 120);
        // the resource description
        assert_eq!((word(d, 0), qword(d, 8), qword(d, 16), qword(d, 24)), (1, 0, 0x100, 0x0001_0001_0000_0001));
        assert_eq!((qword(d, 32), qword(d, 40), word(d, 48)), (1 << 32, 1 << 32, 0));
        // the view: format, buffer, mapping, no first element, 16 elements of 16 bytes, no raw flag, remapped address
        assert_eq!((word(d, 56), word(d, 60), word(d, 64)), (0x1C, 1, 0x1688));
        assert_eq!((qword(d, 72), word(d, 80), word(d, 84), word(d, 88)), (0, 16, 16, 0));
        assert_eq!(qword(d, 96), 0xC000_0100);
        assert_eq!(word(d, 104), 0x66, "the view's own table, not the layout table");
        assert_eq!(&c.mask.as_ref().unwrap()[4..8], &[0; 4], "padding is not compared");
    }

    #[test]
    fn a_raw_placed_buffer_view_takes_its_element_from_the_format() {
        let f = Fake::new();
        globals(&f, 1);
        let l = 0x4000_0000;
        let slot = 0x0A; // index 2, bit 2
        let rec = l + 2 * 32 + 0x1FA20;
        f.set(rec + 0x18, 8, 0xBEEF);
        let plan = placed_buf_plan(l, slot, 0x122C0, 0x122E0);
        let (_, log, after) =
            f.exec(&plan, |m, log| model_placed_buf(m, log, l, slot, 0x9000_0000, 0x80, 0, 0x27, 0x122C0, 0x122E0));
        let d = log[0].desc.as_ref().unwrap();
        assert_eq!((word(d, 80), word(d, 84), word(d, 88)), (0x80 / 4, 0, 1), "32-bit elements, raw");
        assert_eq!(qword(d, 96), 0x9000_0000, "outside the remap range: unchanged");
        assert_eq!(word(d, 104), 0x55);
        assert_eq!(after.rd(l - 0x122E0, 8), 4);
        assert_eq!(after.rd(l + 2 * 8 - 0x122C0, 8), rec as u64);
    }

    #[test]
    fn the_scratch_view_is_copied_into_the_table() {
        let f = Fake::new();
        globals(&f, 1);
        let (tls, owner, packed) = (0x6000_0000, 0x7000_0000, 0x7100_0000);
        let block = 0x6200_0000usize;
        f.set(tls + 3 * 8, 8, block as u64);
        f.set(block + 8, 1, 1);
        f.set(block + 0x1294, 1, 2);
        f.set(block + 0x12D8, 4, 0b100); // bit 2: the carry
        f.global(SCRATCH_SLOTS + 3 * 8, 8, 0xABC0);
        f.set(owner + 0x10, 8, 0x7200_0000);
        f.set(packed + 2, 2, 0xFC05); // index 5
        let plan = Plan::default();
        let (out, log, _) = f.exec(&plan, |m, log| {
            let tls = scratch_tls_snapshot(m, tls, 3, 0x12DC);
            let dest = scratch_dest(m, owner, packed);
            let gpu = m.to_gpu(0x8000_0010) as u64;
            let pair = m.g(FORMAT_PAIR, 8);
            let device_flag = m.device_flag();
            model_scratch(m, log, tls, dest, gpu, pair, device_flag)
        });
        assert_eq!(out, Out::Done);
        assert_eq!(log.len(), 2);
        assert_eq!((log[0].slot, log[0].handle), (calllog::PLACED_SRV, 0xABC0));
        let d = log[0].desc.as_ref().unwrap();
        assert_eq!((qword(d, 16), word(d, 56 + 24), word(d, 56 + 28)), (0x7FC, 1, 0x7FC));
        assert_eq!(qword(d, 56 + 40), 0xC000_0010);
        assert_eq!((log[1].slot, log[1].args), (calllog::COPY_SIMPLE, [1, 0x7200_0000 + 5 * 32, 0xABC0, 0]));
        // the first use of a thread is left out
        f.set(block + 8, 1, 0);
        let (out, _, _) = f.exec(&plan, |m, log| {
            let tls = scratch_tls_snapshot(m, tls, 3, 0x12DC);
            let dest = scratch_dest(m, owner, packed);
            let gpu = m.to_gpu(0x8000_0010) as u64;
            let pair = m.g(FORMAT_PAIR, 8);
            let device_flag = m.device_flag();
            model_scratch(m, log, tls, dest, gpu, pair, device_flag)
        });
        assert_eq!(out, Out::Skip);
    }

    #[test]
    fn a_constant_buffer_record_with_the_device_flag_set() {
        let f = Fake::new();
        globals(&f, 1);
        let l = 0x4000_0000;
        let slot = 0x0E; // index 3, bit 2
        let rec = l + 3 * 64 - 0xB340;
        f.set(rec + 0x38, 8, 0x7777);
        f.set(rec + 0xC, 4, 0xABCD_E123);
        f.set(l - 0x12760, 8, 1);
        let plan = f.with_probe(|p| cbv_plan(p, l, slot, CBV_G));
        let (out, log, after) = f.exec(&plan, |m, log| model_cbv(m, log, l, slot, 0xA000_0000, 0x40, 0x123, CBV_G));
        assert_eq!(out, Out::Done);
        assert_eq!((after.rd(rec + 8, 4), after.rd(rec + 0xC, 2), after.rd(rec + 0x14, 4)), (0x12, 0xE010, 0x40));
        assert_eq!(after.rd(rec + 0x20, 8), 0);
        assert_eq!(after.rd(l - 0x12760, 8), 1 | 0x4000, "bit 12 + 2");
        assert_eq!(after.rd(l + 3 * 8 - 0xD240, 8), rec as u64);
        let [c] = &log[..] else { panic!("one device call") };
        assert_eq!((c.slot, c.handle), (calllog::CREATE_CBV, 0x7777));
        let d = c.desc.as_ref().unwrap();
        assert_eq!((qword(d, 0), word(d, 8)), (0xA000_0040, 0x130), "address, size rounded to 16");
        assert_eq!(c.mask.as_ref().unwrap()[12..], [0; 4], "the fourth dword is not compared");
    }

    #[test]
    fn a_constant_buffer_record_with_the_flag_clear_writes_the_descriptor() {
        let f = Fake::new();
        globals(&f, 0);
        let l = 0x4000_0000;
        let rec = l - 0xAEC0; // index 0
        f.set(rec + 0x38, 8, 0x8000);
        let plan = f.with_probe(|p| cbv_plan(p, l, 0, CBV_C));
        assert!(plan.0.contains(&(0x8000, 16)));
        let (_, log, after) = f.exec(&plan, |m, log| model_cbv(m, log, l, 0, 0x1000, 0x10, 0x30, CBV_C));
        assert!(log.is_empty());
        assert_eq!(after.rd(0x8000, 8), 0x1010 + (1 << 52));
        assert_eq!(after.rd(0x8008, 8), 0x2_403C_0000_0000 | 3);
        assert_eq!(after.rd(l - 0x122E0, 8), 0x1000);
    }

    /// A list object with barrier arrays: `groups` groups, the last of `last_type`, `barriers` barriers so far.
    fn barrier_object(f: &Fake, groups: u32, last_type: u32, barriers: u32) -> usize {
        let obj = 0x4000_0000 + 0x12780;
        f.set(obj + 0x1B1A0, 4, u64::from(groups));
        f.set(obj + 0x1B1AC, 4, u64::from(barriers));
        if groups != 0 {
            f.set(obj + 0xA0 + (groups as usize - 1) * 16, 4, u64::from(last_type));
        }
        obj
    }

    fn barrier_description(f: &Fake) -> usize {
        let (ptr, desc, tex, res) = (0x7000_0000, 0x7100_0000, 0x7200_0000, 0x7300_0000);
        f.set(ptr, 8, desc as u64);
        f.set(desc, 2, 2); // usage before
        f.set(desc + 0x10, 2, 3); // usage after
        f.set(desc + 8, 8, tex as u64);
        f.set(tex + 0x12295, 1, 1);
        f.set(desc + 0x18, 8, res as u64);
        f.set(res + 0x20, 8, 0xFEED_0000);
        ptr
    }

    #[test]
    fn the_barrier_builder_starts_a_group_and_fills_a_record() {
        let f = Fake::new();
        let obj = barrier_object(&f, 0, 0, 0);
        let ptr = barrier_description(&f);
        let (plan, group_at, rec, fresh) = f.with_probe(|p| barrier_plan(p, obj)).unwrap();
        assert_eq!((group_at, rec, fresh), (obj + 0xA0, obj + 0x11178 + 40, true));
        let (out, _, after) = f.exec(&plan, |m, _| model_barrier_add(m, obj, ptr, group_at, rec, fresh));
        assert_eq!(out, Out::Done);
        assert_eq!(after.rd(obj + 0x1B1A0, 4), 1);
        assert_eq!(after.rd(obj + 0x1B1AC, 4), 1);
        assert_eq!((after.rd(group_at, 4), after.rd(group_at + 4, 4)), (2, 1), "a buffer group with one barrier");
        assert_eq!(after.rd(group_at + 8, 8), rec as u64, "pointing at its first barrier");
        assert_eq!(after.rd(rec, 4), u64::from(usage_sync(2, true, false)));
        assert_eq!(after.rd(rec + 4, 4), u64::from(usage_sync(3, true, false)));
        assert_eq!(after.rd(rec + 8, 4), u64::from(usage_access(2, false)));
        assert_eq!(after.rd(rec + 12, 4), u64::from(usage_access(3, false)));
        assert_eq!(
            (after.rd(rec + 0x10, 8), after.rd(rec + 0x18, 8), after.rd(rec + 0x20, 8)),
            (0xFEED_0000, 0, u64::MAX)
        );
        assert_eq!(after.rd(obj - 0x12780 + 0x24, 1), 2);
    }

    #[test]
    fn the_barrier_builder_joins_the_last_buffer_group_or_starts_another() {
        let f = Fake::new();
        // join: the last of 3 groups is a buffer group, 5 barriers so far
        assert_eq!(barrier_slot(3, 2, 5), Some((3, false, 6)));
        // another: the last is a texture group
        assert_eq!(barrier_slot(3, 1, 5), Some((4, true, 6)));
        assert_eq!(barrier_slot(0, 0, 0), Some((1, true, 1)));
        // full: 0x100 groups with the last not a buffer group, or 0x400 barriers
        assert_eq!(barrier_slot(0x100, 1, 0), None);
        assert_eq!(barrier_slot(0x100, 2, 0), Some((0x100, false, 1)));
        assert_eq!(barrier_slot(1, 2, 0x400), None);
        let obj = barrier_object(&f, 3, 2, 5);
        let ptr = barrier_description(&f);
        let (plan, group_at, rec, fresh) = f.with_probe(|p| barrier_plan(p, obj)).unwrap();
        f.set(group_at + 4, 4, 4);
        f.set(group_at + 8, 8, 0x1234);
        let (plan2, ..) = f.with_probe(|p| barrier_plan(p, obj)).unwrap();
        assert_eq!(plan.0, plan2.0);
        let (_, _, after) = f.exec(&plan, |m, _| model_barrier_add(m, obj, ptr, group_at, rec, fresh));
        assert_eq!(
            (after.rd(group_at + 4, 4), after.rd(group_at + 8, 8)),
            (5, 0x1234),
            "the first barrier's pointer stays"
        );
        assert_eq!(after.rd(obj + 0x1B1A0, 4), 3);
        assert_eq!(after.rd(obj + 0x1B1AC, 4), 6);
        let full = barrier_object(&Fake::new(), 0x100, 1, 0);
        let g = Fake::new();
        barrier_object(&g, 0x100, 1, 0);
        assert!(g.with_probe(|p| barrier_plan(p, full)).is_none());
    }

    #[test]
    fn the_barrier_flush_sends_the_groups_and_clears_the_counts() {
        let f = Fake::new();
        let obj = barrier_object(&f, 2, 2, 3);
        let list = 0x4400_0000;
        f.set(obj + 0x48, 8, list as u64);
        // group 1: a global group (type 0, count 1); group 2: a buffer group of 2 barriers at obj + 0x11200
        f.set(obj + 0xA0, 4, 0);
        f.set(obj + 0xA0 + 4, 4, 1);
        f.set(obj + 0xB0, 4, 2);
        f.set(obj + 0xB0 + 4, 4, 2);
        f.set(obj + 0xB0 + 8, 8, (obj + 0x11200) as u64);
        f.setb(obj + 0x11200, &[0xAA; 80]);
        f.set(obj + 0x1B1B0, 8, 99);
        let mut plan = Plan::default();
        barrier_flush_plan(&mut plan, obj);
        let (out, log, after) = f.exec(&plan, |m, log| model_barrier_flush(m, log, obj));
        assert_eq!(out, Out::Done);
        let [c] = &log[..] else { panic!("one list call") };
        assert_eq!((c.slot, c.args[0], c.handle), (calllog::LIST_BASE + 0x490, 2, list as u64));
        assert_eq!(c.desc.as_ref().unwrap().len(), 32 + 80, "two headers and the two buffer barriers");
        assert_eq!(&c.desc.as_ref().unwrap()[32..36], &[0xAA; 4]);
        assert_eq!((after.rd(obj + 0x1B1A0, 8), after.rd(obj + 0x1B1A8, 8), after.rd(obj + 0x1B1B0, 8)), (0, 0, 0));
        assert!(calllog::describe(c).contains("+0x490"), "{}", calllog::describe(c));
        // no list yet: left to the original
        f.set(obj + 0x48, 8, 0);
        assert_eq!(f.exec(&plan, |m, log| model_barrier_flush(m, log, obj)).0, Out::Skip);
    }

    /// A context with one pending pipeline change, root signature change, table, root SRVs and constants.
    fn flush_context(f: &Fake, flavor: Flavor) -> (usize, usize, usize) {
        let ctx = 0x2000_0000;
        let (list, state, pso) = (0x3000_0000, 0x4000_0000, 0x5000_0000);
        f.set(ctx + flavor.list_at, 8, list as u64);
        f.set(ctx + 0x10, 8, state as u64);
        f.set(state + 0x120, 8, pso as u64);
        f.setb(pso + 0x10, &(1..=32u8).collect::<Vec<_>>());
        f.set(state + 0x118, 8, 0xABC);
        f.setb(state + 0x108, &[2, 0xFF, 0xFF, 0xFF]);
        f.set(ctx + flavor.pend_tables, 8, 0x7700);
        f.set(state + 0x110, 1, 5);
        f.set(state + 0x111, 1, 2);
        f.set(ctx + 0xDAC0, 8, 0xAA00);
        f.set(ctx + 0xDAC8, 8, 0xAA10);
        f.set(state + 0x10E, 1, 7);
        f.set(state + 0x10F, 1, 3);
        f.setb(ctx + flavor.consts_at, &[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]);
        // dirty: table 0 (bit 0), root SRVs (36) and constants (38)
        f.set(ctx + flavor.mask_at, 8, 1 | 1 << 36 | 1 << 38);
        (ctx, list, state)
    }

    fn plan_of(f: &Fake, ctx: usize, flavor: Flavor) -> Plan {
        let mut plan = Plan::default();
        assert!(f.with_probe(|p| flush_plan(p, &mut plan, ctx, flavor)));
        plan
    }

    #[test]
    fn a_main_flush_sends_what_is_dirty_in_order() {
        let f = Fake::new();
        let (ctx, list, _) = flush_context(&f, FLAVOR_MAIN);
        let plan = plan_of(&f, ctx, FLAVOR_MAIN);
        let (out, log, after) = f.exec(&plan, |m, log| flush(m, log, ctx, FLAVOR_MAIN));
        assert_eq!(out, Out::Done);
        let offsets: Vec<u16> = log.iter().map(|c| c.slot - calllog::LIST_BASE).collect();
        assert_eq!(offsets, [0xC8, 0x108, 0x118, 0x158, 0x158, 0x138]);
        assert!(log.iter().all(|c| c.handle == list as u64));
        assert_eq!(log[0].args[0], 0x5000_0000);
        assert_eq!(log[1].args[0], 0xABC);
        assert_eq!(&log[2].args[..2], &[2, 0x7700]);
        assert_eq!((&log[3].args[..2], &log[4].args[..2]), (&[5, 0xAA00][..], &[6, 0xAA10][..]));
        assert_eq!(&log[5].args[..3], &[7, 3, 0]);
        assert_eq!(log[5].desc.as_deref(), Some(&[1u8, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0][..]));
        // the context after: caches, the pipeline's bytes in the list, the table sent, the two resets, the mask clear
        assert_eq!((after.rd(ctx + 0x32148, 8), after.rd(ctx + 0x32150, 8)), (0x5000_0000, 0xABC));
        assert_eq!(after.bytes(list + 0x544, 32), (1..=32u8).collect::<Vec<_>>());
        assert_eq!(after.rd(ctx + 0x479E0, 8), 0x7700);
        assert_eq!((after.rd(ctx + 0x123B0, 8), after.rd(ctx + 0x12520, 8)), (0, 0x3fffffdffff));
        assert_eq!(after.rd(ctx + 0x12528, 8), 0, "the mask is cleared at the end");
    }

    #[test]
    fn the_compute_list_flush_has_its_own_places() {
        let f = Fake::new();
        let (ctx, list, _) = flush_context(&f, FLAVOR_LIST);
        let plan = plan_of(&f, ctx, FLAVOR_LIST);
        let (out, log, after) = f.exec(&plan, |m, log| flush(m, log, ctx, FLAVOR_LIST));
        assert_eq!(out, Out::Done);
        assert_eq!(log.len(), 6);
        assert_eq!((after.rd(ctx + 0x31CC8, 8), after.rd(ctx + 0x31CD0, 8)), (0x5000_0000, 0xABC));
        assert_eq!(after.rd(ctx + 0x31D00, 8), 0x7700);
        assert_eq!(after.rd(ctx + 0x20, 8), 0);
        assert_eq!(after.bytes(list + 0x544, 4), [1, 2, 3, 4]);
        // nothing else was written: the main flush's fields are not in this plan
        assert!(plan.0.iter().all(|&(a, _)| a != ctx + 0x123B0));
    }

    #[test]
    fn nothing_changed_nothing_sent() {
        let f = Fake::new();
        let (ctx, _, state) = flush_context(&f, FLAVOR_MAIN);
        f.set(ctx + 0x32148, 8, 0x5000_0000);
        f.set(ctx + 0x32150, 8, 0xABC);
        f.set(ctx + 0x12528, 8, 0);
        f.set(ctx + 0x479E0, 8, 0x7700); // sent before
        let plan = plan_of(&f, ctx, FLAVOR_MAIN);
        let (out, log, _) = f.exec(&plan, |m, log| flush(m, log, ctx, FLAVOR_MAIN));
        assert_eq!((out, log.len()), (Out::Done, 0));
        // bit 17 of the mask: the tables are sent again
        f.set(ctx + 0x12528, 8, 1 << 17);
        let (_, log, _) = f.exec(&plan, |m, log| flush(m, log, ctx, FLAVOR_MAIN));
        assert_eq!((log.len(), log[0].args[1]), (1, 0x7700));
        // no tables at all: all four bytes 0xFF
        f.setb(state + 0x108, &[0xFF; 4]);
        let (_, log, _) = f.exec(&plan, |m, log| flush(m, log, ctx, FLAVOR_MAIN));
        assert!(log.is_empty());
    }

    #[test]
    fn the_flush_leaves_out_what_it_cannot_judge() {
        let f = Fake::new();
        let (ctx, list, _) = flush_context(&f, FLAVOR_MAIN);
        let plan = plan_of(&f, ctx, FLAVOR_MAIN);
        // a pending table address of 0: a ring-resident copy of the table
        f.set(ctx + 0x32160, 8, 0);
        assert_eq!(f.exec(&plan, |m, log| flush(m, log, ctx, FLAVOR_MAIN)).0, Out::Skip);
        f.set(ctx + 0x32160, 8, 0x7700);
        // a list with room: inline packets
        f.set(list + 0x30, 8, 0x100);
        assert_eq!(f.exec(&plan, |m, log| flush(m, log, ctx, FLAVOR_MAIN)).0, Out::Skip);
        f.set(list + 0x30, 8, 0);
        assert_eq!(f.exec(&plan, |m, log| flush(m, log, ctx, FLAVOR_MAIN)).0, Out::Done);
        // no list yet: no plan
        f.set(ctx + 0x127C8, 8, 0);
        assert!(!f.with_probe(|p| flush_plan(p, &mut Plan::default(), ctx, FLAVOR_MAIN)));
    }

    #[test]
    fn a_main_pipeline_with_the_state_bits_set_is_kept() {
        let f = Fake::new();
        let (ctx, _, state) = flush_context(&f, FLAVOR_MAIN);
        f.set(state + 0x50, 8, 0x200_0000_0000_0000);
        let plan = plan_of(&f, ctx, FLAVOR_MAIN);
        let (_, log, after) = f.exec(&plan, |m, log| flush(m, log, ctx, FLAVOR_MAIN));
        assert!(log.iter().all(|c| c.slot - calllog::LIST_BASE != 0xC8), "no SetPipeline");
        assert_eq!(after.rd(ctx + 0x32148, 8), 0);
        // the compute-list flush has no such rule
        let f = Fake::new();
        let (ctx, _, state) = flush_context(&f, FLAVOR_LIST);
        f.set(state + 0x50, 8, 0x200_0000_0000_0000);
        let plan = plan_of(&f, ctx, FLAVOR_LIST);
        let (_, log, _) = f.exec(&plan, |m, log| flush(m, log, ctx, FLAVOR_LIST));
        assert_eq!(log[0].slot - calllog::LIST_BASE, 0xC8);
    }

    #[test]
    fn the_flush_sends_the_barrier_groups_before_the_tables() {
        let f = Fake::new();
        let (ctx, list, _) = flush_context(&f, FLAVOR_MAIN);
        let obj = ctx + FLAVOR_MAIN.obj_at;
        f.set(obj + 0x48, 8, list as u64);
        f.set(obj + 0x1B1A0, 4, 1);
        f.set(obj + 0xA0, 4, 1); // a texture group of no barriers
        let plan = plan_of(&f, ctx, FLAVOR_MAIN);
        let (_, log, after) = f.exec(&plan, |m, log| flush(m, log, ctx, FLAVOR_MAIN));
        let offsets: Vec<u16> = log.iter().map(|c| c.slot - calllog::LIST_BASE).collect();
        assert_eq!(offsets, [0xC8, 0x108, 0x490, 0x118, 0x158, 0x158, 0x138]);
        assert_eq!(after.rd(obj + 0x1B1A0, 4), 0);
    }

    /// A context for the wrappers: the flush's context with the merge masks.
    fn wrapper_context(f: &Fake) -> usize {
        let (ctx, _, _) = flush_context(f, FLAVOR_MAIN);
        f.global(DIRTY_MASKS, 8, 0x3fffffdffff);
        f.global(DIRTY_MASKS + 8, 8, 0x3720002F0FF);
        f.set(ctx + 0x20, 8, 0x1011);
        f.set(ctx + 0x12528, 8, 0); // the flush's own mask comes from the merge
        ctx
    }

    #[test]
    fn an_indirect_dispatch_merges_the_dirty_bits_flushes_and_executes() {
        let f = Fake::new();
        globals(&f, 1);
        let ctx = wrapper_context(&f);
        f.global(SIG_DISPATCH, 8, 0x9990);
        let arg = 0x6000_0000;
        f.set(arg + 0x10, 2, 0x2000);
        f.set(arg + 0x14, 4, 0x40);
        f.set(arg + 0x20, 8, 0x6600);
        let plan = f.with_probe(|p| main_plan(p, ctx)).unwrap();
        let (out, log, after) = f.exec(&plan, |m, log| model_indirect_g(m, log, ctx, arg, 0x10));
        assert_eq!(out, Out::Done);
        // the merged mask is 0x1011 & 0x3720002F0FF = 0x1011 (bits 0, 4, 12): table 0 is sent; the flush clears it
        assert_eq!((after.rd(ctx + 0x20, 8), after.rd(ctx + 0x12528, 8)), (0, 0));
        let last = log.last().unwrap();
        assert_eq!(last.slot - calllog::LIST_BASE, 0x1E8);
        assert_eq!(last.args, [0x9990, 1, 0x6600, 0x50], "the argument offset 0x10 + 0x40 from the object");
        assert_eq!(last.desc.as_ref().unwrap().len(), 16, "no count buffer, no count offset");
        assert!(log.iter().any(|c| c.slot - calllog::LIST_BASE == 0x118), "the table was sent by the flush");
        // lane 0: the pipeline change set it, then the dirty bits of its own mask (bits 0xF0FF of lane 1 here) added none
        assert_eq!(after.rd(ctx + 0x12520, 8), 0x3fffffdffff);
    }

    #[test]
    fn the_pre_draw_callback_is_left_out() {
        let f = Fake::new();
        globals(&f, 1);
        let ctx = wrapper_context(&f);
        f.set(ctx + 0x20, 8, 0x30000000000); // the callback bits
        f.global(DIRTY_MASKS + 8, 8, u64::MAX);
        f.set(ctx + 0x122C0, 8, 0x1234);
        let plan = f.with_probe(|p| main_plan(p, ctx)).unwrap();
        let (out, _, _) = f.exec(&plan, |m, log| model_indirect_g(m, log, ctx, 0x6000_0000, 0));
        assert_eq!(out, Out::Skip);
        // without the callback the flush runs
        f.set(ctx + 0x122C0, 8, 0);
        let (out, log, _) = f.exec(&plan, |m, log| model_indirect_g(m, log, ctx, 0x6000_0000, 0));
        assert_eq!(out, Out::Done);
        assert!(log.len() > 1);
    }

    #[test]
    fn a_clean_context_only_executes() {
        let f = Fake::new();
        globals(&f, 1);
        let ctx = wrapper_context(&f);
        f.set(ctx + 0x20, 8, 0);
        f.global(SIG_DISPATCH, 8, 0x9990);
        f.global(RING_CURSOR_BASE, 8, 0x1_0000);
        f.global(RING_RESOURCE, 8, 0x4242);
        let plan = f.with_probe(|p| main_plan(p, ctx)).unwrap();
        let (_, log, _) = f.exec(&plan, |m, log| model_indirect_ring(m, log, ctx, 0x1_0100, 0x20));
        assert_eq!(log.len(), 1, "nothing dirty, no flush");
        assert_eq!(log[0].args, [0x9990, 1, 0x4242, 0x120]);
        let (_, log, _) = f.exec(&plan, |m, log| model_dispatch(m, log, ctx, true, [3, 4, 5]));
        assert_eq!((log.len(), log[0].slot - calllog::LIST_BASE, &log[0].args[..3]), (1, 0x70, &[3, 4, 5][..]));
    }

    #[test]
    fn the_compute_list_wrappers() {
        let f = Fake::new();
        globals(&f, 1);
        let (ctx, list, _) = flush_context(&f, FLAVOR_LIST);
        f.set(ctx + 0x20, 8, 1); // table 0 dirty
        f.global(SIG_MESH, 8, 0x5150);
        f.global(RING_CURSOR_BASE, 8, 0x1_0000);
        f.global(RING_RESOURCE, 8, 0x4242);
        let plan = f.with_probe(|p| list_plan(p, ctx)).unwrap();
        let (out, log, after) = f.exec(&plan, |m, log| model_indirect_mesh(m, log, ctx, 0x1_0040));
        assert_eq!(out, Out::Done);
        assert_eq!(after.rd(ctx + 0x20, 8), 0);
        let last = log.last().unwrap();
        assert_eq!((last.handle, &last.args[..]), (list as u64, &[0x5150u64, 1, 0x4242, 0x40][..]));
        // a direct dispatch on a clean context: just the Dispatch
        f.set(ctx + 0x20, 8, 0);
        let (_, log, _) = f.exec(&plan, |m, log| model_dispatch(m, log, ctx, false, [1, 2, 3]));
        assert_eq!((log.len(), log[0].slot - calllog::LIST_BASE), (1, 0x70));
        // a list with room is an inline packet
        f.set(list + 0x28, 8, 0x10);
        assert_eq!(f.exec(&plan, |m, log| model_dispatch(m, log, ctx, false, [1, 2, 3])).0, Out::Skip);
        // the callback with a callback function
        f.set(list + 0x28, 8, 0);
        f.set(ctx + 0x20, 8, 0x30000000000);
        f.set(ctx + 0x122C0, 8, 1);
        assert_eq!(f.exec(&plan, |m, log| model_dispatch(m, log, ctx, false, [1, 2, 3])).0, Out::Skip);
    }

    #[test]
    fn compute_flush12_actual_wrappers_match_model_and_fall_back_atomically() {
        use std::sync::atomic::AtomicUsize;
        static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
        extern "win64" fn original(_: usize) { ORIGINAL.fetch_add(1, Relaxed); }
        extern "win64" fn pipeline(l: usize, p: usize) {
            calllog::push(calllog::list_call(ls::SET_PIPELINE, l as u64, &[p as u64], &[]));
        }
        extern "win64" fn signature(l: usize, p: usize) {
            calllog::push(calllog::list_call(ls::COMPUTE_ROOT_SIGNATURE, l as u64, &[p as u64], &[]));
        }
        extern "win64" fn barriers(l: usize, n: u32, p: usize) {
            calllog::push(calllog::list_call(ls::BARRIER_GROUPS, l as u64,
                &[n as u64], &calllog::barrier_blob(n, p as *const u8)));
        }
        extern "win64" fn table(l: usize, p: u32, a: u64) {
            calllog::push(calllog::list_call(ls::COMPUTE_TABLE, l as u64, &[p as u64, a], &[]));
        }
        extern "win64" fn srv(l: usize, p: u32, a: u64) {
            calllog::push(calllog::list_call(ls::COMPUTE_SRV, l as u64, &[p as u64, a], &[]));
        }
        extern "win64" fn uav(l: usize, p: u32, a: u64) {
            calllog::push(calllog::list_call(ls::COMPUTE_UAV, l as u64, &[p as u64, a], &[]));
        }
        extern "win64" fn constants(l: usize, p: u32, n: u32, a: usize, offset: u32) {
            let bytes = unsafe { std::slice::from_raw_parts(a as *const u8, n as usize * 4) };
            calllog::push(calllog::list_call(ls::COMPUTE_CONSTANTS, l as u64,
                &[p as u64, n as u64, offset as u64], bytes));
        }
        extern "win64" fn dispatch(l: usize, x: u32, y: u32, z: u32) {
            calllog::push(calllog::list_call(ls::DISPATCH, l as u64,
                &[x as u64, y as u64, z as u64], &[]));
        }
        for (i, f, site, wrapper) in [
            (0, FLAVOR_MAIN, &COMPUTE_FLUSH, flush_g_w as extern "win64" fn(usize)),
            (1, FLAVOR_LIST, &COMPUTE_FLUSH_L, flush_l_w as extern "win64" fn(usize)),
        ] {
            let mut vt = vec![0usize; 0x498 / 8];
            for (slot, entry) in [
                (ls::SET_PIPELINE, pipeline as *const () as usize),
                (ls::COMPUTE_ROOT_SIGNATURE, signature as *const () as usize),
                (ls::BARRIER_GROUPS, barriers as *const () as usize),
                (ls::COMPUTE_TABLE, table as *const () as usize),
                (ls::COMPUTE_SRV, srv as *const () as usize),
                (ls::COMPUTE_UAV, uav as *const () as usize),
                (ls::COMPUTE_CONSTANTS, constants as *const () as usize),
                (ls::DISPATCH, dispatch as *const () as usize),
            ] { vt[usize::from(slot) / 8] = entry; }
            let mut list = vec![0usize; 0x600 / 8];
            let mut ctx = vec![0usize; 0x48000 / 8];
            let mut state = vec![0usize; 0x128 / 8];
            let pso = vec![0x1122334455667788usize; 8];
            list[0] = vt.as_ptr() as usize;
            let l = list.as_mut_ptr() as usize;
            let c = ctx.as_mut_ptr() as usize;
            let s = state.as_mut_ptr() as usize;
            let obj = c + f.obj_at;
            unsafe {
                let put = |a: usize, n: u64| (a as *mut u64).write_unaligned(n);
                put(c + f.list_at, l as u64);
                put(c + 0x10, s as u64);
                put(s + 0x120, pso.as_ptr() as u64);
                put(s + 0x118, 0x1001);
                put(s + 0x108, 0x0307_0000_ffff_ff02);
                // Two SRVs, one UAV, then three constants.
                put(s + 0x110, 0x0000_0000_0108_0205);
                put(c + f.pend_tables, 0x7700);
                put(c + 0xDAC0, 0xAA00);
                put(c + 0xDAC8, 0xAA10);
                put(c + 0xDB00, 0xBB00);
                put(c + f.consts_at, 0x0000_0002_0000_0001);
                ( (c + f.consts_at + 8) as *mut u32).write_unaligned(3);
                put(c + f.mask_at, 1 | 1 << 36 | 1 << 37 | 1 << 38);
                put(obj + 0x48, l as u64);
                put(obj + 0x1B1A0, 1);
                put(obj + 0xA0, 1); // one empty texture group
            }
            let old = site.tramp.swap(original as *const () as usize, Relaxed);
            let mode = REPLACE_FLUSH[i].swap(true, Relaxed);
            let mut plan = Plan::default();
            assert!(flush_plan(&probe(), &mut plan, c, f));
            let mut expected: Vec<_> = plan.0.iter().map(|&(a,n)| snap::read(a,n)).collect();
            let mut calls = Vec::new();
            assert_eq!(flush(&mut Mem::new(&plan.0, &mut expected, &real_bytes, base()), &mut calls, c, f), Out::Done);
            let initial_ctx = ctx.clone();
            let initial_list = list.clone();
            let orig_before = ORIGINAL.load(Relaxed);
            let (_, actual) = calllog::scope(|| wrapper(c));
            let actual_regions: Vec<_> = plan.0.iter().map(|&(a,n)| snap::read(a,n)).collect();
            let call_diff = calllog::compare(&calls, &actual);
            let bytes_diff = snap::diff(&plan.0, &expected, &actual_regions);
            let original_after = ORIGINAL.load(Relaxed);
            // The dispatch replacement uses the exact same state plan.
            ctx.copy_from_slice(&initial_ctx);
            list.copy_from_slice(&initial_list);
            let (_, dispatch_calls) = calllog::scope(|| {
                assert!(replace_dispatch(c, f, 3, 5, 7, true));
                assert!(replace_dispatch(c, f, 8, 9, 10, true));
            });
            let mut expected_dispatch = calls.clone();
            expected_dispatch.push(calllog::list_call(ls::DISPATCH, l as u64, &[3,5,7], &[]));
            expected_dispatch.push(calllog::list_call(ls::DISPATCH, l as u64, &[8,9,10], &[]));
            assert!(calllog::compare(&expected_dispatch, &dispatch_calls).is_ok());
            assert_eq!(ctx[f.mask_at / 8], 0);
            // Rejection must leave even earlier pipeline/signature writes untouched.
            ctx[f.pso_at / 8] = 0;
            ctx[f.pend_tables / 8] = 0;
            ctx[f.mask_at / 8] = 1;
            let before_ctx = ctx.clone();
            let before_list = list.clone();
            let (supported, skipped) = calllog::scope(|| replace_dispatch(c, f, 1, 1, 1, true));
            assert!(!supported);
            assert!(skipped.is_empty());
            assert_eq!(ctx, before_ctx);
            assert_eq!(list, before_list);
            let (_, rejected) = calllog::scope(|| wrapper(c));
            let final_original = ORIGINAL.load(Relaxed);
            REPLACE_FLUSH[i].store(mode, Relaxed);
            site.tramp.store(old, Relaxed);
            assert_eq!(original_after, orig_before, "supported path called original");
            assert!(call_diff.is_ok(), "{call_diff:?}");
            assert!(bytes_diff.is_ok(), "{bytes_diff:?}");
            assert_eq!(calls.len(), 8);
            assert_eq!(final_original, original_after + 1);
            assert!(rejected.is_empty());
            assert_eq!(ctx, before_ctx);
            assert_eq!(list, before_list);
        }
    }

    #[test]
    fn clean_dispatch11_calls_list_without_original() {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
        static ACTUAL: AtomicUsize = AtomicUsize::new(0);
        extern "win64" fn original(_: usize, _: u32, _: u32, _: u32) {
            ORIGINAL.fetch_add(1, Relaxed);
        }
        extern "win64" fn list_dispatch(list: usize, x: u32, y: u32, z: u32) {
            if list != 0 && [x, y, z] == [3, 5, 7] {
                ACTUAL.fetch_add(1, Relaxed);
            }
        }
        let mut table = vec![0usize; 0x80 / 8];
        table[0x70 / 8] = list_dispatch as *const () as usize;
        let mut list = vec![0usize; 0x600 / 8];
        list[0] = table.as_ptr() as usize;
        let mut ctx = vec![0usize; 0x48000 / 8];
        ctx[0x12348 / 8] = list.as_ptr() as usize;
        let old = DISPATCH_C.tramp.swap(original as *const () as usize, Relaxed);
        let mode = REPLACE_DISPATCH_C.swap(true, Relaxed);
        let before = ctx.clone();
        dispatch_c_w(ctx.as_mut_ptr() as usize, 3, 5, 7);
        let after_clean = ctx.clone();
        ctx[0x20 / 8] = 1; // dirty state needs original flush
        dispatch_c_w(ctx.as_mut_ptr() as usize, 3, 5, 7);
        ctx[0x20 / 8] = 0;
        list[0x28 / 8] = 16; // inline room
        dispatch_c_w(ctx.as_mut_ptr() as usize, 3, 5, 7);
        list[0x28 / 8] = 0;
        table[0x70 / 8] = 0; // missing method
        dispatch_c_w(ctx.as_mut_ptr() as usize, 3, 5, 7);
        list[0] = 0; // missing table
        dispatch_c_w(ctx.as_mut_ptr() as usize, 3, 5, 7);
        ctx[0x12348 / 8] = 0; // no list
        dispatch_c_w(ctx.as_mut_ptr() as usize, 3, 5, 7);
        REPLACE_DISPATCH_C.store(mode, Relaxed);
        DISPATCH_C.tramp.store(old, Relaxed);
        assert_eq!(ACTUAL.load(Relaxed), 1);
        assert_eq!(ORIGINAL.load(Relaxed), 5);
        assert_eq!(after_clean, before);
        assert_eq!(DISPATCH_C_REPLACED.load(Relaxed), 1);
        assert_eq!(DISPATCH_C_FALLBACK.load(Relaxed), 5);
    }

    #[test]
    fn every_site_plans_with_relocation() {
        use super::super::tramp::{moved_bytes, plan};
        let mut names = Vec::new();
        for (s, wrapper) in all() {
            let moved = moved_bytes(&s.site).unwrap_or_else(|e| panic!("{e}"));
            assert!(moved.len() >= s.site.jump.len(), "{}", s.name);
            // as if the image held the expected bytes, with a stub in reach of the image
            let p = plan(&s.site, s.site.site.expected, 0x1_4000_0000 + s.site.site.rva, 0x1_4F00_0000, 0x1_4F00_0100, wrapper)
                .unwrap_or_else(|e| panic!("{e}"));
            assert!(p.stub.len() <= 64, "{}: the stub fits its slot", s.name);
            assert!(p.island.is_some(), "{}: a near jump", s.name);
            assert!(s.site.site.expected.len() >= 12, "{}", s.name);
            names.push(s.name);
        }
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 15, "every function has its own switch");
        for older in ["SRV_CREATE", "USAGE_SYNC", "RANGE_PACK", "DESCRIPTOR_FLUSH", "TEXTURE_SRV"] {
            assert!(!names.contains(&older), "{older} belongs to an earlier batch");
        }
    }

    // ---- the offline check against the title's own code ----
    //
    // `VICTORY_B3_VECTORS=<file> cargo test -p victory-gpu --lib hooks::batch3 -- --ignored offline` runs every case of
    // a vector file made by an interpreter running the title's instructions (kept outside the repository: it is derived
    // from the title). Each case holds the memory the function started from, its arguments, the bytes it wrote and the
    // calls it made to the layer; the models must reproduce all of it, and may write only inside their regions.

    struct Case {
        name: String,
        func: String,
        args: Vec<u64>,
        skip: bool,
        mem: Vec<(usize, Vec<u8>)>,
        written: Vec<(usize, Vec<u8>)>,
        calls: Vec<Call>,
    }

    fn unhex(s: &str) -> Vec<u8> {
        if s == "-" {
            return Vec::new();
        }
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap()).collect()
    }

    fn parse_vectors(text: &str) -> Vec<Case> {
        let hex = |s: &str| u64::from_str_radix(s, 16).unwrap();
        let mut cases = Vec::new();
        let mut cur: Option<Case> = None;
        for line in text.lines() {
            let w: Vec<&str> = line.split(' ').collect();
            match w[0] {
                "CASE" => {
                    cur = Some(Case {
                        name: w[1].to_string(),
                        func: w[2].to_string(),
                        args: w[3].split(',').map(hex).collect(),
                        skip: w[4] == "skip",
                        mem: vec![],
                        written: vec![],
                        calls: vec![],
                    })
                }
                "MEM" => cur.as_mut().unwrap().mem.push((hex(w[1]) as usize, unhex(w[2]))),
                "WRITTEN" => cur.as_mut().unwrap().written.push((hex(w[1]) as usize, unhex(w[2]))),
                "CALL" => {
                    let (kind, slot, handle) = (w[1], hex(w[2]) as u16, hex(w[3]));
                    let scalars: Vec<u64> = w[4].split(',').filter(|s| !s.is_empty()).map(hex).collect();
                    let blob = unhex(w[5]);
                    let call = if kind == "list" {
                        calllog::list_call(slot, handle, &scalars, &blob)
                    } else {
                        let mut a = [0u64; 4];
                        a.copy_from_slice(&scalars[..4]);
                        let mut c = Call::new(slot, a, handle, (!blob.is_empty()).then_some(&blob[..]));
                        if !blob.is_empty() {
                            c.mask = Some(unhex(w[6]).iter().map(|&p| if p != 0 { 0xFF } else { 0 }).collect());
                        }
                        c
                    };
                    cur.as_mut().unwrap().calls.push(call);
                }
                "END" => cases.push(cur.take().unwrap()),
                _ => {}
            }
        }
        cases
    }

    type Model = Box<dyn FnOnce(&mut Mem, &mut Vec<Call>) -> Out>;

    /// The plan and model of one case, or none when the model has no plan for it (a call it leaves out).
    fn offline_model(f: &Fake, func: &str, a: &[u64]) -> Option<(Plan, Model)> {
        let u = |i: usize| a[i] as usize;
        let w = |i: usize| a[i] as u32;
        let (plan, model): (Plan, Model) = match func {
            "cbv" | "cbv_c" => {
                let cfg = if func == "cbv" { CBV_G } else { CBV_C };
                let (l, slot, base_addr, off, size) = (u(0), w(1), a[2], w(3), a[4]);
                (
                    f.with_probe(|p| cbv_plan(p, l, slot, cfg)),
                    Box::new(move |m, log| model_cbv(m, log, l, slot, base_addr, off, size, cfg)),
                )
            }
            "placed_buf" | "placed_buf_c" => {
                let (t, d) = if func == "placed_buf" { (0x12740, 0x12760) } else { (0x122C0, 0x122E0) };
                let (l, slot, ptr, size, stride, fmt) = (u(0), w(1), u(2), a[3], a[4], a[5] as u8);
                (
                    placed_buf_plan(l, slot, t, d),
                    Box::new(move |m, log| model_placed_buf(m, log, l, slot, ptr, size, stride, fmt, t, d)),
                )
            }
            "scratch" => {
                let (owner, packed, ptr, tls) = (u(0), u(1), u(2), u(3));
                let tls_slot = TITLE_TLS_SLOT.load(Relaxed);
                let block_size = TITLE_TLS_BLOCK_SIZE.load(Relaxed);
                if tls_slot == usize::MAX {
                    return None;
                }
                let mut plan = Plan::default();
                let (tls_snapshot, dest, gpu, pair, device_flag) = f.with_probe(|p| {
                    let tls_snapshot = scratch_tls_snapshot(p, tls, tls_slot, block_size);
                    let dest = scratch_dest(p, owner, packed);
                    let gpu = p.to_gpu(ptr) as u64;
                    let pair = p.g(FORMAT_PAIR, 8);
                    let device_flag = p.device_flag();
                    if !device_flag {
                        plan.add(dest, 32);
                    }
                    (tls_snapshot, dest, gpu, pair, device_flag)
                });
                (plan, Box::new(move |m, log| model_scratch(m, log, tls_snapshot, dest, gpu, pair, device_flag)))
            }
            "barrier_add" => {
                let (obj, desc) = (u(0), u(1));
                let (plan, group_at, rec, fresh) = f.with_probe(|p| barrier_plan(p, obj))?;
                (plan, Box::new(move |m, _| model_barrier_add(m, obj, desc, group_at, rec, fresh)))
            }
            "barrier_flush" => {
                let obj = u(0);
                let mut plan = Plan::default();
                barrier_flush_plan(&mut plan, obj);
                (plan, Box::new(move |m, log| model_barrier_flush(m, log, obj)))
            }
            "flush_g" | "flush_l" => {
                let fl = if func == "flush_g" { FLAVOR_MAIN } else { FLAVOR_LIST };
                let ctx = u(0);
                let mut plan = Plan::default();
                if !f.with_probe(|p| flush_plan(p, &mut plan, ctx, fl)) {
                    return None;
                }
                (plan, Box::new(move |m, log| flush(m, log, ctx, fl)))
            }
            "dispatch_g" | "dispatch_c" => {
                let (ctx, xyz, main) = (u(0), [w(1), w(2), w(3)], func == "dispatch_g");
                let plan = f.with_probe(|p| if main { main_plan(p, ctx) } else { list_plan(p, ctx) })?;
                (plan, Box::new(move |m, log| model_dispatch(m, log, ctx, main, xyz)))
            }
            "indirect_g" => {
                let (ctx, arg, off) = (u(0), u(1), w(2));
                let plan = f.with_probe(|p| main_plan(p, ctx))?;
                (plan, Box::new(move |m, log| model_indirect_g(m, log, ctx, arg, off)))
            }
            "indirect_ring" => {
                let (ctx, ptr, off) = (u(0), u(1), w(2));
                let plan = f.with_probe(|p| main_plan(p, ctx))?;
                (plan, Box::new(move |m, log| model_indirect_ring(m, log, ctx, ptr, off)))
            }
            "indirect_mesh" => {
                let (ctx, ptr) = (u(0), u(1));
                let plan = f.with_probe(|p| list_plan(p, ctx))?;
                (plan, Box::new(move |m, log| model_indirect_mesh(m, log, ctx, ptr)))
            }
            other => panic!("no model for {other}"),
        };
        Some((plan, model))
    }

    fn offline_case(c: &Case) -> Result<(), String> {
        let f = Fake::with_base(0);
        for (a, b) in &c.mem {
            f.setb(*a, b);
        }
        let Some((plan, model)) = offline_model(&f, &c.func, &c.args) else {
            return if c.skip { Ok(()) } else { Err("no plan, but the title ran it through".to_string()) };
        };
        let before: Vec<Vec<u8>> = plan.0.iter().map(|&(a, n)| f.read(a, n)).collect();
        let (out, log, after) = f.exec(&plan, model);
        if c.skip {
            return if out == Out::Skip {
                Ok(())
            } else {
                Err(format!("the title took a path ours leaves out; ours says {out:?}"))
            };
        }
        if out != Out::Done {
            return Err("ours skipped a call the title ran".to_string());
        }
        // what was written: inside the regions, and the regions end up as the title left them
        let mut want: BTreeMap<usize, u8> = BTreeMap::new();
        for (a, b) in &c.written {
            for (i, x) in b.iter().enumerate() {
                want.insert(a + i, *x);
            }
        }
        for a in want.keys() {
            if !plan.0.iter().any(|&(r, n)| *a >= r && *a < r + n) {
                return Err(format!("the title wrote {a:#x}, outside the regions {:x?}", plan.0));
            }
        }
        for (i, &(r, n)) in plan.0.iter().enumerate() {
            for k in 0..n {
                let expect = want.get(&(r + k)).copied().unwrap_or(before[i][k]);
                if after.scratch[i][k] != expect {
                    return Err(format!("region {r:#x}+{k:#x}: ours {:#x}, the title {expect:#x}", after.scratch[i][k]));
                }
            }
        }
        calllog::compare(&c.calls, &log).map_err(|e| {
            format!("{e}; title [{}], ours [{}]", calllog::describe_all(&c.calls), calllog::describe_all(&log))
        })
    }

    #[test]
    #[ignore = "needs VICTORY_B3_VECTORS, a file made from the title"]
    fn offline_vectors() {
        let Ok(path) = std::env::var("VICTORY_B3_VECTORS") else {
            eprintln!("VICTORY_B3_VECTORS not set");
            return;
        };
        let cases = parse_vectors(&std::fs::read_to_string(path).unwrap());
        let mut bad = Vec::new();
        let (mut ran, mut skipped) = (0, 0);
        for c in &cases {
            match offline_case(c) {
                Ok(()) if c.skip => skipped += 1,
                Ok(()) => ran += 1,
                Err(e) => bad.push(format!("{} ({}): {e}", c.name, c.func)),
            }
        }
        eprintln!("{} cases: {ran} agree, {skipped} skipped on both sides, {} differ", cases.len(), bad.len());
        for b in bad.iter().take(12) {
            eprintln!("  {b}");
        }
        assert!(bad.is_empty());
    }
}
