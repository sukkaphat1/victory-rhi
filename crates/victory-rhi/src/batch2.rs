//! The second batch of shadowed functions (`VICTORY_HOOK_<NAME>=check`, or `VICTORY_HOOK_SHADOW_ALL=1`): small
//! helpers of the renderer backend around the state tracker, the constant ring, the descriptor tables, the context's
//! address and table setters and the fence test (rhi-map 6, 7 and 8), each with our model of what it does.
//!
//! In check mode the title's function always runs (through its trampoline). Pure ones are compared by result; those that write
//! memory by the snapshot method of `snap.rs`: the regions the function writes are copied before the call, ours
//! computes what they must hold afterwards in a scratch copy, and the two are compared. The table copies and the
//! null-descriptor copy go through the device when the layer sets the device flag (`[device + 0x18]`), as it does, and
//! are compared by the device-call log (`calllog.rs`) as in the first batch; with the flag clear they write 32 bytes,
//! which are compared as a snapshot.
//!
//! What every model shares: it reads only the title's memory the original reads, never writes it, pops no free list,
//! bumps no ring, takes no lock and advances no counter. The opt-in ring replacements below instead apply the
//! documented cursor update directly. Every model was written from the disassembly of the retail
//! build; each doc comment says what the function takes and returns, what it writes, and why running both is safe.
//! The ring bumps and the fence test change shared state in the original; ours only computes what the new value must
//! be (from the "before" bytes of the snapshot) and compares it with what the original left.
//!
//! The prologues are listed by hand and checked against the image (a mismatch leaves the function alone). Most
//! of these functions start with a rip-relative load or a short branch, which the trampoline relocates (`tramp.rs`);
//! the five bytes a near jump overwrites hold no branch target (checked over the whole function), and
//! the two jump-table functions (`USAGE_SYNC`, `USAGE_ACCESS`) keep their tables where they are.
//!
//! Offline check (not part of the tests, which must not hold the title's code): the models of `RANGE_PACK`,
//! `RANGE_SELECT`, the two ring bumps, `STATS_RING_SLOT` and `TRACK_RECORD_SIZE` agreed with an interpreter running the
//! title's instructions on 3,100 random inputs; the two usage maps were produced by running the title's jump table.

use super::{Mode, Site};
use super::batch::remap;
use victory_gpu::calllog::{self, Call};
use super::shadow::{self, FLUSH_VISIBLE, Shadow, base};
use super::snap::{self, Expect, get_u32, get_u64, put_u32, put_u64};
use super::tramp::{Jump, ShadowSite};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

#[path = "state_address.rs"]
mod state_address;

#[path = "tracker_state.rs"]
mod tracker_state;

// ---- reading the title's memory (inputs, and the globals the original reads too) ----

fn r8(a: usize) -> u8 {
    // SAFETY: a field of an object (or a global) the title's function itself reads at this address.
    unsafe { (a as *const u8).read_unaligned() }
}
fn r16(a: usize) -> u16 {
    // SAFETY: as `r8`.
    unsafe { (a as *const u16).read_unaligned() }
}
fn r32(a: usize) -> u32 {
    // SAFETY: as `r8`.
    unsafe { (a as *const u32).read_unaligned() }
}
fn r64(a: usize) -> usize {
    // SAFETY: as `r8`.
    unsafe { (a as *const usize).read_unaligned() }
}
/// The address of the title's global at image offset `off`.
fn gp(off: usize) -> usize {
    base() + off
}

/// The title's globals, as offsets in the image.
const INCREMENT: usize = 0x75E_7000; // u32: bytes per CBV/SRV/UAV descriptor (the layer answers 32)
pub(super) const NULL_SRV_TABLE: usize = 0x75E_7540; // pointers to the null SRVs, by view dimension
pub(super) const NULL_UAV_TABLE: usize = 0x75E_7570; // pointers to the null UAVs
pub(super) const NULL_RAW: usize = 0x75E_7598; // the null descriptor of the raw table copy
const HEAP_DELTA: usize = 0x75E_73B0; // GPU minus CPU address of the CBV/SRV/UAV heap
const DEVICE: usize = 0x875_9D00; // the runtime device object; byte `+0x18` is the flag the layer sets
const RING_CPU_BASE: usize = 0x75D_F1B8; // the ring's CPU base the title subtracts
const RING_TOTAL: usize = 0x75D_F1D0; // the ring's total size
const RING_CURSOR_BASE: usize = 0x75D_F140; // the ring's CPU base (pointer to ring offset)
const STATS_INDEX: usize = 0x75D_F25C;
const STATS_TABLE: usize = 0x75D_F268;
const FENCES: usize = 0x689_29D0; // table, by queue number, of pointers to fence objects
const TRACK_TABLE: usize = 0xA94_3AC0; // pointers to the per-texture state records, from id 1
const FORMAT_SIZES: usize = 0x61E_D5B8; // a table of dwords by format code (1-based)
const REMAP_CPU: usize = 0x9E1_DAC0;
const REMAP_SIZE: usize = 0x9E1_DAC8;
const REMAP_GPU: usize = 0x9E1_DAD0;

macro_rules! args {
    ($($a:expr),* $(,)?) => { || format!(concat!($(stringify!($a), " {:#x}, "),*), $($a as u64),*) };
}

// ---- the sites ----
//
// Each prologue was read from the disassembly; the instructions listed are the ones the near jump displaces (5 bytes
// or more, whole instructions). `expected` is the start of the function as the build holds it.

/// `0x4E3A780 (usage id in cx, dl, r8d) -> sync bits`: usage id 1..33 (anything else gives 1) maps through a jump
/// table to the D3D12 barrier sync bits of the usage; a few usages depend on whether `dl` (low byte) or `r8d` is
/// non-zero. Pure: reads no memory except its own table. Shadow-safe: nothing to write.
static USAGE_SYNC: Shadow = Shadow::new(
    "USAGE_SYNC",
    ShadowSite {
        site: Site {
            name: "USAGE_SYNC",
            rva: 0x4E3A780,
            expected: &[
                0x0F, 0xB7, 0xC9, 0xFF, 0xC9, 0x83, 0xF9, 0x20, 0x77, 0x63, 0x4C, 0x8D, 0x0D, 0xB7,
                0x3B, 0x91,
            ],
        },
        insns: &[&[0x0F, 0xB7, 0xC9], &[0xFF, 0xC9]],
        jump: Jump::Near5,
    },
);
/// `0x4E3A820 (usage id in cx, edx) -> access bits`: as `USAGE_SYNC` for the access bits; a few depend on `edx != 0`
/// (out of range gives 0). Pure, shadow-safe.
static USAGE_ACCESS: Shadow = Shadow::new(
    "USAGE_ACCESS",
    ShadowSite {
        site: Site {
            name: "USAGE_ACCESS",
            rva: 0x4E3A820,
            expected: &[
                0x0F, 0xB7, 0xC1, 0xFF, 0xC8, 0x83, 0xF8, 0x20, 0x77, 0x76, 0x48, 0x8D, 0x0D, 0x9B,
                0x3B, 0x91,
            ],
        },
        insns: &[&[0x0F, 0xB7, 0xC1], &[0xFF, 0xC8]],
        jump: Jump::Near5,
    },
);
/// `0x4DAD000 (fence token) -> bool`: is the token's fence value reached? The token's top byte is the queue; the
/// queues 5..10 go to another function (skipped). A null fence is complete. Otherwise the fence object's cached
/// completed value (`+0x18`) decides (`cache - token` has bit 55 clear); when the cache is behind, the original reads
/// the fence (a non-blocking `GetCompletedValue`) and stores the result in the cache. Ours reads the cache before and
/// after the original and judges from them; it never reads the fence itself. A "not yet" answer that a second thread's
/// cache update has since overtaken is counted as skipped (a race, not a difference).
static FENCE_TOKEN_DONE: Shadow = Shadow::new(
    "FENCE_TOKEN_DONE",
    ShadowSite {
        site: Site {
            name: "FENCE_TOKEN_DONE",
            rva: 0x4DAD000,
            expected: &[
                0x48, 0x89, 0xC8, 0x48, 0x89, 0xCA, 0x48, 0xC1, 0xE8, 0x38, 0x8D, 0x48, 0xF5, 0x83,
                0xF9, 0xF9,
            ],
        },
        insns: &[&[0x48, 0x89, 0xC8], &[0x48, 0x89, 0xCA]],
        jump: Jump::Near5,
    },
);
/// `0x2472E80 (pointer) -> bool`: is the pointer inside the constant ring (`pointer - [0x75DF1B8] < [0x75DF1D0]`)?
/// Inside it the original also drops one reference of the ring block (a shared counter); ours judges only the result,
/// from two globals that do not change after init. Shadow-safe.
static RING_CONTAINS: Shadow = Shadow::new(
    "RING_CONTAINS",
    ShadowSite {
        site: Site {
            name: "RING_CONTAINS",
            rva: 0x2472E80,
            expected: &[
                0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCE, 0x48, 0x2B, 0x35, 0x28, 0xC3,
                0x16, 0x05,
            ],
        },
        insns: &[&[0x56], &[0x57], &[0x48, 0x83, 0xEC, 0x28]],
        jump: Jump::Near5,
    },
);
/// `0x4DA8E10 (pointer) -> pointer - [0x75DF140]`: a ring address to its offset. Pure.
static RING_OFFSET: Shadow = Shadow::new(
    "RING_OFFSET",
    ShadowSite {
        site: Site {
            name: "RING_OFFSET",
            rva: 0x4DA8E10,
            expected: &[
                0x48, 0x89, 0xC8, 0x48, 0x2B, 0x05, 0x26, 0x63, 0x83, 0x02, 0xC3, 0xCC, 0xCC, 0xCC,
                0xCC, 0xCC,
            ],
        },
        insns: &[
            &[0x48, 0x89, 0xC8],
            &[0x48, 0x2B, 0x05, 0x26, 0x63, 0x83, 0x02],
        ],
        jump: Jump::Near5,
    },
);
/// `0x4ED46D0 (index) -> address`: slot `index` (dwords) of the frame-statistics record
/// `[0x75DF268] + ((2 * [0x75DF25C] * 9) << 2) + index * 4`. Pure.
static STATS_RING_SLOT: Shadow = Shadow::new(
    "STATS_RING_SLOT",
    ShadowSite {
        site: Site {
            name: "STATS_RING_SLOT",
            rva: 0x4ED46D0,
            expected: &[
                0x8B, 0x05, 0x86, 0xAB, 0x70, 0x02, 0x89, 0xC9, 0x01, 0xC0, 0x8D, 0x04, 0xC0, 0x48,
                0xC1, 0xE0,
            ],
        },
        insns: &[&[0x8B, 0x05, 0x86, 0xAB, 0x70, 0x02]],
        jump: Jump::Near5,
    },
);
/// `0x4DBD8F0 (texture id) -> bytes`: the size of the tracker's per-context state of a texture:
/// `((count * 10 + 7) >> 3) + 0x10`, with `count` the word at `+0x80` of the texture's record (table `[0xA943AC0]`,
/// 1-based). Pure (the table and the records are not written by it).
static TRACK_RECORD_SIZE: Shadow = Shadow::new(
    "TRACK_RECORD_SIZE",
    ShadowSite {
        site: Site {
            name: "TRACK_RECORD_SIZE",
            rva: 0x4DBD8F0,
            expected: &[
                0x48, 0x8B, 0x05, 0xC9, 0x61, 0xB8, 0x05, 0x0F, 0xB7, 0xC9, 0x48, 0x8B, 0x44, 0xC8,
                0xF8, 0x0F,
            ],
        },
        insns: &[&[0x48, 0x8B, 0x05, 0xC9, 0x61, 0xB8, 0x05]],
        jump: Jump::Near5,
    },
);
/// `0x4D9F3C0 (format code in cl) -> dword`: the format table lookup used by the texture layout (`0` for codes at or
/// below 0, else the table's dword at index `code - 1`). Pure.
static FORMAT_TABLE: Shadow = Shadow::new(
    "FORMAT_TABLE",
    ShadowSite {
        site: Site {
            name: "FORMAT_TABLE",
            rva: 0x4D9F3C0,
            expected: &[
                0x84, 0xC9, 0x7E, 0x10, 0xFE, 0xC9, 0x48, 0x8D, 0x15, 0xEB, 0xE1, 0x44, 0x01, 0x0F,
                0xB6, 0xC1,
            ],
        },
        insns: &[&[0x84, 0xC9], &[0x7E, 0x10], &[0xFE, 0xC9]],
        jump: Jump::Near5,
    },
);
/// `0x4FD2980 (pointer, object) -> pointer`: with a null object, a GPU address inside the remap range
/// (`[0x9E1DAD0]`, size `[0x9E1DAC8]`) goes to the CPU address (`- gpu base + [0x9E1DAC0]`), else it is unchanged; a
/// non-null object is asked through a virtual method first (skipped). Pure.
static GPU_TO_CPU: Shadow = Shadow::new(
    "GPU_TO_CPU",
    ShadowSite {
        site: Site {
            name: "GPU_TO_CPU",
            rva: 0x4FD2980,
            expected: &[
                0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xC8, 0x48, 0x85, 0xD2, 0x74, 0x09, 0x48, 0x8B,
                0x02, 0x48,
            ],
        },
        insns: &[&[0x48, 0x83, 0xEC, 0x28], &[0x48, 0x89, 0xC8]],
        jump: Jump::Near5,
    },
);
/// `0x4FD2940 (pointer, object) -> pointer`: `GPU_TO_CPU` and then the same remap once more (skipped for a non-null
/// object). Pure.
static GPU_TO_CPU_TWICE: Shadow = Shadow::new(
    "GPU_TO_CPU_TWICE",
    ShadowSite {
        site: Site {
            name: "GPU_TO_CPU_TWICE",
            rva: 0x4FD2940,
            expected: &[
                0x48, 0x83, 0xEC, 0x28, 0xE8, 0x37, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x0D, 0x80, 0xB1,
                0xE4, 0x04,
            ],
        },
        insns: &[&[0x48, 0x83, 0xEC, 0x28], &[0xE8, 0x37, 0x00, 0x00, 0x00]],
        jump: Jump::Near5,
    },
);
/// `0x308F00 (pointer) -> bool`: the allocator header of a block (a GPU address in the remap range first goes to its
/// CPU address; the header is at `+0x20 - [+0x28]`, or `+0x38` when that would be negative) holds the flag pattern
/// `bits & 0x1080000 == 0x1000000`. Pure reads, shadow-safe.
static ALLOC_FLAG_TEST: Shadow = Shadow::new(
    "ALLOC_FLAG_TEST",
    ShadowSite {
        site: Site {
            name: "ALLOC_FLAG_TEST",
            rva: 0x308F00,
            expected: &[
                0x48, 0x8B, 0x15, 0xC9, 0x4B, 0xB1, 0x09, 0x48, 0x89, 0xC8, 0x48, 0x29, 0xD0, 0x72,
                0x16, 0x48,
            ],
        },
        insns: &[&[0x48, 0x8B, 0x15, 0xC9, 0x4B, 0xB1, 0x09]],
        jump: Jump::Near5,
    },
);
/// `0x4684B0 (pointer, out byte*) -> bool`: the same header; writes bit 18 of its dword to `*out` and returns "bit 19
/// clear". The write is a snapshot of one byte.
static ALLOC_FLAG_BITS: Shadow = Shadow::new(
    "ALLOC_FLAG_BITS",
    ShadowSite {
        site: Site {
            name: "ALLOC_FLAG_BITS",
            rva: 0x4684B0,
            expected: &[
                0x4C, 0x8B, 0x05, 0x19, 0x56, 0x9B, 0x09, 0x48, 0x89, 0xC8, 0x4C, 0x29, 0xC0, 0x72,
                0x16, 0x4C,
            ],
        },
        insns: &[&[0x4C, 0x8B, 0x05, 0x19, 0x56, 0x9B, 0x09]],
        jump: Jump::Near5,
    },
);
/// `0x4F9DD0 (out qword*, pointer) -> pointer`: the same header; for a non-null pointer without bit 3 in the byte at
/// header `+2`, writes `([+0x28] + 0xFF) & ~0xFF` to `*out` and returns `pointer + header offset`; else 0. The write is
/// a snapshot of one qword.
static ALLOC_BLOCK_INFO: Shadow = Shadow::new(
    "ALLOC_BLOCK_INFO",
    ShadowSite {
        site: Site {
            name: "ALLOC_BLOCK_INFO",
            rva: 0x4F9DD0,
            expected: &[
                0x48, 0x85, 0xD2, 0x74, 0x60, 0x4C, 0x8B, 0x05, 0xF4, 0x3C, 0x92, 0x09, 0x48, 0x89,
                0xD0, 0x49,
            ],
        },
        insns: &[&[0x48, 0x85, 0xD2], &[0x74, 0x60]],
        jump: Jump::Near5,
    },
);
/// `0x369A50 (context, phase)`: first a pass change (`0x50403A0`, not modelled), then `[ctx + 8] = phase` and, when
/// `[ctx + 0x12188]` is not null, `[that + 8] = phase`. Snapshot of those two dwords; skipped if the pass change moved
/// `[ctx + 0x12188]`. The pass change can flush pending barriers (list slot `0x490`): its calls are not compared
/// (in the opening 28,386 of 159,415 calls did, seen once translation ran in place, `VICTORY_THIN=0`).
static PHASE_SET: Shadow = Shadow::new(
    "PHASE_SET",
    ShadowSite {
        site: Site {
            name: "PHASE_SET",
            rva: 0x369A50,
            expected: &[
                0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x89, 0xD6, 0x48, 0x89, 0xCF, 0xE8, 0x40, 0x69,
                0xCD, 0x04,
            ],
        },
        insns: &[&[0x56], &[0x57], &[0x48, 0x83, 0xEC, 0x28]],
        jump: Jump::Near5,
    },
);
/// `0x4FD2B50 (context, packed index*, view)`: copies one SRV-type descriptor into the context's descriptor table:
/// destination `[ctx + 0x10] + ((packed >> 16) & 0x3FF) * [0x75E7000]`, source the view object's handle `[view +
/// 0x18]`, or with no view the null SRV for the dimension in `packed` (bit 15: 4, else bits 12-13). With the layer's
/// flag set it is `CopyDescriptorsSimple(1, dest, source, 0)` (compared as a device call); with the flag clear 32 bytes
/// are copied (snapshot of the destination).
pub(super) static TABLE_COPY_SRV: Shadow = Shadow::new(
    "TABLE_COPY_SRV",
    ShadowSite {
        site: Site {
            name: "TABLE_COPY_SRV",
            rva: 0x4FD2B50,
            expected: &[
                0x48, 0x83, 0xEC, 0x28, 0x4D, 0x85, 0xC0, 0x74, 0x44, 0x8B, 0x02, 0x49, 0x83, 0xC0,
                0x18, 0xBA,
            ],
        },
        insns: &[&[0x48, 0x83, 0xEC, 0x28], &[0x4D, 0x85, 0xC0]],
        jump: Jump::Near5,
    },
);
/// `0x4FD2BF0 (heap base, packed index, view)`: the same copy for the raw table: destination `base + ((packed >> 16) &
/// 0x3FF) * [0x75E7000]`, source `[view + 0x38]`, or with no view the null descriptor `[0x75E7598]`.
pub(super) static TABLE_COPY_RAW: Shadow = Shadow::new(
    "TABLE_COPY_RAW",
    ShadowSite {
        site: Site {
            name: "TABLE_COPY_RAW",
            rva: 0x4FD2BF0,
            expected: &[
                0x48, 0x83, 0xEC, 0x28, 0x49, 0x8D, 0x40, 0x38, 0x4D, 0x85, 0xC0, 0x4C, 0x8D, 0x05,
                0x96, 0x49,
            ],
        },
        insns: &[&[0x48, 0x83, 0xEC, 0x28], &[0x49, 0x8D, 0x40, 0x38]],
        jump: Jump::Near5,
    },
);
/// `0x4FD2C60 (context, packed index*, view)`: as `TABLE_COPY_SRV` with the null UAVs (`0x75E7570`).
pub(super) static TABLE_COPY_UAV: Shadow = Shadow::new(
    "TABLE_COPY_UAV",
    ShadowSite {
        site: Site {
            name: "TABLE_COPY_UAV",
            rva: 0x4FD2C60,
            expected: &[
                0x48, 0x83, 0xEC, 0x28, 0x4D, 0x85, 0xC0, 0x74, 0x44, 0x8B, 0x02, 0x49, 0x83, 0xC0,
                0x18, 0xBA,
            ],
        },
        insns: &[&[0x48, 0x83, 0xEC, 0x28], &[0x4D, 0x85, 0xC0]],
        jump: Jump::Near5,
    },
);
/// `0x555EB70 (texture view object, ...)`: when `[obj + 8]` is zero, copies the null SRV of the texture's dimension
/// (`[0x75E7540 + byte[obj + 0x3E] * 8]`) to the view's handle `[[obj + 0x28] + 0x18]` (the same device call or 32-byte
/// copy as above) and then flushes it (`0x4ECC830`, type 0); otherwise it tail-calls the texture view chooser (skipped).
pub(super) static NULL_DESC_COPY: Shadow = Shadow::new(
    "NULL_DESC_COPY",
    ShadowSite {
        site: Site {
            name: "NULL_DESC_COPY",
            rva: 0x555EB70,
            expected: &[
                0x56, 0x48, 0x83, 0xEC, 0x30, 0x89, 0xD0, 0x48, 0x89, 0xCA, 0x48, 0x8B, 0x49, 0x28,
                0x83, 0x7A,
            ],
        },
        insns: &[&[0x56], &[0x48, 0x83, 0xEC, 0x30]],
        jump: Jump::Near5,
    },
);
/// `0x4FA8620 (context, slot, view)`: stores a root descriptor-table address at `[ctx + 0x32160 + slot * 8]` (`0` for no
/// view, else `[0x75E73B0] + [view + 0x10]`) and sets bits `0x1011 << slot` in the dirty mask `[ctx + 0x20]`.
/// Snapshot of those two qwords.
static ROOT_TABLE_A: Shadow = Shadow::new(
    "ROOT_TABLE_A",
    ShadowSite {
        site: Site {
            name: "ROOT_TABLE_A",
            rva: 0x4FA8620,
            expected: &[
                0x4D, 0x85, 0xC0, 0x74, 0x0D, 0x48, 0x8B, 0x05, 0x84, 0xED, 0x63, 0x02, 0x49, 0x03,
                0x40, 0x10,
            ],
        },
        insns: &[&[0x4D, 0x85, 0xC0], &[0x74, 0x0D]],
        jump: Jump::Near5,
    },
);
/// `0x4FA9380 (context, slot, view)`: the same for the table at `[ctx + 0x31CE0 + slot * 8]`.
static ROOT_TABLE_B: Shadow = Shadow::new(
    "ROOT_TABLE_B",
    ShadowSite {
        site: Site {
            name: "ROOT_TABLE_B",
            rva: 0x4FA9380,
            expected: &[
                0x4D, 0x85, 0xC0, 0x75, 0x04, 0x31, 0xC0, 0xEB, 0x0B, 0x48, 0x8B, 0x05, 0x20, 0xE0,
                0x63, 0x02,
            ],
        },
        insns: &[&[0x4D, 0x85, 0xC0], &[0x75, 0x04]],
        jump: Jump::Near5,
    },
);
/// `0x248FF90 (context, pointer, size)`: stores the address (CPU to GPU remap of `pointer`) at `[ctx + 0xDAC0]`, the
/// size at `[ctx + 0xDAE0]` (zero-extended) and sets bit 4 of the byte `[ctx + 0x1252C]`. Snapshot of the three.
static ADDR_SET_DAC0: Shadow = Shadow::new(
    "ADDR_SET_DAC0",
    ShadowSite {
        site: Site {
            name: "ADDR_SET_DAC0",
            rva: 0x248FF90,
            expected: &[
                0x4C, 0x8B, 0x0D, 0x29, 0xDB, 0x98, 0x07, 0x48, 0x89, 0xD0, 0x4C, 0x29, 0xC8, 0x72,
                0x16, 0x4C,
            ],
        },
        insns: &[&[0x4C, 0x8B, 0x0D, 0x29, 0xDB, 0x98, 0x07]],
        jump: Jump::Near5,
    },
);
/// `0x4F80240 (context, pointer, size)`: the same at `[ctx + 0xDA40]`, `[ctx + 0xDA60]` and the byte `[ctx + 0x24]`; first it
/// clears a pending node at `[ctx + 0x47A00]` (dropping a reference of it through `0x4DA9F50`, whose own writes are
/// outside this snapshot). Snapshot of the four.
static ADDR_SET_DA40: Shadow = Shadow::new(
    "ADDR_SET_DA40",
    ShadowSite {
        site: Site {
            name: "ADDR_SET_DA40",
            rva: 0x4F80240,
            expected: &[
                0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x8B, 0x81, 0x00, 0x7A, 0x04, 0x00,
                0x48, 0xC7,
            ],
        },
        insns: &[&[0x56], &[0x57], &[0x53], &[0x48, 0x83, 0xEC, 0x20]],
        jump: Jump::Near5,
    },
);
/// `0x4D9D9A0 (context, size, alignment) -> pointer or 0`: bumps the context's ring cursor DOWN: `cursor =
/// ((cursor - (size + ring base)) & ~(alignment - 1)) + ring base`, returned; `[ctx + 0x90]` is the cursor, `[ctx + 0x98]`
/// the room left (a dword, reduced by what was used; not enough room gives 0 and no change). Ours only computes the
/// new cursor and room from the "before" bytes. Snapshot of the two fields.
static RING_BUMP_DOWN: Shadow = Shadow::new(
    "RING_BUMP_DOWN",
    ShadowSite {
        site: Site {
            name: "RING_BUMP_DOWN",
            rva: 0x4D9D9A0,
            expected: &[
                0x4C, 0x8B, 0x91, 0x90, 0x00, 0x00, 0x00, 0x4C, 0x8B, 0x1D, 0x0A, 0x18, 0x84, 0x02,
                0x89, 0xD0,
            ],
        },
        insns: &[&[0x4C, 0x8B, 0x91, 0x90, 0x00, 0x00, 0x00]],
        jump: Jump::Near5,
    },
);
/// `0x4E3CC00 (context, size) -> pointer or 0`: the same with 16-byte alignment.
static RING_BUMP_DOWN16: Shadow = Shadow::new(
    "RING_BUMP_DOWN16",
    ShadowSite {
        site: Site {
            name: "RING_BUMP_DOWN16",
            rva: 0x4E3CC00,
            expected: &[
                0x4C, 0x8B, 0x89, 0x90, 0x00, 0x00, 0x00, 0x4C, 0x8B, 0x15, 0xAA, 0x25, 0x7A, 0x02,
                0x89, 0xD2,
            ],
        },
        insns: &[&[0x4C, 0x8B, 0x89, 0x90, 0x00, 0x00, 0x00]],
        jump: Jump::Near5,
    },
);
/// `0x4DBE210 (range in*, range out*, texture)`: the tracker's subresource range as the texture sees it: an input range
/// (dword + word) whose word is `<= 0xEFFF` is copied; larger ones (the "whole texture" marker) become `{0, flags,
/// (levels << 12) | slices}` from the texture's format (`+0x3F`), dimension (`+0x3E`), array size (`+0x3C`) and level
/// count (`+0x42`). Writes 6 bytes (snapshot); skipped when the two buffers overlap.
static RANGE_PACK: Shadow = Shadow::new(
    "RANGE_PACK",
    ShadowSite {
        site: Site {
            name: "RANGE_PACK",
            rva: 0x4DBE210,
            expected: &[
                0x66, 0x81, 0x79, 0x04, 0xFF, 0xEF, 0x0F, 0x86, 0x96, 0x00, 0x00, 0x00, 0x41, 0x0F,
                0xB7, 0x40,
            ],
        },
        insns: &[&[0x66, 0x81, 0x79, 0x04, 0xFF, 0xEF]],
        jump: Jump::Near5,
    },
);

pub(super) fn resolver_emit_sites() -> [&'static Site; 3] {
    [&USAGE_SYNC.site.site, &USAGE_ACCESS.site.site, &RANGE_PACK.site.site]
}
/// `0x4DBE170 (range in*, range out*, texture)`: `RANGE_PACK` when `word[tex + 0x10] & 0x1F80 == 0x980`, else
/// `RANGE_DEFAULT`.
static RANGE_SELECT: Shadow = Shadow::new(
    "RANGE_SELECT",
    ShadowSite {
        site: Site {
            name: "RANGE_SELECT",
            rva: 0x4DBE170,
            expected: &[
                0x41, 0x0F, 0xB7, 0x40, 0x10, 0x25, 0x80, 0x1F, 0x00, 0x00, 0x66, 0x3D, 0x80, 0x09,
                0x75, 0x05,
            ],
        },
        insns: &[&[0x41, 0x0F, 0xB7, 0x40, 0x10]],
        jump: Jump::Near5,
    },
);
/// `0x4DBE190 (range out*)`: writes the default range `{0x210000, 0x1001}` (6 bytes, snapshot).
static RANGE_DEFAULT: Shadow = Shadow::new(
    "RANGE_DEFAULT",
    ShadowSite {
        site: Site {
            name: "RANGE_DEFAULT",
            rva: 0x4DBE190,
            expected: &[
                0xC7, 0x01, 0x00, 0x00, 0x21, 0x00, 0x66, 0xC7, 0x41, 0x04, 0x01, 0x10, 0xC3, 0xCC,
                0xCC, 0xCC,
            ],
        },
        insns: &[&[0xC7, 0x01, 0x00, 0x00, 0x21, 0x00]],
        jump: Jump::Near5,
    },
);

pub(super) fn resolver_publish_sites() -> [&'static Site; 3] {
    [&RANGE_SELECT.site.site, &RANGE_DEFAULT.site.site, &RANGE_PACK.site.site]
}

/// All of them, with their wrappers.
fn all() -> [(&'static Shadow, usize); 27] {
    [
        (&USAGE_SYNC, usage_sync_w as *const () as usize),
        (&USAGE_ACCESS, usage_access_w as *const () as usize),
        (&FENCE_TOKEN_DONE, fence_w as *const () as usize),
        (&RING_CONTAINS, ring_contains_w as *const () as usize),
        (&RING_OFFSET, ring_offset_w as *const () as usize),
        (&STATS_RING_SLOT, stats_slot_w as *const () as usize),
        (&TRACK_RECORD_SIZE, record_size_w as *const () as usize),
        (&FORMAT_TABLE, format_table_w as *const () as usize),
        (&GPU_TO_CPU, g2c_w as *const () as usize),
        (&GPU_TO_CPU_TWICE, g2c2_w as *const () as usize),
        (&ALLOC_FLAG_TEST, alloc_test_w as *const () as usize),
        (&ALLOC_FLAG_BITS, alloc_bits_w as *const () as usize),
        (&ALLOC_BLOCK_INFO, alloc_info_w as *const () as usize),
        (&PHASE_SET, phase_w as *const () as usize),
        (&TABLE_COPY_SRV, table_srv_w as *const () as usize),
        (&TABLE_COPY_RAW, table_raw_w as *const () as usize),
        (&TABLE_COPY_UAV, table_uav_w as *const () as usize),
        (&NULL_DESC_COPY, null_desc_w as *const () as usize),
        (&ROOT_TABLE_A, root_a_w as *const () as usize),
        (&ROOT_TABLE_B, root_b_w as *const () as usize),
        (&ADDR_SET_DAC0, addr_dac0_w as *const () as usize),
        (&ADDR_SET_DA40, addr_da40_w as *const () as usize),
        (&RING_BUMP_DOWN, bump_w as *const () as usize),
        (&RING_BUMP_DOWN16, bump16_w as *const () as usize),
        (&RANGE_PACK, range_pack_w as *const () as usize),
        (&RANGE_SELECT, range_select_w as *const () as usize),
        (&RANGE_DEFAULT, range_default_w as *const () as usize),
    ]
}

// Ring cursor, offset and outside-ring release-check branches support replacement
// mode. Keep actual replacement calls separate from shadow comparisons.
struct RingReplacement {
    installed: AtomicBool,
    handled: AtomicU64,
    fallback: AtomicU64,
}

impl RingReplacement {
    const fn new() -> Self {
        Self { installed: AtomicBool::new(false), handled: AtomicU64::new(0), fallback: AtomicU64::new(0) }
    }
}

static RING_REPLACEMENTS: [RingReplacement; 4] = [const { RingReplacement::new() }; 4];

fn ring_replacement(s: &Shadow) -> Option<(usize, usize)> {
    match s.name {
        "RING_OFFSET" => Some((0, ring_offset_replace as *const () as usize)),
        "RING_BUMP_DOWN" => Some((1, bump_replace as *const () as usize)),
        "RING_BUMP_DOWN16" => Some((2, bump16_replace as *const () as usize)),
        "RING_CONTAINS" => Some((3, ring_contains_replace as *const () as usize)),
        _ => None,
    }
}

/// Installs checked shadows or explicitly enabled replacements before title code runs.
pub(super) fn install(base: usize, size: usize) {
    shadow::BASE.store(base, Relaxed);
    for (s, wrapper) in all() {
        if Mode::of(s.name) == Mode::On {
            if s.name == FORMAT_TABLE.name {
                super::format_lookup::install(base, size, s, super::format_lookup::Kind::Size);
                continue;
            }
            if let Some((index, target)) = ring_replacement(s) {
                let global_end = if index == 0 { RING_CURSOR_BASE + 8 } else { RING_TOTAL + 8 };
                if global_end > size {
                    eprintln!("VIctory: {} replacement skipped: ring globals outside image", s.name);
                    continue;
                }
                if shadow::install_replacement(base, size, s, target).is_ok() {
                    RING_REPLACEMENTS[index].installed.store(true, Relaxed);
                    eprintln!("VIctory: VICTORY_HOOK_{}=1", s.name);
                }
            } else if let Some((index, target, global_end)) = state_address::replacement(s) {
                if global_end > size {
                    eprintln!("VIctory: {} replacement skipped: state globals outside image", s.name);
                    continue;
                }
                if shadow::install_replacement(base, size, s, target).is_ok() {
                    state_address::mark_installed(index);
                    eprintln!("VIctory: VICTORY_HOOK_{}=1", s.name);
                }
            } else if let Some((index, target, global_end)) = tracker_state::replacement(s) {
                // The layer's comparison run must observe original behavior.
                if super::layer_tracker::mode() == Mode::Check {
                    eprintln!("VIctory: {} replacement skipped: tracker comparison mode", s.name);
                    continue;
                }
                if global_end <= size && shadow::install_replacement(base, size, s, target).is_ok() {
                    tracker_state::mark_installed(index);
                    eprintln!("VIctory: VICTORY_HOOK_{}=1", s.name);
                }
            }
            continue;
        }
        if !shadow::wanted(s.name) {
            continue;
        }
        if shadow::install(base, size, s, wrapper).is_ok() {
            eprintln!("VIctory: VICTORY_HOOK_{}=check", s.name);
        }
    }
}

/// The shadow summary of this batch: one line of per-function figures (none when nothing is installed).
#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    let parts: Vec<String> = all()
        .iter()
        .filter(|(s, _)| s.stats.installed.load(Relaxed) &&
            !(s.name == FORMAT_TABLE.name && super::format_lookup::installed(super::format_lookup::Kind::Size)) &&
            !ring_replacement(s).is_some_and(|(i, _)| RING_REPLACEMENTS[i].installed.load(Relaxed)) &&
            !state_address::replacement(s).is_some_and(|(i, _, _)| state_address::installed(i)) &&
            !tracker_state::replacement(s).is_some_and(|(i, _, _)| tracker_state::installed(i)))
        .map(|(s, _)| s.stats.line())
        .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

#[cfg(feature = "diagnostics")]
pub(super) fn ring_summary() -> Option<String> {
    let parts: Vec<_> = all().iter().filter_map(|(s, _)| {
        let (i, _) = ring_replacement(s)?;
        let r = &RING_REPLACEMENTS[i];
        r.installed.load(Relaxed).then(|| format!("{} {} handled, {} original fallback",
            s.name, r.handled.load(Relaxed), r.fallback.load(Relaxed)))
    }).collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

#[cfg(feature = "diagnostics")]
pub(super) fn address_summary() -> Option<String> { state_address::summary() }

#[cfg(feature = "diagnostics")]
pub(super) fn tracker_summary() -> Option<String> { tracker_state::summary() }

// ---- the models that are pure functions of their inputs ----

/// `USAGE_SYNC` by usage id 1..33 and `[dl set][r8d set]`: the sync bits (read off the title's jump table).
const SYNC: [[u32; 4]; 33] = [
    [0x1000, 0x1000, 0x1000, 0x1000], // usage 1
    [0x80, 0x80, 0x88, 0x88],         // usage 2
    [0x1, 0x1, 0x1, 0x1],             // usage 3
    [0x1, 0x1, 0x1, 0x1],             // usage 4
    [0x1000, 0x1000, 0x1000, 0x1000], // usage 5
    [0x800, 0x800, 0x800, 0x800],     // usage 6
    [0x1000, 0x1000, 0x1000, 0x1000], // usage 7
    [0x4, 0x4, 0x4, 0x4],             // usage 8
    [0x8, 0x8, 0x8, 0x8],             // usage 9
    [0x1004, 0x1004, 0x1004, 0x1004], // usage 10
    [0x1000, 0x1000, 0x1000, 0x1000], // usage 11
    [0x1, 0x1, 0x1, 0x1],             // usage 12
    [0x1, 0x1, 0x1, 0x1],             // usage 13
    [0x40, 0x40, 0x40, 0x40],         // usage 14
    [0x20, 0x20, 0x20, 0x20],         // usage 15
    [0x20, 0x20, 0x20, 0x20],         // usage 16
    [0x20, 0x20, 0x20, 0x20],         // usage 17
    [0x20, 0x20, 0x20, 0x20],         // usage 18
    [0x1020, 0x1020, 0x1020, 0x1020], // usage 19
    [0x1000, 0x20, 0x1000, 0x20],     // usage 20
    [0x20, 0x1000, 0x20, 0x1000],     // usage 21
    [0x0, 0x0, 0x0, 0x0],             // usage 22
    [0x10, 0x10, 0x10, 0x10],         // usage 23
    [0x200, 0x200, 0x200, 0x200],     // usage 24
    [0x200, 0x200, 0x200, 0x200],     // usage 25
    [0x200, 0x200, 0x200, 0x200],     // usage 26
    [0x200, 0x200, 0x200, 0x200],     // usage 27
    [0x0, 0x0, 0x0, 0x0],             // usage 28
    [0x40, 0x40, 0x40, 0x40],         // usage 29
    [0x20, 0x20, 0x20, 0x20],         // usage 30
    [0x1, 0x1, 0x1, 0x1],             // usage 31
    [0x400, 0x400, 0x400, 0x400],     // usage 32
    [0x400, 0x400, 0x400, 0x400],     // usage 33
];
/// `USAGE_ACCESS` by usage id 1..33 and `[edx set]` (columns 0 and 2): the access bits.
const ACCESS: [[u32; 4]; 33] = [
    [0x80, 0x80, 0x80, 0x80],                         // usage 1
    [0x80, 0x80, 0x80, 0x80],                         // usage 2
    [0x0, 0x0, 0x0, 0x0],                             // usage 3
    [0x0, 0x0, 0x0, 0x0],                             // usage 4
    [0x10, 0x10, 0x10, 0x10],                         // usage 5
    [0x200, 0x200, 0x200, 0x200],                     // usage 6
    [0x2, 0x2, 0x2, 0x2],                             // usage 7
    [0x4, 0x4, 0x4, 0x4],                             // usage 8
    [0x1, 0x1, 0x1, 0x1],                             // usage 9
    [0x84, 0x84, 0x84, 0x84],                         // usage 10
    [0x81, 0x81, 0x81, 0x81],                         // usage 11
    [0x0, 0x0, 0x0, 0x0],                             // usage 12
    [0x0, 0x0, 0x0, 0x0],                             // usage 13
    [0x8, 0x8, 0x8, 0x8],                             // usage 14
    [0x20, 0x20, 0x20, 0x20],                         // usage 15
    [0x40, 0x40, 0x40, 0x40],                         // usage 16
    [0x40, 0x40, 0x20, 0x20],                         // usage 17
    [0x20, 0x20, 0x40, 0x40],                         // usage 18
    [0xC0, 0xC0, 0xC0, 0xC0],                         // usage 19
    [0xC0, 0xC0, 0x20, 0x20],                         // usage 20
    [0x20, 0x20, 0xC0, 0xC0],                         // usage 21
    [0x80000000, 0x80000000, 0x80000000, 0x80000000], // usage 22
    [0x10000, 0x10000, 0x10000, 0x10000],             // usage 23
    [0x800, 0x800, 0x800, 0x800],                     // usage 24
    [0x400, 0x400, 0x400, 0x400],                     // usage 25
    [0x800, 0x800, 0x800, 0x800],                     // usage 26
    [0x400, 0x400, 0x400, 0x400],                     // usage 27
    [0x80000000, 0x80000000, 0x80000000, 0x80000000], // usage 28
    [0x8, 0x8, 0x8, 0x8],                             // usage 29
    [0x20, 0x20, 0x20, 0x20],                         // usage 30
    [0x0, 0x0, 0x0, 0x0],                             // usage 31
    [0x2000, 0x2000, 0x2000, 0x2000],                 // usage 32
    [0x1000, 0x1000, 0x1000, 0x1000],                 // usage 33
];

/// `USAGE_SYNC`: the sync bits of usage `usage` (1..33; anything else 1).
pub fn usage_sync(usage: u16, dl: bool, r8: bool) -> u32 {
    match usize::from(usage).checked_sub(1).filter(|&i| i < 33) {
        Some(i) => SYNC[i][(usize::from(dl) << 1) | usize::from(r8)],
        None => 1,
    }
}

/// `USAGE_ACCESS`: the access bits of usage `usage` (1..33; anything else 0).
pub fn usage_access(usage: u16, edx_set: bool) -> u32 {
    match usize::from(usage).checked_sub(1).filter(|&i| i < 33) {
        Some(i) => ACCESS[i][usize::from(edx_set) << 1],
        None => 0,
    }
}

/// A GPU address inside `[gpu, gpu + size)` goes to the CPU address, else it stays (the reverse of `batch::remap`).
pub fn gpu_to_cpu(p: usize, cpu: usize, size: usize, gpu: usize) -> usize {
    if gpu > p || gpu.wrapping_add(size) <= p {
        p
    } else {
        (p - gpu).wrapping_add(cpu)
    }
}

fn remap_globals() -> (usize, usize, usize) {
    (r64(gp(REMAP_CPU)), r64(gp(REMAP_SIZE)), r64(gp(REMAP_GPU)))
}

fn g2c(p: usize) -> usize {
    let (cpu, size, gpu) = remap_globals();
    gpu_to_cpu(p, cpu, size, gpu)
}

fn c2g(p: usize) -> usize {
    let (cpu, size, gpu) = remap_globals();
    remap(p, cpu, size, gpu)
}

/// The allocator header's dword offset from a block's CPU address: `[p + 0x20] - [p + 0x28]`, or `0x38` when that
/// borrows.
fn header_offset(p: usize) -> usize {
    let (a, b) = (r64(p + 0x20), r64(p + 0x28));
    if a >= b { a - b } else { 0x38 }
}

/// `RING_BUMP_DOWN`: the cursor moves down by `size` below `ring_base`, aligned by `mask`; none when the room (a dword)
/// would go negative. Returns the new `(cursor, room)`.
pub fn bump_down(
    cursor: u64,
    room: u32,
    ring_base: u64,
    size: u32,
    mask: u64,
) -> Option<(u64, u32)> {
    let top = u64::from(size).wrapping_add(ring_base);
    let new = (cursor.wrapping_sub(top) & mask).wrapping_add(ring_base);
    let used = (cursor as u32).wrapping_sub(new as u32);
    room.checked_sub(used).map(|left| (new, left))
}

/// The texture fields `RANGE_PACK` reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RangeTex {
    pub array: u16, // +0x3C
    pub dim: u8,    // +0x3E
    pub format: u8, // +0x3F
    pub levels: u8, // +0x42
}

/// `RANGE_PACK`: the output range for the input range `inp` (6 bytes: dword, word) of a texture.
pub fn range_pack(inp: [u8; 6], t: &RangeTex) -> [u8; 6] {
    if u16::from_le_bytes([inp[4], inp[5]]) <= 0xEFFF {
        return inp;
    }
    let fmt = u32::from(t.format);
    // formats 0x14, 0x28, 0x37 (the mask) and 0x76 take the second branch of the flag computation
    let special = (fmt <= 0x37 && (0x0080_0100_0010_0000u64 >> fmt) & 1 == 1) || fmt == 0x76;
    let flag = if special {
        if fmt != 0x14 {
            u32::from(fmt != 0x76) << 4
        } else {
            0
        }
    } else {
        0x10
    };
    let levels = u32::from(t.levels);
    let count = if t.dim == 3 { 1 } else { u32::from(t.array) };
    let w1 = ((count << 5 | (levels & 0xF)) | flag) ^ 0x10;
    let w2 = (count & 0xFFF) | (levels << 12);
    let mut out = [0u8; 6];
    out[2..4].copy_from_slice(&(w1 as u16).to_le_bytes());
    out[4..6].copy_from_slice(&(w2 as u16).to_le_bytes());
    out
}

/// `RANGE_SELECT`: `range_pack` when `flags & 0x1F80 == 0x980` (`flags` is the word at texture `+0x10`), else the
/// default range.
pub fn range_select(inp: [u8; 6], flags: u16, t: &RangeTex) -> [u8; 6] {
    if flags & 0x1F80 == 0x0980 {
        range_pack(inp, t)
    } else {
        DEFAULT_RANGE
    }
}

/// `RANGE_DEFAULT`: the default range.
pub const DEFAULT_RANGE: [u8; 6] = [0x00, 0x00, 0x21, 0x00, 0x01, 0x10];

/// `STATS_RING_SLOT`: the slot's address.
pub fn stats_slot(index: u32, v: u32, table: u64) -> u64 {
    let nine = v.wrapping_add(v).wrapping_mul(9);
    (u64::from(nine) << 2)
        .wrapping_add(table)
        .wrapping_add(u64::from(index) * 4)
}

/// `TRACK_RECORD_SIZE`: the state size for `count` subresources.
pub fn record_size(count: u16) -> u64 {
    let n = u32::from(count).wrapping_mul(5);
    u64::from((n.wrapping_mul(2).wrapping_add(7)) >> 3) + 0x10
}

/// The table copies' address arithmetic: `(destination, source dim for a null source)`.
pub fn table_slot(packed: u32) -> (u32, usize) {
    let index = (packed >> 16) & 0x3FF;
    let dim = if packed & 0x8000 != 0 {
        4
    } else {
        ((packed >> 12) & 3) as usize
    };
    (index, dim)
}

// ---- wrappers ----

// ---- USAGE_SYNC / USAGE_ACCESS ----

extern "win64" fn usage_sync_w(usage: u32, edx: u32, r8d: u32) -> u32 {
    // SAFETY: the stub is the title's function with this signature (the argument registers it reads).
    let orig: extern "win64" fn(u32, u32, u32) -> u32 =
        unsafe { std::mem::transmute(USAGE_SYNC.original()) };
    snap::shadow_snap(
        &USAGE_SYNC.stats,
        &[],
        || orig(usage, edx, r8d),
        |_, _| Expect::Ret(usage_sync(usage as u16, edx as u8 != 0, r8d != 0)),
        args!(usage, edx, r8d),
    )
}

extern "win64" fn usage_access_w(usage: u32, edx: u32) -> u32 {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(u32, u32) -> u32 =
        unsafe { std::mem::transmute(USAGE_ACCESS.original()) };
    snap::shadow_snap(
        &USAGE_ACCESS.stats,
        &[],
        || orig(usage, edx),
        |_, _| Expect::Ret(usage_access(usage as u16, edx != 0)),
        args!(usage, edx),
    )
}

// ---- FENCE_TOKEN_DONE ----

extern "win64" fn fence_w(token: u64) -> u8 {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(u64) -> u8 =
        unsafe { std::mem::transmute(FENCE_TOKEN_DONE.original()) };
    let queue = (token >> 56) as u32;
    let other_queue = queue.wrapping_sub(11) > 0xFFFF_FFF9; // queues 5..10 go elsewhere
    let fence = if other_queue {
        0
    } else {
        r64(gp(FENCES) + queue as usize * 8)
    };
    let cached_before = if fence != 0 {
        r64(fence + 0x18) as u64
    } else {
        0
    };
    let got = Cell::new(0u8);
    snap::shadow_snap(
        &FENCE_TOKEN_DONE.stats,
        &[],
        || {
            let r = orig(token);
            got.set(r);
            r
        },
        |_, _| {
            if other_queue {
                return Expect::Skip;
            }
            if fence == 0 {
                return Expect::Ret(1);
            }
            let reached = |v: u64| (v.wrapping_sub(token) >> 55) & 1 == 0;
            if reached(cached_before) {
                return Expect::Ret(1);
            }
            let want = reached(r64(fence + 0x18) as u64);
            if want && got.get() == 0 {
                return Expect::Skip; // another thread refreshed the cache after the original read it
            }
            Expect::Ret(u8::from(want))
        },
        args!(token),
    )
}

// ---- RING_CONTAINS / RING_OFFSET / STATS_RING_SLOT / TRACK_RECORD_SIZE / FORMAT_TABLE ----

extern "win64" fn ring_contains_w(p: usize) -> u8 {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize) -> u8 =
        unsafe { std::mem::transmute(RING_CONTAINS.original()) };
    snap::shadow_snap(
        &RING_CONTAINS.stats,
        &[],
        || orig(p),
        |_, _| {
            Expect::Ret(u8::from(
                (p.wrapping_sub(r64(gp(RING_CPU_BASE)))) < r64(gp(RING_TOTAL)),
            ))
        },
        args!(p),
    )
}

extern "win64" fn ring_contains_replace(p: usize) -> u8 {
    let stats = &RING_REPLACEMENTS[3];
    let image = base();
    // The two globals are immutable after initialization (see RING_CONTAINS).
    // With a non-wrapping extent, the original unsigned-subtraction test is
    // false exactly outside the half-open interval. Only this branch is pure.
    if image != 0 && image.checked_add(RING_TOTAL + 8).is_some() {
        let ring = r64(image + RING_CPU_BASE);
        let size = r64(image + RING_TOTAL);
        if ring != 0 && size != 0 {
            if let Some(end) = ring.checked_add(size) {
                if p < ring || p >= end {
                    stats.handled.fetch_add(1, Relaxed);
                    return 0;
                }
            }
        }
    }
    // In-range calls drop a shared reference. Unknown extents are also the
    // original's responsibility; no title memory has been modified here.
    stats.fallback.fetch_add(1, Relaxed);
    let orig: extern "win64" fn(usize) -> u8 =
        unsafe { std::mem::transmute(RING_CONTAINS.original()) };
    orig(p)
}

extern "win64" fn ring_offset_w(p: usize) -> usize {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize) -> usize =
        unsafe { std::mem::transmute(RING_OFFSET.original()) };
    snap::shadow_snap(
        &RING_OFFSET.stats,
        &[],
        || orig(p),
        |_, _| Expect::Ret(ring_offset(p, r64(gp(RING_CURSOR_BASE)))),
        args!(p),
    )
}

extern "win64" fn ring_offset_replace(p: usize) -> usize {
    RING_REPLACEMENTS[0].handled.fetch_add(1, Relaxed);
    // This pure function is an unsigned subtraction in the original,
    // including pointers outside the ring. Read the current base on every call.
    ring_offset(p, r64(gp(RING_CURSOR_BASE)))
}

fn ring_offset(pointer: usize, base: usize) -> usize {
    pointer.wrapping_sub(base)
}

extern "win64" fn stats_slot_w(index: u32) -> usize {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(u32) -> usize =
        unsafe { std::mem::transmute(STATS_RING_SLOT.original()) };
    snap::shadow_snap(
        &STATS_RING_SLOT.stats,
        &[],
        || orig(index),
        |_, _| {
            Expect::Ret(
                stats_slot(index, r32(gp(STATS_INDEX)), r64(gp(STATS_TABLE)) as u64) as usize,
            )
        },
        args!(index),
    )
}

extern "win64" fn record_size_w(id: u32) -> usize {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(u32) -> usize =
        unsafe { std::mem::transmute(TRACK_RECORD_SIZE.original()) };
    snap::shadow_snap(
        &TRACK_RECORD_SIZE.stats,
        &[],
        || orig(id),
        |_, _| {
            let rec = r64(r64(gp(TRACK_TABLE))
                .wrapping_add(usize::from(id as u16) * 8)
                .wrapping_sub(8));
            Expect::Ret(record_size(r16(rec + 0x80)) as usize)
        },
        args!(id),
    )
}

extern "win64" fn format_table_w(code: u32) -> u32 {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(u32) -> u32 =
        unsafe { std::mem::transmute(FORMAT_TABLE.original()) };
    snap::shadow_snap(
        &FORMAT_TABLE.stats,
        &[],
        || orig(code),
        |_, _| {
            let c = code as u8;
            if (c as i8) <= 0 {
                return Expect::Ret(0);
            }
            Expect::Ret(r32(gp(FORMAT_SIZES) + usize::from(c - 1) * 4))
        },
        args!(code),
    )
}

// ---- GPU_TO_CPU ----

extern "win64" fn g2c_w(p: usize, obj: usize) -> usize {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, usize) -> usize =
        unsafe { std::mem::transmute(GPU_TO_CPU.original()) };
    snap::shadow_snap(
        &GPU_TO_CPU.stats,
        &[],
        || orig(p, obj),
        |_, _| {
            if obj != 0 {
                Expect::Skip
            } else {
                Expect::Ret(g2c(p))
            }
        },
        args!(p, obj),
    )
}

extern "win64" fn g2c2_w(p: usize, obj: usize) -> usize {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, usize) -> usize =
        unsafe { std::mem::transmute(GPU_TO_CPU_TWICE.original()) };
    snap::shadow_snap(
        &GPU_TO_CPU_TWICE.stats,
        &[],
        || orig(p, obj),
        |_, _| {
            if obj != 0 {
                Expect::Skip
            } else {
                Expect::Ret(g2c(g2c(p)))
            }
        },
        args!(p, obj),
    )
}

// ---- the allocator header functions ----

extern "win64" fn alloc_test_w(ptr: usize) -> u8 {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize) -> u8 =
        unsafe { std::mem::transmute(ALLOC_FLAG_TEST.original()) };
    snap::shadow_snap(
        &ALLOC_FLAG_TEST.stats,
        &[],
        || orig(ptr),
        |_, _| {
            let p = g2c(ptr);
            let bits = r32(p.wrapping_add(header_offset(p)));
            Expect::Ret(u8::from(bits & 0x0108_0000 == 0x0100_0000))
        },
        args!(ptr),
    )
}

extern "win64" fn alloc_bits_w(ptr: usize, out: usize) -> u8 {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, usize) -> u8 =
        unsafe { std::mem::transmute(ALLOC_FLAG_BITS.original()) };
    snap::shadow_snap(
        &ALLOC_FLAG_BITS.stats,
        &[(out, 1)],
        || orig(ptr, out),
        |scratch, _| {
            let p = g2c(ptr);
            let bits = r32(p.wrapping_add(header_offset(p)));
            scratch[0][0] = ((bits >> 18) & 1) as u8;
            Expect::Ret(u8::from((bits >> 19) & 1 == 0))
        },
        args!(ptr, out),
    )
}

extern "win64" fn alloc_info_w(out: usize, ptr: usize) -> usize {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, usize) -> usize =
        unsafe { std::mem::transmute(ALLOC_BLOCK_INFO.original()) };
    let regions: &[(usize, usize)] = if ptr == 0 { &[] } else { &[(out, 8)] };
    snap::shadow_snap(
        &ALLOC_BLOCK_INFO.stats,
        regions,
        || orig(out, ptr),
        |scratch, _| {
            if ptr == 0 {
                return Expect::Ret(0);
            }
            let p = g2c(ptr);
            let off = header_offset(p);
            if r8(p.wrapping_add(off).wrapping_add(2)) & 8 != 0 {
                return Expect::Ret(0);
            }
            let size = r64(p + 0x28) as u64;
            put_u64(&mut scratch[0], 0, size.wrapping_add(0xFF) & !0xFF);
            Expect::Ret(ptr.wrapping_add(off))
        },
        args!(out, ptr),
    )
}

// ---- PHASE_SET ----

extern "win64" fn phase_w(ctx: usize, phase: u32) {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, u32) = unsafe { std::mem::transmute(PHASE_SET.original()) };
    let obj = r64(ctx + 0x12188);
    let regions: Vec<(usize, usize)> = if obj != 0 {
        vec![(ctx + 8, 4), (obj + 8, 4)]
    } else {
        vec![(ctx + 8, 4)]
    };
    snap::shadow_snap(
        &PHASE_SET.stats,
        &regions,
        || orig(ctx, phase),
        |scratch, _| {
            if r64(ctx + 0x12188) != obj {
                return Expect::Skip; // the pass change moved the object: out of what is modelled
            }
            put_u32(&mut scratch[0], 0, phase);
            if obj != 0 {
                put_u32(&mut scratch[1], 0, phase);
            }
            Expect::WrittenOnly
        },
        args!(ctx, phase),
    );
}

// ---- the descriptor table copies ----

/// Is the layer's device flag set (descriptor copies go through the device)?
fn device_flag() -> bool {
    r8(r64(gp(DEVICE)) + 0x18) != 0
}

/// The model of one 32-byte table copy `dest <- source`: the device call when the flag is set, else the bytes.
fn model_copy(
    scratch: &mut [Vec<u8>],
    log: &mut Vec<Call>,
    flag: bool,
    dest: usize,
    source: usize,
) {
    if flag {
        log.push(Call::new(
            calllog::COPY_SIMPLE,
            [1, dest as u64, source as u64, 0],
            0,
            None,
        ));
    } else {
        scratch[0] = snap::read(source, 32);
    }
}

/// Runs a table copy (`orig`) and compares it with the copy `dest <- source`.
fn table_copy(
    s: &Shadow,
    dest: usize,
    source: usize,
    orig: impl FnOnce(),
    inputs: impl FnOnce() -> String,
) {
    let flag = device_flag();
    let regions: &[(usize, usize)] = if flag { &[] } else { &[(dest, 32)] };
    snap::shadow_snap(
        &s.stats,
        regions,
        orig,
        |scratch, log| {
            model_copy(scratch, log, flag, dest, source);
            Expect::Written
        },
        inputs,
    );
}

fn null_source(packed: u32, table: usize) -> usize {
    let (_, dim) = table_slot(packed);
    r64(gp(table) + dim * 8)
}

fn table_dest(index: u32, base_ptr: usize) -> usize {
    base_ptr.wrapping_add(index.wrapping_mul(r32(gp(INCREMENT))) as usize)
}

extern "win64" fn table_srv_w(ctx: usize, packed_ptr: usize, view: usize) {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, usize, usize) =
        unsafe { std::mem::transmute(TABLE_COPY_SRV.original()) };
    let packed = r32(packed_ptr);
    let (index, _) = table_slot(packed);
    let dest = table_dest(index, r64(ctx + 0x10));
    let source = if view != 0 {
        r64(view + 0x18)
    } else {
        null_source(packed, NULL_SRV_TABLE)
    };
    table_copy(
        &TABLE_COPY_SRV,
        dest,
        source,
        || orig(ctx, packed_ptr, view),
        args!(ctx, packed_ptr, view),
    );
}

extern "win64" fn table_uav_w(ctx: usize, packed_ptr: usize, view: usize) {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, usize, usize) =
        unsafe { std::mem::transmute(TABLE_COPY_UAV.original()) };
    let packed = r32(packed_ptr);
    let (index, _) = table_slot(packed);
    let dest = table_dest(index, r64(ctx + 0x10));
    let source = if view != 0 {
        r64(view + 0x18)
    } else {
        null_source(packed, NULL_UAV_TABLE)
    };
    table_copy(
        &TABLE_COPY_UAV,
        dest,
        source,
        || orig(ctx, packed_ptr, view),
        args!(ctx, packed_ptr, view),
    );
}

extern "win64" fn table_raw_w(heap: usize, packed: u32, view: usize) {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, u32, usize) =
        unsafe { std::mem::transmute(TABLE_COPY_RAW.original()) };
    let (index, _) = table_slot(packed);
    let dest = table_dest(index, heap);
    let source = if view != 0 {
        r64(view + 0x38)
    } else {
        r64(gp(NULL_RAW))
    };
    table_copy(
        &TABLE_COPY_RAW,
        dest,
        source,
        || orig(heap, packed, view),
        args!(heap, packed, view),
    );
}

extern "win64" fn null_desc_w(obj: usize, edx: u32, r8d: u32) {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, u32, u32) =
        unsafe { std::mem::transmute(NULL_DESC_COPY.original()) };
    if r32(obj + 8) != 0 {
        // The chooser path (a tail call into the texture view code): not modelled.
        NULL_DESC_COPY.stats.calls.fetch_add(1, Relaxed);
        NULL_DESC_COPY.stats.skip();
        return orig(obj, edx, r8d);
    }
    let view = r64(obj + 0x28);
    let dest = r64(view + 0x18);
    let source = r64(gp(NULL_SRV_TABLE) + usize::from(r8(obj + 0x3E)) * 8);
    let flag = device_flag();
    let regions: &[(usize, usize)] = if flag { &[] } else { &[(dest, 32)] };
    snap::shadow_snap(
        &NULL_DESC_COPY.stats,
        regions,
        || orig(obj, edx, r8d),
        |scratch, log| {
            model_copy(scratch, log, flag, dest, source);
            // then the flush (type 0): visible in the log when the flush function is hooked
            if FLUSH_VISIBLE.load(Relaxed) {
                log.push(Call::new(calllog::FLUSH, [0, 0, 0, 0], dest as u64, None));
            }
            Expect::Written
        },
        args!(obj, edx, r8d),
    );
}

// ---- the root table setters ----

fn root_table(
    s: &Shadow,
    orig: impl FnOnce(),
    ctx: usize,
    slot: u32,
    view: usize,
    table_at: usize,
) {
    let slot = (slot & 0xFF) as usize;
    let regions = [(ctx + table_at + slot * 8, 8), (ctx + 0x20, 8)];
    snap::shadow_snap(
        &s.stats,
        &regions,
        orig,
        |scratch, _| {
            let value = if view == 0 {
                0
            } else {
                r64(gp(HEAP_DELTA)).wrapping_add(r64(view + 0x10))
            };
            put_u64(&mut scratch[0], 0, value as u64);
            let dirty = get_u64(&scratch[1], 0) | (0x1011u64 << (slot & 63));
            put_u64(&mut scratch[1], 0, dirty);
            Expect::Written
        },
        || format!("ctx {ctx:#x}, slot {slot}, view {view:#x}"),
    );
}

extern "win64" fn root_a_w(ctx: usize, slot: u32, view: usize) {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, u32, usize) =
        unsafe { std::mem::transmute(ROOT_TABLE_A.original()) };
    root_table(
        &ROOT_TABLE_A,
        || orig(ctx, slot, view),
        ctx,
        slot,
        view,
        0x32160,
    );
}

extern "win64" fn root_b_w(ctx: usize, slot: u32, view: usize) {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, u32, usize) =
        unsafe { std::mem::transmute(ROOT_TABLE_B.original()) };
    root_table(
        &ROOT_TABLE_B,
        || orig(ctx, slot, view),
        ctx,
        slot,
        view,
        0x31CE0,
    );
}

// ---- the context address setters ----

extern "win64" fn addr_dac0_w(ctx: usize, ptr: usize, size: u32) {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, usize, u32) =
        unsafe { std::mem::transmute(ADDR_SET_DAC0.original()) };
    snap::shadow_snap(
        &ADDR_SET_DAC0.stats,
        &[(ctx + 0xDAC0, 8), (ctx + 0xDAE0, 8), (ctx + 0x1252C, 1)],
        || orig(ctx, ptr, size),
        |scratch, _| {
            put_u64(&mut scratch[0], 0, c2g(ptr) as u64);
            put_u64(&mut scratch[1], 0, u64::from(size));
            scratch[2][0] |= 0x10;
            Expect::Written
        },
        args!(ctx, ptr, size),
    );
}

extern "win64" fn addr_da40_w(ctx: usize, ptr: usize, size: u32) {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, usize, u32) =
        unsafe { std::mem::transmute(ADDR_SET_DA40.original()) };
    snap::shadow_snap(
        &ADDR_SET_DA40.stats,
        &[
            (ctx + 0x47A00, 8),
            (ctx + 0xDA40, 8),
            (ctx + 0xDA60, 8),
            (ctx + 0x24, 1),
        ],
        || orig(ctx, ptr, size),
        |scratch, _| {
            put_u64(&mut scratch[0], 0, 0);
            put_u64(&mut scratch[1], 0, c2g(ptr) as u64);
            put_u64(&mut scratch[2], 0, u64::from(size));
            scratch[3][0] |= 0x10;
            Expect::Written
        },
        args!(ctx, ptr, size),
    );
}

// ---- the ring bumps ----

/// Apply the title's fast-path cursor update to a live list, using the
/// currently published ring base. `None` means the caller must use the
/// original. `Some(0)` is the title's normal exhaustion result: the outer
/// allocator still owns the slow path, block references and fencing.
///
/// The original fast functions access these two list fields themselves.
/// The title's per-context serialization remains responsible for them.
fn apply_fast_bump(ctx: usize, base: usize, total: usize, size: u32, align: u32) -> Option<usize> {
    if ctx == 0 || base == 0 || total == 0 || total > i32::MAX as usize
        || size == 0 || size > i32::MAX as u32 || !align.is_power_of_two() || align > i32::MAX as u32 {
        return None;
    }
    let end = base.checked_add(total)?;
    let cursor_at = ctx.checked_add(0x90)?;
    let room_at = ctx.checked_add(0x98)?;
    let cursor = r64(cursor_at);
    let room = r32(room_at);
    if cursor < base || cursor > end || room as usize > cursor - base {
        return None;
    }
    let offset = cursor - base;
    let Some(next) = offset.checked_sub(size as usize) else {
        return Some(0);
    };
    let next = next & !(align as usize - 1);
    let used = offset - next;
    if used > room as usize {
        return Some(0);
    }
    let new_cursor = base + next;
    // SAFETY: the same two per-context fields the documented original
    // mutates, only after all bounds/alignment/pressure checks passed.
    unsafe {
        (cursor_at as *mut usize).write_unaligned(new_cursor);
        (room_at as *mut u32).write_unaligned(room - used as u32);
    }
    Some(new_cursor)
}

fn replacement_bump(index: usize, ctx: usize, size: u32, align: u32, orig: impl FnOnce() -> usize) -> usize {
    replacement_bump_with_bounds(&RING_REPLACEMENTS[index], ctx,
        r64(gp(RING_CPU_BASE)), r64(gp(RING_TOTAL)), size, align, orig)
}

fn replacement_bump_with_bounds(r: &RingReplacement, ctx: usize, base: usize, total: usize,
    size: u32, align: u32, orig: impl FnOnce() -> usize) -> usize {
    if let Some(result) = apply_fast_bump(ctx, base, total, size, align) {
        r.handled.fetch_add(1, Relaxed);
        result
    } else {
        r.fallback.fetch_add(1, Relaxed);
        orig()
    }
}

extern "win64" fn bump_replace(ctx: usize, size: u32, align: u32) -> usize {
    // SAFETY: the byte-checked trampoline has this original ABI.
    let orig: extern "win64" fn(usize, u32, u32) -> usize = unsafe { std::mem::transmute(RING_BUMP_DOWN.original()) };
    replacement_bump(1, ctx, size, align, || orig(ctx, size, align))
}

extern "win64" fn bump16_replace(ctx: usize, size: u32) -> usize {
    // SAFETY: the byte-checked trampoline has this original ABI.
    let orig: extern "win64" fn(usize, u32) -> usize = unsafe { std::mem::transmute(RING_BUMP_DOWN16.original()) };
    replacement_bump(2, ctx, size, 16, || orig(ctx, size))
}

fn bump(s: &Shadow, orig: impl FnOnce() -> usize, ctx: usize, size: u32, mask: u64) -> usize {
    snap::shadow_snap(
        &s.stats,
        &[(ctx + 0x90, 8), (ctx + 0x98, 4)],
        orig,
        |scratch, _| {
            let (cursor, room) = (get_u64(&scratch[0], 0), get_u32(&scratch[1], 0));
            match bump_down(cursor, room, r64(gp(RING_CPU_BASE)) as u64, size, mask) {
                Some((new, left)) => {
                    put_u64(&mut scratch[0], 0, new);
                    put_u32(&mut scratch[1], 0, left);
                    Expect::Ret(new as usize)
                }
                None => Expect::Ret(0),
            }
        },
        || format!("ctx {ctx:#x}, size {size:#x}, mask {mask:#x}"),
    )
}

extern "win64" fn bump_w(ctx: usize, size: u32, align: u32) -> usize {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, u32, u32) -> usize =
        unsafe { std::mem::transmute(RING_BUMP_DOWN.original()) };
    bump(
        &RING_BUMP_DOWN,
        || orig(ctx, size, align),
        ctx,
        size,
        !u64::from(align.wrapping_sub(1)),
    )
}

extern "win64" fn bump16_w(ctx: usize, size: u32) -> usize {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, u32) -> usize =
        unsafe { std::mem::transmute(RING_BUMP_DOWN16.original()) };
    bump(&RING_BUMP_DOWN16, || orig(ctx, size), ctx, size, !0xF)
}

// ---- the tracker's range helpers ----

fn range_tex(tex: usize) -> RangeTex {
    RangeTex {
        array: r16(tex + 0x3C),
        dim: r8(tex + 0x3E),
        format: r8(tex + 0x3F),
        levels: r8(tex + 0x42),
    }
}

fn six(b: &[u8]) -> [u8; 6] {
    b[..6].try_into().unwrap()
}

extern "win64" fn range_pack_w(inp: usize, out: usize, tex: usize) {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, usize, usize) =
        unsafe { std::mem::transmute(RANGE_PACK.original()) };
    snap::shadow_snap(
        &RANGE_PACK.stats,
        &[(inp, 6), (out, 6)],
        || orig(inp, out, tex),
        |scratch, _| {
            if inp.abs_diff(out) < 6 {
                return Expect::Skip;
            }
            let packed = range_pack(six(&scratch[0]), &range_tex(tex));
            scratch[1][..6].copy_from_slice(&packed);
            Expect::Written
        },
        args!(inp, out, tex),
    );
}

extern "win64" fn range_select_w(inp: usize, out: usize, tex: usize) {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize, usize, usize) =
        unsafe { std::mem::transmute(RANGE_SELECT.original()) };
    snap::shadow_snap(
        &RANGE_SELECT.stats,
        &[(inp, 6), (out, 6)],
        || orig(inp, out, tex),
        |scratch, _| {
            if inp.abs_diff(out) < 6 {
                return Expect::Skip;
            }
            let packed = range_select(six(&scratch[0]), r16(tex + 0x10), &range_tex(tex));
            scratch[1][..6].copy_from_slice(&packed);
            Expect::Written
        },
        args!(inp, out, tex),
    );
}

extern "win64" fn range_default_w(out: usize) {
    // SAFETY: as `usage_sync_w`.
    let orig: extern "win64" fn(usize) = unsafe { std::mem::transmute(RANGE_DEFAULT.original()) };
    snap::shadow_snap(
        &RANGE_DEFAULT.stats,
        &[(out, 6)],
        || orig(out),
        |scratch, _| {
            scratch[0][..6].copy_from_slice(&DEFAULT_RANGE);
            Expect::Written
        },
        args!(out),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_release_check24_actual_wrapper_preserves_original_reference_drop() {
        use std::sync::atomic::AtomicUsize;
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        static LAST: AtomicUsize = AtomicUsize::new(0);
        extern "win64" fn original(p: usize) -> u8 {
            CALLS.fetch_add(1, Relaxed);
            LAST.store(p, Relaxed);
            1
        }

        // Authored image globals only; the pointer argument is never dereferenced.
        let mut globals = [0xA5A5_A5A5_A5A5_A5A5usize; 5];
        let image = globals.as_ptr() as usize - RING_CPU_BASE;
        let stats = &RING_REPLACEMENTS[3];
        let old_base = shadow::BASE.swap(image, Relaxed);
        let old_tramp = RING_CONTAINS.tramp.swap(original as *const () as usize, Relaxed);
        let old_handled = stats.handled.swap(0, Relaxed);
        let old_fallback = stats.fallback.swap(0, Relaxed);
        CALLS.store(0, Relaxed);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (index, entry) = ring_replacement(&RING_CONTAINS).unwrap();
            assert_eq!(index, 3);
            let wrapper: extern "win64" fn(usize) -> u8 = unsafe { std::mem::transmute(entry) };
            let mut run = |ring: usize, size: usize, p: usize, expected: u8| {
                globals[0] = ring;
                globals[(RING_TOTAL - RING_CPU_BASE) / 8] = size;
                let before = globals;
                let calls = CALLS.load(Relaxed);
                assert_eq!(wrapper(p), expected);
                assert_eq!(globals, before, "wrapper must not write ring globals");
                assert_eq!(CALLS.load(Relaxed), calls + usize::from(expected));
                if expected == 1 { assert_eq!(LAST.load(Relaxed), p); }
            };
            let ring = 0x1_0000usize;
            let size = 0x100usize;
            for p in [0, ring - 1, ring + size, usize::MAX] {
                run(ring, size, p, 0);
            }
            for p in [ring, ring + 1, ring + size - 1] {
                run(ring, size, p, 1);
            }
            run(0, size, usize::MAX, 1);
            run(ring, 0, 0, 1);
            run(usize::MAX - 4, 8, 0, 1);
            run(usize::MAX - 4, 4, usize::MAX, 0);
            shadow::BASE.store(0, Relaxed);
            assert_eq!(wrapper(42), 1);
            assert_eq!(LAST.load(Relaxed), 42);
            assert_eq!(stats.handled.load(Relaxed), 5);
            assert_eq!(stats.fallback.load(Relaxed), 7);
            assert_eq!(CALLS.load(Relaxed), 7);
        }));
        shadow::BASE.store(old_base, Relaxed);
        RING_CONTAINS.tramp.store(old_tramp, Relaxed);
        stats.handled.store(old_handled, Relaxed);
        stats.fallback.store(old_fallback, Relaxed);
        if let Err(e) = result { std::panic::resume_unwind(e); }
    }

    #[test]
    fn the_usage_maps() {
        // out of range: 1 (sync) and 0 (access); the ends of the range
        assert_eq!(
            (usage_sync(0, false, false), usage_sync(34, true, true)),
            (1, 1)
        );
        assert_eq!((usage_access(0, false), usage_access(34, true)), (0, 0));
        assert_ne!(usage_sync(1, false, false), 1, "usage 1 is in range");
        // sync: usage 2 depends on dl (0x80 or 0x88), usages 20 and 21 on r8d
        assert_eq!(
            (usage_sync(2, false, true), usage_sync(2, true, false)),
            (0x80, 0x88)
        );
        assert_eq!(
            (usage_sync(20, false, false), usage_sync(20, false, true)),
            (0x1000, 0x20)
        );
        assert_eq!(
            (usage_sync(21, false, false), usage_sync(21, true, true)),
            (0x20, 0x1000)
        );
        // access: usages 17, 18, 20 and 21 depend on edx
        assert_eq!(
            (usage_access(17, false), usage_access(17, true)),
            (0x40, 0x20)
        );
        assert_eq!(
            (usage_access(21, false), usage_access(21, true)),
            (0x20, 0xC0)
        );
        assert_eq!(usage_access(22, false), 0x8000_0000);
        // a usage that does not depend on the flags has the same value in all four columns
        for (name, table) in [("sync", &SYNC), ("access", &ACCESS)] {
            let varying: Vec<usize> = (0..33)
                .filter(|&i| table[i].iter().any(|&v| v != table[i][0]))
                .map(|i| i + 1)
                .collect();
            let expected: &[usize] = if name == "sync" {
                &[2, 20, 21]
            } else {
                &[17, 18, 20, 21]
            };
            assert_eq!(varying, expected, "{name}");
        }
    }

    #[test]
    fn the_remaps_are_inverses_inside_the_range() {
        // cpu base 0x1000, gpu base 0x9000, size 0x100
        assert_eq!(remap(0x1010, 0x1000, 0x100, 0x9000), 0x9010);
        assert_eq!(gpu_to_cpu(0x9010, 0x1000, 0x100, 0x9000), 0x1010);
        assert_eq!(
            gpu_to_cpu(0x8FFF, 0x1000, 0x100, 0x9000),
            0x8FFF,
            "below the range"
        );
        assert_eq!(
            gpu_to_cpu(0x9100, 0x1000, 0x100, 0x9000),
            0x9100,
            "the end is outside"
        );
        assert_eq!(gpu_to_cpu(0x90FF, 0x1000, 0x100, 0x9000), 0x10FF);
    }

    #[test]
    fn the_ring_bump_goes_down_and_aligns() {
        let base = 0x1_0000u64;
        // cursor at base + 0x1000, 0x100 bytes of room used for a 0x30-byte request aligned to 16
        let (new, left) = bump_down(base + 0x1000, 0x500, base, 0x30, !0xF).unwrap();
        assert_eq!(new, base + 0x1000 - 0x30);
        assert_eq!(left, 0x500 - 0x30);
        // alignment rounds the cursor further down: 0x25 bytes from 0x1000 -> 0xFD8 aligned to 16 = 0xFD0
        let (new, left) = bump_down(base + 0x1000, 0x500, base, 0x25, !0xF).unwrap();
        assert_eq!((new - base, left), (0xFD0, 0x500 - 0x30));
        // an alignment of 64 (the mask is `!(align - 1)`)
        let (new, _) = bump_down(base + 0x1000, 0x500, base, 0x25, !0x3F).unwrap();
        assert_eq!(new - base, 0xFC0);
        // not enough room: nothing changes
        assert_eq!(bump_down(base + 0x1000, 0x20, base, 0x30, !0xF), None);
        assert_eq!(
            bump_down(base + 0x1000, 0x30, base, 0x30, !0xF).map(|x| x.1),
            Some(0)
        );
    }

    #[test]
    fn title_ring_cursor_replacement_handles_rebased_addresses_and_pressure() {
        // A fabricated list object, with the original ABI fields surrounded
        // by sentinels. Neither the title nor a graphics device is needed.
        let base = 0x2_0001_0000usize;
        let mut list = [0xA5u8; 0xA0];
        list[0x90..0x98].copy_from_slice(&(base + 0x1035).to_le_bytes());
        list[0x98..0x9C].copy_from_slice(&0x135u32.to_le_bytes());
        let before = list;
        let ctx = list.as_mut_ptr() as usize;
        assert_eq!(apply_fast_bump(ctx, base, 0x4000, 0x23, 64), Some(base + 0x1000));
        assert_eq!(r64(ctx + 0x90), base + 0x1000);
        assert_eq!(r32(ctx + 0x98), 0x100);
        assert_eq!(&list[..0x90], &before[..0x90]);
        assert_eq!(&list[0x9C..], &before[0x9C..]);

        let before = list;
        // The slow allocator observes zero and retains responsibility for
        // handing out the next block, references and fence-based recycling.
        assert_eq!(apply_fast_bump(ctx, base, 0x4000, 0x101, 16), Some(0));
        assert_eq!(list, before);
        assert_eq!(apply_fast_bump(ctx, base, 0x4000, 0x100, 16), Some(base + 0xF00));
        assert_eq!(r32(ctx + 0x98), 0);
        let before = list;
        assert_eq!(apply_fast_bump(ctx, base, 0x4000, 1, 16), Some(0));
        assert_eq!(list, before);
    }

    #[test]
    fn title_ring_cursor_replacement_declines_unknown_state_without_writes() {
        let base = 0x2_0001_0000usize;
        let mut list = [0xA5u8; 0xA0];
        list[0x90..0x98].copy_from_slice(&(base + 0x100).to_le_bytes());
        list[0x98..0x9C].copy_from_slice(&0x200u32.to_le_bytes());
        let ctx = list.as_mut_ptr() as usize;
        let before = list;
        assert_eq!(apply_fast_bump(ctx, base, 0x4000, 16, 16), None);
        assert_eq!(list, before, "room cannot extend before the ring");
        list[0x98..0x9C].copy_from_slice(&0x100u32.to_le_bytes());
        let before = list;
        for (ring, total, size, align) in [
            (base, 0, 16, 16),
            (base, 0x80, 16, 16),
            (0, 0x4000, 16, 16),
            (usize::MAX - 16, 0x4000, 16, 16),
            (base, 0x4000, 0, 16),
            (base, 0x4000, 16, 0),
            (base, 0x4000, 16, 3),
            (base, 0x4000, u32::MAX, 16),
            (base, 0x4000, 16, 0x8000_0000),
        ] {
            assert_eq!(apply_fast_bump(ctx, ring, total, size, align), None);
            assert_eq!(list, before);
        }
    }

    #[test]
    fn title_ring_cursor_replacement_calls_original_only_for_unknown_inputs() {
        let stats = RingReplacement::new();
        let base = 0x3_0010_0000usize;
        let mut list = [0u8; 0xA0];
        list[0x90..0x98].copy_from_slice(&(base + 0x100).to_le_bytes());
        list[0x98..0x9C].copy_from_slice(&0x20u32.to_le_bytes());
        let ctx = list.as_mut_ptr() as usize;
        assert_eq!(replacement_bump_with_bounds(&stats, ctx, base, 0x4000, 16, 16,
            || panic!("the original must not run on the supported path")), base + 0xF0);
        assert_eq!(replacement_bump_with_bounds(&stats, ctx, base, 0x4000, 32, 16,
            || panic!("the outer allocator handles exhaustion")), 0);
        let before = list;
        assert_eq!(replacement_bump_with_bounds(&stats, ctx, base, 0x4000, 16, 3, || 0x1234), 0x1234);
        assert_eq!(list, before);
        assert_eq!(stats.handled.load(Relaxed), 2);
        assert_eq!(stats.fallback.load(Relaxed), 1);
        assert_eq!(ring_offset(base + 0x1234, base), 0x1234);
        assert_eq!(ring_offset(base - 1, base), usize::MAX);
    }

    #[test]
    fn title_ring_cursor_replacement_matches_documented_model_across_rebases() {
        let mut list = [0u8; 0xA0];
        let ctx = list.as_mut_ptr() as usize;
        for base in [0x3431_0000usize, 0x4_FFFF_0000, 0x100_0000_0000] {
            for offset in [0x100usize, 0x1000, 0x10035, 0x40000] {
                let cursor = base + offset;
                for room in [0, 1, 0x40, 0x100] {
                    for size in [1, 15, 16, 17, 0x100, 0x101] {
                        for align in [1u32, 16, 64, 256] {
                            list[0x90..0x98].copy_from_slice(&cursor.to_le_bytes());
                            list[0x98..0x9C].copy_from_slice(&(room as u32).to_le_bytes());
                            let before = list;
                            let expected = bump_down(cursor as u64, room, base as u64, size, !u64::from(align - 1));
                            let got = apply_fast_bump(ctx, base, 0x40000, size, align);
                            match expected {
                                Some((new, left)) => {
                                    assert_eq!(got, Some(new as usize));
                                    assert_eq!(r64(ctx + 0x90), new as usize);
                                    assert_eq!(r32(ctx + 0x98), left);
                                }
                                None => {
                                    assert_eq!(got, Some(0));
                                    assert_eq!(list, before);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_range_pack() {
        let t = RangeTex {
            array: 6,
            dim: 1,
            format: 0x1C,
            levels: 10,
        };
        // a small range passes through
        assert_eq!(
            range_pack([1, 2, 3, 4, 0xFF, 0x7F], &t),
            [1, 2, 3, 4, 0xFF, 0x7F]
        );
        assert_eq!(
            range_pack([1, 2, 3, 4, 0xFF, 0xEF], &t),
            [1, 2, 3, 4, 0xFF, 0xEF],
            "0xEFFF is still a plain range"
        );
        // the whole-texture marker: flag 0x10 for an ordinary format, (6 << 5 | 10) ^ 0x10 in word 1, 10 levels and 6
        // slices in word 2
        let p = range_pack([0, 0, 0, 0, 0, 0xF0], &t);
        let (w0, w1, w2) = (
            u16::from_le_bytes([p[0], p[1]]),
            u16::from_le_bytes([p[2], p[3]]),
            u16::from_le_bytes([p[4], p[5]]),
        );
        assert_eq!(
            (w0, w1, w2),
            (0, ((6 << 5 | 10) | 0x10) ^ 0x10, 6 | 10 << 12)
        );
        // depth formats 0x14 and 0x76 have no flag, 0x28 and 0x37 have it, a volume has one slice
        let flag = |fmt: u8, dim: u8| {
            let p = range_pack(
                [0, 0, 0, 0, 0, 0xF0],
                &RangeTex {
                    format: fmt,
                    dim,
                    ..t
                },
            );
            u16::from_le_bytes([p[2], p[3]]) ^ 0x10 // undo the final xor: the flag and the rest
        };
        assert_eq!(flag(0x14, 1) & 0x10, 0);
        assert_eq!(flag(0x76, 1) & 0x10, 0);
        assert_eq!(flag(0x28, 1) & 0x10, 0x10);
        assert_eq!(flag(0x37, 1) & 0x10, 0x10);
        assert_eq!(flag(0x00, 1) & 0x10, 0x10);
        assert_eq!(
            flag(0x38, 1) & 0x10,
            0x10,
            "beyond the mask range the plain flag applies"
        );
        assert_eq!(
            u16::from_le_bytes(range_pack([0; 6], &t)[4..6].try_into().unwrap()),
            0,
            "a zero word is small"
        );
        let v = range_pack([0, 0, 0, 0, 0, 0xF0], &RangeTex { dim: 3, ..t });
        assert_eq!(u16::from_le_bytes([v[4], v[5]]) & 0xFFF, 1);
        assert_eq!(DEFAULT_RANGE, [0, 0, 0x21, 0, 1, 0x10]);
    }

    #[test]
    fn small_arithmetic() {
        // stats slot: v = 3 -> (3 * 2 * 9) << 2 = 216, + table + index * 4
        assert_eq!(stats_slot(5, 3, 0x1000), 0x1000 + 216 + 20);
        // record size: 1 subresource -> (10 + 7) >> 3 + 0x10 = 18; 16 -> (160 + 7) >> 3 + 16 = 36
        assert_eq!(
            (record_size(1), record_size(16), record_size(0)),
            (18, 36, 16)
        );
        // table slot: index is bits 16-25; dimension is bits 12-13, or 4 when bit 15 is set
        assert_eq!(table_slot(0x0003_0000), (3, 0));
        assert_eq!(table_slot(0x03FF_2000), (0x3FF, 2));
        assert_eq!(table_slot(0x0001_B000), (1, 4));
        assert_eq!(table_slot(0xFFFF_7FFF), (0x3FF, 3));
    }

    #[test]
    fn every_site_plans_with_relocation() {
        use super::super::tramp::{moved_bytes, plan};
        let mut names = Vec::new();
        for (s, wrapper) in all() {
            let moved = moved_bytes(&s.site).unwrap_or_else(|e| panic!("{e}"));
            assert!(moved.len() >= s.site.jump.len(), "{}", s.name);
            // as if the image held the expected bytes, with a stub in reach of the image
            let p = plan(
                &s.site,
                s.site.site.expected,
                0x1_4000_0000 + s.site.site.rva,
                0x1_4F00_0000,
                0x1_4F00_0100,
                wrapper,
            )
            .unwrap_or_else(|e| panic!("{e}"));
            assert!(p.stub.len() <= 64, "{}: the stub fits its slot", s.name);
            assert!(p.island.is_some(), "{}: a near jump", s.name);
            assert!(s.site.site.expected.len() >= 12, "{}", s.name);
            names.push(s.name);
        }
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 27, "every function has its own switch");
    }
}
