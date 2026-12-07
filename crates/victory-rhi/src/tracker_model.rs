//! Layer 2: the title's texture state tracker, as a model that works on the title's own data layout
//! (`docs/rhi-replacement-plan.md`, "Layer 2: texture state tracker"; rhi-map 8.3, 11.4, 12.3).
//!
//! The model is written against a [`Host`]: byte-exact reads and writes of the title's memory, and the few effects
//! the title keeps (a full barrier array is flushed by the title's own code, the pool's slow path, a virtual
//! emit of an unknown context class). Three hosts exist: the live one (the title's memory itself, in
//! `layer_tracker.rs`), the scratch one of the check mode (a bounded copy of the regions a call may write, the
//! rest read live), and a fake one for tests (`HashMap`).
//!
//! Every function here is a port of one function of the title, named after it; the doc comment says which.
//! The data stays as the title has it (records `[0xA943AC0][id - 1]`, per-context columns, chain nodes of the
//! context pool, barrier arrays on the list object), so the title's own resolver at list close works on it
//! unchanged.

use super::batch2::{self, DEFAULT_RANGE, RangeTex};

// ---- the title's globals (offsets in the image) ----

/// The table of per-texture records: a pointer to `count` pointers; a texture's id is the word at `+0x12`.
pub const RECORD_TABLE: usize = 0xA94_3AC0;
/// `usage id -> state` (identity for ids 0..=0x22).
pub const USAGE_STATE: usize = 0x61E_0760;
/// The two thunk addresses the context's vtable slot `+0x10` is compared with: graphics list, compute list.
pub const EMIT_GFX_THUNK: usize = 0x5EB_2130;
pub const EMIT_COMPUTE_THUNK: usize = 0x5EB_2170;

// ---- the context (`ctx`) ----

pub const CTX_FLAGS: usize = 0x24; // byte; bit 1 (value 2): barriers pending
pub const CTX_NO_CHAIN_B: usize = 0xD; // byte: non-zero = chain B is not recorded
pub const CTX_INDEX: usize = 0x12190; // dword: the context's column
pub const CTX_EPOCH: usize = 0x12194; // dword
pub const CTX_POOL: usize = 0x121B0; // the node pool: base +0, size dword +8, cursor dword +0x10, +0x20 qword
pub const CTX_ENABLE: usize = 0x1220C; // byte: the tracker is on when 1
pub const CTX_MODE: usize = 0x12295; // byte 0..2
pub const CTX_SLOT: usize = 0x12300; // dword: the list slot 0..4 (first bytes of the compute list object)
pub const CTX_TAIL_A: usize = 0x12760;
pub const CTX_TAIL_B: usize = 0x12768;
/// The graphics list object is `ctx + 0x12780`, the compute list object `ctx + 0x12300`.
pub const LIST_GFX: usize = 0x12780;
pub const LIST_COMPUTE: usize = 0x12300;

// ---- the barrier arrays on a list object ----

pub const L_GROUPS: usize = 0xA0; // 16-byte groups {type, count, pointer}
pub const L_TEX_BARRIERS: usize = 0x1160; // 64-byte texture barriers, index 1-based
pub const L_BUF_BARRIERS: usize = 0x11178; // 40-byte buffer barriers, index 1-based
pub const L_GROUP_COUNT: usize = 0x1B1A0;
pub const L_TEX_COUNT: usize = 0x1B1A8;
pub const L_BUF_COUNT: usize = 0x1B1AC;
pub const MAX_GROUPS: u32 = 0x100;
pub const MAX_BARRIERS: u32 = 0x400;

/// What differs between the graphics and the compute list object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flavor {
    /// `list - ctx`.
    pub list_off: usize,
    /// The list's pressure word pointer is at `list - pressure_off`.
    pub pressure_off: usize,
}

pub const GFX: Flavor = Flavor {
    list_off: LIST_GFX,
    pressure_off: 0x5E8,
};
pub const COMPUTE: Flavor = Flavor {
    list_off: LIST_COMPUTE,
    pressure_off: 0x168,
};

/// The three halves of a range: `{first slice << 5 | first mip, slices << 5 | mips (| 0x10 both planes), levels << 12 |
/// slices}`. In memory a dword (`w0`, `w1`) and a word (`w2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub w0: u16,
    pub w1: u16,
    pub w2: u16,
}

/// `{0xFFFFFFFF, 0xFFFF}`: the whole texture.
pub const FULL: Range = Range {
    w0: 0xFFFF,
    w1: 0xFFFF,
    w2: 0xFFFF,
};

impl Range {
    pub fn to_bytes(self) -> [u8; 6] {
        let mut b = [0u8; 6];
        b[0..2].copy_from_slice(&self.w0.to_le_bytes());
        b[2..4].copy_from_slice(&self.w1.to_le_bytes());
        b[4..6].copy_from_slice(&self.w2.to_le_bytes());
        b
    }
    pub fn from_bytes(b: [u8; 6]) -> Range {
        Range {
            w0: u16::from_le_bytes([b[0], b[1]]),
            w1: u16::from_le_bytes([b[2], b[3]]),
            w2: u16::from_le_bytes([b[4], b[5]]),
        }
    }

    /// Narrow to one mip and slice, retaining the original plane selection.
    /// The plane bits participate in the usage compatibility test even when
    /// only one mip/slice is being tracked.
    fn one(self, slice: u32, mip: u32) -> Range {
        Range {
            w0: (((slice << 5) | (mip & 0xF)) as u16) | (self.w0 & 0x10),
            w1: 0x21 | (self.w1 & 0x10),
            w2: self.w2 & 0xF000,
        }
    }
}

/// A range as the loops of the title walk it (`w1 < 0x20` means no slice: nothing to do).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub first_mip: u32,
    pub mips: u32,
    pub first_slice: u32,
    pub slices: u32,
    pub levels: u32,
}

impl Rect {
    /// None when the range holds no slice, or no mip (the title's loops would not end).
    pub fn of(r: Range) -> Option<Rect> {
        if r.w1 < 0x20 {
            return None;
        }
        let mips = u32::from(r.w1 & 0xF);
        if mips == 0 {
            return None;
        }
        Some(Rect {
            first_mip: u32::from(r.w0 & 0xF),
            mips,
            first_slice: u32::from(r.w0 >> 5),
            slices: u32::from(r.w1 >> 5),
            levels: u32::from(r.w2 >> 12),
        })
    }

    /// Calls `f(slice, mip, index)` for every subresource of the range in the title's order (`index = slice * levels +
    /// mip`, 32-bit).
    pub fn each(&self, mut f: impl FnMut(u32, u32, u32)) {
        for s in self.first_slice..self.first_slice + self.slices {
            for m in self.first_mip..self.first_mip + self.mips {
                f(s, m, s.wrapping_mul(self.levels).wrapping_add(m));
            }
        }
    }
}

/// The title's memory, and what the model leaves to the title.
pub trait Host {
    fn r8(&self, a: usize) -> u8;
    fn r16(&self, a: usize) -> u16;
    fn r32(&self, a: usize) -> u32;
    fn r64(&self, a: usize) -> u64;
    fn w8(&mut self, a: usize, v: u8);
    fn w16(&mut self, a: usize, v: u16);
    fn w32(&mut self, a: usize, v: u32);
    fn w64(&mut self, a: usize, v: u64);
    /// The address of the title's global at image offset `off`.
    fn g(&self, off: usize) -> usize;
    /// This call has an effect the host cannot follow (the check mode does not judge it).
    fn skip(&mut self);
    /// A barrier array of the list object `list` of context `ctx` is full: the title flushes the groups (`0x4E34020`
    /// / `0x4DA61A0`) and, unless the list's pressure word says otherwise, waits for the ring's handshake. Afterwards
    /// the counters at `list + 0x1B1A0` are zero.
    fn barrier_overflow(&mut self, fl: Flavor, ctx: usize, list: usize);
    /// The pool's slow path (`0xA370(pool, size)`): the address of the new block; the pool's cursor is updated by it.
    fn pool_grow(&mut self, pool: usize, size: u64) -> usize;
    /// A context of a class the model does not know: the title's virtual method `f` is called with
    /// `(ctx, tex, old state, new state, &range)`.
    fn call_virtual_emit(
        &mut self,
        f: usize,
        ctx: usize,
        tex: usize,
        old: u32,
        new: u32,
        range: Range,
    );
    /// The compute lists' alias member transition `0x5464120(ctx, flag, member, &range, usage)`.
    /// The caller supplies the exact arguments; the live host keeps the title's function for this callback.
    fn call_alias_member_compute(
        &mut self,
        ctx: usize,
        flag: u32,
        member: usize,
        range: Range,
        usage: u32,
    );
}

// ---- small helpers ----

fn rec_of<H: Host>(h: &H, tex: usize) -> usize {
    let id = usize::from(h.r16(tex + 0x12));
    let table = h.r64(h.g(RECORD_TABLE)) as usize;
    h.r64(table.wrapping_add(id * 8).wrapping_sub(8)) as usize
}

fn range_tex<H: Host>(h: &H, tex: usize) -> RangeTex {
    RangeTex {
        array: h.r16(tex + 0x3C),
        dim: h.r8(tex + 0x3E),
        format: h.r8(tex + 0x3F),
        levels: h.r8(tex + 0x42),
    }
}

/// `0x4DBE210`: the range as the texture sees it.
fn range_pack<H: Host>(h: &H, tex: usize, r: Range) -> Range {
    Range::from_bytes(batch2::range_pack(r.to_bytes(), &range_tex(h, tex)))
}

/// `0x4DBE170`: `range_pack` for textures with the `0x980` format class, else the default range.
fn range_select<H: Host>(h: &H, tex: usize, r: Range) -> Range {
    Range::from_bytes(batch2::range_select(
        r.to_bytes(),
        h.r16(tex + 0x10),
        &range_tex(h, tex),
    ))
}

/// `0x4DBE400`: the range of a chain node: the default one for a single subresource, else `range_select`.
fn range_for_node<H: Host>(h: &H, tex: usize, r: Range) -> Range {
    let rec = rec_of(h, tex);
    if h.r16(rec + 0x80) == 1 {
        Range::from_bytes(DEFAULT_RANGE)
    } else {
        range_select(h, tex, r)
    }
}

/// The address of subresource `index` of the context column that starts at `base` (`idx * nsub`).
fn entry<H: Host>(_h: &H, rec: usize, base: u32, index: u32) -> usize {
    rec + 0x84 + (base.wrapping_add(index) as usize) * 8
}

/// `0x4DBE1A0`: the usage with ids 3 and 4 mapped to 1 (mode 0: 2), 12 to 8, 13 to 9; the flags above bit 5 stay.
pub fn normalise(mode: u8, usage: u32) -> u32 {
    let id = usage & 0x3F;
    let new = if id <= 0xD && (0x3018u32 >> id) & 1 == 1 {
        match id {
            3 | 4 => {
                if mode != 0 {
                    1
                } else {
                    2
                }
            }
            12 => 8,
            _ => 9,
        }
    } else {
        id
    };
    (usage & !0x3F) | new
}

/// The state word of the normalised usage: the table's state plus the write flags (the inline code of `0x4DBCE00` and
/// `0x4DBDA30`): bit 6 set: `0x20000000` when bit 8 is set; else bit 8 set: `0x10000000`; else `0x30000000` when bit 7
/// is set.
pub fn state_word(usage: u32, table: u32) -> u32 {
    if usage & 0x40 != 0 {
        if usage & 0x100 != 0 {
            table | 0x2000_0000
        } else {
            table
        }
    } else if usage & 0x100 != 0 {
        table | 0x1000_0000
    } else if usage & 0x80 != 0 {
        table | 0x3000_0000
    } else {
        table
    }
}

/// `0x4DBFFB0`: the layout of a usage (`plane` is the `edx` of the call, 0 or 1; out of range ids give 0).
pub fn layout(usage: u16, plane: u32) -> u32 {
    match usage {
        1 | 2 => 6,
        5 => 3,
        14 | 29 => 2,
        15 | 30 => 4,
        16 => 5,
        17 => 4 + u32::from(plane < 1),
        18 => 5 - u32::from(plane < 1),
        19 => 0x13,
        20 => {
            if plane == 0 {
                0x13
            } else {
                4
            }
        }
        21 => {
            if plane == 0 {
                4
            } else {
                0x13
            }
        }
        22 => 0x1F,
        23 => 0xB,
        24 => 7,
        25 => 8,
        28 => 0xFFFF_FFFF,
        32 => 9,
        33 => 0xA,
        _ => 0,
    }
}

/// `0x4DBE690 (mode, old state, usage word, plane mask)`: does the move from the state `old` to the usage need a
/// barrier? The constants are the title's function-local statics (1, 2, 8, 9, 0xA, 0xB, 0x13, 0x14, 0x15, 0x1F, 5).
pub fn need_barrier(
    mode: u8,
    old: u32,
    usage: u32,
    plane_mask: u32,
    table: impl Fn(u32) -> u32,
) -> bool {
    let kind = (old >> 28) & 3;
    let a = usage & 0x40 == 0;
    let b = old & 0x1000_0000 == 0;
    let r10 = b || a;
    let c = usage & 0x100 == 0;
    let d = kind.wrapping_sub(1) < 2;
    let e = usage & 0x80 == 0;
    let f = kind == 3;
    if d || c {
        if !(e || f) {
            return need_second(r10, usage, kind, mode, old, plane_mask, &table);
        }
        if !r10 {
            return true;
        }
        return need_dispatch(mode, old, usage, plane_mask, &table);
    }
    need_second(r10, usage, kind, mode, old, plane_mask, &table)
}

/// The path `4dbe97b` of `0x4DBE690`.
fn need_second(
    r10: bool,
    usage: u32,
    kind: u32,
    mode: u8,
    old: u32,
    pm: u32,
    table: &impl Fn(u32) -> u32,
) -> bool {
    if !r10 {
        return true;
    }
    let not_one_two = kind.wrapping_sub(3) < 0xFFFF_FFFE;
    if (usage >> 8) & 1 != 0 && not_one_two {
        return true;
    }
    if usage & 0x80 != 0 && kind != 3 {
        return true;
    }
    need_dispatch(mode, old, usage, pm, table)
}

/// The usage-id dispatch of `0x4DBE690`, the old state with the write flags cleared.
fn need_dispatch(mode: u8, old: u32, usage: u32, pm: u32, table: &impl Fn(u32) -> u32) -> bool {
    let old = old & 0xCFFF_FFFF;
    let id = usage & 0x3F;
    let in_one_two = mode.wrapping_sub(1) <= 1;
    match id {
        3 => {
            if in_one_two {
                if matches!(old, 1 | 0xA | 0xB | 0x13) || (pm == 1 && old == 0x14) {
                    return false;
                }
                ((old ^ 0x15) | (pm ^ 2)) != 0
            } else {
                if matches!(old, 1 | 2 | 0xA) {
                    return false;
                }
                old != 0xB
            }
        }
        4 => {
            if in_one_two {
                if matches!(old, 1 | 2 | 0xA | 0xB | 0x13) || (pm == 1 && old == 0x14) {
                    return false;
                }
                ((old ^ 0x15) | (pm ^ 2)) != 0
            } else {
                if matches!(old, 1 | 2 | 0xA) {
                    return false;
                }
                old != 0xB
            }
        }
        12 => old != 8 && old != 0xA,
        13 => old != 9 && old != 0xB,
        31 => old != 0x1F && old != 5,
        _ => old != table(id),
    }
}

fn table_of<H: Host>(h: &H) -> impl Fn(u32) -> u32 + '_ {
    move |id| h.r32(h.g(USAGE_STATE) + (id as usize) * 4)
}

// ---- the node pool ----

/// What a pool allocation of `0x4DBD700` / `0x4DBE4B0` does: the block's address and the new cursor, or the slow
/// path (a new pool chunk, by the title).
fn pool_alloc<H: Host>(h: &mut H, ctx: usize, size: u64) -> usize {
    let pool = ctx + CTX_POOL;
    let base = h.r64(pool);
    let cursor = u64::from(h.r32(pool + 0x10));
    let limit = h.r32(pool + 0x20);
    let addr = (cursor.wrapping_add(base).wrapping_add(7)) & !7u64;
    let end = addr.wrapping_add(size).wrapping_add(4);
    let end_off = (end as u32).wrapping_sub(base as u32);
    let pool_end = base.wrapping_add(u64::from(h.r32(pool + 8)));
    let fast = if limit > end_off {
        true
    } else if (cursor as u32) < limit {
        false
    } else {
        end <= pool_end
    };
    if fast {
        let new = (addr as u32)
            .wrapping_add(size as u32)
            .wrapping_sub(base as u32);
        h.w32(ctx + CTX_POOL + 0x10, new);
        addr as usize
    } else {
        let node = h.pool_grow(pool, size + 4);
        let c = h.r32(pool + 0x10).wrapping_sub(4);
        h.w32(pool + 0x10, c);
        node
    }
}

/// Is the pool allocation of `size` bytes the fast one (no new chunk)? The check mode asks before it calls the original.
pub fn pool_is_fast(
    base: u64,
    cursor: u32,
    limit: u32,
    pool_size: u32,
    size: u64,
) -> Option<(u64, u32)> {
    let addr = (u64::from(cursor).wrapping_add(base).wrapping_add(7)) & !7u64;
    let end = addr.wrapping_add(size).wrapping_add(4);
    let end_off = (end as u32).wrapping_sub(base as u32);
    let pool_end = base.wrapping_add(u64::from(pool_size));
    let fast = if limit > end_off {
        true
    } else if cursor < limit {
        false
    } else {
        end <= pool_end
    };
    fast.then(|| {
        (
            addr,
            (addr as u32)
                .wrapping_add(size as u32)
                .wrapping_sub(base as u32),
        )
    })
}

fn zero<H: Host>(h: &mut H, at: usize, n: usize) {
    let mut i = 0;
    while i + 8 <= n {
        h.w64(at + i, 0);
        i += 8;
    }
    while i < n {
        h.w8(at + i, 0);
        i += 1;
    }
}

// ---- chain A: the first usage each subresource needs ----

/// The size of a chain A node (`0x4DBD8F0`).
pub fn node_size_a(nsub: u16) -> u64 {
    batch2::record_size(nsub)
}

/// The size of a chain B node (`0x4DBE660`): `((nsub * 9 + 7) >> 3) + 0x10`.
pub fn node_size_b(nsub: u16) -> u64 {
    let n = u32::from(nsub);
    u64::from((n.wrapping_mul(9).wrapping_add(7)) >> 3) + 0x10
}

/// `0x4DBD700 (ctx, flag, tex, range, usage)`: the first use of the texture in this list slot: the pending node of the
/// record (made from the context's pool and chained on the tail `[ctx + 0x12760]` when there is none for this epoch),
/// then its bits for the range are set (`0x4DBD920`). Returns the node.
pub fn first_use<H: Host>(
    h: &mut H,
    ctx: usize,
    flag: u8,
    tex: usize,
    range: Range,
    usage: u16,
) -> usize {
    let rec = rec_of(h, tex);
    let idx = h.r32(ctx + CTX_INDEX) as usize;
    let slot = h.r32(ctx + CTX_SLOT) as usize;
    let epoch = h.r32(ctx + CTX_EPOCH);
    let rec_epoch = h.r32(rec + 0x50 + idx * 4);
    let mut node = h.r64(rec + slot * 8) as usize;
    if node == 0 || rec_epoch != epoch {
        let nsub = h.r16(rec + 0x80);
        let size = node_size_a(nsub);
        node = pool_alloc(h, ctx, size);
        // 0x4DBD870: {next 0, texture, bits zero}
        h.w64(node, 0);
        h.w64(node + 8, tex as u64);
        zero(h, node + 0x10, (size - 0x10) as usize);
        h.w64(rec + slot * 8, node as u64);
        if rec_epoch != epoch {
            h.w64(rec + slot * 8 + 0x28, 0);
            h.w32(rec + idx * 4 + 0x50, epoch);
        }
        h.w64(node, 0);
        let tail = h.r64(ctx + CTX_TAIL_A) as usize;
        h.w64(tail, node as u64);
        h.w64(ctx + CTX_TAIL_A, node as u64);
    }
    fill_a(h, node, flag, range, usage);
    node
}

/// `0x4DBD9E0 (node, index, usage, flag)`: the 10 bits of subresource `index`: `flag << 9 | usage`, read-modify-write
/// of the qword at `node + ((index * 10 + 0x89) >> 3) - 7` at shift `(index * 10 - 8 * that offset) & 63`.
fn set_bits_a<H: Host>(h: &mut H, node: usize, index: u32, usage: u16, flag: u8) {
    let b = index.wrapping_add(index).wrapping_mul(5);
    let rdx = (u64::from(b) + 0x89) >> 3;
    let at = node.wrapping_add(rdx as usize).wrapping_sub(7);
    let shift = b.wrapping_sub(((rdx - 7) as u32) << 3) & 63;
    let val = (u64::from(flag) << 9) | u64::from(usage);
    let old = h.r64(at);
    h.w64(at, (old & !(0x3FFu64 << shift)) | (val << shift));
}

/// `0x4DBD920 (node, flag, range, usage)`.
fn fill_a<H: Host>(h: &mut H, node: usize, flag: u8, range: Range, usage: u16) {
    let tex = h.r64(node + 8) as usize;
    let out = range_for_node(h, tex, range);
    let Some(rc) = Rect::of(out) else { return };
    rc.each(|_, _, idx| set_bits_a(h, node, idx, usage, flag));
}

// ---- chain B: the last state each subresource was left in ----

/// `0x4DBE4B0 (ctx, tex)`: the chain B node of the record for this list slot (made like the chain A node).
pub fn b_node<H: Host>(h: &mut H, ctx: usize, tex: usize) -> usize {
    let rec = rec_of(h, tex);
    let idx = h.r32(ctx + CTX_INDEX) as usize;
    let slot = h.r32(ctx + CTX_SLOT) as usize;
    let epoch = h.r32(ctx + CTX_EPOCH);
    let rec_epoch = h.r32(rec + 0x50 + idx * 4);
    let mut node = h.r64(rec + slot * 8 + 0x28) as usize;
    if node == 0 || rec_epoch != epoch {
        let nsub = h.r16(rec + 0x80);
        let size = node_size_b(nsub);
        node = pool_alloc(h, ctx, size);
        init_b(h, tex, rec, idx, slot, epoch, rec_epoch, node, size);
        let tail = h.r64(ctx + CTX_TAIL_B) as usize;
        link_b(h, ctx, node, tail);
    }
    node
}

/// Shared initialization of an already reserved B node.
#[allow(clippy::too_many_arguments)]
pub(super) fn init_b<H: Host>(h: &mut H, tex: usize, rec: usize,
    idx: usize, slot: usize, epoch: u32, rec_epoch: u32, node: usize, size: u64) {
    // 0x4DBE5E0: {next 0, texture, bits zero}
    h.w64(node, 0);
    h.w64(node + 8, tex as u64);
    zero(h, node + 0x10, (size - 0x10) as usize);
    h.w64(rec + slot * 8 + 0x28, node as u64);
    if rec_epoch != epoch {
        h.w64(rec + slot * 8, 0);
        h.w32(rec + idx * 4 + 0x50, epoch);
    }
    h.w64(node, 0);
}

/// Shared publication into the original recording context's exact tail.
pub(super) fn link_b<H: Host>(h: &mut H, ctx: usize, node: usize, tail: usize) {
    h.w64(tail, node as u64);
    h.w64(ctx + CTX_TAIL_B, node as u64);
}

/// `0x4DBE440 (node, index, usage)`: the 9 bits of subresource `index`.
pub(super) fn set_bits_b<H: Host>(h: &mut H, node: usize, index: u32, usage: u16) {
    let b = index.wrapping_mul(9);
    let rdx = (u64::from(b) + 0x88) >> 3;
    let at = node.wrapping_add(rdx as usize).wrapping_sub(7);
    let shift = b.wrapping_sub(((rdx - 7) as u32) << 3) & 63;
    let old = h.r64(at);
    h.w64(
        at,
        (old & !(0x1FFu64 << shift)) | (u64::from(usage) << shift),
    );
}

/// `0x4DBE2F0 (ctx, tex, range, usage)`: records the last state of the subresources in chain B (not in mode 1, not
/// when `[ctx + 0xD]` is set).
pub fn publish_b<H: Host>(h: &mut H, ctx: usize, tex: usize, range: Range, usage: u32) {
    if h.r8(ctx + CTX_MODE) == 1 || h.r8(ctx + CTX_NO_CHAIN_B) != 0 {
        return;
    }
    let node = b_node(h, ctx, tex);
    // 0x4DBE340
    let t = h.r64(node + 8) as usize;
    let out = range_for_node(h, t, range);
    let Some(rc) = Rect::of(out) else { return };
    rc.each(|_, _, idx| set_bits_b(h, node, idx, usage as u16));
}

// ---- barrier arrays ----

/// Where a barrier goes on a list object.
struct Slot {
    group: u32,
    index: u32,
    /// The group entry.
    group_at: usize,
}

/// The first half of `0x99F0` / `0x97F0` / `0x95E0`: the group (the last one when it is of this type, else a new
/// one; 0x100 at most) and the barrier index (0x400 at most); a full array flushes first. `ty` is 1 for texture
/// barriers, 2 for buffer barriers; `count_at` the counter of the barrier kind.
fn reserve<H: Host>(h: &mut H, fl: Flavor, ctx: usize, l: usize, ty: u32, count_at: usize) -> Slot {
    let groups = h.r32(l + L_GROUP_COUNT);
    let base = l + L_GROUPS;
    let mut fresh = groups == 0 || h.r32(base + groups as usize * 16 - 16) != ty;
    let mut group = groups + u32::from(fresh);
    let mut index = h.r32(l + count_at).wrapping_add(1);
    // Like batch3's barrier_slot, decide whether either array needs a
    // flush before writing a new group. The retained flush may also retire
    // the list; do not leave an abandoned header in its old arrays.
    if group > MAX_GROUPS || index > MAX_BARRIERS {
        h.barrier_overflow(fl, ctx, l);
        group = 1;
        index = 1;
        fresh = true;
    }
    let group_at = base + (group as usize - 1) * 16;
    if fresh {
        h.w64(group_at, u64::from(ty));
    }
    Slot {
        group,
        index,
        group_at,
    }
}

/// Extend the selected group (before filling the barrier, as in batch3).
fn link_barrier<H: Host>(h: &mut H, s: &Slot, first_ptr: usize) {
    let seen = h.r32(s.group_at + 4);
    h.w32(s.group_at + 4, seen.wrapping_add(1));
    if seen == 0 {
        h.w64(s.group_at + 8, first_ptr as u64);
    }
}

/// Publish the list counters and pending flag only after the record is filled.
fn commit<H: Host>(h: &mut H, ctx: usize, l: usize, s: &Slot, count_at: usize) {
    h.w32(l + count_at, s.index);
    h.w32(l + L_GROUP_COUNT, s.group);
    let f = h.r8(ctx + CTX_FLAGS);
    h.w8(ctx + CTX_FLAGS, f | 2);
}

/// The six values of a texture barrier: sync before, after, access before, after, layout before, after.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Six {
    pub sync_b: u32,
    pub sync_a: u32,
    pub acc_b: u32,
    pub acc_a: u32,
    pub lay_b: u32,
    pub lay_a: u32,
}

fn put_six<H: Host>(h: &mut H, at: usize, v: &Six) {
    h.w32(at, v.sync_b);
    h.w32(at + 4, v.sync_a);
    h.w32(at + 8, v.acc_b);
    h.w32(at + 12, v.acc_a);
    h.w32(at + 16, v.lay_b);
    h.w32(at + 20, v.lay_a);
}

/// `0x99F0` / `0xA130`: appends one texture barrier for a range of subresources: `plane` is the first plane,
/// `planes` = 2 when the pass covers both (`passes < planes_total`), `flags` the discard flag.
#[allow(clippy::too_many_arguments)]
pub fn append_texture_range<H: Host>(
    h: &mut H,
    fl: Flavor,
    ctx: usize,
    l: usize,
    v: &Six,
    plane: u32,
    tex: usize,
    range: Range,
    passes: u32,
    planes_total: u32,
    flags: u32,
) {
    let s = reserve(h, fl, ctx, l, 1, L_TEX_COUNT);
    let at = l + L_TEX_BARRIERS + s.index as usize * 64;
    link_barrier(h, &s, at);
    put_six(h, at, v);
    let resource = h.r64(tex + 0x20);
    h.w64(at + 0x18, resource);
    h.w32(at + 0x20, u32::from(range.w0 & 0xF));
    h.w32(at + 0x24, u32::from(range.w1 & 0xF));
    h.w32(at + 0x28, u32::from(range.w0 >> 5));
    h.w32(at + 0x2C, u32::from(range.w1 >> 5));
    h.w32(at + 0x30, plane);
    h.w32(at + 0x34, 1 + u32::from(passes < planes_total));
    h.w32(at + 0x38, flags);
    commit(h, ctx, l, &s, L_TEX_COUNT);
}

/// `0x99F0 (list, &desc)` as the title's callers pass it (`0x4DC0050`): the description holds pointers to the six
/// value arrays (`+0`, `+0x10`..`+0x30`, indexed by the plane at `+8`), the texture (`+0x38`), the range words (`+0x40`,
/// `+0x42`), the pass counts (`+0x48`, `+0x4C`) and the flags (`+0x50`).
pub fn texture_barrier_from_desc<H: Host>(h: &mut H, l: usize, desc_ptr: usize) {
    let d = h.r64(desc_ptr) as usize;
    let plane = h.r32(d + 8);
    let value = |h: &H, off: usize| h.r32(h.r64(d + off) as usize + plane as usize * 4);
    let v = Six {
        sync_b: value(h, 0),
        sync_a: value(h, 0x10),
        acc_b: value(h, 0x18),
        acc_a: value(h, 0x20),
        lay_b: value(h, 0x28),
        lay_a: value(h, 0x30),
    };
    let tex = h.r64(d + 0x38) as usize;
    let range = Range {
        w0: h.r16(d + 0x40),
        w1: h.r16(d + 0x42),
        w2: 0,
    };
    let (passes, planes, flags) = (h.r32(d + 0x48), h.r32(d + 0x4C), h.r32(d + 0x50));
    append_texture_range(
        h,
        GFX,
        l - LIST_GFX,
        l,
        &v,
        plane,
        tex,
        range,
        passes,
        planes,
        flags,
    );
}

/// `0x97F0` / `0x9E40`: a texture barrier for the whole resource (`subresource = 0xFFFFFFFF`).
pub fn append_texture_whole<H: Host>(
    h: &mut H,
    fl: Flavor,
    ctx: usize,
    l: usize,
    v: &Six,
    tex: usize,
    flags: u32,
) {
    let s = reserve(h, fl, ctx, l, 1, L_TEX_COUNT);
    let at = l + L_TEX_BARRIERS + s.index as usize * 64;
    link_barrier(h, &s, at);
    put_six(h, at, v);
    let resource = h.r64(tex + 0x20);
    h.w64(at + 0x18, resource);
    h.w32(at + 0x20, 0xFFFF_FFFF);
    h.w32(at + 0x24, 0);
    h.w64(at + 0x28, 0);
    h.w64(at + 0x30, 0);
    h.w32(at + 0x38, flags);
    commit(h, ctx, l, &s, L_TEX_COUNT);
}

/// `0x95E0` / `0x9C30`: a buffer barrier `{sync, sync, access, access, resource, 0, -1}` (40 bytes).
pub fn append_buffer<H: Host>(
    h: &mut H,
    fl: Flavor,
    ctx: usize,
    l: usize,
    from: u16,
    to: u16,
    tex: usize,
) {
    let s = reserve(h, fl, ctx, l, 2, L_BUF_COUNT);
    let at = l + L_BUF_BARRIERS + s.index as usize * 40;
    link_barrier(h, &s, at);
    let dl = h.r8(ctx + CTX_MODE) != 0;
    h.w32(at, batch2::usage_sync(from, dl, false));
    h.w32(at + 4, batch2::usage_sync(to, dl, false));
    h.w32(at + 8, batch2::usage_access(from, false));
    h.w32(at + 12, batch2::usage_access(to, false));
    let resource = h.r64(tex + 0x20);
    h.w64(at + 16, resource);
    h.w64(at + 24, 0);
    h.w64(at + 32, u64::MAX);
    commit(h, ctx, l, &s, L_BUF_COUNT);
}

// ---- the emit: one transition of a texture ----

/// `0x4DBF3C0` (graphics list) / `0x4DC0070` (compute list): the barriers for the move of `tex` from the state `old`
/// to `new` over `range`, appended to the list object `l`.
pub fn emit_texture<H: Host>(
    h: &mut H,
    fl: Flavor,
    l: usize,
    tex: usize,
    old: u32,
    new: u32,
    range: Range,
) {
    let from = old & 0xFFFF;
    let to = new & 0xFFFF;
    if from == to && from != 5 {
        return;
    }
    let ctx = l - fl.list_off;
    if from == 0x1C {
        alias_members(h, fl, ctx, tex);
    }
    if h.r16(tex + 0x10) & 0x1F80 != 0x980 {
        append_buffer(h, fl, ctx, l, from as u16, to as u16, tex);
        return;
    }
    let mode = h.r8(ctx + CTX_MODE);
    let dual = h.r8(tex + 0xE) & 0x40 != 0
        && matches!(h.r8(tex + 0x3F), 0x14 | 0x76);
    let (p0, p1, passes, planes) = texture_values(mode, old, new, dual);
    let discard = u32::from(from == 0x1C && to != 0x1D && to != 0x1E);
    let packed = range_pack(h, tex, range);
    if passes == 1 && range.w2 > 0xEFFF {
        append_texture_whole(h, fl, ctx, l, &p0, tex, discard);
        return;
    }
    for i in 0..passes {
        let v = if i == 0 { &p0 } else { &p1 };
        append_texture_range(h, fl, ctx, l, v, i, tex, packed, passes, planes, discard);
    }
}

/// The exact shared plane split for emission and callback-free admission.
pub(super) fn texture_values(mode: u8, old: u32, new: u32, dual: bool)
    -> (Six, Six, u32, u32) {
    let dl = mode != 0;
    let (old16, new16) = (old as u16, new as u16);
    let p0 = Six {
        sync_b: batch2::usage_sync(old16, dl, false),
        sync_a: batch2::usage_sync(new16, dl, false),
        acc_b: batch2::usage_access(old16, false),
        acc_a: batch2::usage_access(new16, false),
        lay_b: layout(old16, 0),
        lay_a: layout(new16, 0),
    };
    let mut passes = 1u32;
    let mut planes = 1u32;
    let mut p1 = Six::default();
    if dual {
        p1 = Six {
            sync_b: batch2::usage_sync(old16, dl, true),
            sync_a: batch2::usage_sync(new16, dl, true),
            acc_b: batch2::usage_access(old16, true),
            acc_a: batch2::usage_access(new16, true),
            lay_b: layout(old16, 1),
            lay_a: layout(new16, 1),
        };
        planes = 2;
        passes = if p0 == p1 { 1 } else { 2 };
    }
    (p0, p1, passes, planes)
}

/// The alias branch of the emit (the old state is `0x1C`): every other texture of the alias group moves to the
/// `0x1C` state (`0x11C`), as the front end does it.
fn alias_members<H: Host>(h: &mut H, fl: Flavor, ctx: usize, tex: usize) {
    if h.r8(tex + 0x10) & 4 != 0 {
        return;
    }
    let mut node = h.r64(tex + 0x30) as usize;
    while node != 0 {
        let word = h.r64(node);
        if word & 7 == 2 {
            break;
        }
        node = (word & !7) as usize;
    }
    if node == 0 {
        return;
    }
    let count = h.r32(node + 0x14) as usize;
    if count == 0 || h.r8(ctx + CTX_ENABLE) != 1 {
        return;
    }
    for i in 0..count {
        if h.r8(ctx + CTX_ENABLE) != 1 {
            continue;
        }
        let member = h.r64(node + 0x18 + i * 8) as usize;
        if fl == GFX {
            front(h, ctx, 0, member, FULL, 0x11C);
        } else {
            h.call_alias_member_compute(ctx, 0, member, FULL, 0x11C);
        }
    }
}

/// The dispatch of `0x4DBDA30` on the context's class: the graphics thunk (`0x4DBE2C0`), the compute thunk
/// (`0x4DBE480`), or the title's virtual method.
fn emit_transition<H: Host>(h: &mut H, ctx: usize, tex: usize, old: u32, new: u32, range: Range) {
    let vtable = h.r64(ctx) as usize;
    let f = h.r64(vtable + 0x10) as usize;
    if f == h.g(EMIT_GFX_THUNK) {
        emit_texture(h, GFX, ctx + LIST_GFX, tex, old, new, range);
    } else if f == h.g(EMIT_COMPUTE_THUNK) {
        emit_texture(h, COMPUTE, ctx + LIST_COMPUTE, tex, old, new, range);
    } else {
        h.call_virtual_emit(f, ctx, tex, old, new, range);
    }
}

// ---- the tracker itself ----

/// The plane mask of a range: `(1 << (1 + bit 4 of w1)) - 1`, shifted by bit 4 of w0.
fn plane_mask(r: Range) -> u32 {
    let width = 1 + u32::from((r.w1 >> 4) & 1);
    ((1u32 << width) - 1) << ((r.w0 >> 4) & 1)
}

/// The resolver supplies either the full sentinel for a single
/// subresource or the concrete inverse of one packed A entry. Use the
/// same range selection and narrowing as the ordinary tracker core.
pub(super) fn resolver_one_range(nsub: usize, flags: u16, fields: RangeTex,
    range: Range) -> Option<(usize, Range, u32)> {
    let selected = Range::from_bytes(batch2::range_select(range.to_bytes(), flags, &fields));
    let pm = plane_mask(selected);
    if range == FULL && nsub == 1 { return Some((0, FULL, pm)); }
    if range.w2 >= 0xf000 || flags & 0x1f80 != 0x980 { return None; }
    let rect = Rect::of(selected)?;
    if rect.slices != 1 || rect.mips != 1 || rect.levels == 0 || rect.first_mip >= rect.levels {
        return None;
    }
    let index = rect.first_slice.checked_mul(rect.levels)?.checked_add(rect.first_mip)? as usize;
    (index < nsub).then(|| (index, selected.one(rect.first_slice, rect.first_mip), pm))
}

/// Shared tracker decision: preserve the unnormalised usage for the
/// compatibility predicate and normalise only the new state.
pub(super) fn resolver_one_state(mode: u8, old: u32, usage: u16, flag: u8,
    pm: u32, table: impl Fn(u32) -> u32) -> (bool, u32, u32) {
    let normalized = normalise(mode, u32::from(usage));
    let new = state_word(normalized, table(normalized & 0x3f));
    let need = flag != 0 || need_barrier(mode, old, u32::from(usage), pm, table);
    (need, new, normalized)
}

/// `0x4DBD6C0` / `0x4DBDA30 (ctx, flag, tex, range, usage, probe)`: move the subresources of the range to the usage.
/// With `flag` the move is unconditional, with `probe` nothing is emitted (the result says whether something
/// would). Returns whether a barrier was (or would be) needed.
pub fn track<H: Host>(
    h: &mut H,
    ctx: usize,
    flag: u8,
    tex: usize,
    range: Range,
    usage: u16,
    probe: u8,
) -> bool {
    let mode = h.r8(ctx + CTX_MODE);
    let idx = h.r32(ctx + CTX_INDEX);
    let rec = rec_of(h, tex);
    let u1 = normalise(mode, u32::from(usage));
    let table = h.r32(h.g(USAGE_STATE) + ((u1 & 0x3F) as usize) * 4);
    let new = state_word(u1, table);
    let r = range_select(h, tex, range);
    let pm = plane_mask(r);
    let nsub = u32::from(h.r16(rec + 0x80));
    let mut changed = false;
    // A range that is not "the whole texture" goes one subresource at a time; so does a whole texture whose
    // subresources are not all in one state.
    if range.w2 >= 0xF000 {
        let first = entry(h, rec, idx.wrapping_mul(nsub), 0);
        let s0 = h.r32(first);
        let uniform = nsub == 1 || (1..nsub).all(|k| h.r32(first + 8 * k as usize) == s0);
        if uniform {
            if flag != 0 {
                if probe != 0 {
                    return true;
                }
            } else {
                let need = need_barrier(mode, s0, u32::from(usage), pm, table_of(h));
                if !need || probe != 0 {
                    return need;
                }
            }
            emit_transition(h, ctx, tex, s0, new, range);
            for k in 0..nsub {
                h.w32(first + 8 * k as usize, new);
            }
            if h.r8(ctx + CTX_MODE) == 2 {
                publish_b(h, ctx, tex, range, u1);
            }
            return true;
        }
    }
    // some subresources: one range of one subresource each
    let Some(rc) = Rect::of(r) else { return false };
    let base = idx.wrapping_mul(nsub);
    rc.each(|s, m, i| {
        let e = entry(h, rec, base, i);
        let old = h.r32(e);
        let do_emit = if flag != 0 {
            if probe != 0 {
                changed = true;
                false
            } else {
                true
            }
        } else {
            let need = need_barrier(h.r8(ctx + CTX_MODE), old, u32::from(usage), pm, table_of(h));
            if need && probe == 0 {
                true
            } else {
                changed |= need;
                false
            }
        };
        if do_emit {
            let one = r.one(s, m);
            emit_transition(h, ctx, tex, old, new, one);
            h.w32(e, new);
            changed = true;
            if h.r8(ctx + CTX_MODE) == 2 {
                publish_b(h, ctx, tex, one, u1);
            }
        }
    });
    changed
}

fn fill<H: Host>(h: &mut H, rec: usize, base: u32, r: Range, state: u32, epoch: u32) {
    if let Some(rc) = Rect::of(r) {
        rc.each(|_, _, i| {
            let e = entry(h, rec, base, i);
            h.w32(e, state);
            h.w32(e + 4, epoch);
        });
    }
}

/// The compute alias member transition is not the graphics front end:
/// it only tracks entries already owned by this recording epoch. It
/// must never initialize an unknown entry or append chain A on its behalf.
/// Returns false only before mutation, for an unsupported packed shape.
pub fn compute_alias_known<H: Host>(h: &mut H, ctx: usize, flag: u8, tex: usize,
    range: Range, usage: u16) -> bool {
    if h.r8(ctx + CTX_ENABLE) != 1 { return true; }
    let rec = rec_of(h, tex);
    let idx = h.r32(ctx + CTX_INDEX);
    let epoch = h.r32(ctx + CTX_EPOCH);
    let nsub = u32::from(h.r16(rec + 0x80));
    let Some(base) = idx.checked_mul(nsub) else { return false; };
    if nsub == 0 || base.checked_add(nsub - 1).is_none() { return false; }
    if nsub == 1 {
        if h.r32(entry(h, rec, base, 0) + 4) == epoch {
            track(h, ctx, flag, tex, FULL, usage, 0);
        }
        return true;
    }
    let packed = range_pack(h, tex, range);
    if packed.w1 < 0x20 { return true; }
    let Some(rect) = Rect::of(packed) else { return false; };
    if rect.levels == 0 || rect.first_mip + rect.mips > rect.levels
        || (rect.first_slice + rect.slices - 1) * rect.levels
            + rect.first_mip + rect.mips > nsub {
        return false;
    }
    let (mut any_known, mut any_unknown) = (false, false);
    rect.each(|_, _, i| {
        if h.r32(entry(h, rec, base, i) + 4) == epoch {
            any_known = true;
        } else { any_unknown = true; }
    });
    if !any_known { return true; }
    if !any_unknown {
        track(h, ctx, flag, tex, range, usage, 0);
        return true;
    }
    // The mixed case re-reads the epoch after every transition and
    // explicitly selects plane zero; unlike graphics front(), there is
    // no first-use pass and no allocation of a known-entry vector.
    rect.each(|slice, mip, i| {
        if h.r32(entry(h, rec, base, i) + 4) == epoch {
            let one = Range { w0: ((slice << 5) | (mip & 15)) as u16,
                w1: 0x21, w2: packed.w2 & 0xf000 };
            track(h, ctx, flag, tex, one, usage, 0);
        }
    });
    true
}

/// `0x4DBCE00 (ctx, flag, tex, range, usage)`: the front end of the 640 recorders: with the tracker on, a texture the
/// context knows (entry epochs equal the context's) goes through `track`; one it has not seen in this list gets its
/// first use recorded (chain A) and its state set, without a barrier: the resolver at list close places it.
pub fn front<H: Host>(h: &mut H, ctx: usize, flag: u8, tex: usize, range: Range, usage: u16) {
    if h.r8(ctx + CTX_ENABLE) != 1 {
        return;
    }
    let rec = rec_of(h, tex);
    let idx = h.r32(ctx + CTX_INDEX);
    let epoch = h.r32(ctx + CTX_EPOCH);
    let nsub = u32::from(h.r16(rec + 0x80));
    let u = u32::from(usage);
    // the inline normalisation of the front end does not look at the mode
    let nid = match u & 0x3F {
        3 | 4 => 1,
        12 => 8,
        13 => 9,
        x => x,
    };
    let u2 = ((u & !0x3F) | nid) as u16;
    let state = state_word(u, h.r32(h.g(USAGE_STATE) + (nid as usize) * 4));
    if nsub == 1 {
        if h.r32(rec + 0x88 + (idx as usize) * 8) == epoch {
            track(h, ctx, flag, tex, FULL, usage, 0);
            return;
        }
        first_use(h, ctx, flag, tex, FULL, u2);
        let r = range_select(h, tex, FULL);
        fill(h, rec, idx.wrapping_mul(nsub), r, state, epoch);
        return;
    }
    let packed = range_pack(h, tex, range);
    let Some(rc) = Rect::of(packed) else { return };
    let base = idx.wrapping_mul(nsub);
    let (mut any_valid, mut any_invalid) = (false, false);
    rc.each(|_, _, i| {
        if h.r32(entry(h, rec, base, i) + 4) == epoch {
            any_valid = true;
        } else {
            any_invalid = true;
        }
    });
    if !any_invalid {
        if any_valid {
            track(h, ctx, flag, tex, range, usage, 0);
        }
        return;
    }
    if !any_valid {
        first_use(h, ctx, flag, tex, range, u2);
        let r = range_select(h, tex, range);
        fill(h, rec, base, r, state, epoch);
        return;
    }
    // Some known, some not: record unknown entries on chain A first.
    // Retain the previously known entries for the second pass; initializing
    // an unknown entry must not turn this same call into a second use.
    let mut known = Vec::new();
    rc.each(|s, m, i| {
        if h.r32(entry(h, rec, base, i) + 4) != epoch {
            let one = packed.one(s, m);
            first_use(h, ctx, flag, tex, one, u2);
            let r = range_select(h, tex, one);
            fill(h, rec, base, r, state, epoch);
        } else {
            known.push((s, m, i));
        }
    });
    for (s, m, i) in known {
        if h.r32(entry(h, rec, base, i) + 4) == epoch {
            let one = packed.one(s, m);
            track(h, ctx, flag, tex, one, usage, 0);
        }
    }
}

#[cfg(test)]
#[path = "tracker_tests.rs"]
mod tests;
