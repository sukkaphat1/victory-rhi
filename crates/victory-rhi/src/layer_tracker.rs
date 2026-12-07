//! Layer 2: the texture state tracker (`VICTORY_LAYER_TRACKER=0|1|check`; `docs/rhi-replacement-plan.md`,
//! "Layer 2: texture state tracker").
//!
//! The model of the title's tracker is in `tracker_model.rs`, written against a [`Host`]. This file is the rest: the
//! live host (the title's memory), the entry points that replace the title's functions (`1`), the check mode that
//! runs the title's function and, on a scratch copy of what the call may write, ours, and compares (`check`), and the
//! all-or-nothing installer.
//!
//! Replaced together (`1`): `0x4DBCE00` (front end of the recorders), `0x4DBD6C0` and `0x4DBDA30` (the tracker),
//! `0x4DBD700` (first use), `0x4DBE2F0` and `0x4DBE4B0` (chain B), `0x4DBE2C0`, `0x4DBF3C0` and `0x4DC0070` (the emit
//! of a transition on the graphics and the compute list), `0x4DBFFB0` (layout), `0x4DC0050` and `0x99F0` (the
//! texture barrier append). What these call and the title keeps: the flush of a full barrier array and the ring
//! pressure handshake, the pool's slow path, the compute lists' alias transition `0x5464120`, a context class that is
//! neither the graphics nor the compute one (its virtual emit). The resolver at list close (`0x2A42D0` and below)
//! is the title's and runs on our data unchanged: the layout of records, columns, nodes and barrier arrays is the
//! title's.

use super::shadow::{self, Shadow, Stats};
use super::tracker_model::{self as m, COMPUTE, Flavor, GFX, Host, Range};
use super::tramp::{self, Jump, ShadowSite};
use super::{Mode, Site, check_bytes};
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::*};

static BASE: AtomicUsize = AtomicUsize::new(0);
static INSTALLED: AtomicU8 = AtomicU8::new(0);
/// Calls of the replaced entries, and the slow cases ours leaves to the title.
static STATS: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];
const S_FRONT: usize = 0;
const S_TRACK: usize = 1;
const S_FIRST_USE: usize = 2;
const S_EMIT: usize = 3;
const S_BARRIER: usize = 4;
const S_OVERFLOW: usize = 5;
const S_POOL_SLOW: usize = 6;
const S_VIRTUAL: usize = 7;
const S_B_NODE: usize = 8;
const S_PUBLISH_B: usize = 9;
const S_LAYOUT: usize = 10;
const S_COMPUTE_ALIAS: usize = 11;
const S_CHECK_NESTED: usize = 12;
const S_COMPUTE_ALIAS_REPLACED: usize = 13;
const S_COMPUTE_OVERFLOW_REPLACED: usize = 14;
const S_GFX_OVERFLOW_REPLACED: usize = 15;
const S_OVERFLOW_LAZY: usize = 16;
static COMPUTE_ALIAS_CHECKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static COMPUTE_OVERFLOW_CHECKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static GFX_OVERFLOW_CHECKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static OVERFLOW_LAZY_CHECKED: [std::sync::atomic::AtomicBool; 2] =
    [const { std::sync::atomic::AtomicBool::new(false) }; 2];

fn overflow_fingerprint<const N: usize>(base: usize, size: usize, rva: usize, hash: u64) -> bool {
    rva.checked_add(N).is_some_and(|end| end <= size)
        && base.checked_add(rva).and_then(super::tracker_close::read::<[u8; N]>)
            .is_some_and(|bytes| super::ring_outer::fingerprint(&bytes) == hash)
}

// Check before subsequent ring and batch3 hooks are installed. Calling
// the original entry later (not a stale trampoline) preserves those
// hooks and their allocator/provenance ownership.
fn overflow_dependencies(base: usize, size: usize, fl: Flavor) -> (bool, bool) {
    if fl == GFX {
        let live = overflow_fingerprint::<0xe>(base, size, 0x4e34020, 0x43ad880e6727470d)
            && overflow_fingerprint::<0x50>(base, size, 0x320e0, 0xba75fdaeb7001c42);
        let lazy = live && overflow_fingerprint::<0x14d>(base, size, 0x188430, 0x81d513ea11d61330);
        (live, lazy)
    } else {
        let live = overflow_fingerprint::<0xe>(base, size, 0x4da61a0, 0x05044c401f59530b)
            && overflow_fingerprint::<0x44>(base, size, 0x4da61b0, 0x0623c1315def2968);
        let lazy = live
            && overflow_fingerprint::<0x11>(base, size, 0x4da61f4, 0x6c50d124e0915c63)
            && overflow_fingerprint::<0x14d>(base, size, 0x2474a90, 0x441ca84bdcab6447);
        (live, lazy)
    }
}

// Check the exact original member wrapper, its tracker-core adapter and
// range normalizer before installing the existing tracker layer.
fn compute_alias_dependencies(base: usize, size: usize) -> bool {
    fn check<const N: usize>(base: usize, size: usize, rva: usize, hash: u64) -> bool {
        rva.checked_add(N).is_some_and(|end| end <= size)
            && base.checked_add(rva).and_then(super::tracker_close::read::<[u8; N]>)
                .is_some_and(|bytes| super::ring_outer::fingerprint(&bytes) == hash)
    }
    check::<0x206>(base,size,0x5464120,0x5e88f2bd7e82f7b9)
        && check::<0x36>(base,size,0x506d4f0,0x1b2f4f8823ab6df6)
        && check::<0xaf>(base,size,0x4dbe210,0x444d9916bc2dbe8e)
}

fn compute_alias_preflight(ctx: usize, member: usize) -> Option<()> {
    use super::tracker_close::{read, writable};
    if read::<u8>(ctx.checked_add(m::CTX_ENABLE)?)? != 1 { return Some(()); }
    let id = usize::from(read::<u16>(member.checked_add(0x12)?)?);
    let count = read::<usize>(base().checked_add(0xa943ab8)?)?;
    let table = read::<usize>(base().checked_add(m::RECORD_TABLE)?)?;
    if id == 0 || id > count || table == 0 { return None; }
    let record = read::<usize>(table.checked_add((id-1).checked_mul(8)?)?)?;
    if record == 0 { return None; }
    let nsub = usize::from(read::<u16>(record.checked_add(0x80)?)?);
    let index = usize::try_from(read::<u32>(ctx.checked_add(m::CTX_INDEX)?)?).ok()?;
    if nsub == 0 || nsub > 2048 || index >= 12 { return None; }
    read::<u32>(ctx.checked_add(m::CTX_EPOCH)?)?;
    read::<[u8;7]>(member.checked_add(0x3c)?)?;
    let start = record.checked_add(0x84)?.checked_add(index.checked_mul(nsub)?.checked_mul(8)?)?;
    writable(start,nsub.checked_mul(8)?).then_some(())
}

fn base() -> usize {
    BASE.load(Relaxed)
}

/// The layer's switch.
pub fn mode() -> Mode {
    Mode::parse(std::env::var("VICTORY_LAYER_TRACKER").ok().as_deref())
}

// ---- the live host: the title's memory ----

fn rd<T: Copy>(a: usize) -> T {
    // SAFETY: a field of an object (or global) of the title that the title's own function reads at this address.
    unsafe { (a as *const T).read_unaligned() }
}
fn wr<T: Copy>(a: usize, v: T) {
    // SAFETY: a field the title's own function writes at this address (the model writes what the function wrote).
    unsafe { (a as *mut T).write_unaligned(v) }
}

/// A function of the title.
fn title<T: Copy>(rva: usize) -> T {
    assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<usize>());
    // SAFETY: `rva` is a function of the title with the signature `T` (the callers below name them).
    unsafe { std::mem::transmute_copy::<usize, T>(&(base() + rva)) }
}

struct Live;

/// Preserve the original scheduler's decision and wait predicate. A
/// retirement is allowed only after the pressure callback requests it and
/// the actual phase word reports the scheduler's retirement phase.
fn finish_overflow_pressure(
    mut read_word: impl FnMut() -> u32,
    pressure: impl FnOnce() -> bool,
    mut wait: impl FnMut(),
    retire: impl FnOnce(),
) {
    if read_word() & 0xC00_0000 != 0 || !pressure() { return; }
    while read_word() & 0xE00_0000 != 0x200_0000 {
        wait();
    }
    retire();
}

impl Host for Live {
    fn r8(&self, a: usize) -> u8 {
        rd(a)
    }
    fn r16(&self, a: usize) -> u16 {
        rd(a)
    }
    fn r32(&self, a: usize) -> u32 {
        rd(a)
    }
    fn r64(&self, a: usize) -> u64 {
        rd(a)
    }
    fn w8(&mut self, a: usize, v: u8) {
        wr(a, v)
    }
    fn w16(&mut self, a: usize, v: u16) {
        wr(a, v)
    }
    fn w32(&mut self, a: usize, v: u32) {
        wr(a, v)
    }
    fn w64(&mut self, a: usize, v: u64) {
        wr(a, v)
    }
    fn g(&self, off: usize) -> usize {
        base() + off
    }
    fn skip(&mut self) {}

    fn barrier_overflow(&mut self, fl: Flavor, ctx: usize, list: usize) {
        STATS[S_OVERFLOW].fetch_add(1, Relaxed);
        // The flush, the ring-pressure test and the handshake the title's append functions do: the title's functions.
        use super::batch3::TrackerFlush;
        let (flush, leaf, lazy, pressure, retire, checked, stat, index) = if fl == GFX {
            (0x4E3_4020, 0x320E0, 0x188430, 0x4E8_8F60, 0x56CB0,
                &GFX_OVERFLOW_CHECKED, S_GFX_OVERFLOW_REPLACED, 0)
        } else {
            (0x4DA_61A0, 0x4DA61B0, 0x2474A90, 0x4F2_5D00, 0x56A_4940,
                &COMPUTE_OVERFLOW_CHECKED, S_COMPUTE_OVERFLOW_REPLACED, 1)
        };
        let result = if checked.load(Relaxed) {
            let initialize = OVERFLOW_LAZY_CHECKED[index].load(Relaxed).then_some(
                |obj| { title::<extern "win64" fn(usize) -> usize>(lazy)(obj); });
            unsafe { super::batch3::flush_tracker_overflow_with_lazy(
                list, initialize, |obj| title::<extern "win64" fn(usize)>(leaf)(obj)) }
        } else { TrackerFlush::Refused };
        let replaced = matches!(result, TrackerFlush::Replaced | TrackerFlush::LazyReplaced);
        match result {
            TrackerFlush::Replaced => { STATS[stat].fetch_add(1, Relaxed); }
            TrackerFlush::LazyReplaced => {
                STATS[stat].fetch_add(1, Relaxed);
                STATS[S_OVERFLOW_LAZY].fetch_add(1, Relaxed);
            }
            TrackerFlush::LazyOriginalTail => { STATS[S_OVERFLOW_LAZY].fetch_add(1, Relaxed); }
            TrackerFlush::Refused => title::<extern "win64" fn(usize)>(flush)(list),
            TrackerFlush::InvalidAfterLazy => {
                eprintln!("VIctory: overflow lazy initializer returned invalid list or counters; refusing replay");
                std::process::abort();
            }
        }
        let word = rd::<usize>(list - fl.pressure_off);
        finish_overflow_pressure(
            || rd::<u32>(word),
            || title::<extern "win64" fn(usize) -> u32>(pressure)(ctx) & 0xFF != 0,
            || title::<extern "win64" fn(usize, u32, u32)>(0x3_7A50)(word, 0, 1),
            || title::<extern "win64" fn(usize)>(retire)(ctx),
        );
        // The caller reserves slot one immediately after this return.
        // The original scheduler owns retirement; if it unexpectedly
        // published another set of groups, never overwrite those or
        // replay the already emitted flush.
        if (replaced || result == TrackerFlush::LazyOriginalTail)
            && [m::L_GROUP_COUNT, m::L_GROUP_COUNT + 4, m::L_TEX_COUNT, m::L_BUF_COUNT]
            .into_iter().any(|off| rd::<u32>(list + off) != 0) {
            eprintln!("VIctory: overflow retirement left pending barrier groups");
            std::process::abort();
        }
    }

    fn pool_grow(&mut self, pool: usize, size: u64) -> usize {
        STATS[S_POOL_SLOW].fetch_add(1, Relaxed);
        title::<extern "win64" fn(usize, u64) -> usize>(0xA370)(pool, size)
    }

    fn call_virtual_emit(
        &mut self,
        f: usize,
        ctx: usize,
        tex: usize,
        old: u32,
        new: u32,
        range: Range,
    ) {
        STATS[S_VIRTUAL].fetch_add(1, Relaxed);
        let bytes = range.to_bytes();
        // SAFETY: `f` is the method the context's vtable holds, called with the arguments the title passed it.
        unsafe {
            std::mem::transmute::<usize, extern "win64" fn(usize, usize, u32, u32, *const u8)>(f)(
                ctx,
                tex,
                old,
                new,
                bytes.as_ptr(),
            )
        };
    }

    fn call_alias_member_compute(
        &mut self,
        ctx: usize,
        flag: u32,
        member: usize,
        range: Range,
        usage: u32,
    ) {
        if COMPUTE_ALIAS_CHECKED.load(Relaxed) && flag == 0 && range == m::FULL && usage == 0x11c
            && compute_alias_preflight(ctx, member).is_some()
            && m::compute_alias_known(self, ctx, flag as u8, member, range, usage as u16) {
            STATS[S_COMPUTE_ALIAS_REPLACED].fetch_add(1, Relaxed);
            return;
        }
        STATS[S_COMPUTE_ALIAS].fetch_add(1, Relaxed);
        let bytes = range.to_bytes();
        title::<extern "win64" fn(usize, u32, usize, *const u8, u32)>(0x546_4120)(
            ctx, flag, member, bytes.as_ptr(), usage,
        );
    }
}

fn range_at(p: *const u8) -> Range {
    let a = p as usize;
    Range {
        w0: rd(a),
        w1: rd(a + 2),
        w2: rd(a + 4),
    }
}

// ---- the replacements ----

extern "win64" fn t_front(ctx: usize, flag: u32, tex: usize, range: *const u8, usage: usize) {
    STATS[S_FRONT].fetch_add(1, Relaxed);
    m::front(
        &mut Live,
        ctx,
        flag as u8,
        tex,
        range_at(range),
        usage as u16,
    );
}
extern "win64" fn t_track(
    ctx: usize,
    flag: u32,
    tex: usize,
    range: *const u8,
    usage: usize,
    probe: usize,
) -> u32 {
    STATS[S_TRACK].fetch_add(1, Relaxed);
    u32::from(m::track(
        &mut Live,
        ctx,
        flag as u8,
        tex,
        range_at(range),
        usage as u16,
        probe as u8,
    ))
}
extern "win64" fn t_first_use(ctx: usize, flag: u32, tex: usize, range: *const u8, usage: usize) {
    STATS[S_FIRST_USE].fetch_add(1, Relaxed);
    m::first_use(
        &mut Live,
        ctx,
        flag as u8,
        tex,
        range_at(range),
        usage as u16,
    );
}
extern "win64" fn t_emit_gfx(l: usize, tex: usize, old: u32, new: u32, range: *const u8) {
    STATS[S_EMIT].fetch_add(1, Relaxed);
    m::emit_texture(&mut Live, GFX, l, tex, old, new, range_at(range));
}
extern "win64" fn t_emit_compute(l: usize, tex: usize, old: u32, new: u32, range: *const u8) {
    STATS[S_EMIT].fetch_add(1, Relaxed);
    m::emit_texture(&mut Live, COMPUTE, l, tex, old, new, range_at(range));
}
extern "win64" fn t_b_node(ctx: usize, tex: usize) -> usize {
    STATS[S_B_NODE].fetch_add(1, Relaxed);
    m::b_node(&mut Live, ctx, tex)
}
extern "win64" fn t_publish_b(ctx: usize, tex: usize, range: *const u8, usage: u32) {
    STATS[S_PUBLISH_B].fetch_add(1, Relaxed);
    m::publish_b(&mut Live, ctx, tex, range_at(range), usage);
}
extern "win64" fn t_layout(usage: u32, plane: u32) -> u32 {
    STATS[S_LAYOUT].fetch_add(1, Relaxed);
    m::layout(usage as u16, plane)
}

/// `0x99F0 (L, &desc)`: the description is the title's (see `texture_barrier_from_desc`).
extern "win64" fn t_tex_barrier(l: usize, desc: *const usize) {
    STATS[S_BARRIER].fetch_add(1, Relaxed);
    m::texture_barrier_from_desc(&mut Live, l, desc as usize);
}
/// `0x4DC0050 (L, desc)`: `0x99F0` with the description's address in a local.
extern "win64" fn t_barrier_thunk(l: usize, desc: usize) {
    let local = desc;
    t_tex_barrier(l, &local);
}

// ---- the check mode ----

thread_local! {
    /// A check is running on this thread: the title's functions it calls (which are wrapped too) just run.
    static IN_CHECK: Cell<bool> = const { Cell::new(false) };
}

/// Why a checked call was not judged (counted apart; the summary names them).
const R_POINTER: usize = 1;
const R_ID: usize = 2;
const R_FIELDS: usize = 3;
const R_FULL: usize = 4;
const R_OVERFLOW: usize = 5;
const R_POOL: usize = 6;
const R_VIRTUAL: usize = 7;
const R_ALIAS: usize = 8;
const R_STRAY: usize = 9;
const R_TEX: usize = 10;
const R_VTABLE: usize = 11;
const R_BUSY: usize = 12;
const REASONS: usize = 13;
const REASON_NAMES: [&str; REASONS] = [
    "-", "wild pointer", "texture id", "context fields", "array nearly full", "full-array flush",
    "pool slow path", "virtual emit", "compute alias", "write outside the bound", "texture pointer",
    "context vtable", "another call on the context",
];
/// Skips by function (front end, tracker) and reason.
static SKIPS: [[AtomicU64; REASONS]; 2] = [const { [const { AtomicU64::new(0) }; REASONS] }; 2];

fn skipped(stats: &Stats, why: usize) {
    stats.skip();
    let f = usize::from(stats.name == "TRACKER_TRACK");
    SKIPS[f][why].fetch_add(1, Relaxed);
}

fn skip_line(f: usize) -> String {
    let parts: Vec<String> = (1..REASONS)
        .filter_map(|r| {
            let n = SKIPS[f][r].load(Relaxed);
            (n > 0).then(|| format!("{} {n}", REASON_NAMES[r]))
        })
        .collect();
    parts.join(", ")
}

/// The regions a call may write, merged where they touch.
#[derive(Default)]
struct Plan {
    regions: Vec<(usize, usize)>,
    ignore: Vec<(usize, usize)>,
    /// Room for the nodes this call may allocate across all its records.
    pool_room: u64,
}

impl Plan {
    fn add(&mut self, at: usize, len: usize) {
        if len == 0 {
            return;
        }
        let (mut lo, mut hi) = (at, at + len);
        self.regions.retain(|&(a, l)| {
            if a <= hi && lo <= a + l {
                lo = lo.min(a);
                hi = hi.max(a + l);
                false
            } else {
                true
            }
        });
        self.regions.push((lo, hi - lo));
    }
}

/// The scratch host of the check mode: reads see what the model wrote into the regions and the live memory elsewhere;
/// writes outside the regions are not made and the call is not judged.
struct Overlay {
    regions: Vec<(usize, Vec<u8>)>,
    stray: bool,
    /// 0, or the reason (`R_*`) the call is not judged.
    skipped: usize,
}

impl Overlay {
    fn find(&self, a: usize, n: usize) -> Option<(usize, usize)> {
        self.regions
            .iter()
            .position(|(s, v)| a >= *s && a + n <= *s + v.len())
            .map(|i| (i, a - self.regions[i].0))
    }
    fn read<const N: usize>(&self, a: usize) -> [u8; N] {
        match self.find(a, N) {
            Some((i, o)) => self.regions[i].1[o..o + N].try_into().unwrap(),
            None => rd::<[u8; N]>(a),
        }
    }
    fn write<const N: usize>(&mut self, a: usize, v: [u8; N]) {
        match self.find(a, N) {
            Some((i, o)) => self.regions[i].1[o..o + N].copy_from_slice(&v),
            None => self.stray = true,
        }
    }
}

impl Host for Overlay {
    fn r8(&self, a: usize) -> u8 {
        self.read::<1>(a)[0]
    }
    fn r16(&self, a: usize) -> u16 {
        u16::from_le_bytes(self.read(a))
    }
    fn r32(&self, a: usize) -> u32 {
        u32::from_le_bytes(self.read(a))
    }
    fn r64(&self, a: usize) -> u64 {
        u64::from_le_bytes(self.read(a))
    }
    fn w8(&mut self, a: usize, v: u8) {
        self.write(a, [v])
    }
    fn w16(&mut self, a: usize, v: u16) {
        self.write(a, v.to_le_bytes())
    }
    fn w32(&mut self, a: usize, v: u32) {
        self.write(a, v.to_le_bytes())
    }
    fn w64(&mut self, a: usize, v: u64) {
        self.write(a, v.to_le_bytes())
    }
    fn g(&self, off: usize) -> usize {
        base() + off
    }
    fn skip(&mut self) {
        self.skipped = R_STRAY;
    }
    fn barrier_overflow(&mut self, _: Flavor, _: usize, _: usize) {
        self.skipped = R_OVERFLOW;
    }
    fn pool_grow(&mut self, pool: usize, _: u64) -> usize {
        self.skipped = R_POOL;
        pool
    }
    fn call_virtual_emit(&mut self, _: usize, _: usize, _: usize, _: u32, _: u32, _: Range) {
        self.skipped = R_VIRTUAL;
    }
    fn call_alias_member_compute(
        &mut self,
        _: usize,
        _: u32,
        _: usize,
        _: Range,
        _: u32,
    ) {
        self.skipped = R_ALIAS;
    }
}

/// The fields of a texture's record one context reads and writes: its pending slots, epoch and column, and the
/// nodes already there for this epoch.
fn add_record(
    p: &mut Plan,
    rec: usize,
    idx: usize,
    slot: usize,
    epoch: u32,
    nsub: usize,
    slotted: bool,
) -> Result<(), usize> {
    if slotted {
        p.add(rec + slot * 8, 8);
        p.add(rec + 0x28 + slot * 8, 8);
    }
    p.add(rec + 0x50 + idx * 4, 4);
    p.add(rec + 0x84 + idx * nsub * 8, nsub * 8);
    if slotted {
        let current = rd::<u32>(rec + 0x50 + idx * 4) == epoch;
        let sizes = [m::node_size_a(nsub as u16), m::node_size_b(nsub as u16)];
        for (at, size) in [(rec + slot * 8, sizes[0]), (rec + 0x28 + slot * 8, sizes[1])] {
            let node = rd::<usize>(at);
            if current && node != 0 {
                if !(0x1_0000..0x7FFF_FFFF_FFFF).contains(&node) {
                    return Err(R_POINTER);
                }
                p.add(node, size as usize);
            } else {
                // At most one of each kind per record for this epoch, with
                // up to seven bytes of alignment between allocations.
                p.pool_room += size + 7;
            }
        }
    }
    Ok(())
}

/// Only the front end has the enable-byte early return. A direct tracker
/// call still needs its state and barrier snapshot even when that byte is
/// not one (the model's alias-member front calls are gated separately).
fn plan_front(ctx: usize, tex: usize) -> Result<Plan, usize> {
    if rd::<u8>(ctx + m::CTX_ENABLE) != 1 {
        return Ok(Plan::default());
    }
    plan(ctx, tex)
}

/// The regions a call of the front end or the tracker for `(ctx, tex)` may write, from the state before it: this
/// context's own fields of the texture's record, its column, the pool cursor and the chain tails (and what they point
/// at), the nodes (existing, and the room the next ones take from the pool), and the tail of the barrier arrays of
/// the list the context emits to. None: the call cannot be bounded (an id outside the table, a context of another
/// class).
fn plan(ctx: usize, tex: usize) -> Result<Plan, usize> {
    let mut p = Plan::default();
    let b = base();
    // pointers the call would follow: a null or wild one is not bounded (and not read here)
    let ok = |p: usize| (0x1_0000..0x7FFF_FFFF_FFFF).contains(&p);
    let (vtable, tail_a, tail_b) = (
        rd::<usize>(ctx),
        rd::<usize>(ctx + m::CTX_TAIL_A),
        rd::<usize>(ctx + m::CTX_TAIL_B),
    );
    if !ok(tex) {
        return Err(R_TEX);
    }
    if !ok(vtable) {
        return Err(R_VTABLE);
    }
    let id = usize::from(rd::<u16>(tex + 0x12));
    let count = rd::<u64>(b + 0xA94_3AB8) as usize;
    if id == 0 || id > count {
        return Err(R_ID);
    }
    let table = rd::<usize>(b + m::RECORD_TABLE);
    if !ok(table) {
        return Err(R_POINTER);
    }
    let rec = rd::<usize>(table + (id - 1) * 8);
    if !ok(rec) {
        return Err(R_POINTER);
    }
    let idx = rd::<u32>(ctx + m::CTX_INDEX) as usize;
    let slot = rd::<u32>(ctx + m::CTX_SLOT) as usize;
    let epoch = rd::<u32>(ctx + m::CTX_EPOCH);
    let nsub = usize::from(rd::<u16>(rec + 0x80));
    // A context with no list slot (slot 0xFFFFFFFF: the opening's index-0 context, epoch 0) never reaches the
    // per-slot pending fields (the title indexes `rec + slot * 8` only on a first use, and its states are known), so
    // its slot regions are left out of the plan; a write there would show as a write outside the bound.
    let slotted = slot < 5;
    if idx >= 12 || (slot >= 5 && slot != 0xFFFF_FFFF) || nsub == 0 || nsub > 2048 {
        // Which field, for the first few (the reason is counted by the caller).
        static SHOWN: AtomicU64 = AtomicU64::new(0);
        if SHOWN.fetch_add(1, Relaxed) < 12 {
            eprintln!(
                "VIctory: layer 2 check: context fields out of range: ctx {ctx:#x} index {idx} slot {slot} epoch {epoch:#x} nsub {nsub} enable {} mode {} tex {tex:#x} id {id}",
                rd::<u8>(ctx + m::CTX_ENABLE),
                rd::<u8>(ctx + 0x12295),
            );
        }
        return Err(R_FIELDS);
    }
    add_record(&mut p, rec, idx, slot, epoch, nsub, slotted)?;
    // The pool's `+0x20..+0x30` is the shared head of the title's chunk list (`0xA370`, `cmpxchg16b`): other threads
    // change it while a call runs. The model reads it (the limit) but it is not compared.
    p.add(ctx + m::CTX_POOL, 0x30);
    p.ignore.push((ctx + m::CTX_POOL + 0x20, 0x10));
    p.add(ctx + m::CTX_TAIL_A, 16);
    // a context with no open list has no tails; a call that needs one writes through it and is skipped as stray
    if ok(tail_a) {
        p.add(tail_a, 8);
    }
    if ok(tail_b) {
        p.add(tail_b, 8);
    }
    let size_a = m::node_size_a(nsub as u16);
    let size_b = m::node_size_b(nsub as u16);
    // The alias group: the emit moves every member to `0x11C`, so the members' own record fields for this context are
    // read and written too. They are copied now, before the original runs, so that ours sees them as the original did.
    if rd::<u8>(tex + 0x10) & 4 == 0 {
        let mut node = rd::<usize>(tex + 0x30);
        let mut hops = 0;
        while ok(node) && hops < 16 && rd::<usize>(node) & 7 != 2 {
            node = rd::<usize>(node) & !7;
            hops += 1;
        }
        if ok(node) && hops < 16 {
            // Groups of 68 and 72 members were seen in the opening; past 1024 the call is left unchecked.
            let members = rd::<u32>(node + 0x14) as usize;
            if members > 1024 {
                return Err(R_FIELDS);
            }
            for i in 0..members {
                let member = rd::<usize>(node + 0x18 + i * 8);
                if !ok(member) {
                    return Err(R_POINTER);
                }
                let mid = usize::from(rd::<u16>(member + 0x12));
                if mid == 0 || mid > count {
                    return Err(R_ID);
                }
                let mrec = rd::<usize>(table + (mid - 1) * 8);
                if !ok(mrec) {
                    return Err(R_POINTER);
                }
                let mnsub = usize::from(rd::<u16>(mrec + 0x80));
                if mnsub == 0 || mnsub > 2048 {
                    return Err(R_FIELDS);
                }
                add_record(&mut p, mrec, idx, slot, epoch, mnsub, slotted)?;
            }
        }
    }
    // The next nodes: at most one of each kind per record, including alias
    // members that the graphics emit may visit in the same call.
    let pool = ctx + m::CTX_POOL;
    let (pbase, cursor) = (rd::<u64>(pool), rd::<u32>(pool + 0x10));
    let addr = (u64::from(cursor).wrapping_add(pbase).wrapping_add(7)) & !7;
    let pool_end = pbase.wrapping_add(u64::from(rd::<u32>(pool + 8)));
    if !ok(pbase as usize) {
        return Err(R_POINTER);
    }
    if addr < pool_end {
        let want = (size_a + size_b + 32).max(p.pool_room);
        p.add(addr as usize, want.min(pool_end - addr) as usize);
    }
    // the list the emit goes to, by the context's class
    let f = rd::<usize>(vtable + 0x10);
    let list = if f == b + m::EMIT_GFX_THUNK {
        ctx + m::LIST_GFX
    } else if f == b + m::EMIT_COMPUTE_THUNK {
        ctx + m::LIST_COMPUTE
    } else {
        // another class: a call that needs no barrier is judged; one that emits asks the title's virtual method
        // (the model then says so and the call is skipped)
        return Ok(p);
    };
    p.add(ctx + m::CTX_FLAGS, 1);
    p.add(list + m::L_GROUP_COUNT, 16);
    let room = (2 * nsub + 2).min(m::MAX_BARRIERS as usize);
    let groups = rd::<u32>(list + m::L_GROUP_COUNT) as usize;
    let first_group = groups.max(1) - 1;
    let last_group = (first_group + room + 1).min(m::MAX_GROUPS as usize);
    p.add(
        list + m::L_GROUPS + first_group * 16,
        (last_group - first_group) * 16,
    );
    let tex_n = rd::<u32>(list + m::L_TEX_COUNT) as usize;
    let buf_n = rd::<u32>(list + m::L_BUF_COUNT) as usize;
    if tex_n >= m::MAX_BARRIERS as usize || buf_n >= m::MAX_BARRIERS as usize {
        return Err(R_FULL);
    }
    let cap = m::MAX_BARRIERS as usize;
    p.add(
        list + m::L_TEX_BARRIERS + (tex_n + 1) * 64,
        room.min(cap - tex_n) * 64,
    );
    p.add(
        list + m::L_BUF_BARRIERS + (buf_n + 1) * 40,
        room.min(cap - buf_n) * 40,
    );
    Ok(p)
}

fn hexs(b: &[u8]) -> String {
    b.iter().take(48).map(|x| format!("{x:02x}")).collect()
}

/// Check calls on one context are taken one at a time (hashed spin locks): a context shared by threads would show
/// the other thread's barriers as a difference. A call that cannot get its lock soon runs unchecked.
static CTX_LOCKS: [std::sync::atomic::AtomicBool; 64] = [const { std::sync::atomic::AtomicBool::new(false) }; 64];

struct CtxLock(Option<usize>);

impl CtxLock {
    fn take(ctx: usize) -> CtxLock {
        let i = (ctx >> 4) % 64;
        for _ in 0..20_000 {
            if CTX_LOCKS[i].compare_exchange(false, true, Acquire, Relaxed).is_ok() {
                return CtxLock(Some(i));
            }
            std::hint::spin_loop();
        }
        CtxLock(None)
    }
}

impl Drop for CtxLock {
    fn drop(&mut self) {
        if let Some(i) = self.0 {
            CTX_LOCKS[i].store(false, Release);
        }
    }
}

unsafe extern "system" {
    fn RtlCaptureStackBackTrace(skip: u32, count: u32, frames: *mut usize, hash: *mut u32) -> u16;
    fn GetCurrentThreadId() -> u32;
}

trait MapU32 {
    fn map_u32(self) -> u32;
}
impl MapU32 for [u8; 4] {
    fn map_u32(self) -> u32 {
        u32::from_le_bytes(self)
    }
}

/// What a mismatch of the list counters means: the barriers the original added beyond ours (texture barriers at
/// `L + 0x1160 + n * 64`, buffer barriers at `L + 0x11178 + n * 40`), our texture's resource, the thread, and the
/// call's callers (image offsets), so that a barrier of another texture or another caller is seen as such.
fn diagnose(ov: &Overlay, ctx: usize, tex: usize) -> String {
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    if ctx == 0 || SHOWN.fetch_add(1, Relaxed) >= 6 {
        return String::new();
    }
    let b = base();
    let f = rd::<usize>(rd::<usize>(ctx) + 0x10);
    let list = if f == b + m::EMIT_COMPUTE_THUNK { ctx + m::LIST_COMPUTE } else { ctx + m::LIST_GFX };
    let ours = ov.read::<16>(list + m::L_GROUP_COUNT);
    let (og, ot, ob) = (rd::<u32>(list + m::L_GROUP_COUNT), rd::<u32>(list + m::L_TEX_COUNT), rd::<u32>(list + m::L_BUF_COUNT));
    let (ug, ut, ub) = (
        u32::from_le_bytes(ours[0..4].try_into().unwrap()),
        u32::from_le_bytes(ours[8..12].try_into().unwrap()),
        u32::from_le_bytes(ours[12..16].try_into().unwrap()),
    );
    let mut s = format!(
        "DIAG thread {} our texture resource {:#x}; groups {ug} -> {og}, texture barriers {ut} -> {ot}, buffer barriers {ub} -> {ob}",
        // SAFETY: plain query of the calling thread.
        unsafe { GetCurrentThreadId() },
        rd::<u64>(tex + 0x20)
    );
    for n in (ut + 1)..=ot.min(ut + 6) {
        let e = list + m::L_TEX_BARRIERS + n as usize * 64;
        s.push_str(&format!(
            "; tex barrier {n}: resource {:#x} sync {:#x}->{:#x} access {:#x}->{:#x} layout {:#x}->{:#x} mip {}+{} slice {}+{} plane {}+{} flags {}",
            rd::<u64>(e + 0x18), rd::<u32>(e), rd::<u32>(e + 4), rd::<u32>(e + 8), rd::<u32>(e + 12), rd::<u32>(e + 16),
            rd::<u32>(e + 20), rd::<u32>(e + 0x20), rd::<u32>(e + 0x24), rd::<u32>(e + 0x28), rd::<u32>(e + 0x2C),
            rd::<u32>(e + 0x30), rd::<u32>(e + 0x34), rd::<u32>(e + 0x38)
        ));
    }
    for n in (ub + 1)..=ob.min(ub + 6) {
        let e = list + m::L_BUF_BARRIERS + n as usize * 40;
        s.push_str(&format!(
            "; buf barrier {n}: resource {:#x} sync {:#x}->{:#x} access {:#x}->{:#x}",
            rd::<u64>(e + 16), rd::<u32>(e), rd::<u32>(e + 4), rd::<u32>(e + 8), rd::<u32>(e + 12)
        ));
    }
    // the state this call saw: the texture, the context, the column as ours leaves it and as the original does,
    // and the alias list
    let id = usize::from(rd::<u16>(tex + 0x12));
    let rec = rd::<usize>(rd::<usize>(b + m::RECORD_TABLE) + (id.max(1) - 1) * 8);
    let nsub = usize::from(rd::<u16>(rec + 0x80));
    let idx = rd::<u32>(ctx + m::CTX_INDEX) as usize;
    s.push_str(&format!(
        "; tex flags {:#x} byte0xe {:#x} format {:#x} dim {} levels {} array {} nsub {nsub}; ctx mode {} enable {} idx {idx} epoch {} slot {:#x} class {}",
        rd::<u16>(tex + 0x10), rd::<u8>(tex + 0xE), rd::<u8>(tex + 0x3F), rd::<u8>(tex + 0x3E), rd::<u8>(tex + 0x42),
        rd::<u16>(tex + 0x3C), rd::<u8>(ctx + m::CTX_MODE), rd::<u8>(ctx + m::CTX_ENABLE), rd::<u32>(ctx + m::CTX_EPOCH),
        rd::<u32>(ctx + m::CTX_SLOT),
        if f == b + m::EMIT_GFX_THUNK { "graphics" } else if f == b + m::EMIT_COMPUTE_THUNK { "compute" } else { "other" }
    ));
    s.push_str("; column ours/original (state:epoch):");
    for k in 0..nsub.min(12) {
        let e = rec + 0x84 + (idx * nsub + k) * 8;
        s.push_str(&format!(" {:#x}:{}/{:#x}:{}", ov.read::<4>(e).map_u32(), ov.read::<4>(e + 4).map_u32(), rd::<u32>(e), rd::<u32>(e + 4)));
    }
    let mut node = rd::<usize>(tex + 0x30);
    let mut hops = 0;
    while node > 0x10000 && hops < 8 && rd::<usize>(node) & 7 != 2 {
        node = rd::<usize>(node) & !7;
        hops += 1;
    }
    if node > 0x10000 && hops < 8 {
        let count = rd::<u32>(node + 0x14) as usize;
        s.push_str(&format!("; alias list: tex flags&4 {}, {count} members:", rd::<u8>(tex + 0x10) & 4));
        for i in 0..count.min(6) {
            let mem = rd::<usize>(node + 0x18 + i * 8);
            s.push_str(&format!(" {:#x}", rd::<u64>(mem + 0x20)));
        }
    } else {
        s.push_str(&format!("; no alias list (word {:#x})", rd::<usize>(tex + 0x30)));
    }
    let mut frames = [0usize; 12];
    // SAFETY: fills our array.
    let n = unsafe { RtlCaptureStackBackTrace(0, 12, frames.as_mut_ptr(), std::ptr::null_mut()) };
    s.push_str("; callers (image offsets):");
    for fr in &frames[..usize::from(n)] {
        s.push_str(&format!(" {:#x}", fr.wrapping_sub(b)));
    }
    s
}

/// One checked call: snapshot, the title's function, ours on the scratch copy, compare.
fn checked<R: Copy + PartialEq + std::fmt::Debug>(
    stats: &Stats,
    plan: Result<Plan, usize>,
    run: impl FnOnce() -> R,
    model: impl FnOnce(&mut Overlay) -> R,
    inputs: impl FnOnce() -> String,
    ctx_tex: (usize, usize),
) -> R {
    stats.calls.fetch_add(1, Relaxed);
    let plan = match plan {
        Ok(p) => p,
        Err(why) => {
            skipped(stats, why);
            return run();
        }
    };
    let before: Vec<(usize, Vec<u8>)> = plan
        .regions
        .iter()
        .map(|&(a, n)| (a, super::snap::read(a, n)))
        .collect();
    let result = run();
    let mut ov = Overlay {
        regions: before,
        stray: false,
        skipped: 0,
    };
    let ours = model(&mut ov);
    if ov.stray || ov.skipped != 0 {
        skipped(stats, if ov.stray { R_STRAY } else { ov.skipped });
        return result;
    }
    let verdict = (|| {
        if ours != result {
            return Err(format!(
                "the result differs: the original returned {result:?}, ours {ours:?}"
            ));
        }
        for (a, v) in &ov.regions {
            let after = super::snap::read(*a, v.len());
            let mut v = v.clone();
            for &(ia, il) in &plan.ignore {
                for k in ia.max(*a)..(ia + il).min(*a + v.len()) {
                    v[k - *a] = after[k - *a];
                }
            }
            if v != after {
                let at = v.iter().zip(after.iter()).position(|(x, y)| x != y).unwrap_or(0);
                return Err(format!(
                    "region {a:#x}+{:#x}: byte +{at:#x} differs: the original left {}, ours expects {}",
                    v.len(),
                    hexs(&after[at..]),
                    hexs(&v[at..])
                ));
            }
        }
        Ok(())
    })();
    stats.verdict(verdict, inputs, || diagnose(&ov, ctx_tex.0, ctx_tex.1));
    result
}

static FRONT: Shadow = Shadow::new(
    "TRACKER_FRONT",
    ShadowSite {
        site: Site {
            name: "TRACKER_FRONT",
            rva: 0x4DB_CE00,
            expected: FRONT_BYTES,
        },
        insns: FRONT_INSNS,
        jump: Jump::Near5,
    },
);
static TRACK: Shadow = Shadow::new(
    "TRACKER_TRACK",
    ShadowSite {
        site: Site {
            name: "TRACKER_TRACK",
            rva: 0x4DB_D6C0,
            expected: TRACK_BYTES,
        },
        insns: TRACK_INSNS,
        jump: Jump::Near5,
    },
);

extern "win64" fn w_front(ctx: usize, flag: u32, tex: usize, range: *const u8, usage: usize) {
    // SAFETY: the stub is the title's function with this signature.
    let orig: extern "win64" fn(usize, u32, usize, *const u8, usize) =
        unsafe { std::mem::transmute(FRONT.original()) };
    if IN_CHECK.get() {
        STATS[S_CHECK_NESTED].fetch_add(1, Relaxed);
        return orig(ctx, flag, tex, range, usage);
    }
    let lock = CtxLock::take(ctx);
    IN_CHECK.set(true);
    let r = range_at(range);
    checked(
        &FRONT.stats,
        if lock.0.is_some() { plan_front(ctx, tex) } else { Err(R_BUSY) },
        || orig(ctx, flag, tex, range, usage),
        |ov| m::front(ov, ctx, flag as u8, tex, r, usage as u16),
        || {
            format!(
                "ctx {ctx:#x} flag {flag} tex {tex:#x} range {r:x?} usage {:#x}",
                usage as u16
            )
        },
        (ctx, tex),
    );
    IN_CHECK.set(false);
}

extern "win64" fn w_track(
    ctx: usize,
    flag: u32,
    tex: usize,
    range: *const u8,
    usage: usize,
    probe: usize,
) -> u32 {
    // SAFETY: the stub is the title's function with this signature.
    let orig: extern "win64" fn(usize, u32, usize, *const u8, usize, usize) -> u32 =
        unsafe { std::mem::transmute(TRACK.original()) };
    if IN_CHECK.get() {
        STATS[S_CHECK_NESTED].fetch_add(1, Relaxed);
        return orig(ctx, flag, tex, range, usage, probe);
    }
    let lock = CtxLock::take(ctx);
    IN_CHECK.set(true);
    let r = range_at(range);
    let result = checked(
        &TRACK.stats,
        if lock.0.is_some() { plan(ctx, tex) } else { Err(R_BUSY) },
        || orig(ctx, flag, tex, range, usage, probe) & 1,
        |ov| {
            u32::from(m::track(
                ov,
                ctx,
                flag as u8,
                tex,
                r,
                usage as u16,
                probe as u8,
            ))
        },
        || {
            format!(
                "ctx {ctx:#x} flag {flag} tex {tex:#x} range {r:x?} usage {:#x} probe {}",
                usage as u16, probe as u8
            )
        },
        (ctx, tex),
    );
    IN_CHECK.set(false);
    result
}

// ---- the sites ----

include!("layer_tracker_bytes.rs");

/// A function replaced whole.
struct Replace {
    site: Site,
    target: usize,
}

fn replaces() -> Vec<Replace> {
    let r = |name: &'static str, rva: usize, expected: &'static [u8], target: usize| Replace {
        site: Site {
            name,
            rva,
            expected,
        },
        target,
    };
    vec![
        r(
            "TRACKER_FRONT",
            0x4DB_CE00,
            FRONT_BYTES,
            t_front as *const () as usize,
        ),
        r(
            "TRACKER_TRACK",
            0x4DB_D6C0,
            TRACK_BYTES,
            t_track as *const () as usize,
        ),
        r(
            "TRACKER_FIRST_USE",
            0x4DB_D700,
            FIRST_USE_BYTES,
            t_first_use as *const () as usize,
        ),
        r(
            "TRACKER_TRACK_CORE",
            0x4DB_DA30,
            TRACK_CORE_BYTES,
            t_track as *const () as usize,
        ),
        r(
            "TRACKER_EMIT_THUNK",
            0x4DB_E2C0,
            EMIT_THUNK_BYTES,
            t_emit_gfx as *const () as usize,
        ),
        r(
            "TRACKER_EMIT_GFX",
            0x4DB_F3C0,
            EMIT_GFX_BYTES,
            t_emit_gfx as *const () as usize,
        ),
        r(
            "TRACKER_B_NODE",
            0x4DB_E4B0,
            B_NODE_BYTES,
            t_b_node as *const () as usize,
        ),
        r(
            "TRACKER_LAYOUT",
            0x4DB_FFB0,
            LAYOUT_BYTES,
            t_layout as *const () as usize,
        ),
        r(
            "TRACKER_BARRIER_THUNK",
            0x4DC_0050,
            BARRIER_THUNK_BYTES,
            t_barrier_thunk as *const () as usize,
        ),
        r(
            "TRACKER_EMIT_COMPUTE",
            0x4DC_0070,
            EMIT_COMPUTE_BYTES,
            t_emit_compute as *const () as usize,
        ),
        r(
            "TRACKER_TEX_BARRIER",
            0x99F0,
            TEX_BARRIER_BYTES,
            t_tex_barrier as *const () as usize,
        ),
        r(
            "TRACKER_PUBLISH_B",
            0x4DB_E2F0,
            PUBLISH_B_BYTES,
            t_publish_b as *const () as usize,
        ),
    ]
}

/// The two functions the check mode wraps.
fn wraps() -> [(&'static Shadow, usize); 2] {
    [
        (&FRONT, w_front as *const () as usize),
        (&TRACK, w_track as *const () as usize),
    ]
}

fn restore(saved: &[(usize, [u8; 12])]) {
    unsafe extern "system" {
        fn VirtualProtect(addr: *mut u8, size: usize, protect: u32, old: *mut u32) -> i32;
        fn FlushInstructionCache(process: isize, addr: *const u8, size: usize) -> i32;
        fn GetCurrentProcess() -> isize;
    }
    for (at, bytes) in saved {
        let mut old = 0u32;
        // SAFETY: the same range the installer wrote, made writable for the copy and put back.
        unsafe {
            if VirtualProtect(*at as *mut u8, 12, 0x40, &mut old) != 0 {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), *at as *mut u8, 12);
                VirtualProtect(*at as *mut u8, 12, old, &mut old);
                FlushInstructionCache(GetCurrentProcess(), *at as *const u8, 12);
            }
        }
    }
}

/// Checks every site against the image at `base` (and plans the wrapped ones) without writing anything.
fn dry_run(base: usize, size: usize, mode: Mode) -> Result<(), String> {
    let image = |site: &Site| -> Result<&'static [u8], String> {
        let end = site
            .rva
            .checked_add(site.expected.len())
            .filter(|&e| e <= size);
        if end.is_none() {
            return Err(format!(
                "{}: the site at {:#x} lies outside the image",
                site.name, site.rva
            ));
        }
        // SAFETY: inside the mapped image (checked above); title code has not run yet.
        Ok(unsafe {
            std::slice::from_raw_parts((base + site.rva) as *const u8, site.expected.len())
        })
    };
    if mode == Mode::On {
        for r in replaces() {
            check_bytes(image(&r.site)?, &r.site)?;
        }
    } else {
        for (s, w) in wraps() {
            let actual = image(&s.site.site)?;
            let at = base + s.site.site.rva;
            tramp::plan(&s.site, actual, at, at + 0x1000, at + 0x2000, w)?;
        }
    }
    Ok(())
}

/// Installs the layer when `VICTORY_LAYER_TRACKER` is `1` or `check`. All or nothing.
pub(super) fn install(base: usize, size: usize) {
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    BASE.store(base, Relaxed);
    shadow::BASE.store(base, Relaxed);
    if let Err(why) = dry_run(base, size, mode) {
        eprintln!("VIctory: layer 2 (tracker) not installed, no site was touched: {why}");
        return;
    }
    COMPUTE_ALIAS_CHECKED.store(mode == Mode::On && compute_alias_dependencies(base, size), Relaxed);
    for (i, (fl, flag)) in [(GFX, &GFX_OVERFLOW_CHECKED), (COMPUTE, &COMPUTE_OVERFLOW_CHECKED)].into_iter().enumerate() {
        let (live, lazy) = if mode == Mode::On { overflow_dependencies(base, size, fl) } else { (false, false) };
        flag.store(live, Relaxed);
        OVERFLOW_LAZY_CHECKED[i].store(lazy, Relaxed);
    }
    let rvas: Vec<usize> = if mode == Mode::On {
        replaces().iter().map(|r| r.site.rva).collect()
    } else {
        wraps().iter().map(|(s, _)| s.site.site.rva).collect()
    };
    let saved: Vec<(usize, [u8; 12])> = rvas
        .iter()
        .map(|rva| {
            let mut b = [0u8; 12];
            // SAFETY: checked by the dry run.
            b.copy_from_slice(unsafe { std::slice::from_raw_parts((base + rva) as *const u8, 12) });
            (base + rva, b)
        })
        .collect();
    let mut failed = None;
    if mode == Mode::On {
        for r in replaces() {
            if let Err(why) = super::install(base, size, &r.site, r.target, super::Kind::Replace) {
                failed = Some(why);
                break;
            }
        }
    } else {
        for (s, w) in wraps() {
            if let Err(why) = shadow::install(base, size, s, w) {
                failed = Some(why);
                break;
            }
        }
    }
    if let Some(why) = failed {
        restore(&saved);
        eprintln!(
            "VIctory: layer 2 (tracker) not installed, the sites patched were put back: {why}"
        );
        return;
    }
    INSTALLED.store(if mode == Mode::On { 1 } else { 2 }, Relaxed);
    if mode == Mode::On {
        eprintln!(
            "VIctory: VICTORY_LAYER_TRACKER=1: {} functions replaced (front end, tracker, first use, emit on both lists, chain B, layout, texture barrier append); exact graphics/compute overflow checked={}/{}, lazy continuation checked={}/{}, scheduler pressure, pool slow path and resolver remain the title's",
            replaces().len(), GFX_OVERFLOW_CHECKED.load(Relaxed), COMPUTE_OVERFLOW_CHECKED.load(Relaxed),
            OVERFLOW_LAZY_CHECKED[0].load(Relaxed), OVERFLOW_LAZY_CHECKED[1].load(Relaxed)
        );
    } else {
        eprintln!(
            "VIctory: VICTORY_LAYER_TRACKER=check: {} functions wrapped (the front end and the tracker entry): the title's runs, ours runs on a scratch copy of what the call may write, and the two are compared",
            wraps().len()
        );
    }
}

/// The entry and core were installed together (or the verified check
/// wrappers were installed). Do not infer this from the requested mode.
pub(super) fn compatible_track_entry(base: usize) -> bool {
    BASE.load(Relaxed) == base && matches!(INSTALLED.load(Relaxed), 1 | 2)
}

/// The resolver's narrow state-cell leaf retains these existing original
/// graphics emit and B-publication entrypoints and their documented ABI.
/// Keep the layer's own replacement and comparison modes authoritative.
pub(super) fn resolver_native_leaves(base: usize, size: usize) -> bool {
    use super::tracker_close::read;
    if mode() != Mode::Off { return false; }
    [(0x4DBDA30usize, TRACK_CORE_BYTES), (0x4DBE2C0, EMIT_THUNK_BYTES),
        (0x4DBF3C0, EMIT_GFX_BYTES), (0x4DBE2F0, PUBLISH_B_BYTES)]
        .into_iter().all(|(rva, expected)| {
            rva.checked_add(expected.len()).is_some_and(|end| end <= size)
                && base.checked_add(rva).and_then(read::<[u8; 16]>)
                    .is_some_and(|bytes| bytes.as_slice() == expected)
        })
}

#[path = "tracker_resolver_emit.rs"]
mod resolver_emit;
pub(super) use resolver_emit::{emit_supported as resolver_emit_supported, try_emit as resolver_try_emit};

#[path = "tracker_resolver_publish.rs"]
mod resolver_publish;
pub(super) use resolver_publish::{publish_supported as resolver_publish_supported, try_publish as resolver_try_publish};
#[cfg(test)]
pub(super) use resolver_publish::try_publish_layout as resolver_try_publish_layout;

/// The summary line figures (none when the layer is not installed).
#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    let kind = INSTALLED.load(Relaxed);
    let get = |i: usize| STATS[i].load(Relaxed);
    match kind {
        1 => Some(format!(
            "layer 2 tracker coverage (cumulative): mode=1 replacement_sites={} front={} track_or_core={} first_use={} emit_or_thunk={} barrier_or_thunk={} b_node={} publish_b={} layout={}; original_full_array_flush={} original_pool_slow={} original_virtual_emit={} original_compute_alias={} compute_alias_replaced={} compute_overflow_replaced={} graphics_overflow_replaced={} overflow_lazy_continued={}; resolver_uninstrumented",
            replaces().len(),
            get(S_FRONT),
            get(S_TRACK),
            get(S_FIRST_USE),
            get(S_EMIT),
            get(S_BARRIER),
            get(S_B_NODE),
            get(S_PUBLISH_B),
            get(S_LAYOUT),
            get(S_OVERFLOW).saturating_sub(get(S_COMPUTE_OVERFLOW_REPLACED)).saturating_sub(get(S_GFX_OVERFLOW_REPLACED)),
            get(S_POOL_SLOW),
            get(S_VIRTUAL),
            get(S_COMPUTE_ALIAS),
            get(S_COMPUTE_ALIAS_REPLACED),
            get(S_COMPUTE_OVERFLOW_REPLACED),
            get(S_GFX_OVERFLOW_REPLACED),
            get(S_OVERFLOW_LAZY)
        )),
        2 => Some(format!(
            "layer 2 tracker coverage (cumulative): mode=check replacement_sites=0 wrapped_sites={} original_nested_calls={} original_top_level_calls={}; scratch comparisons: {} [skipped: {}]; {} [skipped: {}]; resolver_uninstrumented",
            wraps().len(),
            get(S_CHECK_NESTED),
            FRONT.stats.calls.load(Relaxed) + TRACK.stats.calls.load(Relaxed),
            FRONT.stats.line(),
            skip_line(0),
            TRACK.stats.line(),
            skip_line(1)
        )),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b155_overflow_retirement_requires_real_pressure_and_scheduler_phase() {
        use std::cell::RefCell;
        // The mock scheduler supplies the actual changing word. The
        // continuation never manufactures a phase or free-list credit.
        let events = RefCell::new(Vec::new());
        let word = Cell::new(0x400_0000);
        finish_overflow_pressure(
            || word.get(),
            || panic!("pressure must be skipped by original phase mask"),
            || panic!("no wait"),
            || panic!("no retirement"),
        );
        word.set(0);
        finish_overflow_pressure(
            || word.get(),
            || false,
            || panic!("no wait without pressure"),
            || panic!("no retirement without pressure"),
        );
        finish_overflow_pressure(
            || { events.borrow_mut().push("read"); word.get() },
            || { events.borrow_mut().push("pressure"); true },
            || {
                events.borrow_mut().push("wait");
                word.set(if word.get() == 0 { 0x600_0000 } else { 0x200_0000 });
            },
            || {
                assert_eq!(word.get(), 0x200_0000);
                events.borrow_mut().push("retire");
            },
        );
        assert_eq!(*events.borrow(), ["read", "pressure", "read", "wait", "read", "wait", "read", "retire"]);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn coverage09_actual_layout_entry_is_reported() {
        let installed = INSTALLED.swap(1, Relaxed);
        assert_eq!(t_layout(0x100, 0), m::layout(0x100, 0));
        assert_eq!(t_layout(0x100, 1), m::layout(0x100, 1));
        let line = summary().unwrap();
        INSTALLED.store(installed, Relaxed);
        assert!(line.contains("layout=2"), "{line}");
        assert!(line.contains("replacement_sites=12"), "{line}");
        assert!(line.contains("original_compute_alias=0"), "{line}");
        assert!(line.contains("resolver_uninstrumented"), "{line}");
    }

    #[test]
    fn every_site_has_bytes_a_plan_and_a_distinct_address() {
        let rs = replaces();
        let mut rvas: Vec<usize> = rs.iter().map(|r| r.site.rva).collect();
        rvas.sort_unstable();
        let n = rvas.len();
        rvas.dedup();
        assert_eq!(rvas.len(), n, "no two sites at one address");
        assert_eq!(n, 12);
        for r in &rs {
            assert!(r.site.expected.len() >= 12, "{}", r.site.name);
        }
        for (s, w) in wraps() {
            tramp::plan(
                &s.site,
                s.site.site.expected,
                0x1000_0000,
                0x1000_1000,
                0x1000_2000,
                w,
            )
            .unwrap_or_else(|e| panic!("{e}"));
        }
    }

    #[test]
    fn plan_merges_regions_that_touch() {
        let mut p = Plan::default();
        p.add(0x1000, 8);
        p.add(0x2000, 8);
        p.add(0x1008, 8); // adjacent: one region
        p.add(0x1004, 4); // inside
        p.add(0x1ff8, 16); // touches the second
        p.add(0x3000, 0); // nothing
        let mut v = p.regions.clone();
        v.sort_unstable();
        assert_eq!(v, vec![(0x1000, 0x10), (0x1ff8, 16)]);
    }

    #[test]
    fn the_overlay_reads_its_regions_and_refuses_other_writes() {
        let live = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA];
        let at = live.as_ptr() as usize;
        let mut ov = Overlay {
            regions: vec![(at + 2, vec![0xFF, 0xEE, 0xDD, 0xCC])],
            stray: false,
            skipped: 0,
        };
        assert_eq!(ov.r8(at), 0x11, "live memory outside the regions");
        assert_eq!(ov.r16(at + 2), 0xEEFF, "the scratch copy inside");
        ov.w16(at + 4, 0x1234);
        assert_eq!(ov.r32(at + 2), 0x1234_EEFF);
        assert_eq!(ov.r16(at + 4), 0x1234);
        assert!(!ov.stray);
        assert_eq!(live[4], 0x55, "the live bytes are never written");
        ov.w8(at + 8, 1);
        assert!(ov.stray, "a write outside the regions is noticed");
        assert_eq!(live[8], 0x99);
    }

    /// An arena standing in for the title's image and heap: `base + offset` addresses inside one allocation.
    struct Arena {
        v: Vec<u8>,
    }
    impl Arena {
        fn new() -> Arena {
            Arena {
                v: vec![0u8; 0xB00_0000 + 0x1000_0000],
            }
        }
        fn base(&self) -> usize {
            self.v.as_ptr() as usize
        }
        fn put(&mut self, off: usize, bytes: &[u8]) {
            self.v[off..off + bytes.len()].copy_from_slice(bytes);
        }
        fn p64(&mut self, off: usize, x: u64) {
            self.put(off, &x.to_le_bytes());
        }
        fn p32(&mut self, off: usize, x: u32) {
            self.put(off, &x.to_le_bytes());
        }
        fn p16(&mut self, off: usize, x: u16) {
            self.put(off, &x.to_le_bytes());
        }
    }

    /// The tests that stand an arena in for the image share the layer's base.
    static ARENA_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    const CTX: usize = 0xB10_0000;
    const POOL: usize = 0xC00_0000;
    const TABLE: usize = 0xC80_0000;

    /// A graphics (or compute) context `CTX` and `n` textures of `levels` x `array` subresources in the arena.
    fn arena_world(
        a: &mut Arena,
        thunk: usize,
        mode: u8,
        textures: &[(u8, u16, u32, u32)],
    ) -> Vec<usize> {
        let b = a.base();
        a.p64(m::RECORD_TABLE, (b + TABLE) as u64);
        a.p64(0xA94_3AB8, 64);
        for i in 0..0x23u32 {
            a.p32(m::USAGE_STATE + i as usize * 4, i);
        }
        a.p64(CTX, (b + CTX + 0x8_0000) as u64);
        a.p64(CTX + 0x8_0000 + 0x10, (b + thunk) as u64);
        a.p32(CTX + m::CTX_INDEX, 3);
        a.p32(CTX + m::CTX_EPOCH, 7);
        a.put(CTX + m::CTX_ENABLE, &[1]);
        a.put(CTX + m::CTX_MODE, &[mode]);
        a.p32(CTX + m::CTX_SLOT, 2);
        a.p64(CTX + m::CTX_POOL, (b + POOL) as u64);
        a.p32(CTX + m::CTX_POOL + 8, 0x10000);
        a.p32(CTX + m::CTX_POOL + 0x10, 0x40);
        a.p64(CTX + m::CTX_TAIL_A, (b + CTX + 0x47A38) as u64);
        a.p64(CTX + m::CTX_TAIL_B, (b + CTX + 0x47A40) as u64);
        let mut out = Vec::new();
        for (n, &(levels, array, state, epoch)) in textures.iter().enumerate() {
            let tex = 0xD00_0000 + n * 0x200;
            let rec = 0xD40_0000 + n * 0x2000;
            a.p64(TABLE + n * 8, (b + rec) as u64);
            a.p16(tex + 0x12, n as u16 + 1);
            a.p16(tex + 0x10, 0x980);
            a.p64(tex + 0x20, 0x7000_0000_0000 + n as u64);
            a.p16(tex + 0x3C, array);
            a.put(tex + 0x3E, &[2]);
            a.put(tex + 0x3F, &[1]);
            a.put(tex + 0x42, &[levels]);
            let nsub = usize::from(levels) * usize::from(array);
            a.p16(rec + 0x80, nsub as u16);
            for s in 0..nsub {
                a.p32(rec + 0x84 + (3 * nsub + s) * 8, state);
                a.p32(rec + 0x84 + (3 * nsub + s) * 8 + 4, epoch);
            }
            a.p32(rec + 0x50 + 12, epoch);
            out.push(b + tex);
        }
        out
    }

    #[test]
    fn the_planned_regions_bound_what_the_model_writes() {
        let _g = ARENA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut arena = Arena::new();
        let b = arena.base();
        BASE.store(b, Relaxed);
        let cases: [(usize, u8, [(u8, u16, u32, u32); 1], u16, m::Range); 6] = [
            (m::EMIT_GFX_THUNK, 2, [(1, 1, 5, 7)], 6, m::FULL),
            (m::EMIT_GFX_THUNK, 2, [(1, 1, 5, 6)], 6, m::FULL),
            (
                m::EMIT_GFX_THUNK,
                1,
                [(3, 2, 5, 7)],
                6,
                m::Range {
                    w0: (1 << 5) | 1,
                    w1: (1 << 5) | 2,
                    w2: (3 << 12) | 2,
                },
            ),
            (m::EMIT_GFX_THUNK, 2, [(3, 2, 5, 7)], 0x105, m::FULL),
            (m::EMIT_COMPUTE_THUNK, 2, [(2, 2, 9, 7)], 0x40 | 1, m::FULL),
            (m::EMIT_GFX_THUNK, 0, [(4, 1, 0x1C, 5)], 5, m::FULL),
        ];
        for (i, (thunk, mode, tex, usage, range)) in cases.into_iter().enumerate() {
            arena = Arena::new();
            BASE.store(arena.base(), Relaxed);
            let texs = arena_world(&mut arena, thunk, mode, &tex);
            let stats = Stats::new("T");
            let plan = plan(CTX + arena.base(), texs[0]);
            checked(
                &stats,
                plan,
                || m::front(&mut Live, CTX + arena.base(), 0, texs[0], range, usage),
                |ov| m::front(ov, CTX + arena.base(), 0, texs[0], range, usage),
                || format!("case {i}"),
                (0, 0),
            );
            let got = (
                stats.matches.load(Relaxed),
                stats.mismatches.load(Relaxed),
                stats.skipped.load(Relaxed),
            );
            assert_eq!(got, (1, 0, 0), "case {i}: (matches, mismatches, skipped)");
        }
    }

    #[test]
    fn another_thread_moving_the_pool_head_and_a_class_without_emit_are_judged() {
        let _g = ARENA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut arena = Arena::new();
        BASE.store(arena.base(), Relaxed);
        // a context of another class, a texture already in the wanted state: nothing to emit, nothing skipped
        let texs = arena_world(&mut arena, 0xDEAD00, 2, &[(1, 1, 5, 7)]);
        let ctx = CTX + arena.base();
        let stats = Stats::new("TRACKER_FRONT");
        let pool = ctx + m::CTX_POOL;
        let p = plan(ctx, texs[0]);
        checked(
            &stats,
            p,
            || {
                m::front(&mut Live, ctx, 0, texs[0], m::FULL, 5);
                // the title's chunk list head changes under a running call
                wr::<u64>(pool + 0x20, 0x198);
            },
            |ov| m::front(ov, ctx, 0, texs[0], m::FULL, 5),
            String::new,
            (0, 0),
        );
        let got = (stats.matches.load(Relaxed), stats.mismatches.load(Relaxed), stats.skipped.load(Relaxed));
        assert_eq!(got, (1, 0, 0));
        // one that has to emit is skipped, with its reason counted
        let before = SKIPS[0][R_VIRTUAL].load(Relaxed);
        let p = plan(ctx, texs[0]);
        checked(
            &stats,
            p,
            || (),
            |ov| m::front(ov, ctx, 0, texs[0], m::FULL, 6),
            String::new,
            (0, 0),
        );
        let _ = before;
        assert_eq!(stats.skipped.load(Relaxed), 1);
    }

    #[test]
    fn alias_members_are_read_as_they_were_before_the_original_moved_them() {
        let _g = ARENA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut arena = Arena::new();
        BASE.store(arena.base(), Relaxed);
        // texture 0 leaves the aliased state 0x1C; its alias group holds texture 1 (3 mips), in state 5
        let texs = arena_world(&mut arena, m::EMIT_GFX_THUNK, 0, &[(1, 1, 0x1C, 7), (3, 1, 5, 7)]);
        let b = arena.base();
        let (n0, n1) = (0xE00_0000, 0xE00_0100);
        arena.p64(0xD00_0000 + 0x30, (b + n0) as u64);
        arena.p64(n0, (b + n1) as u64 | 1);
        arena.p64(n1, 2);
        arena.p32(n1 + 0x14, 1);
        arena.p64(n1 + 0x18, texs[1] as u64);
        let ctx = CTX + b;
        let stats = Stats::new("T");
        let p = plan(ctx, texs[0]);
        checked(
            &stats,
            p,
            // the title's function: moves the member to 0x1C, then our texture to usage 5
            || m::front(&mut Live, ctx, 0, texs[0], m::FULL, 5),
            |ov| m::front(ov, ctx, 0, texs[0], m::FULL, 5),
            String::new,
            (0, 0),
        );
        let got = (stats.matches.load(Relaxed), stats.mismatches.load(Relaxed), stats.skipped.load(Relaxed));
        assert_eq!(got, (1, 0, 0), "the member's column was copied before the call");
        // the member really moved, and a barrier was made for each of its mips plus ours
        let member = 0xD40_0000 + 0x2000;
        assert_eq!(rd::<u32>(b + member + 0x84 + 3 * 3 * 8) & 0xFFFF, 0x1C);
        assert!(rd::<u32>(CTX + b + m::LIST_GFX + m::L_TEX_COUNT) >= 2);
    }

    #[test]
    fn alias_member_record_pointers_are_checked_before_reading_subresource_count() {
        let _g = ARENA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut arena = Arena::new();
        let b = arena.base();
        BASE.store(b, Relaxed);
        let texs = arena_world(
            &mut arena,
            m::EMIT_GFX_THUNK,
            0,
            &[(1, 1, 0x1C, 7), (1, 1, 5, 7)],
        );
        let group = 0xE00_0000;
        arena.p64(0xD00_0000 + 0x30, (b + group) as u64);
        arena.p64(group, 2);
        arena.p32(group + 0x14, 1);
        arena.p64(group + 0x18, texs[1] as u64);
        let ctx = CTX + b;
        assert!(plan(ctx, texs[0]).is_ok(), "a valid member record is accepted");

        for bad_record in [0, 0x8000_0000_0000] {
            arena.p64(TABLE + 8, bad_record);
            assert!(
                matches!(plan(ctx, texs[0]), Err(R_POINTER)),
                "invalid member record {bad_record:#x} must be rejected before it is read"
            );
        }
    }

    // The root emits one barrier. Two members are first uses (no barriers), so
    // their chain A nodes must both fit in the pre-call pool snapshot.
    fn alias_first_uses(change_original: bool) -> (u64, u64, u64) {
        let _g = ARENA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut arena = Arena::new();
        let b = arena.base();
        BASE.store(b, Relaxed);
        let texs = arena_world(
            &mut arena,
            m::EMIT_GFX_THUNK,
            0,
            &[(1, 1, 0x1C, 7), (4, 8, 5, 6), (4, 8, 5, 6)],
        );
        let group = 0xE00_0000;
        arena.p64(0xD00_0000 + 0x30, (b + group) as u64);
        arena.p64(group, 2);
        arena.p32(group + 0x14, 2);
        arena.p64(group + 0x18, texs[1] as u64);
        arena.p64(group + 0x20, texs[2] as u64);
        let ctx = CTX + b;
        let member_rec = b + 0xD40_0000 + 2 * 0x2000;
        let stats = Stats::new("T");
        checked(
            &stats,
            plan(ctx, texs[0]),
            || {
                m::front(&mut Live, ctx, 0, texs[0], m::FULL, 5);
                let second_node = rd::<usize>(member_rec + 2 * 8);
                assert_ne!(second_node, 0);
                assert_eq!(rd::<usize>(second_node + 8), texs[2]);
                assert_eq!(rd::<u32>(ctx + m::LIST_GFX + m::L_TEX_COUNT), 1);
                if change_original {
                    // A wrong texture pointer in the second chain node must
                    // be detected even though that node is beyond the old bound.
                    wr::<usize>(second_node + 8, texs[1]);
                }
            },
            |ov| m::front(ov, ctx, 0, texs[0], m::FULL, 5),
            String::new,
            (0, 0),
        );
        (
            stats.matches.load(Relaxed),
            stats.mismatches.load(Relaxed),
            stats.skipped.load(Relaxed),
        )
    }

    #[test]
    fn alias_first_use_nodes_are_compared() {
        assert_eq!(alias_first_uses(false), (1, 0, 0));
    }

    #[test]
    fn alias_first_use_second_node_difference_is_detected() {
        assert_eq!(alias_first_uses(true), (0, 1, 0));
    }

    // The front gate does not gate a direct call to the track model.
    // Compare the same model over live and scratch hosts, not captured
    // original instructions.
    fn direct_track_disabled_case(thunk: usize, corrupt: bool) {
        let _g = ARENA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut arena = Arena::new();
        let b = arena.base();
        BASE.store(b, Relaxed);
        let texs = arena_world(&mut arena, thunk, 2, &[(1, 1, 5, 7)]);
        arena.put(CTX + m::CTX_ENABLE, &[0]);
        let ctx = CTX + b;
        let tex = texs[0];
        let state = b + 0xD40_0000 + 0x84 + 3 * 8;
        let stats = Stats::new("TRACKER_TRACK");
        let p = plan(ctx, tex);
        assert!(checked(
            &stats, p,
            || {
                let r = m::track(&mut Live, ctx, 0, tex, m::FULL, 6, 0);
                assert_eq!(rd::<u32>(state), 6);
                if corrupt { wr::<u32>(state, 9); }
                r
            },
            |ov| m::track(ov, ctx, 0, tex, m::FULL, 6, 0),
            String::new, (0, 0),
        ));
        let got = (stats.matches.load(Relaxed), stats.mismatches.load(Relaxed), stats.skipped.load(Relaxed));
        assert_eq!(got, if corrupt { (0, 1, 0) } else { (1, 0, 0) });
    }

    #[test]
    fn direct_track_disabled_graphics_match_is_judged() {
        direct_track_disabled_case(m::EMIT_GFX_THUNK, false);
    }

    #[test]
    fn direct_track_disabled_compute_difference_is_judged() {
        direct_track_disabled_case(m::EMIT_COMPUTE_THUNK, true);
    }

    #[test]
    fn direct_track_disabled_front_gate_control() {
        let _g = ARENA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut arena = Arena::new();
        let b = arena.base();
        BASE.store(b, Relaxed);
        let texs = arena_world(&mut arena, m::EMIT_GFX_THUNK, 2, &[(1, 1, 5, 7)]);
        arena.put(CTX + m::CTX_ENABLE, &[0]);
        let ctx = CTX + b;
        let tex = texs[0];
        let p = plan_front(ctx, tex).unwrap();
        assert!(p.regions.is_empty(), "front can short-circuit without dereferencing texture");
        let stats = Stats::new("TRACKER_FRONT");
        checked(&stats, Ok(p),
            || m::front(&mut Live, ctx, 0, tex, m::FULL, 6),
            |ov| m::front(ov, ctx, 0, tex, m::FULL, 6),
            String::new, (0, 0));
        assert_eq!(stats.matches.load(Relaxed), 1);
        assert_eq!(rd::<u32>(b + 0xD40_0000 + 0x84 + 3 * 8), 5);
    }
}
