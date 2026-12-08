//! The two original close-thread resolver chain traversals.
//! The enclosing packet dispatcher retains its ownership, credit protocol,
//! recursion, enqueue and resource retirement responsibilities.
use super::{
    Mode, Site, StaticTlsInfo,
    ring_outer::fingerprint,
    shadow::{self, Shadow},
    tracker_close::{read, writable},
    tracker_model::{self as model, Range, Rect},
    batch2::{self, RangeTex},
    tramp::{Jump, ShadowSite},
};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const A_RVA: usize = 0x2474f80;
const B_RVA: usize = 0x4da9930;
const RESOLVE_NODE: usize = 0x4e3b090;
const RECORD_COUNT: usize = 0xa943ab8;
const MAX_SUBRESOURCES: usize = 2048;
const TRACK: usize = 0x4dbd6c0;
const EMIT_GFX: usize = 0x4dbe2c0;
const RECORD_B: usize = 0x4dbe2f0;
const BEGIN_FIXUP: usize = 0x36bc0;
const FINISH_FIXUP: usize = 0x4e9e100;
const CLOSE_FIXUP: usize = 0x60780;
const PUBLISH_NODE: usize = 0x4da9960;
const DEFAULT_CONTEXT: usize = 0x75defe8;
pub(super) const FIXUP_PENDING: usize = 0x75deff0;
const TLS_CONTEXT: usize = 0x12a8;
const TLS_INDEX_RVA: u32 = 0x6e08b2c;
const MAX_CHAIN: usize = 65536;
const TLS_LOAD: [u8; 9] = [0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0, 0, 0];
static BASE: AtomicUsize = AtomicUsize::new(0);
static TLS_INDEX: AtomicUsize = AtomicUsize::new(usize::MAX);
static NODE_SUPPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static STATE_SUPPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static EMIT_SUPPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PUBLISH_SUPPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static B_NODE_SUPPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static B_NODES_REPLACED: AtomicUsize = AtomicUsize::new(0);
static NODES_REPLACED: AtomicUsize = AtomicUsize::new(0);
static NODES_FALLBACK: AtomicUsize = AtomicUsize::new(0);
static STATES_REPLACED: AtomicUsize = AtomicUsize::new(0);
static EMITS_REPLACED: AtomicUsize = AtomicUsize::new(0);
static PUBLISHES_REPLACED: AtomicUsize = AtomicUsize::new(0);

static A: Shadow = Shadow::new("TRACK_RESOLVE_A", ShadowSite {
    site: Site {
        name: "TRACK_RESOLVE_A", rva: A_RVA,
        expected: &[0x41,0x56,0x56,0x57,0x53,0x48,0x83,0xec,0x28,0x48,0x85,0xc9],
    },
    insns: &[&[0x41,0x56], &[0x56], &[0x57], &[0x53]],
    jump: Jump::Near5,
});
static B: Shadow = Shadow::new("TRACK_RESOLVE_B", ShadowSite {
    site: Site {
        name: "TRACK_RESOLVE_B", rva: B_RVA,
        expected: &[0x56,0x48,0x83,0xec,0x20,0x48,0x85,0xc9,0x74,0x16,0x48,0x89],
    },
    insns: &[&[0x56], &[0x48,0x83,0xec,0x20]],
    jump: Jump::Near5,
});

// The loader rewrites both RAX TLS loads into calls to the per-register
// thunk. Verify the exact redirected instruction and thunk (including the
// actual OS TLS index) before restoring the original bytes for fingerprinting.
pub(super) fn normalize_load(code: &mut [u8], address: usize, index: u32,
                  probe: impl FnOnce(usize) -> Option<[u8; 17]>) -> bool {
    if index == 0 { return code == TLS_LOAD; }
    if code.len() != 9 || code[0] != 0xe8 || code[5..] != [0x0f,0x1f,0x40,0] {
        return false;
    }
    let rel = i32::from_le_bytes(code[1..5].try_into().unwrap());
    let Some(target) = address.checked_add(5).and_then(|p| p.checked_add_signed(rel as isize)) else {
        return false;
    };
    let Some(disp) = index.checked_mul(8) else { return false; };
    let mut expected = [0u8; 17];
    expected[..9].copy_from_slice(&TLS_LOAD);
    expected[9..12].copy_from_slice(&[0x48,0x8d,0x80]);
    expected[12..16].copy_from_slice(&disp.to_le_bytes());
    expected[16] = 0xc3;
    if probe(target) != Some(expected) { return false; }
    code.copy_from_slice(&TLS_LOAD);
    true
}

fn a_fingerprint(mut code: [u8; 0x81], address: usize, index: u32,
                 probe: impl Fn(usize) -> Option<[u8; 17]>) -> bool {
    for offset in [0x0e, 0x4c] {
        let Some(at) = address.checked_add(offset) else { return false; };
        if !normalize_load(&mut code[offset..offset+9], at, index, &probe) {
            return false;
        }
    }
    fingerprint(&code) == 0x3a45bad2d4ebb911
}

fn supported_chain(mut node: usize, next: impl Fn(usize) -> Option<usize>) -> bool {
    // Bounded read-only preflight. No callbacks or writes on a rejected
    // chain. In particular, cycles cannot turn preflight into an infinite loop.
    for _ in 0..MAX_CHAIN {
        if node == 0 { return true; }
        let Some(n) = next(node) else { return false; };
        node = n;
    }
    node == 0
}

fn walk(mut node: usize, mut visit: impl FnMut(usize), next: impl Fn(usize) -> usize) {
    while node != 0 {
        visit(node);
        // Original traversal reads the next link AFTER the child call.
        node = next(node);
    }
}

fn walk_live(base: usize, mut node: usize, phase: super::tracker_dispatch::Phase,
    mut visit: impl FnMut(usize)) {
    use super::tracker_dispatch::{resolver_scoped, resolver_step, resolver_after, resolver_end};
    if !resolver_scoped() {
        walk(node, visit, next);
        return;
    }
    // The surrounding dispatcher has already performed its admission.
    // Neither native replay nor skipping a rebound node is valid after
    // that dispatch may have emitted a fix-up or acquired credit.
    while node != 0 {
        if !resolver_step(base, phase, node) { stop_rebound_chain(); }
        visit(node);
        if !resolver_after(base, phase, node) { stop_rebound_chain(); }
        node = read::<usize>(node).unwrap_or_else(|| stop_rebound_chain());
    }
    if !resolver_end(phase) { stop_rebound_chain(); }
}

fn stop_rebound_chain() -> ! {
    eprintln!("VIctory: TRACK_RESOLVE stopped: admitted chain occurrence changed");
    std::process::abort()
}

unsafe fn with_tls_context<T>(slot: *mut usize, context: usize, f: impl FnOnce()->T) -> T {
    // The original helpers access this same thread-local cell, so an
    // exclusive Rust reference must not remain alive across their calls.
    let old = unsafe { slot.read_unaligned() };
    unsafe { slot.write_unaligned(context) };
    let result=f();
    unsafe { slot.write_unaligned(old) };
    result
}

// The enclosing A resolver binds TLS once and closes that same
// default context. A node-local reread of the global default alone
// cannot establish that it still belongs to this traversal.
#[derive(Clone,Copy)]
struct ContextBinding { default_at:usize, slot:usize, context:usize }
impl ContextBinding {
    fn current(self)->bool {
        read::<usize>(self.default_at)==Some(self.context)
            && read::<usize>(self.slot)==Some(self.context)
    }
}

fn binding_current(binding:Option<ContextBinding>)->bool {
    binding.is_none_or(ContextBinding::current)
}

fn resolve_bound_node(binding:Option<ContextBinding>,visit:impl FnOnce())->bool {
    if !binding_current(binding) {return false;}
    visit();
    binding_current(binding)
}

/// Preserve the original TLS restoration even on a refused traversal.
/// The last use of the bound context is the finish helper itself.
/// Native close may recurse and establish another pending occurrence;
/// do not freeze its live mode/epoch or inspect that context afterward.
unsafe fn resolve_in_context(slot:usize,context:usize,binding:Option<ContextBinding>,
    walk:impl FnOnce(),finish:impl FnOnce())->bool {
    unsafe {with_tls_context(slot as *mut usize,context,|| {
        if !binding_current(binding) {return false;}
        walk();
        if !binding_current(binding) {return false;}
        finish();
        true
    })}
}

fn tls_slot() -> Option<usize> {
    let index = TLS_INDEX.load(Relaxed);
    let array: usize;
    #[cfg(target_arch = "x86_64")]
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags)) };
    #[cfg(not(target_arch = "x86_64"))]
    let array = 0usize;
    if array == 0 { return None; }
    let block = read::<usize>(array.checked_add(index.checked_mul(8)?)?)?;
    if block == 0 { return None; }
    let slot = block.checked_add(TLS_CONTEXT)?;
    (writable(slot, 8) && read::<usize>(slot).is_some()).then_some(slot)
}

type Child = extern "win64" fn(usize);
fn original(site: &Shadow, node: usize) {
    let f: Child = unsafe { std::mem::transmute(site.original()) };
    f(node);
}
fn child(base: usize, rva: usize) -> Child {
    unsafe { std::mem::transmute(base + rva) }
}
fn next(node: usize) -> usize {
    // Original caller owns the live chain throughout resolution. The
    // preflight is not a new lifetime guarantee and never frees a node.
    unsafe { (node as *const usize).read_unaligned() }
}

// Chain A is ten bits per entry, unlike the nine-bit close-publication
// chain. Each entry fits in two consecutive bytes (even bit offsets).
fn packed_a(bytes: [u8; 2], index: usize) -> (u16, u32) {
    let value = (u16::from_le_bytes(bytes) >> ((index * 10) % 8)) & 0x3ff;
    (value & 0x1ff, u32::from(value >> 9))
}

#[derive(Clone, Copy)]
enum NodeRange {
    Single,
    Multi { slices: u16, levels: u8 },
}
impl NodeRange {
    fn checked(nsub: usize, fields: RangeTex) -> Option<Self> {
        if nsub == 1 { return Some(Self::Single); }
        let slices = if fields.dim == 3 { 1 } else { fields.array };
        let levels = fields.levels;
        // The original full-range normalizer truncates the packed fields.
        // Admit only shapes whose decoded rectangular iteration is exact.
        if slices == 0 || slices > 2047 || !(1..=15).contains(&levels) {
            return None;
        }
        let rect = Rect::of(Range::from_bytes(batch2::range_pack(model::FULL.to_bytes(), &fields)))?;
        if rect.first_mip != 0 || rect.first_slice != 0
            || rect.slices != u32::from(slices) || rect.mips != u32::from(levels)
            || rect.levels != u32::from(levels)
            || usize::from(slices) * usize::from(levels) > nsub {
            return None;
        }
        Some(Self::Multi { slices, levels })
    }
    fn count(self) -> usize {
        match self {
            Self::Single => 1,
            Self::Multi { slices, levels } => usize::from(slices) * usize::from(levels),
        }
    }
    fn range(self, index: usize) -> Range {
        match self {
            Self::Single => model::FULL,
            Self::Multi { slices, levels } => {
                // Original inverse for a concrete index in the first
                // plane, not the all-subresources sentinel. The full-range
                // walk visits exactly slice * levels + mip; even special
                // formats use a single-plane selection for each such index.
                let levels16 = u16::from(levels);
                let i = index as u16;
                Range { w0: (i / levels16) << 5 | (i % levels16),
                    w1: 0x21, w2: (levels16 << 12) | slices }
            }
        }
    }
}

trait Fixup {
    fn pending(&mut self) -> bool;
    fn track(&mut self, usage: u16, flag: u32, range: Range, probe: bool) -> bool;
    fn begin(&mut self);
    fn entry_current(&self) -> bool { true }
}
fn resolve_entries(shape: NodeRange, mut entry: impl FnMut(usize) -> (u16, u32), host: &mut impl Fixup) -> bool {
    for i in 0..shape.count() {
        let (usage, flag) = entry(i);
        if usage == 0 && !matches!(shape, NodeRange::Single) { continue; }
        let range = shape.range(i);
        if !host.pending() {
            let needed=host.track(usage, flag, range, true);
            if !host.entry_current() {return false;}
            if !needed { continue; }
            host.begin();
            if !host.entry_current() {return false;}
        }
        host.track(usage, flag, range, false);
        if !host.entry_current() {return false;}
    }
    true
}

struct NodePlan {
    texture: usize,
    payload: usize,
    context: usize,
    shape: NodeRange,
    geometry: Option<[u8;5]>,
}
fn geometry_fields([lo,hi,dim,format,_,_,levels]:[u8;7])->[u8;5] {
    [lo,hi,dim,format,levels]
}
fn plan_node(base: usize, node: usize, binding:Option<ContextBinding>) -> Option<NodePlan> {
    let count = read::<usize>(base.checked_add(RECORD_COUNT)?)?;
    let table = read::<usize>(base.checked_add(model::RECORD_TABLE)?)?;
    let context = match binding {
        Some(binding)=>binding.context,
        None=>read::<usize>(base.checked_add(DEFAULT_CONTEXT)?)?,
    };
    if read::<u8>(base.checked_add(FIXUP_PENDING)?).is_none() { return None; }
    plan_layout(node, table, count, context)
}
fn plan_layout(node: usize, table: usize, count: usize, context: usize) -> Option<NodePlan> {
    if context == 0 { return None; }
    let texture = read::<usize>(node.checked_add(8)?)?;
    if texture == 0 { return None; }
    let id = usize::from(read::<u16>(texture.checked_add(0x12)?)?);
    if id == 0 || id > count || table == 0 { return None; }
    let record = read::<usize>(table.checked_add((id - 1).checked_mul(8)?)?)?;
    if record == 0 { return None; }
    let nsub = usize::from(read::<u16>(record.checked_add(0x80)?)?);
    if nsub == 0 || nsub > MAX_SUBRESOURCES { return None; }
    let (shape,geometry) = if nsub == 1 { (NodeRange::Single,None) } else {
        let geometry=read::<[u8; 7]>(texture.checked_add(0x3c)?)?;
        let [lo, hi, dim, format, _, _, levels] = geometry;
        (NodeRange::checked(nsub, RangeTex { array: u16::from_le_bytes([lo, hi]), dim, format, levels })?,Some(geometry_fields(geometry)))
    };
    let payload = node.checked_add(0x10)?;
    // The original caller owns this writable arena until resolution
    // returns. Verify the entire packed extent before any tracker call.
    if !writable(payload, (nsub * 10).div_ceil(8)) { return None; }
    Some(NodePlan { texture, payload, context, shape, geometry })
}

// The ordinary tracker core emits before writing the state word, then
// re-reads mode to decide whether to record B. Keep that exact order
// and never call the whole tracker after an emitted transition.
struct StateStep {
    cell: usize,
    owner: StateCellOwner,
    old: u32,
    new: u32,
    normalized: u32,
    range: Range,
    need: bool,
}
#[derive(Clone, Copy)]
struct StateCellOwner {
    texture_id: u16,
    record: usize,
    nsub: usize,
    column: usize,
    index: usize,
    epoch: u32,
}
impl StateCellOwner {
    // The emitter may change mode, but it must not rebind the state
    // column whose pre-transition word we are about to replace.
    fn current(self, default:usize, count:usize, table:usize, ctx:usize,
        texture:usize, cell:usize, old:u32) -> bool {
        if default!=ctx || table==0 || self.texture_id==0
            || usize::from(self.texture_id)>count {return false;}
        texture.checked_add(0x12).and_then(read::<u16>)==Some(self.texture_id)
            && table.checked_add((usize::from(self.texture_id)-1)*8).and_then(read::<usize>)==Some(self.record)
            && self.record.checked_add(0x80).and_then(read::<u16>)==Some(self.nsub as u16)
            && ctx.checked_add(model::CTX_INDEX).and_then(read::<u32>)==Some(self.column as u32)
            && ctx.checked_add(model::CTX_EPOCH).and_then(read::<u32>)==Some(self.epoch)
            && self.record.checked_add(0x84+(self.column*self.nsub+self.index)*8)==Some(cell)
            && read::<[u32;2]>(cell)==Some([old,self.epoch])
            && writable(cell,4)
    }
}
trait StateEffects {
    fn emit(&mut self, old: u32, new: u32, range: Range);
    fn current(&self, step:&StateStep)->bool;
    fn store(&mut self, cell: usize, new: u32);
    fn mode(&self) -> u8;
    fn publish(&mut self, usage: u32, range: Range);
}
impl StateStep {
    fn run(self, probe: bool, effects: &mut impl StateEffects) -> Option<bool> {
        if !self.need || probe { return Some(self.need); }
        effects.emit(self.old, self.new, self.range);
        // A barrier may already have been emitted. Never replay the
        // original tracker or store into a rebound column on failure.
        if !effects.current(&self) {return None;}
        effects.store(self.cell, self.new);
        if effects.mode() == 2 {
            effects.publish(self.normalized, self.range);
        }
        Some(true)
    }
}

fn state_step(base: usize, ctx: usize, tex: usize, range: Range,
    usage: u16, flag: u32) -> Option<StateStep> {
    let default = read::<usize>(base.checked_add(DEFAULT_CONTEXT)?)?;
    let count = read::<usize>(base.checked_add(RECORD_COUNT)?)?;
    let table = read::<usize>(base.checked_add(model::RECORD_TABLE)?)?;
    state_step_layout(base, default, count, table, base.checked_add(model::USAGE_STATE)?,
        ctx, tex, range, usage, flag)
}

fn state_step_layout(base: usize, default: usize, count: usize, table: usize,
    usage_table: usize, ctx: usize, tex: usize, range: Range,
    usage: u16, flag: u32) -> Option<StateStep> {
    // Only the existing default graphics context is supported. The
    // original core remains responsible for arbitrary virtual classes.
    if ctx == 0 || default != ctx || flag > 1 || usage > 0x1ff || usage & 0x3f > 0x22 {
        return None;
    }
    let vtable = read::<usize>(ctx)?;
    if vtable == 0 || read::<usize>(vtable.checked_add(0x10)?)?
        != base.checked_add(model::EMIT_GFX_THUNK)? { return None; }
    let mode = read::<u8>(ctx.checked_add(model::CTX_MODE)?)?;
    let idx = read::<u32>(ctx.checked_add(model::CTX_INDEX)?)? as usize;
    let epoch = read::<u32>(ctx.checked_add(model::CTX_EPOCH)?)?;
    if mode > 2 || idx >= 12 { return None; }
    let id = usize::from(read::<u16>(tex.checked_add(0x12)?)?);
    if id == 0 || id > count || table == 0 { return None; }
    let record = read::<usize>(table.checked_add((id-1)*8)?)?;
    if record == 0 { return None; }
    let nsub = usize::from(read::<u16>(record.checked_add(0x80)?)?);
    if nsub == 0 || nsub > MAX_SUBRESOURCES { return None; }
    let flags = read::<u16>(tex.checked_add(0x10)?)?;
    let [lo, hi, dim, format, _, _, levels] = read::<[u8; 7]>(tex.checked_add(0x3c)?)?;
    let (index, range, pm) = model::resolver_one_range(nsub, flags,
        RangeTex { array: u16::from_le_bytes([lo,hi]), dim, format, levels }, range)?;
    let cell = record.checked_add(0x84)?.checked_add((idx*nsub + index)*8)?;
    let [old, state_epoch] = read::<[u32;2]>(cell)?;
    // An unknown column, or an alias exit which can change other
    // records recursively, remains on the original tracker.
    if state_epoch != epoch || old & 0xffff == 0x1c || !writable(cell, 4) { return None; }
    let usage_table = read::<[u32;35]>(usage_table)?;
    let (need, new, normalized) = model::resolver_one_state(mode, old, usage,
        flag as u8, pm, |id| usage_table[id as usize]);
    Some(StateStep { cell, owner:StateCellOwner {texture_id:id as u16,record,nsub,
        column:idx,index,epoch}, old, new, normalized, range, need })
}

struct NativeStateEffects { base: usize, context: usize, texture: usize, node:usize, binding:Option<ContextBinding> }
impl StateEffects for NativeStateEffects {
    fn emit(&mut self, old: u32, new: u32, range: Range) {
        if EMIT_SUPPORTED.load(Relaxed)
            && super::layer_tracker::resolver_try_emit(self.context, self.texture, old, new, range) {
            EMITS_REPLACED.fetch_add(1, Relaxed);
            return;
        }
        // Same checked entry and list-relative signature as t_emit_gfx.
        let f: extern "win64" fn(usize, usize, u32, u32, *const u8) =
            unsafe { std::mem::transmute(self.base + EMIT_GFX) };
        f(self.context + model::LIST_GFX, self.texture, old, new, range.to_bytes().as_ptr());
    }
    fn store(&mut self, cell: usize, new: u32) {
        unsafe { (cell as *mut u32).write_unaligned(new); }
    }
    fn current(&self, step:&StateStep)->bool {
        if !binding_current(self.binding) || !super::tracker_dispatch::resolver_after(self.base,
            super::tracker_dispatch::Phase::Resolve,self.node) {return false;}
        let Some(default)=read::<usize>(self.base+DEFAULT_CONTEXT) else {return false;};
        let Some(count)=read::<usize>(self.base+RECORD_COUNT) else {return false;};
        let Some(table)=read::<usize>(self.base+model::RECORD_TABLE) else {return false;};
        step.owner.current(default,count,table,self.context,self.texture,step.cell,step.old)
    }
    fn mode(&self) -> u8 {
        unsafe { ((self.context + model::CTX_MODE) as *const u8).read_volatile() }
    }
    fn publish(&mut self, usage: u32, range: Range) {
        // The barrier and state write have already happened. Admission
        // is against the live post-emission context; fallback is ONLY
        // the original B leaf, never replay of the preceding state step.
        if PUBLISH_SUPPORTED.load(Relaxed)
            && super::layer_tracker::resolver_try_publish(self.base,self.context,self.texture,range,usage) {
            PUBLISHES_REPLACED.fetch_add(1, Relaxed);
            return;
        }
        let f: extern "win64" fn(usize, usize, *const u8, u32) =
            unsafe { std::mem::transmute(self.base + RECORD_B) };
        f(self.context, self.texture, range.to_bytes().as_ptr(), usage);
    }
}

struct LiveFixup { base: usize, context: usize, texture: usize, node:usize, geometry:Option<[u8;5]>,
    binding:Option<ContextBinding> }
impl Fixup for LiveFixup {
    fn pending(&mut self) -> bool {
        // Re-read after each callback. Begin or recursive fix-up activity
        // may have changed this byte since the previous transition.
        unsafe { ((self.base + FIXUP_PENDING) as *const u8).read_volatile() == 1 }
    }
    fn track(&mut self, usage: u16, flag: u32, range: Range, probe: bool) -> bool {
        if STATE_SUPPORTED.load(Relaxed) && super::tracker_dispatch::resolver_scoped() {
            if let Some(step) = state_step(self.base, self.context, self.texture, range, usage, flag) {
                let mut effects = NativeStateEffects {
                    base: self.base, context: self.context, texture: self.texture, node:self.node,
                    binding:self.binding,
                };
                STATES_REPLACED.fetch_add(1, Relaxed);
                return step.run(probe, &mut effects).unwrap_or_else(||stop_rebound_chain());
            }
        }
        type Track = extern "win64" fn(usize, u32, usize, *const u8, usize, usize) -> u32;
        let f: Track = unsafe { std::mem::transmute(self.base + TRACK) };
        let bytes = range.to_bytes();
        f(self.context, flag, self.texture, bytes.as_ptr(), usize::from(usage), usize::from(probe)) as u8 != 0
    }
    fn begin(&mut self) { child(self.base, BEGIN_FIXUP)(self.context); }
    fn entry_current(&self)->bool {
        // Standalone compatibility hook retains original ownership
        // assumptions. A sealed dispatch must not keep using its old
        // packed range shape after any recursive child returns.
        if !super::tracker_dispatch::resolver_scoped() {return true;}
        binding_current(self.binding)
            && super::tracker_dispatch::resolver_after(self.base,super::tracker_dispatch::Phase::Resolve,self.node)
            && read::<usize>(self.base+DEFAULT_CONTEXT)==Some(self.context)
            && self.geometry.is_none_or(|geometry|
                self.texture.checked_add(0x3c).and_then(read::<[u8;7]>).map(geometry_fields)==Some(geometry))
    }
}
fn resolve_node(base: usize, node: usize, binding:Option<ContextBinding>) {
    let plan = NODE_SUPPORTED.load(Relaxed).then(|| plan_node(base, node,binding)).flatten();
    let Some(plan) = plan else {
        NODES_FALLBACK.fetch_add(1, Relaxed);
        child(base, RESOLVE_NODE)(node);
        return;
    };
    let mut host = LiveFixup { base, context: plan.context, texture: plan.texture, node, geometry:plan.geometry,binding };
    if !resolve_entries(plan.shape, |i| {
        // Keep the original live read order under the caller's arena
        // ownership, without retaining a Rust reference across callbacks.
        let at = plan.payload + i * 10 / 8;
        let bytes = unsafe { (at as *const [u8; 2]).read_unaligned() };
        packed_a(bytes, i)
    }, &mut host) {stop_rebound_chain();}
    NODES_REPLACED.fetch_add(1, Relaxed);
}

// The original finish clears pending before calling the close helper.
// That helper can recursively dispatch and establish a new pending
// state; never clear the byte a second time when it returns.
unsafe fn finish_pending(pending: *mut u8, close: impl FnOnce()) {
    if unsafe { pending.read_volatile() } == 1 {
        unsafe { pending.write_volatile(0) };
        close();
    }
}
fn finish_fixup(base: usize, context: usize) {
    if NODE_SUPPORTED.load(Relaxed) {
        unsafe {
            finish_pending((base + FIXUP_PENDING) as *mut u8, || child(base, CLOSE_FIXUP)(context));
        }
    } else {
        child(base, FINISH_FIXUP)(context);
    }
}
fn node_dependencies(base: usize, size: usize) -> bool {
    fn check<const N: usize>(base: usize, size: usize, rva: usize, hash: u64) -> bool {
        rva.checked_add(N).is_some_and(|end| end <= size)
            && base.checked_add(rva).and_then(read::<[u8; N]>)
                .is_some_and(|bytes| fingerprint(&bytes) == hash)
    }
    size >= model::RECORD_TABLE + 8
        && check::<0x357>(base, size, RESOLVE_NODE, 0x21d7750eb3486461)
        && check::<0x3d>(base, size, 0x4e3b3f0, 0xf3663bec974ae34f)
        && check::<0xaf>(base, size, 0x4dbe210, 0x444d9916bc2dbe8e)
        && check::<0xfb>(base, size, 0x4da9b70, 0x849d435a747aa758)
        && check::<0xee>(base, size, BEGIN_FIXUP, 0x494b9081d52ff557)
        && check::<0x16>(base, size, FINISH_FIXUP, 0x14718f41487ead7a)
        && check::<0x37>(base, size, CLOSE_FIXUP, 0x46f506f059b59639)
        && (super::layer_tracker::compatible_track_entry(base)
            || check::<0x3c>(base, size, TRACK, 0xddef365da8022b1d))
}

extern "win64" fn resolve_a(head: usize) {
    let base = BASE.load(Relaxed);
    let stats = &A.stats;
    stats.calls.fetch_add(1, Relaxed);
    if super::tracker_dispatch::original_chain_scope() {
        stats.skip(); original(&A, head); return;
    }
    if head == 0 {
        match read::<u8>(base + FIXUP_PENDING) {
            Some(1) => {},
            Some(_) => {
                if !super::tracker_dispatch::resolver_end(super::tracker_dispatch::Phase::Resolve) {
                    stop_rebound_chain();
                }
                stats.matches.fetch_add(1, Relaxed); return;
            },
            None => { stats.skip(); original(&A, head); return; },
        }
    }
    let Some(context) = read::<usize>(base + DEFAULT_CONTEXT).filter(|&x| x != 0) else {
        stats.skip(); original(&A, head); return;
    };
    let Some(slot) = tls_slot().filter(|_| super::tracker_dispatch::resolver_scoped()
        || supported_chain(head, read::<usize>)) else {
        stats.skip(); original(&A, head); return;
    };
    if NODE_SUPPORTED.load(Relaxed) && !writable(base + FIXUP_PENDING, 1) {
        stats.skip(); original(&A, head); return;
    }
    // No fallback after mutation: fix-up close can recursively enqueue
    // packets. Retain its original callback and caller-owned ordering.
    let binding=super::tracker_dispatch::resolver_scoped().then_some(ContextBinding {
        default_at:base+DEFAULT_CONTEXT,slot,context,
    });
    if !unsafe {
        resolve_in_context(slot,context,binding,|| {
            walk_live(base,head,super::tracker_dispatch::Phase::Resolve,|node| {
                // Also covers the original-node fallback, which has no
                // checked per-entry continuation of its own.
                if !resolve_bound_node(binding,||resolve_node(base,node,binding)) {
                    stop_rebound_chain();
                }
            });
        },||finish_fixup(base,context))
    } {stop_rebound_chain();}
    stats.matches.fetch_add(1, Relaxed);
}

extern "win64" fn resolve_b(head: usize) {
    B.stats.calls.fetch_add(1, Relaxed);
    if super::tracker_dispatch::original_chain_scope() {
        B.stats.skip(); original(&B, head); return;
    }
    if !super::tracker_dispatch::resolver_scoped() && !supported_chain(head, read::<usize>) {
        B.stats.skip(); original(&B, head); return;
    }
    let base = BASE.load(Relaxed);
    let publish = child(base, PUBLISH_NODE);
    walk_live(base, head, super::tracker_dispatch::Phase::Publish, |node| {
        if B_NODE_SUPPORTED.load(Relaxed)
            && super::tracker_dispatch::resolver_scoped() {
            if super::tracker_close::resolver_try_publish_node(base,node) {
                B_NODES_REPLACED.fetch_add(1,Relaxed);
                return;
            }
            if !super::tracker_dispatch::resolver_after(base,
                super::tracker_dispatch::Phase::Publish,node) {stop_rebound_chain();}
        }
        publish(node);
    });
    B.stats.matches.fetch_add(1, Relaxed);
}

pub(super) fn install(base: usize, size: usize, tls: Option<StaticTlsInfo>) {
    if base == 0 || base.checked_add(size).is_none() || size <= FIXUP_PENDING {
        return;
    }
    BASE.store(base, Relaxed);
    if Mode::of(A.name) == Mode::On {
        if let Some(t) = tls.filter(|t| t.index_rva == TLS_INDEX_RVA && t.block_size >= TLS_CONTEXT + 8) {
            if read::<[u8; 0x81]>(base + A_RVA).is_some_and(|code|
                a_fingerprint(code, base + A_RVA, t.index, read::<[u8; 17]>)) {
                TLS_INDEX.store(t.index as usize, Relaxed);
                let node_ok = node_dependencies(base, size);
                NODE_SUPPORTED.store(node_ok, Relaxed);
                STATE_SUPPORTED.store(node_ok && super::layer_tracker::resolver_native_leaves(base, size), Relaxed);
                EMIT_SUPPORTED.store(STATE_SUPPORTED.load(Relaxed)
                    && super::layer_tracker::resolver_emit_supported(base,size), Relaxed);
                PUBLISH_SUPPORTED.store(STATE_SUPPORTED.load(Relaxed)
                    && super::layer_tracker::resolver_publish_supported(base,size), Relaxed);
                if !node_ok {
                    eprintln!("VIctory: TRACK_RESOLVE_A node dependencies mismatched; retaining original node resolver");
                }
                let _ = shadow::install_replacement(base, size, &A, resolve_a as *const () as usize);
            } else { eprintln!("VIctory: TRACK_RESOLVE_A fingerprint mismatch; original retained"); }
        } else { eprintln!("VIctory: TRACK_RESOLVE_A TLS metadata unavailable; original retained"); }
    }
    if Mode::of(B.name) == Mode::On {
        if read::<[u8; 0x26]>(base + B_RVA).is_some_and(|code| fingerprint(&code) == 0x1c1ff5ff23e45b9a) {
            B_NODE_SUPPORTED.store(super::tracker_close::resolver_publish_supported(base,size),Relaxed);
            let _ = shadow::install_replacement(base, size, &B, resolve_b as *const () as usize);
        } else { eprintln!("VIctory: TRACK_RESOLVE_B fingerprint mismatch; original retained"); }
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    let mut lines: Vec<_> = [&A,&B].into_iter().filter(|s| s.stats.installed.load(Relaxed))
        .map(|s| format!("{} replaced={} fallback={}", s.name,
            s.stats.matches.load(Relaxed), s.stats.skipped.load(Relaxed))).collect();
    if A.stats.installed.load(Relaxed) {
        lines.push(format!("TRACK_RESOLVE_A nodes replaced={} fallback={} sealed_state_steps={} sealed_emits={} sealed_b_publishes={}",
            NODES_REPLACED.load(Relaxed), NODES_FALLBACK.load(Relaxed), STATES_REPLACED.load(Relaxed),
            EMITS_REPLACED.load(Relaxed), PUBLISHES_REPLACED.load(Relaxed)));
    }
    if B.stats.installed.load(Relaxed) {
        lines.push(format!("TRACK_RESOLVE_B sealed_nodes_published={}", B_NODES_REPLACED.load(Relaxed)));
    }
    (!lines.is_empty()).then(|| lines.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    #[test]
    fn b150_packed_a_matches_ten_bit_fields() {
        let values = [0x200u16, 0x1ff, 0x355, 0x0a9, 0x3ff, 0, 0x201, 0x142];
        let mut bytes = [0u8; 10];
        for (i, value) in values.into_iter().enumerate() {
            for bit in 0..10 {
                let at = i * 10 + bit;
                bytes[at / 8] |= (((value >> bit) & 1) as u8) << (at % 8);
            }
        }
        for (i, value) in values.into_iter().enumerate() {
            let at = i * 10 / 8;
            assert_eq!(packed_a([bytes[at], bytes[at+1]], i), (value & 0x1ff, u32::from(value >> 9)));
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Event { Pending, Probe(u16, u32, Range), Begin, Record(u16, u32, Range) }
    #[derive(Default)]
    struct Fixture { pending: bool, events: Vec<Event> }
    impl Fixup for Fixture {
        fn pending(&mut self) -> bool { self.events.push(Event::Pending); self.pending }
        fn track(&mut self, usage: u16, flag: u32, range: Range, probe: bool) -> bool {
            self.events.push(if probe { Event::Probe(usage, flag, range) } else { Event::Record(usage, flag, range) });
            usage == 2
        }
        fn begin(&mut self) { self.events.push(Event::Begin); self.pending = true; }
    }

    #[test]
    fn b150_resolver_records_only_after_required_fixup_begin() {
        let shape = NodeRange::checked(4, RangeTex { array: 2, dim: 2, levels: 2, format: 0x14 }).unwrap();
        let mut host = Fixture::default();
        resolve_entries(shape, |i| [(0,1),(1,0),(2,1),(3,0)][i], &mut host);
        use Event::*;
        assert_eq!(host.events, vec![Pending, Probe(1,0,shape.range(1)),
            Pending, Probe(2,1,shape.range(2)), Begin, Record(2,1,shape.range(2)),
            Pending, Record(3,0,shape.range(3))]);
        // A pre-existing fixup skips the probe even for usage zero on a
        // single-subresource record, with the original full sentinel.
        host.events.clear();
        resolve_entries(NodeRange::Single, |_| (0,1), &mut host);
        assert_eq!(host.events, vec![Pending, Record(0,1,model::FULL)]);
        host.pending = false;
        host.events.clear();
        resolve_entries(NodeRange::Single, |_| (0,1), &mut host);
        assert_eq!(host.events, vec![Pending, Probe(0,1,model::FULL)]);
    }

    #[test]
    fn b202_resolver_stops_after_rebound_callback_before_next_entry() {
        struct Rebound { phase:usize, calls:usize, pending:bool }
        impl Fixup for Rebound {
            fn pending(&mut self)->bool {self.pending}
            fn track(&mut self,_:u16,_:u32,_:Range,_:bool)->bool {
                self.calls+=1; true
            }
            fn begin(&mut self) {self.calls+=1;self.pending=true;}
            fn entry_current(&self)->bool {self.calls!=self.phase}
        }
        let shape=NodeRange::checked(4,RangeTex {array:2,dim:2,levels:2,format:1}).unwrap();
        for phase in 1..=3 {
            let mut host=Rebound {phase,calls:0,pending:false};
            let mut reads=0;
            assert!(!resolve_entries(shape,|_|{reads+=1;(2,0)},&mut host));
            assert_eq!(reads,1);
            assert_eq!(host.calls,phase);
        }
        let mut host=Rebound {phase:0,calls:0,pending:false};
        assert!(resolve_entries(shape,|_|(2,0),&mut host));
        assert_eq!(host.calls,6);
    }

    #[derive(Debug, PartialEq, Eq)]
    enum StateEvent {
        Probe, Begin, Record, Emit(u32,u32,Range), Store(usize,u32), Publish(u32,Range),
    }
    struct StateFixture {
        ctx: Vec<u8>,
        _vtable: Box<[usize;3]>,
        tex: [u8;0x44],
        record: Vec<u8>,
        nsub: usize,
        index: usize,
        pending: bool,
        change_on_begin: bool,
        change_on_emit: bool,
        rebind_on_emit: bool,
        events: Vec<StateEvent>,
    }
    const FIXTURE_BASE: usize = 0x100000;
    impl StateFixture {
        fn new(nsub: usize, index: usize) -> Self {
            let vtable = Box::new([0, 0, FIXTURE_BASE + model::EMIT_GFX_THUNK]);
            let mut ctx = vec![0; model::CTX_MODE+1];
            ctx[..8].copy_from_slice(&(vtable.as_ptr() as usize).to_le_bytes());
            ctx[model::CTX_INDEX..model::CTX_INDEX+4].copy_from_slice(&3u32.to_le_bytes());
            ctx[model::CTX_EPOCH..model::CTX_EPOCH+4].copy_from_slice(&7u32.to_le_bytes());
            ctx[model::CTX_MODE] = 1;
            let mut tex = [0;0x44];
            tex[0x10..0x12].copy_from_slice(&0x980u16.to_le_bytes());
            tex[0x12..0x14].copy_from_slice(&1u16.to_le_bytes());
            tex[0x3c..0x3e].copy_from_slice(&(if nsub == 1 {1u16} else {2u16}).to_le_bytes());
            tex[0x3e] = 2;
            tex[0x3f] = 1;
            tex[0x42] = if nsub == 1 {1} else {2};
            let mut record = vec![0; 0x84 + 12*nsub*8];
            record[0x80..0x82].copy_from_slice(&(nsub as u16).to_le_bytes());
            for i in 0..nsub {
                let at = 0x84 + (3*nsub+i)*8;
                record[at..at+4].copy_from_slice(&5u32.to_le_bytes());
                record[at+4..at+8].copy_from_slice(&7u32.to_le_bytes());
            }
            Self { ctx, _vtable:vtable, tex, record, nsub, index, pending:false,
                change_on_begin:false, change_on_emit:false, rebind_on_emit:false, events:vec![] }
        }
        fn offset(&self) -> usize { 0x84 + (3*self.nsub+self.index)*8 }
        fn state(&self) -> u32 {
            u32::from_le_bytes(self.record[self.offset()..self.offset()+4].try_into().unwrap())
        }
        fn set_state(&mut self, value: u32) {
            let at = self.offset();
            self.record[at..at+4].copy_from_slice(&value.to_le_bytes());
        }
        fn plan(&self, range: Range, usage: u16, flag: u32) -> Option<StateStep> {
            let ctx = self.ctx.as_ptr() as usize;
            let table = [self.record.as_ptr() as usize];
            let usages: [u32;35] = std::array::from_fn(|i| i as u32);
            state_step_layout(FIXTURE_BASE, ctx, 1, table.as_ptr() as usize,
                usages.as_ptr() as usize, ctx, self.tex.as_ptr() as usize, range, usage, flag)
        }
    }
    impl StateEffects for StateFixture {
        fn emit(&mut self, old: u32, new: u32, range: Range) {
            assert_eq!(self.state(), old, "native emitter observes pre-transition state");
            self.events.push(StateEvent::Emit(old,new,range));
            if self.change_on_emit { self.ctx[model::CTX_MODE] = 2; }
            if self.rebind_on_emit {
                self.ctx[model::CTX_EPOCH..model::CTX_EPOCH+4].copy_from_slice(&8u32.to_le_bytes());
            }
        }
        fn current(&self, step:&StateStep)->bool {
            let ctx=self.ctx.as_ptr() as usize;
            let table=[self.record.as_ptr() as usize];
            step.owner.current(ctx,1,table.as_ptr() as usize,ctx,self.tex.as_ptr() as usize,step.cell,step.old)
        }
        fn store(&mut self, cell: usize, new: u32) {
            assert_eq!(cell, self.record.as_ptr() as usize+self.offset());
            self.set_state(new);
            self.events.push(StateEvent::Store(self.index,new));
        }
        fn mode(&self) -> u8 { self.ctx[model::CTX_MODE] }
        fn publish(&mut self, usage: u32, range: Range) {
            assert!(matches!(self.events.last(), Some(StateEvent::Store(..))));
            self.events.push(StateEvent::Publish(usage,range));
        }
    }
    impl Fixup for StateFixture {
        fn pending(&mut self) -> bool { self.pending }
        fn track(&mut self, usage: u16, flag: u32, range: Range, probe: bool) -> bool {
            self.events.push(if probe {StateEvent::Probe} else {StateEvent::Record});
            self.plan(range,usage,flag).expect("admitted state leaf").run(probe,self).unwrap()
        }
        fn begin(&mut self) {
            self.events.push(StateEvent::Begin);
            self.pending = true;
            if self.change_on_begin {
                self.set_state(8);
                self.ctx[model::CTX_MODE] = 0;
            }
        }
    }

    #[test]
    fn b194_state_leaf_reprobes_live_column_and_publishes_after_native_emit_and_store() {
        use StateEvent::*;
        let mut f = StateFixture::new(1,0);
        f.change_on_begin = true;
        f.change_on_emit = true;
        let before = f.record.clone();
        assert_eq!(f.plan(model::FULL,0x104,0).unwrap().run(true,&mut f),Some(true));
        assert_eq!(f.record,before);
        assert!(f.events.is_empty());
        resolve_entries(NodeRange::Single, |_| (0x104,0), &mut f);
        assert_eq!(f.events, [Probe,Begin,Record,
            Emit(8,0x10000002,model::FULL),Store(0,0x10000002),Publish(0x102,model::FULL)]);
        let mut expected = before;
        let at = f.offset();
        expected[at..at+4].copy_from_slice(&0x10000002u32.to_le_bytes());
        assert_eq!(f.record,expected, "only state word of default context changes");
    }

    #[test]
    fn b194_state_leaf_exact_concrete_range_and_pre_mutation_refusals() {
        use StateEvent::*;
        let mut f = StateFixture::new(4,3);
        let range = Range {w0:0x21,w1:0x21,w2:0x2002};
        let one = Range {w0:0x21,w1:0x21,w2:0x2000};
        let before = f.record.clone();
        assert_eq!(f.plan(range,5,0).unwrap().run(true,&mut f),Some(false));
        assert_eq!(f.plan(range,5,0).unwrap().run(false,&mut f),Some(false));
        assert_eq!(f.record,before);
        assert!(f.events.is_empty());
        assert_eq!(f.plan(range,5,1).unwrap().run(false,&mut f),Some(true));
        assert_eq!(f.events,[Emit(5,5,one),Store(3,5)]);
        assert_eq!(f.record,before);
        for bad in [model::FULL, Range {w1:0x22,..range},
            Range {w2:0xf002,..range}, Range {w0:0x41,..range}] {
            assert!(f.plan(bad,5,0).is_none());
        }
        assert!(f.plan(range,0x23,0).is_none());
        assert!(f.plan(range,5,2).is_none());
        f.ctx[model::CTX_MODE] = 3;
        assert!(f.plan(range,5,0).is_none());
        f.ctx[model::CTX_MODE] = 1;
        f.set_state(0x1c);
        assert!(f.plan(range,5,0).is_none());
        f.set_state(5);
        let at = f.offset()+4;
        f.record[at..at+4].copy_from_slice(&6u32.to_le_bytes());
        let stale = f.record.clone();
        assert!(f.plan(range,5,0).is_none());
        assert_eq!(f.record,stale);
    }

    #[test]
    fn b201_state_leaf_refuses_rebound_column_after_emit_before_store() {
        let mut f=StateFixture::new(1,0);
        f.rebind_on_emit=true;
        f.change_on_emit=true;
        let before=f.record.clone();
        let step=f.plan(model::FULL,0x104,0).unwrap();
        assert_eq!(step.run(false,&mut f),None);
        assert_eq!(f.record,before);
        assert_eq!(f.events.len(),1);
        assert!(matches!(f.events[0],StateEvent::Emit(..)));
        let mut f=StateFixture::new(4,3);
        let range=Range {w0:0x21,w1:0x21,w2:0x2002};
        let step=f.plan(range,5,1).unwrap();
        assert!(f.current(&step));
        let ctx=f.ctx.as_ptr() as usize;
        let tex=f.tex.as_ptr() as usize;
        let other=f.record.clone();
        let rebound=[other.as_ptr() as usize];
        assert!(!step.owner.current(ctx,1,rebound.as_ptr() as usize,ctx,tex,step.cell,step.old));
        let moved=[f.record.as_ptr() as usize];
        assert!(step.owner.current(ctx,1,moved.as_ptr() as usize,ctx,tex,step.cell,step.old));
        f.set_state(9);
        assert!(!f.current(&step));
        f.set_state(5);
        f.ctx[model::CTX_INDEX..model::CTX_INDEX+4].copy_from_slice(&2u32.to_le_bytes());
        assert!(!f.current(&step));
    }

    #[test]
    fn b150_resolver_inverse_preserves_exact_array_mip_and_plane_fields() {
        for format in [0,0x14,0x28,0x37,0x76,0xff] {
            let fields = RangeTex { array: 3, dim: 2, levels: 4, format };
            let shape = NodeRange::checked(12, fields).unwrap();
            assert_eq!(shape.count(), 12);
            for i in 0..12 {
                assert_eq!(shape.range(i), Range { w0: ((i / 4) * 32 + i % 4) as u16, w1: 0x21, w2: 0x4003 });
            }
            assert!(NodeRange::checked(11, fields).is_none());
            assert!(NodeRange::checked(12, RangeTex { levels: 0, ..fields }).is_none());
            assert!(NodeRange::checked(12, RangeTex { levels: 16, ..fields }).is_none());
            assert!(NodeRange::checked(12, RangeTex { array: 0, ..fields }).is_none());
            let volume = NodeRange::checked(4, RangeTex { dim: 3, ..fields }).unwrap();
            assert_eq!(volume.count(), 4);
            assert_eq!(volume.range(3), Range { w0: 3, w1: 0x21, w2: 0x4001 });
        }
    }

    #[test]
    fn b150_resolver_preflight_refuses_invalid_record_without_mutation() {
        let mut texture = [0u8; 0x44];
        texture[0x12..0x14].copy_from_slice(&1u16.to_le_bytes());
        texture[0x3c..0x3e].copy_from_slice(&2u16.to_le_bytes());
        texture[0x3e] = 2;
        texture[0x42] = 2;
        let mut record = [0u8; 0x82];
        record[0x80..].copy_from_slice(&4u16.to_le_bytes());
        let table = [record.as_ptr() as usize];
        let mut node = [0u8; 24];
        node[8..16].copy_from_slice(&(texture.as_ptr() as usize).to_le_bytes());
        node[16..21].fill(0xff);
        let at = node.as_ptr() as usize;
        let tab = table.as_ptr() as usize;
        let plan = plan_layout(at, tab, 1, 42).unwrap();
        assert_eq!(plan.shape.count(), 4);
        assert_eq!(plan.payload, at + 16);
        assert_eq!(plan.texture, texture.as_ptr() as usize);
        assert_eq!(plan.geometry,Some([2,0,2,0,2]));
        let before = node;
        assert!(plan_layout(at, tab, 0, 42).is_none());
        assert!(plan_layout(at, tab, 1, 0).is_none());
        assert!(plan_layout(at, 0, 1, 42).is_none());
        record[0x80..].copy_from_slice(&3u16.to_le_bytes());
        assert!(plan_layout(at, tab, 1, 42).is_none());
        assert_eq!(node, before);
    }

    #[test]
    fn b150_fixup_finish_clears_before_recursive_close_only_once() {
        let pending = Cell::new(1u8);
        let count = Cell::new(0);
        unsafe {
            finish_pending(pending.as_ptr(), || {
                assert_eq!(pending.get(), 0);
                finish_pending(pending.as_ptr(), || panic!("recursive close without pending"));
                count.set(count.get()+1);
                pending.set(1);
            });
        }
        assert_eq!(pending.get(), 1);
        assert_eq!(count.get(), 1);
        pending.set(2);
        unsafe { finish_pending(pending.as_ptr(), || panic!("non-one flag closed")); }
        assert_eq!(pending.get(), 2);
    }

    #[test]
    fn resolver_chain_refuses_cycle_or_unreadable_link() {
        assert!(!supported_chain(1, |_| Some(1)));
        assert!(!supported_chain(1, |_| None));
        assert!(supported_chain(1, |n| Some(if n == 1 { 2 } else { 0 })));
    }
    #[test]
    fn resolver_walk_reads_next_after_callback() {
        let link = Cell::new(2);
        let seen = RefCell::new(Vec::new());
        walk(1, |n| { seen.borrow_mut().push(n); if n == 1 { link.set(3); } },
             |n| if n == 1 { link.get() } else { 0 });
        assert_eq!(*seen.borrow(), vec![1,3]);
    }
    #[test]
    fn resolver_context_restored_after_recursive_finish() {
        let slot = Cell::new(19usize);
        let p = slot.as_ptr();
        unsafe { with_tls_context(p, 42, || {
            assert_eq!(slot.get(), 42);
            with_tls_context(p, 73, || assert_eq!(slot.get(), 73));
            assert_eq!(slot.get(), 42);
        }); }
        assert_eq!(slot.get(), 19);
    }
    #[test]
    fn b208_resolver_binds_default_and_tls_through_pending_and_final_finish() {
        let default=Cell::new(42usize);
        let tls=Cell::new(19usize);
        let pending=Cell::new(1u8);
        let binding=Some(ContextBinding {default_at:default.as_ptr() as usize,
            slot:tls.as_ptr() as usize,context:42});
        let closes=Cell::new(0);
        // The pending-only route has no A nodes to establish identity.
        // Its actual close runs with the bound TLS; a nested resolver
        // restores it and may publish another pending occurrence.
        assert!(unsafe {resolve_in_context(tls.as_ptr() as usize,42,binding,||{},|| {
            finish_pending(pending.as_ptr(),|| {
                assert!(binding_current(binding));
                assert_eq!(pending.get(),0);
                with_tls_context(tls.as_ptr(),73,||assert_eq!(tls.get(),73));
                assert!(binding_current(binding));
                closes.set(closes.get()+1);
                pending.set(1);
            });
        })});
        assert_eq!((tls.get(),pending.get(),closes.get()),(19,1,1));
        // A stale default at entry, or a rebound context/TLS after A,
        // cannot clear pending or close the captured old context.
        for case in 0..3 {
            default.set(if case==0 {73} else {42});
            let walks=Cell::new(0);
            assert!(!unsafe {resolve_in_context(tls.as_ptr() as usize,42,binding,|| {
                walks.set(walks.get()+1);
                if case==1 {default.set(73);}
                if case==2 {tls.set(73);}
            },||panic!("stale binding closed"))});
            assert_eq!(walks.get(),usize::from(case!=0));
            assert_eq!((tls.get(),pending.get(),closes.get()),(19,1,1));
        }
        // A native node fallback may return with a different binding.
        // Reject before another native node receives a mixed context.
        default.set(42);tls.set(42);
        assert!(resolve_bound_node(binding,||unsafe {
            with_tls_context(tls.as_ptr(),73,||assert_eq!(tls.get(),73));
        }));
        assert!(!resolve_bound_node(binding,||default.set(73)));
        assert!(!resolve_bound_node(binding,||panic!("rebound node visited")));
        // Unscoped original compatibility is unchanged.
        assert!(resolve_bound_node(None,||{}));
        assert!(unsafe {resolve_in_context(tls.as_ptr() as usize,42,None,||{},||{})});
    }
    #[test]
    fn resolver_normalizes_only_exact_loader_thunk() {
        let mut code = [0xe8,0xfb,0,0,0,0x0f,0x1f,0x40,0];
        let mut thunk = [0u8;17];
        thunk[..9].copy_from_slice(&TLS_LOAD);
        thunk[9..12].copy_from_slice(&[0x48,0x8d,0x80]);
        thunk[12..16].copy_from_slice(&56u32.to_le_bytes());
        thunk[16] = 0xc3;
        assert!(!normalize_load(&mut code, 0x1000, 8, |_| Some(thunk)));
        assert!(normalize_load(&mut code, 0x1000, 7, |at| {
            assert_eq!(at, 0x1100); Some(thunk)
        }));
        assert_eq!(code, TLS_LOAD);
    }
}
