//! Close-thread tracker state publication and invalidation. The original
//! resolver retains ordering, packet ownership, fix-up-list creation and
//! texture-record reclamation. All replacements are guarded independently.
use super::{
    Mode, Site, batch2,
    shadow::{self, Shadow},
    snap,
    tracker_model::{self as model, Range, Rect},
    tramp::{Jump, ShadowSite},
};
use std::collections::HashSet;
use std::mem::{MaybeUninit, size_of};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};

const RECORD_COUNT: usize = 0xA943AB8;
const DEFAULT_CONTEXT: usize = 0x75DEFE8;
const MAX_NODES: usize = 65536;
const MAX_SUBRESOURCES: usize = 2048;
const MAX_CONTEXTS: usize = 12;

struct Entry {
    site: Shadow,
    span: usize,
    hash: u64,
    mode: AtomicU8,
    replaced: AtomicU64,
    fallback: AtomicU64,
}
impl Entry {
    const fn new(
        name: &'static str,
        rva: usize,
        expected: &'static [u8],
        insns: &'static [&'static [u8]],
        span: usize,
        hash: u64,
    ) -> Self {
        Self {
            site: Shadow::new(
                name,
                ShadowSite {
                    site: Site {
                        name,
                        rva,
                        expected,
                    },
                    insns,
                    jump: Jump::Near5,
                },
            ),
            span,
            hash,
            mode: AtomicU8::new(0),
            replaced: AtomicU64::new(0),
            fallback: AtomicU64::new(0),
        }
    }
}
static INVALIDATE_PACKETS: Entry = Entry::new(
    "TRACK_CLOSE_PACKETS",
    0x1533190,
    &[
        0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x85, 0xc9, 0x74, 0x22,
    ],
    &[&[0x56], &[0x57], &[0x53], &[0x48, 0x83, 0xec, 0x20]],
    0x36,
    0x6eab7bc7d66c14aa,
);
static INVALIDATE_CHAINS: Entry = Entry::new(
    "TRACK_CLOSE_CHAINS",
    0x15331D0,
    &[
        0xf7, 0xd2, 0x89, 0xc8, 0x4d, 0x85, 0xc0, 0x74, 0x22, 0x48, 0x8b, 0x0d,
    ],
    &[&[0xf7, 0xd2], &[0x89, 0xc8], &[0x4d, 0x85, 0xc0]],
    0x53,
    0xee49b7c36b57481b,
);
static PUBLISH_NODE: Entry = Entry::new(
    "TRACK_CLOSE_PUBLISH_NODE",
    0x4DA9960,
    &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    ],
    &[&[0x41, 0x57], &[0x41, 0x56], &[0x41, 0x55]],
    0x194,
    0x75d5433495a6ecd5,
);
static PUBLISH_RANGE: Entry = Entry::new(
    "TRACK_CLOSE_PUBLISH_RANGE",
    0x4DA9C70,
    &[
        0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x89,
    ],
    &[&[0x41, 0x57], &[0x41, 0x56], &[0x56]],
    0x142,
    0x2f579ef8a130dc98,
);
static BASE: AtomicUsize = AtomicUsize::new(0);

// A read probe avoids dereferencing an unreadable address in preflight.
// Successful probes do not confer ownership: the original close-thread
// caller must keep the packet, chain and record allocation live, exactly
// as for the original function.
unsafe extern "system" {
    fn GetCurrentProcess() -> isize;
    fn ReadProcessMemory(
        process: isize,
        from: *const u8,
        to: *mut u8,
        size: usize,
        got: *mut usize,
    ) -> i32;
    fn VirtualQuery(address: *const u8, info: *mut BasicInfo, len: usize) -> usize;
}
#[repr(C)]
struct BasicInfo {
    base: usize,
    allocation_base: usize,
    allocation_protect: u32,
    partition: u16,
    pad: u16,
    size: usize,
    state: u32,
    protect: u32,
    kind: u32,
    pad2: u32,
}
const _: () = assert!(size_of::<BasicInfo>() == 48);

pub(super) fn read<T: Copy>(at: usize) -> Option<T> {
    let len = size_of::<T>();
    if at == 0 || at.checked_add(len).is_none() {
        return None;
    }
    let mut out = MaybeUninit::<T>::uninit();
    let mut got = 0;
    // SAFETY: output has exactly len bytes. Only integer/byte arrays are
    // used as T; every bit pattern is valid for these private callers.
    unsafe {
        (ReadProcessMemory(
            GetCurrentProcess(),
            at as *const u8,
            out.as_mut_ptr().cast(),
            len,
            &mut got,
        ) != 0
            && got == len)
            .then(|| out.assume_init())
    }
}
fn read_bytes(at: usize, len: usize) -> Option<Vec<u8>> {
    at.checked_add(len)?;
    let mut bytes = vec![0u8; len];
    let mut got = 0;
    // SAFETY: exact length output, integer byte representation.
    (unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            at as *const u8,
            bytes.as_mut_ptr(),
            len,
            &mut got,
        )
    } != 0
        && got == len)
        .then_some(bytes)
}
pub(super) fn writable(at: usize, len: usize) -> bool {
    let Some(end) = at.checked_add(len) else {
        return false;
    };
    if at == 0 {
        return false;
    }
    let mut pos = at;
    while pos < end {
        let mut info = MaybeUninit::<BasicInfo>::uninit();
        // SAFETY: the buffer holds the Win64 MEMORY_BASIC_INFORMATION layout.
        if unsafe { VirtualQuery(pos as *const u8, info.as_mut_ptr(), size_of::<BasicInfo>()) }
            != size_of::<BasicInfo>()
        {
            return false;
        }
        let info = unsafe { info.assume_init() };
        if info.state != 0x1000
            || info.protect & 0x100 != 0
            || !matches!(info.protect & 0xff, 0x04 | 0x08 | 0x40 | 0x80)
            || info.base > pos
        {
            return false;
        }
        let Some(next) = info.base.checked_add(info.size) else {
            return false;
        };
        if next <= pos {
            return false;
        }
        pos = next;
    }
    true
}

#[derive(Clone, Copy)]
struct Table {
    ptr: usize,
    count: usize,
}
impl Table {
    fn global(base: usize) -> Option<Self> {
        let ptr = read(base.checked_add(model::RECORD_TABLE)?)?;
        let count = read(base.checked_add(RECORD_COUNT)?)?;
        Some(Self { ptr, count })
    }
    fn record(self, tex: usize) -> Option<usize> {
        let id = usize::from(read::<u16>(tex.checked_add(0x12)?)?);
        if tex == 0 || id == 0 || id > self.count || self.ptr == 0 {
            return None;
        }
        let rec: usize = read(self.ptr.checked_add((id - 1).checked_mul(8)?)?)?;
        (rec != 0).then_some(rec)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Write {
    at: usize,
    value: u32,
}
#[derive(Default)]
struct Plan {
    writes: Vec<Write>,
    // Compare the entire selected column, including untouched cells.
    // For invalidation, compare only the context's epoch slots; other
    // contexts may legitimately write their own slots concurrently.
    column: Option<(usize, usize)>,
}

fn append_chain(
    table: Table,
    idx: usize,
    epoch: u32,
    mut node: usize,
    plan: &mut Plan,
) -> Option<()> {
    if idx >= MAX_CONTEXTS {
        return None;
    }
    let mut seen = HashSet::new();
    while node != 0 {
        if !seen.insert(node) || plan.writes.len() >= MAX_NODES {
            return None;
        }
        let [next, tex] = read::<[usize; 2]>(node)?;
        let rec = table.record(tex)?;
        let at = rec.checked_add(0x50 + idx * 4)?;
        if !writable(at, 4) {
            return None;
        }
        plan.writes.push(Write { at, value: !epoch });
        node = next;
    }
    Some(())
}
fn plan_chains(table: Table, idx: u32, epoch: u32, a: usize, b: usize) -> Option<Plan> {
    let mut plan = Plan::default();
    append_chain(table, idx as usize, epoch, a, &mut plan)?;
    append_chain(table, idx as usize, epoch, b, &mut plan)?;
    Some(plan)
}
fn plan_packets(table: Table, mut packet: usize, idx: u32, epoch: u32) -> Option<Plan> {
    let mut plan = Plan::default();
    let mut seen = HashSet::new();
    while packet != 0 {
        if !seen.insert(packet) || seen.len() > MAX_NODES {
            return None;
        }
        let [a, b] = read::<[usize; 2]>(packet.checked_add(0x50)?)?;
        append_chain(table, idx as usize, epoch, a, &mut plan)?;
        append_chain(table, idx as usize, epoch, b, &mut plan)?;
        packet = read(packet.checked_add(0x70)?)?;
    }
    Some(plan)
}

fn texture_range(tex: usize, range: Range) -> Option<Range> {
    if range.w2 <= 0xEFFF {
        return Some(range);
    }
    let [lo, hi, dim, format, _, _, levels] = read::<[u8; 7]>(tex.checked_add(0x3C)?)?;
    let fields = batch2::RangeTex {
        array: u16::from_le_bytes([lo, hi]),
        dim,
        format,
        levels,
    };
    Some(Range::from_bytes(batch2::range_pack(
        range.to_bytes(),
        &fields,
    )))
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Column {
    base: usize,
    nsub: usize,
}
impl Column {
    fn of(table: Table, tex: usize, idx: u32) -> Option<Self> {
        if idx as usize >= MAX_CONTEXTS {
            return None;
        }
        let rec = table.record(tex)?;
        let nsub = usize::from(read::<u16>(rec.checked_add(0x80)?)?);
        if nsub == 0 || nsub > MAX_SUBRESOURCES {
            return None;
        }
        let base = rec.checked_add(0x84 + nsub * idx as usize * 8)?;
        if !writable(base, nsub * 8) {
            return None;
        }
        Some(Self { base, nsub })
    }
    fn writes(&self, idx: usize, value: u32, epoch: u32, plan: &mut Plan) -> Option<()> {
        if idx >= self.nsub {
            return None;
        }
        let at = self.base.checked_add(idx * 8)?;
        plan.writes.push(Write { at, value });
        plan.writes.push(Write {
            at: at + 4,
            value: epoch,
        });
        Some(())
    }
}
fn state(usage_table: usize, usage: u16) -> Option<u32> {
    let entry = read::<u32>(usage_table.checked_add(usize::from(usage & 0x3f) * 4)?)?;
    Some(model::state_word(u32::from(usage), entry))
}

fn rect_indices(rect: Rect, nsub: usize) -> Option<Vec<usize>> {
    if rect.levels == 0 || rect.first_mip.checked_add(rect.mips)? > rect.levels {
        return None;
    }
    let mut result = Vec::new();
    let end = rect.first_slice.checked_add(rect.slices)?;
    for s in rect.first_slice..end {
        for m in rect.first_mip..rect.first_mip + rect.mips {
            let i = s.checked_mul(rect.levels)?.checked_add(m)? as usize;
            if i >= nsub {
                return None;
            }
            result.push(i);
        }
    }
    Some(result)
}
fn plan_range(
    table: Table,
    usage_table: usize,
    idx: u32,
    epoch: u32,
    tex: usize,
    range: usize,
    usage: u16,
) -> Option<Plan> {
    let col = Column::of(table, tex, idx)?;
    let value = state(usage_table, usage)?;
    let mut plan = Plan {
        writes: Vec::new(),
        column: Some((col.base, col.nsub * 8)),
    };
    if col.nsub == 1 {
        // Original one-subresource branch never dereferences the range.
        col.writes(0, value, epoch, &mut plan)?;
        return Some(plan);
    }
    let range = texture_range(tex, Range::from_bytes(read(range)?))?;
    if range.w1 < 0x20 {
        return Some(plan);
    }
    for i in rect_indices(Rect::of(range)?, col.nsub)? {
        col.writes(i, value, epoch, &mut plan)?;
    }
    Some(plan)
}
fn packed_usage(bytes: &[u8], index: usize) -> Option<u16> {
    let bit = index.checked_mul(9)?;
    let p = bit / 8;
    let val = u16::from_le_bytes([*bytes.get(p)?, *bytes.get(p + 1)?]);
    Some((val >> (bit % 8)) & 0x1ff)
}
fn plan_node(table: Table, usage_table: usize, default: usize, node: usize) -> Option<Plan> {
    if default == 0 || node == 0 {
        return None;
    }
    let tex: usize = read(node.checked_add(8)?)?;
    let idx = read(default.checked_add(model::CTX_INDEX)?)?;
    let epoch = read(default.checked_add(model::CTX_EPOCH)?)?;
    let col = Column::of(table, tex, idx)?;
    let mut plan = Plan {
        writes: Vec::new(),
        column: Some((col.base, col.nsub * 8)),
    };
    let indices = if col.nsub == 1 {
        vec![0]
    } else {
        // The original maps each packed index back to a one-subresource
        // rectangle. Restrict the bypass to matching non-plane-expanded
        // columns where that inverse is exact.
        let range = texture_range(tex, model::FULL)?;
        if range.w1 < 0x20 || range.w1 & 0xf == 0 {
            return Some(plan);
        }
        let rect = Rect::of(range)?;
        if rect.first_mip != 0
            || rect.first_slice != 0
            || rect.mips != rect.levels
            || rect.mips.checked_mul(rect.slices)? as usize != col.nsub
        {
            return None;
        }
        rect_indices(rect, col.nsub)?
    };
    let len = (col.nsub * 9 + 7) / 8;
    let bytes = read_bytes(node.checked_add(0x10)?, len)?;
    for i in indices {
        let usage = packed_usage(&bytes, i)?;
        if usage != 0 {
            col.writes(i, state(usage_table, usage)?, epoch, &mut plan)?;
        }
    }
    Some(plan)
}

// The sealed B resolver may use the already checked publication model
// without installing a second hook. Keep the original/check switches
// authoritative; never bypass their diagnostics or a patched child.
fn publication_dependencies(mut check: impl FnMut(usize, usize, u64) -> bool) -> bool {
    [
        (PUBLISH_NODE.site.site.site.rva, PUBLISH_NODE.span, PUBLISH_NODE.hash),
        (0x4DBE210, 0xAF, 0x444d9916bc2dbe8e),
        (0x4DA9B40, 0x2A, 0x2cb924678990c7b2),
        (0x4DA9B70, 0xFB, 0x849d435a747aa758),
        (0x4DA9B00, 0x31, 0xfc4aeeb97b087e27),
        (PUBLISH_RANGE.site.site.site.rva, PUBLISH_RANGE.span, PUBLISH_RANGE.hash),
    ].into_iter().all(|(at, len, hash)| check(at,len,hash))
}

pub(super) fn resolver_publish_supported(base: usize, size: usize) -> bool {
    if Mode::of(PUBLISH_NODE.site.name)!=Mode::Off
        || Mode::of(PUBLISH_RANGE.site.name)!=Mode::Off || Mode::of("RANGE_PACK")!=Mode::Off
        || base==0 || base.checked_add(size).is_none() || size<model::RECORD_TABLE+8 {
        return false;
    }
    publication_dependencies(|at,len,hash| {
        at.checked_add(len).is_some_and(|end| end<=size)
            && base.checked_add(at).and_then(|address| read_bytes(address,len))
                .is_some_and(|bytes| super::ring_outer::fingerprint(&bytes)==hash)
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct PublicationColumn {
    default: usize,
    texture: usize,
    id: u16,
    index: u32,
    epoch: u32,
    column: Column,
    geometry: Option<[u8;5]>,
}
impl PublicationColumn {
    fn capture(table: Table, default: usize, node: usize) -> Option<Self> {
        if default==0 || node==0 {return None;}
        let texture=read::<usize>(node.checked_add(8)?)?;
        let id=read::<u16>(texture.checked_add(0x12)?)?;
        let index=read(default.checked_add(model::CTX_INDEX)?)?;
        let epoch=read(default.checked_add(model::CTX_EPOCH)?)?;
        let column=Column::of(table,texture,index)?;
        let geometry=if column.nsub==1 {None} else {
            let [lo,hi,dim,format,_,_,levels]=read::<[u8;7]>(texture.checked_add(0x3c)?)?;
            Some([lo,hi,dim,format,levels])
        };
        Some(Self {default,texture,id,index,epoch,column,geometry})
    }
    fn matches_plan(self, plan:&Plan)->bool {
        plan.column==Some((self.column.base,self.column.nsub*8))
            && plan.writes.chunks_exact(2).remainder().is_empty()
            && plan.writes.chunks_exact(2).all(|pair| {
                pair[0].at.checked_sub(self.column.base).is_some_and(|offset|
                    offset%8==0 && offset/8<self.column.nsub)
                    && pair[0].at.checked_add(4)==Some(pair[1].at)
                    && pair[1].value==self.epoch
            })
    }
}

/// True means the complete callback-free model has already published.
/// False permits the original child only while the scoped receipt still
/// names this occurrence. No native fallback after a publication store.
pub(super) fn resolver_try_publish_node(base:usize,node:usize)->bool {
    use super::tracker_dispatch::{resolver_after,Phase};
    if !super::tracker_dispatch::resolver_scoped()
        || super::tracker_dispatch::original_chain_scope()
        || !resolver_after(base,Phase::Publish,node) {return false;}
    let capture=|| PublicationColumn::capture(Table::global(base)?,read(base+DEFAULT_CONTEXT)?,node);
    publish_checked(capture, |owner| Table::global(base).and_then(|table|
        plan_node(table,base+model::USAGE_STATE,owner.default,node)),
        || resolver_after(base,Phase::Publish,node))
}

fn publish_checked(capture:impl Fn()->Option<PublicationColumn>,
    make_plan:impl FnOnce(PublicationColumn)->Option<Plan>, current:impl Fn()->bool)->bool {
    let Some(owner)=capture() else {return false;};
    let Some(plan)=make_plan(owner) else {return false;};
    if !owner.matches_plan(&plan) || capture()!=Some(owner)
        || !current() {return false;}
    for w in plan.writes {
        unsafe {(w.at as *mut u32).write_unaligned(w.value)};
    }
    true
}

fn execute(entry: &Entry, plan: Option<Plan>, original: impl FnOnce()) {
    match (entry.mode.load(Relaxed), plan) {
        (1, Some(plan)) => {
            // The original caller owns live records and their context
            // columns. The complete plan is checked before any mutation.
            for w in plan.writes {
                unsafe { (w.at as *mut u32).write_unaligned(w.value) };
            }
            entry.replaced.fetch_add(1, Relaxed);
        }
        (2, Some(plan)) => {
            let regions: Vec<_> = match plan.column {
                Some(region) => vec![region],
                None => plan.writes.iter().map(|w| (w.at, 4)).collect(),
            };
            snap::shadow_snap(
                &entry.site.stats,
                &regions,
                original,
                |scratch, _| {
                    if let Some((base, _)) = plan.column {
                        for w in plan.writes {
                            snap::put_u32(&mut scratch[0], w.at - base, w.value);
                        }
                    } else {
                        for (bytes, w) in scratch.iter_mut().zip(plan.writes) {
                            snap::put_u32(bytes, 0, w.value);
                        }
                    }
                    snap::Expect::WrittenOnly
                },
                || "close-thread state cells".to_string(),
            );
        }
        (mode, _) => {
            entry.fallback.fetch_add(1, Relaxed);
            if mode == 2 {
                entry.site.stats.calls.fetch_add(1, Relaxed);
                entry.site.stats.skip();
            }
            original();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn put16(bytes: &mut [u8], at: usize, v: u16) {
        bytes[at..at + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn put32(bytes: &mut [u8], at: usize, v: u32) {
        bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put_ptr(bytes: &mut [u8], at: usize, v: usize) {
        bytes[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }
    fn word(bytes: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    }
    fn texture(id: u16, mips: u8, arrays: u16) -> [u8; 0x43] {
        let mut tex = [0; 0x43];
        put16(&mut tex, 0x12, id);
        put16(&mut tex, 0x3c, arrays);
        tex[0x3e] = 2;
        tex[0x42] = mips;
        tex
    }
    fn usage_table() -> [u32; 64] {
        std::array::from_fn(|i| i as u32 + 0x100)
    }
    fn apply(plan: Plan) {
        for w in plan.writes {
            unsafe { (w.at as *mut u32).write_unaligned(w.value) };
        }
    }
    #[test]
    fn tracker_close39_packet_chains_invalidate_only_selected_epoch_in_order() {
        let tex1 = texture(1, 1, 1);
        let tex2 = texture(2, 1, 1);
        let mut rec1 = [0x55u8; 0x100];
        let mut rec2 = [0x66u8; 0x100];
        let table = [rec1.as_mut_ptr() as usize, rec2.as_mut_ptr() as usize];
        let t = Table {
            ptr: table.as_ptr() as usize,
            count: 2,
        };
        let a2 = [0, tex2.as_ptr() as usize];
        let a1 = [a2.as_ptr() as usize, tex1.as_ptr() as usize];
        let b1 = [0, tex1.as_ptr() as usize];
        let mut packet1 = [0; 0x78];
        let mut packet2 = [0; 0x78];
        put_ptr(&mut packet1, 0x50, a1.as_ptr() as usize);
        put_ptr(&mut packet1, 0x58, b1.as_ptr() as usize);
        put_ptr(&mut packet1, 0x70, packet2.as_ptr() as usize);
        put_ptr(&mut packet2, 0x50, a2.as_ptr() as usize);
        let plan = plan_packets(t, packet1.as_ptr() as usize, 3, 0x12345678).unwrap();
        assert_eq!(
            plan.writes.iter().map(|w| w.at).collect::<Vec<_>>(),
            [
                table[0] + 0x5c,
                table[1] + 0x5c,
                table[0] + 0x5c,
                table[1] + 0x5c
            ]
        );
        assert_eq!(
            plan_chains(t, 3, 0x12345678, a1.as_ptr() as usize, b1.as_ptr() as usize)
                .unwrap()
                .writes,
            plan.writes[..3]
        );
        apply(plan);
        assert_eq!(word(&rec1, 0x5c), !0x12345678);
        assert_eq!(word(&rec2, 0x5c), !0x12345678);
        assert_eq!(word(&rec1, 0x58), 0x55555555);
        assert_eq!(word(&rec1, 0x60), 0x55555555);
        assert_eq!(word(&rec2, 0x60), 0x66666666);
    }
    #[test]
    fn tracker_close39_bad_later_node_never_partially_invalidates() {
        let tex = texture(1, 1, 1);
        let bad = texture(2, 1, 1);
        let mut rec = [0x22; 0x100];
        let table = [rec.as_mut_ptr() as usize];
        let t = Table {
            ptr: table.as_ptr() as usize,
            count: 1,
        };
        let invalid = [0, bad.as_ptr() as usize];
        let first = [invalid.as_ptr() as usize, tex.as_ptr() as usize];
        assert!(plan_chains(t, 0, 42, first.as_ptr() as usize, 0).is_none());
        assert!(plan_chains(t, 12, 42, 0, 0).is_none());
        assert_eq!(rec, [0x22; 0x100]);
        let mut cycle = [0usize, tex.as_ptr() as usize];
        cycle[0] = cycle.as_ptr() as usize;
        assert!(plan_chains(t, 0, 42, cycle.as_ptr() as usize, 0).is_none());
        assert!(plan_chains(t, 0, 42, 1, 0).is_none());
        assert!(plan_chains(t, 0, 42, 0, 0).unwrap().writes.is_empty());
    }
    #[test]
    fn tracker_close39_single_subresource_does_not_read_range_and_preserves_other_columns() {
        let tex = texture(1, 1, 1);
        let mut rec = [0xa5u8; 0x100];
        put16(&mut rec, 0x80, 1);
        let records = [rec.as_mut_ptr() as usize];
        let table = Table {
            ptr: records.as_ptr() as usize,
            count: 1,
        };
        let usage = usage_table();
        let p = plan_range(
            table,
            usage.as_ptr() as usize,
            2,
            9,
            tex.as_ptr() as usize,
            0,
            0x141,
        )
        .unwrap();
        assert_eq!(
            p.writes,
            [
                Write {
                    at: records[0] + 0x94,
                    value: 0x20000101
                },
                Write {
                    at: records[0] + 0x98,
                    value: 9
                }
            ]
        );
        apply(p);
        assert_eq!(word(&rec, 0x94), 0x20000101);
        assert_eq!(word(&rec, 0x98), 9);
        assert_eq!(word(&rec, 0x90), 0xa5a5a5a5);
        assert_eq!(word(&rec, 0x9c), 0xa5a5a5a5);
    }
    #[test]
    fn tracker_close39_multi_range_exact_columns_and_bounds() {
        let tex = texture(1, 3, 2);
        let mut rec = vec![0x99u8; 0x84 + 12 * 6 * 8];
        put16(&mut rec, 0x80, 6);
        let records = [rec.as_mut_ptr() as usize];
        let table = Table {
            ptr: records.as_ptr() as usize,
            count: 1,
        };
        let usage = usage_table();
        // slice 1, mips 1 and 2 => subresources 4 and 5.
        let r = Range {
            w0: 0x21,
            w1: 0x22,
            w2: 0x3002,
        }
        .to_bytes();
        let p = plan_range(
            table,
            usage.as_ptr() as usize,
            1,
            99,
            tex.as_ptr() as usize,
            r.as_ptr() as usize,
            0x102,
        )
        .unwrap();
        assert_eq!(
            p.writes
                .iter()
                .map(|w| w.at - records[0])
                .collect::<Vec<_>>(),
            [0xd4, 0xd8, 0xdc, 0xe0]
        );
        assert!(p.writes.iter().step_by(2).all(|w| w.value == 0x10000102));
        apply(p);
        assert_eq!(word(&rec, 0xd0), 0x99999999);
        assert_eq!(word(&rec, 0xd4), 0x10000102);
        assert_eq!(word(&rec, 0xd8), 99);
        let r = Range {
            w0: 0x41,
            w1: 0x22,
            w2: 0x3002,
        }
        .to_bytes();
        assert!(
            plan_range(
                table,
                usage.as_ptr() as usize,
                1,
                99,
                tex.as_ptr() as usize,
                r.as_ptr() as usize,
                1
            )
            .is_none()
        );
    }
    #[test]
    fn tracker_close39_packed_node_state_publication_skips_zero_usage() {
        let tex = texture(1, 3, 2);
        let mut rec = vec![0x33u8; 0x84 + 12 * 6 * 8];
        put16(&mut rec, 0x80, 6);
        let records = [rec.as_mut_ptr() as usize];
        let table = Table {
            ptr: records.as_ptr() as usize,
            count: 1,
        };
        let usage = usage_table();
        let mut default = vec![0; model::CTX_EPOCH + 4];
        put32(&mut default, model::CTX_INDEX, 1);
        put32(&mut default, model::CTX_EPOCH, 0x89);
        let mut node = [0u8; 0x10 + 7];
        put_ptr(&mut node, 8, tex.as_ptr() as usize);
        let states = [0x81u16, 0, 0x142, 0, 0x103, 0x44];
        // Independently encode each bit, including cross-byte boundaries.
        for (i, u) in states.into_iter().enumerate() {
            for b in 0..9 {
                if u & (1 << b) != 0 {
                    let at = i * 9 + b;
                    node[0x10 + at / 8] |= 1 << (at % 8);
                }
            }
        }
        let p = plan_node(
            table,
            usage.as_ptr() as usize,
            default.as_ptr() as usize,
            node.as_ptr() as usize,
        )
        .unwrap();
        assert_eq!(p.writes.len(), 8);
        apply(p);
        let start = 0x84 + 6 * 8;
        for (i, v) in [
            0x30000101, 0x33333333, 0x20000102, 0x33333333, 0x10000103, 0x104,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(word(&rec, start + i * 8), v);
            assert_eq!(
                word(&rec, start + i * 8 + 4),
                if states[i] == 0 { 0x33333333 } else { 0x89 }
            );
        }
        // Plane-expanded/unknown shape must keep the original path.
        put16(&mut rec, 0x80, 7);
        assert!(
            plan_node(
                table,
                usage.as_ptr() as usize,
                default.as_ptr() as usize,
                node.as_ptr() as usize
            )
            .is_none()
        );
    }
    #[test]
    fn b203_sealed_b_publication_exact_column_and_prewrite_refusal() {
        let tex=texture(1,2,2);
        let mut record=vec![0x33u8;0x84+12*4*8];
        put16(&mut record,0x80,4);
        let records=[record.as_mut_ptr() as usize];
        let table=Table {ptr:records.as_ptr() as usize,count:1};
        let usage=usage_table();
        let mut context=vec![0;model::CTX_EPOCH+4];
        put32(&mut context,model::CTX_INDEX,2);
        put32(&mut context,model::CTX_EPOCH,9);
        let default=context.as_mut_ptr() as usize;
        let mut node=[0u8;0x10+5];
        put_ptr(&mut node,8,tex.as_ptr() as usize);
        for (i,u) in [0x81u16,0,0x142,0x103].into_iter().enumerate() {
            for bit in 0..9 {
                if u&(1<<bit)!=0 {
                    let at=i*9+bit;
                    node[0x10+at/8]|=1<<(at%8);
                }
            }
        }
        let node=node.as_ptr() as usize;
        let capture=||PublicationColumn::capture(table,default,node);
        let make=|owner:PublicationColumn|plan_node(table,usage.as_ptr() as usize,owner.default,node);
        let before=record.clone();
        assert!(!publish_checked(capture,make,||false));
        assert_eq!(record,before);
        assert!(!publish_checked(capture,|owner| {
            let plan=make(owner)?;
            // Context rebind after preparation must refuse before a write.
            unsafe {((default+model::CTX_EPOCH) as *mut u32).write_unaligned(10)};
            Some(plan)
        },||true));
        assert_eq!(record,before);
        put32(&mut context,model::CTX_EPOCH,9);
        assert!(publish_checked(capture,make,||true));
        let start=0x84+2*4*8;
        let mut expected=before;
        for (i,value) in [(0,0x30000101),(2,0x20000102),(3,0x10000103)] {
            put32(&mut expected,start+i*8,value);
            put32(&mut expected,start+i*8+4,9);
        }
        assert_eq!(record,expected);
        // Every original dependency is required, not just the outer B entry.
        let mut deps=Vec::new();
        assert!(publication_dependencies(|at,_,_| {deps.push(at);true}));
        assert_eq!(deps.len(),6);
        for missing in deps {
            assert!(!publication_dependencies(|at,_,_|at!=missing));
        }
    }
    #[test]
    fn tracker_close39_trampolines_and_refusal_before_write() {
        for (e, _) in entries() {
            let s = &e.site.site;
            let p =
                super::super::tramp::plan(s, s.site.expected, 0x10000, 0x20000, 0x21000, 0x30000)
                    .unwrap();
            assert_eq!(p.patch.len(), 5);
        }
        let e = Entry::new("TEST", 0, &[], &[], 0, 0);
        e.mode.store(1, Relaxed);
        let mut mem = 0x1234u32;
        let at = &mut mem as *mut u32 as usize;
        let mut original = 0;
        execute(&e, None, || original += 1);
        assert_eq!(original, 1);
        assert_eq!(mem, 0x1234);
        execute(
            &e,
            Some(Plan {
                writes: vec![Write { at, value: 0x5678 }],
                column: None,
            }),
            || panic!("original called"),
        );
        assert_eq!(mem, 0x5678);
        e.mode.store(2, Relaxed);
        execute(
            &e,
            Some(Plan {
                writes: vec![Write { at, value: 0xabcd }],
                column: None,
            }),
            || unsafe { (at as *mut u32).write(0xabcd) },
        );
        assert_eq!(mem, 0xabcd);
        assert_eq!(e.site.stats.matches.load(Relaxed), 1);
        assert_eq!(e.replaced.load(Relaxed), 1);
    }
    #[test]
    fn tracker_close39_comparison_detects_unexpected_column_writes() {
        let e = Entry::new("TEST_COLUMN", 0, &[], &[], 0, 0);
        e.mode.store(2, Relaxed);
        let mut column = [1u32, 2, 3, 4];
        let at = column.as_mut_ptr() as usize;
        execute(
            &e,
            Some(Plan {
                writes: vec![
                    Write { at, value: 8 },
                    Write {
                        at: at + 4,
                        value: 9,
                    },
                ],
                column: Some((at, 16)),
            }),
            || unsafe {
                (at as *mut u32).write(8);
                ((at + 4) as *mut u32).write(9);
                ((at + 12) as *mut u32).write(99);
            },
        );
        assert_eq!(column, [8, 9, 3, 99]);
        assert_eq!(e.site.stats.matches.load(Relaxed), 0);
        assert_eq!(e.site.stats.mismatches.load(Relaxed), 1);
        assert_eq!(e.replaced.load(Relaxed), 0);
    }
}
extern "win64" fn packets(packet: usize, idx: u32, epoch: u32) {
    let base = BASE.load(Relaxed);
    let orig: extern "win64" fn(usize, u32, u32) =
        unsafe { std::mem::transmute(INVALIDATE_PACKETS.site.original()) };
    execute(
        &INVALIDATE_PACKETS,
        Table::global(base).and_then(|t| plan_packets(t, packet, idx, epoch)),
        || orig(packet, idx, epoch),
    );
}
extern "win64" fn chains(idx: u32, epoch: u32, a: usize, b: usize) {
    let base = BASE.load(Relaxed);
    let orig: extern "win64" fn(u32, u32, usize, usize) =
        unsafe { std::mem::transmute(INVALIDATE_CHAINS.site.original()) };
    execute(
        &INVALIDATE_CHAINS,
        Table::global(base).and_then(|t| plan_chains(t, idx, epoch, a, b)),
        || orig(idx, epoch, a, b),
    );
}
extern "win64" fn publish_node(node: usize) {
    let base = BASE.load(Relaxed);
    let orig: extern "win64" fn(usize) =
        unsafe { std::mem::transmute(PUBLISH_NODE.site.original()) };
    execute(
        &PUBLISH_NODE,
        (!super::tracker_dispatch::original_chain_scope()).then(|| Table::global(base)).flatten().and_then(|t| {
            plan_node(
                t,
                base + model::USAGE_STATE,
                read(base + DEFAULT_CONTEXT)?,
                node,
            )
        }),
        || orig(node),
    );
}
extern "win64" fn publish_range(idx: u32, epoch: u32, tex: usize, range: usize, usage: u16) {
    let base = BASE.load(Relaxed);
    let orig: extern "win64" fn(u32, u32, usize, usize, u16) =
        unsafe { std::mem::transmute(PUBLISH_RANGE.site.original()) };
    execute(
        &PUBLISH_RANGE,
        (!super::tracker_dispatch::original_chain_scope()).then(|| Table::global(base)).flatten()
            .and_then(|t| plan_range(t, base + model::USAGE_STATE, idx, epoch, tex, range, usage)),
        || orig(idx, epoch, tex, range, usage),
    );
}
fn entries() -> [(&'static Entry, usize); 4] {
    [
        (&INVALIDATE_PACKETS, packets as *const () as usize),
        (&INVALIDATE_CHAINS, chains as *const () as usize),
        (&PUBLISH_NODE, publish_node as *const () as usize),
        (&PUBLISH_RANGE, publish_range as *const () as usize),
    ]
}
pub(super) fn install(base: usize, size: usize) {
    if base == 0 || base.checked_add(size).is_none() || model::RECORD_TABLE + 8 > size {
        return;
    }
    let check = |at: usize, n: usize, hash: u64| {
        at.checked_add(n).is_some_and(|e| e <= size)
            && super::ring_outer::fingerprint(unsafe {
                std::slice::from_raw_parts((base + at) as *const u8, n)
            }) == hash
    };
    BASE.store(base, Relaxed);
    for (entry, wrapper) in entries() {
        let mode = Mode::of(entry.site.name);
        if mode == Mode::Off {
            continue;
        }
        // Do not compare a caller against a child already replaced by us.
        let conflict = if std::ptr::eq(entry, &INVALIDATE_PACKETS) {
            Mode::of(INVALIDATE_CHAINS.site.name) == Mode::On
        } else if std::ptr::eq(entry, &PUBLISH_NODE) {
            Mode::of(PUBLISH_RANGE.site.name) == Mode::On
        } else {
            false
        };
        let publication = std::ptr::eq(entry, &PUBLISH_NODE) || std::ptr::eq(entry, &PUBLISH_RANGE);
        if mode == Mode::Check && (conflict || (publication && Mode::of("RANGE_PACK") == Mode::On))
        {
            eprintln!(
                "VIctory: {} check needs its original child",
                entry.site.name
            );
            continue;
        }
        if !check(entry.site.site.site.rva, entry.span, entry.hash) {
            eprintln!(
                "VIctory: {} original retained (close fingerprint mismatch)",
                entry.site.name
            );
            continue;
        }
        if std::ptr::eq(entry, &INVALIDATE_PACKETS)
            && !check(
                INVALIDATE_CHAINS.site.site.site.rva,
                INVALIDATE_CHAINS.span,
                INVALIDATE_CHAINS.hash,
            )
        {
            continue;
        }
        if publication && !check(0x4DBE210, 0xAF, 0x444d9916bc2dbe8e) {
            continue;
        }
        // The node model folds the original decode/inverse-range helpers.
        if std::ptr::eq(entry, &PUBLISH_NODE)
            && !publication_dependencies(check)
        {
            continue;
        }
        entry
            .mode
            .store(if mode == Mode::On { 1 } else { 2 }, Relaxed);
        let _ = if mode == Mode::On {
            shadow::install_replacement(base, size, &entry.site, wrapper)
        } else {
            shadow::install(base, size, &entry.site, wrapper)
        };
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    let parts: Vec<_> = entries()
        .into_iter()
        .filter(|(e, _)| e.site.stats.installed.load(Relaxed))
        .map(|(e, _)| {
            if e.mode.load(Relaxed) == 2 {
                e.site.stats.line()
            } else {
                format!(
                    "{} replaced={} fallback={}",
                    e.site.name,
                    e.replaced.load(Relaxed),
                    e.fallback.load(Relaxed)
                )
            }
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}
