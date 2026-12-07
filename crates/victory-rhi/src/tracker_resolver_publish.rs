//! Callback-free B publication into the default context's actual open
//! recording arena, not the sealed input section being resolved.
//! The original allocator owns wrap, wait, seal and retirement.
use super::{m, Range, Mode, shadow, resolver_emit::NoCallbacks};
use crate::{batch2::{self, RangeTex}, tracker_close::{read, writable}};
use std::sync::atomic::{AtomicU64, Ordering::Acquire};

const COUNT: usize = 0xa943ab8;
const DEFAULT: usize = 0x75defe8;
const HEAD_A: usize = 0x47a38;
const HEAD_B: usize = 0x47a40;
const MAX_NODES: usize = 4096;

pub(crate) fn publish_supported(base: usize, size: usize) -> bool {
    let check = |rva: usize, expected: &[u8]| {
        rva.checked_add(expected.len()).is_some_and(|end| end <= size)
            && base.checked_add(rva).and_then(read::<[u8;16]>)
                .is_some_and(|bytes| bytes.as_slice() == expected)
    };
    batch2::resolver_publish_sites().into_iter().all(|site|
        Mode::of(site.name) == Mode::Off && !shadow::wanted(site.name)
            && check(site.rva, site.expected))
        && check(0x4dbe2f0, super::PUBLISH_B_BYTES)
        && check(0x4dbe4b0, super::B_NODE_BYTES)
}

#[derive(Clone, Copy)]
struct Table { at: usize, count: usize }
impl Table {
    fn record(self, texture: usize) -> Option<(usize,u16)> {
        let id = usize::from(read::<u16>(texture.checked_add(0x12)?)?);
        if id == 0 || id > self.count || self.at == 0 { return None; }
        let rec = read::<usize>(self.at.checked_add((id-1)*8)?)?;
        let nsub = read::<u16>(rec.checked_add(0x80)?)?;
        if rec == 0 || nsub == 0 || nsub > 2048 { return None; }
        Some((rec,nsub))
    }
}

#[derive(Clone, Copy)]
struct Open {
    pool: usize, base: usize, cap: usize, start: usize, cursor: usize,
    frontier: usize, root_end: usize,
}
impl Open {
    fn distance(self, off: usize) -> usize {
        if off >= self.start { off-self.start } else { self.cap-self.start+off }
    }
    fn read(ctx: usize) -> Option<Self> {
        ctx.checked_add(HEAD_B+8)?;
        let pool = ctx.checked_add(m::CTX_POOL)?;
        let list = ctx.checked_add(m::LIST_GFX)?;
        if pool & 15 != 0 || read::<u8>(ctx+0xc)? != 1 { return None; }
        let base = read::<usize>(pool)?;
        let [cap,start,cursor,seq] = read::<[u32;4]>(pool+8)?;
        let (cap,start,cursor) = (cap as usize,start as usize,cursor as usize);
        if base == 0 || cap >= 0x80000000 || (base|cap|start)&3 != 0
            || start.checked_add(4)? > cap || cursor.checked_add(4)? > cap
            || start == cursor || read::<u32>(base.checked_add(start)?)? != 0
            || !writable(base+start,4) { return None; }
        let arena_end=base.checked_add(cap)?;
        // Same writer/consumer geometry as packet_reservation. The
        // consumer may advance only toward this still-zero header.
        read::<u64>(pool+0x20)?;
        let tagged = unsafe { (&*((pool+0x20) as *const AtomicU64)).load(Acquire) };
        let frontier = tagged as u32 as usize;
        let age = seq.wrapping_sub((tagged >> 32) as u32) as i32;
        if frontier & 3 != 0 || frontier.checked_add(4)? > cap || age < 0
            || ((age == 0) != (frontier == start)) { return None; }
        let mut s = Self {pool,base,cap,start,cursor,frontier,root_end:0};
        if frontier != start && s.distance(frontier) <= s.distance(cursor) { return None; }
        let direct = base.checked_add(start)?.checked_add(4)?.checked_add(7)? & !7;
        let root = if direct.checked_sub(base)?.checked_add(0x74)? <= cap { direct }
            else { base.checked_add(7)? & !7 };
        if root.checked_add(0x74)? > arena_end { return None; }
        let root_end = s.distance(root.checked_sub(base)?).checked_add(0x70)?;
        if read::<usize>(pool+0x40)? != root || root_end > s.distance(cursor)
            || read::<usize>(root)? != pool || read::<u64>(root+8)? != 0
            || !writable(root,0x70) { return None; }
        // B publication is admitted on the open fix-up recording
        // before any packet chain has been transferred. Do not mistake
        // a transferred B node for a live pending node.
        if read::<usize>(root+0x58)? != 0
            || read::<usize>(list+0x58)? != root+0x58
            || read::<usize>(list+0x68)? != 0 { return None; }
        s.root_end = root_end;
        Some(s)
    }
    fn occupied(self, at: usize, len: usize) -> Option<(usize,usize)> {
        let off = at.checked_sub(self.base)?;
        if at & 7 != 0 || off.checked_add(len)? > self.cap { return None; }
        let first = self.distance(off);
        let end = first.checked_add(len)?;
        if first < self.root_end || end > self.distance(self.cursor)
            || !writable(at,len) { return None; }
        Some((first,end))
    }
    fn reserve(self, size: u64) -> Option<(usize,u32)> {
        let at = self.base.checked_add(self.cursor)?.checked_add(7)? & !7;
        let off = at.checked_sub(self.base)?;
        let end = off.checked_add(usize::try_from(size).ok()?)?.checked_add(4)?;
        if end > self.cap
            || (self.cursor < self.frontier && end >= self.frontier)
            || self.distance(off).checked_add(size as usize)?.checked_add(4)?
                > self.cap
            || !writable(at,size as usize+4) { return None; }
        let (model_at,new_cursor) = m::pool_is_fast(self.base as u64,self.cursor as u32,
            self.frontier as u32,self.cap as u32,size)?;
        if model_at != at as u64 || new_cursor as usize != end-4
            || !writable(self.pool+0x10,4) { return None; }
        Some((at,new_cursor))
    }
}

struct Pending {
    field: usize, next: usize, tail: usize, last_end: usize, first: bool,
}
impl Pending {
    fn read(ctx: usize, first: bool) -> Option<Self> {
        let field = ctx.checked_add(if first {HEAD_A} else {HEAD_B})?;
        let tail = read::<usize>(ctx.checked_add(if first {m::CTX_TAIL_A} else {m::CTX_TAIL_B})?)?;
        Some(Self {field,next:read(field)?,tail,last_end:0,first})
    }
    fn node(&self, s: Open, table: Table, idx: usize, slot: usize, epoch: u32)
        -> Option<(usize,usize,usize,usize)> {
        s.occupied(self.next,0x10)?;
        let [next,texture] = read::<[usize;2]>(self.next)?;
        let (rec,nsub) = table.record(texture)?;
        let cell = rec.checked_add(slot*8+if self.first {0} else {0x28})?;
        if read::<usize>(cell)? != self.next
            || read::<u32>(rec.checked_add(0x50+idx*4)?)? != epoch { return None; }
        let size = if self.first {m::node_size_a(nsub)} else {m::node_size_b(nsub)};
        let (lo,hi) = s.occupied(self.next,size as usize)?;
        if lo < self.last_end { return None; }
        Some((lo,hi,next,texture))
    }
    fn advance(&mut self, hi: usize, next: usize) {
        self.last_end=hi; self.field=self.next; self.next=next;
    }
    fn done(&self) -> bool {
        self.next == 0 && self.field == self.tail && read::<usize>(self.tail) == Some(0)
    }
}

/// Both native pending chains are in allocation order. Merge their
/// occupied intervals to exclude cross-chain overlap without copying
/// any payloads or introducing a second owner/allocator.
fn pending(ctx: usize, s: Open, table: Table, idx: usize, slot: usize,
    epoch: u32, tex: usize) -> Option<(usize,usize)> {
    let mut a = Pending::read(ctx,true)?;
    let mut b = Pending::read(ctx,false)?;
    let mut found=0;
    let mut end=s.root_end;
    for _ in 0..MAX_NODES {
        if a.next==0 && b.next==0 {
            return (a.done() && b.done()).then_some((found,b.tail));
        }
        let an = if a.next!=0 {Some(a.node(s,table,idx,slot,epoch)?)} else {None};
        let bn = if b.next!=0 {Some(b.node(s,table,idx,slot,epoch)?)} else {None};
        let use_a = match (an,bn) {
            (Some(x),Some(y)) => x.0 < y.0,
            (Some(_),None) => true,
            _ => false,
        };
        let (lo,hi,next,texture) = if use_a {an?} else {bn?};
        if lo < end { return None; }
        end=hi;
        if use_a { a.advance(hi,next); } else {
            if texture == tex {
                if found != 0 { return None; }
                found=b.next;
            }
            b.advance(hi,next);
        }
    }
    None
}

struct Allocation {
    cursor_at: usize, cursor: u32, ctx: usize, tex: usize, rec: usize,
    idx: usize, slot: usize, epoch: u32, rec_epoch: u32, size: u64, tail: usize,
}
struct Plan { node: usize, index: u32, usage: u16, allocation: Option<Allocation> }
impl Plan {
    fn apply(self) {
        use m::Host;
        let mut host=NoCallbacks;
        if let Some(a)=self.allocation {
            host.w32(a.cursor_at,a.cursor);
            m::init_b(&mut host,a.tex,a.rec,a.idx,a.slot,a.epoch,
                a.rec_epoch,self.node,a.size);
            m::link_b(&mut host,a.ctx,self.node,a.tail);
        }
        m::set_bits_b(&mut host,self.node,self.index,self.usage);
    }
}

fn prepare(table: Table, ctx: usize, tex: usize, range: Range, usage: u32) -> Option<Plan> {
    if usage > 0x1ff || usage & 0x3f > 0x22 { return None; }
    let idx = read::<u32>(ctx.checked_add(m::CTX_INDEX)?)? as usize;
    let slot = read::<u32>(ctx.checked_add(m::CTX_SLOT)?)? as usize;
    let epoch = read::<u32>(ctx.checked_add(m::CTX_EPOCH)?)?;
    if idx >= 12 || slot >= 5 { return None; }
    let (rec,nsub)=table.record(tex)?;
    let flags=read::<u16>(tex.checked_add(0x10)?)?;
    let [lo,hi,dim,format,_,_,levels]=read::<[u8;7]>(tex.checked_add(0x3c)?)?;
    let (index,_,_)=m::resolver_one_range(nsub as usize,flags,
        RangeTex {array:u16::from_le_bytes([lo,hi]),dim,format,levels},range)?;
    // Native B treats any range of a one-subresource record as index 0.
    let index = if nsub == 1 {0} else {index as u32};
    let s=Open::read(ctx)?;
    let arena_end=s.base.checked_add(s.cap)?;
    let ctx_end=ctx.checked_add(HEAD_B+8)?;
    let record_end=rec.checked_add(0x84+12*nsub as usize*8)?;
    let texture_end=tex.checked_add(0x44)?;
    let overlaps=|a,b,c,d| a<d && c<b;
    if overlaps(s.base,arena_end,ctx,ctx_end)
        || overlaps(rec,record_end,s.base,arena_end)
        || overlaps(tex,texture_end,s.base,arena_end)
        || overlaps(rec,record_end,ctx,ctx_end)
        || overlaps(tex,texture_end,ctx,ctx_end)
        || overlaps(tex,texture_end,rec,record_end) { return None; }
    let bcell=rec.checked_add(slot*8+0x28)?;
    let rec_epoch=read::<u32>(rec.checked_add(0x50+idx*4)?)?;
    let old=read::<usize>(bcell)?;
    let (found,tail)=pending(ctx,s,table,idx,slot,epoch,tex)?;
    let size=m::node_size_b(nsub);
    let (node,allocation)=if old!=0 && rec_epoch==epoch {
        if old!=found { return None; }
        (old,None)
    } else {
        if found!=0 || !writable(bcell,8) || !writable(tail,8)
            || !writable(ctx+m::CTX_TAIL_B,8) { return None; }
        if rec_epoch!=epoch && (!writable(rec+slot*8,8)
            || !writable(rec+0x50+idx*4,4)) { return None; }
        let (node,cursor)=s.reserve(size)?;
        (node,Some(Allocation {cursor_at:s.pool+0x10,cursor,ctx,tex,rec,idx,slot,
            epoch,rec_epoch,size,tail}))
    };
    // The native qword RMW includes bytes preceding the payload but
    // never extends beyond its exact node size. Prove readable/writable
    // even for the last packed 9-bit entry; no extra suffix is written.
    let word=node.checked_add(((index as usize*9+0x88)>>3).checked_sub(7)?)?;
    if word.checked_add(8)? > node.checked_add(size as usize)?
        || !writable(word,8) || read::<u64>(word).is_none() { return None; }
    Some(Plan {node,index,usage:usage as u16,allocation})
}

pub(crate) fn try_publish_layout(default: usize, count: usize, table: usize,
    ctx: usize, tex: usize, range: Range, usage: u32) -> bool {
    if ctx==0 || ctx!=default || read::<u8>(ctx.checked_add(m::CTX_MODE).unwrap_or(0))!=Some(2) {
        return false;
    }
    match read::<u8>(ctx+m::CTX_NO_CHAIN_B) {
        Some(0)=>{},
        Some(_)=>return true,
        None=>return false,
    }
    let Some(plan)=prepare(Table {at:table,count},ctx,tex,range,usage) else {return false;};
    plan.apply();
    true
}

pub(crate) fn try_publish(base: usize, ctx: usize, tex: usize, range: Range, usage: u32) -> bool {
    let Some(default)=base.checked_add(DEFAULT).and_then(read::<usize>) else {return false;};
    // Suppression needs no record table, arena or resource reads.
    if default==ctx && ctx!=0 && read::<u8>(ctx.checked_add(m::CTX_MODE).unwrap_or(0))==Some(2)
        && read::<u8>(ctx+m::CTX_NO_CHAIN_B).is_some_and(|v|v!=0) {return true;}
    let Some(count)=base.checked_add(COUNT).and_then(read::<usize>) else {return false;};
    let Some(table)=base.checked_add(m::RECORD_TABLE).and_then(read::<usize>) else {return false;};
    try_publish_layout(default,count,table,ctx,tex,range,usage)
}
