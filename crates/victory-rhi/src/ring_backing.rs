//! Original five-view backing contract. Keep all title addresses and
//! descriptor records intact; qualify the existing writable section port
//! instead of substituting an upload buffer for shader-writable C/D/E.
use std::{sync::{RwLock,OnceLock},thread::ThreadId};
use victory_gpu::RingSection;
use super::tracker_close::{read,writable};

const NODE_STRIDE:usize=0x58;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Geometry {
    start:usize,
    ab:usize,
    ring:usize,
    block:usize,
    bytes:usize,
    region_bytes:usize,
    table:usize,
    count:u32,
    size:u32,
    gpu:usize,
    gpu_copy:usize,
    delta:usize,
    d:usize,
    e:usize,
    resource:usize,
    object:usize,
}

impl Geometry {
    fn valid(self)->bool {
        // One contiguous descriptor interval followed by the ring.
        // Preserve the original inline 32-bit address representation:
        // this candidate does not introduce any new guest GPU address.
        self.start!=0 && self.ring==self.block
            && self.ab!=0 && self.ab%32==0
            && self.start.checked_add(self.ab)==Some(self.ring)
            && self.count!=0 && self.count<=65536 && self.size!=0
            && self.table!=0 && self.table%8==0
            && (self.count as usize).checked_mul(NODE_STRIDE)
                .and_then(|n|self.table.checked_add(n)).is_some()
            && (self.count as usize).checked_mul(self.size as usize)==Some(self.bytes)
            && self.bytes==self.region_bytes && self.bytes%32==0
            && self.ring.checked_add(self.bytes)==Some(self.d) && self.d<self.e
            && self.gpu!=0 && self.gpu_copy==self.gpu
            && self.gpu==self.ring.wrapping_add(self.delta)
            && self.start.checked_add(self.ab).is_some()
            && self.gpu.checked_add(self.bytes).is_some_and(|end|end as u64<=1u64<<32)
            && self.gpu.checked_sub(self.ab).is_some_and(|at|
                at!=0 && at==self.start.wrapping_add(self.delta))
            && self.resource!=0 && self.object!=0
    }

    fn section_fits(self,section:RingSection)->bool {
        self.valid() && section.start()==self.start && section.end()>self.e
            && self.gpu.checked_add(section.end()-self.ring)
                .is_some_and(|end|end as u64<=1u64<<32)
    }

    fn indirect_fits(self,resource:usize,offset:u64,bytes:usize)->bool {
        resource==self.resource && bytes!=0 && offset%4==0
            && offset.checked_add(bytes as u64).is_some_and(|end|end<=self.bytes as u64)
    }

    fn node_start(self,node:usize)->Option<usize> {
        let offset=node.checked_sub(self.table)?;
        if offset%NODE_STRIDE!=0 || offset/NODE_STRIDE>=self.count as usize {return None;}
        self.block.checked_add((offset/NODE_STRIDE).checked_mul(self.size as usize)?)
    }

    /// The two documented GPU address formulas must agree for the
    /// entire allocation, including the last byte of an inline address.
    fn translate(self,at:usize,len:usize)->Option<usize> {
        let offset=at.checked_sub(self.block)?;
        if len==0 || offset.checked_add(len)?>self.bytes {return None;}
        let gpu=self.gpu.checked_add(offset)?;
        (gpu==at.wrapping_add(self.delta)
            && gpu.checked_add(len)? as u64<=1u64<<32).then_some(gpu)
    }
}

fn snapshot(base:usize)->Option<Geometry> {
    if base==0 {return None;}
    // One small contiguous read of the actual ring globals instead of
    // a syscall per field on the recording fast path.
    const FIRST:usize=0x75df0e8;
    const END:usize=0x75df1d8;
    let bytes=read::<[u8;END-FIRST]>(base.checked_add(FIRST)?)?;
    let q=|rva:usize|usize::from_le_bytes(bytes[rva-FIRST..rva-FIRST+8].try_into().unwrap());
    let dword=|rva:usize|u32::from_le_bytes(bytes[rva-FIRST..rva-FIRST+4].try_into().unwrap());
    let g=Geometry {
        start:q(0x75df188), ab:q(0x75df190),
        ring:q(0x75df140),block:q(0x75df1b8),
        bytes:q(0x75df1d0),region_bytes:q(0x75df168),
        table:q(0x75df1c0),
        count:dword(0x75df1c8),size:dword(0x75df1cc),
        gpu:q(0x75df138),gpu_copy:q(0x75df120),
        delta:read(base.checked_add(0x75e73b0)?)?,d:q(0x75df148),e:q(0x75df150),
        resource:q(0x75df108),object:q(0x75df0e8),
    };
    g.valid().then_some(g)
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Published {
    base:usize,
    geometry:Geometry,
    section:RingSection,
    occurrence:victory_gpu::RingOccurrence,
}

/// An exact original initializer occurrence, not merely equal base
/// addresses. The copied context fields belong to this same publication.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(super) struct ContextBacking {
    epoch:u64,
    published:Published,
    ctx:usize,
}

fn context_copies_match(g:Geometry,ctx:usize)->bool {
    ctx!=0 && ctx.checked_add(0x126d8).is_some()
        && read::<usize>(ctx+0x126b8)==Some(g.resource)
        && read::<usize>(ctx+0x126d0)==Some(g.gpu)
}

impl ContextBacking {
    fn local_current(self,life:&Lifecycle)->bool {
        life.active==0 && life.epoch==self.epoch && life.published==Some(self.published)
            && snapshot(self.published.base)==Some(self.published.geometry)
            && context_copies_match(self.published.geometry,self.ctx)
    }

    /// Recheck both the local and physical publication; this is only a
    /// preflight. Actual finite commits use the lease-through API.
    pub(super) fn current_at_commit(self)->bool {
        LIFE.try_read().is_ok_and(|life|self.local_current(&life)
            && victory_gpu::with_ring_section_occurrence(self.published.section,self.published.occurrence,||()).is_some())
    }

    /// Hold only across the finite original ownership CAS, never the
    /// subsequent ResetX, owner tag, original callback or fence wait.
    pub(super) fn with_commit(self,commit:impl FnOnce()->bool)->bool {
        let Ok(life)=LIFE.try_read() else {return false;};
        self.local_current(&life)
            && victory_gpu::with_ring_section_occurrence(self.published.section,self.published.occurrence,commit)==Some(true)
    }

    pub(super) fn node_matches(self,at:usize,start:usize,size:usize)->bool {
        let g=self.published.geometry;
        g.node_start(at)==Some(start) && size==g.size as usize
    }

    pub(super) fn block_base(self)->usize {self.published.geometry.block}
    pub(super) fn epoch(self)->u64 {self.epoch}

    pub(super) fn range_matches(self,at:usize,len:usize)->bool {
        self.published.geometry.translate(at,len).is_some()
    }
}

/// Receipt of the actual 0x247AC20 node initializer. The outer renderer
/// initializer can finish the remaining mappings and descriptors after
/// this call, so capture only the fields that this initializer owns.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct NodeInit {
    cpu:usize,
    count:u32,
    size:u32,
    table:usize,
}

impl NodeInit {
    fn capture(base:usize,cpu:usize,count:u32,size:u32)->Option<Self> {
        if base==0 {return None;}
        Self::capture_at(base.checked_add(0x75df1b8)?,cpu,count,size)
    }

    fn capture_at(at:usize,cpu:usize,count:u32,size:u32)->Option<Self> {
        let raw=read::<[u8;32]>(at)?;
        let block=usize::from_le_bytes(raw[..8].try_into().ok()?);
        let table=usize::from_le_bytes(raw[8..16].try_into().ok()?);
        let actual_count=u32::from_le_bytes(raw[16..20].try_into().ok()?);
        let actual_size=u32::from_le_bytes(raw[20..24].try_into().ok()?);
        let bytes=(count as usize).checked_mul(size as usize)?;
        let actual_bytes=usize::from_le_bytes(raw[24..32].try_into().ok()?);
        (cpu!=0 && count!=0 && count<=65536 && size!=0
            && block==cpu && actual_count==count && actual_size==size
            && actual_bytes==bytes
            && table!=0 && table%8==0
            && table.checked_add((count as usize).checked_mul(NODE_STRIDE)?).is_some())
            .then_some(Self {cpu,count,size,table})
    }

    fn matches(self,g:Geometry)->bool {
        self.cpu==g.block && self.count==g.count && self.size==g.size && self.table==g.table
    }
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(super) enum InitKind { Renderer, Nodes, Shutdown }

#[derive(Clone,Copy)]
struct InitToken {
    epoch:u64,
    owner:ThreadId,
    kind:InitKind,
}

struct Attempt {
    epoch:u64,
    owner:ThreadId,
    nodes:Option<NodeInit>,
}

#[derive(Default)]
struct Lifecycle {
    epoch:u64,
    published:Option<Published>,
    active:usize,
    attempt:Option<Attempt>,
}

impl Lifecycle {
    fn retire(&mut self)->Option<u64> {
        self.published=None;
        self.attempt=None;
        self.epoch=self.epoch.checked_add(1).unwrap_or(u64::MAX);
        (self.epoch!=u64::MAX).then_some(self.epoch)
    }

    /// Only the single nested node initializer on the renderer's own
    /// thread may join an attempt. Every other overlap invalidates it,
    /// including a duplicate node init or shutdown. Never wait for an
    /// original initializer to return while holding this leaf.
    fn begin(&mut self,kind:InitKind,owner:ThreadId)->(InitToken,bool) {
        let nested=kind==InitKind::Nodes && self.active==1
            && self.attempt.as_ref().is_some_and(|a|
                a.epoch==self.epoch && a.owner==owner && a.nodes.is_none());
        if !nested {
            let epoch=self.retire();
            if kind==InitKind::Renderer && self.active==0
                && let Some(epoch)=epoch {
                self.attempt=Some(Attempt {epoch,owner,nodes:None});
            }
        }
        self.active+=1;
        (InitToken {epoch:self.epoch,owner,kind},!nested)
    }

    fn finish_nodes(&mut self,token:InitToken,nodes:Option<NodeInit>) {
        if token.kind==InitKind::Nodes && self.active==2
            && let Some(a)=self.attempt.as_mut()
            && a.epoch==token.epoch && a.owner==token.owner
            && a.nodes.is_none() && nodes.is_some() {
            a.nodes=nodes;
        } else {
            self.attempt=None;
        }
    }

    fn leave(&mut self,token:InitToken,finished:bool) {
        if token.kind!=InitKind::Nodes || !finished {self.attempt=None;}
        self.active-=1;
    }

    fn admits(&self,token:InitToken,g:Geometry)->bool {
        token.kind==InitKind::Renderer && self.active==1
            && self.can_publish(token.epoch)
            && self.attempt.as_ref().is_some_and(|a|
                a.epoch==token.epoch && a.owner==token.owner
                    && a.nodes.is_some_and(|n|n.matches(g)))
    }

    fn publish(&mut self,epoch:u64,value:Published)->bool {
        if !self.can_publish(epoch) {return false;}
        self.published=Some(value);
        true
    }

    fn can_publish(&self,epoch:u64)->bool {
        epoch==self.epoch && epoch!=u64::MAX && self.published.is_none()
    }
}

// Independent recording contexts may check/commit concurrently. Only
// the installed original init/shutdown hooks need the exclusive leaf.
static LIFE:RwLock<Lifecycle>=RwLock::new(Lifecycle {
    epoch:0,published:None,active:0,attempt:None,
});

pub(super) fn requested()->bool {
    static ON:OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(||std::env::var_os("VICTORY_RING_SHARED_BACKING").is_some_and(|v|v=="1"))
}

/// The native entry and exit bracket the whole operation; no lifecycle
/// lock is held over original calls or the GPU-side retirement wait.
pub(super) struct InitScope {
    token:Option<InitToken>,
    finished:bool,
}

pub(super) fn begin(kind:InitKind)->InitScope {
    if !requested() {return InitScope {token:None,finished:false};}
    let (token,retire)=LIFE.write().unwrap_or_else(|e|e.into_inner())
        .begin(kind,std::thread::current().id());
    if retire {victory_gpu::retire_ring_section();}
    InitScope {token:Some(token),finished:false}
}

impl InitScope {
    pub(super) fn finish_nodes(&mut self,base:usize,cpu:usize,count:u32,size:u32) {
        let Some(token)=self.token else {return;};
        let nodes=NodeInit::capture(base,cpu,count,size);
        LIFE.write().unwrap_or_else(|e|e.into_inner()).finish_nodes(token,nodes);
        self.finished=true;
    }
}

impl Drop for InitScope {
    fn drop(&mut self) {
        if let Some(token)=self.token {
            LIFE.write().unwrap_or_else(|e|e.into_inner()).leave(token,self.finished);
        }
    }
}

/// Called after the real descriptor/renderer initializer returns success.
/// The original initializer owns the resource and mapping lifetime here.
/// No address, resource, descriptor or original init result is changed.
pub(super) fn publish(scope:&InitScope,base:usize)->bool {
    let Some(token)=scope.token else {return false;};
    if !super::ring_provenance::backing_lifecycle_installed() {return false;}
    let (geometry,section)={
        // The resource check reads local layer object fields; it does
        // not invoke native COM or allocate. Exclude hooked teardown
        // between the admitted token and that raw object access.
        let Ok(life)=LIFE.try_read() else {return false;};
        let Some(geometry)=snapshot(base) else {return false;};
        if !life.admits(token,geometry) {return false;}
        let Some(section)=victory_gpu::capture_ring_section(geometry.start,geometry.ring,geometry.d,geometry.e) else {return false;};
        if !geometry.section_fits(section)
            || !unsafe {section.buffer_matches(geometry.resource,geometry.gpu)}
            || snapshot(base)!=Some(geometry) {
            return false;
        }
        (geometry,section)
    };
    let mut life=LIFE.write().unwrap_or_else(|e|e.into_inner());
    if !life.admits(token,geometry) || snapshot(base)!=Some(geometry)
        || !victory_gpu::descriptor::split_main_heap_exact(geometry.start as u64,
            geometry.ab as u64,geometry.bytes as u64) {
        return false;
    }
    let Some(occurrence)=victory_gpu::register_ring_section_occurrence(section) else {return false;};
    victory_gpu::with_ring_section_occurrence(section,occurrence,||
        life.publish(token.epoch,Published {base,geometry,section,occurrence}))==Some(true)
}

/// The opt-in replacement must name the same live initialized backing,
/// not just a pointer that happens to fall in a reused virtual range.
/// This is checked before new recording/ownership mutation. The
/// original recording-thread lifetime still owns the operation.
fn current(base:usize)->Option<(u64,Published)> {
    let life=LIFE.try_read().ok()?;
    if life.active!=0 {return None;}
    let (epoch,p)=(life.epoch,life.published?);
    if p.base!=base || snapshot(base)!=Some(p.geometry)
        || victory_gpu::with_ring_section_occurrence(p.section,p.occurrence,||()).is_none()
        || !unsafe {p.section.buffer_matches(p.geometry.resource,p.geometry.gpu)} {return None;}
    Some((epoch,p))
}

pub(super) fn ready(base:usize,l:usize,compute:bool)->bool {
    if !requested() {return true;}
    let Some(ctx)=l.checked_sub(if compute {0x12300} else {0x12780}) else {return false;};
    context_backing(base,ctx).is_some()
}

pub(super) fn indirect_ready(base:usize,resource:usize,offset:u64,bytes:usize)->bool {
    !requested() || current(base).is_some_and(|(_,p)|
        p.geometry.indirect_fits(resource,offset,bytes))
}

/// A linked or selected node must belong to the same live publication
/// as its recorded block. The original ring lock/recording owner still
/// owns node memory; this is not a pin across native waits or Reset.
pub(super) fn node_backing_epoch(base:usize,at:usize,start:usize,size:usize)->Option<Option<u64>> {
    if !requested() {return Some(None);}
    let (epoch,p)=current(base)?;
    (p.geometry.node_start(at)==Some(start) && p.geometry.size as usize==size)
        .then_some(Some(epoch))
}

/// Finite synthetic epoch/slot publication only; no original function,
/// native Reset, or wait inside the closure.
pub(super) fn with_node_epoch(base:usize,at:usize,start:usize,size:usize,epoch:Option<u64>,
    commit:impl FnOnce()->bool)->bool {
    if !requested() {return epoch.is_none() && commit();}
    let Some(epoch)=epoch else {return false;};
    let Ok(life)=LIFE.try_read() else {return false;};
    let Some(p)=life.published else {return false;};
    life.active==0 && life.epoch==epoch && p.base==base
        && p.geometry.node_start(at)==Some(start) && p.geometry.size as usize==size
        && snapshot(base)==Some(p.geometry)
        && victory_gpu::with_ring_section_occurrence(p.section,p.occurrence,commit)==Some(true)
}

/// The default-disabled path keeps the original consumer contract.
pub(super) fn context_backing(base:usize,ctx:usize)->Option<Option<ContextBacking>> {
    if !requested() {return Some(None);}
    let (epoch,published)=current(base)?;
    let receipt=ContextBacking {epoch,published,ctx};
    receipt.current_at_commit().then_some(Some(receipt))
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Cursor {
    node:usize,
    generation:u32,
    cursor:usize,
    room:u32,
}

impl Cursor {
    fn capture(g:Geometry,ctx:usize,l:usize)->Option<Self> {
        if read::<u8>(ctx.checked_add(0xc)?)?!=1 {return None;}
        let bytes=read::<[u8;20]>(l.checked_add(0x88)?)?;
        let node=usize::from_le_bytes(bytes[..8].try_into().ok()?);
        let cursor=usize::from_le_bytes(bytes[8..16].try_into().ok()?);
        let room=u32::from_le_bytes(bytes[16..20].try_into().ok()?);
        let start=g.node_start(node)?;
        if read::<[usize;2]>(node)?!=[0,0]
            || read::<usize>(node+0x10)?!=start
            || read::<u64>(node+0x18)?!=u64::MAX-1
            || read::<u32>(node+0x20)?==0
            || read::<usize>(node+0x40)?!=ctx
            || start.checked_add(room as usize)?!=cursor
            || room>g.size {return None;}
        Some(Self {node,generation:read(node+0x24)?,cursor,room})
    }

    fn allocate(self,g:Geometry,size:u32,align:u32)->Option<(usize,u32)> {
        if size==0 || size>i32::MAX as u32 || !align.is_power_of_two()
            || align>i32::MAX as u32 {return None;}
        let offset=self.cursor.checked_sub(g.block)?;
        let next=offset.checked_sub(size as usize)? & !(align as usize-1);
        let debit=offset.checked_sub(next)?;
        if debit>self.room as usize {return None;}
        let at=g.block.checked_add(next)?;
        g.translate(at,size as usize)?;
        Some((at,self.room-debit as u32))
    }
}

/// Actual fast-cursor mutation. Refusal never writes either field; the
/// original outer function still owns slow hand-out, credits and reset.
fn commit_cursor(g:Geometry,ctx:usize,l:usize,old:Cursor,size:u32,align:u32,
    admit:impl FnOnce()->bool)->Option<usize> {
    let (at,room)=old.allocate(g,size,align)?;
    let cursor_at=l.checked_add(0x90)?;
    if !writable(cursor_at,12) || !admit() || !context_copies_match(g,ctx)
        || Cursor::capture(g,ctx,l)!=Some(old) {return None;}
    unsafe {
        (cursor_at as *mut usize).write_unaligned(at);
        ((cursor_at+8) as *mut u32).write_unaligned(room);
    }
    Some(at)
}

/// Used by both checked outer allocators. Serialize the short CPU write
/// with our installed initializer/shutdown retirement, never the native
/// slow path or a fence wait. Unhooked original reset remains outside
/// this contract; no new title addresses are published.
pub(super) fn context_bump(base:usize,ctx:usize,l:usize,size:u32,align:u32)->Option<usize> {
    let receipt=context_backing(base,ctx)??;
    let g=receipt.published.geometry;
    let old=Cursor::capture(g,ctx,l)?;
    let life=LIFE.try_read().ok()?;
    victory_gpu::with_ring_section_occurrence(receipt.published.section,receipt.published.occurrence,||
        commit_cursor(g,ctx,l,old,size,align,||receipt.local_current(&life))).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry()->Geometry {
        Geometry {start:0x100000,ab:0x30000,ring:0x130000,block:0x130000,
            bytes:0x80000,region_bytes:0x80000,table:0x200000,count:2,size:0x40000,
            gpu:0x230000,gpu_copy:0x230000,delta:0x100000,
            d:0x1b0000,e:0x1c0000,resource:0x100,object:0x200}
    }

    #[test]
    fn b187_five_region_geometry_preserves_delta_and_low_inline_addresses() {
        let g=geometry();
        assert!(g.valid());
        for invalid in [
            Geometry {ab:g.ab-32,..g},
            Geometry {block:g.block+32,..g},
            Geometry {table:0,..g},
            Geometry {table:g.table+1,..g},
            Geometry {count:3,..g},
            Geometry {region_bytes:g.bytes+0x10000,..g},
            Geometry {gpu_copy:g.gpu+32,..g},
            Geometry {delta:g.delta+32,..g},
            Geometry {d:g.d-32,..g},
            Geometry {e:g.d,..g},
            Geometry {resource:0,..g},
            Geometry {gpu:0xffff0000,gpu_copy:0xffff0000,
                delta:0xffff0000-g.ring,..g},
        ] {assert!(!invalid.valid(),"{invalid:?}");}
        let negative=Geometry {gpu:0x30000,gpu_copy:0x30000,
            delta:0x30000usize.wrapping_sub(g.ring),..g};
        // The translated A/B start would be null, so refuse it.
        assert!(!negative.valid());
        assert!(Geometry {gpu:0x40000,gpu_copy:0x40000,
            delta:0x40000usize.wrapping_sub(g.ring),..g}.valid());
    }

    #[test]
    fn b195_actual_context_cursor_uses_exact_node_and_rebased_delta() {
        // Both real embedded list offsets, with the documented context
        // resource/GPU copies and original 0x58-byte node table.
        for offset in [0x12780usize,0x12300] {
            let mut context=vec![0usize;0x13000/8];
            let ctx=context.as_mut_ptr() as usize;
            context[1]=1usize<<32; // ctx+0xc is recording
            let mut nodes=[[0usize;11];2];
            let g=Geometry {table:nodes.as_mut_ptr() as usize,..geometry()};
            assert!(g.valid());
            let node=g.table+NODE_STRIDE;
            let start=g.node_start(node).unwrap();
            let room=0x31000u32;
            let cursor=start+room as usize;
            nodes[1][2]=start;
            nodes[1][3]=usize::MAX-1;
            nodes[1][4]=(7usize<<32)|1;
            nodes[1][8]=ctx;
            context[0x126b8/8]=g.resource;
            context[0x126d0/8]=g.gpu;
            let l=ctx+offset;
            let word=(offset+0x88)/8;
            context[word]=node;
            context[word+1]=cursor;
            context[word+2]=(0xdeadbeefusize<<32)|room as usize;
            let old=Cursor::capture(g,ctx,l).unwrap();
            let untouched=context.clone();
            assert_eq!(commit_cursor(g,ctx,l,old,0x40,0x20000,||false),None);
            assert_eq!(context,untouched);
            assert_eq!(commit_cursor(g,ctx,l,old,room+1,8,||true),None);
            assert_eq!(context,untouched);
            context[0x126d0/8]=g.gpu+32;
            assert_eq!(commit_cursor(g,ctx,l,old,0x40,0x20000,||true),None);
            context[0x126d0/8]=g.gpu;
            context[0x126b8/8]=g.resource+8;
            assert_eq!(commit_cursor(g,ctx,l,old,0x40,0x20000,||true),None);
            context[0x126b8/8]=g.resource;
            nodes[1][4]=(8usize<<32)|1;
            assert_eq!(commit_cursor(g,ctx,l,old,0x40,0x20000,||true),None);
            nodes[1][4]=(7usize<<32)|1;
            assert_eq!(context,untouched);
            assert!(Cursor::capture(Geometry {table:g.table+NODE_STRIDE,..g},ctx,l).is_none());
            let bad=Geometry {delta:g.delta+32,..g};
            assert_eq!(commit_cursor(bad,ctx,l,old,0x40,0x20000,||true),None);
            assert_eq!(context,untouched);
            // Alignment is ring-relative, not absolute CPU-address
            // alignment. The copied GPU base and delta agree exactly.
            let at=commit_cursor(g,ctx,l,old,0x40,0x20000,||true).unwrap();
            assert_eq!(at,g.block+0x60000);
            assert_eq!(at%0x20000,0x10000);
            assert_eq!(g.translate(at,0x40),Some(g.gpu+0x60000));
            assert_eq!(context[word+1],at);
            assert_eq!(context[word+2],(0xdeadbeefusize<<32)|0x20000);
            assert_eq!(context[word],node);
            let shifted=Geometry {start:g.start+0x10000,ring:g.ring+0x10000,
                block:g.block+0x10000,d:g.d+0x10000,e:g.e+0x10000,
                delta:g.delta-0x10000,..g};
            assert!(shifted.valid());
            assert_eq!(shifted.translate(at+0x10000,0x40),g.translate(at,0x40));
            assert!(shifted.translate(shifted.d-16,32).is_none());
            assert!(Cursor::capture(shifted,ctx,l).is_none());
            // The cursor publication never touches the node's ownership.
            assert_eq!(nodes[1][4],(7usize<<32)|1);
            assert_eq!(nodes[1][8],ctx);
        }
    }

    #[test]
    fn b187_ring_indirect_is_exact_resource_and_record_extent() {
        let g=geometry();
        assert!(g.indirect_fits(g.resource,0,12));
        assert!(g.indirect_fits(g.resource,(g.bytes-20) as u64,20));
        assert!(!g.indirect_fits(g.resource+8,0,12));
        assert!(!g.indirect_fits(g.resource,(g.bytes-16) as u64,20));
        assert!(!g.indirect_fits(g.resource,1,12));
        assert!(!g.indirect_fits(g.resource,u64::MAX-3,12));
        let mut life=Lifecycle::default();
        assert_eq!(life.retire(),Some(1));
        assert!(life.can_publish(1));
        assert_eq!(life.retire(),Some(2));
        assert!(!life.can_publish(1));
        assert!(life.can_publish(2));
        life.epoch=u64::MAX-1;
        assert_eq!(life.retire(),None);
        assert!(!life.can_publish(u64::MAX));
        assert_eq!(life.retire(),None);
    }

    #[test]
    fn b196_node_receipt_reads_actual_completed_global_fields() {
        let g=geometry();
        let expected=NodeInit {cpu:g.block,count:g.count,size:g.size,table:g.table};
        let mut words=[g.block,g.table,(g.count as usize)|((g.size as usize)<<32),g.bytes];
        let at=words.as_ptr() as usize;
        assert_eq!(NodeInit::capture_at(at,g.block,g.count,g.size),Some(expected));
        assert_eq!(NodeInit::capture_at(at,g.block+32,g.count,g.size),None);
        assert_eq!(NodeInit::capture_at(at,g.block,g.count+1,g.size),None);
        assert_eq!(NodeInit::capture_at(at,g.block,g.count,g.size+32),None);
        words[3]=g.bytes-32;
        assert_eq!(NodeInit::capture_at(words.as_ptr() as usize,g.block,g.count,g.size),None);
        words[3]=g.bytes;
        words[1]=g.table+1;
        assert_eq!(NodeInit::capture_at(words.as_ptr() as usize,g.block,g.count,g.size),None);
        words[1]=g.table+NODE_STRIDE;
        let changed=NodeInit::capture_at(words.as_ptr() as usize,g.block,g.count,g.size).unwrap();
        assert!(!changed.matches(g));
    }

    #[test]
    fn b196_publication_requires_completed_exact_nested_initializer() {
        let g=geometry();
        let n=NodeInit {cpu:g.block,count:g.count,size:g.size,table:g.table};
        let owner=std::thread::current().id();
        let mut life=Lifecycle::default();
        let (outer,retire)=life.begin(InitKind::Renderer,owner);
        assert!(retire);
        assert!(!life.admits(outer,g));
        let (inner,retire)=life.begin(InitKind::Nodes,owner);
        assert!(!retire);
        assert!(!life.admits(outer,g));
        life.finish_nodes(inner,Some(n));
        assert!(!life.admits(outer,g));
        life.leave(inner,true);
        assert!(life.admits(outer,g));
        assert!(!life.admits(outer,Geometry {table:g.table+NODE_STRIDE,..g}));
        assert!(!life.admits(outer,Geometry {count:g.count+1,..g}));
        assert!(!life.admits(outer,Geometry {size:g.size+32,..g}));
        assert!(!life.admits(outer,Geometry {block:g.block+32,..g}));
        life.leave(outer,false);
        assert_eq!(life.active,0);
        assert!(!life.admits(outer,g));
    }

    #[test]
    fn b196_overlap_shutdown_duplicate_and_standalone_nodes_refuse_publication() {
        let g=geometry();
        let n=NodeInit {cpu:g.block,count:g.count,size:g.size,table:g.table};
        let owner=std::thread::current().id();
        let other=std::thread::spawn(||std::thread::current().id()).join().unwrap();
        for (kind,thread) in [(InitKind::Shutdown,owner),(InitKind::Renderer,owner),
            (InitKind::Nodes,other),(InitKind::Nodes,owner)] {
            let mut life=Lifecycle::default();
            let (outer,_)=life.begin(InitKind::Renderer,owner);
            let (inner,_)=life.begin(InitKind::Nodes,owner);
            life.finish_nodes(inner,Some(n));
            life.leave(inner,true);
            assert!(life.admits(outer,g));
            let (overlap,retire)=life.begin(kind,thread);
            assert!(retire);
            assert!(!life.admits(outer,g));
            if kind==InitKind::Nodes {life.finish_nodes(overlap,Some(n));}
            life.leave(overlap,true);
            assert!(!life.admits(outer,g));
            life.leave(outer,false);
            // A later clean native init can publish a fresh occurrence,
            // even when every address is identical to the failed attempt.
            let (fresh,_)=life.begin(InitKind::Renderer,owner);
            let (nested,_)=life.begin(InitKind::Nodes,owner);
            life.finish_nodes(nested,Some(n));
            life.leave(nested,true);
            assert!(life.admits(fresh,g));
            assert!(!life.admits(outer,g));
            life.leave(fresh,false);
            let (standalone,retire)=life.begin(InitKind::Nodes,owner);
            assert!(retire);
            life.finish_nodes(standalone,Some(n));
            life.leave(standalone,true);
            assert!(life.attempt.is_none());
            assert_eq!(life.active,0);
        }
    }
}
