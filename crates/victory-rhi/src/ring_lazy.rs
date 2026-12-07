//! Exact graphics/class-zero and compute/class-two allocator acquisition
//! for the checked retail lazy
//! list entries. The tagged head CAS is the ownership transfer, not a
//! preflight observation. Existing original cache/sideband helpers
//! remain in charge of their own lifetimes.
use super::*;
use std::sync::RwLockReadGuard;

const CACHE_POP: usize = 0x2474BE0;
const CACHE_CREATE: usize = 0x2474C50;
const CACHE: [usize; 2] = [0x75E7360, 0x75E7370];
const ALLOCATE: [usize; 2] = [0x4D9F400, 0x4E32440];
const OWNER_TAG: [usize; 2] = [0x555DF10, 0x555DEA0];
const SIDEBAND: [usize; 2] = [0x4F202C0, 0x52234F0];
const FINISH: [usize; 2] = [0x575F0, 0x4E89D70];
const CTX_OFFSET: [usize; 2] = [0x12780, 0x12300];
const CHECKS: &[(usize, usize, u64)] = &[
    (0x4D9F400, 0x20, 0xa86a355c9439dbdc),
    (0x4E32440, 0x20, 0x1feb07554cb07038),
    (0x2474BE0, 0x70, 0x7091f69afa932205),
    (0x2474C50, 0x4B, 0xa1126e62a9d85593),
    (0x2474CC0, 0x28, 0xa1e5f25006ed2918),
    (0x4F202C0, 0x5E, 0x4363a5f1e7db1adf),
    (0x52234F0, 0x10, 0x75b9ff39ca556d69),
    (0x5223500, 0x10B, 0x3e4437c4b4c5cd3c),
    (0x575F0, 0x5E, 0x38e61d6439fda0e9),
    (0x4E89D70, 0x10, 0x93ce1f7f057eee5c),
    (0x4E89D80, 0x76, 0xe560558450077b0d),
];

pub(super) fn checked(base: usize, size: usize) -> bool {
    base != 0
        && base.checked_add(size).is_some()
        && CACHE[1] + 8 <= size
        && CHECKS.iter().all(|&(at, n, hash)| {
            at.checked_add(n).is_some_and(|end| end <= size)
                && crate::ring_outer::fingerprint(unsafe {
                    std::slice::from_raw_parts((base + at) as *const u8, n)
                }) == hash
        })
}

pub(super) fn pressure_checked(base: usize, size: usize) -> bool {
    checked(base,size) && [
        // Native downward bump and graphics sideband reservation body.
        (0x4d9d9a0,0x46,0xddbe65ace8bc8a39),
        (0x4f20320,0x11e,0x88e6b610bef77983),
    ].into_iter().all(|(at,n,hash)| at+n<=size
        && crate::ring_outer::fingerprint(unsafe {
            std::slice::from_raw_parts((base+at) as *const u8,n)
        })==hash)
}

/// The ordinary free-head path can enter either native cache fallback.
/// Check both positive-credit fast paths (and the complete wait bodies)
/// before relying on the exclusively owned embedded cache's credit.
pub(super) fn ready_checked(base: usize, size: usize) -> bool {
    pressure_checked(base,size) && [
        (0x2474ca0,0x12,0x0c1fce2168263c3c),
        (0x2474cf0,0x130,0xb3e4e1b17c8f0d8b),
        (0x2474e20,0x12a,0xc9cb66e710beafb3),
    ].into_iter().all(|(at,n,hash)| at+n<=size
        && crate::ring_outer::fingerprint(unsafe {
            std::slice::from_raw_parts((base+at) as *const u8,n)
        })==hash)
}

/// The native slow helpers' immediate-credit branch and the packet
/// mark-list initialization are the additional rotation contract.
pub(super) fn rotation_checked(base:usize,size:usize)->bool {
    ready_checked(base,size) && [
        (0x49b0,0x182,0x4039285ac342454b),
        (0x31b90,0x192,0x9308a069017f5731),
        (0x4d9f4f0,5,0x99badebf88fba97d),
        (0x4da9f80,0x35,0x64152ec2fec07a34),
        (0x4e8a5cd,0x41,0x79722bc3bf2b5dde),
        (0x4e89e66,0x41,0xbda2af7e9bdf2fcd),
    ].into_iter().all(|(at,n,hash)| at+n<=size
        && crate::ring_outer::fingerprint(unsafe {
            std::slice::from_raw_parts((base+at) as *const u8,n)
        })==hash)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PressureBump {
    node: Node,
    previous: usize,
    record: usize,
    remaining: u32,
    backing:Option<crate::ring_backing::ContextBacking>,
}

/// Exact native downward allocation, aligned relative to the original
/// backing base rather than assuming the absolute address is aligned.
/// No block selection, fence wait or old-node retirement is performed.
fn pressure_bump_geometry(backing: usize, node: Node, cursor: usize, room: u32) -> Option<(usize,u32)> {
    if node.start.checked_add(room as usize)? != cursor
        || room as usize > node.size || node.start < backing { return None; }
    let record=cursor.checked_sub(backing)?.checked_sub(RECORD)? & !7;
    let record=backing.checked_add(record)?;
    let debit=cursor.checked_sub(record)?;
    if debit > room as usize || !node.record(record) { return None; }
    Some((record,room-debit as u32))
}

unsafe fn prepare_current_bump(base: usize, l: usize, class: PoolClass) -> Option<PressureBump> {
    use crate::tracker_close::{read,writable};
    let i=class.index();
    let ctx=l.checked_sub(CTX_OFFSET[i])?;
    l.checked_add(0x9c)?;
    let backing=crate::ring_backing::context_backing(base,ctx)?;
    // This is the actual native lazy entry's caller-owned embedded list.
    // A new ring block would require a different pressure contract.
    if ctx==0
        || read::<u8>(ctx+0xc)?!=1
        || read::<usize>(l+8)?!=0 || read::<usize>(l+0x10)?!=0
        || read::<usize>(l+0x18)?!=0 || read::<usize>(l+0x48)?!=0
        || read::<usize>(base+CACHE[i])?==0
        || !writable(l+8,0x18) || !writable(l+0x90,12) { return None; }
    let at=read::<usize>(l+0x88)?;
    let node=unsafe { node_at(base,at) }?;
    if backing.is_some_and(|b|!b.node_matches(at,node.start,node.size)) {return None;}
    if read::<usize>(at+0x40)?!=ctx || read::<u32>(at+0x20)?==0
        || read::<[usize;2]>(at)?!=[0,0] || read::<u64>(at+0x18)?!=u64::MAX-1
        || !writable(at+0x48,8) { return None; }
    let previous=read::<usize>(at+0x48)?;
    let block_base=backing.map_or_else(||read(base+BLOCK_BASE),|b|Some(b.block_base()))?;
    let (record,remaining)=pressure_bump_geometry(block_base,node,
        read(l+0x90)?,read(l+0x98)?)?;
    if backing.is_some_and(|b|!b.range_matches(record,RECORD)) {return None;}
    if previous!=0 && (!node.record(previous) || previous<record+RECORD)
        || !writable(record,RECORD) { return None; }
    // The original cache/sideband tail must have an independently
    // admitted current packet reservation, not a blocking arena wrap.
    crate::ring_context_release::packet_reservation(l,class==PoolClass::Graphics)?;
    if backing.is_some_and(|b|!b.current_at_commit()) {return None;}
    Some(PressureBump {node,previous,record,remaining,backing})
}

unsafe fn prepare_pressure_bump(base: usize, l: usize) -> Option<PressureBump> {
    let ctx=l.checked_sub(CTX_OFFSET[0])?;
    if crate::tracker_close::read::<usize>(base+0x75defe8)?!=ctx
        || !embedded_cache_ready(l) { return None; }
    unsafe { prepare_current_bump(base,l,PoolClass::Graphics) }
}

/// The native embedded-cache fallback uses the signed upper dword of
/// its existing semaphore. Only the context's exclusive recording
/// owner can consume this cache; submit retirement can return credit.
/// A positive credit means both native scheduler-wait branches are
/// unreachable, even if a different producer wins the shared cache pop.
fn cache_credit_ready(credit: u64, count: u32, index: u32) -> bool {
    let available=(credit>>32) as u32 as i32;
    count!=0 && count<=MAX_NODES as u32 && index<count
        && available>0 && (available as u32)<=count
}

fn embedded_cache_ready(l: usize) -> bool {
    use crate::tracker_close::read;
    let Some(credit_at)=l.checked_add(0x38).filter(|p| p&7==0) else { return false; };
    let Some(entries)=read::<usize>(l+0x28).filter(|&p| p!=0 && p&7==0) else { return false; };
    let Some(count)=read::<u32>(l+0x30) else { return false; };
    let Some(index)=read::<u32>(l+0x40) else { return false; };
    if read::<u64>(credit_at).is_none() { return false; }
    let credit=unsafe { (&*(credit_at as *const AtomicU64)).load(Acquire) };
    if !cache_credit_ready(credit,count,index) { return false; }
    entries.checked_add((index as usize)*8)
        .and_then(read::<usize>).is_some_and(|list| list!=0)
}

/// A zero-credit embedded cache belonging to the actual default graphics
/// context. The context's sole recorder owns the read index. A submit
/// callback may return credit but neither a packet nor a fence is credit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CachePressureTarget {
    pub(crate) list: usize,
    entries: usize,
    count: u32,
    index: u32,
}

impl CachePressureTarget {
    pub(crate) fn owner(self) -> usize { self.list + 0x20 }

    #[cfg(test)]
    pub(crate) fn fixture(list:usize) -> Self {
        Self {list,entries:0x1000,count:2,index:0}
    }
}

fn cache_snapshot(l: usize) -> Option<(CachePressureTarget,u64)> {
    use crate::tracker_close::read;
    let credit_at=l.checked_add(0x38).filter(|p|p&7==0)?;
    l.checked_add(0x48)?;
    if read::<usize>(l+8)?!=0 || read::<usize>(l+0x48)?!=0 { return None; }
    let entries=read::<usize>(l+0x28).filter(|p|*p!=0 && p&7==0)?;
    let count=read::<u32>(l+0x30)?;
    let index=read::<u32>(l+0x40)?;
    if count==0 || count>MAX_NODES as u32 || index>=count { return None; }
    read::<u64>(credit_at)?;
    let credit=unsafe { (&*(credit_at as *const AtomicU64)).load(Acquire) };
    Some((CachePressureTarget {list:l,entries,count,index},credit))
}

fn exhausted_cache(credit:u64)->bool {
    // No existing waiter deficit or assigned semaphore-pool slot.
    credit>>32==0 && credit&0x7f==0x7f
}

pub(super) fn cache_pressure_for_resolver(base:usize)->Option<CachePressureTarget> {
    use crate::tracker_close::read;
    let ctx=read::<usize>(base.checked_add(0x75defe8)?)?;
    if ctx==0 || read::<u8>(ctx.checked_add(0xc)?)?!=1 { return None; }
    let l=ctx.checked_add(CTX_OFFSET[0])?;
    let (target,credit)=cache_snapshot(l)?;
    exhausted_cache(credit).then_some(target)
}

/// Poll only after a real checked handoff of an earlier packet naming
/// this cache. No lock, allocator reservation or native wait is held.
/// The ordinary lazy preflight still rechecks the actual credit and entry.
fn observe_cache_return(target:CachePressureTarget,mut pause:impl FnMut()->bool)->bool {
    loop {
        let Some((now,credit))=cache_snapshot(target.list) else {return false;};
        if now!=target {return false;}
        if cache_credit_ready(credit,now.count,now.index) {
            return embedded_cache_ready(now.list);
        }
        if !exhausted_cache(credit) || !pause() {return false;}
    }
}

pub(super) fn recover_embedded_cache(l:usize,class:PoolClass) {
    if class!=PoolClass::Graphics {return;}
    let Some(target)=crate::tracker_dispatch::take_cache_pressure(l) else {return;};
    let base=BASE.load(Relaxed);
    let Some(ctx)=l.checked_sub(CTX_OFFSET[0]) else {return;};
    if base==0 || crate::tracker_close::read::<usize>(base+0x75defe8)!=Some(ctx)
        || crate::tracker_close::read::<u8>(ctx+0xc)!=Some(1) {return;}
    let deadline=std::time::Instant::now()+std::time::Duration::from_millis(2);
    let mut polls=0;
    let _=observe_cache_return(target,|| {
        polls+=1;
        if polls>128 || std::time::Instant::now()>=deadline {return false;}
        std::thread::yield_now();
        true
    });
}

/// Reserve the exact destination ledger's capacity before claiming a
/// native slot. A later observation cannot invent a missing chain.
fn reserve_bump_ledger(bump: PressureBump) -> bool {
    let Ok(mut held)=ledger().try_lock() else { return false; };
    let Some(chain)=held.0.get_mut(&bump.node.at) else { return false; };
    chain.node==bump.node && chain.revision!=0
        && chain.backing==Some(bump.backing.map(|b|b.epoch()))
        && exact_chain(bump.node,bump.previous,chain)
        && chain.links.len()<MAX_RECORDS && chain.links.try_reserve(1).is_ok()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rotation {
    ctx:usize,
    old:usize,
    old_node:Option<Node>,
    cursor:usize,
    room:u32,
    backing:Option<crate::ring_backing::ContextBacking>,
    credit:usize,
    mark_tail:usize,
}

fn rotation_credit_ready(word:u32)->bool {
    // Original immediate branch: existing reserved A exceeds consumed B.
    // Do not enter global credit acquisition, yield, or scheduler flush.
    (word&0xff)>((word>>8)&0xff)
}

/// Only the already-published scheduler phase is admitted. A parked
/// nibble, other pressure flags, or an unknown phase is a native
/// scheduler operation we cannot replace with a bounded observation.
fn scheduler_credit_state(word:u32)->Option<bool> {
    (word&0xff00_0000==0x0200_0000).then(||rotation_credit_ready(word))
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct SchedulerBinding {
    ctx:usize,
    credit:usize,
    worker:u8,
}

fn scheduler_binding(plan:Rotation,default_ctx:usize,default_credit:usize,
    observed_ctx:usize,worker:u8,observed_credit:usize)->Option<SchedulerBinding> {
    // A default-X resolver can temporarily swap TLS to another context;
    // it does not prove the exclusive recording/job binding required here.
    (default_ctx!=0 && plan.ctx!=0 && plan.credit!=0
        && plan.ctx!=default_ctx && plan.credit!=default_credit
        && plan.ctx==observed_ctx && plan.credit==observed_credit && worker<5)
        .then_some(SchedulerBinding {ctx:plan.ctx,credit:plan.credit,worker})
}

fn sample_scheduler_credit(base:usize,plan:Rotation)->Option<(SchedulerBinding,u32)> {
    use crate::tracker_close::read;
    let (ctx,worker)=crate::ring_handout::current_scheduler_context(base)?;
    if read::<u8>(plan.ctx+0xc)?!=1 {return None;}
    let binding=scheduler_binding(plan,read(base+0x75defe8)?,base+0x75a4828,
        ctx,worker,read(plan.ctx+0x12198)?)?;
    read::<u32>(binding.credit)?;
    let credit=unsafe { (&*(binding.credit as *const AtomicU32)).load(Acquire) };
    Some((binding,credit))
}

/// This path never claims the parked nibble or spends global spare
/// credit. The original scheduler may independently redistribute a
/// real grant while the current recorder still owns its context.
/// Only the exact same published word with actual A>B permits retry.
fn observe_scheduler_grant(binding:SchedulerBinding,initial:u32,
    mut sample:impl FnMut()->Option<(SchedulerBinding,u32)>,
    mut pause:impl FnMut()->bool)->bool {
    if scheduler_credit_state(initial)!=Some(false) {return false;}
    loop {
        let Some((now,credit))=sample() else {return false;};
        if now!=binding {return false;}
        match scheduler_credit_state(credit) {
            Some(true)=>return true,
            Some(false) if pause()=>{},
            _=>return false,
        }
    }
}

fn recover_scheduler_deficit(base:usize,plan:Rotation,initial:u32)->Option<SchedulerBinding> {
    if scheduler_credit_state(initial)!=Some(false) {return None;}
    let (binding,observed)=sample_scheduler_credit(base,plan)?;
    // The grant may have arrived between the failed native predicate
    // and the first TLS-qualified sample.
    if scheduler_credit_state(observed)==Some(true) {return Some(binding);}
    if scheduler_credit_state(observed)!=Some(false) {return None;}
    let deadline=std::time::Instant::now()+std::time::Duration::from_millis(2);
    let mut polls=0;
    observe_scheduler_grant(binding,initial,||sample_scheduler_credit(base,plan),|| {
        polls+=1;
        if polls>128 || std::time::Instant::now()>=deadline {return false;}
        std::thread::yield_now();
        true
    }).then_some(binding)
}

fn scheduler_grant_matches(binding:SchedulerBinding,sample:Option<(SchedulerBinding,u32)>)->bool {
    sample.is_some_and(|(now,credit)|
        now==binding && scheduler_credit_state(credit)==Some(true))
}

fn scheduler_grant_still_ready(base:usize,plan:Rotation,binding:SchedulerBinding)->bool {
    scheduler_grant_matches(binding,sample_scheduler_credit(base,plan))
}

fn rotation_bump_exhausted(backing:usize,node:Node,cursor:usize,room:u32)->bool {
    // For the exact 24-byte, align-8 request, the original relative
    // alignment charges 24 + the low three cursor-offset bits.
    node.start.checked_add(room as usize)==Some(cursor)
        && room as usize<=node.size && node.start>=backing
        && backing&7==0 && node.start&7==0
        && cursor.checked_sub(backing).is_some_and(|offset|
            (room as usize)<RECORD+(offset&7))
}

/// Validate the actual context's owner-mark chain. Only the context
/// writer can append to it. Narrowly refuse prior owner-free marks
/// rather than guessing their relationship to the pending retire chain.
fn rotation_mark_tail(table:crate::ring_owner_release::Table,l:usize,ctx:usize,
    tail:usize)->bool {
    use crate::tracker_close::{read,writable};
    let mut field=l+0x78;
    for _ in 0..table.count.min(MAX_RECORDS) {
        let Some(at)=read::<usize>(field) else {return false;};
        if at==0 {return field==tail && writable(tail,8);}
        if table.node(at).is_none() || read::<usize>(at+0x40)!=Some(ctx)
            || !read::<u32>(at+0x20).is_some_and(|r|r>0)
            || read::<u64>(at+0x18)!=Some(u64::MAX-1)
            || read::<[usize;2]>(at)!=Some([0,0]) {return false;}
        field=at+0x30;
    }
    false
}

unsafe fn prepare_rotation_state(base:usize,l:usize,class:PoolClass)->Option<Rotation> {
    use crate::tracker_close::{read,writable};
    let i=class.index();
    let ctx=l.checked_sub(CTX_OFFSET[i])?;
    l.checked_add(0x9c)?;
    let backing=crate::ring_backing::context_backing(base,ctx)?;
    if ctx==0 || read::<u8>(ctx+0xc)?!=1
        || read::<usize>(l+8)?!=0 || read::<usize>(l+0x10)?!=0
        || read::<usize>(l+0x18)?!=0 || read::<usize>(l+0x48)?!=0
        || read::<usize>(base+CACHE[i])?==0 || !embedded_cache_ready(l)
        || !writable(l+8,0x18) || !writable(l+0x88,20)
        || !writable(ctx+0x121f8,8) {return None;}
    crate::ring_context_release::packet_reservation(l,class==PoolClass::Graphics)?;
    let credit=read::<usize>(ctx+0x12198)?;
    if credit==0 || credit&3!=0 || !writable(credit,4) {return None;}
    let table=crate::ring_owner_release::Table::live(base)?;
    let old=read::<usize>(l+0x88)?;
    let cursor=read::<usize>(l+0x90)?;
    let room=read::<u32>(l+0x98)?;
    let old_node=if old==0 {
        if cursor!=0 || room!=0 {return None;}
        None
    } else {
        let node=unsafe {node_at(base,old)}?;
        if backing.is_some_and(|b|!b.node_matches(old,node.start,node.size)) {return None;}
        // Only a genuine native bump failure, not failure of one of
        // B183's other preflight checks, is eligible for rotation.
        let block_base=backing.map_or_else(||read(base+BLOCK_BASE),|b|Some(b.block_base()))?;
        if !rotation_bump_exhausted(block_base,node,cursor,room)
            || !crate::ring_owner_release::can_rotate_release(table,ctx,old,l+0x80) {return None;}
        Some(node)
    };
    let mark_tail=read::<usize>(ctx+0x121f8)?;
    if !rotation_mark_tail(table,l,ctx,mark_tail) {return None;}
    if backing.is_some_and(|b|!b.current_at_commit()) {return None;}
    Some(Rotation {ctx,old,old_node,cursor,room,credit,mark_tail,backing})
}

unsafe fn prepare_rotation(base:usize,l:usize,class:PoolClass)->Option<Rotation> {
    let plan=unsafe {prepare_rotation_state(base,l,class)}?;
    rotation_credit_ready(unsafe { (&*(plan.credit as *const AtomicU32)).load(Acquire) })
        .then_some(plan)
}

/// New block has already been unlinked by the original lock's owner.
/// Exactly the immediate slow-helper branch: charge B, mark IN_USE,
/// initial reference, append to the current packet owner chain.
/// Publish the new bump and release exactly one prior bump reference.
unsafe fn publish_rotation(l:usize,plan:Rotation,bump:PressureBump,
    commit:impl FnOnce(&mut dyn FnMut()->bool)->bool,
    release:impl FnOnce(usize,usize))->bool {
    if !commit(&mut || unsafe {
        // The block consumer empties the retired serial chain before
        // the slow helper charges and publishes ownership.
        write(bump.node.at+0x48,0);
        (&*(plan.credit as *const AtomicU32)).fetch_add(0x100,AcqRel);
        write(bump.node.at+0x18,usize::MAX-1);
        ((bump.node.at+0x20) as *mut u32).write_unaligned(1);
        write(plan.mark_tail,bump.node.at);
        write(plan.ctx+0x121f8,bump.node.at+0x30);
        // Original block helper publishes an empty chain with no
        // active allocator; the checked lazy tail adds its one record.
        write(l+0x88,bump.node.at);
        write(l+0x90,bump.record);
        ((l+0x98) as *mut u32).write_unaligned(bump.remaining);
        true
    }) {return false;}
    // The original release can acquire other locks or run callbacks.
    // Only the original context/node lifetime spans this boundary.
    if plan.old!=0 {release(plan.ctx,plan.old);}
    true
}

enum RotationAttempt<T> {
    Rotated(T),
    Empty,
    NoNode,
    SerialLanding,
    Refused,
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum RotationShortage { Pool, Node, Serial }

/// An actual empty tagged pop occurs only after the first selected
/// node's old serials have retired. Its remaining obligation is the
/// class slot; it need not acquire a second node/fence proof just to
/// observe independent pool progress. The subsequent rotation still
/// selects and validates the node again.
fn recover_rotation_shortage<R:FnMut()->bool>(shortage:RotationShortage,
    mut ready:R,pool:impl FnOnce(&mut R)->bool,
    node:impl FnOnce(&mut R)->bool)->bool {
    if !ready() {return false;}
    let recovered=match shortage {
        RotationShortage::Pool=>pool(&mut ready),
        RotationShortage::Node|RotationShortage::Serial=>node(&mut ready),
    };
    recovered && ready()
}

fn rotation_pools(base:usize,lifetime:&PoolLifetime)->Option<[PoolIdentity;2]> {
    Some([unsafe {live_pool(base,lifetime,PoolClass::Graphics)}?,
        unsafe {live_pool(base,lifetime,PoolClass::Compute)}?])
}

fn sample_rotation_pools(base:usize)->Option<[PoolIdentity;2]> {
    let lifetime=pool_lifetime().try_read().ok()?;
    rotation_pools(base,&lifetime)
}

/// Retry only a real count-sentinel or native node exhaustion after
/// dropping the entire first selection transaction. The same per-lazy
/// assist budget is shared with current-bump and original fallback.
fn retry_rotation<T>(mut probe:impl FnMut()->RotationAttempt<T>,
    mut recover:impl FnMut(RotationShortage)->bool,assisted:&mut bool)->Option<T> {
    loop {
        match probe() {
            RotationAttempt::Rotated(value)=>return Some(value),
            RotationAttempt::Empty if !*assisted=>{
                *assisted=true;
                if !recover(RotationShortage::Pool) {return None;}
            }
            RotationAttempt::NoNode if !*assisted=>{
                *assisted=true;
                if !recover(RotationShortage::Node) {return None;}
            }
            RotationAttempt::SerialLanding if !*assisted=>{
                *assisted=true;
                if !recover(RotationShortage::Serial) {return None;}
            }
            RotationAttempt::Empty|RotationAttempt::NoNode|RotationAttempt::SerialLanding|RotationAttempt::Refused=>return None,
        }
    }
}

/// Rotate into the actual first eligible native block, with the exact
/// old chain retired before the free-slot CAS. No node is unlinked on
/// refusal. A checked scheduler deficit may recover only by observing an
/// actual independently returned credit, before taking any new lock.
/// No scheduler wait or original block acquisition is replayed.
pub(super) unsafe fn try_rotate_create(l:usize,class:PoolClass,original:Original,
    assisted:&mut bool)->Option<usize> {
    use crate::tracker_close::{read,writable};
    let base=BASE.load(Relaxed);
    let plan=unsafe {prepare_rotation_state(base,l,class)}?;
    let credit=unsafe { (&*(plan.credit as *const AtomicU32)).load(Acquire) };
    let deficit=if rotation_credit_ready(credit) {None} else {
        // This is the actual exhausted-bump path, after full context,
        // cache, packet and owner-chain preflight. No pool lifetime,
        // ring lock, ledger or slot has been claimed by this probe.
        Some(recover_scheduler_deficit(base,plan,credit)?)
    };
    if unsafe {prepare_rotation(base,l,class)}!=Some(plan) {return None;}
    let recovery_binding=std::cell::Cell::new(deficit);
    let recovery_pools=std::cell::Cell::new(None::<[PoolIdentity;2]>);
    // A retry must not turn a pool replacement during the initial
    // selection into an unrelated allocation epoch.
    let initial_pools=sample_rotation_pools(base);
    let (at,(bump,pool,res,lease,producer))=retry_rotation(|| {
      let mut empty=false;
      let mut serial_landing=false;
      let result=crate::ring_handout::try_rotation(plan.ctx,plan.backing,|at|unsafe {
        if prepare_rotation(base,l,class)!=Some(plan) || at==plan.old
            || recovery_binding.get().is_some_and(|b|!scheduler_grant_still_ready(base,plan,b))
            || recovery_pools.get().is_some_and(|p|sample_rotation_pools(base)!=Some(p)) {return None;}
        let node=node_at(base,at)?;
        if plan.backing.is_some_and(|b|!b.node_matches(at,node.start,node.size)) {return None;}
        let token=read::<u64>(at+0x18)?;
        if token!=u64::MAX && !selected_fence_complete(base,token) {return None;}
        let room=u32::try_from(node.size).ok()?;
        let block_base=plan.backing.map_or_else(||read(base+BLOCK_BASE),|b|Some(b.block_base()))?;
        let (record,remaining)=pressure_bump_geometry(block_base,node,
            node.start.checked_add(node.size)?,room)?;
        if plan.backing.is_some_and(|b|!b.range_matches(record,RECORD)) {return None;}
        if !writable(at,STRIDE) || !writable(record,RECORD) {return None;}
        // Complete native serial retirement, not merely a passed
        // node fence. No lifetime lease is held during this scan.
        if !retire_before_rotation(at) {
            // The original selector found a fence-eligible block, but
            // its actual serial chain can still be landing. Only an
            // exact independently admitted receipt opens bounded retry.
            // Discard the probe receipt; recovery will resnapshot under
            // the original lock and wait outside every guard.
            serial_landing=matches!(rotation_selected_chain(at,token),
                crate::ring_handout::NodeAvailability::Wait(_));
            return None;
        }
        let lease=pool_lifetime().try_read().ok()?;
        let pool=live_pool(base,&lease,class)?;
        if recovery_pools.get().is_some_and(|p|rotation_pools(base,&lease)!=Some(p)) {return None;}
        let mut held=ledger().try_lock().ok()?;
        // Retirement dropped its read lease; re-prove every old serial
        // against the now-retained lifetime before claiming a new slot.
        if PoolClass::ALL.into_iter().any(|c|live_pool(base,&lease,c).is_none()) {return None;}
        let head=get(at+0x48);
        let backing=Some(plan.backing.map(|b|b.epoch()));
        if let Some(chain)=held.0.get(&at) {
            if chain.node!=node || chain.revision==0 || chain.backing!=backing || !exact_chain(node,head,chain)
                || !chain.links.iter().all(|s|slot_for(base,&lease,s).is_some_and(|slot|
                    serial_passed(slot.completed(),s.link.serial) && s.epoch.retired())) {return None;}
        } else {
            if node.generation!=0 || head!=0 || token!=u64::MAX || held.0.len()>=MAX_NODES {
                return None;
            }
            // Allocate the map entry before the irrevocable slot CAS.
            // This is a verified fresh original generation, not a
            // promise that the new block has been selected.
            held.empty(node,backing);
        }
        let next=Node {generation:node.generation.wrapping_add(1),..node};
        let mut links=Vec::new();
        links.try_reserve(1).ok()?;
        let revision=next_chain_revision();
        if revision==0 {return None;}
        // Exact credit check at the native selection position. The
        // original B charge occurs after the ring lock is released.
        if !rotation_credit_ready((&*(plan.credit as *const AtomicU32)).load(Acquire))
            || recovery_binding.get().is_some_and(|b|!scheduler_grant_still_ready(base,plan,b)) {return None;}
        let (res,producer)=match reserve_live_slot_if(pool,base+class.head(),plan.backing,||
            recovery_binding.get().is_none_or(|b|scheduler_grant_still_ready(base,plan,b))) {
            Pop::Reserved(pair)=>pair,
            Pop::Empty=>{empty=true; return None;},
            Pop::LostPublication=>fault("rotation lost committed allocator ownership"),
            _=>return None,
        };
        // Old chain is retired and no other ring user can select this
        // node until unlink. Establish the new generation's empty ledger.
        *held.0.get_mut(&at).expect("preallocated rotation ledger")=Chain {node:next,links,complete:true,revision,backing};
        Some((PressureBump {node:next,previous:0,record,remaining,backing:plan.backing},pool,res,lease,producer))
      });
      // No pool lifetime, owner or original ring lock survived an
      // empty attempt. Independently retired prior slots remain real.
      match result {
          crate::ring_handout::RotationSelection::Rotated(at,value)=>RotationAttempt::Rotated((at,value)),
          crate::ring_handout::RotationSelection::NoNode=>RotationAttempt::NoNode,
          crate::ring_handout::RotationSelection::LostPublication(_)=>fault("rotation lost committed backing publication"),
          crate::ring_handout::RotationSelection::Refused if empty=>RotationAttempt::Empty,
          crate::ring_handout::RotationSelection::Refused if serial_landing=>RotationAttempt::SerialLanding,
          crate::ring_handout::RotationSelection::Refused=>RotationAttempt::Refused,
      }
    },|shortage| {
        let Some(pools)=initial_pools else {return false;};
        let same_plan=||sample_rotation_pools(base)==Some(pools)
            && unsafe {prepare_rotation(base,l,class)}==Some(plan);
        if !same_plan() {return false;}
        recovery_pools.set(Some(pools));
        // Source map §12.4: the worker releases the scheduler queue
        // lock before binding the job's contexts. Extend the existing
        // nondefault grant-qualified recovery to a genuine pool shortage,
        // not just missing nodes or old serials. This is still bounded;
        // it does not prove absence of arbitrary transitive outer locks.
        if let Some((binding,credit))=sample_scheduler_credit(base,plan) {
            if scheduler_credit_state(credit)!=Some(true)
                || recovery_binding.get().is_some_and(|old|old!=binding) {return false;}
            recovery_binding.set(Some(binding));
            let still_ready=||same_plan() && scheduler_grant_still_ready(base,plan,binding);
            return recover_rotation_shortage(shortage,still_ready,|ready| {
                // B202 can observe an exact active-popped receipt even
                // before its independent landing ticket is published.
                // It returns only a real free head, never a node or grant.
                if !bounded_landing_progress_enabled() {return false;}
                crate::ring_handout::recover_for_original_lazy_while(class,&mut *ready);
                pool_head(class)==PoolHead::Available
            },|ready|crate::ring_handout::recover_for_rotation(class,ready));
        }
        // Default/otherwise unbound contexts gain no new node/serial
        // waiting path. Preserve only the earlier pool-only assist,
        // with the same plan and both pool identities rechecked.
        if shortage!=RotationShortage::Pool || recovery_binding.get().is_some() {return false;}
        crate::ring_handout::recover_for_original_lazy_while(class,same_plan);
        same_plan() && pool_head(class)==PoolHead::Available
    },assisted)?;
    unsafe {
        let release:unsafe extern "win64" fn(usize,usize)->u8=std::mem::transmute(base+0x4d9f4f0);
        if !publish_rotation(l,plan,bump,|publish| {
            let mut transaction=|| at==bump.node.at && node_at(base,at)==Some(bump.node)
                && get(at+0x40)==plan.ctx && publish();
            match plan.backing {Some(b)=>b.with_commit(&mut transaction),None=>transaction()}
        },|ctx,old| {release(ctx,old);}) {
            fault("rotation lost committed node/backing identity");
        }
        Some(finish_current_bump(base,l,original,bump,pool,res,lease,producer))
    }
}

/// Linearize the native push+pop pair without exposing a reusable
/// intermediate slot. Empty head is still the exact count sentinel;
/// only the original pop's high tag advances. A concurrent push or
/// pop invalidates this one-shot claim before serial mutation.
fn claim_empty_head(head: &AtomicU64, count: u32, observed: u64) -> bool {
    observed as u32==count && head.compare_exchange(observed,
        observed.wrapping_add(1u64<<32),AcqRel,Acquire).is_ok()
}

unsafe fn reserve_retired_slot(slot: Slot, serial: u32) -> bool {
    if unsafe { slot.current() } != serial || unsafe { slot.completed() }.wrapping_add(1)!=serial {
        return false;
    }
    let head=unsafe { &*(slot.head as *const AtomicU64) };
    let old=head.load(Acquire);
    if !claim_empty_head(head,slot.count,old) { return false; }
    // The slot lock excludes the native serial-wait Reset. No original
    // pop sees this slot; its former serial is passed, new serial owned.
    unsafe {
        (&*((slot.at+0x2c) as *const AtomicU32)).store(slot.count,Relaxed);
        (&*((slot.at+0xc) as *const AtomicU32)).store(serial,Release);
        (&*((slot.at+8) as *const AtomicU32)).store(serial.wrapping_add(1),Release);
    }
    true
}

enum DirectAttempt<T> { Reserved(T), Retry, Refused }

/// The immediate direct transfer is a normal ownership probe. Only
/// its optional continuation spends the per-lazy pool assist, shared
/// with the ordinary pop, rotation and original fallback. No ticket
/// wait can survive a refused observation or exceed the same deadline.
fn retry_direct_transfer<T,W>(deadline:std::time::Instant,
    assisted:&mut bool,mut probe:impl FnMut()->DirectAttempt<T>,
    mut ticket:impl FnMut()->Option<W>,
    mut wait:impl FnMut(W,std::time::Instant)->bool,
    replenish:impl FnOnce())->Option<T> {
    let mut started=false;
    let mut waits=0;
    let result=(|| {
        for attempt in 0..32 {
            if attempt!=0 && std::time::Instant::now()>=deadline {return None;}
            match probe() {
                DirectAttempt::Reserved(value)=>return Some(value),
                DirectAttempt::Refused=>return None,
                DirectAttempt::Retry=>{}
            }
            if attempt==31 || std::time::Instant::now()>=deadline || (!started && *assisted) {
                return None;
            }
            started=true;
            *assisted=true;
            if let Some(obligation)=ticket() {
                if waits==2 {return None;}
                waits+=1;
                if !wait(obligation,deadline) {return None;}
            } else {
                std::thread::yield_now();
            }
        }
        None
    })();
    // The direct target may never land while an unrelated class slot
    // already has. Retain the usual final nonblocking pool scan, not
    // a second independent wait budget or a manufactured free head.
    if started && result.is_none() {replenish();}
    result
}

/// Only on the actual outer resolve path after a targeted submission.
/// Refusal before the ownership transaction leaves the native lazy
/// publisher unchanged. Once committed, enter its already-allocated
/// branch exactly once, with the exact new producer epoch.
pub(super) unsafe fn try_pressure_create(l: usize, original: Original, target: &PressureTarget,
    assisted:&mut bool) -> Option<usize> {
    let base=BASE.load(Relaxed);
    let bump=unsafe { prepare_pressure_bump(base,l) }?;
    let deadline=std::time::Instant::now()+std::time::Duration::from_millis(2);
    let (lease,producer)=retry_direct_transfer(deadline,assisted,|| {
        if pool_head(PoolClass::Graphics)!=PoolHead::Empty
            || unsafe {prepare_pressure_bump(base,l)}!=Some(bump) {return DirectAttempt::Refused;}
        let reserved=crate::ring_handout::with_completed_pressure_target(target,|| unsafe {
            if prepare_pressure_bump(base,l)!=Some(bump) { return None; }
            claim_pressure_target(target,bump.node,bump.previous,|stamp,slot| {
                match bump.backing {
                    Some(b)=>b.with_commit(||reserve_retired_slot(slot,stamp.link.serial)),
                    None=>reserve_retired_slot(slot,stamp.link.serial),
                }
            })
        });
        reserved.map_or(DirectAttempt::Retry,DirectAttempt::Reserved)
    },||target.stamp.epoch.bounded_landing_wait(target.stamp.com),
        |wait,deadline|wait.wait_until(deadline),|| {
            if unsafe {prepare_pressure_bump(base,l)}==Some(bump) {
                let _=crate::ring_handout::replenish_for_lazy(PoolClass::Graphics);
            }
        })?;
    let res=Reservation { at:target.stamp.link.allocator,com:target.stamp.com,
        serial:target.stamp.link.serial.wrapping_add(1) };
    Some(unsafe { finish_current_bump(base,l,original,bump,target.stamp.pool,res,lease,producer) })
}

/// Preserve the native cursor -> owner tag -> chain publication order.
/// Each finite write batch gets its own lease. Losing the occurrence
/// after the irrevocable slot transfer is terminal; do not replay.
unsafe fn publish_current_bump(l:usize,bump:PressureBump,res:Reservation,
    mut commit:impl FnMut(&mut dyn FnMut()->bool)->bool,
    tag:impl FnOnce())->bool {
    if !commit(&mut || unsafe {
        write(l+0x90,bump.record);
        ((l+0x98) as *mut u32).write_unaligned(bump.remaining);
        true
    }) {return false;}
    tag();
    commit(&mut || unsafe {
        write(bump.record,bump.previous);
        write(bump.record+8,res.at);
        ((bump.record+0x10) as *mut u32).write_unaligned(res.serial);
        write(l+0x10,bump.node.at);
        write(bump.node.at+0x48,bump.record);
        write(l+8,res.at);
        true
    })
}

/// The same native post-pop continuation for direct retirement and for
/// an ordinary checked free-head acquisition. No allocator reset or
/// second pop is replayed, and no context bytes were written until
/// the caller's actual native slot transaction committed.
unsafe fn finish_current_bump(base: usize,l: usize,original: Original,bump: PressureBump,
    pool: PoolIdentity,res: Reservation,lease: RwLockReadGuard<'static,PoolLifetime>,
    producer: victory_gpu::list::AllocatorProducer) -> usize {
    let allocator=res.at;
    let serial=res.serial;
    let i=pool.class.index();
    let ctx=l-CTX_OFFSET[i];
    unsafe {
        // Consume the already-proved native bump reservation. This
        // context's owner is the current resolver thread throughout.
        if !publish_current_bump(l,bump,res,|publish| {
            let mut transaction=|| node_at(base,bump.node.at)==Some(bump.node)
                && get(bump.node.at+0x40)==ctx && get(bump.node.at+0x48)==bump.previous
                && get(l+0x88)==bump.node.at && get(l+8)==0 && get(l+0x10)==0
                && publish();
            match bump.backing {Some(b)=>b.with_commit(&mut transaction),None=>transaction()}
        },|| {
            let tag:unsafe extern "win64" fn(usize,usize,usize)=
                std::mem::transmute(get(get(res.com)+0x48));
            tag(res.com,base+OWNER_TAG[i],ctx);
        }) {
            fault("ring backing changed after committed allocator ownership");
        }
        // Native lazy's nonzero-allocator branch performs its actual
        // cache ResetX, sideband and finish, but never pops the pool.
        let result=original(l);
        // ResetX/sideband may have changed the mapping. Qualify the
        // exact original record readback under a fresh finite lease,
        // before touching record memory or taking host/ledger locks.
        let mut list=0;
        let mut readback=|| {
            list=get(l+0x48);
            get(l+8)==allocator && get(l+0x10)==bump.node.at
                && get(allocator)==res.com && get32(allocator+8)==serial
                && node_at(base,bump.node.at)==Some(bump.node)
                && get(bump.node.at+0x48)==bump.record
                && read_link(bump.node,bump.record)==Some(Link { at:bump.record,next:bump.previous,allocator,serial })
        };
        if !match bump.backing {Some(b)=>b.with_commit(&mut readback),None=>readback()} {
            fault("direct pressure native tail changed reserved identity");
        }
        let epoch=producer.finish_native_tail(list)
            .unwrap_or_else(||fault("direct pressure native tail lost exact ResetX producer"));
        let stamp=Stamp { link:Link { at:bump.record,next:bump.previous,allocator,serial },
            com:res.com,epoch,pool };
        // The original caller still owns this active node. A contended
        // ledger means missing provenance, not a fabricated stamp or a
        // replay of the already consumed producer; the actual chain
        // check will reject the stale ledger.
        if let Ok(mut held)=ledger().try_lock() {
            held.publish(bump.node,Some(stamp),false,Some(bump.backing.map(|b|b.epoch())));
            CAPTURED.fetch_add(1,Relaxed);
        } else { MISSING.fetch_add(1,Relaxed); }
        drop(lease);
        result
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Pop<T> {
    Reserved(T),
    Empty,
    Refused,
    Contended,
    // A successful native CAS or a contradictory reported reservation
    // cannot be treated as an ordinary refusal followed by native replay.
    LostPublication,
}

enum Claim<T> {
    Reserved(T),
    Refused,
    Contended,
}

/// Read only indices within the live count. The original low dword is
/// the next index and the high dword increments on a successful pop.
/// Re-read the exact head on every failed CAS or stale observation.
#[cfg(test)]
fn tagged_pop<T>(
    head: &AtomicU64,
    count: usize,
    read: impl FnMut(usize) -> Option<(u32, T)>,
) -> Pop<T> {
    tagged_pop_with(head, count, read, |value, commit| {
        if commit() { Claim::Reserved(value) } else { Claim::Contended }
    })
}

fn tagged_pop_with<T, U>(
    head: &AtomicU64,
    count: usize,
    mut read: impl FnMut(usize) -> Option<(u32, T)>,
    mut claim: impl FnMut(T, &mut dyn FnMut() -> bool) -> Claim<U>,
) -> Pop<U> {
    for _ in 0..128 {
        let old = head.load(Acquire);
        match classify_head(old, count) {
            PoolHead::Empty => return Pop::Empty,
            PoolHead::Unknown => return Pop::Refused,
            PoolHead::Available => {}
        }
        let index = old as u32 as usize;
        let Some((next, value)) =
            read(index).filter(|(next, _)| (*next as usize) <= count && (*next as usize) != index)
        else {
            if head.load(Acquire) != old {
                continue;
            }
            return Pop::Refused;
        };
        let new = ((old & 0xffffffff00000000) | u64::from(next)).wrapping_add(1u64 << 32);
        let mut attempted = false;
        let mut committed = false;
        let result = claim(value, &mut || {
            if attempted { return false; }
            attempted = true;
            committed = head.compare_exchange(old, new, AcqRel, Acquire).is_ok();
            committed
        });
        match result {
            Claim::Reserved(value) if committed => return Pop::Reserved(value),
            Claim::Reserved(_) => return Pop::LostPublication,
            // A successful CAS is irrevocable; never retry or return
            // an apparent ordinary contention after an ownership transfer.
            _ if committed => return Pop::LostPublication,
            Claim::Refused if head.load(Acquire) == old => return Pop::Refused,
            Claim::Refused | Claim::Contended => continue,
        }
    }
    Pop::Contended
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reservation {
    at: usize,
    com: usize,
    serial: u32,
}

/// Caller owns the live pool lifetime read guard. A current serial
/// exactly one beyond completed is necessary, not sufficient; only a
/// registered quiescent synthetic allocator can enter the new epoch.
#[cfg(test)]
unsafe fn pop_slot(
    pool: PoolIdentity,
    head_at: usize,
    idle: impl Fn(usize) -> bool,
) -> Pop<Reservation> {
    unsafe { pop_slot_with(pool, head_at, |reservation, commit| {
        if !idle(reservation.com) { return Claim::Refused; }
        if commit() { Claim::Reserved(reservation) } else { Claim::Contended }
    }) }
}

unsafe fn pop_slot_with<T>(
    pool: PoolIdentity,
    head_at: usize,
    mut claim: impl FnMut(Reservation, &mut dyn FnMut() -> bool) -> Claim<T>,
) -> Pop<T> {
    let head = unsafe { &*(head_at as *const AtomicU64) };
    tagged_pop_with(head, pool.count, |index| unsafe {
        let at = pool.start.checked_add(index.checked_mul(SLOT_STRIDE)?)?;
        let slot = Slot::of(pool.start, pool.count, head_at, at, pool.class)?;
        let current = slot.current();
        if current != slot.completed().wrapping_add(1) {
            return None;
        }
        let com = get(at);
        if com == 0 {
            return None;
        }
        let next = (&*((at + 0x2c) as *const AtomicU32)).load(Acquire);
        Some((
            next,
            (Reservation {
                at,
                com,
                serial: current,
            }, next),
        ))
    }, |(reservation, next), commit| unsafe {
        // Revalidate the original slot identity inside the actual host
        // owner admission transaction, immediately before the head CAS.
        let Some(slot) = Slot::of(pool.start, pool.count, head_at, reservation.at, pool.class) else {
            return Claim::Refused;
        };
        let mut identity_changed = false;
        let result = claim(reservation, &mut || {
            identity_changed = !(get(slot.at) == reservation.com
                && slot.current() == reservation.serial
                && slot.completed().wrapping_add(1) == reservation.serial
                && (&*((reservation.at + 0x2c) as *const AtomicU32)).load(Acquire) == next);
            !identity_changed && commit()
        });
        // If the tagged head also changed, the outer loop will reread it.
        // Otherwise a changed identity/link is corruption, not contention.
        if identity_changed { Claim::Refused } else { result }
    })
}

fn reserve_live_slot(pool: PoolIdentity, head_at: usize) -> Pop<(Reservation, victory_gpu::list::AllocatorProducer)> {
    reserve_live_slot_if(pool,head_at,None,||true)
}

fn guarded_owner_commit(admit:&mut impl FnMut()->bool,commit:&mut dyn FnMut()->bool,
    refused:&mut bool)->bool {
    *refused=!admit();
    !*refused && commit()
}

/// Revalidate a scheduler grant inside the actual owner admission
/// transaction, immediately before the tagged free-head CAS. A lost
/// grant is ordinary refusal before ownership; no native B credit
/// or scheduler word is changed by this check.
fn reserve_live_slot_if(pool: PoolIdentity, head_at: usize, backing:Option<crate::ring_backing::ContextBacking>,mut admit:impl FnMut()->bool)
    -> Pop<(Reservation, victory_gpu::list::AllocatorProducer)> {
    unsafe {
        pop_slot_with(pool,head_at,|reservation,commit| {
            let mut refused=false;
            let result=victory_gpu::list::reserve_allocator_pool(reservation.com,|| {
                let mut entered=false;
                let mut transaction=|| {
                    entered=true;
                    guarded_owner_commit(&mut admit,commit,&mut refused)
                };
                let committed=match backing {
                    Some(b)=>b.with_commit(&mut transaction),
                    None=>transaction(),
                };
                if !entered {refused=true;}
                committed
            });
            match result {
                victory_gpu::list::AllocatorPoolClaim::Reserved(producer) => Claim::Reserved((reservation,producer)),
                victory_gpu::list::AllocatorPoolClaim::Contended if refused => Claim::Refused,
                victory_gpu::list::AllocatorPoolClaim::Contended => Claim::Contended,
                victory_gpu::list::AllocatorPoolClaim::Refused => Claim::Refused,
            }
        })
    }
}

/// Reclaim only after a real checked pop observes the count sentinel.
/// Even a successful assistance scan is not a claim. Drop all
/// probe-owned locks before assistance and retry the actual tagged CAS.
/// On unsupported or exhausted cases no allocator ownership moved.
fn guarded_pop_with_recovery<T>(
    mut probe: impl FnMut() -> Pop<T>,
    mut recover: impl FnMut(),
    assisted: &mut bool,
) -> Pop<T> {
    let mut contention=0;
    loop {
        match probe() {
            Pop::Empty if !*assisted => {
                *assisted=true;
                recover();
            }
            Pop::Contended if contention<3 => {
                contention+=1;
                std::thread::yield_now();
            }
            result => return result,
        }
    }
}

/// Ordinary graphics and compute lazy recording: use the actual pool
/// free-head CAS, including after independent pressure replenishment.
/// This is NOT the resolver's direct retirement path. The native
/// allocator's current serial/epoch already belongs to a free slot.
/// Preflight the bump, ledger and embedded-cache credit before claiming
/// anything. No native ring lock or scheduler wait is held by a probe.
pub(super) unsafe fn try_ready_create(l: usize, class: PoolClass, original: Original,
    assisted: &mut bool) -> Option<usize> {
    let base=BASE.load(Relaxed);
    let pop=guarded_pop_with_recovery(|| {
        let Ok(lease)=pool_lifetime().try_read() else { return Pop::Contended; };
        let Some(pool)=(unsafe { live_pool(base,&lease,class) }) else { return Pop::Refused; };
        let Some(bump)=(unsafe { prepare_current_bump(base,l,class) }) else { return Pop::Refused; };
        if !embedded_cache_ready(l) || !reserve_bump_ledger(bump) { return Pop::Refused; }
        match reserve_live_slot_if(pool,base+class.head(),bump.backing,||true) {
            Pop::Reserved((res,producer)) => Pop::Reserved((bump,pool,res,lease,producer)),
            Pop::Empty => Pop::Empty,
            Pop::Refused => Pop::Refused,
            Pop::Contended => Pop::Contended,
            Pop::LostPublication => Pop::LostPublication,
        }
    },|| crate::ring_handout::recover_for_original_lazy(class),assisted);
    match pop {
        Pop::Reserved((bump,pool,res,lease,producer)) =>
            Some(unsafe { finish_current_bump(base,l,original,bump,pool,res,lease,producer) }),
        Pop::LostPublication => fault("ordinary checked pop lost committed ownership"),
        Pop::Empty | Pop::Refused | Pop::Contended => None,
    }
}

/// Retain the exact allocation through the original cache and sideband
/// calls. Never hold this read lease while taking the ring lock to
/// replenish: that lock already takes a nonblocking pool read lease.
fn acquire(
    base: usize,
    class: PoolClass,
) -> Option<(RwLockReadGuard<'static, PoolLifetime>, Reservation, victory_gpu::list::AllocatorProducer)> {
    let mut contention = 0;
    loop {
        let lease = pool_lifetime().try_read().ok()?;
        let pool = unsafe { live_pool(base, &lease, class) }?;
        match reserve_live_slot(pool,base+class.head()) {
            Pop::Reserved((res, producer)) => return Some((lease, res, producer)),
            Pop::LostPublication => fault("strict checked pop lost committed ownership"),
            Pop::Refused => return None,
            Pop::Contended => {
                drop(lease);
                contention += 1;
                if contention >= 128 { return None; }
                std::thread::yield_now();
            }
            Pop::Empty => {
                drop(lease);
                if crate::ring_handout::replenish_for_lazy(class)
                    || pool_head(class) == PoolHead::Available {
                    // Availability is not a reservation. Retry the CAS.
                    contention += 1;
                    if contention >= 128 { return None; }
                    continue;
                }
                let Some(wait) = crate::ring_handout::landing_for_lazy(class) else {
                    // A producer can finish between the first scan and
                    // the receipt snapshot. Retry actual slot retirement
                    // before deciding no independently provable path exists.
                    if crate::ring_handout::replenish_for_lazy(class)
                        || pool_head(class) == PoolHead::Available {
                        contention += 1;
                        if contention >= 128 { return None; }
                        continue;
                    }
                    return None;
                };
                if !wait.wait() { return None; }
                // Only an exact independently landing epoch could wake
                // this wait. Revalidate the original token, pool generation
                // and head before taking a slot; no completion is invented.
                contention = 0;
            }
        }
    }
}

unsafe fn write(at: usize, value: usize) {
    unsafe { (at as *mut usize).write_unaligned(value) }
}

fn fault(reason: &str) -> ! {
    // Original lazy callers have no null-list/failure continuation.
    // Do not return fake success or retry a partially mutated original.
    eprintln!("VIctory: strict allocator acquisition refused: {reason}");
    std::process::abort()
}

/// Original order: allocate the chain record from the context's ring,
/// acquire a real slot, associate it with the record and current list,
/// then run the original cache/reset, sideband and finish operations.
/// The original unchecked pop cannot run after strict selection starts.
pub(super) unsafe fn create(l: usize, compute: bool) -> usize {
    let base = BASE.load(Relaxed);
    let i = usize::from(compute);
    let class = if compute {
        PoolClass::Compute
    } else {
        PoolClass::Graphics
    };
    let ctx = l
        .checked_sub(CTX_OFFSET[i])
        .filter(|&p| p != 0)
        .unwrap_or_else(|| fault("invalid list context"));
    if base == 0 || l.checked_add(0x58).is_none() || unsafe { get(l + 8) } != 0 {
        fault("unexpected lazy entry state");
    }
    unsafe {
        let allocate: unsafe extern "win64" fn(usize, u32, u32) -> usize =
            std::mem::transmute(base + ALLOCATE[i]);
        let record = allocate(ctx, RECORD as u32, 8);
        let block_base = get(base + BLOCK_BASE);
        let size = get32(base + SIZE) as usize;
        let index = record
            .checked_sub(block_base)
            .and_then(|offset| offset.checked_div(size))
            .filter(|&index| index < get32(base + COUNT) as usize)
            .unwrap_or_else(|| fault("record outside ring allocation"));
        let node_at_address = get(base + TABLE)
            .checked_add(
                index
                    .checked_mul(STRIDE)
                    .unwrap_or_else(|| fault("node offset overflow")),
            )
            .unwrap_or_else(|| fault("node address overflow"));
        let node = node_at(base, node_at_address)
            .filter(|node| node.record(record))
            .unwrap_or_else(|| fault("record outside live node"));
        let previous = get(node.at + 0x48);
        if previous == record || (previous != 0 && !node.record(previous)) {
            fault("invalid previous chain head");
        }
        let (lease, res, producer) =
            acquire(base, class).unwrap_or_else(|| fault("no provably available allocator slot"));
        // No original replay past the real ring allocation or slot pop.
        // Initialize the entire record before exposing its head.
        let tag: unsafe extern "win64" fn(usize, usize, usize) =
            std::mem::transmute(get(get(res.com) + 0x48));
        tag(res.com, base + OWNER_TAG[i], ctx);
        if get32(res.at + 8) != res.serial || get(res.at) != res.com {
            fault("reserved allocator identity changed");
        }
        write(record, previous);
        write(record + 8, res.at);
        (record.wrapping_add(0x10) as *mut u32).write_unaligned(res.serial);
        write(l + 0x10, node.at);
        write(node.at + 0x48, record);
        write(l + 8, res.at);

        let cache_pop: unsafe extern "win64" fn(usize, usize) -> usize =
            std::mem::transmute(base + CACHE_POP);
        let cache_create: unsafe extern "win64" fn(usize, usize, usize) -> usize =
            std::mem::transmute(base + CACHE_CREATE);
        let cache = get(base + CACHE[i]);
        if cache == 0 {
            fault("missing original list cache");
        }
        let mut entry = cache_pop(cache, res.at);
        let cache_owner = if entry == 0 {
            let embedded = l + 0x20;
            entry = cache_create(embedded, ctx, res.at);
            embedded
        } else {
            get(base + CACHE[i])
        };
        if entry == 0 {
            fault("original cache failed to publish list entry");
        }
        let list = get(entry);
        if list == 0 {
            fault("original cache returned null list");
        }
        let epoch = producer.recording_epoch(list)
            .unwrap_or_else(|| fault("original cache did not consume the reserved allocator through exact list ResetX"));
        write(l + 0x50, entry);
        write(l + 0x48, list);
        let sideband: unsafe extern "win64" fn(usize) -> usize =
            std::mem::transmute(base + SIDEBAND[i]);
        let side = sideband(l);
        if side == 0 || side.checked_add(0x29).is_none() {
            fault("missing original sideband");
        }
        (side as *mut u8).write(0);
        write(side + 8, list);
        write(side + 0x18, cache_owner);
        write(side + 0x10, entry);
        ((side + 0x28) as *mut u8).write(0);
        let finish: unsafe extern "win64" fn(usize) -> usize =
            std::mem::transmute(base + FINISH[i]);
        let result = finish(ctx);
        // Record provenance only after the actual list/reset exists.
        // The lease protects the allocator array until this finishes.
        if !lazy_after_locked(l, &lease, Some(&epoch)) || !producer.finish(list) {
            fault("reserved allocator producer lost before exact chain publication");
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn b184_rotation_requires_genuine_exhaustion_and_existing_credit() {
        let node=Node {at:1,generation:7,start:0x1000,size:0x1000};
        for room in 0..24 {
            assert!(rotation_bump_exhausted(0x1000,node,node.start+room as usize,room));
        }
        for room in 24..64 {
            assert!(!rotation_bump_exhausted(0x1000,node,node.start+room as usize,room));
        }
        assert!(!rotation_bump_exhausted(0x1000,node,0x1100,2));
        assert!(!rotation_bump_exhausted(0x1001,node,0x1000,0));
        assert!(rotation_credit_ready(0xf2030102));
        assert!(rotation_credit_ready(0x00feff));
        for word in [0,0x101,0x201,0xffff,0xf2030000] {
            assert!(!rotation_credit_ready(word));
        }
    }

    #[test]
    fn b184_rotated_block_publishes_credit_mark_and_old_release_in_order() {
        use crate::ring_owner_release::{Table,can_rotate_release,release};
        for class in PoolClass::ALL {
            for refs in [1u32,2] {
                let mut ctx_mem=vec![0usize;0x13000/8];
                let ctx=ctx_mem.as_mut_ptr() as usize;
                let l=ctx+CTX_OFFSET[class.index()];
                let mut nodes=[[0usize;11];2];
                let old=nodes.as_mut_ptr() as usize;
                let new=old+STRIDE;
                let mut backing=[0u64;64];
                let start=backing.as_mut_ptr() as usize;
                let block=256;
                let table=Table::test_table(old,2,start,block);
                let credit=AtomicU32::new(0x42030102);
                let plan=Rotation {ctx,old,old_node:None,cursor:0,room:0,backing:None,credit:&credit as *const _ as usize,mark_tail:old+0x30};
                let node=Node {at:new,generation:9,start:start+block,size:block};
                let (record,remaining)=pressure_bump_geometry(start,node,node.start+block,block as u32).unwrap();
                let bump=PressureBump {node,previous:0,record,remaining,backing:None};
                unsafe {
                    write(old+0x10,start);
                    write(old+0x18,usize::MAX-1);
                    ((old+0x20) as *mut u32).write(refs);
                    write(old+0x40,ctx);
                    write(new+0x10,node.start);
                    write(new+0x40,ctx);
                    write(new+0x48,0x5555);
                    write(l+0x78,old);
                    write(ctx+0x121f8,plan.mark_tail);
                    write(ctx+0x12200,l+0x80);
                    write(l+0x88,old);
                    write(l+0x90,start);
                    assert!(rotation_mark_tail(table,l,ctx,plan.mark_tail));
                    assert!(can_rotate_release(table,ctx,old,l+0x80));
                    let before_ctx=ctx_mem.clone();
                    let before_nodes=nodes;
                    assert!(!publish_rotation(l,plan,bump,|_|false,|_,_|panic!("release after lost publication")));
                    assert_eq!(ctx_mem,before_ctx);
                    assert_eq!(nodes,before_nodes);
                    assert_eq!(credit.load(Acquire),0x42030102);
                    let leased=std::cell::Cell::new(false);
                    assert!(publish_rotation(l,plan,bump,|publish| {
                        assert!(!leased.replace(true));
                        let result=publish();
                        leased.set(false);
                        result
                    },|owner,at| {
                        assert!(!leased.get(),"native release must run outside the lease");
                        assert_eq!((owner,at),(ctx,old));
                        assert_eq!(credit.load(Acquire),0x42030202);
                        assert_eq!(get(l+0x88),new);
                        assert_eq!(get(l+0x90),record);
                        assert_eq!(get32(l+0x98),remaining);
                        assert_eq!(get(old+0x30),new);
                        assert_eq!(get(ctx+0x121f8),new+0x30);
                        assert_eq!(get(new+0x48),0);
                        assert_eq!(get(new+0x18),usize::MAX-1);
                        assert_eq!(get32(new+0x20),1);
                        assert_eq!(release(Some(table),owner,at,||panic!("original fallback")),u8::from(refs==1));
                    }));
                    assert_eq!(get32(old+0x20),refs-1);
                    assert_eq!(get(l+0x80),if refs==1 {old}else{0});
                    assert_eq!(get32(ctx+0x12208),u32::from(refs==1));
                    assert_eq!(get(old+0x40),if refs==1 {0}else{ctx});
                    assert_eq!(get(l+8),0);
                    assert_eq!(get(l+0x10),0);
                }
            }
        }
    }

    #[test]
    fn b206_current_bump_leases_each_publication_not_native_tag() {
        use std::cell::Cell;
        // The original owner survives both finite transactions. Inject
        // lease loss before the cursor or after the actual tag callback.
        for fail in [Some(0),Some(1),None] {
            let mut list=[0usize;20];
            let mut node=[0usize;11];
            let mut record=[0xdeadbeefusize;3];
            let l=list.as_mut_ptr() as usize;
            let at=node.as_mut_ptr() as usize;
            let start=record.as_mut_ptr() as usize;
            let bump=PressureBump {node:Node {at,generation:1,start,size:RECORD},
                previous:0x1000,record:start,remaining:0x30,backing:None};
            let res=Reservation {at:0x2000,com:0x3000,serial:17};
            list[0x98/8]=0xaabbccdd00000000;
            node[0x48/8]=bump.previous;
            let original_list=list;
            let original_node=node;
            let original_record=record;
            let attempts=Cell::new(0);
            let active=Cell::new(false);
            let tagged=Cell::new(false);
            let result=unsafe {publish_current_bump(l,bump,res,|publish| {
                let phase=attempts.get();
                attempts.set(phase+1);
                if fail==Some(phase) {return false;}
                assert!(!active.replace(true));
                assert_eq!(tagged.get(),phase==1);
                let result=publish();
                active.set(false);
                result
            },|| {
                assert!(!active.get(),"native tag must run outside the lease");
                assert!(!tagged.replace(true));
                assert_eq!(get(l+0x90),start);
                assert_eq!(get32(l+0x98),bump.remaining);
                assert_eq!(get(l+8),0);
                assert_eq!(get(at+0x48),bump.previous);
                assert_eq!(get(start),original_record[0]);
            })};
            assert_eq!(result,fail.is_none());
            assert_eq!(tagged.get(),fail!=Some(0));
            assert!(!active.get());
            if fail==Some(0) {
                assert_eq!(list,original_list);
            } else {
                assert_eq!(list[0x90/8],start);
                assert_eq!(list[0x98/8],0xaabbccdd00000030);
            }
            if fail.is_some() {
                assert_eq!(node,original_node);
                assert_eq!(record,original_record);
                assert_eq!(list[1],0);
                assert_eq!(list[2],0);
            } else {
                assert_eq!(node[0x48/8],start);
                assert_eq!(record,[bump.previous,res.at,0x0000000000000011]);
                assert_eq!(list[1],res.at);
                assert_eq!(list[2],at);
            }
        }
    }

    #[test]
    fn b186_scheduler_deficit_observes_real_grant_for_both_classes() {
        for class in PoolClass::ALL {
            let ctx=0x20000+class.index()*0x80000;
            let credit=AtomicU32::new(0x0202_0202);
            let spare=AtomicU32::new(3);
            let plan=Rotation {ctx,old:0x9000,old_node:None,cursor:0,room:0,backing:None,credit:&credit as *const _ as usize,
                mark_tail:0xa000};
            let binding=scheduler_binding(plan,0x1000,0x2000,ctx,2,plan.credit).unwrap();
            let sample=||Some((binding,credit.load(Acquire)));
            let mut yields=0;
            assert!(observe_scheduler_grant(binding,0x0202_0202,sample,|| {
                yields+=1;
                if yields==2 {
                    // Fixture's independent native producer, not the
                    // observation path, consumes spare and publishes A/C.
                    assert_eq!(spare.fetch_sub(1,AcqRel),3);
                    credit.fetch_add(0x10001,AcqRel);
                }
                yields<=2
            }));
            assert_eq!(yields,2);
            assert_eq!(spare.load(Acquire),2);
            assert_eq!(credit.load(Acquire),0x0203_0203);
            assert!(scheduler_grant_matches(binding,sample()));
            // The actual tagged slot claim must still succeed. The
            // observation alone neither consumes B nor advances head.
            let head=AtomicU64::new(0);
            assert_eq!(tagged_pop_with(&head,1,|_|Some((1,class)),|class,commit| {
                let mut refused=false;
                if guarded_owner_commit(&mut ||scheduler_grant_matches(binding,sample()),
                    commit,&mut refused) {Claim::Reserved(class)}
                else if refused {Claim::Refused} else {Claim::Contended}
            }),Pop::Reserved(class));
            assert_eq!(head.load(Acquire),0x100000001);
            assert_eq!(credit.load(Acquire),0x0203_0203);
        }
    }

    #[test]
    fn b186_scheduler_deficit_refuses_default_foreign_phase_and_timeout() {
        let plan=Rotation {ctx:0x20000,old:0x9000,old_node:None,cursor:0,room:0,backing:None,credit:0x30000,mark_tail:0xa000};
        let binding=scheduler_binding(plan,0x1000,0x2000,plan.ctx,1,plan.credit).unwrap();
        for (default_ctx,default_credit,ctx,worker,credit) in [
            (plan.ctx,0x2000,plan.ctx,1,plan.credit),
            (0x1000,plan.credit,plan.ctx,1,plan.credit),
            (0x1000,0x2000,plan.ctx+8,1,plan.credit),
            (0x1000,0x2000,plan.ctx,5,plan.credit),
            (0x1000,0x2000,plan.ctx,1,plan.credit+4),
            (0,0x2000,plan.ctx,1,plan.credit),
        ] {
            assert!(scheduler_binding(plan,default_ctx,default_credit,ctx,worker,credit).is_none());
        }
        for word in [0x0000_0202,0x0600_0202,0x0a00_0202,0x1200_0202,0x0300_0202] {
            assert!(!observe_scheduler_grant(binding,word,||panic!("unknown initial phase"),
                ||panic!("unexpected yield")));
        }
        assert!(!observe_scheduler_grant(binding,0x0200_0202,
            ||Some((SchedulerBinding {worker:2,..binding},0x0200_0203)),
            ||panic!("foreign binding must refuse")));
        assert!(!observe_scheduler_grant(binding,0x0200_0202,
            ||Some((binding,0x1200_0203)),||panic!("parked word must refuse")));
        let credit=AtomicU32::new(0x0200_0302);
        let mut polls=0;
        assert!(!observe_scheduler_grant(binding,credit.load(Acquire),
            ||Some((binding,credit.load(Acquire))),|| {polls+=1; polls<3}));
        assert_eq!(polls,3);
        assert_eq!(credit.load(Acquire),0x0200_0302);
    }

    #[test]
    fn b186_scheduler_grant_withdrawn_at_owner_commit_leaves_head_unchanged() {
        let binding=SchedulerBinding {ctx:0x20000,credit:0x30000,worker:3};
        let credit=AtomicU32::new(0x0200_0203);
        let head=AtomicU64::new(0);
        let sample=||Some((binding,credit.load(Acquire)));
        assert!(scheduler_grant_matches(binding,sample()));
        let mut attempts=0;
        let result=tagged_pop_with(&head,1,|_|Some((1,42)),|value,commit| {
            attempts+=1;
            // A competing native redistribution withdraws A before
            // the checked owner invokes the real tagged-head CAS.
            credit.store(0x0200_0202,Release);
            let mut refused=false;
            if guarded_owner_commit(&mut ||scheduler_grant_matches(binding,sample()),
                commit,&mut refused) {Claim::Reserved(value)}
            else if refused {Claim::Refused} else {Claim::Contended}
        });
        assert_eq!(result,Pop::Refused);
        assert_eq!(attempts,1);
        assert_eq!(head.load(Acquire),0);
        assert_eq!(credit.load(Acquire),0x0200_0202);
    }

    #[test]
    fn b198_serial_landing_uses_the_same_one_shot_assist_and_real_retry() {
        let probes=std::cell::Cell::new(0);
        let mut assisted=false;
        let result=retry_rotation(|| {
            probes.set(probes.get()+1);
            if probes.get()==1 {RotationAttempt::SerialLanding}
            else {RotationAttempt::Rotated(42)}
        },|shortage| {
            assert_eq!(shortage,RotationShortage::Serial);
            assert_eq!(probes.get(),1);
            true
        },&mut assisted);
        assert_eq!(result,Some(42));
        assert_eq!(probes.get(),2);
        assert!(assisted);
        assert_eq!(retry_rotation::<u32>(||RotationAttempt::NoNode,
            |_|panic!("serial recovery already spent the assist"),&mut assisted),None);
        let mut assisted=false;
        assert_eq!(retry_rotation::<u32>(||RotationAttempt::SerialLanding,
            |_|false,&mut assisted),None);
    }

    #[test]
    fn b194_rotation_node_shortage_shares_single_assist_and_retries_real_selection() {
        for class in PoolClass::ALL {
            let probes=std::cell::Cell::new(0);
            let grant=std::cell::Cell::new(false);
            let mut assisted=false;
            let result=retry_rotation(|| {
                probes.set(probes.get()+1);
                if grant.get() {RotationAttempt::Rotated(class)} else {RotationAttempt::NoNode}
            },|shortage| {
                assert_eq!(shortage,RotationShortage::Node);
                assert_eq!(probes.get(),1);
                grant.set(true);
                true
            },&mut assisted);
            assert_eq!(result,Some(class));
            assert_eq!(probes.get(),2);
            assert!(assisted);
            assert_eq!(retry_rotation::<u32>(||RotationAttempt::Empty,
                |_|panic!("node assist already spent"),&mut assisted),None);
        }
        let mut assisted=false;
        let mut probes=0;
        assert_eq!(retry_rotation::<u32>(||{probes+=1;RotationAttempt::NoNode},
            |shortage| {assert_eq!(shortage,RotationShortage::Node);false},&mut assisted),None);
        assert_eq!(probes,1);
        assert!(assisted);
    }

    #[test]
    fn b186_rotation_retries_only_real_empty_pool_once_after_recovery() {
        for class in PoolClass::ALL {
            let head=AtomicU64::new(1);
            let probes=std::cell::Cell::new(0);
            let recoveries=std::cell::Cell::new(0);
            let in_selection=std::cell::Cell::new(false);
            let mut assisted=false;
            let result=retry_rotation(|| {
                assert!(!in_selection.replace(true));
                probes.set(probes.get()+1);
                let result=match tagged_pop_with(&head,1,|index| {
                    assert_eq!(index,0);
                    Some((1,class))
                },|value,commit| {
                    if commit() {Claim::Reserved(value)} else {Claim::Contended}
                }) {
                    Pop::Reserved(value)=>RotationAttempt::Rotated(value),
                    Pop::Empty=>RotationAttempt::Empty,
                    _=>RotationAttempt::Refused,
                };
                in_selection.set(false);
                result
            },|shortage| {
                assert_eq!(shortage,RotationShortage::Pool);
                assert!(!in_selection.get());
                recoveries.set(recoveries.get()+1);
                assert_eq!(head.load(Acquire),1);
                // Independent native slot retirement publishes the
                // free index; retry still needs the real tagged CAS.
                head.store(0x100000000,Release);
                true
            },&mut assisted);
            assert_eq!(result,Some(class));
            assert_eq!(probes.get(),2);
            assert_eq!(recoveries.get(),1);
            assert!(assisted);
            assert_eq!(head.load(Acquire),0x200000001);
            assert_eq!(retry_rotation::<u32>(||RotationAttempt::Empty,
                |_|panic!("second assist must not run"),&mut assisted),None);
        }
        let mut assisted=false;
        assert_eq!(retry_rotation::<u32>(||RotationAttempt::Refused,
            |_|panic!("unknown state is not empty"),&mut assisted),None);
        assert!(!assisted);
        let mut probes=0;
        assert_eq!(retry_rotation::<u32>(|| {probes+=1;RotationAttempt::Empty},
            |_|false,&mut assisted),None);
        assert_eq!(probes,1);
        assert!(assisted);
    }

    #[test]
    fn b203_rotation_pool_shortage_uses_class_recovery_and_rechecks_grant() {
        use std::cell::Cell;
        for class in PoolClass::ALL {
            for withdraw in [false,true] {
                let head=AtomicU64::new(1);
                let grant=AtomicU32::new(0x0200_0102);
                let probes=Cell::new(0);
                let mut assisted=false;
                let result=retry_rotation(|| {
                    probes.set(probes.get()+1);
                    match tagged_pop_with(&head,1,|index| {
                        assert_eq!(index,0);
                        Some((1,class))
                    },|value,commit| {
                        if commit() {Claim::Reserved(value)} else {Claim::Contended}
                    }) {
                        Pop::Empty=>RotationAttempt::Empty,
                        Pop::Reserved(value)=>RotationAttempt::Rotated(value),
                        _=>RotationAttempt::Refused,
                    }
                },|shortage| recover_rotation_shortage(shortage,
                    ||scheduler_credit_state(grant.load(Acquire))==Some(true),
                    |ready| {
                        assert!(ready());
                        assert_eq!(probes.get(),1);
                        // Independent class recovery publishes a real
                        // free head; only a second selection can pop it.
                        head.store(0x100000000,Release);
                        if withdraw {grant.store(0x0200_0101,Release);}
                        true
                    },|_|panic!("empty pop already proved the selected node")),&mut assisted);
                assert!(assisted);
                assert_eq!(result,if withdraw {None} else {Some(class)});
                assert_eq!(probes.get(),if withdraw {1} else {2});
                assert_eq!(head.load(Acquire),if withdraw {0x100000000} else {0x200000001});
            }
        }
        for shortage in [RotationShortage::Node,RotationShortage::Serial] {
            assert!(recover_rotation_shortage(shortage,||true,
                |_|panic!("missing node or serial must retain its own proof"),|ready|ready()));
        }
        assert!(!recover_rotation_shortage(RotationShortage::Pool,||false,
            |_|panic!("withdrawn grant"),|_|panic!("withdrawn grant")));
    }

    #[test]
    fn b205_direct_transfer_shares_pool_assist_and_preserves_immediate_pop() {
        use std::cell::Cell;
        use std::time::{Duration,Instant};
        let head=AtomicU64::new(1);
        let probes=Cell::new(0);
        let waits=Cell::new(0);
        let scans=Cell::new(0);
        let mut assisted=false;
        let deadline=Instant::now()+Duration::from_secs(60);
        assert_eq!(retry_direct_transfer::<u32,u32>(deadline,&mut assisted,|| {
            probes.set(probes.get()+1);
            assert_eq!(head.load(Acquire),1);
            DirectAttempt::Retry
        },||Some(17),|ticket,until| {
            assert_eq!((ticket,until),(17,deadline));
            waits.set(waits.get()+1);
            true
        },|| {
            scans.set(scans.get()+1);
            // A different slot's actual completed retirement publishes
            // the free head. The next ordinary pop must claim it.
            head.store(0x100000000,Release);
        }),None);
        assert_eq!((probes.get(),waits.get(),scans.get()),(3,2,1));
        assert!(assisted);
        let pop=guarded_pop_with_recovery(||tagged_pop_with(&head,1,|index| {
            assert_eq!(index,0);
            Some((1,42))
        },|value,commit| {
            if commit() {Claim::Reserved(value)} else {Claim::Contended}
        }),||panic!("direct continuation spent the pool assist"),&mut assisted);
        assert_eq!(pop,Pop::Reserved(42));
        assert_eq!(head.load(Acquire),0x200000001);
        assert_eq!(guarded_pop_with_recovery(||tagged_pop::<u32>(&head,1,|_|panic!("sentinel")),
            ||panic!("no second bounded pool assist"),&mut assisted),Pop::Empty);
        assert_eq!(retry_rotation::<u32>(||RotationAttempt::Empty,
            |_|panic!("no second rotation assist"),&mut assisted),None);
        assert_eq!(super::super::original_with_pool_progress(true,!assisted,
            ||PoolHead::Empty,||panic!("no second fallback assist"),||73),73);
    }

    #[test]
    fn b205_direct_transfer_immediate_refusal_and_failed_wait() {
        use std::time::{Duration,Instant};
        let deadline=Instant::now()+Duration::from_secs(60);
        let mut assisted=false;
        assert_eq!(retry_direct_transfer::<u32,u32>(deadline,&mut assisted,
            ||DirectAttempt::Reserved(9),||panic!("no ticket"),|_,_|panic!("no wait"),
            ||panic!("no recovery")),Some(9));
        assert!(!assisted);
        assert_eq!(retry_direct_transfer::<u32,u32>(deadline,&mut assisted,
            ||DirectAttempt::Refused,||panic!("no ticket"),|_,_|panic!("no wait"),
            ||panic!("no recovery")),None);
        assert!(!assisted);
        assert_eq!(retry_direct_transfer::<u32,u32>(Instant::now(),&mut assisted,
            ||DirectAttempt::Retry,||panic!("expired"),|_,_|panic!("expired"),
            ||panic!("no recovery")),None);
        assert!(!assisted);
        let mut probes=0;
        let mut scans=0;
        assert_eq!(retry_direct_transfer::<u32,u32>(deadline,&mut assisted,|| {
            probes+=1;
            DirectAttempt::Retry
        },||Some(1),|_,_|false,||scans+=1),None);
        assert_eq!((probes,scans),(1,1));
        assert!(assisted);
        assert_eq!(retry_direct_transfer::<u32,u32>(deadline,&mut assisted,
            ||DirectAttempt::Retry,||panic!("assist already spent"),|_,_|panic!("no wait"),
            ||panic!("no second recovery")),None);
    }

    #[test]
    fn b183_checked_pop_reclaims_after_competing_last_slot_without_reading_sentinel() {
        let head=AtomicU64::new(0);
        let probes=std::cell::Cell::new(0);
        let recovered=std::cell::Cell::new(0);
        let mut assisted=false;
        let result=guarded_pop_with_recovery(|| {
            tagged_pop_with(&head,2,|index| {
                probes.set(probes.get()+1);
                assert!(index<2,"never dereference count sentinel");
                Some((2,index))
            },|index,commit| {
                if index==0 {
                    // A concurrent ordinary native publisher wins the
                    // last slot just before this transaction's CAS.
                    assert!(head.compare_exchange(0,0x100000002,AcqRel,Acquire).is_ok());
                    assert!(!commit());
                    Claim::Contended
                } else if commit() { Claim::Reserved(index) } else { Claim::Contended }
            })
        },|| {
            // Native retirement really published a different slot,
            // preserving the tag. Only the subsequent pop claims it.
            assert_eq!(head.load(Acquire),0x100000002);
            recovered.set(recovered.get()+1);
            head.store(0x100000001,Release);
        },&mut assisted);
        assert_eq!(result,Pop::Reserved(1));
        assert!(assisted);
        assert_eq!(probes.get(),2);
        assert_eq!(recovered.get(),1);
        assert_eq!(head.load(Acquire),0x200000002);
    }

    #[test]
    fn b183_empty_or_contradictory_pop_never_fabricates_an_acquisition() {
        let head=AtomicU64::new(3);
        let mut assisted=false;
        let mut recoveries=0;
        let mut attempts=0;
        let result=guarded_pop_with_recovery(|| {
            attempts+=1;
            tagged_pop::<()>(&head,3,|_|panic!("empty sentinel"))
        },|| recoveries+=1,&mut assisted);
        assert_eq!(result,Pop::Empty);
        assert_eq!((attempts,recoveries),(2,1));
        assert_eq!(head.load(Acquire),3);
        let mut assisted=false;
        head.store(0,Release);
        let result=guarded_pop_with_recovery(|| {
            tagged_pop_with(&head,3,|_|Some((3,())),|_,commit| {
                assert!(commit());
                Claim::<()>::Contended
            })
        },||panic!("cannot recover or replay after a successful pop"),&mut assisted);
        assert_eq!(result,Pop::LostPublication);
        assert!(!assisted);
        assert_eq!(head.load(Acquire),0x100000003);
    }

    #[test]
    fn b183_embedded_cache_admits_only_real_positive_signed_credit_and_next_entry() {
        assert!(cache_credit_ready(0x10000007f,2,1));
        for (credit,count,index) in [(0x7f,2,1),(0xffffffff0000007f,2,1),
            (0x30000007f,2,1),(0x10000007f,0,0),(0x10000007f,2,2)] {
            assert!(!cache_credit_ready(credit,count,index));
        }
        let mut entries=[0x1234usize,0];
        let mut list=[0u64;10];
        let l=list.as_mut_ptr() as usize;
        unsafe {
            write(l+0x28,entries.as_mut_ptr() as usize);
            ((l+0x30) as *mut u32).write(2);
            ((l+0x40) as *mut u32).write(0);
            (&*((l+0x38) as *const AtomicU64)).store(0x10000007f,Release);
        }
        assert!(embedded_cache_ready(l));
        unsafe { ((l+0x40) as *mut u32).write(1); }
        assert!(!embedded_cache_ready(l));
        unsafe { entries.as_mut_ptr().add(1).write(0x5678); }
        assert!(embedded_cache_ready(l));
        unsafe { (&*((l+0x38) as *const AtomicU64)).store(0xffffffff0000007f,Release); }
        assert!(!embedded_cache_ready(l));
    }

    #[test]
    fn b185_exhausted_cache_observes_actual_return_before_checked_lazy() {
        let mut entries=[0usize;2];
        let mut list=[0u64;10];
        let l=list.as_mut_ptr() as usize;
        unsafe {
            write(l+0x28,entries.as_mut_ptr() as usize);
            ((l+0x30) as *mut u32).write(2);
            ((l+0x40) as *mut u32).write(1);
            (&*((l+0x38) as *const AtomicU64)).store(0x7f,Release);
        }
        let (target,credit)=cache_snapshot(l).unwrap();
        assert!(exhausted_cache(credit));
        assert!(!embedded_cache_ready(l));
        let mut polls=0;
        assert!(observe_cache_return(target,|| {
            polls+=1;
            if polls==2 {
                // The actual native cache callback publishes the entry
                // and then returns its positive credit. Poll never writes.
                unsafe {
                    entries.as_mut_ptr().add(1).write(0x1234);
                    (&*((l+0x38) as *const AtomicU64)).store(0x10000007f,Release);
                }
            }
            polls<=2
        }));
        assert_eq!(polls,2);
        assert!(embedded_cache_ready(l));
        assert_eq!(cache_snapshot(l),Some((target,0x10000007f)));
        // A positive counter without its actual entry is not admission.
        unsafe { entries.as_mut_ptr().add(1).write(0); }
        assert!(!observe_cache_return(target,||panic!("positive invalid entry must refuse")));
    }

    #[test]
    fn b185_exhausted_cache_refuses_changed_identity_deficit_and_timeout() {
        let mut entries=[0usize;2];
        let mut list=[0u64;10];
        let l=list.as_mut_ptr() as usize;
        let credit=unsafe { &*((l+0x38) as *const AtomicU64) };
        unsafe {
            write(l+0x28,entries.as_mut_ptr() as usize);
            ((l+0x30) as *mut u32).write(2);
            ((l+0x40) as *mut u32).write(0);
        }
        credit.store(0x7f,Release);
        let (target,_)=cache_snapshot(l).unwrap();
        let mut polls=0;
        assert!(!observe_cache_return(target,|| {polls+=1; polls<3}));
        assert_eq!(polls,3);
        assert_eq!(credit.load(Acquire),0x7f);
        assert!(!observe_cache_return(target,|| {
            credit.store(0xffff_ffff_0000_0012,Release);
            true
        }));
        credit.store(0x7f,Release);
        assert!(!observe_cache_return(target,|| {
            unsafe { ((l+0x40) as *mut u32).write(1); }
            credit.store(0x10000007f,Release);
            true
        }));
        assert_eq!(credit.load(Acquire),0x10000007f);
        assert!(!exhausted_cache(0x12));
        assert!(!exhausted_cache(u64::MAX));
    }

    #[test]
    fn b183_ordinary_compute_and_graphics_pop_keep_native_serials_and_distinct_heads() {
        let mut graphics=[[0u64;6];1];
        let mut compute=[[0u64;6];1];
        for (slots,kind) in [(&mut graphics,0u64),(&mut compute,2)] {
            slots[0][0]=0x1234+kind;
            slots[0][1]=(9u64<<32)|10;
            slots[0][5]=(1u64<<32)|kind;
        }
        let gh=AtomicU64::new(0x500000000);
        let ch=AtomicU64::new(0x900000001);
        let mut assisted=false;
        let cp=PoolIdentity { class:PoolClass::Compute,start:compute.as_mut_ptr() as usize,count:1,generation:1 };
        let result=guarded_pop_with_recovery(||unsafe { pop_slot(cp,&ch as *const _ as usize,|_|true) },
            ||ch.store(0x900000000,Release),&mut assisted);
        assert_eq!(result,Pop::Reserved(Reservation {at:cp.start,com:0x1236,serial:10}));
        assert_eq!(ch.load(Acquire),0xa00000001);
        assert_eq!(gh.load(Acquire),0x500000000);
        assert_eq!(compute[0][1],(9u64<<32)|10);
        let gp=PoolIdentity {class:PoolClass::Graphics,start:graphics.as_mut_ptr() as usize,count:1,generation:1};
        let mut assisted=false;
        let result=guarded_pop_with_recovery(||unsafe {pop_slot(gp,&gh as *const _ as usize,|_|true)},
            ||panic!("ready graphics must not run pressure"),&mut assisted);
        assert_eq!(result,Pop::Reserved(Reservation {at:gp.start,com:0x1234,serial:10}));
        assert_eq!(gh.load(Acquire),0x600000001);
        assert_eq!(ch.load(Acquire),0xa00000001);
        assert_eq!(graphics[0][1],(9u64<<32)|10);
    }

    #[test]
    fn b181_direct_slot_transfer_keeps_empty_head_and_passes_only_old_serial() {
        let mut bytes=[0u64;6];
        bytes[0]=0x1234;
        bytes[1]=(u64::from(u32::MAX-1)<<32)|u64::from(u32::MAX);
        let head=AtomicU64::new(0xffffffff00000001);
        let slot=unsafe { Slot::of(bytes.as_mut_ptr() as usize,1,&head as *const _ as usize,
            bytes.as_mut_ptr() as usize,PoolClass::Graphics) }.unwrap();
        assert!(unsafe { reserve_retired_slot(slot,u32::MAX) });
        assert_eq!(head.load(Acquire),1);
        assert_eq!(unsafe { slot.completed() },u32::MAX);
        assert_eq!(unsafe { slot.current() },0);
        assert!(serial_passed(unsafe { slot.completed() },u32::MAX));
        assert!(!serial_passed(unsafe { slot.completed() },0));
        assert_eq!(unsafe { get32(slot.at+0x2c) },1);
        assert!(!unsafe { reserve_retired_slot(slot,u32::MAX) });
        assert_eq!(head.load(Acquire),1);
        // A competing legitimate publication wins the exact tagged CAS
        // without any mutation of the selected native slot.
        head.store(0x100000000,Release);
        assert!(!claim_empty_head(&head,1,1));
        assert!(!unsafe { reserve_retired_slot(slot,0) });
        assert_eq!(head.load(Acquire),0x100000000);
        assert_eq!(unsafe { slot.current() },0);
        assert_eq!(unsafe { slot.completed() },u32::MAX);
    }

    #[test]
    fn b181_pressure_bump_exact_current_block_geometry_refuses_rotation() {
        let node=Node { at:0x1000,generation:7,start:0x2000,size:0x100 };
        assert_eq!(pressure_bump_geometry(0x1000,node,0x2100,0x100),Some((0x20e8,0xe8)));
        assert_eq!(pressure_bump_geometry(0x1000,node,0x20ff,0xff),Some((0x20e0,0xe0)));
        assert_eq!(pressure_bump_geometry(0x1000,node,0x2018,0x18),Some((0x2000,0)));
        assert_eq!(pressure_bump_geometry(0x1000,node,0x2017,0x17),None);
        assert_eq!(pressure_bump_geometry(0x1000,node,0x2100,0x80),None);
        assert_eq!(pressure_bump_geometry(0x1000,node,0x2108,0x108),None);
    }

    #[test]
    fn b153_tagged_claim_refusal_and_failed_cas_never_transfer_slot() {
        let head = AtomicU64::new(0x100000000);
        assert_eq!(tagged_pop_with(&head, 1, |_| Some((1, 42)), |_, _| Claim::<usize>::Refused), Pop::Refused);
        assert_eq!(head.load(Acquire), 0x100000000);
        assert_eq!(tagged_pop_with(&head, 1, |_| Some((1, 42)), |_, _| Claim::Reserved(42)), Pop::LostPublication);
        assert_eq!(head.load(Acquire), 0x100000000);
        // The original head changed before the owner transaction's CAS.
        assert_eq!(tagged_pop_with(&head, 1, |_| Some((1, 42)), |_, commit| {
            head.store(0x200000001, Release);
            assert!(!commit());
            Claim::<usize>::Contended
        }), Pop::Empty);
        assert_eq!(head.load(Acquire), 0x200000001);
    }

    #[test]
    fn b153_successful_tagged_claim_cannot_retry_or_fake_second_slot() {
        let head = AtomicU64::new(0x100000000);
        let mut claims = 0;
        assert_eq!(tagged_pop_with(&head, 2, |_| Some((1, 42)), |value, commit| {
            claims += 1;
            assert!(commit());
            assert!(!commit());
            Claim::Reserved(value)
        }), Pop::Reserved(42));
        assert_eq!(claims, 1);
        assert_eq!(head.load(Acquire), 0x200000001);
        // A claim reporting refusal after CAS is terminal, not a retry.
        assert_eq!(tagged_pop_with(&head, 2, |_| Some((2, 43)), |_, commit| {
            claims += 1;
            assert!(commit());
            Claim::<usize>::Contended
        }), Pop::LostPublication);
        assert_eq!(claims, 2);
        assert_eq!(head.load(Acquire), 0x300000002);
    }

    #[test]
    fn b153_free_slot_link_revalidated_inside_admission_transaction() {
        let mut slots = [[0u64; 6]; 2];
        slots[0][0] = 0x1234;
        slots[0][1] = 1;
        slots[0][5] = 1u64 << 32;
        let pool = PoolIdentity {
            class: PoolClass::Graphics, start: slots.as_mut_ptr() as usize, count: 2, generation: 1,
        };
        let head = AtomicU64::new(0x100000000);
        let result = unsafe {
            pop_slot_with(pool, &head as *const _ as usize, |reservation, commit| {
                // An unexpected mutation with the same tagged head cannot
                // authorize a new read of a corrupt free-list link.
                (&*((reservation.at + 0x2c) as *const AtomicU32)).store(2, Release);
                assert!(!commit());
                Claim::<Reservation>::Contended
            })
        };
        assert_eq!(result, Pop::Refused);
        assert_eq!(head.load(Acquire), 0x100000000);
    }

    #[test]
    fn acquire46_two_threads_cannot_reserve_same_slot() {
        let head = AtomicU64::new(0x100000000);
        let meet = Barrier::new(2);
        let pair = std::thread::scope(|s| {
            let take = || {
                tagged_pop(&head, 1, |index| {
                    assert_eq!(index, 0);
                    meet.wait();
                    Some((1, 42))
                })
            };
            let a = s.spawn(take);
            let b = s.spawn(take);
            (a.join().unwrap(), b.join().unwrap())
        });
        assert!(matches!(
            pair,
            (Pop::Reserved(42), Pop::Empty) | (Pop::Empty, Pop::Reserved(42))
        ));
        assert_eq!(head.load(Acquire), 0x200000001);
    }

    #[test]
    fn acquire46_count_sentinel_and_bad_next_never_claim() {
        let head = AtomicU64::new(2);
        assert_eq!(
            tagged_pop::<()>(&head, 2, |_| panic!("empty sentinel read")),
            Pop::Empty
        );
        head.store(3, Release);
        assert_eq!(
            tagged_pop::<()>(&head, 2, |_| panic!("out of bounds read")),
            Pop::Refused
        );
        for next in [0, 3, u32::MAX] {
            head.store(0, Release);
            assert_eq!(tagged_pop(&head, 2, |_| Some((next, ()))), Pop::Refused);
            assert_eq!(head.load(Acquire), 0);
        }
    }

    #[test]
    fn acquire46_stale_observation_rechecks_head_and_tag_wrap() {
        let head = AtomicU64::new(0xffffffff00000000);
        let result = tagged_pop(&head, 2, |index| {
            if index == 0 {
                head.store(0x1, Release);
                None
            } else {
                Some((2, index))
            }
        });
        assert_eq!(result, Pop::Reserved(1));
        assert_eq!(head.load(Acquire), 0x100000002);
        head.store(0xffffffff00000000, Release);
        assert_eq!(tagged_pop(&head, 2, |_| Some((1, ()))), Pop::Reserved(()));
        assert_eq!(head.load(Acquire), 1);
    }

    #[test]
    fn acquire46_real_slot_requires_serial_class_and_idle_owner() {
        let mut slots = [[0u64; 6]; 2];
        slots[0][0] = 0x1234;
        slots[0][1] = 1;
        slots[0][5] = 1u64 << 32;
        slots[1][0] = 0x5678;
        slots[1][1] = (7u64 << 32) | 8;
        slots[1][5] = 2u64 << 32;
        let pool = PoolIdentity {
            class: PoolClass::Graphics,
            start: slots.as_mut_ptr() as usize,
            count: 2,
            generation: 1,
        };
        let head = AtomicU64::new(0);
        let at = &head as *const _ as usize;
        unsafe {
            assert_eq!(pop_slot(pool, at, |_| false), Pop::Refused);
            assert_eq!(head.load(Acquire), 0);
            slots[0][1] = 2;
            assert_eq!(pop_slot(pool, at, |_| panic!("wrong serial")), Pop::Refused);
            slots[0][1] = 1;
            slots[0][5] |= 1;
            assert_eq!(pop_slot(pool, at, |_| panic!("wrong class")), Pop::Refused);
            slots[0][5] &= !1;
            assert_eq!(
                pop_slot(pool, at, |com| com == 0x1234),
                Pop::Reserved(Reservation {
                    at: pool.start,
                    com: 0x1234,
                    serial: 1
                })
            );
            assert_eq!(
                pop_slot(pool, at, |com| com == 0x5678),
                Pop::Reserved(Reservation {
                    at: pool.start + 0x30,
                    com: 0x5678,
                    serial: 8
                })
            );
            assert_eq!(pop_slot(pool, at, |_| panic!("empty")), Pop::Empty);
        }
        assert_eq!(head.load(Acquire), 0x200000002);
    }

    #[test]
    fn classes50_compute_pop_never_uses_graphics_class() {
        let mut slots = [[0u64; 6]; 2];
        slots[0][0] = 0x1234;
        slots[0][1] = 1;
        slots[0][5] = (1u64 << 32) | 2;
        let pool = PoolIdentity {
            class: PoolClass::Compute,
            start: slots.as_mut_ptr() as usize,
            count: 1,
            generation: 1,
        };
        let head = AtomicU64::new(0);
        let at = &head as *const _ as usize;
        unsafe {
            assert_eq!(
                pop_slot(
                    PoolIdentity {
                        class: PoolClass::Graphics,
                        ..pool
                    },
                    at,
                    |_| panic!("wrong class")
                ),
                Pop::Refused
            );
            assert_eq!(head.load(Acquire), 0);
            assert_eq!(
                pop_slot(pool, at, |com| com == 0x1234),
                Pop::Reserved(Reservation {
                    at: pool.start,
                    com: 0x1234,
                    serial: 1
                })
            );
        }
        assert_eq!(head.load(Acquire), 0x100000001);
    }
}
