//! Original ring-node hand-out under the title's existing lock.
//! No change to fence polling, reference counts or backing memory.
use super::{
    Mode, Site, StaticTlsInfo,
    shadow::{self, Shadow},
    tramp::{Jump, ShadowSite},
};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::{Acquire, AcqRel, Relaxed}};

static SITE: Shadow = Shadow::new(
    "RING_HANDOUT",
    ShadowSite {
        site: Site {
            name: "RING_HANDOUT",
            rva: 0x5C280,
            expected: &[
                0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCF, 0x48,
                0x8D, 0x0D,
            ],
        },
        insns: &[&[0x41, 0x56], &[0x56], &[0x57], &[0x55]],
        jump: Jump::Near5,
    },
);
const LOCK: usize = 0x75DF198;
const TABLE: usize = 0x75DF1C0;
const COUNT: usize = 0x75DF1C8;
const HEAD: usize = 0x75DF1D8;
const STRIDE: usize = 0x58;
const FRESH: u64 = u64::MAX;
const IN_USE: u64 = u64::MAX - 1;
const TAKE_LOCK: usize = 0x4B40;
const DROP_LOCK: usize = 0x4D9DAB0;
const FENCE_DONE: usize = 0x4DAD000;
static BASE: AtomicUsize = AtomicUsize::new(0);
static LOCK_TLS_INDEX: AtomicUsize = AtomicUsize::new(usize::MAX);
const LOCK_IDLE: u64 = 0xffffffff00000000;
const TLS_LOCK_OWNER: usize = 0x1454;
static SELECTED: AtomicU64 = AtomicU64::new(0);
static NO_NODE: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static POOL_PROGRESS: AtomicU64 = AtomicU64::new(0);

// These checked spans contain no image-base relocation. The original
// lock/unlock and fence helpers remain callable.
const CHECKS: &[(usize, usize, u64)] = &[
    (0x5C280, 0xA8, 0x49d0bc0452c8a0b0),
    (DROP_LOCK, 0x33, 0x79252be37cd4a042),
    (FENCE_DONE, 0x36, 0xdfa2ec947e336c69),
    (0x4DAD040, 0x4A, 0x17af41076c54fc62),
    (0x4DAD090, 0x30, 0xf1962a74e3f0b660),
];

// The loader rewrites the lock's RAX static TLS load at +0x12.
// Checking the raw prefix would reject a valid nonzero TLS index;
// blindly ignoring the relocated bytes would admit the wrong lock owner.
pub(super) fn lock_checked(base: usize, size: usize, tls: Option<StaticTlsInfo>) -> bool {
    let Some(tls) = tls.filter(|t| t.index_rva == 0x6e08b2c && t.block_size >= 0x1458) else {
        return false;
    };
    if size < TAKE_LOCK + 0xc9 { return false; }
    let Some(mut code) = super::tracker_close::read::<[u8; 0xc9]>(base + TAKE_LOCK) else {
        return false;
    };
    let orig = [0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0, 0, 0];
    let load = &mut code[0x12..0x1b];
    if tls.index == 0 {
        if load != orig { return false; }
    } else {
        if load[0] != 0xe8 || load[5..] != [0x0f, 0x1f, 0x40, 0] { return false; }
        let rel = i32::from_le_bytes(load[1..5].try_into().unwrap());
        let Some(target) = (base + TAKE_LOCK + 0x12 + 5).checked_add_signed(rel as isize) else {
            return false;
        };
        let Some(disp) = tls.index.checked_mul(8) else { return false; };
        let mut thunk = [0u8; 17];
        thunk[..9].copy_from_slice(&orig);
        thunk[9..12].copy_from_slice(&[0x48, 0x8d, 0x80]);
        thunk[12..16].copy_from_slice(&disp.to_le_bytes());
        thunk[16] = 0xc3;
        if super::tracker_close::read::<[u8; 17]>(target) != Some(thunk) {
            return false;
        }
        load.copy_from_slice(&orig);
    }
    super::ring_outer::fingerprint(&code) == 0x6435c8d5001283b4
}

unsafe fn get(at: usize) -> usize {
    unsafe { (at as *const usize).read_unaligned() }
}
unsafe fn put(at: usize, value: usize) {
    unsafe { (at as *mut usize).write_unaligned(value) }
}

#[derive(Clone, Copy)]
struct Ring {
    head: usize,
    table: usize,
    count: usize,
    end: usize,
}

/// Distinguish actual native node exhaustion from a refused ownership
/// transaction. Only the former can enter the bounded landing assist.
pub(super) enum RotationSelection<T> {
    Rotated(usize,T),
    NoNode,
    Refused,
    // Slot ownership already moved. Keep the producer alive until
    // the terminal caller, never return an ordinary selection refusal.
    LostPublication(T),
}

pub(super) enum NodeAvailability<T> { Ready, Wait(T), Refused }
pub(super) enum ActiveProgress<T> { Ready, Wait(T), Pending, Refused }
impl Ring {
    fn new(head: usize, table: usize, count: usize) -> Option<Self> {
        let end = table.checked_add(count.checked_mul(STRIDE)?)?;
        head.checked_add(16)?;
        if head == 0
            || table == 0
            || count == 0
            || count > u32::MAX as usize
            || head % 8 != 0
            || table % 8 != 0
            || (head < end && table < head + 16)
        {
            return None;
        }
        Some(Self {
            head,
            table,
            count,
            end,
        })
    }
    fn node(&self, p: usize) -> bool {
        p >= self.table && p < self.end && (p - self.table) % STRIDE == 0
    }
    /// Under the existing ring lock, validate the original list before
    /// any fence polling (which can refresh the title's cache) or writes.
    /// Malformed or unrecognized layout delegates to original after unlock.
    unsafe fn validate(&self) -> bool {
        let mut prev = self.head;
        let mut p = unsafe { get(self.head + 8) };
        for _ in 0..self.count {
            if p == self.head {
                return unsafe { get(self.head) == prev };
            }
            if !self.node(p) || unsafe { get(p) != prev } {
                return false;
            }
            prev = p;
            p = unsafe { get(p + 8) };
        }
        p == self.head && unsafe { get(self.head) == prev }
    }
    /// Exactly the original reserve rule: remember the first eligible
    /// node, but accept it only upon seeing an eligible node at traversal
    /// index >= 2. The index counts visited nodes, not eligible nodes.
    /// The old list-serial chain at +0x48 remains for the original caller.
    unsafe fn handout(&self, ctx: usize, mut done: impl FnMut(u64) -> bool) -> usize {
        unsafe { self.handout_guarded(ctx, |token| done(token), |_| true, |_| true) }
    }
    /// The two-node reserve governs node acquisition, not retirement of a
    /// completed allocator epoch. When the class-zero pool is empty, use
    /// the already-held original lock to return proven completed slots
    /// from linked free nodes without acquiring or writing those nodes.
    /// The caller must hold the original lock and validate the topology.
    unsafe fn replenish_pool(
        &self,
        mut head: impl FnMut() -> super::ring_provenance::PoolHead,
        mut done: impl FnMut(u64) -> bool,
        mut retire: impl FnMut(usize) -> bool,
    ) -> bool {
        use super::ring_provenance::PoolHead;
        if head() != PoolHead::Empty {
            return false;
        }
        let mut p = unsafe { get(self.head + 8) };
        for _ in 0..self.count {
            if p == self.head {
                break;
            }
            match head() {
                PoolHead::Available => return true,
                PoolHead::Unknown => return false,
                PoolHead::Empty => {}
            }
            let token = unsafe { get(p + 0x18) } as u64;
            if token != IN_USE && (token == FRESH || done(token)) {
                // Exact retirement rechecks owner, refs, live pool,
                // generation, complete chain and actual epoch completion.
                let _ = retire(p);
            }
            p = unsafe { get(p + 8) };
        }
        head() == PoolHead::Available
    }
    unsafe fn handout_guarded(
        &self,
        ctx: usize,
        mut done: impl FnMut(u64) -> bool,
        mut eligible: impl FnMut(usize) -> bool,
        mut retire: impl FnMut(usize) -> bool,
    ) -> usize {
        let mut first = 0;
        let mut p = unsafe { get(self.head + 8) };
        for index in 0..self.count {
            if p == self.head {
                return 0;
            }
            let token = unsafe { get(p + 0x18) } as u64;
            if token != IN_USE && (token == FRESH || done(token)) && eligible(p) {
                if first == 0 {
                    first = p;
                }
                if index >= 2 {
                    // The guarded path has not unlinked or published any
                    // node bytes. Retire the exact serial chain first.
                    if !retire(first) {
                        let rejected = first;
                        first = 0;
                        if p != rejected && retire(p) {
                            first = p;
                        }
                        if first == 0 {
                            p = unsafe { get(p + 8) };
                            continue;
                        }
                    }
                    // The same original lock protects all list and node
                    // mutations. No extra reference or fence transition.
                    unsafe { self.unlink(first,ctx); }
                    return first;
                }
            }
            p = unsafe { get(p + 8) };
        }
        0
    }

    /// The ordinary selector's first eligible node and traversal-index
    /// reserve, without skipping an inconvenient first node. A refused
    /// combined rotation must leave that node linked.
    unsafe fn rotation_candidate(&self, mut done: impl FnMut(u64)->bool) -> Option<usize> {
        let mut first=0;
        let mut p=unsafe { get(self.head+8) };
        for index in 0..self.count {
            if p==self.head { break; }
            let token=unsafe { get(p+0x18) } as u64;
            if token!=IN_USE && (token==FRESH || done(token)) {
                if first==0 { first=p; }
                if index>=2 { return Some(first); }
            }
            p=unsafe { get(p+8) };
        }
        None
    }

    unsafe fn unlink(&self, at:usize,ctx:usize) {
        unsafe {
            put(at+0x40,ctx);
            let prev=get(at);
            let next=get(at+8);
            put(prev+8,next);
            put(next,prev);
            put(at,0);
            put(at+8,0);
            let generation=(at+0x24) as *mut u32;
            generation.write_unaligned(generation.read_unaligned().wrapping_add(1));
            put(at+0x50,0);
            put(at+0x30,0);
            put(at+0x38,0);
        }
    }

    /// The caller's callback must have completed every fallible proof
    /// and its actual slot CAS before returning Some. No unlink occurs
    /// on refusal; after success, no second selection or original replay.
    #[cfg(test)]
    unsafe fn rotate<T>(&self,ctx:usize,done:impl FnMut(u64)->bool,
        claim:impl FnOnce(usize)->Option<T>) -> Option<(usize,T)> {
        match unsafe {self.rotate_attempt(ctx,done,claim)} {
            RotationSelection::Rotated(at,value)=>Some((at,value)),
            _=>None,
        }
    }

    #[cfg(test)]
    unsafe fn rotate_attempt<T>(&self,ctx:usize,done:impl FnMut(u64)->bool,
        claim:impl FnOnce(usize)->Option<T>)->RotationSelection<T> {
        unsafe {self.rotate_attempt_with(ctx,done,claim,|publish|publish())}
    }

    unsafe fn rotate_attempt_with<T>(&self,ctx:usize,done:impl FnMut(u64)->bool,
        claim:impl FnOnce(usize)->Option<T>,
        commit:impl FnOnce(&mut dyn FnMut()->bool)->bool)->RotationSelection<T> {
        let Some(at)= (unsafe {self.rotation_candidate(done)}) else {return RotationSelection::NoNode;};
        let Some(claimed)=claim(at) else {return RotationSelection::Refused;};
        // The slot CAS was irrevocable. Reacquire the exact backing
        // lease for the finite unlink while the native ring lock still
        // owns the list. Never invoke the native unlock inside it.
        if !commit(&mut || {unsafe {self.unlink(at,ctx)};true}) {
            return RotationSelection::LostPublication(claimed);
        }
        RotationSelection::Rotated(at,claimed)
    }

    /// Preserve the exact traversal-index reserve. An early busy node
    /// cannot make a ring with no eligible third-or-later node selectable.
    /// No ownership writes occur on this scan.
    unsafe fn rotation_availability<T>(&self,mut done:impl FnMut(u64)->bool,
        mut selected:impl FnMut(usize,u64)->NodeAvailability<T>,
        mut landing:impl FnMut(usize,u64)->Option<T>,
        mut reserve:impl FnMut(usize,u64)->Option<T>)->NodeAvailability<T> {
        // Fence eligibility is not serial-chain retirement. Always
        // inspect the actual first node the original selector would
        // return, not the later node which satisfies its reserve rule.
        if let Some(at)=unsafe {self.rotation_candidate(&mut done)} {
            return selected(at,unsafe {get(at+0x18)} as u64);
        }
        let mut at=unsafe {get(self.head+8)};
        let mut first=None;
        for index in 0..self.count {
            if at==self.head {break;}
            let token=unsafe {get(at+0x18)} as u64;
            if token!=IN_USE && (token==FRESH || done(token)) {
                if first.is_none() {first=Some((at,token));}
                if index>=2 {
                    return match unsafe {self.rotation_candidate(&mut done)} {
                        Some(first)=>selected(first,unsafe {get(first+0x18)} as u64),
                        None=>NodeAvailability::Refused,
                    };
                }
            } else if index>=2 && token>>56<=4 {
                if let Some((early,early_token))=first {
                    // This tail is only the traversal reserve witness.
                    // Its allocator chain/class is irrelevant to the
                    // earlier actual selected node. Require the latter's
                    // complete exact proof, plus the tail's real fence
                    // producer, without retiring either here.
                    let actual=selected(early,early_token);
                    if matches!(actual,NodeAvailability::Refused) {
                        return NodeAvailability::Refused;
                    }
                    if let Some(ticket)=reserve(at,token) {
                        return NodeAvailability::Wait(ticket);
                    }
                    // Do not treat a missing reserve producer as a
                    // completed fence, or skip the earlier selection.
                } else {
                    if let Some(wait)=landing(at,token) {return NodeAvailability::Wait(wait);}
                }
            }
            at=unsafe {get(at+8)};
        }
        NodeAvailability::Refused
    }

    /// Class-slot progress is independent of the traversal reserve.
    /// A completed or independently landing exact slot on any ordinary
    /// linked node can support the rotation, even at index zero or one.
    /// Ready here means only observed progress, not a published head.
    /// The caller must validate the topology and hold the original lock.
    unsafe fn rotation_pool_availability<T>(&self,
        mut head:impl FnMut()->super::ring_provenance::PoolHead,
        mut poll:impl FnMut(u64),
        mut obligation:impl FnMut(usize,u64)->NodeAvailability<T>)->NodeAvailability<T> {
        use super::ring_provenance::PoolHead;
        let mut wait=None;
        let mut at=unsafe {get(self.head+8)};
        for _ in 0..self.count {
            match head() {
                PoolHead::Available=>return NodeAvailability::Ready,
                PoolHead::Unknown=>return NodeAvailability::Refused,
                PoolHead::Empty=>{}
            }
            if at==self.head {break;}
            let token=unsafe {get(at+0x18)} as u64;
            if token>>56<=4 {
                poll(token);
                match obligation(at,token) {
                    NodeAvailability::Ready=>return match head() {
                        PoolHead::Unknown=>NodeAvailability::Refused,
                        _=>NodeAvailability::Ready,
                    },
                    NodeAvailability::Wait(ticket) if wait.is_none()=>wait=Some(ticket),
                    _=>{}
                }
            }
            at=unsafe {get(at+8)};
        }
        match head() {
            PoolHead::Available=>NodeAvailability::Ready,
            PoolHead::Empty=>wait.map_or(NodeAvailability::Refused,NodeAvailability::Wait),
            PoolHead::Unknown=>NodeAvailability::Refused,
        }
    }
}

type Lock = unsafe extern "win64" fn(usize);
type Done = unsafe extern "win64" fn(u64) -> u8;
type Original = unsafe extern "win64" fn(usize) -> usize;
struct Locked {
    addr: usize,
    unlock: Lock,
}
impl Drop for Locked {
    fn drop(&mut self) {
        unsafe { (self.unlock)(self.addr) }
    }
}

/// The checked original lock has a fast path from the exact idle word
/// to the current TLS owner with count one. Never join its waiter queue,
/// initialize a thread owner, or recursively acquire it for an optional
/// pressure scan. Those operations would add dependencies on locks
/// potentially held by the lazy publisher.
fn claim_idle_lock(word: &AtomicU64, owner: u32) -> bool {
    owner != u32::MAX
        && word.compare_exchange(LOCK_IDLE, (u64::from(owner) << 32) | 1, AcqRel, Acquire).is_ok()
}

fn current_tls_block() -> Option<usize> {
    let index = LOCK_TLS_INDEX.load(Relaxed);
    let array: usize;
    #[cfg(all(windows, target_arch = "x86_64"))]
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags)) };
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    let array = 0usize;
    if index == usize::MAX || array == 0 { return None; }
    let block = super::tracker_close::read::<usize>(array.checked_add(index.checked_mul(8)?)?)?;
    (block != 0).then_some(block)
}

fn current_lock_owner() -> Option<u32> {
    let block = current_tls_block()?;
    super::tracker_close::read::<u32>(block.checked_add(TLS_LOCK_OWNER)?)
}

/// The checked loader TLS slot is shared by the native ring lock and
/// recorder. Source map sections 12.2/12.4 identify the context and
/// worker class fields. This is an identity observation, not a job
/// registration, lock acquisition, or semaphore claim.
pub(super) fn current_scheduler_context(base:usize)->Option<(usize,u8)> {
    use super::tracker_close::read;
    if !installed() || BASE.load(Relaxed)!=base {return None;}
    let block=current_tls_block()?;
    if read::<u32>(block.checked_add(TLS_LOCK_OWNER)?)?==u32::MAX {return None;}
    let ctx=read::<usize>(block.checked_add(0x12a8)?)?;
    let class=read::<u8>(block.checked_add(0x1294)?)?;
    (ctx!=0 && class<5).then_some((ctx,class))
}

/// SAFETY: caller supplies the live, fingerprinted original lock and
/// unlock routine. This owns the same lock word and depth as the original
/// fast path, so the original release still services arriving waiters.
unsafe fn try_lock_uncontended(addr: usize, owner: u32, unlock: Lock) -> Option<Locked> {
    if addr == 0 || addr % 8 != 0 || addr.checked_add(0x14).is_none() {
        return None;
    }
    let word = unsafe { &*(addr as *const AtomicU64) };
    if !claim_idle_lock(word, owner) { return None; }
    unsafe { (&*((addr + 0x10) as *const AtomicU32)).store(1, Relaxed) };
    Some(Locked { addr, unlock })
}

fn try_pressure_lock(base: usize) -> Option<Locked> {
    if base == 0 { return None; }
    let owner = current_lock_owner()?;
    let addr = base.checked_add(LOCK)?;
    let unlock: Lock = unsafe { std::mem::transmute(base + DROP_LOCK) };
    unsafe { try_lock_uncontended(addr, owner, unlock) }
}

/// Execute only the immediate native selection under its original
/// lock. No pool lease is held while acquiring the lock. The caller
/// validates and retires the selected chain before committing its
/// free-slot reservation; unlock before context publication/ResetX.
pub(super) fn try_rotation<T>(ctx:usize,backing:Option<super::ring_backing::ContextBacking>,
    claim:impl FnOnce(usize)->Option<T>) -> RotationSelection<T> {
    let base=BASE.load(Relaxed);
    if ctx==0 || !super::ring_provenance::pressure_progress_enabled() { return RotationSelection::Refused; }
    unsafe {
        let Some(_guard)=try_pressure_lock(base) else {return RotationSelection::Refused;};
        let count=((base+COUNT) as *const u32).read_unaligned() as usize;
        let Some(ring)=Ring::new(base+HEAD,get(base+TABLE),count).filter(|r|r.validate()) else {return RotationSelection::Refused;};
        let done:Done=std::mem::transmute(base+FENCE_DONE);
        let result=ring.rotate_attempt_with(ctx,|token|done(token)!=0,claim,|publish| {
            match backing {Some(b)=>b.with_commit(publish),None=>publish()}
        });
        if matches!(&result,RotationSelection::LostPublication(_)) {
            eprintln!("VIctory: ring backing changed after committed rotation slot; refusing unlink/replay");
            std::process::abort();
        }
        result
    }
}

/// Bounded optional recovery for native node exhaustion, distinct from
/// allocator pool exhaustion. Reacquire the actual original lock for
/// each observation; never wait with ring/pool/ledger locks retained.
pub(super) fn recover_for_rotation(class:super::ring_provenance::PoolClass,
    mut still_ready:impl FnMut()->bool)->bool {
    use super::ring_provenance::{self as provenance,PoolHead};
    if !provenance::bounded_landing_progress_enabled() {return false;}
    let base=BASE.load(Relaxed);
    let deadline=std::time::Instant::now()+std::time::Duration::from_millis(2);
    recover_rotation_progress(deadline,&mut still_ready,|| {
        unsafe {
            let Some(_guard)=try_pressure_lock(base) else {return NodeAvailability::Refused;};
            let count=((base+COUNT) as *const u32).read_unaligned() as usize;
            let Some(ring)=Ring::new(base+HEAD,get(base+TABLE),count).filter(|r|r.validate()) else {return NodeAvailability::Refused;};
            if provenance::pool_head(class)==PoolHead::Unknown {return NodeAvailability::Refused;}
            let done:Done=std::mem::transmute(base+FENCE_DONE);
            let node=ring.rotation_availability(|token|done(token)!=0,
                |at,token|provenance::rotation_selected_chain(at,token),|at,token|
                provenance::rotation_landing_for_node(at,token),|at,token|
                provenance::rotation_reserve_landing(at,token));
            // A node receipt does not imply a free slot in the caller's
            // class. Before waiting for it, prove the separate class
            // obligation on this same validated topology. The proof is
            // discarded; it can never authorize a future pop.
            require_rotation_pool(node,||ring.rotation_pool_availability(
                ||provenance::pool_head(class),|token| {done(token);},
                |at,token|provenance::rotation_pool_obligation(at,token,class)))
        }
    },|| {
        // No selection guard survives this call. Independently return
        // an exact ready slot even if it belongs to a different linked
        // node than the first eligible block. Never unlink that node.
        if provenance::pool_head(class)==PoolHead::Empty {
            let _=replenish_for_lazy(class);
        }
        match provenance::pool_head(class) {
            PoolHead::Available=>NodeAvailability::Ready,
            PoolHead::Unknown=>NodeAvailability::Refused,
            PoolHead::Empty=> {
                // Re-observe the actual class obligation under the
                // original lock, not a stale pre-wait class receipt.
                let progress=unsafe {
                    let Some(_guard)=try_pressure_lock(base) else {return NodeAvailability::Refused;};
                    let count=((base+COUNT) as *const u32).read_unaligned() as usize;
                    let Some(ring)=Ring::new(base+HEAD,get(base+TABLE),count).filter(|r|r.validate()) else {return NodeAvailability::Refused;};
                    let done:Done=std::mem::transmute(base+FENCE_DONE);
                    ring.rotation_pool_availability(||provenance::pool_head(class),
                        |token| {done(token);},|at,token|provenance::rotation_pool_obligation(at,token,class))
                };
                if matches!(progress,NodeAvailability::Ready) {
                    // Ready is only proof of a retireable slot (or an
                    // observed head). Drop the ring guard, retire if
                    // needed, and require a real published head.
                    if provenance::pool_head(class)==PoolHead::Empty {
                        let _=replenish_for_lazy(class);
                    }
                    if provenance::pool_head(class)==PoolHead::Available {NodeAvailability::Ready}
                    else {NodeAvailability::Refused}
                } else {progress}
            },
        }
    },|wait,deadline|wait.wait_until(deadline))
}

fn require_rotation_pool<T>(node:NodeAvailability<T>,
    pool:impl FnOnce()->NodeAvailability<T>)->NodeAvailability<T> {
    if matches!(node,NodeAvailability::Wait(_))
        && matches!(pool(),NodeAvailability::Refused) {NodeAvailability::Refused}
    else {node}
}

/// One budget for node-fence, actual selected serial-chain and independent
/// class-slot pressure. Each observation returns after dropping its
/// original ring/pool/ledger guards. The real pop and unlink still occur
/// only in the subsequent checked selection transaction.
fn recover_rotation_progress<W>(deadline:std::time::Instant,
    mut still_ready:impl FnMut()->bool,
    mut node:impl FnMut()->NodeAvailability<W>,
    mut pool:impl FnMut()->NodeAvailability<W>,
    mut wait:impl FnMut(W,std::time::Instant)->bool)->bool {
    for attempt in 0..=2 {
        if !still_ready() {return false;}
        let availability=match node() {
            NodeAvailability::Ready=>{
                if !still_ready() {return false;}
                pool()
            }
            other=>other,
        };
        match availability {
            NodeAvailability::Ready=>return still_ready(),
            NodeAvailability::Wait(ticket) if attempt<2 && std::time::Instant::now()<deadline=>{
                if !still_ready() || !wait(ticket,deadline) {return false;}
            }
            _=>return false,
        }
    }
    false
}

/// Locate a real candidate from the exact range being drained. The
/// ordinary packet attachment published the node under this lock.
pub(super) fn pressure_target(serial: u64, lists: &[usize]) -> Option<super::ring_provenance::PressureTarget> {
    let base=BASE.load(Relaxed);
    unsafe {
        let _guard=try_pressure_lock(base)?;
        let count=((base+COUNT) as *const u32).read_unaligned() as usize;
        let ring=Ring::new(base+HEAD,get(base+TABLE),count).filter(|r|r.validate())?;
        let mut at=get(ring.head+8);
        for _ in 0..ring.count {
            if at==ring.head { break; }
            if get(at+0x18) as u64==serial {
                if let Some(target)=super::ring_provenance::pressure_target_for_node(at,serial,lists) {
                    return Some(target);
                }
            }
            at=get(at+8);
        }
        None
    }
}

/// Called by the single submit consumer before dequeue, with the FIFO
/// unlocked and the actual admitted packet range still protected.
/// Do not acquire the original ring lock from the FIFO lock graph.
pub(super) fn active_pressure_targets(base:usize,token:u64,fence:usize,lists:&[usize])
    ->[Option<super::ring_provenance::PressureTarget>;2] {
    use super::ring_provenance::{self as provenance,PoolClass,PoolHead};
    let mut targets=[None,None];
    if !provenance::bounded_landing_progress_enabled() || !installed()
        || BASE.load(Relaxed)!=base || token>>56>4 || fence==0 {return targets;}
    // Do not walk the shared ring on every ordinary submission.
    // Only classes genuinely exhausted at the protected capture point
    // need this optional correlation. Later exhaustion can still use
    // the established independent landing path.
    let needed=PoolClass::ALL.map(|class|provenance::pool_head(class)==PoolHead::Empty);
    if !needed.iter().any(|&empty|empty) {return targets;}
    unsafe {
        let Some(_guard)=try_pressure_lock(base) else {return targets;};
        let count=((base+COUNT) as *const u32).read_unaligned() as usize;
        let Some(ring)=Ring::new(base+HEAD,get(base+TABLE),count).filter(|r|r.validate()) else {return targets;};
        let mut at=get(ring.head+8);
        for _ in 0..ring.count {
            if at==ring.head {break;}
            if get(at+0x18) as u64==token {
                for (i,class) in PoolClass::ALL.into_iter().enumerate() {
                    if needed[i] && targets[i].is_none()
                        && provenance::pool_head(class)==PoolHead::Empty {
                        targets[i]=provenance::pressure_target_for_class(at,token,lists,class,Some(fence));
                    }
                }
            }
            if targets.iter().enumerate().all(|(i,target)|!needed[i] || target.is_some()) {break;}
            at=get(at+8);
        }
    }
    targets
}

fn observe_active_target(target:&super::ring_provenance::PressureTarget,class:super::ring_provenance::PoolClass)
    ->ActiveProgress<PoolLanding> {
    use super::ring_provenance as provenance;
    let base=BASE.load(Relaxed);
    if target.class()!=class || !provenance::bounded_landing_progress_enabled() {return ActiveProgress::Refused;}
    unsafe {
        let Some(_guard)=try_pressure_lock(base) else {return ActiveProgress::Refused;};
        let count=((base+COUNT) as *const u32).read_unaligned() as usize;
        let Some(ring)=Ring::new(base+HEAD,get(base+TABLE),count).filter(|r|r.validate()) else {return ActiveProgress::Refused;};
        let mut at=get(ring.head+8);
        for _ in 0..ring.count {
            if at==ring.head {break;}
            if at==target.node() && get(at+0x18) as u64==target.token() {
                let done:Done=std::mem::transmute(base+FENCE_DONE);
                done(target.token());
                return provenance::active_target_progress(target);
            }
            at=get(at+8);
        }
    }
    ActiveProgress::Refused
}

/// Wait-free admission attempt: the actual native node token must
/// pass, and the target must still be a member of the original list.
/// Never keep the shared ring lock across the subsequent lazy tail.
pub(super) fn with_completed_pressure_target<T>(target: &super::ring_provenance::PressureTarget,
    claim: impl FnOnce() -> Option<T>) -> Option<T> {
    let base=BASE.load(Relaxed);
    unsafe {
        let _guard=try_pressure_lock(base)?;
        let count=((base+COUNT) as *const u32).read_unaligned() as usize;
        let ring=Ring::new(base+HEAD,get(base+TABLE),count).filter(|r|r.validate())?;
        let mut at=get(ring.head+8);
        for _ in 0..ring.count {
            if at==ring.head { break; }
            if at==target.node() {
                if get(at+0x18) as u64 != target.token() { return None; }
                let done:Done=std::mem::transmute(base+FENCE_DONE);
                return if done(target.token()) != 0 { claim() } else { None };
            }
            at=get(at+8);
        }
        None
    }
}

/// Independent pressure progress for a lazy publisher that had space in
/// its current ring block but no free allocator. No pool-lifetime read
/// guard may be held by this caller. Use only the uncontended original
/// CPU lock and checked topology; never acquire or unlink a node.
pub(super) fn replenish_for_lazy(class: super::ring_provenance::PoolClass) -> bool {
    use super::ring_provenance::{self as provenance, PoolHead};
    if !provenance::pressure_progress_enabled() || provenance::pool_head(class) != PoolHead::Empty {
        return false;
    }
    let base = BASE.load(Relaxed);
    if base == 0 {
        return false;
    }
    unsafe {
        let Some(_guard) = try_pressure_lock(base) else { return false; };
        let done: Done = std::mem::transmute(base + FENCE_DONE);
        let count = ((base + COUNT) as *const u32).read_unaligned() as usize;
        let Some(ring) = Ring::new(base + HEAD, get(base + TABLE), count).filter(|r| r.validate())
        else {
            return false;
        };
        let progress = ring.replenish_pool(
            || provenance::pool_head(class),
            |token| done(token) != 0,
            |at| provenance::retire_for_pool(at, class),
        );
        if progress {
            POOL_PROGRESS.fetch_add(1, Relaxed);
        }
        progress
    }
}

/// Take a snapshot of one real completion obligation while the free list
/// is protected. Drop every original/pool/ledger lock before waiting.
/// A recursive entry cannot release the caller's outer lock, so refuse
/// that case rather than sleeping with the original lock still owned.
pub(super) enum PoolLanding {
    Allocator(victory_gpu::list::AllocatorLandingWait),
    Fence(victory_gpu::FenceLandingWait),
}
impl PoolLanding {
    pub(super) fn wait(self) -> bool {
        match self {
            Self::Allocator(wait) => wait.wait(),
            Self::Fence(wait) => wait.wait(),
        }
    }
    fn wait_until(self, deadline: std::time::Instant) -> bool {
        match self {
            Self::Allocator(wait) => wait.wait_until(deadline),
            Self::Fence(wait) => wait.wait_until(deadline),
        }
    }
}

pub(super) fn landing_for_lazy(
    class: super::ring_provenance::PoolClass,
) -> Option<PoolLanding> {
    if !super::ring_provenance::active() {
        return None;
    }
    find_pool_landing(class, false)
}

fn find_pool_landing(
    class: super::ring_provenance::PoolClass,
    bounded: bool,
) -> Option<PoolLanding> {
    use super::ring_provenance::{self as provenance, PoolHead};
    if !provenance::pressure_progress_enabled()
        || provenance::pool_head(class) != PoolHead::Empty
    {
        return None;
    }
    let base = BASE.load(Relaxed);
    if base == 0 { return None; }
    unsafe {
        let _guard = try_pressure_lock(base)?;
        let count = ((base + COUNT) as *const u32).read_unaligned() as usize;
        let ring = Ring::new(base + HEAD, get(base + TABLE), count).filter(|r| r.validate())?;
        let mut p = get(ring.head + 8);
        for _ in 0..ring.count {
            if p == ring.head || provenance::pool_head(class) != PoolHead::Empty {
                break;
            }
            // An unfinished token can become complete when this exact
            // flight lands. Never wait on the token itself, and never
            // use this scan to retire a node with an unfinished token.
            let token = get(p + 0x18) as u64;
            if token != IN_USE {
                if let Some(wait) = provenance::landing_for_pool(p, class, bounded) {
                    return Some(PoolLanding::Allocator(wait));
                }
                if token != FRESH {
                    let done: Done = std::mem::transmute(base + FENCE_DONE);
                    if done(token) == 0 {
                        if let Some(wait) = provenance::fence_landing_for_pool(p, class, token) {
                            return Some(PoolLanding::Fence(wait));
                        }
                    }
                }
            }
            p = get(p + 8);
        }
        None
    }
}

/// Original lazy publisher still owns its pop. First return any already
/// completed slot; when all known candidates are busy, let only an
/// independently admitted landing make progress for a bounded interval.
/// No record allocation, slot reservation, or title credit is fabricated.
pub(super) fn recover_for_original_lazy(class: super::ring_provenance::PoolClass) {
    recover_for_original_lazy_while(class,||true);
}

/// Rotation's existing pool-only assist can retain its exact caller
/// proof without changing the original lazy fallback or adding a wait.
pub(super) fn recover_for_original_lazy_while(class: super::ring_provenance::PoolClass,
    mut still_ready:impl FnMut()->bool) {
    use super::ring_provenance::{self as provenance, PoolHead};
    if !still_ready() || replenish_for_lazy(class) || !provenance::bounded_landing_progress_enabled() {
        return;
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2);
    let retry_queued = super::tracker_dispatch::pressure_drain_in_scope(class);
    // Only a genuinely popped range with an exact pre-dequeue
    // correlation permits the extra observations without a new drain.
    // The snapshot releases FIFO/ACTIVE before any ring acquisition.
    recover_pool_progress(deadline,retry_queued,&mut still_ready,
        ||provenance::pool_head(class)==PoolHead::Empty,
        ||find_pool_landing(class,true),
        ||super::tracker_submit::active_pressure_target(BASE.load(Relaxed),class),
        |target|observe_active_target(target,class),
        ||replenish_for_lazy(class),
        |wait,deadline|wait.wait_until(deadline));
    // A completion racing the deadline still deserves a final exact
    // nonblocking scan. Availability never substitutes for the pop.
    if still_ready() && provenance::pool_head(class) == PoolHead::Empty {
        let _ = replenish_for_lazy(class);
    }
}

/// Preserve the prior independently landing scan first. Only on its
/// absence can an exact active-popped target open additional bounded
/// observations. Once captured, never substitute another occurrence.
/// No new waits on consumer execution or a receipt lock; only existing
/// independent tickets may consume the shared two-wait budget.
fn recover_pool_progress<T,W>(deadline:std::time::Instant,retry_queued:bool,
    mut still_ready:impl FnMut()->bool,mut empty:impl FnMut()->bool,
    mut landing:impl FnMut()->Option<W>,mut capture:impl FnMut()->Option<T>,
    mut observe:impl FnMut(&T)->ActiveProgress<W>,
    mut replenish:impl FnMut()->bool,mut wait:impl FnMut(W,std::time::Instant)->bool) {
    let mut active=None;
    let mut waits=0;
    for attempt in 0..8 {
        if !still_ready() || std::time::Instant::now()>=deadline || !empty() {break;}
        if attempt>=2 && !retry_queued && active.is_none() {break;}
        let ticket=if let Some(target)=active.as_ref() {
            match observe(target) {
                ActiveProgress::Wait(ticket)=>Some(ticket),
                ActiveProgress::Pending=>None,
                ActiveProgress::Ready=>{
                    if still_ready() {let _=replenish();}
                    break;
                }
                ActiveProgress::Refused=>break,
            }
        } else if let Some(ticket)=landing() {Some(ticket)}
        else if retry_queued {None}
        else {
            if !still_ready() {break;}
            let Some(target)=capture() else {break;};
            active=Some(target);
            match observe(active.as_ref().unwrap()) {
                ActiveProgress::Wait(ticket)=>Some(ticket),
                ActiveProgress::Pending=>None,
                ActiveProgress::Ready=>{
                    if still_ready() {let _=replenish();}
                    break;
                }
                ActiveProgress::Refused=>break,
            }
        };
        if !still_ready() || std::time::Instant::now()>=deadline {break;}
        if let Some(ticket)=ticket {
            if waits==2 {break;}
            waits+=1;
            if !wait(ticket,deadline) {break;}
        } else {
            // A bounded resnapshot is not a completion or slot credit.
            std::thread::yield_now();
        }
        if !still_ready() || replenish() {break;}
    }
}

extern "win64" fn replace(ctx: usize) -> usize {
    let base = BASE.load(Relaxed);
    unsafe {
        let original: Original = std::mem::transmute(SITE.original());
        if ctx == 0 {
            FALLBACK.fetch_add(1, Relaxed);
            if super::ring_provenance::active() {
                return 0;
            }
            return original(ctx);
        }
        if super::ring_backing::context_backing(base,ctx).is_none() {
            FALLBACK.fetch_add(1,Relaxed);
            return original(ctx);
        }
        let lock: Lock = std::mem::transmute(base + TAKE_LOCK);
        let unlock: Lock = std::mem::transmute(base + DROP_LOCK);
        let done: Done = std::mem::transmute(base + FENCE_DONE);
        lock(base + LOCK);
        let guard = Locked {
            addr: base + LOCK,
            unlock,
        };
        // The original initializer sets this table pointer and u32 count.
        let table = get(base + TABLE);
        let count = ((base + COUNT) as *const u32).read_unaligned() as usize;
        let ring = Ring::new(base + HEAD, table, count);
        if let Some(ring) = ring.filter(|r| r.validate()) {
            if super::ring_provenance::pressure_progress_enabled() {
                for class in super::ring_provenance::PoolClass::ALL {
                    if super::ring_provenance::pool_head(class)
                        == super::ring_provenance::PoolHead::Empty
                        && ring.replenish_pool(
                            || super::ring_provenance::pool_head(class),
                            |token| done(token) != 0,
                            |at| super::ring_provenance::retire_for_pool(at, class),
                        )
                        && super::ring_provenance::pool_head(class)
                            == super::ring_provenance::PoolHead::Available
                    {
                        POOL_PROGRESS.fetch_add(1, Relaxed);
                    }
                }
            }
            let node = if super::ring_provenance::active() {
                ring.handout_guarded(
                    ctx,
                    |token| done(token) != 0,
                    |at| super::ring_provenance::eligible(at),
                    |at| super::ring_provenance::retire_before_unlink(at),
                )
            } else if super::ring_provenance::enabled() {
                ring.handout_guarded(
                    ctx,
                    |token| done(token) != 0,
                    |at| {
                        super::ring_provenance::observe_before_selection(at);
                        true
                    },
                    |_| true,
                )
            } else {
                ring.handout(ctx, |token| done(token) != 0)
            };
            if node!=0 {super::ring_provenance::record_selected(ctx,node);}
            drop(guard);
            if node == 0 {
                NO_NODE.fetch_add(1, Relaxed);
            } else {
                SELECTED.fetch_add(1, Relaxed);
            }
            return node;
        }
        // No polling or node writes yet. Release before the original call;
        // it acquires the same lock itself.
        drop(guard);
        FALLBACK.fetch_add(1, Relaxed);
        if super::ring_provenance::active() {
            0
        } else {
            original(ctx)
        }
    }
}

pub(super) fn installed() -> bool {
    SITE.stats.installed.load(Relaxed)
}

pub(super) fn install(base: usize, size: usize, tls: Option<StaticTlsInfo>) {
    if Mode::of(SITE.name) != Mode::On || base == 0 || base.checked_add(size).is_none() {
        return;
    }
    if HEAD + 16 > size
        || !lock_checked(base, size, tls)
        || !CHECKS.iter().all(|&(rva, len, hash)| {
            rva.checked_add(len).is_some_and(|end| end <= size)
                && super::ring_outer::fingerprint(unsafe {
                    std::slice::from_raw_parts((base + rva) as *const u8, len)
                }) == hash
        })
    {
        eprintln!(
            "VIctory: {} original retained (ring/lock/fence fingerprint mismatch)",
            SITE.name
        );
        return;
    }
    BASE.store(base, Relaxed);
    // lock_checked above validated the actual loader TLS slot, its thunk
    // and the full original acquisition function. The optional pressure
    // path refuses uninitialized owners without invoking title helpers.
    LOCK_TLS_INDEX.store(tls.unwrap().index as usize, Relaxed);
    let _ = shadow::install_replacement(base, size, &SITE, replace as *const () as usize);
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    SITE.stats.installed.load(Relaxed).then(|| {
        format!(
            "selected={} none={} original_fallback={} pool_progress={}",
            SELECTED.load(Relaxed),
            NO_NODE.load(Relaxed),
            FALLBACK.load(Relaxed),
            POOL_PROGRESS.load(Relaxed)
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[repr(C)]
    struct TestLock {
        word: AtomicU64,
        padding: u64,
        depth: AtomicU32,
    }
    unsafe extern "win64" fn test_release(addr: usize) {
        let lock = unsafe { &*(addr as *const TestLock) };
        assert_eq!(lock.depth.swap(0, Relaxed), 1);
        assert_eq!(lock.word.swap(LOCK_IDLE, AcqRel) as u32, 1);
    }
    #[test]
    fn b149_pressure_lock_refuses_waiters_recursion_and_unknown_owner() {
        let lock = TestLock { word: AtomicU64::new(LOCK_IDLE), padding: 0, depth: AtomicU32::new(0) };
        let addr = &lock as *const TestLock as usize;
        assert!(unsafe { try_lock_uncontended(addr, u32::MAX, test_release) }.is_none());
        assert_eq!(lock.word.load(Acquire), LOCK_IDLE);
        for word in [(3u64 << 32) | 1, (7u64 << 32) | 2, LOCK_IDLE | 1] {
            lock.word.store(word, Relaxed);
            lock.depth.store(9, Relaxed);
            assert!(unsafe { try_lock_uncontended(addr, 3, test_release) }.is_none());
            assert_eq!(lock.word.load(Acquire), word);
            assert_eq!(lock.depth.load(Relaxed), 9);
        }
        lock.word.store(LOCK_IDLE, Relaxed);
        lock.depth.store(0, Relaxed);
        let guard = unsafe { try_lock_uncontended(addr, 3, test_release) }.unwrap();
        assert_eq!(lock.word.load(Acquire), (3u64 << 32) | 1);
        assert_eq!(lock.depth.load(Relaxed), 1);
        assert!(unsafe { try_lock_uncontended(addr, 3, test_release) }.is_none());
        drop(guard);
        assert_eq!(lock.word.load(Acquire), LOCK_IDLE);
        assert_eq!(lock.depth.load(Relaxed), 0);
    }
    #[test]
    fn b149_pressure_lock_exactly_one_concurrent_claim() {
        let word = AtomicU64::new(LOCK_IDLE);
        std::thread::scope(|s| {
            let a = s.spawn(|| claim_idle_lock(&word, 5));
            let b = s.spawn(|| claim_idle_lock(&word, 9));
            let a = a.join().unwrap();
            let b = b.join().unwrap();
            assert_ne!(a, b);
            assert_eq!(word.load(Acquire), (u64::from(if a { 5u32 } else { 9u32 }) << 32) | 1);
        });
    }
    struct Fixture {
        head: Box<[usize; 2]>,
        nodes: Box<[[usize; 11]]>,
    }
    impl Fixture {
        fn new(tokens: &[u64]) -> Self {
            let mut f = Self {
                head: Box::new([0; 2]),
                nodes: vec![[0; 11]; tokens.len()].into_boxed_slice(),
            };
            let head = f.head.as_mut_ptr() as usize;
            let table = f.nodes.as_mut_ptr() as usize;
            f.head[0] = if tokens.is_empty() {
                head
            } else {
                table + (tokens.len() - 1) * STRIDE
            };
            f.head[1] = if tokens.is_empty() { head } else { table };
            for (i, &token) in tokens.iter().enumerate() {
                f.nodes[i][0] = if i == 0 {
                    head
                } else {
                    table + (i - 1) * STRIDE
                };
                f.nodes[i][1] = if i + 1 == tokens.len() {
                    head
                } else {
                    table + (i + 1) * STRIDE
                };
                f.nodes[i][2] = 0x100000 + i * 0x1000;
                f.nodes[i][3] = token as usize;
                f.nodes[i][4] = 0xFFFFFFFF_00000007;
                f.nodes[i][5] = 0xABAB;
                f.nodes[i][6] = 0xCCCC;
                f.nodes[i][7] = 0xDDDD;
                f.nodes[i][8] = 0xEEEE;
                f.nodes[i][9] = 0x1234;
                f.nodes[i][10] = 0x5678;
            }
            f
        }
        fn ring(&mut self) -> Ring {
            Ring::new(
                self.head.as_mut_ptr() as usize,
                self.nodes.as_mut_ptr() as usize,
                self.nodes.len(),
            )
            .unwrap()
        }
    }
    #[test]
    fn b206_committed_rotation_requires_lease_through_unlink() {
        let mut f=Fixture::new(&[11,12,13]);
        let ring=f.ring();
        let nodes=f.nodes.clone();
        let head=*f.head;
        let claimed=std::cell::Cell::new(false);
        let result=unsafe {ring.rotate_attempt_with(7,|_|true,|at| {
            assert_eq!(at,ring.table);
            claimed.set(true);
            Some(42)
        },|_| {
            assert!(claimed.get());
            // Registration was withdrawn after the slot committed.
            false
        })};
        assert!(matches!(result,RotationSelection::LostPublication(42)));
        assert_eq!(f.nodes,nodes);
        assert_eq!(*f.head,head);
        claimed.set(false);
        let result=unsafe {ring.rotate_attempt_with(7,|_|true,|_| {
            claimed.set(true);
            Some(43)
        },|publish| {
            assert!(claimed.get());
            assert_eq!(get(ring.table+0x40),nodes[0][8]);
            assert!(publish());
            assert_eq!(get(ring.table+0x40),7);
            true
        })};
        assert!(matches!(result,RotationSelection::Rotated(at,43) if at==ring.table));
        assert!(unsafe {ring.validate()});
    }

    #[test]
    fn b194_rotation_waits_only_for_real_tail_reserve_and_reselects() {
        let mut f=Fixture::new(&[11,12,13,IN_USE,5u64<<56|14]);
        let ring=f.ring();
        let before=f.nodes.clone();
        let old_head=*f.head;
        assert!(matches!(unsafe {ring.rotate_attempt(7,|_|false,|_|panic!("no node"))},
            RotationSelection::<()>::NoNode));
        let mut sampled=Vec::new();
        let waiting=unsafe {ring.rotation_availability(|_|false,|_,_|panic!("no selected node"),|at,token| {
            sampled.push((at,token));
            Some(token)
        },|_,_|panic!("no earlier eligible node"))};
        assert!(matches!(waiting,NodeAvailability::Wait(13)));
        assert_eq!(sampled,[(ring.table+2*STRIDE,13)]);
        assert_eq!(f.nodes,before);
        assert_eq!(*f.head,old_head);
        // Independent completion only changes the actual fence predicate.
        // The earliest eligible node is now 11, not our waited node 13.
        assert!(matches!(unsafe {ring.rotation_availability(|t|t==11||t==13,
            |at,token| {assert_eq!((at,token),(ring.table,11));NodeAvailability::Ready},
            |_,_|panic!("already selectable"),|_,_|panic!("already selectable"))},NodeAvailability::<()>::Ready));
        assert!(matches!(unsafe {ring.rotate_attempt(7,|t|t==11||t==13,|at| {
            assert_eq!(at,ring.table);None::<()>
        })},RotationSelection::Refused));
        assert_eq!(f.nodes,before);
        assert!(matches!(unsafe {ring.rotate_attempt(7,|t|t==11||t==13,|at| {
            assert_eq!(at,ring.table);Some(42)
        })},RotationSelection::Rotated(at,42) if at==ring.table));
        assert!(unsafe {ring.validate()});
        let mut f=Fixture::new(&[11,12,IN_USE,5u64<<56|14]);
        let ring=f.ring();
        assert!(matches!(unsafe {ring.rotation_availability(|_|false,|_,_|panic!("no selected node"),
            |_,_|panic!("no ordinary eligible tail obligation"),|_,_|panic!("no ordinary reserve"))},NodeAvailability::<()>::Refused));
        let mut f=Fixture::new(&[11,12]);
        let ring=f.ring();
        assert!(matches!(unsafe {ring.rotation_availability(|_|false,|_,_|panic!("no selected node"),
            |_,_|panic!("reserve cannot be restored"),|_,_|panic!("reserve cannot be restored"))},NodeAvailability::<()>::Refused));
    }

    #[test]
    fn b199_early_selection_waits_only_for_later_reserve_fence_and_independent_slot() {
        use std::cell::Cell;
        let mut f=Fixture::new(&[11,12,13,14]);
        let ring=f.ring();
        let before=f.nodes.clone();
        let head=*f.head;
        let state=Cell::new(0);
        let ready=recover_rotation_progress(std::time::Instant::now()+std::time::Duration::from_secs(1),
            ||true,||unsafe {ring.rotation_availability(|t|t==11 || (state.get()>0 && t==13),
                |at,token| {
                    assert_eq!((at,token),(ring.table,11));
                    NodeAvailability::Ready
                },|_,_|panic!("reserve witness need not own an allocator"),
                |at,token| {
                    assert_eq!((at,token),(ring.table+2*STRIDE,13));
                    Some(13)
                })},
            ||if state.get()==1 {NodeAvailability::Wait(22)} else {NodeAvailability::Ready},
            |ticket,_| {
                assert_eq!((ticket,state.get()),if state.get()==0 {(13,0)} else {(22,1)});
                state.set(state.get()+1);
                true
            });
        assert!(ready);
        assert_eq!(state.get(),2);
        // Neither scan nor the two admitted completion observations
        // select/unlink, advance the generation or mutate serials.
        assert_eq!(f.nodes,before);
        assert_eq!(*f.head,head);
        assert!(matches!(unsafe {ring.rotate_attempt(7,|t|t==11||t==13,|at| {
            assert_eq!(at,ring.table);
            Some(42)
        })},RotationSelection::Rotated(at,42) if at==ring.table));
        assert_eq!(f.nodes[2],before[2]);
        assert_eq!(f.nodes[3],before[3]);
        assert!(unsafe {ring.validate()});
    }

    #[test]
    fn b199_reserve_only_never_skips_unknown_selected_chain_or_unproved_fence() {
        let mut f=Fixture::new(&[11,12,13,14]);
        let ring=f.ring();
        let before=f.nodes.clone();
        let head=*f.head;
        assert!(matches!(unsafe {ring.rotation_availability(|t|t==11,
            |at,token| {
                assert_eq!((at,token),(ring.table,11));
                NodeAvailability::Refused
            },|_,_|panic!("cannot skip first eligible node"),
            |_,_|panic!("unknown first selected chain"))},NodeAvailability::<()>::Refused));
        assert!(matches!(unsafe {ring.rotation_availability(|t|t==11,
            |_,_|NodeAvailability::Ready,
            |_,_|panic!("tail serials are not the obligation"),
            |_,_|None::<()>)},NodeAvailability::Refused));
        assert_eq!(f.nodes,before);
        assert_eq!(*f.head,head);
        // With no earlier eligible node, a third-or-later candidate
        // must itself have the complete chain proof.
        assert!(matches!(unsafe {ring.rotation_availability(|_|false,
            |_,_|panic!("no selected node"),|at,token| {
                assert_eq!((at,token),(ring.table+2*STRIDE,13));
                Some(token)
            },|_,_|panic!("no earlier selected node"))},NodeAvailability::Wait(13)));
    }

    #[test]
    fn b202_active_popped_observation_does_not_wait_until_exact_landing() {
        use std::cell::Cell;
        let state=Cell::new(0);
        let captures=Cell::new(0);
        let waits=Cell::new(0);
        let head=Cell::new(false);
        recover_pool_progress(std::time::Instant::now()+std::time::Duration::from_secs(1),
            false,||true,||!head.get(),||None,
            ||{captures.set(captures.get()+1);Some(73)},
            |target| {
                assert_eq!(*target,73);
                match state.get() {
                    0=>ActiveProgress::Pending,
                    1=>ActiveProgress::Wait(17),
                    2=>ActiveProgress::Wait(23),
                    3=>ActiveProgress::Ready,
                    _=>panic!("unexpected observation"),
                }
            },|| {
                if state.get()==0 {state.set(1);return false;}
                if state.get()==3 {head.set(true);true} else {false}
            },|ticket,_| {
                assert_eq!((ticket,state.get()),if waits.get()==0 {(17,1)} else {(23,2)});
                assert!(!head.get());
                waits.set(waits.get()+1);
                state.set(state.get()+1);
                true
            });
        assert_eq!((captures.get(),waits.get(),head.get()),(1,2,true));
    }

    #[test]
    fn b202_active_popped_refuses_stale_target_and_bounds_nonlanding_rescans() {
        use std::cell::Cell;
        let observations=Cell::new(0);
        let rescans=Cell::new(0);
        for stale in [true,false] {
            observations.set(0);rescans.set(0);
            recover_pool_progress::<u32,u32>(std::time::Instant::now()+std::time::Duration::from_secs(1),
                false,||true,||true,||None,||Some(73),
                |target| {
                    assert_eq!(*target,73);
                    observations.set(observations.get()+1);
                    if stale && observations.get()==2 {ActiveProgress::Refused}
                    else {ActiveProgress::Pending}
                },||{rescans.set(rescans.get()+1);false},
                |_,_|panic!("no independently admitted landing"));
            assert_eq!((observations.get(),rescans.get()),if stale {(2,1)} else {(8,8)});
        }
        // Existing independently landing path never needs ACTIVE.
        recover_pool_progress::<u32,u32>(std::time::Instant::now()+std::time::Duration::from_secs(1),
            false,||true,||true,||Some(5),||panic!("existing ticket"),
            |_|panic!("existing ticket"),||true,|ticket,_|{assert_eq!(ticket,5);true});
    }

    #[test]
    fn b201_cross_class_candidate_requires_independent_slot_and_real_head() {
        use super::super::ring_provenance::{PoolClass,PoolHead};
        use std::cell::Cell;
        // Neither fence is initially complete. The first two nodes can
        // supply a class slot but cannot satisfy the traversal reserve.
        // Node 2 has only the other class's serial chain.
        for (requested,other) in [(PoolClass::Graphics,PoolClass::Compute),
                                  (PoolClass::Compute,PoolClass::Graphics)] {
            let mut f=Fixture::new(&[11,IN_USE,13,5u64<<56|14]);
            let ring=f.ring();
            let before=f.nodes.clone();
            let old_head=*f.head;
            let state=Cell::new(0);
            let head=Cell::new(PoolHead::Empty);
            let class_at=|at| if at==ring.table {requested} else {other};
            let done=|token| token==13 && state.get()>=1 || token==11 && state.get()>=2;
            let obligation=|at,token| {
                assert!(token==11 || token==13);
                if class_at(at)!=requested {return NodeAvailability::Refused;}
                if state.get()>=2 {NodeAvailability::Ready} else {NodeAvailability::Wait(11)}
            };
            let ready=recover_rotation_progress(std::time::Instant::now()+std::time::Duration::from_secs(1),
                ||true,||unsafe {
                    let node=ring.rotation_availability(done,|at,token| {
                        assert_eq!((at,token),if state.get()==1 {(ring.table+2*STRIDE,13)} else {(ring.table,11)});
                        NodeAvailability::Ready
                    },|at,token| {
                        assert_eq!((at,token),(ring.table+2*STRIDE,13));
                        assert_eq!(class_at(at),other);
                        Some(13)
                    },|_,_|panic!("no earlier eligible node"));
                    require_rotation_pool(node,||ring.rotation_pool_availability(||head.get(),|_|{},obligation))
                },||unsafe {
                    let _=ring.replenish_pool(||head.get(),done,|at| {
                        if class_at(at)==requested {
                            assert_eq!(state.get(),2);
                            head.set(PoolHead::Available);
                            true
                        } else {false}
                    });
                    if head.get()==PoolHead::Available {NodeAvailability::Ready}
                    else {ring.rotation_pool_availability(||head.get(),|_|{},obligation)}
                },|ticket,_| {
                    assert_eq!(ticket,if state.get()==0 {13} else {11});
                    state.set(state.get()+1);
                    true
                });
            assert!(ready);
            assert_eq!(state.get(),2);
            assert_eq!(head.get(),PoolHead::Available);
            assert_eq!(f.nodes,before);
            assert_eq!(*f.head,old_head);
            // The actual selector re-evaluates the earlier completion.
            // It does not blindly unlink the waited-on reserve node.
            assert!(matches!(unsafe {ring.rotate_attempt(7,done,|at| {
                assert_eq!(at,ring.table);
                assert_eq!(head.get(),PoolHead::Available);
                head.set(PoolHead::Empty);
                Some(42)
            })},RotationSelection::Rotated(at,42) if at==ring.table));
            assert!(unsafe {ring.validate()});
        }
    }

    #[test]
    fn b201_cross_class_wait_refuses_missing_class_and_unknown_head() {
        use super::super::ring_provenance::PoolHead;
        let mut f=Fixture::new(&[11,IN_USE,13,5u64<<56|14]);
        let ring=f.ring();
        let before=f.nodes.clone();
        let old_head=*f.head;
        let mut sampled=Vec::new();
        let rejected=unsafe {require_rotation_pool(NodeAvailability::Wait(13),
            ||ring.rotation_pool_availability(||PoolHead::Empty,|_|{},|at,token| {
                sampled.push((at,token));
                // A reserve fence or a passed/foreign serial is not
                // proof that the requested class can return a slot.
                NodeAvailability::Refused
            }))};
        assert!(matches!(rejected,NodeAvailability::Refused));
        assert_eq!(sampled,[(ring.table,11),(ring.table+2*STRIDE,13)]);
        assert!(matches!(unsafe {require_rotation_pool(NodeAvailability::Wait(13),
            ||ring.rotation_pool_availability(||PoolHead::Unknown,|_|panic!("unknown head"),
                |_,_|panic!("unknown head")))},NodeAvailability::Refused));
        assert!(matches!(unsafe {require_rotation_pool(NodeAvailability::Wait(13),
            ||ring.rotation_pool_availability(||PoolHead::Available,|_|panic!("actual free head"),
                |_,_|panic!("actual free head")))},NodeAvailability::Wait(13)));
        assert_eq!(f.nodes,before);
        assert_eq!(*f.head,old_head);
    }

    #[test]
    fn b198_fence_eligible_first_node_must_land_its_actual_serial_chain() {
        let mut f=Fixture::new(&[11,12,13,14]);
        let ring=f.ring();
        let before=f.nodes.clone();
        let head=*f.head;
        let state=std::cell::Cell::new(0);
        let scans=std::cell::Cell::new(0);
        let ready=recover_rotation_progress(std::time::Instant::now()+std::time::Duration::from_secs(1),
            ||true,|| {
                scans.set(scans.get()+1);
                unsafe {ring.rotation_availability(|t|t==11||t==13,|at,token| {
                    assert_eq!((at,token),(ring.table,11));
                    if state.get()==0 {NodeAvailability::Wait(11)} else {NodeAvailability::Ready}
                },|_,_|panic!("the reserve node is not the selected chain"),
                |_,_|panic!("already selectable"))}
            },|| {
                assert_ne!(state.get(),0);
                if state.get()==1 {NodeAvailability::Wait(22)} else {NodeAvailability::Ready}
            },|ticket,_| {
                assert_eq!((ticket,state.get()),if state.get()==0 {(11,0)} else {(22,1)});
                state.set(state.get()+1);
                true
            });
        assert!(ready);
        assert_eq!(state.get(),2);
        assert_eq!(scans.get(),3);
        assert_eq!(f.nodes,before);
        assert_eq!(*f.head,head);
        assert!(matches!(unsafe {ring.rotate_attempt(7,|t|t==11||t==13,|at| {
            assert_eq!(at,ring.table);
            Some(42)
        })},RotationSelection::Rotated(at,42) if at==ring.table));
    }

    #[test]
    fn b198_rotation_recovery_refuses_unknown_chain_changed_grant_and_third_wait() {
        use std::cell::Cell;
        let deadline=||std::time::Instant::now()+std::time::Duration::from_secs(1);
        assert!(!recover_rotation_progress::<u32>(deadline(),||true,||NodeAvailability::Refused,
            ||panic!("unknown selected chain"),|_,_|panic!("no admitted receipt")));
        let grant=Cell::new(true);
        assert!(!recover_rotation_progress(deadline(),||grant.get(),||NodeAvailability::Wait(11),
            ||panic!("serials not ready"),|_,_| {grant.set(false);true}));
        let waits=Cell::new(0);
        assert!(!recover_rotation_progress(deadline(),||true,||NodeAvailability::Ready,
            ||NodeAvailability::Wait(22),|_,_| {waits.set(waits.get()+1);true}));
        assert_eq!(waits.get(),2);
    }

    #[test]
    fn b184_rotation_claim_precedes_unlink_and_preserves_first_eligible() {
        let mut f=Fixture::new(&[FRESH,IN_USE,17,23]);
        let ring=f.ring();
        let before=f.nodes.clone();
        let old_head=*f.head;
        let mut claims=0;
        let refused=unsafe {ring.rotate(0x4321,|t|t==17,|at| {
            claims+=1;
            assert_eq!(at,ring.table);
            assert_eq!(get(at),ring.head);
            None::<()>
        })};
        assert_eq!(refused,None);
        assert_eq!(f.nodes,before);
        assert_eq!(*f.head,old_head);
        let got=unsafe {ring.rotate(0x4321,|t|t==17,|at| {
            claims+=1;
            assert_eq!(at,ring.table);
            assert_eq!(get(at),ring.head);
            Some(42)
        })};
        assert_eq!(got,Some((ring.table,42)));
        assert_eq!(claims,2);
        assert!(unsafe {ring.validate()});
        assert_eq!(f.head[1],ring.table+STRIDE);
        assert_eq!(f.nodes[0][0..2],[0,0]);
        assert_eq!(f.nodes[0][3],FRESH as usize);
        assert_eq!(f.nodes[0][4],7);
        assert_eq!(f.nodes[0][6..8],[0,0]);
        assert_eq!(f.nodes[0][8],0x4321);
        assert_eq!(f.nodes[0][9],0x1234);
        assert_eq!(f.nodes[0][10],0);
    }

    #[test]
    fn b184_rotation_does_not_claim_without_native_traversal_reserve() {
        let mut f=Fixture::new(&[FRESH,FRESH,IN_USE,18]);
        let ring=f.ring();
        let before=f.nodes.clone();
        assert_eq!(unsafe {ring.rotate(0x4321,|_|false,|_|panic!("reserve absent"))},None::<(usize,())>);
        assert_eq!(f.nodes,before);
        assert!(unsafe {ring.validate()});
    }
    #[test]
    fn reserve_is_traversal_index_not_eligible_count() {
        let mut f = Fixture::new(&[FRESH, IN_USE, 17, 23]);
        let ring = f.ring();
        let mut polls = vec![];
        assert!(unsafe { ring.validate() });
        let got = unsafe {
            ring.handout(0x4321, |t| {
                polls.push(t);
                t == 17
            })
        };
        assert_eq!(got, ring.table);
        assert_eq!(polls, [17]);
        assert_eq!(&*f.head, &[ring.table + 3 * STRIDE, ring.table + STRIDE]);
        assert_eq!(f.nodes[1][0], ring.head);
        assert_eq!(
            f.nodes[0],
            [
                0,
                0,
                0x100000,
                FRESH as usize,
                7,
                0xABAB,
                0,
                0,
                0x4321,
                0x1234,
                0
            ]
        );
        assert!(unsafe { ring.validate() });
    }
    #[test]
    fn no_later_eligible_node_leaves_earlier_candidate_untouched() {
        let mut f = Fixture::new(&[FRESH, FRESH, IN_USE, 9]);
        let ring = f.ring();
        let before = f.nodes.clone();
        let mut polls = vec![];
        assert_eq!(
            unsafe {
                ring.handout(1, |t| {
                    polls.push(t);
                    false
                })
            },
            0
        );
        assert_eq!(polls, [9]);
        assert_eq!(f.nodes, before);
    }
    #[test]
    fn selects_later_candidate_and_unlinks_middle_node() {
        let mut f = Fixture::new(&[IN_USE, 9, 10, FRESH]);
        let ring = f.ring();
        let mut polls = vec![];
        let got = unsafe {
            ring.handout(3, |t| {
                polls.push(t);
                t == 9
            })
        };
        assert_eq!(got, ring.table + STRIDE);
        assert_eq!(polls, [9, 10]);
        assert_eq!(f.nodes[0][1], ring.table + 2 * STRIDE);
        assert_eq!(f.nodes[2][0], ring.table);
        assert_eq!(f.nodes[1][9], 0x1234);
        assert!(unsafe { ring.validate() });
    }
    #[test]
    fn invalid_links_and_bounds_refused_before_polling() {
        let mut f = Fixture::new(&[FRESH, FRESH, FRESH]);
        let ring = f.ring();
        assert!(unsafe { ring.validate() });
        f.nodes[1][1] = 1;
        assert!(!unsafe { ring.validate() });
        f.nodes[1][1] = ring.table + 2 * STRIDE;
        f.nodes[2][0] = ring.head;
        assert!(!unsafe { ring.validate() });
        assert!(Ring::new(ring.head, usize::MAX - 7, 3).is_none());
        assert!(Ring::new(ring.table, ring.table, 3).is_none());
        assert!(Ring::new(ring.head, ring.table, 0).is_none());
    }
    #[test]
    fn empty_and_two_node_lists_do_not_hand_out() {
        let mut f = Fixture::new(&[FRESH, FRESH]);
        let ring = f.ring();
        assert!(unsafe { ring.validate() });
        assert_eq!(
            unsafe { ring.handout(1, |_| panic!("fresh must not poll")) },
            0
        );
        f.head[0] = ring.head;
        f.head[1] = ring.head;
        assert!(unsafe { ring.validate() });
        assert_eq!(
            unsafe { ring.handout(1, |_| panic!("empty must not poll")) },
            0
        );
    }
    #[test]
    fn entry_trampoline_moves_complete_instructions() {
        let site = &SITE.site;
        let plan =
            super::super::tramp::plan(site, site.site.expected, 0x10000, 0x20000, 0x21000, 0x30000)
                .unwrap();
        assert_eq!(plan.patch.len(), 5);
        assert!(plan.stub.len() >= 19);
    }
    #[test]
    fn serial40_failed_retirement_never_unlinks_or_updates_node() {
        let mut f = Fixture::new(&[FRESH, FRESH, FRESH, FRESH]);
        let ring = f.ring();
        let before = f.nodes.clone();
        let head = *f.head;
        let mut attempted = Vec::new();
        let got = unsafe {
            ring.handout_guarded(
                3,
                |_| false,
                |_| true,
                |at| {
                    attempted.push(at);
                    assert_eq!(get(at + 0x48), 0x1234);
                    false
                },
            )
        };
        assert_eq!(got, 0);
        assert!(!attempted.is_empty());
        assert_eq!(f.nodes, before);
        assert_eq!(*f.head, head);
        assert!(unsafe { ring.validate() });
    }
    #[test]
    fn serial40_successful_retirement_precedes_unlink() {
        let mut f = Fixture::new(&[FRESH, IN_USE, FRESH, FRESH]);
        let ring = f.ring();
        let got = unsafe {
            ring.handout_guarded(
                7,
                |_| false,
                |_| true,
                |at| {
                    assert_eq!(at, ring.table);
                    assert_eq!(get(at), ring.head);
                    assert_eq!(get(at + 0x40), 0xEEEE);
                    assert_eq!(get(at + 0x48), 0x1234);
                    assert_eq!(get(at + 0x20), 0xFFFFFFFF_00000007);
                    true
                },
            )
        };
        assert_eq!(got, ring.table);
        assert_eq!(f.nodes[0][8], 7);
        assert_eq!(f.nodes[0][9], 0x1234);
        assert!(unsafe { ring.validate() });
    }

    #[test]
    fn pressure44_reclaims_slot_from_reserve_without_unlink() {
        use super::super::ring_provenance::PoolHead;
        use std::cell::Cell;
        let mut f = Fixture::new(&[9, FRESH]);
        let ring = f.ring();
        let before = f.nodes.clone();
        let head = *f.head;
        let empty = Cell::new(true);
        assert!(unsafe {
            ring.replenish_pool(
                || {
                    if empty.get() {
                        PoolHead::Empty
                    } else {
                        PoolHead::Available
                    }
                },
                |token| token == 9,
                |at| {
                    assert_eq!(at, ring.table);
                    empty.set(false);
                    true
                },
            )
        });
        assert_eq!(f.nodes, before);
        assert_eq!(*f.head, head);
        assert_eq!(unsafe { ring.handout(1, |_| true) }, 0);
    }

    #[test]
    fn pressure44_skips_busy_unknown_and_failed_completion() {
        use super::super::ring_provenance::PoolHead;
        let mut f = Fixture::new(&[IN_USE, 17, 19, FRESH]);
        let ring = f.ring();
        let before = f.nodes.clone();
        let mut polled = Vec::new();
        let mut attempted = Vec::new();
        assert!(!unsafe {
            ring.replenish_pool(
                || PoolHead::Empty,
                |token| {
                    polled.push(token);
                    token == 19
                },
                |at| {
                    attempted.push(at);
                    false
                },
            )
        });
        assert_eq!(polled, [17, 19]);
        assert_eq!(
            attempted,
            [ring.table + 2 * STRIDE, ring.table + 3 * STRIDE]
        );
        assert_eq!(f.nodes, before);
        assert!(!unsafe {
            ring.replenish_pool(
                || PoolHead::Unknown,
                |_| panic!("pool not empty"),
                |_| panic!("pool not empty"),
            )
        });
    }
}
