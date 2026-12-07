//! The original close-ring drain and submit-thread enqueue/consumer.
//! A producer credit is not a GPU completion.
use super::{
    Mode, Site, StaticTlsInfo, ring_outer::fingerprint, shadow::{self, Shadow},
    tracker_close::{read, writable}, tracker_dispatch::wait_fingerprint,
    tramp::{Jump, ShadowSite},
};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::{Relaxed, SeqCst}};
mod consumer;

const CLOSE: usize = 0x75e0e98;
const CLOSE_SIZE: usize = 0x6050;
const CLOSE_TABLE: usize = 0x68929d0;
static DYNAMIC_RINGS_CHECKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct CloseRing {
    pub(super) at: usize,
    pub(super) kind: u8,
    queue: usize,
    fence: usize,
}

fn close_ring_identity(base: usize, kind: u8, dynamic: bool,
    mut word: impl FnMut(usize) -> Option<usize>,
    mut byte: impl FnMut(usize) -> Option<u8>) -> Option<CloseRing> {
    if kind > 4 || (kind != 0 && !dynamic) { return None; }
    let at = word(base.checked_add(CLOSE_TABLE + usize::from(kind)*8)?)?;
    let primary = base.checked_add(CLOSE)?;
    if at == 0 || at & 7 != 0 || at.checked_add(CLOSE_SIZE).is_none()
        || (kind == 0) != (at == primary) || byte(at+8)? != kind { return None; }
    let queue = word(at)?;
    let fence = word(at+0x10)?;
    if queue == 0 || fence == 0 { return None; }
    Some(CloseRing { at, kind, queue, fence })
}

pub(super) fn live_close_ring(base: usize, kind: u8) -> Option<CloseRing> {
    let ring = close_ring_identity(base, kind, DYNAMIC_RINGS_CHECKED.load(Relaxed),
        read::<usize>, read::<u8>)?;
    writable(ring.at, CLOSE_SIZE).then_some(ring)
}

// The title publishes four allocated rings only after initialization,
// drains/waits each ring before shutdown, and retains the exact queue
// and fence throughout that lifetime. Other classes are not inferred.
pub(super) fn check_close_rings(base: usize, size: usize) -> bool {
    let ok = [(0x24788e7,0xd1,0x8272afad8ac5acd9),
        (0x2472560,0x2e,0x8f7f71f92fb6e7b2),
        (0x5a86180,0xc4,0xaf755c90614166ce),
        (0x5eb2a00,0x1d3,0x7f5db0121c00e55f),
        (0x248b570,0x8d6,0xd6f0abefeb8bed61)]
        .into_iter().all(|(r,n,h)|matches(base,size,r,n,h));
    DYNAMIC_RINGS_CHECKED.store(ok,Relaxed);
    ok
}
const SUBMIT: usize = 0x75df298;
const FREE: usize = SUBMIT + 8;
const LOCK: usize = SUBMIT + 0x1b10;
const TAIL: usize = SUBMIT + 0x1b28;
const HEAD: usize = SUBMIT + 0x1b2c;
const COUNT: usize = SUBMIT + 0x1b30;
const READY: usize = SUBMIT + 0x1b38;
const CREDIT: u64 = 1 << 32;
const MASK: u64 = (1 << 56) - 1;
const SLOTS: u32 = 96;
static BASE: AtomicUsize = AtomicUsize::new(0);
static FULL: AtomicU64 = AtomicU64::new(0);
static PRESSURE_DRAIN_CHECKED: AtomicBool = AtomicBool::new(false);
static PRESSURE_SIGNAL_GENERATION: AtomicUsize = AtomicUsize::new(0);
static PRESSURE_SIGNAL_TLS: AtomicUsize = AtomicUsize::new(usize::MAX);
static PRESSURE_RELEASE_EXPORT: AtomicUsize = AtomicUsize::new(0);
static PRESSURE_WAIT_EXPORT: AtomicUsize = AtomicUsize::new(0);
const WAKE_POOL: usize = 0x71c0f10;
const WAKE_POOL_POINTER: usize = 0x71c1390;
const WAKE_POOL_SLOTS: usize = 127;
const RELEASE_IAT: usize = 0x6793b08;
const WAIT_IAT: usize = 0x6793b20;
static DRAIN: Shadow = Shadow::new("TRACK_DRAIN", ShadowSite {
    site: Site { name: "TRACK_DRAIN", rva: 0x50bb280,
        expected: &[0x41,0x57,0x41,0x56,0x56,0x57,0x55,0x53,0x48,0x83,0xec,0x58] },
    insns: &[&[0x41,0x57], &[0x41,0x56], &[0x56]], jump: Jump::Near5,
});
static ENQUEUE: Shadow = Shadow::new("TRACK_SUBMIT_ENQUEUE", ShadowSite {
    site: Site { name: "TRACK_SUBMIT_ENQUEUE", rva: 0x1f6330,
        expected: &[0x41,0x57,0x41,0x56,0x41,0x55,0x41,0x54,0x56,0x57,0x55,0x53] },
    insns: &[&[0x41,0x57], &[0x41,0x56], &[0x41,0x55]], jump: Jump::Near5,
});

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Submission {
    queue: usize,
    kind: u8,
    _pad: [u8; 7],
    packets: usize,
    capacity: u32,
    first: u32,
    count: u32,
    _pad2: u32,
    credits: usize,
    fence: usize,
    fence_argument: usize,
    serial: u64,
}
const _: () = assert!(std::mem::size_of::<Submission>() == 0x48);
const _: () = assert!(std::mem::offset_of!(Submission, serial) == 0x40);

type SubmitFn = extern "win64" fn(usize,u32,usize,u32,u32,u32,usize,usize,usize,u64);
impl Submission {
    fn new(queue: usize, kind: u32, packets: usize, capacity: u32, first: u32,
           count: u32, credits: usize, fence: usize, fence_argument: usize, serial: u64) -> Self {
        Self { queue, kind: kind as u8, _pad:[0;7], packets, capacity, first,
            count, _pad2:0, credits, fence, fence_argument, serial }
    }
    fn call(self, f: SubmitFn) {
        f(self.queue,self.kind as u32,self.packets,self.capacity,self.first,self.count,
          self.credits,self.fence,self.fence_argument,self.serial)
    }
    fn supported(&self, ring: CloseRing) -> bool {
        // Only the exact close-ring producer contract. Other producers
        // (including termination records) keep the original ABI and path.
        self.queue == ring.queue && self.kind == ring.kind && self.packets == ring.at + 0x38 &&
            self.capacity == 256 && self.first < 256 &&
            self.count > 0 && self.count < 256 &&
            self.credits == ring.at + 0x5040 &&
            ((self.fence == 0 && self.fence_argument == 0 && self.serial == 0) ||
             (self.fence == ring.fence && self.fence_argument == ring.at + 0x28 && self.serial <= MASK))
    }
}

trait Memory {
    fn byte(&self, at: usize) -> u8;
    fn dword(&self, at: usize) -> u32;
    fn word(&self, at: usize) -> u64;
    fn put_byte(&mut self, at: usize, value: u8);
    fn put_dword(&mut self, at: usize, value: u32);
    fn put_word(&mut self, at: usize, value: u64);
}
// The original cache entry names the actual list and its owner
// provides the return callback. Producer and consumer must agree
// on this exact identity before either transfers ownership.
trait PacketOwnership: Memory {
    fn entry_list(&self, entry: usize) -> Option<usize>;
    fn cache_return(&self, owner: usize) -> Option<usize>;
}
trait Drain: Memory {
    fn submit(&mut self, args: Submission);
    fn callback(&mut self, func: usize, arg: usize);
}
fn occupancy(first: u32, next: u32) -> u32 {
    next.wrapping_sub(first).wrapping_add(if next < first { 256 } else { 0 })
}
fn drain(host: &mut impl Drain, ring: usize, output: usize) {
    let first = host.dword(ring + 0x5038);
    let next = host.dword(ring + 0x503c);
    let kind = host.byte(ring + 8);
    let count = occupancy(first, next);
    let serial = if count == 0 {
        host.word(ring + 0x20)
    } else {
        let pending = host.byte(ring + 0x5048) == 1;
        let (fence, arg, serial) = if pending {
            host.put_byte(ring + 0x5048, 0);
            (host.word(ring + 0x10) as usize, ring + 0x28, host.word(ring + 0x30))
        } else { (0, 0, 0) };
        let submit = Submission::new(host.word(ring) as usize,kind as u32,
            ring+0x38,256,first,count,ring+0x5040,fence,arg,serial);
        // This transfers the exact packet range; the submit thread, not
        // this producer, returns its slot credits after processing it.
        host.submit(submit);
        let serial = if pending {
            host.put_word(ring + 0x20, serial);
            host.put_word(ring + 0x30, serial.wrapping_add(1) & MASK);
            serial
        } else { host.word(ring + 0x20) };
        host.put_dword(ring + 0x5038, next);
        serial
    };
    host.put_word(output, (serial & MASK) | ((kind as u64) << 56));
    // Capture count after submission; the original invokes the current
    // callback/argument for each index and clears count only at the end.
    let callbacks = host.dword(ring + 0x504c);
    for i in 0..callbacks as usize {
        host.callback(host.word(ring + 0x5050+i*8) as usize,
                      host.word(ring + 0x5850+i*8) as usize);
    }
    if callbacks != 0 { host.put_dword(ring + 0x504c, 0); }
}

trait Queue: Memory {
    fn claim(&mut self);
    fn lock(&mut self);
    fn unlock(&mut self);
    fn write_slot(&mut self, index: u32, submission: Submission);
    fn signal(&mut self);
}
fn enqueue(host: &mut impl Queue, base: usize, args: Submission) -> bool {
    host.claim();
    host.lock();
    let count = host.dword(base + COUNT);
    if count >= SLOTS {
        // A successful credit acquisition should preclude this. Preserve
        // the original full-ring refusal (no overwrite, no ready signal).
        // It remains a native contract violation, not a successful send.
        host.unlock();
        return false;
    }
    let tail = host.dword(base + TAIL).wrapping_add(1);
    let tail = if tail == SLOTS { 0 } else { tail };
    if tail >= SLOTS { host.unlock(); return false; }
    host.put_dword(base + TAIL, tail);
    host.write_slot(tail,args);
    host.put_dword(base + COUNT,count+1);
    host.unlock();
    host.signal();
    true
}

// The native submit mutex is the counter at +8, not the recursive
// scheduler/ring mutex. Claim only its uncontended zero state. The
// original unlock services any waiter that arrives after this CAS.
trait PressureQueue: consumer::PendingFifo {
    fn try_lock(&mut self) -> bool;
    fn unlock(&mut self);
    fn free(&self) -> u64;
    fn ready(&self) -> u64;
    fn consumer_live(&self) -> bool;
    fn try_take_free(&mut self, observed: u64) -> bool;
    fn write_slot(&mut self, index: u32, submission: Submission);
    fn signal_ready(&mut self);
}

// The caller already owns the close-ring writer. Only an actual
// previously published graphics packet range with no deferred callback
// may leave before the recursive resolver. No close, flush helper,
// packet credit acquisition or native queue callback is executed here.
struct PressureCandidate {
    args: Submission,
    next: u32,
    packets: consumer::PressurePackets,
}

fn capture_pressure(host: &impl PressureQueue, base: usize, ring: CloseRing) -> Option<PressureCandidate> {
    let first = host.dword(ring.at + 0x5038);
    let next = host.dword(ring.at + 0x503c);
    let serial = host.word(ring.at + 0x30);
    if ring.kind != 0 || ring.at != base + CLOSE || first >= 256 || next >= 256
        || first == next || serial > MASK || host.byte(ring.at + 0x5048) != 1
        || host.dword(ring.at + 0x504c) != 0 {
        return None;
    }
    let args = Submission::new(ring.queue, 0, ring.at + 0x38, 256, first,
        occupancy(first, next), ring.at + 0x5040, ring.fence, ring.at + 0x28, serial);
    if !args.supported(ring) || ring.queue == 0 || ring.fence == 0 {
        return None;
    }
    // Restrict the early handoff to ordinary closed command-list
    // packets. Special operations and failed-Close conversion keep
    // their exact original drain boundaries.
    let packets=consumer::pressure_packets(host,args)?;
    Some(PressureCandidate {args,next,packets})
}

#[cfg(test)]
fn pressure_drain(host: &mut impl PressureQueue, base: usize, ring: CloseRing) -> bool {
    let Some(candidate)=capture_pressure(host,base,ring) else {return false;};
    pressure_drain_candidate(host,base,ring,&candidate)
}

fn pressure_drain_candidate(host: &mut impl PressureQueue, base: usize, ring: CloseRing,
    candidate:&PressureCandidate) -> bool {
    if !host.try_lock() { return false; }
    let submitted = pressure_drain_locked(host, base, ring, candidate);
    host.unlock();
    // Match the native enqueue's ownership handoff. The record and
    // producer serial are committed before releasing the mutex, then
    // one actual READY credit is signalled with the mutex unlocked.
    // This may wake the sleeping single submit consumer.
    if submitted { host.signal_ready(); }
    submitted
}

fn next_submit_index(index: u32) -> Option<u32> {
    match index {
        u32::MAX => Some(0),
        n if n < SLOTS => Some((n + 1) % SLOTS),
        _ => None,
    }
}

fn fifo_next_tail(head: u32, tail: u32, count: u32) -> Option<u32> {
    let first = next_submit_index(head)?;
    let next = next_submit_index(tail)?;
    (count <= SLOTS && (first + count) % SLOTS == next
        && if count == 0 { head == tail } else { tail != u32::MAX }).then_some(next)
}

fn pressure_queue_tail(head: u32, tail: u32, count: u32) -> Option<u32> {
    if count==SLOTS {return None;}
    fifo_next_tail(head,tail,count)
}

fn pressure_drain_locked(host: &mut impl PressureQueue, base: usize,
    ring: CloseRing, candidate:&PressureCandidate) -> bool {
    let args=candidate.args;
    let next=candidate.next;
    let count = host.dword(base + COUNT);
    let head = host.dword(base + HEAD);
    let Some(tail) = pressure_queue_tail(head, host.dword(base + TAIL), count) else { return false; };
    let ready = host.ready();
    let free = host.free();
    // READY is a signed credit count, independent of the queue mutex.
    // One checked live consumer may be asleep (-1) or about to sleep
    // (0). A larger deficit is not evidence of this single consumer.
    if !host.consumer_live() || !pressure_ready_valid(ready, count)
        || (free as i64) < CREDIT as i64 || (free >> 32) > u64::from(SLOTS - count) {
        return false;
    }
    // Do not append work behind a queued termination record. The
    // consumer also withdraws its admission before popping termination
    // under this mutex. Check the actual FIFO, including wrapped slots.
    let first = next_submit_index(head).expect("validated head");
    if !consumer::pressure_pending_disjoint(host,base,args,candidate.packets.keys(),first,count) {return false;}
    // ACTIVE may have been withdrawn by the consumer between the
    // original writer's snapshot and its FIFO try-lock. Its
    // absence is not proof that the pre-lock candidate is unchanged.
    // Check the same range and exact occurrence bindings after the
    // collision scan, before taking any native credit. No receipt
    // lock is retained here, and no callback or wait is invoked.
    if host.close_ring(ring.kind)!=Some(ring)
        || host.dword(ring.at+0x5038)!=args.first
        || host.dword(ring.at+0x503c)!=next
        || host.word(ring.at+0x30)!=args.serial
        || host.byte(ring.at+0x5048)!=1
        || host.dword(ring.at+0x504c)!=0
        || !candidate.packets.current(host,args)
        || !host.consumer_live() {return false;}
    // A competing producer can take the observed free credit without
    // the mutex. The one-shot CAS is the admission boundary; on a loss
    // no packet/serial or queue metadata has changed.
    if !host.try_take_free(free) { return false; }
    host.put_dword(base + TAIL, tail);
    host.write_slot(tail, args);
    host.put_dword(base + COUNT, count + 1);
    // Match the original drain's producer-side serial transition.
    // Publish it before READY; the consumer cannot read this record
    // or return packet credits until the mutex is released.
    host.put_byte(ring.at + 0x5048, 0);
    host.put_word(ring.at + 0x20, args.serial);
    host.put_word(ring.at + 0x30, args.serial.wrapping_add(1) & MASK);
    host.put_dword(ring.at + 0x5038, next);
    true
}

fn pressure_ready_valid(ready: u64, count: u32) -> bool {
    let credits = (ready >> 32) as i32;
    // The final low-seven-bit value is the unassigned pool sentinel,
    // not a handle index. A genuinely parked native wait always owns
    // a reference to one of the 127 initialized semaphore handles.
    credits >= -1 && credits <= count as i32
        && (credits >= 0 || (ready & 0x7f) < WAKE_POOL_SLOTS as u64)
}

fn take_pressure_credit(word: &AtomicU64, observed: u64) -> bool {
    observed as i64 >= CREDIT as i64
        && word.compare_exchange(observed, observed - CREDIT, SeqCst, SeqCst).is_ok()
}

fn return_credit_transaction(word: &AtomicU64, count: u32,
    mut slow: impl FnMut(&mut u64) -> bool) {
    if count == 0 { return; }
    let mut old=word.load(SeqCst);
    loop {
        if old as i64 >= 0 {
            match word.compare_exchange(old,old.wrapping_add((count as u64)<<32),SeqCst,SeqCst) {
                Ok(_)=>return, Err(now)=>old=now,
            }
        } else if slow(&mut old) { return; }
    }
}

struct Live(usize);
impl Live {
    fn get<T: Copy>(&self, at: usize) -> T { unsafe { (at as *const T).read_unaligned() } }
    fn put<T>(&mut self, at: usize, v: T) { unsafe { (at as *mut T).write_unaligned(v) }; }
    fn semaphore(&self, rva: usize) -> &AtomicU64 {
        // Exact original aligned semaphore cell, never held across a call
        // to the original slow path which can access it concurrently.
        unsafe { &*((self.0+rva) as *const AtomicU64) }
    }
    fn slow(&self, helper: usize, sem: usize, observed: &mut u64) -> bool {
        let f: extern "win64" fn(usize,u32,*mut u64)->u8 = unsafe { std::mem::transmute(self.0+helper) };
        f(self.0+sem,1,observed) != 0
    }
    fn claim_credit(&self, sem_rva: usize) {
        let sem=self.semaphore(sem_rva);
        let spins=((sem.load(SeqCst) as u32>>7)&0x00ff_ffff) as usize;
        let mut old=sem.load(SeqCst);
        for _ in 0..spins {
            if old as i64 >= CREDIT as i64 {
                match sem.compare_exchange(old,old.wrapping_sub(CREDIT),SeqCst,SeqCst) {
                    Ok(_)=>return, Err(now)=>old=now,
                }
            } else { std::hint::spin_loop(); old=sem.load(SeqCst); }
        }
        old=sem.load(SeqCst);
        loop {
            if old as i64 >= CREDIT as i64 {
                match sem.compare_exchange(old,old.wrapping_sub(CREDIT),SeqCst,SeqCst) {
                    Ok(_)=>return, Err(now)=>old=now,
                }
            } else if self.slow(0x6180,sem_rva,&mut old) { return; }
        }
    }
    // The close range's credits and the submit queue's free/ready credits
    // share the native semaphore ABI, but never share the same ownership.
    fn return_credits(&self, address: usize, count: u32) {
        if count == 0 { return; }
        assert_eq!(address & 7, 0);
        let sem = unsafe { &*(address as *const AtomicU64) };
        let slow: extern "win64" fn(usize,u32,*mut u64)->u8 =
            unsafe { std::mem::transmute(self.0+0x62d0) };
        return_credit_transaction(sem,count,|old| slow(address,count,old) != 0);
    }
}
impl Memory for Live {
    fn byte(&self,at:usize)->u8 { self.get(at) }
    fn dword(&self,at:usize)->u32 { self.get(at) }
    fn word(&self,at:usize)->u64 { self.get(at) }
    fn put_byte(&mut self,at:usize,v:u8) { self.put(at,v) }
    fn put_dword(&mut self,at:usize,v:u32) { self.put(at,v) }
    fn put_word(&mut self,at:usize,v:u64) { self.put(at,v) }
}
impl PacketOwnership for Live {
    fn entry_list(&self, entry: usize) -> Option<usize> { read(entry) }
    fn cache_return(&self, owner: usize) -> Option<usize> {
        let table = read::<usize>(owner)?;
        if table == 0 { return None; }
        read(table)
    }
}
impl Drain for Live {
    fn submit(&mut self,args:Submission) { args.call(unsafe { std::mem::transmute(self.0+0x1f6330) }); }
    fn callback(&mut self,func:usize,arg:usize) {
        let f:extern "win64" fn(usize)=unsafe { std::mem::transmute(func) };
        f(arg);
    }
}
impl Queue for Live {
    fn claim(&mut self) {
        self.claim_credit(FREE);
    }
    fn lock(&mut self) {
        let f:extern "win64" fn(usize)=unsafe { std::mem::transmute(self.0+0x4e9b640) };
        f(self.0+LOCK);
    }
    fn unlock(&mut self) {
        let f:extern "win64" fn(usize)=unsafe { std::mem::transmute(self.0+0x4e9b630) };
        f(self.0+LOCK);
    }
    fn write_slot(&mut self,index:u32,args:Submission) {
        self.put(self.0+SUBMIT+0x10+index as usize*0x48,args);
    }
    fn signal(&mut self) {
        self.return_credits(self.0+READY,1);
    }
}

impl PressureQueue for Live {
    fn try_lock(&mut self) -> bool {
        let count = unsafe { &*((self.0 + LOCK + 8) as *const AtomicU32) };
        count.compare_exchange(0, 1, SeqCst, SeqCst).is_ok()
    }
    fn unlock(&mut self) { Queue::unlock(self); }
    fn free(&self) -> u64 { self.semaphore(FREE).load(SeqCst) }
    fn ready(&self) -> u64 { self.semaphore(READY).load(SeqCst) }
    fn consumer_live(&self) -> bool { consumer::pressure_live() }
    fn try_take_free(&mut self, observed: u64) -> bool {
        take_pressure_credit(self.semaphore(FREE), observed)
    }
    fn write_slot(&mut self, index: u32, submission: Submission) {
        Queue::write_slot(self, index, submission);
    }
    fn signal_ready(&mut self) {
        // Use the original ready semaphore protocol, including its
        // actual slow wake if the consumer parks after admission.
        // No producer-side credit is ever interpreted as completion.
        Queue::signal(self);
    }
}

/// Read an already-popped exact target using the same checked
/// uncontended FIFO acquisition and initialized native wake leaf as
/// optional pressure enqueue. No credit is acquired or returned and
/// neither the FIFO nor ACTIVE lock survives the observation.
pub(super) fn active_pressure_target(base:usize,class:super::ring_provenance::PoolClass)
    ->Option<super::ring_provenance::PressureTarget> {
    if !PRESSURE_DRAIN_CHECKED.load(Relaxed) || BASE.load(Relaxed)!=base
        || !DRAIN.stats.installed.load(Relaxed) || !ENQUEUE.stats.installed.load(Relaxed)
        || !consumer::CONSUMER.stats.installed.load(Relaxed)
        || !consumer::pressure_live() || !pressure_signal_initialized(base)
        || !writable(base+SUBMIT,0x1b40) {return None;}
    let mut host=Live(base);
    if !PressureQueue::try_lock(&mut host) {return None;}
    let target=consumer::active_target(base,class);
    PressureQueue::unlock(&mut host);
    target
}

pub(super) fn try_pressure_drain(base: usize, at: usize, pool_empty:bool,
    cache:Option<super::ring_provenance::CachePressureTarget>)
    -> (bool, Option<super::ring_provenance::PressureTarget>,Option<super::ring_provenance::CachePressureTarget>) {
    if !PRESSURE_DRAIN_CHECKED.load(Relaxed) || BASE.load(Relaxed) != base
        || !DRAIN.stats.installed.load(Relaxed) || !ENQUEUE.stats.installed.load(Relaxed)
        || !consumer::CONSUMER.stats.installed.load(Relaxed)
        || !consumer::pressure_live() || !pressure_signal_initialized(base)
        || !writable(base + SUBMIT, 0x1b40) {
        return (false,None,None);
    }
    let Some(ring) = live_close_ring(base, 0).filter(|r| r.at == at) else { return (false,None,None); };
    let mut host=Live(base);
    let Some(candidate)=capture_pressure(&host,base,ring) else {return (false,None,None);};
    let cache=cache.filter(|target|candidate.packets.names_owner(target.owner()));
    if !pool_empty && cache.is_none() {return (false,None,None);}
    // Both optional recovery targets refer to this same captured
    // candidate. Do not take another packet snapshot before admission.
    let target=if pool_empty {
        super::ring_handout::pressure_target(candidate.args.serial,candidate.packets.lists())
    } else { None };
    let drained=pressure_drain_candidate(&mut host,base,ring,&candidate);
    (drained,if drained {target} else {None},if drained {cache} else {None})
}

extern "win64" fn drain_entry(ring:usize,out:usize) {
    let base=BASE.load(Relaxed);
    DRAIN.stats.calls.fetch_add(1,Relaxed);
    let safe=ring.checked_add(8).and_then(read::<u8>)
        .and_then(|kind|live_close_ring(base,kind)).is_some_and(|owner|owner.at==ring)
        && writable(out,8) &&
        read::<u32>(ring+0x5038).is_some_and(|x|x<256) &&
        read::<u32>(ring+0x503c).is_some_and(|x|x<256) &&
        read::<u32>(ring+0x504c).is_some_and(|x|x<=256);
    if !safe {
        DRAIN.stats.skip();
        let f:extern "win64" fn(usize,usize)=unsafe { std::mem::transmute(DRAIN.original()) };
        f(ring,out); return;
    }
    drain(&mut Live(base),ring,out);
    DRAIN.stats.matches.fetch_add(1,Relaxed);
}
extern "win64" fn enqueue_entry(queue:usize,kind:u32,packets:usize,capacity:u32,first:u32,
                               count:u32,credits:usize,fence:usize,arg:usize,serial:u64) {
    let base=BASE.load(Relaxed);
    let args=Submission::new(queue,kind,packets,capacity,first,count,credits,fence,arg,serial);
    ENQUEUE.stats.calls.fetch_add(1,Relaxed);
    let direct=if queue==0 || capacity==1 {consumer::live_direct(base)} else {consumer::Direct::default()};
    if kind>255 || !args.consumer_supported(base,live_close_ring(base,args.kind),direct) || !writable(base+SUBMIT,0x1b40) {
        ENQUEUE.stats.skip();
        let f:SubmitFn=unsafe { std::mem::transmute(ENQUEUE.original()) };
        f(queue,kind,packets,capacity,first,count,credits,fence,arg,serial);
        return;
    }
    if enqueue(&mut Live(base),base,args) {
        ENQUEUE.stats.matches.fetch_add(1,Relaxed);
    } else {
        FULL.fetch_add(1,Relaxed);
        // The drain ABI has no failure return. Returning normally here
        // would let it advance the packet head and strand the exact owners.
        // A contradictory credit is not recoverable by fabricating another.
        eprintln!("VIctory: submit queue credit/count contradiction; refusing lost submission");
        std::process::abort();
    }
}
fn matches(base:usize,size:usize,rva:usize,n:usize,hash:u64)->bool {
    rva.checked_add(n).is_some_and(|e|e<=size) &&
        fingerprint(unsafe { std::slice::from_raw_parts((base+rva) as *const u8,n) })==hash
}
fn signal_fingerprint(base:usize,size:usize,t:StaticTlsInfo)->bool {
    if t.index_rva!=0x6e08b2c || size<0x62d0+0x113 { return false; }
    let Some(mut code)=read::<[u8;0x113]>(base+0x62d0) else { return false; };
    let orig=[0x65,0x4c,0x8b,0x0c,0x25,0x58,0,0,0];
    let load=&mut code[0xf..0x18];
    if t.index==0 {
        if load!=orig { return false; }
    } else {
        if load[0]!=0xe8 || load[5..]!=[0x0f,0x1f,0x40,0] { return false; }
        let rel=i32::from_le_bytes(load[1..5].try_into().unwrap());
        let Some(at)=(base+0x62d0+0xf+5).checked_add_signed(rel as isize) else { return false; };
        let Some(disp)=t.index.checked_mul(8) else { return false; };
        let mut thunk=[0u8;17]; thunk[..9].copy_from_slice(&orig);
        thunk[9..12].copy_from_slice(&[0x4d,0x8d,0x89]);
        thunk[12..16].copy_from_slice(&disp.to_le_bytes()); thunk[16]=0xc3;
        if read::<[u8;17]>(at)!=Some(thunk) { return false; }
        load.copy_from_slice(&orig);
    }
    fingerprint(&code)==0x552169c3dc23260b
}

// The checked slow semaphore signal compares its process initialization
// epoch against the current thread's TLS epoch before it can reach the
// static-initialization lock. Decode the actual RIP-relative operand
// from the fingerprinted body; do not guess an unrelated global.
fn signal_generation_address(base: usize, size: usize, instruction: [u8; 6]) -> Option<usize> {
    if instruction[..2] != [0x8b, 0x05] { return None; }
    let rip = base.checked_add(0x62d0 + 0x18 + 6)?;
    let at = rip.checked_add_signed(i32::from_le_bytes(instruction[2..].try_into().ok()?) as isize)?;
    (at % 4 == 0 && at >= base && at.checked_add(4)? <= base.checked_add(size)?).then_some(at)
}

fn signal_epoch_initialized(global: i32, local: i32) -> bool {
    // Admit only an initialized MSVC static guard epoch. The initial
    // epoch, zero, -1 (initialization in progress) and wrapped/unknown
    // positive generations are not evidence of initialized wake state.
    global > i32::MIN && global < -1 && global <= local
}

// Complete initialized wake graph, including the native mutex's
// contended unlock and the pooled waiter's slot ownership leaves.
// The release path itself ends at the OS ReleaseSemaphore import,
// not a title lock or the waiting thread's scheduler.
const PRESSURE_WAKE_GRAPH: &[(usize,usize,u64)] = &[
    (0x4e9b630,0xb,0x25c748940aad666f),
    (0x5c330,0x5e,0x1240f0c3784d5bd1),
    (0x4e9b640,0x13,0x3b56e310f3332e03),
    (0x5c390,0x65,0x250248e7c5d3b806),
    (0x4daa210,0xf,0x138e73129cb437c7),
    (0x4daa220,0x5,0xa13d9ced7e7a8d98),
    (0x7330,0xa,0xc39c99f52998791a),
    (0x55aa340,0x6b,0xa81e31f3b515e617),
    (0x55aa3b0,0x2e,0xc81a3dc2c0b1310b),
    (0x4e7f340,0x28,0x0009123ad24f93fa),
    (0x4e7f370,0x9a,0x2d3e622bed1e85b2),
    (0x569f0,0x29,0xc356eee1595cfdb7),
    (0x1f675f0,0x60,0x08c498f6112d4966),
];

unsafe extern "system" {
    fn GetModuleHandleA(name: *const u8) -> *mut std::ffi::c_void;
    fn GetProcAddress(module: *mut std::ffi::c_void, name: *const u8) -> Option<unsafe extern "system" fn() -> isize>;
}

// Resolve outside the scheduler locks, during installation. Comparing
// the mapped IAT is important: the timeline diagnostic can wrap both
// imports and add a different, unaudited host lock path.
fn kernel_export(name: &std::ffi::CStr, bound: usize) -> Option<usize> {
    if bound == 0 { return None; }
    for dll in [c"kernelbase.dll", c"kernel32.dll"] {
        let module = unsafe { GetModuleHandleA(dll.as_ptr().cast()) };
        if module.is_null() { continue; }
        let address = unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as usize);
        if address == Some(bound) { return address; }
    }
    None
}

fn wake_binding_matches(expected: usize, actual: Option<usize>) -> bool {
    expected != 0 && actual == Some(expected)
}

fn wake_pool_matches(base: usize, pointer: Option<usize>, handles: Option<[usize;WAKE_POOL_SLOTS]>) -> bool {
    base.checked_add(WAKE_POOL).is_some_and(|at| pointer == Some(at))
        && handles.is_some_and(|handles| handles.iter().all(|&h| h != 0 && h != usize::MAX))
}

fn pressure_signal_initialized(base: usize) -> bool {
    let at = PRESSURE_SIGNAL_GENERATION.load(Relaxed);
    let index = PRESSURE_SIGNAL_TLS.load(Relaxed);
    if at == 0 || index == usize::MAX { return false; }
    if !wake_binding_matches(PRESSURE_RELEASE_EXPORT.load(Relaxed), read::<usize>(base+RELEASE_IAT))
        || !wake_binding_matches(PRESSURE_WAIT_EXPORT.load(Relaxed), read::<usize>(base+WAIT_IAT)) {
        return false;
    }
    let array: usize;
    #[cfg(all(windows, target_arch = "x86_64"))]
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags)) };
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    let array = 0usize;
    if array == 0 { return false; }
    let Some(slot) = index.checked_mul(8).and_then(|n| array.checked_add(n)) else { return false; };
    let Some(block) = read::<usize>(slot).filter(|&p| p != 0) else { return false; };
    let Some(local) = block.checked_add(4).and_then(read::<i32>) else { return false; };
    if !read::<i32>(at).is_some_and(|global| signal_epoch_initialized(global, local)) {
        return false;
    }
    // The initialized static guard and pointer identify the permanent
    // native semaphore table. The actual handles are checked before
    // any mutex acquisition, so a new parked claim during the transfer
    // can choose any valid slot, not merely the previously sampled one.
    wake_pool_matches(base, read::<usize>(base+WAKE_POOL_POINTER),
        read::<[usize;WAKE_POOL_SLOTS]>(base+WAKE_POOL))
}

pub(super) fn install(base:usize,size:usize,tls:Option<StaticTlsInfo>) {
    if base==0 || base.checked_add(size).is_none() || size<CLOSE+CLOSE_SIZE { return; }
    BASE.store(base,Relaxed);
    check_close_rings(base,size);
    consumer::check_direct(base,size);
    // The consumer's exact packet ABI is a dependency of either entry.
    let checked=matches(base,size,0x1f6330,0x260,0x295a3bb796a3dfc7) &&
        matches(base,size,0x2481e90,0x7c3,0xb944d4ec235ddc4c);
    if Mode::of(DRAIN.name)==Mode::On {
        if checked && matches(base,size,0x50bb280,0x16a,0xcb888e3481fc2e39) &&
            matches(base,size,0x50bb3f0,0xa3,0x53150ceb46f31da0) {
            let _=shadow::install_replacement(base,size,&DRAIN,drain_entry as *const () as usize);
        } else { eprintln!("VIctory: TRACK_DRAIN helper mismatch; original retained"); }
    }
    if Mode::of(ENQUEUE.name)==Mode::On {
        if checked && [ (0x4e9b640,0x13,0x3b56e310f3332e03),
            (0x4e9b630,0xb,0x25c748940aad666f), (0x5c330,0x5e,0x1240f0c3784d5bd1),
            (0x5c390,0x10,0xcb1b7e6658d89dbe) ].into_iter().all(|(a,n,h)|matches(base,size,a,n,h)) &&
            tls.is_some_and(|t|wait_fingerprint(base,size,t)&&signal_fingerprint(base,size,t)) {
            let _=shadow::install_replacement(base,size,&ENQUEUE,enqueue_entry as *const () as usize);
        } else { eprintln!("VIctory: TRACK_SUBMIT_ENQUEUE helper mismatch; original retained"); }
    }
    consumer::install(base,size,tls,checked);
    // The startup body establishes the original single submit thread.
    // The complete native unlock/slow acquisition bodies and relocated
    // semaphore helpers are separately checked by the installed entries.
    let signal = tls.filter(|t| t.block_size >= 8 && signal_fingerprint(base,size,*t)
        && wait_fingerprint(base,size,*t))
        .and_then(|t| signal_generation_address(base,size,read::<[u8;6]>(base+0x62d0+0x18)?)
            .map(|at| (at, t.index)));
    if let Some((at,index)) = signal {
        PRESSURE_SIGNAL_GENERATION.store(at,Relaxed);
        PRESSURE_SIGNAL_TLS.store(index as usize,Relaxed);
    }
    let imports = (|| {
        if size < WAKE_POOL_POINTER+8 || size < WAIT_IAT+8 { return None; }
        Some((kernel_export(c"ReleaseSemaphore",read::<usize>(base+RELEASE_IAT)?)?,
              kernel_export(c"WaitForSingleObject",read::<usize>(base+WAIT_IAT)?)?))
    })();
    if let Some((release,wait)) = imports {
        PRESSURE_RELEASE_EXPORT.store(release,Relaxed);
        PRESSURE_WAIT_EXPORT.store(wait,Relaxed);
    }
    // Reuse the existing two pool-progress opt-ins at the call site.
    // B179's additional wake flag is no longer required: the audited
    // initialized wake graph and exact OS imports are the admission.
    PRESSURE_DRAIN_CHECKED.store(checked && signal.is_some() && imports.is_some()
        && matches(base,size,0x5caba60,0xa0,0xeab4ce55a70f2258)
        && PRESSURE_WAKE_GRAPH.iter().all(|&(a,n,h)|matches(base,size,a,n,h)),
        Relaxed);
}
#[cfg(feature="diagnostics")]
pub(super) fn summary()->Option<String> {
    let rows:Vec<_>=[&DRAIN,&ENQUEUE,&consumer::CONSUMER].into_iter().filter(|s|s.stats.installed.load(Relaxed))
        .map(|s|format!("{} replaced={} fallback={}",s.name,s.stats.matches.load(Relaxed),s.stats.skipped.load(Relaxed))).collect();
    (!rows.is_empty()).then(||format!("{} full_refusal={}",rows.join("; "),FULL.load(Relaxed)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    #[derive(Default)]
    struct Fake { bytes:BTreeMap<usize,u8>, trace:Vec<&'static str>, sends:Vec<Submission>,
        slots:Vec<(u32,Submission)>, callback:Vec<(usize,usize)>, locked:bool,
        pressure_free:AtomicU64, pressure_ready:AtomicU64, race_free:bool, consume_ready:bool,
        consumer_live:bool, wakes:usize }
    impl Memory for Fake {
        fn byte(&self,a:usize)->u8{*self.bytes.get(&a).unwrap_or(&0)}
        fn dword(&self,a:usize)->u32{u32::from_le_bytes(std::array::from_fn(|i|self.byte(a+i)))}
        fn word(&self,a:usize)->u64{u64::from_le_bytes(std::array::from_fn(|i|self.byte(a+i)))}
        fn put_byte(&mut self,a:usize,v:u8){self.bytes.insert(a,v);}
        fn put_dword(&mut self,a:usize,v:u32){for(i,b)in v.to_le_bytes().into_iter().enumerate(){self.put_byte(a+i,b);}}
        fn put_word(&mut self,a:usize,v:u64){for(i,b)in v.to_le_bytes().into_iter().enumerate(){self.put_byte(a+i,b);}}
    }
    impl Drain for Fake {
        fn submit(&mut self,a:Submission){self.trace.push("submit");self.sends.push(a);}
        fn callback(&mut self,f:usize,a:usize){self.trace.push("callback");self.callback.push((f,a));}
    }
    impl Queue for Fake {
        fn claim(&mut self){assert!(!self.locked);self.trace.push("claim");}
        fn lock(&mut self){assert!(!self.locked);self.locked=true;self.trace.push("lock");}
        fn unlock(&mut self){assert!(self.locked);self.locked=false;self.trace.push("unlock");}
        fn write_slot(&mut self,i:u32,s:Submission){assert!(self.locked);self.slots.push((i,s));self.trace.push("write");}
        fn signal(&mut self){assert!(!self.locked);self.trace.push("signal");}
    }
    impl PacketOwnership for Fake {
        fn entry_list(&self, entry: usize) -> Option<usize> {
            self.bytes.contains_key(&entry).then(|| self.word(entry) as usize)
        }
        fn cache_return(&self, owner: usize) -> Option<usize> {
            let table=self.word(owner) as usize;
            (table!=0).then(||self.word(table) as usize).filter(|&f|f!=0)
        }
    }
    impl consumer::PendingFifo for Fake {
        fn close_ring(&self,kind:u8)->Option<CloseRing>{
            close_ring_identity(0,kind,true,|a|Some(self.word(a) as usize),|a|Some(self.byte(a)))
        }
        fn direct(&self)->consumer::Direct {consumer::Direct::default()}
        fn slot(&self,index:u32)->Submission {
            assert!(self.locked);
            let at=SUBMIT+0x10+index as usize*0x48;
            Submission::new(self.word(at) as usize,self.dword(at+8),
                self.word(at+0x10) as usize,self.dword(at+0x18),self.dword(at+0x1c),
                self.dword(at+0x20),self.word(at+0x28) as usize,self.word(at+0x30) as usize,
                self.word(at+0x38) as usize,self.word(at+0x40))
        }
        fn active_disjoint(&self,_base:usize,_args:Submission,_keys:&consumer::ReturnKeys)->bool {
            true
        }
    }
    impl PressureQueue for Fake {
        fn try_lock(&mut self)->bool {
            if self.locked { return false; }
            Queue::lock(self); true
        }
        fn unlock(&mut self){
            Queue::unlock(self);
            if self.consume_ready && !self.slots.is_empty() {
                let old=self.pressure_ready.load(SeqCst);
                let next=if old as i64 >= CREDIT as i64 { old-CREDIT } else {
                    // The original slow claim installs a real pool index
                    // before decrementing a zero-credit word.
                    (old & 0x7fffff80) | 0xffff_ffff_0000_0012
                };
                self.pressure_ready.store(next,SeqCst);
            }
        }
        fn free(&self)->u64{self.pressure_free.load(SeqCst)}
        fn ready(&self)->u64{self.pressure_ready.load(SeqCst)}
        fn consumer_live(&self)->bool{self.consumer_live}
        fn try_take_free(&mut self,observed:u64)->bool {
            assert!(self.locked);
            if self.race_free { self.pressure_free.fetch_sub(CREDIT,SeqCst); }
            if !take_pressure_credit(&self.pressure_free,observed) { return false; }
            self.trace.push("pressure_claim");
            true
        }
        fn write_slot(&mut self,i:u32,s:Submission){Queue::write_slot(self,i,s);}
        fn signal_ready(&mut self){
            assert!(!self.locked);
            let word=&self.pressure_ready;
            let wakes=&mut self.wakes;
            return_credit_transaction(word,1,|old| {
                // CPU stand-in for the native slow signal: debit
                // exactly one real parked claim and wake it once.
                assert_eq!((*old >> 32) as i32,-1);
                // At zero deficit the native release clears the handle
                // index to the unassigned sentinel, preserving spin bits.
                let next=(*old & 0x7fffff80) | 0x7f;
                match word.compare_exchange(*old,next,SeqCst,SeqCst) {
                    Ok(_)=>{*wakes+=1;true}
                    Err(now)=>{*old=now;false}
                }
            });
            self.trace.push("pressure_signal");
        }
    }
    fn pressure_fixture()->(Fake,CloseRing) {
        let mut f=Fake{consumer_live:true,..Fake::default()};
        let ring=CloseRing{at:CLOSE,kind:0,queue:9,fence:15};
        f.put_word(CLOSE+0x30,MASK);
        f.put_byte(CLOSE+0x5048,1);
        f.put_dword(CLOSE+0x5038,254);
        f.put_dword(CLOSE+0x503c,1);
        f.put_dword(HEAD,94);f.put_dword(TAIL,95);f.put_dword(COUNT,1);
        f.put_word(CLOSE_TABLE,CLOSE as u64);
        f.put_word(CLOSE,9);
        f.put_word(CLOSE+0x10,15);
        let queued=SUBMIT+0x10+95*0x48;
        f.put_word(queued,9);
        f.put_word(queued+0x10,(CLOSE+0x38) as u64);
        f.put_dword(queued+0x18,256);
        f.put_dword(queued+0x1c,253);
        f.put_dword(queued+0x20,1);
        f.put_word(queued+0x28,(CLOSE+0x5040) as u64);
        f.put_word(queued+0x30,15);
        f.put_word(queued+0x38,(CLOSE+0x28) as u64);
        f.put_word(queued+0x40,MASK-1);
        let prior=CLOSE+0x38+253*0x50;
        f.put_word(prior+8,0x100300);
        f.put_word(prior+0x10,0x200300);
        f.put_word(prior+0x18,0x300000); // same cache owner, distinct return
        f.put_word(prior+0x20,MASK-1);
        f.put_word(0x200300,0x100300);
        f.pressure_free.store(95*CREDIT+0x17f,SeqCst);
        f.pressure_ready.store(CREDIT+0x27f,SeqCst);
        for (i,slot) in [254,255,0].into_iter().enumerate() {
            let at=CLOSE+0x38+slot*0x50;
            let list=0x100000+i*0x100;
            let entry=0x200000+i*0x100;
            let owner=0x300000;
            f.put_word(at+8,list as u64);f.put_word(at+0x10,entry as u64);
            f.put_word(at+0x18,owner as u64);f.put_word(at+0x20,MASK);
            f.put_word(entry,list as u64);
            f.put_word(owner,0x400000);f.put_word(0x400000,0x500000);
        }
        (f,ring)
    }
    #[test]
    fn b178_pressure_drain_transfers_wrapped_range_once_with_consumer_race() {
        let (mut f,ring)=pressure_fixture();
        f.consume_ready=true;
        let mut expected=f.bytes.clone();
        assert!(pressure_drain(&mut f,0,ring));
        assert_eq!(f.trace,["lock","pressure_claim","write","unlock","pressure_signal"]);
        assert_eq!(f.slots,[(0,Submission::new(9,0,CLOSE+0x38,256,254,3,CLOSE+0x5040,15,CLOSE+0x28,MASK))]);
        assert_eq!(f.free(),94*CREDIT+0x17f);
        assert_eq!(f.ready(),CREDIT+0x27f);
        assert_eq!(f.dword(COUNT),2);assert_eq!(f.dword(TAIL),0);
        assert_eq!(f.dword(CLOSE+0x5038),1);assert_eq!(f.dword(CLOSE+0x503c),1);
        assert_eq!(f.word(CLOSE+0x20),MASK);assert_eq!(f.word(CLOSE+0x30),0);
        assert_eq!(f.byte(CLOSE+0x5048),0);
        for (addr,len) in [(COUNT,4),(TAIL,4),(CLOSE+0x5038,4),(CLOSE+0x20,8),(CLOSE+0x30,8),(CLOSE+0x5048,1)] {
            for i in addr..addr+len { expected.remove(&i); }
        }
        let mut actual=f.bytes.clone();
        actual.retain(|k,_|expected.contains_key(k));
        assert_eq!(actual,expected);
        assert!(!pressure_drain(&mut f,0,ring));
        assert_eq!(f.slots.len(),1);
    }
    #[test]
    fn b185_cache_only_handoff_names_exact_wrapped_packet_owner_and_entry() {
        let (mut f,ring)=pressure_fixture();
        let packet=CLOSE+0x38; // wrapped final packet
        let owner=0xabc0;
        let entry=0xdef0;
        let list=0x1230;
        f.put_word(packet+0x18,owner as u64);
        f.put_word(packet+0x10,entry as u64);
        f.put_word(packet+8,list as u64);
        f.put_word(entry,list as u64);
        f.put_word(owner,0x400000);
        let candidate=capture_pressure(&f,0,ring).unwrap();
        assert!(!candidate.packets.names_owner(owner+8));
        assert!(candidate.packets.names_owner(owner));
        f.put_word(entry,(list+8) as u64);
        assert!(capture_pressure(&f,0,ring).is_none());
        f.put_word(entry,list as u64);
        f.put_dword(CLOSE+0x503c,0);
        assert!(!capture_pressure(&f,0,ring).unwrap().packets.names_owner(owner));
        f.put_dword(CLOSE+0x503c,1);
        f.put_word(CLOSE+0x30,MASK-1);
        assert!(capture_pressure(&f,0,ring).is_none());
        f.put_word(CLOSE+0x30,MASK);
        f.put_byte(packet+1,1);
        assert!(capture_pressure(&f,0,ring).is_none());
        f.put_byte(packet+1,0);
        assert!(capture_pressure(&f,0,ring).unwrap().packets.names_owner(owner));
        // Matching cache identity is not sufficient for the handoff:
        // an unrelated unsafe packet or missing FIFO credit still refuses.
        f.put_byte(CLOSE+0x38+254*0x50+1,1);
        assert!(!pressure_drain(&mut f,0,ring));
        assert!(f.slots.is_empty());
        f.put_byte(CLOSE+0x38+254*0x50+1,0);
        assert!(pressure_drain(&mut f,0,ring));
        assert_eq!(f.slots.len(),1);
        assert_eq!(f.slots[0].1.first,254);
        assert_eq!(f.slots[0].1.count,3);
        assert!(capture_pressure(&f,0,ring).is_none());
    }

    #[test]
    fn b200_pressure_recheck_refuses_stale_occurrences_before_free_credit() {
        // Model the interval after the producer captured its candidate
        // and an active callback retired before the FIFO collision scan.
        // No remaining active keys conflict, but the old snapshot is
        // not permission to publish a different or rebound occurrence.
        for hazard in 0..13 {
            let (mut f,ring)=pressure_fixture();
            let candidate=capture_pressure(&f,0,ring).unwrap();
            let first=CLOSE+0x38+254*0x50;
            let wrapped=CLOSE+0x38;
            match hazard {
                0=>f.put_word(0x200000,0xdead000), // same packet, rebound entry
                1=>f.put_word(0x400000,0x500008), // callback changed
                2=>{
                    f.put_word(first+8,0x100800);
                    f.put_word(first+0x10,0x200800);
                    f.put_word(0x200800,0x100800); // valid replacement, still refuse
                }
                3=>{
                    // Same sorted key sets, different ordered occurrences.
                    f.put_word(first+8,0x100200); f.put_word(first+0x10,0x200200);
                    f.put_word(wrapped+8,0x100000); f.put_word(wrapped+0x10,0x200000);
                }
                4=>{
                    f.put_word(first+0x18,0x300800); f.put_word(0x300800,0x400000);
                }
                5=>f.put_word(first+0x20,MASK-1),
                6=>f.put_byte(first+1,1),
                7=>f.put_dword(CLOSE+0x5038,255),
                8=>f.put_dword(CLOSE+0x503c,0),
                9=>f.put_word(CLOSE+0x30,MASK-1),
                10=>f.put_byte(CLOSE+0x5048,0),
                11=>f.put_dword(CLOSE+0x504c,1),
                _=>f.put_word(CLOSE+0x10,16),
            }
            let before=f.bytes.clone();
            let (free,ready)=(f.free(),f.ready());
            assert!(!pressure_drain_candidate(&mut f,0,ring,&candidate),"hazard {hazard}");
            assert_eq!(f.bytes,before);
            assert_eq!((f.free(),f.ready()),(free,ready));
            assert_eq!(f.trace,["lock","unlock"]);
            assert!(f.slots.is_empty() && !f.locked);
        }
        let (mut f,ring)=pressure_fixture();
        let candidate=capture_pressure(&f,0,ring).unwrap();
        // Consumer's own serial receipt is not writer state: it can
        // legitimately advance after capture without invalidating it.
        f.put_word(CLOSE+0x28,MASK-1);
        assert!(pressure_drain_candidate(&mut f,0,ring,&candidate));
        assert_eq!(f.trace,["lock","pressure_claim","write","unlock","pressure_signal"]);
        assert_eq!(f.word(CLOSE+0x28),MASK-1);
    }
    #[test]
    fn b178_pressure_drain_refuses_held_credit_callback_and_packet_hazards() {
        for hazard in 0..23 {
            let (mut f,ring)=pressure_fixture();
            match hazard {
                0=>f.locked=true,
                1=>f.pressure_ready.store(2*CREDIT,SeqCst),
                2=>f.pressure_ready.store(u64::MAX-CREDIT,SeqCst),
                3=>f.pressure_free.store(0,SeqCst),
                4=>f.put_dword(COUNT,SLOTS),
                5=>f.race_free=true,
                6=>f.put_dword(CLOSE+0x504c,1),
                7=>f.put_byte(CLOSE+0x38,1),
                8=>f.put_byte(CLOSE+0x38+1,1),
                9=>f.put_word(CLOSE+0x38+0x20,0),
                10=>f.consumer_live=false,
                11=>f.put_dword(HEAD,93),
                12=>f.put_word(SUBMIT+0x10+95*0x48,0),
                13=>f.pressure_ready.store(0xffff_ffff_0000_007f,SeqCst),
                14=>f.put_word(0x200200,0x100000), // rebound entry
                15=>{
                    let p=CLOSE+0x38;
                    f.put_word(p+8,0x100000);
                    f.put_word(p+0x10,0x200000); // duplicate live return
                },
                16=>f.put_word(0x400000,0), // missing actual callback
                17=>f.put_word(0x300000,0), // missing owner table
                18=>f.put_dword(SUBMIT+0x10+95*0x48+0x1c,0), // overlaps wrapped candidate
                19=>f.put_word(CLOSE+0x38+253*0x50+8,0x100000), // same list, other entry
                20=>f.put_word(CLOSE+0x38+253*0x50+0x10,0x200200), // same entry, other list
                21=>f.put_word(SUBMIT+0x10+95*0x48+0x10,0xdead000), // unknown producer
                _=>f.put_byte(CLOSE+0x38+253*0x50,4), // unsupported pending packet
            }
            let before=f.bytes.clone();
            let ready=f.ready();let free=f.free();
            assert!(!pressure_drain(&mut f,0,ring),"hazard {hazard}");
            assert_eq!(f.bytes,before);assert!(f.slots.is_empty());
            assert_eq!(f.ready(),ready);
            assert_eq!(f.free(),if hazard==5 {free-CREDIT} else {free});
            assert_eq!(f.locked,hazard==0);
        }
    }
    #[test]
    fn b179_idle_or_sleeping_submit_consumer_gets_one_real_credit_after_unlock() {
        for (initial,park_after_check,wakes,remaining) in [
            (0x27f,false,0,CREDIT+0x27f),
            (0x27f,true,1,0x27f),
            (0xffff_ffff_0000_0212,false,1,0x27f),
        ] {
            let (mut f,ring)=pressure_fixture();
            f.put_dword(HEAD,u32::MAX);f.put_dword(TAIL,u32::MAX);f.put_dword(COUNT,0);
            f.pressure_free.store(96*CREDIT+0x17f,SeqCst);
            f.pressure_ready.store(initial,SeqCst);f.consume_ready=park_after_check;
            assert!(pressure_drain(&mut f,0,ring));
            assert_eq!(f.trace,["lock","pressure_claim","write","unlock","pressure_signal"]);
            assert_eq!(f.slots.len(),1);assert_eq!(f.slots[0].0,0);
            assert_eq!(f.dword(HEAD),u32::MAX);assert_eq!(f.dword(TAIL),0);
            assert_eq!(f.dword(COUNT),1);assert_eq!(f.free(),95*CREDIT+0x17f);
            assert_eq!(f.ready(),remaining);assert_eq!(f.wakes,wakes);
            assert!(!pressure_drain(&mut f,0,ring));assert_eq!(f.slots.len(),1);
        }
    }
    #[test]
    fn b179_signal_preflight_requires_exact_operand_and_initialized_thread_epoch() {
        let base=0x100000;
        let rip=base+0x62d0+0x18+6;
        let at=base+0x8000;
        let mut instruction=[0x8b,0x05,0,0,0,0];
        instruction[2..].copy_from_slice(&((at-rip) as i32).to_le_bytes());
        assert_eq!(signal_generation_address(base,0x9000,instruction),Some(at));
        assert_eq!(signal_generation_address(base,0x8000,instruction),None);
        instruction[0]=0x89;
        assert_eq!(signal_generation_address(base,0x9000,instruction),None);
        assert!(signal_epoch_initialized(-100,-100));
        assert!(signal_epoch_initialized(-100,-99));
        assert!(!signal_epoch_initialized(-99,-100));
        assert!(!signal_epoch_initialized(i32::MIN,i32::MIN));
        assert!(!signal_epoch_initialized(0,1));
        assert!(!signal_epoch_initialized(-1,1));
        assert!(!signal_epoch_initialized(1,1));
    }
    #[test]
    fn b179_ready_signal_retries_if_other_producer_already_woke_consumer() {
        let word=AtomicU64::new(0xffff_ffff_0000_0212);
        let mut attempts=0;
        return_credit_transaction(&word,1,|old| {
            assert_eq!((*old >> 32) as i32,-1);
            attempts+=1;
            // Another real producer won the wake. The original slow
            // helper reports the new observed word and refuses replay.
            word.store(0x27f,SeqCst);
            *old=word.load(SeqCst);
            false
        });
        assert_eq!(attempts,1);
        assert_eq!(word.load(SeqCst),CREDIT+0x27f);
    }
    #[test]
    fn b180_wake_admission_rejects_rebound_import_uninitialized_pool_and_parked_sentinel() {
        let base=0x100000;
        let mut handles=[0x1000;WAKE_POOL_SLOTS];
        assert!(wake_binding_matches(0x1234,Some(0x1234)));
        assert!(!wake_binding_matches(0x1234,Some(0x1235)));
        assert!(!wake_binding_matches(0x1234,None));
        assert!(!wake_binding_matches(0,Some(0)));
        assert!(wake_pool_matches(base,Some(base+WAKE_POOL),Some(handles)));
        assert!(!wake_pool_matches(base,Some(base+WAKE_POOL+8),Some(handles)));
        assert!(!wake_pool_matches(base,Some(base+WAKE_POOL),None));
        handles[WAKE_POOL_SLOTS-1]=0;
        assert!(!wake_pool_matches(base,Some(base+WAKE_POOL),Some(handles)));
        handles[WAKE_POOL_SLOTS-1]=usize::MAX;
        assert!(!wake_pool_matches(base,Some(base+WAKE_POOL),Some(handles)));
        assert!(pressure_ready_valid(0xffff_ffff_0000_027e,0));
        assert!(!pressure_ready_valid(0xffff_ffff_0000_027f,0));
        assert!(pressure_ready_valid(0x27f,0));
        assert!(!pressure_ready_valid(CREDIT+0x27f,0));
        assert!(!pressure_ready_valid(0xffff_fffe_0000_0212,0));
    }
    #[test]
    fn b180_direct_kernel_release_preserves_wake_without_waiting_for_outer_owner() {
        // CPU-only host semaphore, not a title semaphore or native
        // title call. Resolve precisely the same host API identities
        // as the admission check, and keep the unrelated outer lock
        // held until the actual waiter receives its credit.
        unsafe extern "system" {
            fn CreateSemaphoreW(attributes: *const std::ffi::c_void,
                initial: i32, maximum: i32, name: *const u16) -> isize;
            fn CloseHandle(handle: isize) -> i32;
        }
        struct Semaphore(isize);
        impl Drop for Semaphore {
            fn drop(&mut self) { unsafe { CloseHandle(self.0); } }
        }
        let host=unsafe { GetModuleHandleA(c"kernel32.dll".as_ptr().cast()) };
        assert!(!host.is_null());
        let release=unsafe { GetProcAddress(host,c"ReleaseSemaphore".as_ptr().cast()) }.unwrap() as usize;
        let wait=unsafe { GetProcAddress(host,c"WaitForSingleObject".as_ptr().cast()) }.unwrap() as usize;
        assert_eq!(kernel_export(c"ReleaseSemaphore",release),Some(release));
        assert_eq!(kernel_export(c"WaitForSingleObject",wait),Some(wait));
        assert_eq!(kernel_export(c"ReleaseSemaphore",0),None);
        let release:unsafe extern "system" fn(isize,i32,*mut i32)->i32=unsafe { std::mem::transmute(release) };
        let wait:unsafe extern "system" fn(isize,u32)->u32=unsafe { std::mem::transmute(wait) };
        let sem=Semaphore(unsafe { CreateSemaphoreW(std::ptr::null(),0,1,std::ptr::null()) });
        assert_ne!(sem.0,0);
        let outer=std::sync::Mutex::new(());
        let guard=outer.lock().unwrap();
        // First release before the waiter starts: exactly one credit
        // is preserved, with no extra credit after it is consumed.
        assert_ne!(unsafe { release(sem.0,1,std::ptr::null_mut()) },0);
        assert_eq!(unsafe { wait(sem.0,0) },0);
        assert_eq!(unsafe { wait(sem.0,0) },258);
        std::thread::scope(|scope| {
            let (started,starting)=std::sync::mpsc::channel();
            let (awoke,awake)=std::sync::mpsc::channel();
            let handle=sem.0;
            let outer=&outer;
            scope.spawn(move || {
                started.send(()).unwrap();
                let result=unsafe { wait(handle,2000) };
                awoke.send(result).unwrap();
                let _guard=outer.lock().unwrap();
            });
            let result=(|| {
                starting.recv_timeout(std::time::Duration::from_secs(2)).ok()?;
                if unsafe { release(sem.0,1,std::ptr::null_mut()) } == 0 { return None; }
                awake.recv_timeout(std::time::Duration::from_secs(3)).ok()
            })();
            // Always relinquish the independent lock before joining,
            // including on a refused or timed-out real wake.
            drop(guard);
            assert_eq!(result,Some(0));
        });
        assert_eq!(unsafe { wait(sem.0,0) },258);
    }
    #[test]
    fn drain_wrapped_range_fence_and_callbacks() {
        let mut f=Fake::default(); let r=CLOSE;let out=0x800;
        f.put_word(r,9);f.put_byte(r+8,2);f.put_word(r+0x10,15);
        f.put_word(r+0x30,MASK);f.put_byte(r+0x5048,1);
        f.put_dword(r+0x5038,254);f.put_dword(r+0x503c,3);
        f.put_dword(r+0x504c,2);f.put_word(r+0x5050,21);f.put_word(r+0x5850,22);
        f.put_word(r+0x5058,31);f.put_word(r+0x5858,32);
        drain(&mut f,r,out);
        assert_eq!(f.trace,["submit","callback","callback"]);
        assert_eq!(f.callback,[(21,22),(31,32)]);
        assert_eq!(f.sends,[Submission::new(9,2,r+0x38,256,254,5,r+0x5040,15,r+0x28,MASK)]);
        assert_eq!(f.word(out),MASK|(2u64<<56));assert_eq!(f.word(r+0x30),0);
        assert_eq!(f.dword(r+0x5038),3);assert_eq!(f.dword(r+0x504c),0);
        assert_eq!(f.byte(r+0x5048),0);
    }
    #[test]
    fn empty_drain_keeps_pending_and_no_fabricated_submission() {
        let mut f=Fake::default();let r=CLOSE;let out=0x800;
        f.put_byte(r+8,3);f.put_word(r+0x20,4);f.put_word(r+0x30,5);
        f.put_byte(r+0x5048,1);f.put_dword(r+0x504c,1);
        f.put_word(r+0x5050,21);f.put_word(r+0x5850,22);
        drain(&mut f,r,out);
        assert!(f.sends.is_empty());assert_eq!(f.trace,["callback"]);
        assert_eq!(f.byte(r+0x5048),1);assert_eq!(f.word(r+0x30),5);
        assert_eq!(f.word(out),(3u64<<56)|4);
    }
    #[test]
    fn drain_without_fence_preserves_serial_and_transfers_only_range() {
        let mut f=Fake::default();let r=CLOSE;
        f.put_word(r,9);f.put_word(r+0x20,14);f.put_word(r+0x30,15);
        f.put_dword(r+0x5038,4);f.put_dword(r+0x503c,5);
        drain(&mut f,r,0x800);
        assert_eq!(f.sends,[Submission::new(9,0,r+0x38,256,4,1,r+0x5040,0,0,0)]);
        assert_eq!(f.word(0x800),14);assert_eq!(f.word(r+0x30),15);
    }
    #[test]
    fn producer_claims_then_publishes_under_lock_and_signals_after_unlock() {
        let mut f=Fake::default();f.put_dword(TAIL,95);f.put_dword(COUNT,95);
        let a=Submission::new(9,0,CLOSE+0x38,256,4,1,CLOSE+0x5040,0,0,0);
        assert!(a.supported(CloseRing {at:CLOSE,kind:0,queue:9,fence:15}));assert!(enqueue(&mut f,0,a));
        assert_eq!(f.slots,[(0,a)]);assert_eq!(f.dword(COUNT),96);
        assert_eq!(f.trace,["claim","lock","write","unlock","signal"]);
        f.trace.clear();assert!(!enqueue(&mut f,0,a));
        assert_eq!(f.trace,["claim","lock","unlock"]);assert_eq!(f.slots.len(),1);
    }
}
