//! Submit-thread ownership from the published record to native queue calls.
//! Queue-slot credit is returned after the record is copied. Packet credit
//! is returned after all packet callbacks. The emulated queue/fence owns
//! native execution and its actual completion, not either credit counter.
use super::*;

const FRAME_TOKEN: usize = 0x75e0e88;
const FRAME_DEVICE: usize = 0x8759d00;
const FRAME_QUEUE: usize = 0x8759ff8;
const FRAME_BASE: usize = 0xa94390c;
const FRAME_TABLE: usize = 0x75de4b0;
const PRESENT_PACKET: usize = 0x75e0dd8;
const PRESENT_CREDIT: usize = 0x75e0e78;
const PRESENT_RECEIPT: usize = 0x75e0ec0;
const FRAME_PACKET: usize = 0x75e0e28;
const PACKET_BYTES: usize = 0x50;
const MAX_LISTS: usize = 256;
static DIRECT_CHECKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
// Admission exists only while the checked replacement actually owns
// the single submit loop. A second owner is a permanent contradiction.
static PRESSURE_CONSUMER: AtomicU32 = AtomicU32::new(0);
pub(super) fn pressure_live() -> bool { PRESSURE_CONSUMER.load(SeqCst) == 1 }
fn stop_pressure() {
    let _ = PRESSURE_CONSUMER.compare_exchange(1, 0, SeqCst, SeqCst);
}
struct PressureConsumerScope(bool);
impl PressureConsumerScope {
    fn enter() -> Self {
        // The audited wake graph is only a capability. Do not change
        // the ordinary consumer lifecycle when either of the existing
        // allocator-progress opt-ins or a producer hook is absent.
        if !PRESSURE_DRAIN_CHECKED.load(Relaxed)
            || !DRAIN.stats.installed.load(Relaxed) || !ENQUEUE.stats.installed.load(Relaxed)
            || !super::super::ring_provenance::bounded_landing_progress_enabled() {
            return Self(false);
        }
        if PRESSURE_CONSUMER.compare_exchange(0, 1, SeqCst, SeqCst).is_err() {
            PRESSURE_CONSUMER.store(2, SeqCst);
            return Self(false);
        }
        Self(true)
    }
}
impl Drop for PressureConsumerScope {
    fn drop(&mut self) { if self.0 { stop_pressure(); } }
}
#[derive(Clone, Copy, Default)]
pub(super) struct Direct {
    checked: bool,
    queue: usize,
}
pub(super) fn check_direct(base: usize, size: usize) {
    // The actual direct producers use a specific queue global; the
    // present wrapper passes the primary close ring's fence and serial.
    // Check all three producer families before admitting their records.
    let ok = size >= FRAME_QUEUE+8 &&
        [(0xcd72b0,0x6c,0x985bb3c009b02f73),
         (0xcd7320,0x249,0x29b6007ccfbfc9f8),
         (0x24844d0,0x5e,0x86caac557aae5acb),
         (0x2472ff0,0x53,0xd29b03ef9e8d12fc)]
        .into_iter().all(|(r,n,h)|matches(base,size,r,n,h));
    DIRECT_CHECKED.store(ok,Relaxed);
}
pub(super) fn live_direct(base: usize) -> Direct {
    let checked=DIRECT_CHECKED.load(Relaxed);
    Direct { checked, queue: if checked {
        read::<usize>(base+FRAME_QUEUE).unwrap_or(0)
    } else { 0 } }
}
pub(super) static CONSUMER: Shadow = Shadow::new("TRACK_SUBMIT_CONSUMER", ShadowSite {
    site: Site { name: "TRACK_SUBMIT_CONSUMER", rva: 0x2481e90,
        expected: &[0x41,0x57,0x41,0x56,0x41,0x55,0x41,0x54,0x56,0x57,0x55,0x53] },
    insns: &[&[0x41,0x57], &[0x41,0x56], &[0x41,0x55]], jump: Jump::Near5,
});

impl Submission {
    pub(super) fn packet(self, ordinal: u32) -> Option<usize> {
        if ordinal >= self.count || self.first >= self.capacity || self.count > self.capacity {
            return None;
        }
        let slot = (u64::from(self.first) + u64::from(ordinal)) % u64::from(self.capacity);
        self.packets.checked_add((slot as usize).checked_mul(PACKET_BYTES)?)
    }
    pub(super) fn consumer_supported(self, base: usize, ring: Option<CloseRing>, direct: Direct) -> bool {
        // The close-ring and the two directly submitted, single-packet
        // producers use separate ownership protocols. Do not infer an
        // arbitrary address's lifetime from a readable memory region.
        if self.queue == 0 {
            return direct.checked && self.kind == 0xff && self.packets == 0 && self.capacity == 0
                && self.first == 0 && self.count == 1 && self.credits == 0
                && self.fence == 0 && self.fence_argument == 0 && self.serial == u64::MAX;
        }
        if ring.is_some_and(|r|self.supported(r)) { return true; }
        if !direct.checked || self.queue != direct.queue || self.capacity != 1
            || self.first != 0 || self.count != 1 || self.kind != 0 {
            return false;
        }
        (self.packets == base+PRESENT_PACKET && self.credits == base+PRESENT_CREDIT
            && self.fence_argument == base+PRESENT_RECEIPT && self.serial <= MASK
            && ring.is_some_and(|r|r.kind==0 && r.at==base+CLOSE && self.fence==r.fence))
            || (self.packets == base+FRAME_PACKET && self.credits == 0
                && self.fence == 0 && self.fence_argument == 0 && self.serial == 0)
    }
}

pub(super) trait PendingFifo: PacketOwnership {
    fn close_ring(&self, kind:u8) -> Option<CloseRing>;
    fn direct(&self) -> Direct;
    fn slot(&self, index: u32) -> Submission;
    fn active_disjoint(&self, base:usize, args:Submission, keys:&ReturnKeys)->bool;
}
trait Receiver: PendingFifo {
    fn claim_ready(&mut self);
    fn lock(&mut self);
    fn unlock(&mut self);
    fn pressure_active(&self) -> bool;
    fn stop_pressure(&mut self);
    fn capture_active_targets(&self,base:usize,token:u64,fence:usize,lists:&[usize])
        ->[Option<super::super::ring_provenance::PressureTarget>;2];
    fn publish_active(&mut self, base:usize, args:Submission, keys:ReturnKeys,
        targets:[Option<super::super::ring_provenance::PressureTarget>;2])->bool;
    fn finish_active(&mut self, args:Submission)->bool;
    fn credit(&mut self, address: usize, count: u32);
    fn execute(&mut self, queue: usize, lists: &[usize]);
    fn retire(&mut self, callback: usize, owner: usize, argument: usize);
    fn marker(&mut self, queue: usize, kind: u8);
    fn special(&mut self, queue: usize, kind: u8, packet: usize);
    fn signal_fence(&mut self, queue: usize, fence: usize, serial: u64);
    fn publish_serial(&mut self, address: usize, serial: u64);
}

// Admission is made while the record still owns its ready slot. On a
// refusal restore that same ready credit and transfer the thread to the
// original loop at a clean record boundary. Never replay a popped record.
/// Identity of one still-owned packet occurrence. The stamp is deliberately
/// not captured: the original retry reads it again after cache callbacks.
/// A changed list, owner, argument or class serial is not such a retry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Occurrence {
    at: usize,
    kind: u8,
    list: usize,
    owner: usize,
    argument: usize,
    serial: u64,
    callback: usize,
}

impl Occurrence {
    fn read(host: &impl PacketOwnership, at: usize) -> Option<Self> {
        let kind = host.byte(at);
        if kind <= 1 {
            let list = host.word(at+8) as usize;
            let owner = host.word(at+0x18) as usize;
            let argument = host.word(at+0x10) as usize;
            let callback = if list != 0 {
                // The original cache entry names the actual COM list;
                // a nonzero argument alone is not this occurrence's owner.
                if argument == 0 || owner == 0 || host.entry_list(argument) != Some(list) {
                    return None;
                }
                host.cache_return(owner).filter(|&callback| callback != 0)?
            } else { 0 };
            Some(Self { at, kind, list, owner, argument,
                serial: host.word(at+0x20), callback })
        } else {
            Some(Self { at, kind, list: 0, owner: 0, argument: 0, serial: 0, callback: 0 })
        }
    }
    fn current(self, host: &impl PacketOwnership) -> bool {
        Self::read(host, self.at) == Some(self)
    }
    fn require_current(self, host: &impl PacketOwnership) -> Result<(), &'static str> {
        self.current(host).then_some(()).ok_or("admitted packet occurrence changed before issue or callback")
    }
}

fn ordinary(occurrence: Occurrence, args: Submission) -> bool {
    occurrence.kind == 0 && occurrence.list != 0 && occurrence.owner != 0
        && occurrence.argument != 0
        && occurrence.serial >> 56 == u64::from(args.kind)
        && (args.fence == 0 || occurrence.serial & MASK == args.serial)
}

fn distinct(occurrence: Occurrence, prior: &[Occurrence]) -> bool {
    occurrence.kind > 1 || occurrence.list == 0 || !prior.iter().any(|other|
        other.kind <= 1 && other.list != 0
            && return_conflict(occurrence,(other.list,other.argument)))
}
fn return_conflict(occurrence: Occurrence, prior: (usize,usize)) -> bool {
    prior.0 == occurrence.list || prior.1 == occurrence.argument
}

// Only physical bytes and exact cache return identities are compared.
// Sharing a queue, fence, owner object or serial is legal: those
// objects and values do not identify an individual return obligation.
pub(super) struct ReturnKeys {
    lists: [usize; MAX_LISTS],
    entries: [usize; MAX_LISTS],
    len: usize,
}
impl ReturnKeys {
    fn new() -> Self { Self {lists:[0;MAX_LISTS],entries:[0;MAX_LISTS],len:0} }
    fn push(&mut self, occurrence: Occurrence) {
        if occurrence.kind <= 1 && occurrence.list != 0 {
            self.lists[self.len]=occurrence.list;
            self.entries[self.len]=occurrence.argument;
            self.len+=1;
        }
    }
    fn sort(&mut self) {
        self.lists[..self.len].sort_unstable();
        self.entries[..self.len].sort_unstable();
    }
    fn conflicts(&self,list:usize,entry:usize)->bool {
        self.lists[..self.len].binary_search(&list).is_ok()
            || self.entries[..self.len].binary_search(&entry).is_ok()
    }
}

// A wrapped range consists of at most two physical half-open spans.
// Compare bytes, not ring class or just the logical slot indices.
fn spans(args:Submission)->Option<[(usize,usize);2]> {
    if args.queue==0 { return Some([(0,0);2]); }
    let first=args.packet(0)?;
    let first_count=args.count.min(args.capacity-args.first);
    let end=first.checked_add((first_count as usize).checked_mul(PACKET_BYTES)?)?;
    let rest=args.count-first_count;
    let wrap_end=args.packets.checked_add((rest as usize).checked_mul(PACKET_BYTES)?)?;
    Some([(first,end),(args.packets,wrap_end)])
}

// FIFO FREE credit permits the slot to be reused while this exact
// packet range and its callbacks are still owned by the consumer.
// Retain the captured keys, not pointers into returned FIFO storage.
struct ActiveRecord {
    base:usize,
    args:Submission,
    keys:ReturnKeys,
    targets:[Option<super::super::ring_provenance::PressureTarget>;2],
}
impl ActiveRecord {
    fn disjoint(&self,base:usize,args:Submission,keys:&ReturnKeys)->bool {
        if self.base!=base {return false;}
        let (Some(a),Some(b))=(spans(self.args),spans(args)) else {return false;};
        if a.iter().any(|&(lo,hi)|lo<hi && b.iter().any(|&(x,y)|x<y && lo<y && x<hi)) {
            return false;
        }
        !keys.lists[..keys.len].iter().any(|list|self.keys.lists[..self.keys.len].binary_search(list).is_ok())
            && !keys.entries[..keys.len].iter().any(|entry|self.keys.entries[..self.keys.len].binary_search(entry).is_ok())
    }
}
static ACTIVE:std::sync::Mutex<Option<ActiveRecord>>=std::sync::Mutex::new(None);

/// Caller holds the checked original FIFO mutex. This is the same
/// lock order as publish_active/active_disjoint, so an optional reader
/// cannot contend with the mandatory pre-dequeue publication.
pub(super) fn active_target(base:usize,class:super::super::ring_provenance::PoolClass)
    ->Option<super::super::ring_provenance::PressureTarget> {
    if !pressure_live() {return None;}
    let active=ACTIVE.try_lock().ok()?;
    let record=active.as_ref().filter(|r|r.base==base)?;
    let token=(u64::from(record.args.kind)<<56)|record.args.serial;
    record.targets.iter().flatten().find(|t|t.class()==class && t.token()==token
        && t.active_fence()==Some(record.args.fence)).cloned()
}

/// The submit mutex protects the actual pending FIFO slots; their
/// close-ring range credits have not yet been returned by the single
/// consumer. Inspect only known producer layouts, never dereference
/// future cache-entry/owner pointers. The active popped record is NOT
/// represented by these slots and is not claimed by this proof.
fn pending_disjoint(host:&impl PendingFifo, base:usize, args:Submission,
    keys:&ReturnKeys, first:u32, count:u32, allow_stop:bool)->bool {
    if first>=SLOTS || count>SLOTS { return false; }
    let Some(owned)=spans(args) else { return false; };
    for i in 0..count {
        let pending=host.slot((first+i)%SLOTS);
        let direct=if pending.queue==0 || pending.capacity==1 {host.direct()} else {Direct::default()};
        if !pending.consumer_supported(base,host.close_ring(pending.kind),direct) { return false; }
        if pending.queue==0 {
            // The optional producer must never append behind shutdown.
            if !allow_stop { return false; }
            continue;
        }
        let Some(other)=spans(pending) else { return false; };
        if owned.iter().any(|&(a,b)|a<b && other.iter().any(|&(c,d)|c<d && a<d && c<b)) {
            return false;
        }
        // Direct frame/present packets have no cache-return fields.
        // Do not interpret their resource or control payload as one.
        if pending.capacity!=256 || keys.len==0 { continue; }
        for n in 0..pending.count {
            let Some(at)=pending.packet(n) else { return false; };
            let kind=host.byte(at);
            match kind {
                0|1=>{
                    let list=host.word(at+8) as usize;
                    let entry=host.word(at+0x10) as usize;
                    if kind==1 && list==0 { continue; }
                    if list==0 || entry==0 || keys.conflicts(list,entry) { return false; }
                },
                2|3=>{},
                _=>return false,
            }
        }
    }
    true
}

/// The early pressure producer must transfer a range the actual
/// consumer can own. Do not publish a nonzero but rebound cache entry
/// or a repeated return argument, then discover it on the submit thread.
/// The caller still exclusively owns the close-ring writer; this proof
/// is not a new lifetime or credit acquisition mechanism.
pub(super) struct PressurePackets {
    keys: ReturnKeys,
    occurrences: [Occurrence; MAX_LISTS],
}

impl PressurePackets {
    pub(super) fn keys(&self)->&ReturnKeys { &self.keys }
    pub(super) fn lists(&self)->&[usize] { &self.keys.lists[..self.keys.len] }
    pub(super) fn names_owner(&self,owner:usize)->bool {
        owner!=0 && self.occurrences[..self.keys.len].iter().any(|o|o.owner==owner)
    }

    /// Compare the ordered occurrences, not merely the unordered sets
    /// of return addresses. The exclusive close writer still protects
    /// packet storage. Reject changed raw fields before following any
    /// entry or owner pointer; also recheck their captured bindings.
    pub(super) fn current(&self,host:&impl PacketOwnership,args:Submission)->bool {
        self.keys.len==args.count as usize && self.occurrences[..self.keys.len].iter()
            .enumerate().all(|(i,o)| {
                args.packet(i as u32)==Some(o.at)
                    && ordinary(*o,args)
                    && host.byte(o.at)==o.kind && host.byte(o.at+1)&1==0
                    && host.word(o.at+8) as usize==o.list
                    && host.word(o.at+0x10) as usize==o.argument
                    && host.word(o.at+0x18) as usize==o.owner
                    && host.word(o.at+0x20)==o.serial
                    && host.entry_list(o.argument)==Some(o.list)
                    && host.cache_return(o.owner)==Some(o.callback)
            })
    }
}

pub(super) fn pressure_packets(host: &impl PacketOwnership, args: Submission) -> Option<PressurePackets> {
    // The pressure caller may own the outer graphics lock. Do not
    // introduce a heap allocation or a second lock into that graph.
    if args.count as usize > MAX_LISTS { return None; }
    let mut keys=ReturnKeys::new();
    let mut occurrences=[Occurrence::default();MAX_LISTS];
    for i in 0..args.count {
        let at=args.packet(i)?;
        let occurrence=Occurrence::read(host,at)?;
        if !ordinary(occurrence,args) || host.byte(at+1)&1!=0 { return None; }
        occurrences[i as usize]=occurrence;
        keys.push(occurrence);
    }
    keys.sort();
    if keys.lists[..keys.len].windows(2).any(|w|w[0]==w[1])
        || keys.entries[..keys.len].windows(2).any(|w|w[0]==w[1]) {return None;}
    Some(PressurePackets {keys,occurrences})
}

/// Compare the exclusively writer-owned candidate under the FIFO
/// mutex before the producer takes FREE or advances serial.
pub(super) fn pressure_pending_disjoint(host:&impl PendingFifo, base:usize,
    args:Submission, keys:&ReturnKeys,first:u32,count:u32)->bool {
    host.active_disjoint(base,args,keys) && pending_disjoint(host,base,args,keys,first,count,false)
}

struct Admitted {
    args: Submission,
    occurrences: Vec<Occurrence>,
    active:bool,
}

/// Only ordinary fenced close-ring ranges can be correlated with the
/// original node token. Direct packets, failed Close and marker-only
/// ranges do not establish a producer for a specific allocator.
fn active_capture_token(args:Submission,occurrences:&[Occurrence])->Option<u64> {
    if args.capacity!=256 || args.kind>4 || args.fence==0 || args.serial>MASK
        || occurrences.len()!=args.count as usize || occurrences.is_empty()
        || !occurrences.iter().all(|&o|ordinary(o,args)) {return None;}
    Some((u64::from(args.kind)<<56)|args.serial)
}

fn admit_packets(host: &impl Receiver, args: Submission, base: usize) -> Option<Admitted> {
    let direct=if args.queue==0 || args.capacity==1 {host.direct()} else {Direct::default()};
    if !args.consumer_supported(base,host.close_ring(args.kind),direct) { return None; }
    let mut occurrences = Vec::new();
    occurrences.try_reserve_exact(args.count as usize).ok()?;
    if args.queue == 0 { return Some(Admitted { args, occurrences, active:false }); }
    let mut pending = 0;
    let mut list_serial = None;
    for i in 0..args.count {
        let at = args.packet(i)?;
        let occurrence = Occurrence::read(host, at)?;
        if args.packets == base+PRESENT_PACKET && occurrence.kind != 2 { return None; }
        if args.packets == base+FRAME_PACKET && occurrence.kind != 3 { return None; }
        match occurrence.kind {
            0 => {
                // The selected close ring writes its class in the high
                // byte; the drain carries the corresponding low 56 bits.
                // Neither a different class nor a stale fence serial is
                // a valid occurrence of this published range.
                if !ordinary(occurrence,args) {
                    return None;
                }
                if list_serial.is_some_and(|prior| prior != occurrence.serial) { return None; }
                list_serial = Some(occurrence.serial);
                if host.byte(at+0x28)&1 != 0 { pending = 0; }
                pending += 1;
                if pending == MAX_LISTS { pending = 0; }
            }
            // The normal type-1 producer sets a null list/owner. The
            // non-null form comes from the failed-Close conversion, which
            // sets the all-ones serial. Both renderer Close entrypoints
            // seal successfully or stop; a failed-Close record from any
            // other implementation remains on the original failure path
            // if the stamped retry would invoke its callback twice.
            1 => {
                if occurrence.list!=0 && (occurrence.serial!=u64::MAX
                    || occurrence.owner==0 || occurrence.argument==0) { return None; }
                if host.byte(at+0x28)&1 != 0 {
                    if pending != 0 && occurrence.list!=0 { return None; }
                    pending = 0;
                }
            }
            2 if host.dword(at+0x38) <= 2 => { pending = 0; }
            3 => { pending = 0; }
            _ => return None,
        }
        // A still-owned range cannot return the same list or exact
        // cache-return argument twice. The original reuse path is not
        // inferred from a repeated address within one admitted range.
        if !distinct(occurrence,&occurrences) {
            return None;
        }
        occurrences.push(occurrence);
    }
    Some(Admitted { args, occurrences, active:false })
}

#[cfg(test)]
fn supported_packets(host: &impl Receiver, args: Submission, base: usize) -> bool {
    admit_packets(host, args, base).is_some()
}

enum Receive { Record(Admitted), Original, Invalid }
fn receive(host: &mut impl Receiver, base: usize) -> Receive {
    host.claim_ready();
    host.lock();
    let count=host.dword(base+COUNT);
    let head=host.dword(base+HEAD);
    let next=next_submit_index(head);
    // Only the single consumer changes head. The ready credit protects
    // this record until the matching free credit is published.
    if count==0 || fifo_next_tail(head,host.dword(base+TAIL),count).is_none() || next.is_none() {
        host.unlock();
        // The acquired ready credit has no record to name. Do not send a
        // fabricated credit into the unchecked original dequeue either.
        return Receive::Invalid;
    }
    let next=next.expect("validated head");
    let args=host.slot(next);
    // The ready credit and unadvanced head protect the slot, and the
    // separate range credits protect its packet bytes. The single consumer
    // can validate up to 255 packets without holding the producer lock.
    host.unlock();
    let Some(mut admitted) = admit_packets(host,args,base) else {
        // Serialize the ownership withdrawal with optional early
        // publishers. The checked consumer owns no packet callback
        // or outer graphics lock at this record boundary.
        host.lock();
        let count=host.dword(base+COUNT);
        if count==0 || host.dword(base+HEAD)!=head
            || fifo_next_tail(head,host.dword(base+TAIL),count).is_none() || host.slot(next)!=args {
            host.unlock();
            return Receive::Invalid;
        }
        if host.pressure_active() { host.stop_pressure(); }
        host.unlock();
        host.credit(base+READY,1);
        return Receive::Original;
    };
    let mut keys=ReturnKeys::new();
    for &occurrence in &admitted.occurrences { keys.push(occurrence); }
    keys.sort();
    // The ready claim and unadvanced head protect this occurrence,
    // its range credits protect all packet bytes, and the consumer
    // has not executed any list or callback. Capture exact closed
    // epochs here, with FIFO unlocked. Absence is optional, not a
    // reason to refuse otherwise valid consumption.
    let targets=if host.pressure_active() && admitted.occurrences.iter().all(|o|host.byte(o.at+1)&1==0) {
        active_capture_token(args,&admitted.occurrences).map_or([None,None],|token|
            host.capture_active_targets(base,token,args.fence,&keys.lists[..keys.len]))
    } else {[None,None]};
    host.lock();
    let count=host.dword(base+COUNT);
    if count==0 || host.dword(base+HEAD)!=head
        || fifo_next_tail(head,host.dword(base+TAIL),count).is_none() || host.slot(next)!=args {
        host.unlock();
        return Receive::Invalid;
    }
    // Packet credits protect the range. If its identity nevertheless
    // changes before dequeue, no valid admitted ownership remains.
    let direct=if args.queue==0 || args.capacity==1 {host.direct()} else {Direct::default()};
    if !args.consumer_supported(base,host.close_ring(args.kind),direct)
        || !admitted.occurrences.iter().all(|occurrence| occurrence.current(host)) {
        // An initially unsupported record may hand off to the original
        // loop; a rebound identity during its protected lifetime is a
        // contradiction, not evidence of a new valid native owner.
        host.unlock();
        return Receive::Invalid;
    }
    // Recheck the entire still-queued suffix, including records which
    // arrived while admission ran outside the mutex. A collision or
    // unknown producer is unsupported before any dequeue/packet action.
    if args.queue!=0 && !pending_disjoint(host,base,args,&keys,(next+1)%SLOTS,count-1,true) {
        if host.pressure_active() {host.stop_pressure();}
        host.unlock();
        host.credit(base+READY,1);
        return Receive::Original;
    }
    // Withdraw optional producer admission while the same FIFO mutex
    // still protects the termination record and its unadvanced head.
    if args.queue == 0 { host.stop_pressure(); }
    else if host.pressure_active() {
        // Publish under the same FIFO mutex, before the record can
        // disappear from the pending scan. No native call or callback
        // occurs with this receipt lock held.
        if !host.publish_active(base,args,keys,targets) {
            host.unlock();
            return Receive::Invalid;
        }
        admitted.active=true;
    }
    host.put_dword(base+HEAD,next);
    host.put_dword(base+COUNT,count-1);
    host.unlock();
    host.credit(base+FREE,1);
    Receive::Record(admitted)
}

struct Batch {
    lists: [usize; MAX_LISTS],
    // The admitted record already owns all occurrence identities.
    // Index it rather than allocating another vector after dequeue.
    owners: [u16; MAX_LISTS],
    len: usize,
}
impl Batch {
    fn new() -> Self {
        Self { lists:[0;MAX_LISTS], owners:[0;MAX_LISTS], len:0 }
    }
    fn push(&mut self, ordinal: usize, occurrence: Occurrence) -> Result<(), &'static str> {
        if ordinal>=MAX_LISTS || self.len>=MAX_LISTS {
            return Err("batch exceeds admitted packet range");
        }
        self.lists[self.len]=occurrence.list;
        self.owners[self.len]=ordinal as u16;
        self.len+=1;
        Ok(())
    }
    fn flush(&mut self, host: &mut impl Receiver, queue: usize,
        occurrences: &[Occurrence]) -> Result<(), &'static str> {
        if self.len==0 { return Ok(()); }
        let owner=|i:usize| occurrences.get(self.owners[i] as usize)
            .copied().filter(|o|o.list==self.lists[i])
            .ok_or("batch lost its admitted occurrence");
        for i in 0..self.len { owner(i)?.require_current(host)?; }
        host.execute(queue,&self.lists[..self.len]);
        for i in 0..self.len {
            let occurrence=owner(i)?;
            occurrence.require_current(host)?;
            host.retire(occurrence.callback,occurrence.owner,occurrence.argument);
        }
        self.len=0;
        Ok(())
    }
}

fn consume_admitted(host: &mut impl Receiver, admitted: Admitted) -> Result<(), &'static str> {
    let args = admitted.args;
    let mut batch=Batch::new();
    let mut i=0;
    while i<args.count {
        let occurrence = admitted.occurrences[i as usize];
        occurrence.require_current(host)?;
        let at=occurrence.at;
        let kind=occurrence.kind;
        let last=i+1==args.count;
        if kind<=1 {
            let stamp=host.byte(at+0x28);
            if stamp&1!=0 && batch.len!=0 {
                // The original flushes and revisits this same packet,
                // reading its fields again after the batch callbacks.
                // The only supported type-one retry is marker-only.
                if kind==1 && occurrence.list!=0 {
                    return Err("non-null callback retry changed after admission");
                }
                batch.flush(host,args.queue,&admitted.occurrences)?;
                occurrence.require_current(host)?;
                continue;
            }
            if kind==0 {
                batch.push(i as usize,occurrence)?;
            }
            if stamp!=0 { host.marker(args.queue,args.kind); }
            if last || batch.len==MAX_LISTS { batch.flush(host,args.queue,&admitted.occurrences)?; }
            if kind==1 {
                occurrence.require_current(host)?;
                if occurrence.list!=0 {
                    host.retire(occurrence.callback,occurrence.owner,occurrence.argument);
                }
            }
        } else {
            if kind>3 { return Err("packet kind changed after admission"); }
            batch.flush(host,args.queue,&admitted.occurrences)?;
            occurrence.require_current(host)?;
            if host.byte(at)!=kind || (kind==2 && host.dword(at+0x38)>2) {
                return Err("special packet changed during batch retirement");
            }
            host.special(args.queue,args.kind,at);
        }
        i+=1;
    }
    debug_assert_eq!(batch.len,0);
    // The native signal is a queue operation, not physical completion.
    // No packet address may be touched after returning the range credit.
    // Every callback is now finished. Withdraw exactly this active
    // receipt before the original range credit can allow reuse.
    if admitted.active && !host.finish_active(args) {
        return Err("active submit occurrence lost before packet credit");
    }
    if args.credits!=0 { host.credit(args.credits,args.count); }
    if args.fence!=0 { host.signal_fence(args.queue,args.fence,args.serial); }
    if args.fence_argument!=0 { host.publish_serial(args.fence_argument,args.serial); }
    Ok(())
}

#[cfg(test)]
fn consume(host: &mut impl Receiver, args: Submission) {
    let admitted = admit_packets(host, args, 0).expect("test packet range admitted");
    consume_admitted(host, admitted).unwrap();
}

// Retail frame plane layout already consumed by victory-gpu's queue ABI.
#[repr(C)]
#[derive(Clone,Copy,Default)]
struct Plane {
    token: u64,
    count: u32,
    pad: u32,
    resources: usize,
    source: usize,
    destination: usize,
    color: u32,
    options: [u32;7],
}
const _: ()=assert!(std::mem::size_of::<Plane>()==72);
const _: ()=assert!(std::mem::offset_of!(Plane, color)==40);

impl Live {
    fn checked_result(&self, status: i32) {
        let f:extern "win64" fn(i32)->i32=unsafe {std::mem::transmute(self.0+0x4e9b660)};
        f(status);
    }
    fn token(&self)->u64 {
        self.semaphore(FRAME_TOKEN).load(SeqCst)
    }
    fn put_token(&self, value:u64) { self.semaphore(FRAME_TOKEN).store(value,SeqCst); }
    fn vtable(&self, object:usize, slot:usize)->usize {
        self.get::<usize>(self.get::<usize>(object)+slot)
    }
    fn call_unary(&self, rva:usize, arg:u64) {
        let f:extern "win64" fn(u64)=unsafe {std::mem::transmute(self.0+rva)};
        f(arg);
    }
    fn frame_wait(&self, kind:u32, timeout:u32, flags:u32, token:*mut u64)->i32 {
        let device=self.get::<usize>(self.0+FRAME_DEVICE);
        let f:extern "win64" fn(usize,u32,u32,usize,u32,*mut u64)->i32=
            unsafe {std::mem::transmute(self.vtable(device,0x280))};
        f(device,kind,timeout,0,flags,token)
    }
    fn timeline(&self,id:u64,event:u8) {
        let f:extern "win64" fn(u64,u8,u64)=unsafe {std::mem::transmute(self.0+0xa1c290)};
        f(id,event,0);
    }
    fn frame_control(&mut self,queue:usize,kind:u8,at:usize) {
        let token=self.word(at+8);
        if token!=0 { self.put_token(token); }
        else {
            self.put_token(0);
            let result=self.frame_wait(0,0,2,(self.0+FRAME_TOKEN) as *mut u64);
            if result<0 { fatal("frame origin wait failed"); }
            let id=self.word(at+0x10);
            let rotate:extern "win64" fn(u64,u64)=unsafe {std::mem::transmute(self.0+0x24826a0)};
            rotate(self.token(),id);
            if id!=u64::MAX {
                self.put_word(self.0+FRAME_TABLE+((id&15) as usize)*0x90+8,self.token());
            }
        }
        self.marker(queue,kind);
    }
    fn present_packet(&mut self,queue:usize,at:usize) {
        let differs:extern "win64" fn(usize)->u8=unsafe {std::mem::transmute(self.0+0x2482780)};
        if differs(at+0x3c)!=0 { self.call_unary(0x247ab10,(at+0x3c) as u64); }
        let count=self.dword(at+0x38);
        if count>2 { fatal("present plane count changed after admission"); }
        let mut rectangles=[[0u32;4];2];
        let destination=[0.0f32,0.0,1.0,1.0];
        let mut planes=[Plane::default();2];
        for i in 0..count as usize {
            let source=at+8+i*24;
            rectangles[i]=[0,0,self.dword(source+12),self.dword(source+16)];
            planes[i]=Plane { token:self.token(),count:1,resources:source,
                source:rectangles[i].as_ptr() as usize,destination:destination.as_ptr() as usize,
                color:self.dword(source+8),..Plane::default() };
        }
        let mut parameters=[0u32;8];
        parameters[6]=u32::from(self.byte(at+0x3e)==0);
        let id=self.word(at+0x48);
        self.call_unary(0x24827c0,id);
        self.timeline(id,5);
        let previous=id.wrapping_sub(u64::from(self.dword(self.0+FRAME_BASE)));
        if previous!=u64::MAX {
            let mut token=self.word(self.0+FRAME_TABLE+((previous&15) as usize)*0x90+8);
            if token!=0 {
                let status=self.frame_wait(2,u32::MAX,0,&mut token);
                self.checked_result(status);
            }
        }
        let present:extern "win64" fn(usize,u32,*const Plane,*const u32)->i32=
            unsafe {std::mem::transmute(self.vtable(queue,0x100))};
        self.checked_result(present(queue,count,planes.as_ptr(),parameters.as_ptr()));
        self.timeline(id,6);
        self.call_unary(0x24828b0,id);
        self.put_token(0);
        if self.byte(at+0x44)==1 { self.return_credits(self.0+SUBMIT+0x1be8,1); }
    }
}
fn fatal(message:&str)->! {
    eprintln!("VIctory: submit consumer: {message}");
    std::process::abort();
}
impl PendingFifo for Live {
    fn close_ring(&self,kind:u8)->Option<CloseRing>{live_close_ring(self.0,kind)}
    fn direct(&self)->Direct {live_direct(self.0)}
    fn slot(&self,index:u32)->Submission { self.get(self.0+SUBMIT+0x10+index as usize*0x48) }
    fn active_disjoint(&self,base:usize,args:Submission,keys:&ReturnKeys)->bool {
        // The early pressure path must not block on this receipt. It
        // already holds the original FIFO mutex; no reverse edge exists.
        ACTIVE.try_lock().is_ok_and(|active|
            active.as_ref().is_none_or(|owner|owner.disjoint(base,args,keys)))
    }
}
impl Receiver for Live {
    fn claim_ready(&mut self) { self.claim_credit(READY); }
    fn lock(&mut self) { Queue::lock(self); }
    fn unlock(&mut self) { Queue::unlock(self); }
    fn pressure_active(&self) -> bool { pressure_live() }
    fn stop_pressure(&mut self) { stop_pressure(); }
    fn capture_active_targets(&self,base:usize,token:u64,fence:usize,lists:&[usize])
        ->[Option<super::super::ring_provenance::PressureTarget>;2] {
        super::super::ring_handout::active_pressure_targets(base,token,fence,lists)
    }
    fn publish_active(&mut self,base:usize,args:Submission,keys:ReturnKeys,
        targets:[Option<super::super::ring_provenance::PressureTarget>;2])->bool {
        let Ok(mut active)=ACTIVE.try_lock() else {return false;};
        if active.is_some() || base!=self.0 {return false;}
        *active=Some(ActiveRecord {base,args,keys,targets});
        true
    }
    fn finish_active(&mut self,args:Submission)->bool {
        let mut active=ACTIVE.lock().unwrap_or_else(|e|e.into_inner());
        if !active.as_ref().is_some_and(|owner|owner.base==self.0 && owner.args==args) {return false;}
        *active=None;
        true
    }
    fn credit(&mut self,address:usize,count:u32) { self.return_credits(address,count); }
    fn execute(&mut self,queue:usize,lists:&[usize]) {
        let f:extern "win64" fn(usize,u32,*const usize,u64,u32)=
            unsafe {std::mem::transmute(self.vtable(queue,0x118))};
        f(queue,lists.len() as u32,lists.as_ptr(),self.token(),3);
    }
    fn retire(&mut self,callback:usize,owner:usize,arg:usize) {
        let f:extern "win64" fn(usize,usize)=unsafe {std::mem::transmute(callback)};
        f(owner,arg);
    }
    fn marker(&mut self,queue:usize,kind:u8) {
        let f:extern "win64" fn(usize,u8)=unsafe {std::mem::transmute(self.0+0x2482660)};
        f(queue,kind);
    }
    fn special(&mut self,queue:usize,kind:u8,at:usize) {
        match self.byte(at) {
            3=>self.frame_control(queue,kind,at),
            2=>self.present_packet(queue,at),
            _=>fatal("packet kind changed after admission"),
        }
    }
    fn signal_fence(&mut self,queue:usize,fence:usize,serial:u64) {
        let f:extern "win64" fn(usize,usize,u64)->i32=unsafe {std::mem::transmute(self.vtable(queue,0x80))};
        let status=f(queue,fence,serial);
        self.checked_result(status);
        if status<0 { fatal("queue signal failed; serial not published"); }
    }
    fn publish_serial(&mut self,address:usize,serial:u64) {
        if address&7!=0 { fatal("unaligned submission receipt"); }
        unsafe {(&*(address as *const AtomicU64)).store(serial,SeqCst)};
    }
}

extern "win64" fn entry(context:usize) {
    let base=BASE.load(Relaxed);
    if context==base+SUBMIT && writable(context,0x1bf0) && writable(base+CLOSE,CLOSE_SIZE)
        && writable(base+PRESENT_PACKET,PACKET_BYTES) && writable(base+FRAME_PACKET,PACKET_BYTES) {
        let _pressure = PressureConsumerScope::enter();
        let mut host=Live(base);
        loop {
            match receive(&mut host,base) {
                Receive::Original=>break,
                Receive::Invalid=>fatal("ready credit/count contradiction"),
                Receive::Record(admitted)=>{
                    CONSUMER.stats.calls.fetch_add(1,Relaxed);
                    if admitted.args.queue==0 { return; }
                    if let Err(reason) = consume_admitted(&mut host,admitted) {
                        // The record was popped and its FIFO credit
                        // returned. Never replay it through the original.
                        fatal(reason);
                    }
                    CONSUMER.stats.matches.fetch_add(1,Relaxed);
                }
            }
        }
    }
    CONSUMER.stats.skip();
    let original:extern "win64" fn(usize)=unsafe {std::mem::transmute(CONSUMER.original())};
    original(context);
}

fn timeline_fingerprint(base:usize,size:usize,tls:StaticTlsInfo)->bool {
    if tls.index_rva!=0x6e08b2c || size<0xa1c290+0x201 {return false;}
    let Some(mut bytes)=read::<[u8;0x201]>(base+0xa1c290) else {return false;};
    for offset in [0x90,0x141] {
        if !super::super::tracker_resolve::normalize_load(&mut bytes[offset..offset+9],
            base+0xa1c290+offset,tls.index,read::<[u8;17]>) {return false;}
    }
    fingerprint(&bytes)==0x455bfde3136d20c5
}
pub(super) fn install(base:usize,size:usize,tls:Option<StaticTlsInfo>,producer_checked:bool) {
    if Mode::of(CONSUMER.name)!=Mode::On {return;}
    let exact=producer_checked && size>=FRAME_BASE+4 &&
        [(0x2482660,0x35,0x39b9debac88ca16c),(0x24826a0,0xd8,0x9bd957d1245e3002),
         (0x2482780,0x31,0x67fb30fc0df8c313),(0x24827c0,0xf0,0x2648184b1a1e3f34),
         (0x24828b0,0x12b,0x68549e49d3cf83d8),(0x247ab10,0x107,0x131ca65ad16b4e79),
         (0x4e9b660,0x2f,0x7080badf7a5fd37a),(0x4e9b640,0x13,0x3b56e310f3332e03),
         (0x4e9b630,0xb,0x25c748940aad666f)]
        .into_iter().all(|(r,n,h)|matches(base,size,r,n,h))
        && tls.is_some_and(|t|wait_fingerprint(base,size,t)&&signal_fingerprint(base,size,t)
            && timeline_fingerprint(base,size,t));
    if exact {
        let _=shadow::install_replacement(base,size,&CONSUMER,entry as *const () as usize);
    } else { eprintln!("VIctory: TRACK_SUBMIT_CONSUMER helper mismatch; original retained"); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    struct Fake { mem:BTreeMap<usize,u8>, record:Submission, events:Vec<(String,u64)>, locked:bool,
        retire_mutation:Option<(usize,u8)>, relock_mutation:Option<(usize,u64)>,
        pending:BTreeMap<u32,Submission>, relock_append:Option<(u32,Submission)>,
        active:Option<ActiveRecord>, capture:std::cell::RefCell<Vec<(u64,usize,Vec<usize>)>> }
    impl Fake {
        fn new(record:Submission)->Self {
            let mut f=Self {mem:BTreeMap::new(),record,events:Vec::new(),locked:false,retire_mutation:None,
                relock_mutation:None,pending:BTreeMap::new(),relock_append:None,active:None,
                capture:std::cell::RefCell::new(Vec::new())};
            if record.capacity==256 {
                let at=record.packets-0x38;
                f.put_word(CLOSE_TABLE+usize::from(record.kind)*8,at as u64);
                f.put_word(at,record.queue as u64);f.put_byte(at+8,record.kind);
                f.put_word(at+0x10,record.fence as u64);
            } else if record.capacity==1 {
                f.put_word(FRAME_QUEUE,record.queue as u64);
                if record.packets==PRESENT_PACKET {
                    f.put_word(CLOSE_TABLE,CLOSE as u64);
                    f.put_word(CLOSE,record.queue as u64);
                    f.put_word(CLOSE+0x10,record.fence as u64);
                }
            }
            f
        }
        fn event(&mut self,name:&str,v:u64) {self.events.push((name.into(),v));}
        fn fifo(&mut self,head:u32,count:u32) {
            self.put_dword(HEAD,head);
            self.put_dword(COUNT,count);
            self.put_dword(TAIL,if count==0 {head} else {(next_submit_index(head).unwrap()+count-1)%SLOTS});
        }
        fn packet(&mut self,i:u32,kind:u8,stamp:u8) {
            let p=self.record.packet(i).unwrap();
            self.put_byte(p,kind);self.put_byte(p+0x28,stamp);
            self.put_word(p+8,10+i as u64);self.put_word(p+0x18,20+i as u64);
            let entry = 0x200000 + i as usize * 0x20;
            self.put_word(p+0x10,entry as u64);
            self.put_word(entry,10+i as u64);
            if kind==1 { self.put_word(p+0x20,u64::MAX); }
            if kind==0 { self.put_word(p+0x20,(u64::from(self.record.kind)<<56)|self.record.serial); }
        }
    }
    impl Memory for Fake {
        fn byte(&self,a:usize)->u8 {*self.mem.get(&a).unwrap_or(&0)}
        fn dword(&self,a:usize)->u32 {u32::from_le_bytes(std::array::from_fn(|i|self.byte(a+i)))}
        fn word(&self,a:usize)->u64 {u64::from_le_bytes(std::array::from_fn(|i|self.byte(a+i)))}
        fn put_byte(&mut self,a:usize,v:u8) {self.mem.insert(a,v);}
        fn put_dword(&mut self,a:usize,v:u32) {for(i,b)in v.to_le_bytes().into_iter().enumerate(){self.put_byte(a+i,b);}}
        fn put_word(&mut self,a:usize,v:u64) {for(i,b)in v.to_le_bytes().into_iter().enumerate(){self.put_byte(a+i,b);}}
    }
    impl PacketOwnership for Fake {
        fn entry_list(&self, entry: usize) -> Option<usize> { Some(self.word(entry) as usize) }
        fn cache_return(&self, owner: usize) -> Option<usize> { Some(0x300000 + owner) }
    }
    impl PendingFifo for Fake {
        fn close_ring(&self,kind:u8)->Option<CloseRing>{
            close_ring_identity(0,kind,true,|a|Some(self.word(a) as usize),|a|Some(self.byte(a)))
        }
        fn direct(&self)->Direct {Direct {checked:true,queue:self.word(FRAME_QUEUE) as usize}}
        fn slot(&self,index:u32)->Submission{
            assert!(self.locked);
            *self.pending.get(&index).unwrap_or(&self.record)
        }
        fn active_disjoint(&self,base:usize,args:Submission,keys:&ReturnKeys)->bool {
            self.active.as_ref().is_none_or(|owner|owner.disjoint(base,args,keys))
        }
    }
    impl Receiver for Fake {
        fn claim_ready(&mut self){self.event("claim",1);}
        fn lock(&mut self){
            assert!(!self.locked);
            if self.events.iter().any(|(name,_)|name=="unlock") {
                if let Some((at,value))=self.relock_mutation.take() {self.put_word(at,value);}
                if let Some((index,args))=self.relock_append.take() {
                    self.pending.insert(index,args);
                    self.put_dword(COUNT,self.dword(COUNT)+1);
                    self.put_dword(TAIL,index);
                }
            }
            self.locked=true;self.event("lock",0);
        }
        fn unlock(&mut self){assert!(self.locked);self.locked=false;self.event("unlock",0);}
        fn pressure_active(&self)->bool{true}
        fn stop_pressure(&mut self){self.event("pressure_stop",u64::from(self.locked));}
        fn capture_active_targets(&self,_base:usize,token:u64,fence:usize,lists:&[usize])
            ->[Option<crate::ring_provenance::PressureTarget>;2] {
            assert!(!self.locked);
            assert!(self.dword(COUNT)>0 && self.active.is_none());
            assert!(!self.events.iter().any(|(name,_)|name==&format!("credit:{FREE}")));
            self.capture.borrow_mut().push((token,fence,lists.to_vec()));
            [None,None]
        }
        fn publish_active(&mut self,base:usize,args:Submission,keys:ReturnKeys,
            targets:[Option<crate::ring_provenance::PressureTarget>;2])->bool {
            assert!(self.locked);
            if self.active.is_some() {return false;}
            self.active=Some(ActiveRecord {base,args,keys,targets});
            true
        }
        fn finish_active(&mut self,args:Submission)->bool {
            assert!(!self.locked);
            if !self.active.as_ref().is_some_and(|owner|owner.args==args) {return false;}
            self.active=None;
            true
        }
        fn credit(&mut self,a:usize,n:u32){assert!(!self.locked);self.event(&format!("credit:{a}"),n as u64);}
        fn execute(&mut self,_:usize,lists:&[usize]){assert!(!self.locked);for &l in lists {self.event("execute",l as u64);}}
        fn retire(&mut self,callback:usize,owner:usize,_:usize){
            assert_eq!(callback, self.cache_return(owner).unwrap());
            self.event("retire",owner as u64);
            if let Some((at,b))=self.retire_mutation.take() {self.put_byte(at,b);}
        }
        fn marker(&mut self,_:usize,kind:u8){self.event("marker",kind as u64);}
        fn special(&mut self,_:usize,_:u8,p:usize){self.event("special",self.byte(p) as u64);}
        fn signal_fence(&mut self,_:usize,_:usize,s:u64){self.event("signal",s);}
        fn publish_serial(&mut self,_:usize,s:u64){self.event("serial",s);}
    }
    const SECONDARY:usize=0x100000;
    fn record(n:u32)->Submission {Submission::new(9,2,SECONDARY+0x38,256,254,n,SECONDARY+0x5040,15,SECONDARY+0x28,17)}
    #[test]
    fn b199_popped_packet_owner_blocks_pressure_until_callbacks_complete() {
        let mut f=Fake::new(record(2));
        f.packet(0,0,0);f.packet(1,0,0);
        f.fifo(95,1);
        let Receive::Record(admitted)=receive(&mut f,0) else {panic!("not admitted")};
        assert_eq!(f.dword(COUNT),0);
        let owner=f.active.as_ref().expect("receipt precedes dequeue");
        let mut keys=ReturnKeys::new();
        keys.push(admitted.occurrences[0]);
        keys.sort();
        // Physical range aliases and either return identity conflict,
        // even though the FIFO is now empty.
        let other=Submission::new(9,2,SECONDARY+0x38,256,3,1,SECONDARY+0x5040,15,SECONDARY+0x28,18);
        assert!(!pressure_pending_disjoint(&f,0,other,&keys,0,0));
        let empty=ReturnKeys::new();
        assert!(!pressure_pending_disjoint(&f,0,owner.args,&empty,0,0));
        assert!(pressure_pending_disjoint(&f,0,other,&empty,0,0));
        assert!(!pressure_pending_disjoint(&f,8,other,&empty,0,0));
        consume_admitted(&mut f,admitted).unwrap();
        assert!(f.active.is_none());
        assert!(pressure_pending_disjoint(&f,0,other,&keys,0,0));
    }
    #[test]
    fn b202_active_target_capture_is_predequeue_optional_and_only_ordinary_fenced() {
        for hazard in 0..4 {
            let mut args=record(2);
            if hazard==1 {args.fence=0;args.fence_argument=0;args.serial=0;}
            let mut f=Fake::new(args);
            f.packet(0,0,0);f.packet(1,if hazard==2 {1} else {0},0);
            if hazard==2 {
                // Valid marker-only packet, not a closed-list target.
                let at=args.packet(1).unwrap();
                f.put_word(at+8,0);f.put_word(at+0x10,0);f.put_word(at+0x18,0);
            }
            if hazard==3 {f.put_byte(args.packet(1).unwrap()+1,1);}
            // The unfenced record still needs the ring's live fence
            // identity, but does not itself carry a fence operation.
            if hazard==1 {f.put_word(SECONDARY+0x10,15);}
            f.fifo(95,1);
            let Receive::Record(admitted)=receive(&mut f,0) else {panic!("valid consumer record")};
            if hazard==0 {
                assert_eq!(*f.capture.borrow(),vec![(2u64<<56|17,15,vec![10,11])]);
            } else {assert!(f.capture.borrow().is_empty());}
            // Optional capture failure cannot change the actual active
            // collision receipt or original credit and callback order.
            assert!(f.active.as_ref().unwrap().targets.iter().all(Option::is_none));
            assert_eq!(f.dword(COUNT),0);
            consume_admitted(&mut f,admitted).unwrap();
            assert!(f.active.is_none());
        }
    }
    #[test]
    fn consumer_wrap_retirement_and_distinct_credits() {
        let mut f=Fake::new(record(5));
        for (i,kind,stamp) in [(0,0,0),(1,0,1),(2,1,0),(3,3,0),(4,0,0)] {f.packet(i,kind,stamp);}
        f.fifo(95,1);
        let Receive::Record(admitted)=receive(&mut f,0) else {panic!("not admitted")};
        assert_eq!(f.dword(HEAD),0);assert_eq!(f.dword(COUNT),0);
        consume_admitted(&mut f,admitted).unwrap();
        let expected=[("claim",1),("lock",0),("unlock",0),("lock",0),("unlock",0),("free",1),("execute",10),("retire",20),
            ("marker",2),("retire",22),("execute",11),("retire",21),("special",3),
            ("execute",14),("retire",24),("packet",5),("signal",17),("serial",17)];
        let got:Vec<_>=f.events.iter().map(|(name,value)| {
            let name=if name==&format!("credit:{FREE}") {"free"} else if name==&format!("credit:{}",SECONDARY+0x5040) {"packet"} else {name.as_str()};
            (name,*value)
        }).collect();
        assert_eq!(got,expected);
    }
    #[test]
    fn b211_batch_indexes_maximum_wrapped_owned_range_without_reallocation() {
        for split in [false,true] {
            let mut f=Fake::new(record(255));
            let mut lists=Vec::new();
            for i in 0..255 {
                let marker=split && i%17==8;
                f.packet(i,if marker {1} else {0},if split && i%31==19 {1} else {0});
                if marker {
                    let at=f.record.packet(i).unwrap();
                    f.put_word(at+8,0);
                    f.put_word(at+0x10,0);
                    f.put_word(at+0x18,0);
                } else {
                    lists.push(10+i as u64);
                }
            }
            f.fifo(95,1);
            let Receive::Record(admitted)=receive(&mut f,0) else {panic!("not admitted")};
            consume_admitted(&mut f,admitted).unwrap();
            let executed:Vec<_>=f.events.iter().filter(|(name,_)|name=="execute").map(|(_,v)|*v).collect();
            let retired:Vec<_>=f.events.iter().filter(|(name,_)|name=="retire").map(|(_,v)|*v).collect();
            assert_eq!(executed,lists);
            assert_eq!(retired,lists.iter().map(|v|v+10).collect::<Vec<_>>());
            assert_eq!(f.events.iter().filter(|(name,_)|name==&format!("credit:{}",SECONDARY+0x5040)).count(),1);
            assert_eq!(f.events.last(),Some(&("serial".into(),17)));
            assert!(f.active.is_none());
        }
        assert!(std::mem::size_of::<Batch>()<=3*1024);
        assert!(Batch::new().push(MAX_LISTS,Occurrence::default()).is_err());
    }
    #[test]
    fn consumer_handoff_restores_ready_without_popping_or_replaying() {
        let mut f=Fake::new(record(2));
        f.packet(0,0,0);f.packet(1,1,1);
        f.fifo(3,5);
        assert!(matches!(receive(&mut f,0),Receive::Original));
        assert_eq!(f.dword(HEAD),3);assert_eq!(f.dword(COUNT),5);
        assert_eq!(f.events,vec![("claim".into(),1),("lock".into(),0),("unlock".into(),0),
            ("lock".into(),0),("pressure_stop".into(),1),("unlock".into(),0),(format!("credit:{READY}"),1)]);
        f.events.clear(); f.put_dword(COUNT,0);
        assert!(matches!(receive(&mut f,0),Receive::Invalid));
        assert_eq!(f.dword(HEAD),3);
        assert_eq!(f.events,vec![("claim".into(),1),("lock".into(),0),("unlock".into(),0)]);

        // The record remains the exact FIFO occurrence even when the
        // class binding or cache entry changes during unlocked admission.
        // A broken lifetime is not an unsupported initial record:
        // neither dequeue nor original replay is valid.
        for hazard in [SECONDARY, SECONDARY+0x10, 0x200000, TAIL] {
            let mut f=Fake::new(record(1));
            f.packet(0,0,0);
            f.fifo(3,1);
            // The adjacent dword after TAIL is HEAD; preserve it in
            // this fixture so only tail geometry becomes inconsistent.
            f.relock_mutation=Some((hazard,if hazard==TAIL {(3u64<<32)|99} else {99}));
            assert!(matches!(receive(&mut f,0),Receive::Invalid));
            assert_eq!((f.dword(HEAD),f.dword(COUNT)),(3,1));
            assert_eq!(f.events.last(),Some(&("unlock".into(),0)));
            assert!(!f.events.iter().any(|(name,_)|name=="execute" || name=="retire"
                || name==&format!("credit:{FREE}") || name==&format!("credit:{READY}")));
        }

        // The selected record is still at slot 95. Its pending suffix
        // wraps to slot zero and may arrive during unlocked admission.
        // Equal queue/fence/owner/serial alone is not a return collision.
        for hazard in 0..9 {
            let selected=record(2);
            let mut f=Fake::new(selected);
            f.packet(0,0,0); f.packet(1,0,0);
            f.fifo(94,1);
            let mut later=Submission {first:0,count:1,..selected};
            let p=later.packet(0).unwrap();
            f.put_byte(p,0);f.put_word(p+8,100);f.put_word(p+0x10,0x400000);
            f.put_word(p+0x18,20);f.put_word(p+0x20,(2u64<<56)|17);
            f.put_word(0x400000,100);
            match hazard {
                0=>{}, // distinct physical packet and exact return
                1=>later.first=255, // selected range overlaps
                2=>f.put_word(p+8,10), // same list under another cache entry
                3=>f.put_word(p+0x10,0x200020), // same entry under another list
                4=>later.packets=0xdead000, // unproved producer
                5=>f.put_byte(p,4), // unknown pending packet kind
                6=>{ // distinct ring class, same cache entry
                    let ring=SECONDARY+0x10000;
                    f.put_word(CLOSE_TABLE+24,ring as u64);
                    f.put_word(ring,9);f.put_byte(ring+8,3);f.put_word(ring+0x10,15);
                    later=Submission::new(9,3,ring+0x38,256,0,1,ring+0x5040,15,ring+0x28,17);
                    let at=later.packet(0).unwrap();
                    f.put_word(at+8,100);f.put_word(at+0x10,0x200020);f.put_word(at+0x18,99);
                },
                7=>f.put_word(p+8,0), // unowned ordinary pending packet
                _=>{ // termination is allowed after the selected record
                    later=Submission::new(0,255,0,0,0,1,0,0,0,u64::MAX);
                }
            }
            f.relock_append=Some((0,later));
            let result=receive(&mut f,0);
            if hazard==0 || hazard==8 {
                assert!(matches!(result,Receive::Record(_)));
                assert_eq!((f.dword(HEAD),f.dword(COUNT)),(95,1));
                assert_eq!(f.events.last(),Some(&(format!("credit:{FREE}"),1)));
            } else {
                assert!(matches!(result,Receive::Original),"hazard {hazard}");
                assert_eq!((f.dword(HEAD),f.dword(COUNT)),(94,2));
                assert_eq!(&f.events[f.events.len()-3..],&[
                    ("pressure_stop".into(),1),("unlock".into(),0),(format!("credit:{READY}"),1)]);
                assert!(!f.events.iter().any(|(name,_)|name=="execute" || name=="retire"
                    || name==&format!("credit:{FREE}")));
            }
        }
    }
    #[test]
    fn consumer_direct_frame_present_and_shutdown_contracts() {
        let direct=Submission::new(9,0,PRESENT_PACKET,1,0,1,PRESENT_CREDIT,12,PRESENT_RECEIPT,4);
        let mut f=Fake::new(direct); f.packet(0,2,0);f.put_dword(PRESENT_PACKET+0x38,2);
        assert!(supported_packets(&f,direct,0));f.put_dword(PRESENT_PACKET+0x38,3);
        assert!(!supported_packets(&f,direct,0));
        let frame=Submission::new(9,0,FRAME_PACKET,1,0,1,0,0,0,0);
        let mut f=Fake::new(frame);f.packet(0,3,0);
        assert!(supported_packets(&f,frame,0));
        let stop=Submission::new(0,255,0,0,0,1,0,0,0,u64::MAX);
        f.record=stop;f.fifo(7,1);
        assert!(matches!(receive(&mut f,0),Receive::Record(s) if s.args.queue==0));
        assert_eq!(&f.events[f.events.len()-3..],&[("pressure_stop".into(),1),("unlock".into(),0),(format!("credit:{FREE}"),1)]);
        assert_eq!(f.events.last(),Some(&(format!("credit:{FREE}"),1)));
    }
    #[test]
    fn consumer_marker_only_retry_and_direct_producer_contracts() {
        let mut f=Fake::new(record(3));
        f.packet(0,0,0); f.packet(1,1,1); f.packet(2,0,0);
        let marker=f.record.packet(1).unwrap();
        f.put_word(marker+8,0); f.put_word(marker+0x18,0); f.put_word(marker+0x20,0);
        assert!(supported_packets(&f,f.record,0));
        let args=f.record;
        consume(&mut f,args);
        assert_eq!(f.events.iter().filter(|(name,_)|name=="retire").count(),2);
        assert_eq!(f.events.iter().filter(|(name,_)|name=="marker").count(),1);
        f.put_word(marker+8,11);
        assert!(!supported_packets(&f,f.record,0));
        let mut stop=Submission::new(0,255,0,0,0,1,0,0,0,u64::MAX);
        let direct=Direct {checked:true,queue:9};
        assert!(stop.consumer_supported(0,None,direct));
        stop.serial=0; assert!(!stop.consumer_supported(0,None,direct));
        let frame=Submission::new(9,0,FRAME_PACKET,1,0,1,0,0,0,0);
        assert!(frame.consumer_supported(0,None,direct));
        let present=Submission::new(9,0,PRESENT_PACKET,1,0,1,PRESENT_CREDIT,12,PRESENT_RECEIPT,4);
        assert!(present.consumer_supported(0,Some(CloseRing {at:CLOSE,kind:0,queue:9,fence:12}),direct));
    }

    #[test]
    fn secondary_ring_admission_rejects_stale_identity_before_dequeue() {
        let mut f=Fake::new(record(1));f.packet(0,0,0);
        assert!(supported_packets(&f,f.record,0));
        for (address,value) in [(SECONDARY,99),(SECONDARY+0x10,88),(CLOSE_TABLE+16,CLOSE as u64)] {
            let old=f.word(address);f.put_word(address,value);
            f.fifo(3,1);
            assert!(matches!(receive(&mut f,0),Receive::Original));
            assert_eq!(f.dword(HEAD),3);assert_eq!(f.dword(COUNT),1);
            f.put_word(address,old);
        }
        assert!(supported_packets(&f,f.record,0));
    }
    #[test]
    fn b151_direct_producers_require_exact_live_queue_and_present_fence() {
        let present=Submission::new(9,0,PRESENT_PACKET,1,0,1,PRESENT_CREDIT,12,PRESENT_RECEIPT,4);
        let mut f=Fake::new(present);
        f.packet(0,2,0);f.put_dword(PRESENT_PACKET+0x38,2);
        assert!(supported_packets(&f,present,0));
        for bad in [Submission {queue:10,..present}, Submission {fence:13,..present},
            Submission {fence:0,..present}, Submission {serial:MASK+1,..present}] {
            assert!(!supported_packets(&f,bad,0));
        }
        assert!(!present.consumer_supported(0,f.close_ring(0),Direct {checked:false,queue:9}));
        f.put_word(CLOSE+0x10,13);
        assert!(!supported_packets(&f,present,0));
        let frame=Submission::new(9,0,FRAME_PACKET,1,0,1,0,0,0,0);
        let mut f=Fake::new(frame);f.packet(0,3,0);
        assert!(supported_packets(&f,frame,0));
        f.put_word(FRAME_QUEUE,11);
        assert!(!supported_packets(&f,frame,0));
        let stop=Submission::new(0,255,0,0,0,1,0,0,0,u64::MAX);
        assert!(!stop.consumer_supported(0,None,Direct {checked:false,queue:0}));
    }
    #[test]
    fn b151_stamped_retry_rereads_packet_after_retirement_callbacks() {
        let mut f=Fake::new(record(2));
        f.packet(0,0,0);f.packet(1,0,1);
        let at=f.record.packet(1).unwrap();
        f.retire_mutation=Some((at+0x28,0));
        assert!(supported_packets(&f,f.record,0));
        let args=f.record;
        consume(&mut f,args);
        // The original does not retain the pre-flush stamp across the
        // callback and the retry. Both lists and owners still run once.
        assert!(!f.events.iter().any(|(name,_)|name=="marker"));
        let relevant:Vec<_>=f.events.iter().filter(|(name,_)|name=="execute"||name=="retire")
            .map(|(name,n)|(name.as_str(),*n)).collect();
        assert_eq!(relevant,vec![("execute",10),("retire",20),("execute",11),("retire",21)]);
    }

    #[test]
    fn b192_exact_class_serial_and_cache_entry_are_required_before_dequeue() {
        let mut f = Fake::new(record(2));
        f.packet(0,0,0); f.packet(1,0,0);
        let first = f.record.packet(0).unwrap();
        let second = f.record.packet(1).unwrap();
        let entry = f.word(second+0x10) as usize;
        let exact = f.word(second+0x20);
        let cases = [
            (second+0x20,exact ^ (1u64<<56)), // a different queue class
            (second+0x20,exact ^ 1),          // stale serial in same class
            (entry, f.word(first+8)),         // entry rebound to another list
            (second+8,f.word(first+8)),       // a different list occurrence
            (second+0x10,f.word(first+0x10)), // another cache argument
        ];
        assert!(supported_packets(&f,f.record,0));
        for (at,bad) in cases {
            let original=f.word(at);
            f.put_word(at,bad);
            f.fifo(8,1);
            f.events.clear();
            assert!(matches!(receive(&mut f,0),Receive::Original));
            assert_eq!((f.dword(HEAD),f.dword(COUNT)),(8,1));
            assert_eq!(f.events.last(),Some(&(format!("credit:{READY}"),1)));
            assert!(!f.events.iter().any(|(name,_)|name=="execute"||name=="retire"||name=="signal"));
            f.put_word(at,original);
        }
        // Even a consistent entry/list rebinding cannot return the same
        // live list twice within the still-published packet range.
        f.put_word(second+8,f.word(first+8));
        f.put_word(entry,f.word(first+8));
        assert!(!supported_packets(&f,f.record,0));
    }

    #[test]
    fn b192_callback_retry_refuses_rebound_occurrence_before_later_execute_and_credit() {
        for field in [8,0x10,0x18,0x20] {
            let mut f=Fake::new(record(2));
            f.packet(0,0,0); f.packet(1,0,1);
            let second=f.record.packet(1).unwrap();
            f.fifo(95,1);
            let Receive::Record(admitted)=receive(&mut f,0) else {panic!("not admitted")};
            f.retire_mutation=Some((second+field,f.byte(second+field)^1));
            assert!(consume_admitted(&mut f,admitted).is_err());
            let relevant:Vec<_>=f.events.iter().filter(|(name,_)|name=="execute"||name=="retire")
                .map(|(name,n)|(name.as_str(),*n)).collect();
            assert_eq!(relevant,vec![("execute",10),("retire",20)]);
            assert!(!f.events.iter().any(|(name,_)|name=="signal"||name=="serial"
                ||name==&format!("credit:{}",SECONDARY+0x5040)));
            assert_eq!(f.dword(COUNT),0); // popped: original must never replay
        }
    }

    #[test]
    fn b192_batch_retirement_rechecks_exact_cache_entry_after_earlier_callback() {
        let mut f=Fake::new(record(2));
        f.packet(0,0,0);f.packet(1,0,0);
        let second=f.record.packet(1).unwrap();
        let entry=f.word(second+0x10) as usize;
        f.fifo(95,1);
        let Receive::Record(admitted)=receive(&mut f,0) else {panic!("not admitted")};
        f.retire_mutation=Some((entry,99));
        assert!(consume_admitted(&mut f,admitted).is_err());
        let relevant:Vec<_>=f.events.iter().filter(|(name,_)|name=="execute"||name=="retire")
            .map(|(name,n)|(name.as_str(),*n)).collect();
        assert_eq!(relevant,vec![("execute",10),("execute",11),("retire",20)]);
        assert!(!f.events.iter().any(|(name,_)|name=="signal"||name=="serial"
            ||name==&format!("credit:{}",SECONDARY+0x5040)));
    }
}
