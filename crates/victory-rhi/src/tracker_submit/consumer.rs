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

trait Receiver: Memory {
    fn close_ring(&self, kind:u8) -> Option<CloseRing>;
    fn direct(&self) -> Direct;
    fn claim_ready(&mut self);
    fn lock(&mut self);
    fn unlock(&mut self);
    fn pressure_active(&self) -> bool;
    fn stop_pressure(&mut self);
    fn slot(&self, index: u32) -> Submission;
    fn credit(&mut self, address: usize, count: u32);
    fn execute(&mut self, queue: usize, lists: &[usize]);
    fn retire(&mut self, owner: usize, argument: usize);
    fn marker(&mut self, queue: usize, kind: u8);
    fn special(&mut self, queue: usize, kind: u8, packet: usize);
    fn signal_fence(&mut self, queue: usize, fence: usize, serial: u64);
    fn publish_serial(&mut self, address: usize, serial: u64);
}

// Admission is made while the record still owns its ready slot. On a
// refusal restore that same ready credit and transfer the thread to the
// original loop at a clean record boundary. Never replay a popped record.
fn supported_packets(host: &impl Receiver, args: Submission, base: usize) -> bool {
    let direct=if args.queue==0 || args.capacity==1 {host.direct()} else {Direct::default()};
    if !args.consumer_supported(base,host.close_ring(args.kind),direct) { return false; }
    if args.queue == 0 { return true; }
    let mut pending = 0;
    for i in 0..args.count {
        let Some(at) = args.packet(i) else { return false; };
        let kind = host.byte(at);
        if args.packets == base+PRESENT_PACKET && kind != 2 { return false; }
        if args.packets == base+FRAME_PACKET && kind != 3 { return false; }
        match kind {
            0 => {
                if host.word(at+8)==0 || host.word(at+0x18)==0 || host.word(at+0x10)==0 {
                    return false;
                }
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
                if host.word(at+8)!=0 && (host.word(at+0x20)!=u64::MAX
                    || host.word(at+0x18)==0 || host.word(at+0x10)==0) { return false; }
                if host.byte(at+0x28)&1 != 0 {
                    if pending != 0 && host.word(at+8)!=0 { return false; }
                    pending = 0;
                }
            }
            2 if host.dword(at+0x38) <= 2 => { pending = 0; }
            3 => { pending = 0; }
            _ => return false,
        }
    }
    true
}

enum Receive { Record(Submission), Original, Invalid }
fn receive(host: &mut impl Receiver, base: usize) -> Receive {
    host.claim_ready();
    host.lock();
    let count=host.dword(base+COUNT);
    let head=host.dword(base+HEAD);
    let next=if head==SLOTS-1 || head==u32::MAX { 0 } else { head.wrapping_add(1) };
    // Only the single consumer changes head. The ready credit protects
    // this record until the matching free credit is published.
    if count==0 || count>SLOTS || next>=SLOTS {
        host.unlock();
        // The acquired ready credit has no record to name. Do not send a
        // fabricated credit into the unchecked original dequeue either.
        return Receive::Invalid;
    }
    let args=host.slot(next);
    // The ready credit and unadvanced head protect the slot, and the
    // separate range credits protect its packet bytes. The single consumer
    // can validate up to 255 packets without holding the producer lock.
    host.unlock();
    if !supported_packets(host,args,base) {
        // Serialize the ownership withdrawal with optional early
        // publishers. The checked consumer owns no packet callback
        // or outer graphics lock at this record boundary.
        if host.pressure_active() {
            host.lock();
            host.stop_pressure();
            host.unlock();
        }
        host.credit(base+READY,1);
        return Receive::Original;
    }
    host.lock();
    let count=host.dword(base+COUNT);
    if count==0 || count>SLOTS || host.dword(base+HEAD)!=head || host.slot(next)!=args {
        host.unlock();
        return Receive::Invalid;
    }
    // Withdraw optional producer admission while the same FIFO mutex
    // still protects the termination record and its unadvanced head.
    if args.queue == 0 { host.stop_pressure(); }
    host.put_dword(base+HEAD,next);
    host.put_dword(base+COUNT,count-1);
    host.unlock();
    host.credit(base+FREE,1);
    Receive::Record(args)
}

struct Batch {
    lists: [usize; MAX_LISTS],
    owners: [(usize,usize); MAX_LISTS],
    len: usize,
}
impl Batch {
    fn new() -> Self {
        Self { lists:[0;MAX_LISTS], owners:[(0,0);MAX_LISTS], len:0 }
    }
    fn push(&mut self, list: usize, owner: usize, arg: usize) {
        self.lists[self.len]=list;
        self.owners[self.len]=(owner,arg);
        self.len+=1;
    }
    fn flush(&mut self, host: &mut impl Receiver, queue: usize) {
        if self.len==0 { return; }
        host.execute(queue,&self.lists[..self.len]);
        for &(owner,arg) in &self.owners[..self.len] { host.retire(owner,arg); }
        self.len=0;
    }
}

fn consume(host: &mut impl Receiver, args: Submission) {
    let mut batch=Batch::new();
    let mut i=0;
    while i<args.count {
        let at=args.packet(i).expect("admitted packet range");
        let kind=host.byte(at);
        let last=i+1==args.count;
        if kind<=1 {
            let stamp=host.byte(at+0x28);
            if stamp&1!=0 && batch.len!=0 {
                // The original flushes and revisits this same packet,
                // reading its fields again after the batch callbacks.
                // The only supported type-one retry is marker-only.
                if kind==1 && host.word(at+8)!=0 {
                    fatal("non-null callback retry changed after admission");
                }
                batch.flush(host,args.queue);
                if host.byte(at)!=kind || (kind==1 && host.word(at+8)!=0) {
                    fatal("retry ownership changed during callbacks");
                }
                continue;
            }
            let callback_list=if kind==1 {host.word(at+8)} else {0};
            if kind==0 {
                let list=host.word(at+8) as usize;
                let owner=host.word(at+0x18) as usize;
                let arg=host.word(at+0x10) as usize;
                if list==0 || owner==0 || arg==0 { fatal("list ownership changed after admission"); }
                batch.push(list,owner,arg);
            }
            if stamp!=0 { host.marker(args.queue,args.kind); }
            if last || batch.len==MAX_LISTS { batch.flush(host,args.queue); }
            if kind==1 {
                if host.byte(at)!=1 || host.word(at+8)!=callback_list {
                    fatal("callback identity changed during batch retirement");
                }
                if callback_list!=0 {
                    let owner=host.word(at+0x18) as usize;
                    let arg=host.word(at+0x10) as usize;
                    if host.word(at+0x20)!=u64::MAX || owner==0 || arg==0 {
                        fatal("callback ownership changed after admission");
                    }
                    host.retire(owner,arg);
                }
            }
        } else {
            if kind>3 { fatal("packet kind changed after admission"); }
            batch.flush(host,args.queue);
            if host.byte(at)!=kind || (kind==2 && host.dword(at+0x38)>2) {
                fatal("special packet changed during batch retirement");
            }
            host.special(args.queue,args.kind,at);
        }
        i+=1;
    }
    debug_assert_eq!(batch.len,0);
    // The native signal is a queue operation, not physical completion.
    // No packet address may be touched after returning the range credit.
    if args.credits!=0 { host.credit(args.credits,args.count); }
    if args.fence!=0 { host.signal_fence(args.queue,args.fence,args.serial); }
    if args.fence_argument!=0 { host.publish_serial(args.fence_argument,args.serial); }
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
impl Receiver for Live {
    fn close_ring(&self,kind:u8)->Option<CloseRing>{live_close_ring(self.0,kind)}
    fn direct(&self)->Direct {live_direct(self.0)}
    fn claim_ready(&mut self) { self.claim_credit(READY); }
    fn lock(&mut self) { Queue::lock(self); }
    fn unlock(&mut self) { Queue::unlock(self); }
    fn pressure_active(&self) -> bool { pressure_live() }
    fn stop_pressure(&mut self) { stop_pressure(); }
    fn slot(&self,index:u32)->Submission { self.get(self.0+SUBMIT+0x10+index as usize*0x48) }
    fn credit(&mut self,address:usize,count:u32) { self.return_credits(address,count); }
    fn execute(&mut self,queue:usize,lists:&[usize]) {
        let f:extern "win64" fn(usize,u32,*const usize,u64,u32)=
            unsafe {std::mem::transmute(self.vtable(queue,0x118))};
        f(queue,lists.len() as u32,lists.as_ptr(),self.token(),3);
    }
    fn retire(&mut self,owner:usize,arg:usize) {
        let f:extern "win64" fn(usize,usize)=unsafe {std::mem::transmute(self.vtable(owner,0))};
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
                Receive::Record(args)=>{
                    CONSUMER.stats.calls.fetch_add(1,Relaxed);
                    if args.queue==0 { return; }
                    consume(&mut host,args);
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
        retire_mutation:Option<(usize,u8)> }
    impl Fake {
        fn new(record:Submission)->Self {
            let mut f=Self {mem:BTreeMap::new(),record,events:Vec::new(),locked:false,retire_mutation:None};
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
        fn packet(&mut self,i:u32,kind:u8,stamp:u8) {
            let p=self.record.packet(i).unwrap();
            self.put_byte(p,kind);self.put_byte(p+0x28,stamp);
            self.put_word(p+8,10+i as u64);self.put_word(p+0x18,20+i as u64);
            self.put_word(p+0x10,30+i as u64);
            if kind==1 { self.put_word(p+0x20,u64::MAX); }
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
    impl Receiver for Fake {
        fn close_ring(&self,kind:u8)->Option<CloseRing>{
            close_ring_identity(0,kind,true,|a|Some(self.word(a) as usize),|a|Some(self.byte(a)))
        }
        fn direct(&self)->Direct {Direct {checked:true,queue:self.word(FRAME_QUEUE) as usize}}
        fn claim_ready(&mut self){self.event("claim",1);}
        fn lock(&mut self){assert!(!self.locked);self.locked=true;self.event("lock",0);}
        fn unlock(&mut self){assert!(self.locked);self.locked=false;self.event("unlock",0);}
        fn pressure_active(&self)->bool{true}
        fn stop_pressure(&mut self){self.event("pressure_stop",u64::from(self.locked));}
        fn slot(&self,_:u32)->Submission{assert!(self.locked);self.record}
        fn credit(&mut self,a:usize,n:u32){assert!(!self.locked);self.event(&format!("credit:{a}"),n as u64);}
        fn execute(&mut self,_:usize,lists:&[usize]){assert!(!self.locked);for &l in lists {self.event("execute",l as u64);}}
        fn retire(&mut self,owner:usize,_:usize){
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
    fn consumer_wrap_retirement_and_distinct_credits() {
        let mut f=Fake::new(record(5));
        for (i,kind,stamp) in [(0,0,0),(1,0,1),(2,1,0),(3,3,0),(4,0,0)] {f.packet(i,kind,stamp);}
        f.put_dword(HEAD,95);f.put_dword(COUNT,1);
        let Receive::Record(args)=receive(&mut f,0) else {panic!("not admitted")};
        assert_eq!(f.dword(HEAD),0);assert_eq!(f.dword(COUNT),0);
        consume(&mut f,args);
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
    fn consumer_handoff_restores_ready_without_popping_or_replaying() {
        let mut f=Fake::new(record(2));
        f.packet(0,0,0);f.packet(1,1,1);
        f.put_dword(HEAD,3);f.put_dword(COUNT,5);
        assert!(matches!(receive(&mut f,0),Receive::Original));
        assert_eq!(f.dword(HEAD),3);assert_eq!(f.dword(COUNT),5);
        assert_eq!(f.events,vec![("claim".into(),1),("lock".into(),0),("unlock".into(),0),
            ("lock".into(),0),("pressure_stop".into(),1),("unlock".into(),0),(format!("credit:{READY}"),1)]);
        f.events.clear(); f.put_dword(COUNT,0);
        assert!(matches!(receive(&mut f,0),Receive::Invalid));
        assert_eq!(f.dword(HEAD),3);
        assert_eq!(f.events,vec![("claim".into(),1),("lock".into(),0),("unlock".into(),0)]);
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
        f.record=stop;f.put_dword(HEAD,7);f.put_dword(COUNT,1);
        assert!(matches!(receive(&mut f,0),Receive::Record(s) if s.queue==0));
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
            f.put_dword(HEAD,3);f.put_dword(COUNT,1);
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
}
