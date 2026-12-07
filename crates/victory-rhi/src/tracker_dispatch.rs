//! Original close-thread packet dispatcher. This replaces the packet-ring
//! orchestration, not the title's semaphore, submission, or pool allocator.
//! Its existing caller owns the packet chain and serializes the dispatcher;
//! a memory probe cannot confer ownership or authorize a second submission.
use super::{
    Mode, Site, StaticTlsInfo, ring_outer::fingerprint,
    shadow::{self, Shadow}, tracker_close::{read, writable},
    tramp::{Jump, ShadowSite},
};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Relaxed, SeqCst}};
mod producer;
mod arena_retire;
mod resolver_owner;
use resolver_owner::{Proof, WalkScope};
pub(super) use resolver_owner::{Phase, after as resolver_after, end as resolver_end,
    scoped as resolver_scoped, step as resolver_step};
use std::rc::Rc;
pub(super) fn install_arena_retire_leaf(base: usize, size: usize) {
    arena_retire::install_leaf(base, size);
}
pub(super) fn install_arena_destroy(base: usize, size: usize) {
    arena_retire::install_destroy(base, size);
}
pub(super) fn shared_arena_retire_installed() -> bool {
    arena_retire::shared_leaf_installed()
}
#[cfg(test)]
pub(crate) use arena_retire::{retire_for_test, serialized_retire_for_test};

const ENTRY: usize = 0x2a42d0;
const RING: usize = 0x75e0e98;
const CREDIT: usize = 0x75e5ed8;
const READ_INDEX: usize = 0x75e5ed0;
const WRITE_INDEX: usize = 0x75e5ed4;
const PENDING: usize = 0x75e5ee0;
const CALLBACK_COUNT: usize = 0x75e5ee4;
const DEPTH: usize = 0x75e6ee8;
const INDEX_CURSOR: usize = 0x75e6ef0;
const INDEX_BASE: usize = 0x75e6ef8;
const SERIAL: usize = RING + 0x30;
const CALLBACKS: usize = RING + 0x5050;
const CALLBACK_ARGS: usize = RING + 0x5850;
const RING_SIZE: u32 = 256;
const PACKET_SIZE: usize = 0x50;
const MAX_CHAIN: usize = 65536;
const ONE_CREDIT: u64 = 1 << 32;
const SERIAL_MASK: u64 = (1 << 56) - 1;
static BASE: AtomicUsize = AtomicUsize::new(0);
static DISPATCH: Shadow = Shadow::new("TRACK_DISPATCH", ShadowSite {
    site: Site {
        name: "TRACK_DISPATCH", rva: ENTRY,
        expected: &[0x41,0x57,0x41,0x56,0x41,0x55,0x41,0x54,0x56,0x57,0x55,0x53],
    },
    insns: &[&[0x41,0x57], &[0x41,0x56], &[0x41,0x55]],
    jump: Jump::Near5,
});
static ALTERNATE: Shadow = Shadow::new("TRACK_DISPATCH_CLASS", ShadowSite {
    site: Site { name: "TRACK_DISPATCH_CLASS", rva: 0x607530,
        expected: &[0x41,0x57,0x41,0x56,0x41,0x55,0x41,0x54,0x56,0x57,0x55,0x53] },
    insns: &[&[0x41,0x57], &[0x41,0x56], &[0x41,0x55]],
    jump: Jump::Near5,
});

thread_local! {
    static PRESSURE_DRAIN_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PRESSURE_TARGET: std::cell::RefCell<Option<super::ring_provenance::PressureTarget>> = const { std::cell::RefCell::new(None) };
    static PRESSURE_CACHE: std::cell::Cell<Option<super::ring_provenance::CachePressureTarget>> = const { std::cell::Cell::new(None) };
    static ORIGINAL_CHAIN_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// If the dispatch receipt was refused, the original dispatcher must
// also reach its original A/B resolver leaves even when their separate
// replacement switches are on. Recursive native dispatch inherits it.
struct OriginalChainScope(bool);
impl OriginalChainScope {
    fn enter() -> Self { Self(ORIGINAL_CHAIN_SCOPE.with(|scope| scope.replace(true))) }
}
impl Drop for OriginalChainScope {
    fn drop(&mut self) { ORIGINAL_CHAIN_SCOPE.with(|scope| scope.set(self.0)); }
}
pub(super) fn original_chain_scope() -> bool { ORIGINAL_CHAIN_SCOPE.with(|scope| scope.get()) }

struct PressureDrainScope(bool,Option<super::ring_provenance::PressureTarget>,
    Option<Option<super::ring_provenance::CachePressureTarget>>);
impl PressureDrainScope {
    fn enter(drained: bool) -> Self {
        Self::with_target(drained,None,None)
    }
    fn with_target(drained: bool,target: Option<super::ring_provenance::PressureTarget>,
        cache:Option<super::ring_provenance::CachePressureTarget>) -> Self {
        let prior=PRESSURE_TARGET.with(|scope| {
            let mut scope=scope.borrow_mut();
            if drained { std::mem::replace(&mut *scope,target) } else { scope.clone() }
        });
        // A nested no-op scope must not restore a consumed cache target.
        let prior_cache=drained.then(||PRESSURE_CACHE.with(|scope|scope.replace(cache)));
        Self(PRESSURE_DRAIN_SCOPE.with(|scope| {
            let prior = scope.get();
            scope.set(prior || drained);
            prior
        }),prior,prior_cache)
    }
}
impl Drop for PressureDrainScope {
    fn drop(&mut self) {
        PRESSURE_DRAIN_SCOPE.with(|scope| scope.set(self.0));
        PRESSURE_TARGET.with(|scope| *scope.borrow_mut()=self.1.take());
        if let Some(prior)=self.2.take() {PRESSURE_CACHE.with(|scope|scope.set(prior));}
    }
}
pub(super) fn pressure_drain_in_scope(class: super::ring_provenance::PoolClass) -> bool {
    class == super::ring_provenance::PoolClass::Graphics && PRESSURE_DRAIN_SCOPE.with(|scope| scope.get())
}
pub(super) fn pressure_target() -> Option<super::ring_provenance::PressureTarget> {
    PRESSURE_TARGET.with(|scope| scope.borrow().clone())
}
pub(super) fn take_cache_pressure(list:usize)->Option<super::ring_provenance::CachePressureTarget> {
    PRESSURE_CACHE.with(|scope| {
        let target=scope.get().filter(|target|target.list==list)?;
        scope.set(None);
        Some(target)
    })
}

trait Host {
    fn base(&self) -> usize;
    fn byte(&self, at: usize) -> u8;
    fn dword(&self, at: usize) -> u32;
    fn word(&self, at: usize) -> u64;
    fn put_byte(&mut self, at: usize, value: u8);
    fn put_dword(&mut self, at: usize, value: u32);
    fn put_word(&mut self, at: usize, value: u64);
    fn copy_packet(&mut self, source: usize, destination: usize);
    fn credit(&self) -> u64;
    fn take(&mut self, expected: u64) -> Result<(), u64>;
    fn wait_credit(&mut self, observed: &mut u64) -> bool;
    fn pause(&mut self) { std::hint::spin_loop(); }
    fn flush(&mut self);
    fn resolve(&mut self, head: usize);
    fn resolve_with_pressure(&mut self, head: usize, _eligible: bool,
        _index: usize, _packet: usize) -> Result<(), &'static str> {
        self.resolve(head);
        Ok(())
    }
    fn publish(&mut self, head: usize, index: usize);
    fn stamp(&mut self, owner: usize) -> u32;
    fn attach(&mut self, owner: usize, retirement: usize, serial: u64);
    fn invoke(&mut self, callback: usize, arg: usize);
    fn release(&mut self, root: usize);
    fn verify_packet(&self, _index: usize, _packet: usize, _phase: Phase) -> bool { true }
    fn verify_root(&self) -> bool { true }
}

fn has_credit(value: u64) -> bool {
    // The original treats the upper credit count as signed. A waiter
    // deficit is not a large positive number of available slots.
    value as i64 >= ONE_CREDIT as i64
}

fn acquire(host: &mut impl Host) {
    let mut observed = host.credit();
    while has_credit(observed) {
        match host.take(observed) {
            Ok(()) => return,
            Err(now) => observed = now,
        }
    }
    // Releasing submitted ring entries and waiting on the original
    // semaphore are distinct operations. Only a successful CAS or the
    // original credit-acquire helper can grant the next ring slot.
    host.flush();
    let spins = ((host.credit() as u32 >> 7) & 0x00ff_ffff) as usize;
    observed = host.credit();
    for _ in 0..spins {
        if has_credit(observed) {
            match host.take(observed) {
                Ok(()) => return,
                Err(now) => observed = now,
            }
        } else {
            host.pause();
            observed = host.credit();
        }
    }
    observed = host.credit();
    loop {
        if has_credit(observed) {
            match host.take(observed) {
                Ok(()) => return,
                Err(_) => observed = host.credit(),
            }
        } else if host.wait_credit(&mut observed) {
            return;
        }
    }
}

fn dispatch(host: &mut impl Host, root: usize) -> Result<(), &'static str> {
    let base = host.base();
    let depth = host.byte(base + DEPTH);
    host.put_byte(base + DEPTH, depth.wrapping_add(1));
    let mut index_node = host.word(root + 0x28) as usize;
    if index_node != 0 {
        let mut cursor = host.word(base + INDEX_CURSOR) as usize;
        let first = host.word(base + INDEX_BASE) as u32;
        while index_node != 0 {
            let id = host.dword(index_node + 0x50).wrapping_sub(first) >> 3;
            host.put_byte(cursor, id as u8);
            cursor += 1;
            index_node = host.word(index_node + 0x28) as usize;
        }
        host.put_word(base + INDEX_CURSOR, cursor as u64);
    }
    let mut packet = host.word(root + 0x58) as usize;
    let mut prior_flags = 0u8;
    let mut index = 0;
    while packet != 0 {
        if !host.verify_packet(index, packet, Phase::Packet) {
            return Err("packet occurrence changed before dispatch");
        }
        let flags = host.byte(packet + 1);
        let kind = host.byte(packet);
        if prior_flags & 1 != 0 && flags & 1 == 0 {
            host.flush();
        }
        if depth == 0 {
            // May recursively dispatch a fix-up list; it must appear before
            // the packet that needs it. Re-read ring state after this call.
            if !host.verify_packet(index, packet, Phase::Resolve) {
                return Err("first-use chain owner changed before resolve");
            }
            let head = host.word(packet + 0x50) as usize;
            host.resolve_with_pressure(head, head != 0 && kind == 0 && (prior_flags | flags) & 1 == 0,
                index, packet)?;
        }
        if !host.verify_packet(index, packet, Phase::Packet) {
            return Err("packet occurrence changed during resolve");
        }
        acquire(host);
        if !host.verify_packet(index, packet, Phase::Packet) {
            return Err("packet occurrence changed while acquiring credit");
        }
        let owner = host.word(packet + 0x60) as usize;
        let stamp = host.stamp(owner);
        if !host.verify_packet(index, packet, Phase::Packet) {
            return Err("packet occurrence changed during owner stamp");
        }
        let retirement = host.word(packet + 0x68) as usize;
        let serial = host.word(base + SERIAL) & SERIAL_MASK;
        host.attach(owner, retirement, serial);
        if !host.verify_packet(index, packet, Phase::Packet) {
            return Err("packet occurrence changed during attachment");
        }
        if !host.verify_packet(index, packet, Phase::Publish) {
            return Err("final-state chain owner changed before enqueue");
        }
        let slot = host.dword(base + WRITE_INDEX);
        let dest = base + RING + 0x38 + slot as usize * PACKET_SIZE;
        host.copy_packet(packet, dest);
        if kind == 0 {
            host.put_word(dest + 0x20, serial);
        }
        if kind <= 1 {
            host.put_byte(dest + 0x28, stamp as u8);
        }
        let next = slot.wrapping_add(1);
        host.put_dword(base + WRITE_INDEX, if next >= RING_SIZE { 0 } else { next });
        host.put_byte(base + PENDING, 1);
        // Publication happens only after the slot is visible, preserving
        // final usage ordering for the next packet and nested resolver.
        if !host.verify_packet(index, packet, Phase::Publish) {
            return Err("final-state chain owner changed before publication");
        }
        host.publish(host.word(packet + 0x58) as usize, index);
        if !host.verify_packet(index, packet, Phase::Packet) {
            return Err("packet occurrence changed during publication");
        }
        packet = host.word(packet + 0x70) as usize;
        index += 1;
        prior_flags = flags;
    }
    let write = host.dword(base + WRITE_INDEX);
    let read = host.dword(base + READ_INDEX);
    let occupancy = write.wrapping_sub(read).wrapping_add(if write < read { RING_SIZE } else { 0 });
    let flush = prior_flags & 1 != 0 || occupancy >= 32;
    if !host.verify_root() { return Err("root occurrence changed before callback"); }
    let callback = host.word(root + 0x18) as usize;
    if callback != 0 {
        let arg = host.word(root + 0x20) as usize;
        let count = host.dword(base + CALLBACK_COUNT);
        if count >= RING_SIZE {
            host.flush();
            if !host.verify_root() { return Err("root occurrence changed during callback flush"); }
            host.invoke(callback, arg);
            if !host.verify_root() { return Err("root occurrence changed during callback"); }
            host.release(root);
            host.put_byte(base + DEPTH, host.byte(base + DEPTH).wrapping_sub(1));
            return Ok(());
        }
        host.put_word(base + CALLBACKS + count as usize * 8, callback as u64);
        host.put_word(base + CALLBACK_ARGS + count as usize * 8, arg as u64);
        host.put_dword(base + CALLBACK_COUNT, count + 1);
    }
    if flush { host.flush(); }
    if !host.verify_root() { return Err("root occurrence changed before release"); }
    host.release(root);
    host.put_byte(base + DEPTH, host.byte(base + DEPTH).wrapping_sub(1));
    Ok(())
}

// All live access goes through the existing title-owned objects. No Rust
// borrow of an object is kept across a helper that may re-enter dispatch.
// The selected class path is already resolved by the caller. It does not
// run the graphics depth/index/callback protocol a second time.
fn dispatch_class(host: &mut impl Host, ring: usize, root: usize, class:u8) {
    let mut packet = host.word(root+0x58) as usize;
    while packet!=0 {
        let kind=host.byte(packet);
        acquire(host);
        let owner=host.word(packet+0x60) as usize;
        let stamp=host.stamp(owner);
        let retirement=host.word(packet+0x68) as usize;
        let serial=(host.word(ring+0x30)&SERIAL_MASK)|(u64::from(class)<<56);
        host.attach(owner,retirement,serial);
        let slot=host.dword(ring+0x503c);
        let dest=ring+0x38+slot as usize*PACKET_SIZE;
        host.copy_packet(packet,dest);
        if kind==0 {host.put_word(dest+0x20,serial);}
        if kind<=1 {host.put_byte(dest+0x28,stamp as u8);}
        host.put_dword(ring+0x503c,if slot+1>=RING_SIZE {0} else {slot+1});
        host.put_byte(ring+0x5048,1);
        packet=host.word(packet+0x70) as usize;
    }
    host.release(root);
}

struct Live(usize,usize,u8,Option<Rc<Proof>>);
impl Live {
    fn get<T: Copy>(&self, at: usize) -> T {
        unsafe { (at as *const T).read_unaligned() }
    }
    fn put<T>(&mut self, at: usize, value: T) {
        unsafe { (at as *mut T).write_unaligned(value) };
    }
    fn credit_ptr(&self) -> *const AtomicU64 {
        (self.1 + 0x5040) as *const AtomicU64
    }
}
impl Host for Live {
    fn verify_packet(&self, index: usize, packet: usize, phase: Phase) -> bool {
        self.3.as_ref().is_none_or(|proof| proof.current(self.0, index, packet, phase))
    }
    fn verify_root(&self) -> bool {
        self.3.as_ref().is_none_or(|proof| proof.root_current())
    }
    fn base(&self) -> usize { self.0 }
    fn byte(&self, at: usize) -> u8 { self.get(at) }
    fn dword(&self, at: usize) -> u32 { self.get(at) }
    fn word(&self, at: usize) -> u64 { self.get(at) }
    fn put_byte(&mut self, at: usize, value: u8) { self.put(at, value) }
    fn put_dword(&mut self, at: usize, value: u32) { self.put(at, value) }
    fn put_word(&mut self, at: usize, value: u64) { self.put(at, value) }
    fn copy_packet(&mut self, source: usize, destination: usize) {
        let packet = self.get::<[u8; PACKET_SIZE]>(source);
        self.put(destination, packet);
    }
    fn credit(&self) -> u64 { unsafe { (&*self.credit_ptr()).load(SeqCst) } }
    fn take(&mut self, expected: u64) -> Result<(), u64> {
        unsafe { (&*self.credit_ptr()).compare_exchange(expected, expected.wrapping_sub(ONE_CREDIT), SeqCst, SeqCst) }.map(|_| ())
    }
    fn wait_credit(&mut self, observed: &mut u64) -> bool {
        let f: extern "win64" fn(usize, u32, *mut u64) -> u8 = unsafe { std::mem::transmute(self.0 + 0x6180) };
        f(self.1 + 0x5040, 1, observed) != 0
    }
    fn flush(&mut self) {
        let f: extern "win64" fn(usize, *mut u64) = unsafe { std::mem::transmute(self.0 + 0x50bb280) };
        let mut result = 0;
        f(self.1, &mut result);
    }
    fn resolve(&mut self, head: usize) {
        let f: extern "win64" fn(usize) = unsafe { std::mem::transmute(self.0 + 0x2474f80) };
        f(head);
    }
    fn resolve_with_pressure(&mut self, head: usize, eligible: bool,
        index: usize, packet: usize) -> Result<(), &'static str> {
        use super::ring_provenance::{self as provenance, PoolClass, PoolHead};
        let (drained,target,cache) = if eligible && provenance::bounded_landing_progress_enabled() {
            let pool=provenance::pool_head(PoolClass::Graphics);
            let empty=pool==PoolHead::Empty;
            let cache=if pool!=PoolHead::Unknown {
                provenance::cache_pressure_for_resolver(self.0)
            } else {None};
            if empty || cache.is_some() {
                super::tracker_submit::try_pressure_drain(self.0,self.1,empty,cache)
            } else {(false,None,None)}
        } else { (false,None,None) };
        let _scope = PressureDrainScope::with_target(drained,target,cache);
        if !self.verify_packet(index, packet, Phase::Resolve) {
            return Err("first-use chain owner changed during pressure progress");
        }
        let _walk = WalkScope::enter(self.3.as_ref(), index, Phase::Resolve);
        self.resolve(head);
        Ok(())
    }
    fn publish(&mut self, head: usize, index: usize) {
        let _walk = WalkScope::enter(self.3.as_ref(), index, Phase::Publish);
        let f: extern "win64" fn(usize) = unsafe { std::mem::transmute(self.0 + 0x4da9930) };
        f(head);
    }
    fn stamp(&mut self, owner: usize) -> u32 {
        let f: extern "win64" fn(u8, usize) -> u32 = unsafe { std::mem::transmute(self.0 + 0x55ac580) };
        f(self.2, owner)
    }
    fn attach(&mut self, owner: usize, retirement: usize, serial: u64) {
        let f: extern "win64" fn(u32, usize, usize, u64) = unsafe { std::mem::transmute(self.0 + 0x24749d0) };
        f(u32::from(self.2), owner, retirement, serial);
    }
    fn invoke(&mut self, callback: usize, arg: usize) {
        let f: extern "win64" fn(usize) = unsafe { std::mem::transmute(callback) };
        f(arg);
    }
    fn release(&mut self, root: usize) {
        let pool = self.word(root) as usize;
        let token = self.word(root + 8);
        if arena_retire::try_live(self.0, root, pool, token) { return; }
        let f: extern "win64" fn(usize, u64) = unsafe { std::mem::transmute(self.0 + 0x55ac400) };
        f(pool, token);
    }
}

fn chain_count(mut node: usize, next: usize, extent: usize) -> Option<usize> {
    let mut count = 0;
    while node != 0 {
        if count >= MAX_CHAIN { return None; }
        // Probe both ends and the link; the original caller must own the
        // full live object. Reject an overflow before computing addresses.
        read::<u8>(node)?;
        read::<u8>(node.checked_add(extent - 1)?)?;
        node = read(node.checked_add(next)?)?;
        count += 1;
    }
    Some(count)
}

fn preflight(base: usize, root: usize) -> Option<Option<Proof>> {
    read::<[u8; 0x60]>(root)?;
    let pool: usize = read(root)?;
    if pool == 0 || !writable(base + RING, 0x6050) ||
        !writable(base + DEPTH, 24) || (base + CREDIT) & 7 != 0 {
        return None;
    }
    if read::<u32>(base + READ_INDEX)? >= RING_SIZE || read::<u32>(base + WRITE_INDEX)? >= RING_SIZE {
        return None;
    }
    let count = chain_count(read(root + 0x28)?, 0x28, 0x54)?;
    if count > 0 {
        let cursor: usize = read(base + INDEX_CURSOR)?;
        if !writable(cursor, count) { return None; }
        read::<u64>(base + INDEX_BASE)?;
    }
    let count = chain_count(read(root + 0x58)?, 0x70, 0x78)?;
    Proof::admit(base, root, count, || Some(read::<u8>(base+DEPTH)? == 0
        && read::<u8>(base+super::tracker_resolve::FIXUP_PENDING)? == 1))
}

extern "win64" fn replace(root: usize) {
    let base = BASE.load(Relaxed);
    DISPATCH.stats.calls.fetch_add(1, Relaxed);
    let proof = if original_chain_scope() { None } else { preflight(base, root) };
    let Some(proof) = proof else {
        DISPATCH.stats.skip();
        let original: extern "win64" fn(usize) = unsafe { std::mem::transmute(DISPATCH.original()) };
        let _scope = OriginalChainScope::enter();
        original(root);
        return;
    };
    if let Err(reason) = dispatch(&mut Live(base,base+RING,0,proof.map(Rc::new)), root) {
        // A recursive fix-up or credit acquisition may already have
        // committed work. Never replay the original dispatcher here.
        eprintln!("VIctory: TRACK_DISPATCH stopped: {reason}");
        std::process::abort();
    }
    DISPATCH.stats.matches.fetch_add(1, Relaxed);
}

fn class_preflight(base:usize,ring:usize,root:usize)->Option<u8>{
    let class=read::<u8>(ring.checked_add(8)?)?;
    if super::tracker_submit::live_close_ring(base,class)?.at!=ring {return None;}
    read::<[u8;0x60]>(root)?;
    if read::<usize>(root)?==0 || read::<u32>(ring+0x5038)?>=RING_SIZE
        || read::<u32>(ring+0x503c)?>=RING_SIZE {return None;}
    chain_count(read(root+0x58)?,0x70,0x78)?;
    Some(class)
}
extern "win64" fn replace_class(ring:usize,root:usize){
    let base=BASE.load(Relaxed);
    ALTERNATE.stats.calls.fetch_add(1,Relaxed);
    if let Some(class)=class_preflight(base,ring,root){
        dispatch_class(&mut Live(base,ring,class,None),ring,root,class);
        ALTERNATE.stats.matches.fetch_add(1,Relaxed);
    } else {
        ALTERNATE.stats.skip();
        let original:extern "win64" fn(usize,usize)=unsafe{std::mem::transmute(ALTERNATE.original())};
        original(ring,root);
    }
}

fn matches(base: usize, size: usize, rva: usize, len: usize, hash: u64) -> bool {
    rva.checked_add(len).is_some_and(|end| end <= size)
        && fingerprint(unsafe { std::slice::from_raw_parts((base + rva) as *const u8, len) }) == hash
}

// The slow credit helper's R8 static TLS load is relocated by the loader.
// Validate its complete mapped fingerprint after proving the thunk target.
pub(super) fn wait_fingerprint(base: usize, size: usize, tls: StaticTlsInfo) -> bool {
    if tls.index_rva != 0x6e08b2c || size < 0x6180 + 0x141 { return false; }
    let Some(mut code) = read::<[u8; 0x141]>(base + 0x6180) else { return false; };
    let orig = [0x65,0x4c,0x8b,0x04,0x25,0x58,0,0,0];
    let offset = 0x1a;
    let load = &mut code[offset..offset+9];
    if tls.index == 0 {
        if load != orig { return false; }
    } else {
        if load[0] != 0xe8 || load[5..] != [0x0f,0x1f,0x40,0] { return false; }
        let rel = i32::from_le_bytes(load[1..5].try_into().unwrap());
        let Some(target) = (base + 0x6180 + offset + 5).checked_add_signed(rel as isize) else { return false; };
        let Some(disp) = tls.index.checked_mul(8) else { return false; };
        let mut thunk = [0u8;17];
        thunk[..9].copy_from_slice(&orig);
        thunk[9..12].copy_from_slice(&[0x4d,0x8d,0x80]);
        thunk[12..16].copy_from_slice(&disp.to_le_bytes());
        thunk[16] = 0xc3;
        if read::<[u8;17]>(target) != Some(thunk) { return false; }
        load.copy_from_slice(&orig);
    }
    fingerprint(&code) == 0x9d7536764f7c13b3
}

pub(super) fn install(base: usize, size: usize, tls: Option<StaticTlsInfo>) {
    if Mode::of(DISPATCH.name) != Mode::On { return; }
    if base == 0 || base.checked_add(size).is_none() || size < INDEX_BASE + 8 ||
        ![
            (ENTRY, 0x2de, 0x5dd91448706ccd70),
            (0x50bb280, 0x16a, 0xcb888e3481fc2e39),
            (0x55ac580, 0x95, 0x9b8695590a097c5a),
            (0x24749d0, 0xba, 0xcee13c6b7ee44e7c),
            (0x55ac400, 0x177, 0xac0222cde9ad52c1),
        ].into_iter().all(|(a,n,h)| matches(base,size,a,n,h)) ||
        !tls.is_some_and(|t| wait_fingerprint(base,size,t)) {
        eprintln!("VIctory: TRACK_DISPATCH original retained (dispatcher or helper mismatch)");
        return;
    }
    BASE.store(base, Relaxed);
    arena_retire::configure(base, size);
    let _ = shadow::install_replacement(base,size,&DISPATCH,replace as *const () as usize);
    if super::tracker_submit::check_close_rings(base,size) &&
        [(0x607530,0x1f8,0xc2cf6fa6e95eefca),(0x5335cc0,0x33,0x50d53390de6b4cc7),
        (0x133150,0x94,0x2b9e3a5080b969a3)].into_iter().all(|(a,n,h)|matches(base,size,a,n,h)){
        let _=shadow::install_replacement(base,size,&ALTERNATE,replace_class as *const () as usize);
    } else {eprintln!("VIctory: class dispatcher original retained (lifetime or caller mismatch)");}
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    DISPATCH.stats.installed.load(Relaxed).then(|| format!(
        "TRACK_DISPATCH replaced={} fallback={}; class dispatcher installed={} replaced={} fallback={}; graphics packet producer installed={} replaced={} fallback={}; compute packet producer installed={} replaced={} fallback={}",
        DISPATCH.stats.matches.load(Relaxed), DISPATCH.stats.skipped.load(Relaxed),
        ALTERNATE.stats.installed.load(Relaxed),ALTERNATE.stats.matches.load(Relaxed),ALTERNATE.stats.skipped.load(Relaxed),
        producer::PRODUCER.stats.installed.load(Relaxed), producer::PRODUCER.stats.matches.load(Relaxed),
        producer::PRODUCER.stats.skipped.load(Relaxed),
        producer::COMPUTE_PRODUCER.stats.installed.load(Relaxed), producer::COMPUTE_PRODUCER.stats.matches.load(Relaxed),
        producer::COMPUTE_PRODUCER.stats.skipped.load(Relaxed)))
        .map(|s| match arena_retire::summary() { Some(a) => s + "; " + &a, None => s })
}

// The ring lazy publisher verifies the original sideband helper's bytes.
// Install its coordinated replacement after all original fingerprints have
// been checked, before any title thread starts.
pub(super) fn install_producer(base:usize,size:usize) { producer::install(base,size); }

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    #[derive(Default)]
    struct Fake { data: BTreeMap<usize,u8>, credits: u64, trace: Vec<(&'static str,u64)>, fail_cas: bool, pressure_probe: bool, reject_publication: bool,
        root_receipt: Option<(usize,u64)>, rebind_on: Option<&'static str>,
        late_callback: Option<(&'static str,usize,usize)>, invoked_arg: Option<usize> }
    impl Fake {
        fn callback_event(&mut self, event:&'static str) {
            if let Some((root,token))=self.root_receipt {
                if self.rebind_on==Some(event) {self.put_word(root+8,token.wrapping_add(1));}
                if let Some((when,callback,arg))=self.late_callback {
                    if when==event {
                        self.put_word(root+0x18,callback as u64);
                        self.put_word(root+0x20,arg as u64);
                    }
                }
            }
        }
    }
    impl Host for Fake {
        fn base(&self) -> usize { 0 }
        fn byte(&self, at: usize) -> u8 { *self.data.get(&at).unwrap_or(&0) }
        fn dword(&self, at: usize) -> u32 { u32::from_le_bytes(std::array::from_fn(|i| self.byte(at+i))) }
        fn word(&self, at: usize) -> u64 { u64::from_le_bytes(std::array::from_fn(|i| self.byte(at+i))) }
        fn put_byte(&mut self, at: usize, v: u8) { self.data.insert(at,v); }
        fn put_dword(&mut self, at: usize, v: u32) { for (i,b) in v.to_le_bytes().into_iter().enumerate() { self.put_byte(at+i,b); } }
        fn put_word(&mut self, at: usize, v: u64) { for (i,b) in v.to_le_bytes().into_iter().enumerate() { self.put_byte(at+i,b); } }
        fn copy_packet(&mut self, src: usize, dst: usize) {
            let bytes: [u8; PACKET_SIZE] = std::array::from_fn(|i| self.byte(src+i));
            for (i,b) in bytes.into_iter().enumerate() { self.put_byte(dst+i,b); }
            self.trace.push(("copy",src as u64));
        }
        fn credit(&self) -> u64 { self.credits }
        fn take(&mut self, expected: u64) -> Result<(),u64> {
            if self.fail_cas { self.fail_cas=false; self.credits=0; return Err(0); }
            if expected!=self.credits { return Err(self.credits); }
            self.credits-=ONE_CREDIT;
            self.trace.push(("credit",1)); Ok(())
        }
        fn wait_credit(&mut self, _: &mut u64) -> bool { self.trace.push(("wait",1)); true }
        fn flush(&mut self) { self.trace.push(("flush",0)); self.callback_event("flush"); }
        fn resolve(&mut self, n: usize) { self.trace.push(("resolve",n as u64)); self.callback_event("resolve"); }
        fn resolve_with_pressure(&mut self, n: usize, eligible: bool,
            _index: usize, _packet: usize) -> Result<(), &'static str> {
            if eligible && self.pressure_probe { self.trace.push(("pressure_probe",n as u64)); }
            self.resolve(n);
            Ok(())
        }
        fn publish(&mut self, n: usize, _index: usize) { self.trace.push(("publish",n as u64)); assert_eq!(self.byte(PENDING),1); }
        fn stamp(&mut self, n: usize) -> u32 { self.trace.push(("stamp",n as u64)); 0x1234 }
        fn attach(&mut self, _: usize, n: usize, serial: u64) { self.trace.push(("attach",n as u64)); self.put_word(0x900,serial); }
        fn invoke(&mut self, n: usize, arg: usize) { self.trace.push(("invoke",n as u64)); self.invoked_arg=Some(arg); self.callback_event("invoke"); }
        fn release(&mut self, root: usize) { self.trace.push(("release",self.word(root))); }
        fn verify_packet(&self, _index: usize, _packet: usize, phase: Phase) -> bool {
            self.verify_root() && !(self.reject_publication && matches!(phase, Phase::Publish) && self.byte(PENDING) == 1)
        }
        fn verify_root(&self)->bool {self.root_receipt.is_none_or(|(root,token)|self.word(root+8)==token)}
    }
    #[test]
    fn b178_pressure_probe_only_precedes_outer_unflagged_resolver() {
        for (depth,kind,flags,head,expected) in [(0,0,0,7,true),(1,0,0,7,false),
            (0,1,0,7,false),(0,0,1,7,false),(0,0,0,0,false)] {
            let mut f=Fake{credits:ONE_CREDIT,pressure_probe:true,..Fake::default()};
            f.put_byte(DEPTH,depth);f.put_word(0x1000+0x58,0x2000);
            f.put_byte(0x2000,kind);f.put_byte(0x2001,flags);f.put_word(0x2050,head);
            dispatch(&mut f,0x1000).unwrap();
            assert_eq!(f.trace.iter().any(|x|x.0=="pressure_probe"),expected);
            if expected { assert_eq!(&f.trace[..3],&[("pressure_probe",7),("resolve",7),("credit",1)]); }
        }
        use super::super::ring_provenance::PoolClass;
        assert!(!pressure_drain_in_scope(PoolClass::Graphics));
        {
            let _scope=PressureDrainScope::enter(true);
            assert!(pressure_drain_in_scope(PoolClass::Graphics));
            assert!(!pressure_drain_in_scope(PoolClass::Compute));
            let _nested=PressureDrainScope::enter(false);
            assert!(pressure_drain_in_scope(PoolClass::Graphics));
        }
        assert!(!pressure_drain_in_scope(PoolClass::Graphics));
    }
    #[test]
    fn b185_cache_pressure_scope_is_one_shot_and_list_exact() {
        use super::super::ring_provenance::CachePressureTarget;
        let target=CachePressureTarget::fixture(0x2000);
        assert!(take_cache_pressure(target.list).is_none());
        {
            let _scope=PressureDrainScope::with_target(true,None,Some(target));
            assert!(take_cache_pressure(target.list+8).is_none());
            {
                let _nested=PressureDrainScope::enter(false);
                assert_eq!(take_cache_pressure(target.list),Some(target));
            }
            assert!(take_cache_pressure(target.list).is_none());
        }
        assert!(take_cache_pressure(target.list).is_none());
        {
            let _scope=PressureDrainScope::with_target(false,None,Some(target));
            assert!(take_cache_pressure(target.list).is_none());
        }
    }
    #[test]
    fn dispatcher_resolves_before_credit_and_publishes_after_enqueue() {
        let mut f=Fake {credits:2*ONE_CREDIT,..Fake::default()};
        let root=0x1000; let a=0x2000; let b=0x3000;
        f.put_word(root,0x99); f.put_word(root+0x58,a as u64);
        f.put_word(root+0x18,0x88); f.put_word(root+0x20,0x77);
        f.put_byte(a+1,1); f.put_word(a+0x50,11); f.put_word(a+0x58,12);
        f.put_word(a+0x60,13); f.put_word(a+0x68,14); f.put_word(a+0x70,b as u64);
        f.put_byte(b,1); f.put_word(b+0x50,21); f.put_word(b+0x58,22);
        f.put_word(b+0x60,23); f.put_word(b+0x68,24);
        f.put_dword(READ_INDEX,255); f.put_dword(WRITE_INDEX,255);
        f.put_word(SERIAL,0xff00_0000_0000_0042);
        dispatch(&mut f,root).unwrap();
        assert_eq!(f.trace,vec![("resolve",11),("credit",1),("stamp",13),("attach",14),("copy",a as u64),("publish",12),
                               ("flush",0),("resolve",21),("credit",1),("stamp",23),("attach",24),("copy",b as u64),("publish",22),("release",0x99)]);
        assert_eq!(f.dword(WRITE_INDEX),1);
        assert_eq!(f.word(RING+0x38+255*PACKET_SIZE+0x20),0x42);
        assert_eq!(f.byte(RING+0x38+0x28),0x34);
        assert_eq!(f.word(CALLBACKS),0x88); assert_eq!(f.word(CALLBACK_ARGS),0x77);
        assert_eq!(f.byte(DEPTH),0);
    }
    #[test]
    fn b193_dispatcher_refuses_rebound_final_state_after_enqueue_without_replay_or_release() {
        let mut f = Fake { credits: 2 * ONE_CREDIT, reject_publication: true, ..Fake::default() };
        let root = 0x1000;
        let packet = 0x2000;
        f.put_word(root + 0x58, packet as u64);
        f.put_word(packet + 0x50, 11);
        f.put_word(packet + 0x58, 12);
        f.put_word(packet + 0x60, 13);
        f.put_word(packet + 0x68, 14);
        f.put_word(packet + 0x70, 0x3000);
        assert_eq!(dispatch(&mut f, root), Err("final-state chain owner changed before publication"));
        assert_eq!(f.trace, [("resolve", 11), ("credit", 1), ("stamp", 13), ("attach", 14), ("copy", packet as u64)]);
        assert_eq!(f.dword(WRITE_INDEX), 1);
        assert_eq!(f.credits, ONE_CREDIT);
    }
    #[test]
    fn dispatcher_nested_skip_and_callback_overflow_use_original_helpers() {
        let mut f=Fake {credits:ONE_CREDIT,..Fake::default()};
        f.put_byte(DEPTH,1); f.put_word(0x1000,0x99);
        f.put_word(0x1000+0x58,0x2000); f.put_word(0x1000+0x18,0x88);
        f.put_dword(CALLBACK_COUNT,256);
        dispatch(&mut f,0x1000).unwrap();
        assert!(!f.trace.iter().any(|x| x.0=="resolve"));
        assert_eq!(&f.trace[f.trace.len()-3..],&[("flush",0),("invoke",0x88),("release",0x99)]);
        assert_eq!(f.byte(DEPTH),1);
    }
    #[test]
    fn b207_dispatcher_checks_admitted_root_after_pending_resolve_and_callback_flush() {
        let root=0x1000;
        let packet=0x2000;
        for (event,overflow,error) in [
            ("resolve",true,"packet occurrence changed during resolve"),
            ("flush",true,"root occurrence changed during callback flush"),
            ("invoke",true,"root occurrence changed during callback"),
            ("flush",false,"root occurrence changed before release"),
        ] {
            let mut f=Fake{credits:ONE_CREDIT,root_receipt:Some((root,7)),rebind_on:Some(event),..Fake::default()};
            f.put_word(root,0x99); f.put_word(root+8,7);
            f.put_word(root+0x58,packet as u64);
            f.put_word(root+0x18,0x88); f.put_word(root+0x20,0x77);
            f.put_byte(packet+1,1);
            if overflow {f.put_dword(CALLBACK_COUNT,RING_SIZE);}
            assert_eq!(dispatch(&mut f,root),Err(error));
            assert!(!f.trace.iter().any(|e|e.0=="release"));
            assert_eq!(f.trace.iter().any(|e|e.0=="invoke"),event=="invoke");
            assert_eq!(f.dword(WRITE_INDEX),if event=="resolve" {0} else {1});
        }
        // The resolver may legitimately change fields which are read
        // later. The overflow callback's already-loaded arguments, on
        // the other hand, must survive its original preceding flush.
        for when in ["resolve","flush"] {
            let mut f=Fake{credits:ONE_CREDIT,root_receipt:Some((root,7)),
                late_callback:Some((when,0x55,0x44)),..Fake::default()};
            f.put_word(root,0x99); f.put_word(root+8,7);
            f.put_word(root+0x58,packet as u64);
            f.put_word(root+0x18,0x88); f.put_word(root+0x20,0x77);
            f.put_dword(CALLBACK_COUNT,RING_SIZE);
            dispatch(&mut f,root).unwrap();
            let (callback,arg)=if when=="resolve" {(0x55,0x44)} else {(0x88,0x77)};
            assert_eq!(f.invoked_arg,Some(arg));
            assert_eq!(&f.trace[f.trace.len()-3..],&[("flush",0),("invoke",callback),("release",0x99)]);
        }
    }
    #[test]
    fn dispatcher_credit_loss_requires_real_wait_not_fabricated_slot() {
        let mut f=Fake {credits:ONE_CREDIT,fail_cas:true,..Fake::default()};
        acquire(&mut f);
        assert_eq!(f.trace,vec![("flush",0),("wait",1)]);
        assert!(!has_credit(u64::MAX));
    }
    #[test]
    fn dispatcher_index_chain_and_empty_packet_callback_flush() {
        let mut f=Fake::default();
        f.put_word(0x1000,0x99); f.put_word(0x1000+0x28,0x2000);
        f.put_word(0x2000+0x28,0x3000); f.put_dword(0x2000+0x50,0x108);
        f.put_dword(0x3000+0x50,0x120); f.put_word(INDEX_BASE,0x100);
        f.put_word(INDEX_CURSOR,0x4000); f.put_dword(WRITE_INDEX,32);
        dispatch(&mut f,0x1000).unwrap();
        assert_eq!(f.byte(0x4000),1); assert_eq!(f.byte(0x4001),4);
        assert_eq!(f.word(INDEX_CURSOR),0x4002);
        assert_eq!(f.trace,vec![("flush",0),("release",0x99)]);
    }
    #[test]
    fn class_dispatch_preserves_tagged_serial_and_skips_graphics_fixups(){
        let mut f=Fake{credits:2*ONE_CREDIT,..Fake::default()};
        let ring=0x100000;let root=0x1000;let a=0x2000;let b=0x3000;
        f.put_word(root,99);f.put_word(root+0x58,a as u64);
        f.put_word(root+0x18,88);f.put_word(root+0x28,77);
        f.put_word(a+0x60,13);f.put_word(a+0x68,14);f.put_word(a+0x70,b as u64);
        f.put_byte(b,1);f.put_word(b+0x20,u64::MAX);f.put_word(b+0x60,23);f.put_word(b+0x68,24);
        f.put_word(ring+0x30,42);f.put_dword(ring+0x503c,255);
        dispatch_class(&mut f,ring,root,2);
        let tagged=(2u64<<56)|42;
        assert_eq!(f.word(ring+0x38+255*PACKET_SIZE+0x20),tagged);
        assert_eq!(f.word(0x900),tagged);assert_eq!(f.word(ring+0x38+0x20),u64::MAX);
        assert_eq!(f.dword(ring+0x503c),1);assert_eq!(f.byte(ring+0x5048),1);
        assert_eq!(f.trace,[("credit",1),("stamp",13),("attach",14),("copy",a as u64),
            ("credit",1),("stamp",23),("attach",24),("copy",b as u64),("release",99)]);
    }
}
