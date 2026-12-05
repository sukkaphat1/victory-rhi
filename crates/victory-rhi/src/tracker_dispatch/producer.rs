//! Graphics packet construction and transfer into the original close chain.
//! The recording context owns its arena cursor and unpublished chain. The
//! original arena's slow reservation retains its concurrent reclaim/wake
//! protocol; this function owns the packet and all four pending-chain
//! transfers after that reservation, without replaying a mutated context.
use super::*;

const ENTRY: usize = 0x4f202c0;
const ARENA: usize = 0x5d0;
const PACKET: usize = 0x78;
const RESERVATION: usize = 0x7c;
pub(super) static PRODUCER: Shadow = Shadow::new("TRACK_PACKET_PRODUCER", ShadowSite {
    site: Site { name: "TRACK_PACKET_PRODUCER", rva: ENTRY,
        expected: &[0x56,0x48,0x83,0xec,0x20,0x48,0x89,0xce,0xe8,0x53,0,0] },
    insns: &[&[0x56], &[0x48,0x83,0xec,0x20]], jump: Jump::Near5,
});

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reservation { Fast { at: usize, cursor: u32 }, Slow }

fn plan(base: usize, cursor: u32, limit: u32, capacity: u32) -> Option<Reservation> {
    if base == 0 || cursor > capacity || limit > capacity { return None; }
    let at = base.checked_add(cursor as usize)?.checked_add(7)? & !7;
    let end = at.checked_add(RESERVATION)?;
    let end_offset = u32::try_from(end.checked_sub(base)?).ok()?;
    // The original reserves four extra bytes against the reclaim frontier,
    // but consumes only the initialized 0x78-byte packet.
    if end_offset <= capacity && (limit > end_offset || cursor >= limit) {
        Some(Reservation::Fast { at, cursor: end_offset - 4 })
    } else { Some(Reservation::Slow) }
}

trait Arena {
    fn word(&self, at: usize) -> usize;
    fn dword(&self, at: usize) -> u32;
    fn frontier(&self, at: usize) -> u32 { self.dword(at) }
    fn put_word(&mut self, at: usize, value: usize);
    fn put_dword(&mut self, at: usize, value: u32);
    fn zero(&mut self, at: usize);
    fn writable(&self, at: usize, len: usize) -> bool;
    fn slow(&mut self, arena: usize) -> usize;
}

fn transfer(host: &mut impl Arena, packet: usize, pending: usize, link: usize, empty_tail: usize) {
    let head = host.word(pending);
    if head == 0 {
        host.put_word(empty_tail, packet + link);
    } else {
        host.put_word(packet + link, head);
        host.put_word(pending, 0);
    }
}

fn construct(host: &mut impl Arena, ctx: usize) -> Option<usize> {
    let arena = ctx.checked_sub(ARENA)?;
    let end = ctx.checked_add(0x352c8)?;
    if !host.writable(arena, ctx + 0x88 - arena)
        || !host.writable(ctx + 0x352b8, end - (ctx + 0x352b8)) { return None; }
    let base = host.word(arena);
    let cursor = host.dword(arena+0x10);
    let capacity = host.dword(arena+8);
    if (arena+0x20)&3!=0 { return None; }
    let limit = host.frontier(arena+0x20);
    let tail = host.word(ctx+0x58);
    if tail == 0 || tail & 7 != 0 || !host.writable(tail,8) || host.word(tail)!=0 { return None; }
    let at = match plan(base,cursor,limit,capacity)? {
        Reservation::Fast { at, cursor } => {
            if !host.writable(at, PACKET) || (tail>=at && tail<at+PACKET) { return None; }
            host.put_dword(arena+0x10,cursor);
            at
        }
        Reservation::Slow => {
            let at=host.slow(arena);
            let cursor=host.dword(arena+0x10);
            let valid=at&7==0 && at.checked_sub(host.word(arena))
                .and_then(|n|n.checked_add(RESERVATION))
                .is_some_and(|end|end==cursor as usize && end<=host.dword(arena+8) as usize);
            if !valid || !host.writable(at,PACKET) || (tail>=at && tail<at+PACKET)
                || host.word(ctx+0x58)!=tail || host.word(tail)!=0 {
                fault("packet arena reservation returned an invalid extent");
            }
            host.put_dword(arena+0x10,cursor-4);
            at
        }
    };
    // From this point the exact arena reservation is consumed. The old
    // tail belongs to this context, not to the concurrent submit thread.
    host.put_word(tail,at);
    host.put_word(ctx+0x60,tail);
    host.put_word(ctx+0x58,at+0x70);
    host.zero(at);
    transfer(host,at,ctx+0x78,0x60,ctx-0x588);
    transfer(host,at,ctx+0x80,0x68,ctx-0x580);
    transfer(host,at,ctx+0x352b8,0x50,ctx-0x20);
    transfer(host,at,ctx+0x352c0,0x58,ctx-0x18);
    Some(at)
}

fn fault(reason: &str) -> ! {
    eprintln!("VIctory: packet producer: {reason}");
    std::process::abort()
}
struct LiveArena(usize);
impl Arena for LiveArena {
    fn word(&self, at:usize)->usize { unsafe { (at as *const usize).read_unaligned() } }
    fn dword(&self, at:usize)->u32 { unsafe { (at as *const u32).read_unaligned() } }
    fn frontier(&self, at:usize)->u32 {
        // The original native tagged CAS publishes this aligned low dword.
        // Sample only that frontier; other fields are recording-thread owned.
        unsafe { (&*(at as *const std::sync::atomic::AtomicU32)).load(std::sync::atomic::Ordering::Acquire) }
    }
    fn put_word(&mut self,at:usize,value:usize) { unsafe { (at as *mut usize).write_unaligned(value) }; }
    fn put_dword(&mut self,at:usize,value:u32) { unsafe { (at as *mut u32).write_unaligned(value) }; }
    fn zero(&mut self,at:usize) { unsafe { std::ptr::write_bytes(at as *mut u8,0,PACKET) }; }
    fn writable(&self,at:usize,len:usize)->bool { writable(at,len) }
    fn slow(&mut self,arena:usize)->usize {
        let f:extern "win64" fn(usize,u32)->usize=unsafe {std::mem::transmute(self.0+0xa370)};
        f(arena,RESERVATION as u32)
    }
}
extern "win64" fn replace(ctx:usize)->usize {
    let base=BASE.load(Relaxed);
    PRODUCER.stats.calls.fetch_add(1,Relaxed);
    if let Some(packet)=construct(&mut LiveArena(base),ctx) {
        PRODUCER.stats.matches.fetch_add(1,Relaxed);
        packet
    } else {
        PRODUCER.stats.skip();
        let original:extern "win64" fn(usize)->usize=unsafe {std::mem::transmute(PRODUCER.original())};
        original(ctx)
    }
}
pub(super) fn install(base:usize,size:usize) {
    if !DISPATCH.stats.installed.load(Relaxed) { return; }
    if [(ENTRY,0x5e,0x4363a5f1e7db1adf),(0x4f20320,0x11e,0x88e6b610bef77983),
        (0xa370,0x261,0xd735d27e8d4bf99d),(0x7270,0xb3,0x70522bdc185b6cc3),
        (0x4daa1c0,0x2b,0xd603d301fbebb4f6)]
        .into_iter().all(|(a,n,h)|matches(base,size,a,n,h)) {
        let _=shadow::install_replacement(base,size,&PRODUCER,replace as *const () as usize);
    } else { eprintln!("VIctory: TRACK_PACKET_PRODUCER original retained (arena/producer mismatch)"); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    #[derive(Default)]
    struct Fake { bytes:BTreeMap<usize,u8>, slow_calls:usize, denied:usize }
    impl Arena for Fake {
        fn word(&self,a:usize)->usize {usize::from_le_bytes(std::array::from_fn(|i|*self.bytes.get(&(a+i)).unwrap_or(&0)))}
        fn dword(&self,a:usize)->u32 {u32::from_le_bytes(std::array::from_fn(|i|*self.bytes.get(&(a+i)).unwrap_or(&0)))}
        fn put_word(&mut self,a:usize,v:usize) {for(i,b)in v.to_le_bytes().into_iter().enumerate(){self.bytes.insert(a+i,b);}}
        fn put_dword(&mut self,a:usize,v:u32) {for(i,b)in v.to_le_bytes().into_iter().enumerate(){self.bytes.insert(a+i,b);}}
        fn zero(&mut self,a:usize) {for i in 0..PACKET {self.bytes.insert(a+i,0);}}
        fn writable(&self,a:usize,_:usize)->bool {a!=0 && a!=self.denied}
        fn slow(&mut self,a:usize)->usize {self.slow_calls+=1;self.put_dword(a+0x10,RESERVATION as u32);self.word(a)}
    }
    const C:usize=0x10000;
    const A:usize=C-ARENA;
    fn setup(cursor:u32,limit:u32)->Fake {
        let mut f=Fake::default();
        f.put_word(A,0x80000); f.put_dword(A+8,0x1000); f.put_dword(A+0x10,cursor);
        f.put_dword(A+0x20,limit);f.put_word(C+0x58,0x90000);
        f
    }
    #[test]
    fn packet_producer_transfers_all_pending_heads_and_empty_tails() {
        let mut f=setup(9,0x800);
        f.put_word(C+0x78,0xaaa);f.put_word(C+0x352c0,0xbbb);
        let p=construct(&mut f,C).unwrap();
        assert_eq!(p,0x80010);assert_eq!(f.dword(A+0x10),0x88);
        assert_eq!(f.word(0x90000),p);assert_eq!(f.word(C+0x60),0x90000);
        assert_eq!(f.word(C+0x58),p+0x70);assert_eq!(f.word(p+0x60),0xaaa);
        assert_eq!(f.word(p+0x58),0xbbb);assert_eq!(f.word(C+0x78),0);
        assert_eq!(f.word(C+0x352c0),0);assert_eq!(f.word(C-0x580),p+0x68);
        assert_eq!(f.word(C-0x20),p+0x50);assert_eq!(f.word(p+0x70),0);
        assert_eq!(f.slow_calls,0);
    }
    #[test]
    fn packet_producer_slow_reservation_and_pre_mutation_refusal() {
        let mut f=setup(0xff0,0);
        f.denied=0x90000;
        assert_eq!(construct(&mut f,C),None);assert_eq!(f.slow_calls,0);
        assert_eq!(f.dword(A+0x10),0xff0);
        f.denied=0;
        assert_eq!(construct(&mut f,C),Some(0x80000));assert_eq!(f.slow_calls,1);
        assert_eq!(f.dword(A+0x10),0x78);
        assert_eq!(plan(0x80000,0,0x7c,0x1000),Some(Reservation::Slow));
        assert_eq!(plan(usize::MAX-1,0,0,0x1000),None);
    }
}
