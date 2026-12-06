//! Graphics and compute packet construction into the original close chain.
//! The recording context owns its arena cursor and unpublished chain. The
//! original arena's blocking reservation retains its concurrent reclaim/wake
//! protocol. Checked direct/wrap reservations and opt-in parked reservations
//! share the exact unpublished section and append ownership proof.
use super::*;
use std::sync::atomic::AtomicBool;

const ENTRY: usize = 0x4f202c0;
const ARENA: usize = 0x5d0;
const PACKET: usize = 0x78;
const COMPUTE_ARENA: usize = 0x150;
const COMPUTE_ENTRY: usize = 0x5223500;
static PARK_ENABLED: AtomicBool = AtomicBool::new(false);
pub(super) static PRODUCER: Shadow = Shadow::new("TRACK_PACKET_PRODUCER", ShadowSite {
    site: Site { name: "TRACK_PACKET_PRODUCER", rva: ENTRY,
        expected: &[0x56,0x48,0x83,0xec,0x20,0x48,0x89,0xce,0xe8,0x53,0,0] },
    insns: &[&[0x56], &[0x48,0x83,0xec,0x20]], jump: Jump::Near5,
});
pub(super) static COMPUTE_PRODUCER: Shadow = Shadow::new("TRACK_COMPUTE_PACKET_PRODUCER", ShadowSite {
    site: Site { name: "TRACK_COMPUTE_PACKET_PRODUCER", rva: COMPUTE_ENTRY,
        expected: &[0x56,0x48,0x83,0xec,0x20,0x4c,0x8b,0x81,0xd0,0xfe,0xff,0xff] },
    insns: &[&[0x56], &[0x48,0x83,0xec,0x20]], jump: Jump::Near5,
});

#[derive(Clone, Copy)]
enum Layout { Graphics, Compute }
impl Layout {
    fn arena(self) -> usize {
        match self { Self::Graphics => ARENA, Self::Compute => COMPUTE_ARENA }
    }
    fn extra_chains(self) -> bool { matches!(self, Self::Graphics) }
}

fn put_word(at: usize, value: usize) {
    unsafe { (at as *mut usize).write_unaligned(value) }
}

fn transfer(packet: usize, pending: usize, link: usize, empty_tail: usize) {
    // The complete context extents were checked before any mutation.
    let head = unsafe { (pending as *const usize).read_unaligned() };
    if head == 0 {
        put_word(empty_tail, packet + link);
    } else {
        put_word(packet + link, head);
        put_word(pending, 0);
    }
}

fn checked_context(ctx: usize, layout: Layout) -> Option<usize> {
    let arena = ctx.checked_sub(layout.arena())?;
    let end = ctx.checked_add(0x88)?;
    if !writable(arena, end - arena) { return None; }
    if layout.extra_chains() {
        ctx.checked_add(0x352c8)?;
        if !writable(ctx + 0x352b8, 16) { return None; }
    }
    Some(arena)
}

fn construct(ctx: usize, layout: Layout) -> Option<usize> {
    let arena = checked_context(ctx, layout)?;
    let reservation = crate::ring_context_release::packet_reservation(ctx, layout.extra_chains())?;
    Some(finish_packet(ctx, layout, arena, reservation))
}

fn construct_parked(ctx: usize, layout: Layout, before: impl FnMut(usize),
    wait: impl FnMut(usize)) -> Option<usize> {
    let arena = checked_context(ctx, layout)?;
    let reservation = crate::ring_context_release::packet_park_reservation(
        ctx, layout.extra_chains(), before, wait)?;
    Some(finish_packet(ctx, layout, arena, reservation))
}

fn finish_packet(ctx: usize, layout: Layout, arena: usize,
    (at, tail, cursor): (usize, usize, u32)) -> usize {
    // Only the writer owns this unpublished section. Reclamation can
    // move toward its zero header, never back into the proven free
    // extent. Consume 0x78 of the 0x7c reservation exactly once, even
    // for immediate wrap; the final four bytes remain the seal suffix.
    unsafe { ((arena + 0x10) as *mut u32).write_unaligned(cursor) };
    put_word(tail,at);
    put_word(ctx+0x60,tail);
    put_word(ctx+0x58,at+0x70);
    unsafe { std::ptr::write_bytes(at as *mut u8, 0, PACKET) };
    transfer(at,ctx+0x78,0x60,arena+0x48);
    transfer(at,ctx+0x80,0x68,arena+0x50);
    if layout.extra_chains() {
        transfer(at,ctx+0x352b8,0x50,ctx-0x20);
        transfer(at,ctx+0x352c0,0x58,ctx-0x18);
    }
    at
}

extern "win64" fn replace(ctx:usize)->usize {
    dispatch(ctx, Layout::Graphics, &PRODUCER)
}
extern "win64" fn replace_compute(ctx:usize)->usize {
    dispatch(ctx, Layout::Compute, &COMPUTE_PRODUCER)
}
fn dispatch(ctx:usize, layout:Layout, hook:&'static Shadow)->usize {
    hook.stats.calls.fetch_add(1,Relaxed);
    let packet = construct(ctx, layout).or_else(|| {
        if !PARK_ENABLED.load(Relaxed) { return None; }
        let base = BASE.load(Relaxed);
        construct_parked(ctx, layout, |_| {}, |handle| {
            let wait: extern "win64" fn(usize, u32) =
                unsafe { std::mem::transmute(base + 0x2a1be0) };
            wait(handle, 1);
        })
    });
    if let Some(packet)=packet {
        hook.stats.matches.fetch_add(1,Relaxed);
        packet
    } else {
        hook.stats.skip();
        let original:extern "win64" fn(usize)->usize=unsafe {std::mem::transmute(hook.original())};
        original(ctx)
    }
}
pub(super) fn install(base:usize,size:usize) {
    if !DISPATCH.stats.installed.load(Relaxed) { return; }
    let park_ok = Mode::of("RING_ARENA_PACKET_PARK") == Mode::On
        && std::is_x86_feature_detected!("cmpxchg16b")
        && [(0x2a1be0,5,0x8a933feb2e0df9eb),(0x569f0,0x29,0xc356eee1595cfdb7),
            (0x4daa220,5,0xa13d9ced7e7a8d98),(0x7330,0xa,0xc39c99f52998791a)]
            .into_iter().all(|(a,n,h)|matches(base,size,a,n,h));
    if [(ENTRY,0x5e,0x4363a5f1e7db1adf),(0x4f20320,0x11e,0x88e6b610bef77983),
        (0xa370,0x261,0xd735d27e8d4bf99d),(0x7270,0xb3,0x70522bdc185b6cc3),
        (0x4daa1c0,0x2b,0xd603d301fbebb4f6),
        (0x4e8a560,0xd3,0x6ae4b2f068cc1007),
        (0x55ac2f0,0x5a,0x88d54727b37fde69),
        (0x55ac400,0x177,0xac0222cde9ad52c1)]
        .into_iter().all(|(a,n,h)|matches(base,size,a,n,h)) {
        let _=shadow::install_replacement(base,size,&PRODUCER,replace as *const () as usize);
    } else { eprintln!("VIctory: TRACK_PACKET_PRODUCER original retained (arena/producer mismatch)"); }
    // The compute entry is a tail jump. Patch the body only after the
    // ring-lazy installer has checked both original entry and body.
    if [(0x52234f0,0x10,0x75b9ff39ca556d69),(COMPUTE_ENTRY,0x10b,0x3e4437c4b4c5cd3c),
        (0xa370,0x261,0xd735d27e8d4bf99d),
        (0x4e89e00,0xc7,0x4010c4138c71d543),
        (0x55ac2f0,0x5a,0x88d54727b37fde69),
        (0x55ac400,0x177,0xac0222cde9ad52c1)]
        .into_iter().all(|(a,n,h)|matches(base,size,a,n,h)) {
        let _=shadow::install_replacement(base,size,&COMPUTE_PRODUCER,replace_compute as *const () as usize);
    } else { eprintln!("VIctory: TRACK_COMPUTE_PACKET_PRODUCER original retained (arena/producer mismatch)"); }
    PARK_ENABLED.store(park_ok && [&PRODUCER, &COMPUTE_PRODUCER].iter()
        .any(|hook| hook.stats.installed.load(Relaxed)), Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring_arena_tagged::{Tagged, WAITER, snapshot};
    #[repr(align(16))]
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Aligned([u64; 2]);

    struct Fixture { context: Vec<Aligned>, storage: Vec<Aligned>, layout: Layout, root: usize }
    fn word(at: usize) -> usize { read::<usize>(at).unwrap() }
    fn dword(at: usize) -> u32 { read::<u32>(at).unwrap() }
    fn put_dword(at: usize, v: u32) { unsafe { (at as *mut u32).write_unaligned(v) } }
    impl Fixture {
        fn new(layout: Layout, start: usize, cursor: usize, frontier: usize, seq: u32, oldest: u32) -> Self {
            let mut f = Self {
                context: vec![Aligned([0; 2]); if layout.extra_chains() { 0x48050 / 16 } else { 0x12400 / 16 }],
                storage: vec![Aligned([0; 2]); 0x1000 / 16],
                layout, root: 0,
            };
            let base = f.base();
            let arena = f.arena();
            let root = (base + start + 4 + 7) & !7;
            f.root = if root + 0x74 <= base + 0x1000 { root } else { base };
            unsafe { ((f.context.as_mut_ptr() as usize + 0xc) as *mut u8).write(1) };
            put_word(arena, base);
            put_dword(arena + 8, 0x1000);
            put_dword(arena + 0xc, start as u32);
            put_dword(arena + 0x10, cursor as u32);
            put_dword(arena + 0x14, seq);
            put_word(arena + 0x20, (oldest as usize) << 32 | frontier);
            put_word(arena + 0x28, 0x123);
            put_word(arena + 0x30, 0x1234);
            put_word(arena + 0x40, f.root);
            put_word(f.root, arena);
            put_word(f.list() + 0x58, f.root + 0x58);
            f
        }
        fn list(&self) -> usize { self.context.as_ptr() as usize + if self.layout.extra_chains() { 0x12780 } else { 0x12300 } }
        fn arena(&self) -> usize { self.list() - self.layout.arena() }
        fn base(&self) -> usize { self.storage.as_ptr() as usize }
        fn snap(&self) -> (Vec<Aligned>, Vec<Aligned>) { (self.context.clone(), self.storage.clone()) }
        fn packet(&self) -> Option<usize> { construct(self.list(), self.layout) }
        fn enable_deferred(&self) {
            put_word(self.list() + 0x70, self.list() + 0x68);
        }
        fn old_root(&self, start: usize, len: u32, seq: u32) -> (usize, u64) {
            let a = self.arena();
            let base = self.base();
            let direct = (base + start + 4 + 7) & !7;
            let root = if direct + 0x74 <= base + 0x1000 { direct } else { base };
            let token = (u64::from(seq) << 32) | start as u64;
            put_dword(base + start, len);
            put_word(root, a);
            put_word(root + 8, token as usize);
            (root, token)
        }
        fn parked(&self, before: impl FnMut(usize), wait: impl FnMut(usize)) -> Option<usize> {
            construct_parked(self.list(), self.layout, before, wait)
        }
    }

    #[test]
    fn packet_producer_transfers_all_pending_heads_and_empty_tails() {
        let f = Fixture::new(Layout::Graphics, 0x100, 0x178, 0x100, 7, 7);
        let c = f.list();
        put_word(c+0x78,0xaaa);put_word(c+0x352c0,0xbbb);
        let p=f.packet().unwrap();
        assert_eq!(p,f.base()+0x178);assert_eq!(dword(f.arena()+0x10),0x1f0);
        assert_eq!(word(f.root+0x58),p);assert_eq!(word(c+0x60),f.root+0x58);
        assert_eq!(word(c+0x58),p+0x70);assert_eq!(word(p+0x60),0xaaa);
        assert_eq!(word(p+0x58),0xbbb);assert_eq!(word(c+0x78),0);
        assert_eq!(word(c+0x352c0),0);assert_eq!(word(c-0x580),p+0x68);
        assert_eq!(word(c-0x20),p+0x50);assert_eq!(word(p+0x70),0);
        assert_eq!(word(f.root+8),0);
    }
    #[test]
    fn packet_producer_slow_reservation_and_pre_mutation_refusal() {
        for layout in [Layout::Graphics, Layout::Compute] {
            let f=Fixture::new(layout,0xd00,0xfe0,0x7c,9,8);
            let before=f.snap();
            assert_eq!(f.packet(),None);
            assert_eq!(f.snap(),before);
            put_word(f.arena()+0x20,(8usize<<32)|0x200);
            put_dword(f.base()+0x78,0x9876);
            assert_eq!(f.packet(),Some(f.base()));
            assert_eq!(dword(f.arena()+0x10),0x78);
            assert_eq!(dword(f.base()+0x78),0x9876);
            assert_eq!(word(f.root+0x58),f.base());
            assert_eq!(word(f.arena()+0x20),(8usize<<32)|0x200);
        }
    }
    #[test]
    fn compute_packet_producer_keeps_its_own_arena_and_two_chains() {
        let f=Fixture::new(Layout::Compute,0xd00,0xf60,0x200,9,8);
        let c=f.list();
        put_word(c+0x80,0xbbb);
        let p=f.packet().unwrap();
        assert_eq!(p,f.base()+0xf60);assert_eq!(dword(f.arena()+0x10),0xfd8);
        assert_eq!(word(c-0x108),p+0x60);
        assert_eq!(word(p+0x68),0xbbb);assert_eq!(word(c+0x80),0);
        assert_eq!(word(p+0x50),0);assert_eq!(word(p+0x58),0);
        assert_eq!(word(c+0x58),p+0x70);assert_eq!(word(f.root+0x58),p);
        assert_eq!(f.packet(),Some(f.base()));
        assert_eq!(word(p+0x70),f.base());assert_eq!(dword(f.arena()+0x10),0x78);
        assert_eq!(f.packet(),Some(f.base()+0x78));
        assert_eq!(word(f.base()+0x70),f.base()+0x78);
        for insn in COMPUTE_PRODUCER.site.insns { assert!(crate::tramp::parse(insn).is_ok()); }
    }

    #[test]
    fn b168_producer_rejects_foreign_tail_sealed_root_and_incoherent_frontier() {
        for layout in [Layout::Graphics, Layout::Compute] {
            for case in 0..9 {
                let f=Fixture::new(layout,0x100,0x178,0x800,9,8);
                let p=f.packet().unwrap();
                let c=f.list();
                match case {
                    0 => put_word(c+0x58,f.base()+0x870),
                    1 => put_word(c+0x58,f.base()+0x260),
                    2 => put_word(c+0x60,p+0x70),
                    3 => put_word(f.root+0x58,0),
                    4 => put_word(f.root+8,0x900000100),
                    5 => put_dword(f.base()+0x100,0x200),
                    6 => put_word(f.arena()+0x20,(10usize<<32)|0x800),
                    7 => put_word(f.arena()+0x20,(8usize<<32)|0x180),
                    8 => put_word(c+0x58,f.root+0x50),
                    _ => unreachable!(),
                }
                let before=f.snap();
                assert_eq!(f.packet(),None,"case {case}");
                assert_eq!(f.snap(),before,"case {case}");
            }
        }
    }

    #[test]
    fn b168_wrap_refuses_disconnected_local_tail_before_mutation() {
        for layout in [Layout::Graphics, Layout::Compute] {
            let f=Fixture::new(layout,0xd00,0xfe0,0x200,9,8);
            let c=f.list();
            let first=f.base()+0xd78;
            let predecessor=f.base()+0xe00;
            let last=f.base()+0xe80;
            // All three extents belong to the current section, but
            // the last two are disconnected from the root chain.
            put_word(f.root+0x58,first);
            put_word(predecessor+0x70,last);
            put_word(c+0x58,last+0x70);
            put_word(c+0x60,predecessor+0x70);
            let before=f.snap();
            assert_eq!(f.packet(),None);
            assert_eq!(f.snap(),before);
            // Restore the exact chain; the same native wrap is valid.
            put_word(first+0x70,predecessor);
            assert_eq!(f.packet(),Some(f.base()));
            assert_eq!(word(last+0x70),f.base());
        }
    }

    #[test]
    fn b168_producer_uses_real_retirement_before_retrying_wrapped_reservation() {
        for layout in [Layout::Graphics, Layout::Compute] {
            let f=Fixture::new(layout,0xd00,0xfe0,0x7c,9,8);
            let a=f.arena();
            let token=(8u64<<32)|0x7c;
            let old=f.base()+0x80;
            put_word(old,a);
            put_word(old+8,token as usize);
            put_dword(f.base()+0x7c,0xc84);
            put_word(a+0x28,(WAITER|0x123) as usize);
            let before=f.snap();
            assert_eq!(f.packet(),None);
            assert_eq!(f.snap(),before);
            let mut wakes=0;
            assert!(crate::tracker_dispatch::retire_for_test(old,a,token,|h|{
                assert_eq!(h,0x1234);
                wakes+=1;
            }));
            assert_eq!(wakes,1);
            let state=Tagged{head:(9u64<<32)|0xd00,tag:0x124};
            assert_eq!(snapshot(a+0x20),state);
            assert_eq!(f.packet(),Some(f.base()));
            assert_eq!(snapshot(a+0x20),state);
            assert_eq!(word(f.root+8),0);
            assert_eq!(dword(f.base()+0xd00),0);
        }
    }

    #[test]
    fn b170_parked_packet_rechecks_strict_direct_room_after_each_real_head_wake() {
        for layout in [Layout::Graphics, Layout::Compute] {
            let f = Fixture::new(layout, 0x100, 0x178, 0x17c, 10, 8);
            f.enable_deferred();
            let a = f.arena();
            let c = f.list();
            let (first, token1) = f.old_root(0x17c, 0x78, 8);
            let (second, token2) = f.old_root(0x1f4, 0xf0c, 9);
            put_word(c + 0x78, 0xaaa);
            put_word(c + 0x80, 0xbbb);
            let mut attempts = 0;
            let mut waits = 0;
            let mut wakes = 0;
            assert_eq!(f.packet(), None);
            let packet = f.parked(|_| { attempts += 1; }, |handle| {
                assert_eq!(handle, 0x1234);
                waits += 1;
                let (root, token) = if waits == 1 { (first, token1) } else { (second, token2) };
                assert_eq!(snapshot(a + 0x20), Tagged {
                    head: token, tag: WAITER | (0x122 + waits)
                });
                assert_eq!(dword(a + 0x10), 0x178);
                assert_eq!(word(f.root + 0x58), 0);
                assert_eq!(word(c + 0x78), 0xaaa);
                assert!(crate::tracker_dispatch::retire_for_test(root, a, token, |h| {
                    assert_eq!(h, handle);
                    wakes += 1;
                }));
                if waits == 1 {
                    // The first actual wake leaves the frontier
                    // exactly at the new reservation's end.
                    assert_eq!(snapshot(a + 0x20).head, token2);
                }
            }).unwrap();
            assert_eq!((attempts, waits, wakes), (2, 2, 2));
            assert_eq!(packet, f.base() + 0x178);
            assert_eq!(dword(a + 0x10), 0x1f0);
            assert_eq!(word(f.root + 0x58), packet);
            assert_eq!(word(packet + 0x60), 0xaaa);
            assert_eq!(word(packet + 0x68), 0xbbb);
            assert_eq!(word(c + 0x78), 0);
            assert_eq!(word(c + 0x80), 0);
            assert_eq!(word(f.root + 8), 0);
            assert_eq!(dword(f.base() + 0x100), 0);
            assert_eq!(snapshot(a + 0x20), Tagged { head: (10u64 << 32) | 0x100, tag: 0x125 });
        }
    }

    #[test]
    fn b170_parked_wrap_retains_unpublished_chains_and_native_waiter_on_nonhead_race() {
        for layout in [Layout::Graphics, Layout::Compute] {
            let f = Fixture::new(layout, 0xd00, 0xfe0, 0x7c, 9, 7);
            let a = f.arena();
            let c = f.list();
            let base = f.base();
            let (first, token1) = f.old_root(0x7c, 0x184, 7);
            let (second, token2) = f.old_root(0x200, 0xb00, 8);
            let main = base + 0xd78;
            let deferred = base + 0xdf0;
            put_word(f.root + 0x58, main);
            put_word(c + 0x58, main + 0x70);
            put_word(c + 0x60, f.root + 0x58);
            put_word(c + 0x68, deferred);
            put_word(c + 0x70, deferred + 0x70);
            let mut attempts = 0;
            let mut waits = 0;
            let mut wakes = 0;
            let packet = f.parked(|cell| {
                attempts += 1;
                if attempts == 1 {
                    // A genuine nonhead release changes the tag
                    // before registration; it cannot wake the writer.
                    assert_eq!(snapshot(cell), Tagged { head: token1, tag: 0x123 });
                    assert!(crate::tracker_dispatch::retire_for_test(second, a, token2,
                        |_| panic!("nonhead wake")));
                }
            }, |handle| {
                waits += 1;
                assert_eq!(handle, 0x1234);
                assert_eq!(snapshot(a + 0x20), Tagged { head: token1, tag: WAITER | 0x124 });
                assert_eq!(word(main + 0x70), 0);
                assert_eq!(word(c + 0x68), deferred);
                assert_eq!(dword(a + 0x10), 0xfe0);
                if waits == 2 {
                    assert!(crate::tracker_dispatch::retire_for_test(first, a, token1, |h| {
                        assert_eq!(h, handle);
                        wakes += 1;
                    }));
                }
            }).unwrap();
            assert_eq!((attempts, waits, wakes), (3, 2, 1));
            assert_eq!(packet, base);
            assert_eq!(word(main + 0x70), packet);
            assert_eq!(word(c + 0x58), packet + 0x70);
            assert_eq!(word(c + 0x60), main + 0x70);
            assert_eq!(word(c + 0x68), deferred);
            assert_eq!(word(c + 0x70), deferred + 0x70);
            assert_eq!(word(deferred + 0x70), 0);
            assert_eq!(dword(a + 0x10), 0x78);
            assert_eq!(snapshot(a + 0x20), Tagged { head: (9u64 << 32) | 0xd00, tag: 0x125 });
        }
    }

    #[test]
    fn b170_park_cas_lost_to_real_head_retirement_does_not_wait_or_replay() {
        let f = Fixture::new(Layout::Graphics, 0xd00, 0xfe0, 0x7c, 9, 8);
        f.enable_deferred();
        let a = f.arena();
        let (root, token) = f.old_root(0x7c, 0xc84, 8);
        let mut attempts = 0;
        let packet = f.parked(|cell| {
            attempts += 1;
            assert_eq!(attempts, 1);
            assert_eq!(snapshot(cell), Tagged { head: token, tag: 0x123 });
            assert!(crate::tracker_dispatch::retire_for_test(root, a, token,
                |_| panic!("no registered waiter")));
        }, |_| panic!("CAS lost; room is available")).unwrap();
        assert_eq!(attempts, 1);
        assert_eq!(packet, f.base());
        assert_eq!(word(f.root + 0x58), packet);
        assert_eq!(snapshot(a + 0x20), Tagged { head: (9u64 << 32) | 0xd00, tag: 0x124 });
    }

    #[test]
    fn b170_park_refuses_self_exhaustion_and_invalid_owned_chains_before_registration() {
        for layout in [Layout::Graphics, Layout::Compute] {
            for case in 0..7 {
                let f = if case == 0 {
                    // Even when all older sections retire, there is
                    // no prefix for 0x7c before the live section.
                    Fixture::new(layout, 0x70, 0xfe0, 0x40, 9, 8)
                } else {
                    Fixture::new(layout, 0xd00, 0xfe0, 0x7c, 9, 8)
                };
                f.enable_deferred();
                let a = f.arena();
                let c = f.list();
                match case {
                    0 => (),
                    1 => put_word(a + 0x30, 0),
                    2 => put_word(a + 0x28, (WAITER | 0x123) as usize),
                    3 => put_word(f.root + 8, 1),
                    4 => put_word(c + 0x70, f.base() + 0x870),
                    5 => {
                        let p = f.base() + 0xd78;
                        put_word(f.root + 0x58, p);
                        put_word(c + 0x58, p + 0x70);
                        put_word(c + 0x60, f.root + 0x58);
                        put_word(c + 0x68, p);
                        put_word(c + 0x70, p + 0x70);
                    }
                    6 => put_word(a + 0x20, (10usize << 32) | 0x7c),
                    _ => unreachable!(),
                }
                let before = f.snap();
                assert_eq!(f.parked(|_| panic!("CAS"), |_| panic!("wait")), None, "case {case}");
                assert_eq!(f.snap(), before, "case {case}");
            }
        }
    }
}
