//! Tests of the layer 2 model: a fake title (memory as a map of bytes), unit tests of the rules, and the offline check
//! against vectors made by an interpreter running the title's own instructions.

use super::*;
use std::collections::HashMap;

/// A fake title: memory as a map of bytes (image offsets are addresses: the base is 0), the writes the model made and
/// the effects it asked the title for.
#[derive(Default)]
pub struct Fake {
    pub virtual_ranges: Vec<Range>,
    pub mem: HashMap<usize, u8>,
    pub wrote: HashMap<usize, u8>,
    pub effects: Vec<String>,
    pub overflow_clears: bool,
    // Authored observation of the next group header at the retained flush.
    pub overflow_next_group: Vec<u64>,
    pub overflow_counts: Vec<(u32, u32, u32)>,
    pub overflow_last_buffer_resource: Vec<u64>,
    pub write_order: Vec<usize>,
    pub alias_compute: Vec<(usize, u32, usize, Range, u32)>,
    pub alias_compute_native: bool,
}

impl Fake {
    fn rd(&self, a: usize, n: usize) -> u64 {
        let mut v = 0u64;
        for i in (0..n).rev() {
            let b = self
                .wrote
                .get(&(a + i))
                .or_else(|| self.mem.get(&(a + i)))
                .copied()
                .unwrap_or(0);
            v = v << 8 | u64::from(b);
        }
        v
    }
    fn wr(&mut self, a: usize, n: usize, v: u64) {
        self.write_order.push(a);
        for i in 0..n {
            self.wrote.insert(a + i, (v >> (8 * i)) as u8);
        }
    }
    pub fn put(&mut self, a: usize, bytes: &[u8]) {
        for (i, b) in bytes.iter().enumerate() {
            self.mem.insert(a + i, *b);
        }
    }
    pub fn put16(&mut self, a: usize, v: u16) {
        self.put(a, &v.to_le_bytes());
    }
    pub fn put32(&mut self, a: usize, v: u32) {
        self.put(a, &v.to_le_bytes());
    }
    pub fn put64(&mut self, a: usize, v: u64) {
        self.put(a, &v.to_le_bytes());
    }
}

impl Host for Fake {
    fn r8(&self, a: usize) -> u8 {
        self.rd(a, 1) as u8
    }
    fn r16(&self, a: usize) -> u16 {
        self.rd(a, 2) as u16
    }
    fn r32(&self, a: usize) -> u32 {
        self.rd(a, 4) as u32
    }
    fn r64(&self, a: usize) -> u64 {
        self.rd(a, 8)
    }
    fn w8(&mut self, a: usize, v: u8) {
        self.wr(a, 1, u64::from(v))
    }
    fn w16(&mut self, a: usize, v: u16) {
        self.wr(a, 2, u64::from(v))
    }
    fn w32(&mut self, a: usize, v: u32) {
        self.wr(a, 4, u64::from(v))
    }
    fn w64(&mut self, a: usize, v: u64) {
        self.wr(a, 8, v)
    }
    fn g(&self, off: usize) -> usize {
        off
    }
    fn skip(&mut self) {
        self.effects.push("skip".into());
    }
    fn barrier_overflow(&mut self, fl: Flavor, _ctx: usize, list: usize) {
        self.effects.push(format!("overflow {:#x}", fl.list_off));
        let groups = self.r32(list + L_GROUP_COUNT);
        let textures = self.r32(list + L_TEX_COUNT);
        let buffers = self.r32(list + L_BUF_COUNT);
        self.overflow_counts.push((groups, textures, buffers));
        if (1..=MAX_BARRIERS).contains(&buffers) {
            self.overflow_last_buffer_resource.push(self.r64(list + L_BUF_BARRIERS + buffers as usize * 40 + 16));
        }
        if groups < MAX_GROUPS {
            self.overflow_next_group.push(self.r64(list + L_GROUPS + groups as usize * 16));
        }
        if self.overflow_clears {
            // the title's flush clears the counters (16 bytes at +0x1B1A0 and the dword at +0x1B1B0)
            for i in 0..4 {
                self.w32(list + L_GROUP_COUNT + 4 * i, 0);
            }
            self.w32(list + 0x1B1B0, 0);
        }
    }
    fn pool_grow(&mut self, _pool: usize, size: u64) -> usize {
        self.effects.push(format!("pool_grow {size:#x}"));
        0x7000_0000
    }
    fn call_virtual_emit(
        &mut self,
        f: usize,
        _ctx: usize,
        _tex: usize,
        old: u32,
        new: u32,
        r: Range,
    ) {
        self.effects
            .push(format!("virtual {f:#x} {old:#x} {new:#x}"));
        self.virtual_ranges.push(r);
    }
    fn call_alias_member_compute(
        &mut self,
        ctx: usize,
        flag: u32,
        member: usize,
        range: Range,
        usage: u32,
    ) {
        self.alias_compute.push((ctx, flag, member, range, usage));
        self.effects.push(format!("alias_c {member:#x}"));
        if self.alias_compute_native {
            assert!(compute_alias_known(self,ctx,flag as u8,member,range,usage as u16));
        }
    }
}

// ---- the rules ----

#[test]
fn normalise_maps_the_shared_ids() {
    assert_eq!(normalise(1, 3), 1);
    assert_eq!(normalise(1, 0x104), 0x101);
    assert_eq!(normalise(0, 3), 2);
    assert_eq!(normalise(2, 12), 8);
    assert_eq!(normalise(0, 0x4D), 0x49);
    for id in [0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 14, 31, 33] {
        assert_eq!(normalise(1, id), id, "id {id}");
    }
}

#[test]
fn state_words_carry_the_write_flags() {
    assert_eq!(state_word(0x105, 5), 0x1000_0005);
    assert_eq!(state_word(0x145, 5), 0x2000_0005);
    assert_eq!(state_word(0x45, 5), 5);
    assert_eq!(state_word(0x85, 5), 0x3000_0005);
    assert_eq!(state_word(0x05, 5), 5);
}

#[test]
fn layout_by_usage() {
    assert_eq!(layout(1, 0), 6);
    assert_eq!(layout(17, 0), 5);
    assert_eq!(layout(17, 1), 4);
    assert_eq!(layout(18, 0), 4);
    assert_eq!(layout(20, 0), 0x13);
    assert_eq!(layout(20, 1), 4);
    assert_eq!(layout(28, 0), 0xFFFF_FFFF);
    assert_eq!(layout(0, 0), 0);
    assert_eq!(layout(34, 0), 0);
}

#[test]
fn plane_masks() {
    assert_eq!(
        plane_mask(Range {
            w0: 0,
            w1: 0x21,
            w2: 0
        }),
        1
    );
    assert_eq!(
        plane_mask(Range {
            w0: 0x10,
            w1: 0x21,
            w2: 0
        }),
        2
    );
    assert_eq!(
        plane_mask(Range {
            w0: 0,
            w1: 0x31,
            w2: 0
        }),
        3
    );
}

fn identity(id: u32) -> u32 {
    if id <= 0x22 { id } else { 0 }
}

#[test]
fn the_same_usage_needs_no_barrier_and_a_different_one_does() {
    for mode in 0..3u8 {
        for id in [
            5u32, 6, 7, 9, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        ] {
            assert!(
                !need_barrier(mode, id, id, 1, identity),
                "mode {mode} id {id}: identical"
            );
            assert!(
                need_barrier(mode, id, id + 1, 1, identity),
                "mode {mode} id {id}: different"
            );
        }
    }
    // the shared ids: 3 and 4 have exceptions
    assert!(!need_barrier(1, 1, 3, 1, identity));
    assert!(need_barrier(1, 5, 3, 1, identity));
    assert!(!need_barrier(0, 0xA, 4, 3, identity));
}

#[test]
fn the_pool_prediction_matches_the_allocation() {
    // far from the end: fast
    assert_eq!(
        pool_is_fast(0x1000, 0, 0, 0x10000, 0x20),
        Some((0x1000, 0x20))
    );
    // the cursor is aligned up with the base
    assert_eq!(
        pool_is_fast(0x1004, 0x10, 0, 0x10000, 0x20),
        Some((0x1018, 0x34))
    );
    // not enough room
    assert_eq!(pool_is_fast(0x1000, 0xFFF0, 0, 0x10000, 0x40), None);
    // below the limit: the title's pool wants a new chunk
    assert_eq!(pool_is_fast(0x1000, 0x10, 0x20, 0x10000, 0x20), None);
    // a limit past the end of the block: fast
    assert!(pool_is_fast(0x1000, 0x10, 0x100, 0x10000, 0x20).is_some());
    // under the limit with room: fast
    assert!(pool_is_fast(0x1000, 0x10, 0x100000, 0x10000, 0x20).is_some());
}

// ---- a fake world for the model ----

const CTX: usize = 0x2000_0000;
const VT: usize = 0x2800_0000;
const POOL: usize = 0x3000_0000;
const TABLE: usize = 0x3800_0000;

fn world(class_thunk: usize) -> Fake {
    let mut f = Fake::default();
    f.put64(RECORD_TABLE, TABLE as u64);
    for i in 0..0x23u32 {
        f.put32(USAGE_STATE + i as usize * 4, i);
    }
    f.put64(CTX, VT as u64);
    f.put64(VT + 0x10, class_thunk as u64);
    f.put32(CTX + CTX_INDEX, 3);
    f.put32(CTX + CTX_EPOCH, 7);
    f.put(CTX + CTX_ENABLE, &[1]);
    f.put(CTX + CTX_MODE, &[2]);
    f.put32(CTX + CTX_SLOT, 1);
    f.put64(CTX + CTX_POOL, POOL as u64);
    f.put32(CTX + CTX_POOL + 8, 0x10000);
    f.put32(CTX + CTX_POOL + 0x10, 0x100);
    f.put64(CTX + CTX_POOL + 0x20, 0);
    f.put64(CTX + CTX_TAIL_A, (CTX + 0x47A38) as u64);
    f.put64(CTX + CTX_TAIL_B, (CTX + 0x47A40) as u64);
    f
}

/// A texture of `levels` mips and `array` slices of the format class `0x980`; its record with the column of context 3
/// in the given state and epoch. Returns the texture address and the record's.
fn texture(
    f: &mut Fake,
    n: usize,
    levels: u8,
    array: u16,
    state: u32,
    epoch: u32,
) -> (usize, usize) {
    let tex = 0x4000_0000 + n * 0x200;
    let rec = 0x5000_0000 + n * 0x2000;
    let nsub = u16::from(levels) * array;
    f.put64(TABLE + n * 8, rec as u64);
    f.put16(tex + 0x12, n as u16 + 1);
    f.put16(tex + 0x10, 0x980);
    f.put(tex + 0xE, &[0]);
    f.put64(tex + 0x20, 0x7000_0000_0000 + n as u64);
    f.put16(tex + 0x3C, array);
    f.put(tex + 0x3E, &[2]);
    f.put(tex + 0x3F, &[1]);
    f.put(tex + 0x42, &[levels]);
    f.put16(rec + 0x80, nsub);
    for s in 0..usize::from(nsub) {
        let e = rec + 0x84 + (3 * usize::from(nsub) + s) * 8;
        f.put32(e, state);
        f.put32(e + 4, epoch);
    }
    f.put32(rec + 0x50 + 3 * 4, epoch);
    (tex, rec)
}

fn column(f: &Fake, rec: usize, nsub: usize) -> Vec<(u32, u32)> {
    (0..nsub)
        .map(|s| {
            let e = rec + 0x84 + (3 * nsub + s) * 8;
            (f.r32(e), f.r32(e + 4))
        })
        .collect()
}

// Exercise the real resolver append with in-process list storage. Compare
// the entire context (including unwritten bytes) against the existing
// tracker model, not a second barrier encoder.
struct ResolverEmitFixture {
    ctx: Vec<u8>,
    tex: Box<[u8;0x44]>,
}
impl ResolverEmitFixture {
    fn new() -> Self {
        let mut ctx = vec![0xcd; LIST_GFX+L_GROUP_COUNT+24];
        ctx[CTX_MODE] = 2;
        ctx[CTX_FLAGS] = 0x84;
        ctx[LIST_GFX+L_GROUP_COUNT..LIST_GFX+L_GROUP_COUNT+24].fill(0);
        let mut tex = Box::new([0u8;0x44]);
        tex[0x20..0x28].copy_from_slice(&0x123456789abcu64.to_le_bytes());
        tex[0x3c..0x3e].copy_from_slice(&1u16.to_le_bytes());
        tex[0x3e] = 2;
        tex[0x3f] = 1;
        tex[0x42] = 1;
        Self { ctx, tex }
    }
    fn ctx(&self) -> usize { self.ctx.as_ptr() as usize }
    fn list(&self) -> usize { self.ctx()+LIST_GFX }
    fn count(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.ctx[LIST_GFX+off..LIST_GFX+off+4].try_into().unwrap())
    }
    fn put32(&mut self, off: usize, value: u32) {
        self.ctx[LIST_GFX+off..LIST_GFX+off+4].copy_from_slice(&value.to_le_bytes());
    }
    fn put64(&mut self, off: usize, value: u64) {
        self.ctx[LIST_GFX+off..LIST_GFX+off+8].copy_from_slice(&value.to_le_bytes());
    }
    fn shape(&mut self, levels: u8, slices: u16, dual: bool) {
        self.tex[0x10..0x12].copy_from_slice(&0x980u16.to_le_bytes());
        self.tex[0x3c..0x3e].copy_from_slice(&slices.to_le_bytes());
        self.tex[0x42] = levels;
        self.tex[0x0e] = if dual {0x40} else {0};
        self.tex[0x3f] = if dual {0x14} else {1};
    }
    fn emit(&mut self, old:u32,new:u32,range:Range) -> bool {
        crate::layer_tracker::resolver_try_emit(self.ctx(),self.tex.as_ptr() as usize,old,new,range)
    }
    fn compare(&mut self, old:u32,new:u32,range:Range) {
        let ctx = self.ctx();
        let tex = self.tex.as_ptr() as usize;
        let mut fake = Fake::default();
        fake.put(ctx,&self.ctx);
        fake.put(tex,self.tex.as_slice());
        emit_texture(&mut fake,GFX,self.list(),tex,old,new,range);
        assert!(fake.effects.is_empty(),"fixture must need no original callback");
        let mut expected = self.ctx.clone();
        for (address, value) in fake.wrote {
            expected[address-ctx] = value;
        }
        assert!(self.emit(old,new,range));
        assert!(self.ctx == expected, "live bytes differ at {:?}",
            self.ctx.iter().zip(&expected).position(|(a,b)| a != b));
    }
    fn seed_texture_count(&mut self,count:u32) {
        self.put32(L_GROUP_COUNT,1);
        self.put32(L_TEX_COUNT,count);
        self.put32(L_GROUPS,1);
        self.put32(L_GROUPS+4,count);
        self.put64(L_GROUPS+8,(self.list()+L_TEX_BARRIERS+64) as u64);
    }
    fn refuse(&mut self,old:u32,new:u32,range:Range) {
        let before = self.ctx.clone();
        assert!(!self.emit(old,new,range));
        assert!(self.ctx == before, "fallback must precede all writes");
    }
}

#[test]
fn b195_resolver_emit_matches_model_buffer_texture_and_plane_appends() {
    let mut f = ResolverEmitFixture::new();
    f.compare(1,5,FULL);
    f.compare(5,5,FULL); // same UAV state is not a no-op
    assert_eq!((f.count(L_GROUP_COUNT),f.count(L_BUF_COUNT)),(1,2));
    f.shape(1,1,false);
    f.compare(1,2,FULL);
    assert_eq!((f.count(L_GROUP_COUNT),f.count(L_TEX_COUNT)),(2,1));
    f.shape(2,2,true);
    let range = Range {w0:0x21,w1:0x21,w2:0x2000};
    assert_eq!(texture_values(2,17,18,true).2,2);
    f.compare(17,18,range);
    assert_eq!((f.count(L_GROUP_COUNT),f.count(L_TEX_COUNT)),(2,3));
    f.compare(1,2,range);
    assert_eq!(f.count(L_TEX_COUNT),4);
    assert_eq!(f.ctx[CTX_FLAGS],0x86);
}

#[test]
fn b195_resolver_emit_refuses_pressure_before_either_plane_and_accepts_exact_capacity() {
    let mut f = ResolverEmitFixture::new();
    f.shape(1,1,true);
    f.seed_texture_count(MAX_BARRIERS-1);
    f.refuse(17,18,FULL);
    // Coalesced two-plane transition needs only one record.
    assert_eq!(texture_values(2,1,2,true).2,1);
    f.compare(1,2,FULL);
    assert_eq!(f.count(L_TEX_COUNT),MAX_BARRIERS);
    f.refuse(5,5,FULL);
    let before = f.ctx.clone();
    assert!(f.emit(1,0x10000001,FULL));
    assert!(f.ctx == before);
}

#[test]
fn b195_resolver_emit_refuses_malformed_groups_and_unsupported_inputs() {
    let mut f = ResolverEmitFixture::new();
    f.shape(1,1,false);
    f.seed_texture_count(1);
    f.put64(L_GROUPS+8,0x1234);
    f.refuse(1,2,FULL);
    f.seed_texture_count(1);
    f.put32(L_TEX_COUNT,2);
    f.refuse(1,2,FULL);
    f.seed_texture_count(1);
    f.put32(L_GROUP_COUNT+4,1);
    f.refuse(1,2,FULL);
    f.put32(L_GROUP_COUNT+4,0);
    f.refuse(0x1c,2,FULL);
    f.refuse(1,2,Range {w0:0,w1:0x22,w2:0x1000});
    f.tex[0x20..0x28].fill(0);
    f.refuse(1,2,FULL);
    assert!(crate::layer_tracker::resolver_try_emit(0,0,1,0x10000001,FULL));
}

struct BPublishFixture {
    ctx: Vec<u128>,
    arena: Vec<u128>,
    records: Vec<u128>,
    tex: Box<[u8;0x44]>,
    table: Box<[usize;1]>,
}
impl BPublishFixture {
    fn new(nsub:u16) -> Self {
        let mut f=Self {ctx:vec![0;(0x47a48+15)/16],arena:vec![0xcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdu128;0x100],
            records:vec![0;(0x84+12*nsub as usize*8+15)/16],tex:Box::new([0;0x44]),
            table:Box::new([0])};
        f.table[0]=f.record();
        f.tex[0x10..0x12].copy_from_slice(&0x980u16.to_le_bytes());
        f.tex[0x12..0x14].copy_from_slice(&1u16.to_le_bytes());
        f.tex[0x3c..0x3e].copy_from_slice(&(if nsub==1 {1u16} else {nsub/2}).to_le_bytes());
        f.tex[0x3e]=2; f.tex[0x3f]=1;
        f.tex[0x42]=if nsub==1 {1} else {2};
        let c=f.ctx(); let a=f.base(); let r=f.record(); let pool=c+CTX_POOL;
        let root=a+0x108;
        f.put(c+0xc,1u8); f.put(c+CTX_MODE,2u8);
        f.put(c+CTX_INDEX,3u32); f.put(c+CTX_SLOT,1u32); f.put(c+CTX_EPOCH,7u32);
        f.put(pool,a); f.put(pool+8,0x1000u32); f.put(pool+0xc,0x100u32);
        f.put(pool+0x10,0x178u32); f.put(pool+0x14,7u32);
        f.put(pool+0x20,(7u64<<32)|0x100);
        f.put(pool+0x40,root);
        f.put(a+0x100,0u32);
        for off in (0..0x70).step_by(8) {f.put(root+off,0usize);}
        f.put(root,pool); f.put(c+LIST_GFX+0x58,root+0x58);
        f.put(c+CTX_TAIL_A,c+0x47a38); f.put(c+CTX_TAIL_B,c+0x47a40);
        f.put(r+0x80,nsub); f.put(r+0x50+12,6u32);
        f.put(r+8,0xdeadusize); f.put(r+0x30,0xbeefusize);
        f
    }
    fn ctx(&self)->usize {self.ctx.as_ptr() as usize}
    fn base(&self)->usize {self.arena.as_ptr() as usize}
    fn record(&self)->usize {self.records.as_ptr() as usize}
    fn texture(&self)->usize {self.tex.as_ptr() as usize}
    fn get<T:Copy>(&self,at:usize)->T {unsafe {(at as *const T).read_unaligned()}}
    fn put<T:Copy>(&mut self,at:usize,v:T) {unsafe {(at as *mut T).write_unaligned(v)}}
    fn publish(&mut self,range:Range,usage:u32)->bool {
        crate::layer_tracker::resolver_try_publish_layout(self.ctx(),1,self.table.as_ptr() as usize,
            self.ctx(),self.texture(),range,usage)
    }
    fn snapshot(&self)->(Vec<u128>,Vec<u128>,Vec<u128>,[u8;0x44]) {
        (self.ctx.clone(),self.arena.clone(),self.records.clone(),*self.tex)
    }
    fn compare(&mut self,range:Range,usage:u32) {
        let mut fake=Fake::default();
        let c=self.ctx(); let b=self.base(); let r=self.record(); let t=self.texture();
        // Only model-readable/writable context fields need to be mirrored.
        for (at,len) in [(c,0x10),(c+CTX_INDEX,8),(c+CTX_POOL,0x50),
            (c+CTX_MODE,1),(c+CTX_SLOT,4),(c+CTX_TAIL_A,16),(c+0x47a38,16),
            (b,self.arena.len()*16),(r,self.records.len()*16),(t,0x44)] {
            fake.put(at,unsafe {std::slice::from_raw_parts(at as *const u8,len)});
        }
        fake.put64(RECORD_TABLE,self.table.as_ptr() as u64);
        fake.put64(self.table.as_ptr() as usize,r as u64);
        publish_b(&mut fake,c,t,range,usage);
        assert!(fake.effects.is_empty(),"fixture must use callback-free model");
        let mut expected=self.snapshot();
        for (at,v) in fake.wrote {
            let write=|words:&mut Vec<u128>,off:usize| {
                let bytes=unsafe {std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8,words.len()*16)};
                bytes[off]=v;
            };
            if (c..c+self.ctx.len()*16).contains(&at) {write(&mut expected.0,at-c);}
            else if (b..b+self.arena.len()*16).contains(&at) {write(&mut expected.1,at-b);}
            else if (r..r+self.records.len()*16).contains(&at) {write(&mut expected.2,at-r);}
            else {panic!("unexpected model write {at:#x}");}
        }
        assert!(self.publish(range,usage));
        assert!(self.snapshot()==expected,"live context/arena/record differed from model");
    }
    fn refuse(&mut self,range:Range,usage:u32) {
        let before=self.snapshot();
        assert!(!self.publish(range,usage));
        assert!(self.snapshot()==before,"refusal must precede all B writes");
    }
}

#[test]
fn b196_resolver_b_fast_allocation_epoch_and_existing_packed_update_match_model() {
    let mut f=BPublishFixture::new(4);
    let range=Range {w0:0x21,w1:0x21,w2:0x2000}; // last subresource
    let c=f.ctx(); let r=f.record(); let node=f.base()+0x178;
    f.compare(range,0x105);
    assert_eq!(f.get::<usize>(r+0x30),node);
    assert_eq!(f.get::<usize>(r+8),0);
    assert_eq!(f.get::<u32>(r+0x50+12),7);
    assert_eq!(f.get::<usize>(c+0x47a40),node);
    assert_eq!(f.get::<usize>(c+CTX_TAIL_B),node);
    assert_eq!(f.get::<u32>(c+CTX_POOL+0x10),0x178+node_size_b(4) as u32);
    let cursor=f.get::<u32>(c+CTX_POOL+0x10);
    f.compare(Range {w0:0,w1:0x21,w2:0x2000},0x49);
    f.compare(range,0x101);
    assert_eq!(f.get::<u32>(c+CTX_POOL+0x10),cursor);
    assert_eq!(f.get::<usize>(node+8),f.texture());

    // A live pending A node of this same record must survive the
    // separate B allocation; the current epoch is not reset.
    let mut f=BPublishFixture::new(4);
    let c=f.ctx(); let r=f.record(); let a=f.base()+0x178;
    f.put(a,0usize);
    f.put(a+8,f.texture());
    f.put(r+8,a); f.put(r+0x30,0usize); f.put(r+0x50+12,7u32);
    f.put(c+0x47a38,a); f.put(c+CTX_TAIL_A,a);
    f.put(c+CTX_POOL+0x10,0x178+node_size_a(4) as u32);
    let a_before=unsafe {std::slice::from_raw_parts(a as *const u8,node_size_a(4) as usize)}.to_vec();
    f.compare(range,0x105);
    assert_eq!(f.get::<usize>(r+8),a);
    assert_eq!(unsafe {std::slice::from_raw_parts(a as *const u8,a_before.len())},a_before);
    f.compare(range,0x49);
}

#[test]
fn b196_resolver_b_suppression_and_pressure_refuse_without_partial_allocation() {
    let mut f=BPublishFixture::new(1);
    let c=f.ctx(); let pool=c+CTX_POOL;
    f.put(c+CTX_NO_CHAIN_B,1u8);
    let before=f.snapshot();
    assert!(f.publish(FULL,5));
    assert!(f.snapshot()==before);
    f.put(c+CTX_NO_CHAIN_B,0u8);
    f.put(pool+0x10,0xff0u32);
    f.refuse(FULL,5); // native wrap/wait
    f.put(pool+0x10,0x178u32);
    f.compare(FULL,5);
    // Existing packed publication remains possible with no new space.
    f.put(pool+0x10,0xff0u32);
    f.compare(FULL,0x105);
}

#[test]
fn b196_resolver_b_refuses_disconnected_stale_or_cross_chain_identity() {
    let mut f=BPublishFixture::new(1);
    let c=f.ctx(); let r=f.record();
    f.put(c+CTX_TAIL_B,f.base()+0x180);
    f.refuse(FULL,5);
    f.put(c+CTX_TAIL_B,c+0x47a40);
    f.compare(FULL,5);
    let node=f.get::<usize>(r+0x30);
    f.put(r+0x30,node+8);
    f.refuse(FULL,5);
    f.put(r+0x30,node);
    f.put(c+0x47a38,node);
    f.put(c+CTX_TAIL_A,node);
    f.put(r+8,node);
    f.refuse(FULL,5);
    f.put(c+0x47a38,0usize);
    f.put(c+CTX_TAIL_A,c+0x47a38);
    f.put(r+8,0usize);
    f.put(node,node);
    f.refuse(FULL,5);
    f.put(node,0usize);
    f.put(c+LIST_GFX+0x58,node);
    f.refuse(FULL,5);
}

#[test]
fn b194_resolver_state_leaf_matches_existing_tracker_core_on_single_entries() {
    // Use the model's virtual emitter to observe its actual range and
    // exact old/new state arguments without executing a native command.
    // Mode 2 suppresses B allocation here; the resolver's separate
    // live-leaf fixture exercises the retained B callback order.
    for (levels, array, range, index) in [
        (1,1,FULL,0),
        (2,2,Range {w0:0x21,w1:0x21,w2:0x2002},3),
        (2,2,Range {w0:0x31,w1:0x31,w2:0x2002},3),
    ] {
        let nsub = usize::from(levels)*usize::from(array);
        let fields = RangeTex { array, dim:2, format:1, levels };
        let (selected, emit_range, pm) = resolver_one_range(nsub,0x980,fields,range).unwrap();
        assert_eq!(selected,index);
        for mode in 0..=2 {
            for flag in 0..=1 {
                for old in [1,2,5,0x14,0x15,0x10000005,0x20000005,0x30000005] {
                    for usage in [0,3,4,12,13,31,0x105,0x145,0x85] {
                        let mut f = world(0xDEAD00);
                        f.put(CTX+CTX_MODE,&[mode]);
                        f.put(CTX+CTX_NO_CHAIN_B,&[1]);
                        let (tex,rec) = texture(&mut f,0,levels,array,old,7);
                        let (need,new,_) = resolver_one_state(mode,old,usage,flag,pm,|id| id);
                        assert_eq!(track(&mut f,CTX,flag,tex,range,usage,1),need);
                        assert!(f.wrote.is_empty() && f.effects.is_empty(), "probe must not emit or write");
                        assert_eq!(track(&mut f,CTX,flag,tex,range,usage,0),need);
                        let mut expected = vec![(old,7);nsub];
                        if need { expected[index] = (new,7); }
                        assert_eq!(column(&f,rec,nsub),expected);
                        if need {
                            assert_eq!(f.virtual_ranges,[emit_range]);
                            assert_eq!(f.effects,[format!("virtual 0xdead00 {old:#x} {new:#x}")]);
                        } else {
                            assert!(f.virtual_ranges.is_empty() && f.wrote.is_empty());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_known_texture_with_the_same_usage_changes_nothing() {
    let mut f = world(EMIT_GFX_THUNK);
    let (tex, rec) = texture(&mut f, 0, 1, 1, 5, 7);
    front(&mut f, CTX, 0, tex, FULL, 5);
    assert_eq!(column(&f, rec, 1), vec![(5, 7)]);
    assert_eq!(f.r32(CTX + LIST_GFX + L_GROUP_COUNT), 0, "no barrier");
    assert_eq!(
        f.r64(CTX + CTX_TAIL_A),
        (CTX + 0x47A38) as u64,
        "no first-use node"
    );
}

#[test]
fn a_known_texture_with_another_usage_gets_a_texture_barrier() {
    let mut f = world(EMIT_GFX_THUNK);
    let (tex, rec) = texture(&mut f, 0, 1, 1, 5, 7);
    front(&mut f, CTX, 0, tex, FULL, 6);
    assert_eq!(
        column(&f, rec, 1),
        vec![(6, 7)],
        "the state moves, the epoch stays"
    );
    let l = CTX + LIST_GFX;
    assert_eq!(f.r32(l + L_GROUP_COUNT), 1);
    assert_eq!(f.r32(l + L_TEX_COUNT), 1);
    assert_eq!(f.r32(l + L_GROUPS), 1, "a texture group");
    assert_eq!(f.r32(l + L_GROUPS + 4), 1);
    let at = l + L_TEX_BARRIERS + 64;
    assert_eq!(f.r64(l + L_GROUPS + 8), at as u64);
    assert_eq!(
        (f.r32(at), f.r32(at + 4)),
        (
            batch2::usage_sync(5, true, false),
            batch2::usage_sync(6, true, false)
        )
    );
    assert_eq!(
        (f.r32(at + 16), f.r32(at + 20)),
        (layout(5, 0), layout(6, 0))
    );
    assert_eq!(f.r64(at + 0x18), 0x7000_0000_0000);
    assert_eq!(
        f.r32(at + 0x20),
        0xFFFF_FFFF,
        "the whole range: a whole-resource barrier"
    );
    assert_eq!(f.r32(at + 0x34), 0);
    assert_eq!(f.r8(CTX + CTX_FLAGS) & 2, 2);
}

#[test]
fn an_unknown_texture_gets_a_first_use_node_and_no_barrier() {
    let mut f = world(EMIT_GFX_THUNK);
    let (tex, rec) = texture(&mut f, 0, 1, 1, 9, 6);
    f.put32(rec + 0x50 + 3 * 4, 6);
    front(&mut f, CTX, 0, tex, FULL, 6);
    assert_eq!(column(&f, rec, 1), vec![(6, 7)], "state and epoch set");
    assert_eq!(
        f.r32(CTX + LIST_GFX + L_GROUP_COUNT),
        0,
        "no barrier: the resolver at list close places it"
    );
    // a chain A node of 0x12 bytes: next 0, the texture, the usage in the first 10 bits
    let node = f.r64(rec + 8) as usize;
    assert_eq!(node, (POOL + 0x100 + 7) & !7);
    assert_eq!(f.r64(CTX + 0x47A38), node as u64, "the head slot");
    assert_eq!(f.r64(CTX + CTX_TAIL_A), node as u64);
    assert_eq!(f.r64(node), 0);
    assert_eq!(f.r64(node + 8), tex as u64);
    assert_eq!(f.r16(node + 0x10) & 0x3FF, 6);
    assert_eq!(
        f.r32(rec + 0x50 + 3 * 4),
        7,
        "the record's epoch for this context"
    );
    assert_eq!(
        f.r32(CTX + CTX_POOL + 0x10),
        (node as u32 + 0x12) - POOL as u32
    );
    // the same texture again in this list: the node is reused
    let tail = f.r64(CTX + CTX_TAIL_A);
    front(&mut f, CTX, 0, tex, FULL, 5);
    assert_eq!(f.r64(CTX + CTX_TAIL_A), tail, "no new node");
}

#[test]
fn the_compute_class_uses_the_compute_list() {
    let mut f = world(EMIT_COMPUTE_THUNK);
    let (tex, _) = texture(&mut f, 0, 1, 1, 5, 7);
    front(&mut f, CTX, 0, tex, FULL, 6);
    assert_eq!(f.r32(CTX + LIST_COMPUTE + L_GROUP_COUNT), 1);
    assert_eq!(f.r32(CTX + LIST_GFX + L_GROUP_COUNT), 0);
}

#[test]
fn a_range_of_subresources_moves_each_known_one() {
    let mut f = world(EMIT_GFX_THUNK);
    let (tex, rec) = texture(&mut f, 0, 3, 2, 5, 7);
    // mips 1..2 of slice 1
    let r = Range {
        w0: (1 << 5) | 1,
        w1: (1 << 5) | 2,
        w2: (3 << 12) | 2,
    };
    front(&mut f, CTX, 0, tex, r, 6);
    let col = column(&f, rec, 6);
    let moved: Vec<usize> = (0..6).filter(|&i| col[i].0 == 6).collect();
    assert_eq!(moved, vec![4, 5], "slice 1, mips 1 and 2");
}

// The public model's plane-dependent usage rules must not change just
// because another subresource in the same range has an old epoch.
#[test]
fn plane_selection_mixed_second_plane_does_not_add_transition() {
    for (thunk, list) in [(EMIT_GFX_THUNK, LIST_GFX), (EMIT_COMPUTE_THUNK, LIST_COMPUTE)] {
        let r = Range { w0: 0x10, w1: 0x22, w2: 0x2001 };
        for usage in [3, 4] {
            assert!(!need_barrier(2, 0x15, usage, 2, identity));
            assert!(need_barrier(2, 0x15, usage, 1, identity));
            let mut known = world(thunk);
            let (tex, rec) = texture(&mut known, 0, 2, 1, 0x15, 7);
            known.put(tex + 0xE, &[0x40]);
            known.put(tex + 0x3F, &[0x14]);
            front(&mut known, CTX, 0, tex, r, usage as u16);
            assert_eq!(column(&known, rec, 2), vec![(0x15, 7); 2]);
            assert_eq!(known.r32(CTX + list + L_TEX_COUNT), 0);

            let mut mixed = world(thunk);
            let (tex, rec) = texture(&mut mixed, 0, 2, 1, 0x15, 7);
            mixed.put(tex + 0xE, &[0x40]);
            mixed.put(tex + 0x3F, &[0x14]);
            mixed.put32(rec + 0x84 + 7 * 8 + 4, 6);
            front(&mut mixed, CTX, 0, tex, r, usage as u16);
            assert_eq!(column(&mixed, rec, 2), vec![(0x15, 7), (1, 7)]);
            assert_eq!(mixed.r32(CTX + list + L_TEX_COUNT), 0);
            let a = mixed.r64(rec + 8) as usize;
            assert_ne!(a, 0);
            assert_eq!((mixed.r32(a + 0x10) >> 10) & 0x3FF, 1);
            assert_eq!(mixed.r64(rec + 0x30), 0, "no last-state node needed");
        }
    }
}

#[test]
fn plane_selection_mixed_both_planes_does_not_lose_transition() {
    for (thunk, list) in [(EMIT_GFX_THUNK, LIST_GFX), (EMIT_COMPUTE_THUNK, LIST_COMPUTE)] {
        let r = Range { w0: 0, w1: 0x32, w2: 0x2001 };
        for usage in [3, 4] {
            assert!(need_barrier(2, 0x14, usage, 3, identity));
            assert!(!need_barrier(2, 0x14, usage, 1, identity));
            let mut mixed = world(thunk);
            let (tex, rec) = texture(&mut mixed, 0, 2, 1, 0x14, 7);
            mixed.put(tex + 0xE, &[0x40]);
            mixed.put(tex + 0x3F, &[0x14]);
            mixed.put32(rec + 0x84 + 7 * 8 + 4, 6);
            front(&mut mixed, CTX, 0, tex, r, usage as u16);
            assert_eq!(column(&mixed, rec, 2), vec![(1, 7), (1, 7)]);
            let l = CTX + list;
            assert_eq!(mixed.r32(l + L_TEX_COUNT), 2, "one transition split over two planes");
            for (i, plane) in [(1, 0), (2, 1)] {
                let at = l + L_TEX_BARRIERS + i * 64;
                assert_eq!(mixed.r32(at + 0x20), 0, "only the previously known mip");
                assert_eq!(mixed.r32(at + 0x30), plane);
            }
            let b = mixed.r64(rec + 0x30) as usize;
            assert_ne!(b, 0);
            assert_eq!(mixed.r32(b + 0x10) & 0x3FFFF, 1, "only known mip gets a chain B update");
        }
    }
}

#[test]
fn plane_selection_first_plane_control() {
    let mut f = world(EMIT_GFX_THUNK);
    let (tex, rec) = texture(&mut f, 0, 2, 1, 0x14, 7);
    f.put(tex + 0xE, &[0x40]);
    f.put(tex + 0x3F, &[0x14]);
    f.put32(rec + 0x84 + 7 * 8 + 4, 6);
    front(&mut f, CTX, 0, tex, Range { w0: 0, w1: 0x22, w2: 0x2001 }, 3);
    assert_eq!(column(&f, rec, 2), vec![(0x14, 7), (1, 7)]);
    assert_eq!(f.r32(CTX + LIST_GFX + L_TEX_COUNT), 0);
}

#[test]
fn plane_selection_virtual_emit_receives_each_original_mask() {
    for (w0, w1) in [(0, 0x22), (0x10, 0x22), (0, 0x32)] {
        let mut f = world(0xDEAD00);
        let (tex, rec) = texture(&mut f, 0, 3, 2, 5, 7);
        f.put(tex + 0xE, &[0x40]);
        f.put(tex + 0x3F, &[0x14]);
        let r = Range { w0: 0x21 | w0, w1, w2: 0x3002 };
        assert!(track(&mut f, CTX, 0, tex, r, 6, 1));
        assert!(f.virtual_ranges.is_empty());
        assert!(f.wrote.is_empty(), "probe is read-only");
        assert!(track(&mut f, CTX, 0, tex, r, 6, 0));
        assert_eq!(f.virtual_ranges, vec![
            Range { w0: 0x21 | w0, w1: 0x21 | (w1 & 0x10), w2: 0x3000 },
            Range { w0: 0x22 | w0, w1: 0x21 | (w1 & 0x10), w2: 0x3000 },
        ]);
        assert_eq!(column(&f, rec, 6), vec![(5, 7), (5, 7), (5, 7), (5, 7), (6, 7), (6, 7)]);
    }
}

#[test]
fn a_full_array_flushes_first() {
    let mut f = world(EMIT_GFX_THUNK);
    f.overflow_clears = true;
    let (tex, _) = texture(&mut f, 0, 1, 1, 5, 7);
    let l = CTX + LIST_GFX;
    f.put32(l + L_GROUP_COUNT, 1);
    f.put32(l + L_GROUPS, 1);
    f.put32(l + L_TEX_COUNT, 0x400);
    front(&mut f, CTX, 0, tex, FULL, 6);
    assert_eq!(f.effects.len(), 1);
    assert_eq!(
        f.r32(l + L_TEX_COUNT),
        1,
        "the new barrier is the first of the new array"
    );
    assert_eq!(f.r32(l + L_GROUP_COUNT), 1);
}

#[test]
fn a_group_of_another_type_starts_a_new_one() {
    let mut f = world(EMIT_GFX_THUNK);
    let (tex, _) = texture(&mut f, 0, 1, 1, 5, 7);
    let l = CTX + LIST_GFX;
    f.put32(l + L_GROUP_COUNT, 1);
    f.put32(l + L_GROUPS, 2); // a buffer group
    f.put32(l + L_GROUPS + 4, 3);
    front(&mut f, CTX, 0, tex, FULL, 6);
    assert_eq!(f.r32(l + L_GROUP_COUNT), 2);
    assert_eq!(f.r32(l + L_GROUPS + 16), 1);
    assert_eq!(f.r32(l + L_GROUPS + 4), 3, "the buffer group is left alone");
}

#[test]
fn barrier_order_full_buffer_array_flushes_before_new_group() {
    // The earlier public BARRIER_ADD model refuses a full array even if
    // there is room for another group: the original flushes first.
    assert_eq!(super::super::batch3::barrier_slot(2, 1, MAX_BARRIERS), None);
    assert_eq!(super::super::batch3::barrier_slot(0, 0, 0), Some((1, true, 1)));
    for (thunk, flavor) in [(EMIT_GFX_THUNK, GFX), (EMIT_COMPUTE_THUNK, COMPUTE)] {
        let mut f = world(thunk);
        f.overflow_clears = true;
        let (tex, _) = texture(&mut f, 0, 1, 1, 5, 7);
        let l = CTX + flavor.list_off;
        let unused_group = l + L_GROUPS + 32;
        let untouched = 0x1122_3344_5566_7788;
        f.put32(l + L_GROUP_COUNT, 2);
        f.put32(l + L_GROUPS, 2);
        f.put32(l + L_GROUPS + 4, MAX_BARRIERS);
        f.put64(l + L_GROUPS + 8, (l + L_BUF_BARRIERS + 40) as u64);
        f.put32(l + L_GROUPS + 16, 1);
        f.put32(l + L_GROUPS + 20, 1);
        f.put64(l + L_GROUPS + 24, (l + L_TEX_BARRIERS + 64) as u64);
        f.put32(l + L_BUF_COUNT, MAX_BARRIERS);
        f.put32(l + L_TEX_COUNT, 1);
        f.put64(unused_group, untouched);
        append_buffer(&mut f, flavor, CTX, l, 5, 6, tex);
        assert_eq!(f.effects.len(), 1);
        assert_eq!(f.overflow_next_group, vec![untouched], "no new group writes before flush");
        assert_eq!(f.r64(unused_group), untouched, "no abandoned group header");
        assert_eq!(f.r32(l + L_GROUP_COUNT), 1);
        assert_eq!(f.r32(l + L_BUF_COUNT), 1);
        assert_eq!(f.r32(l + L_GROUPS), 2);
        assert_eq!(f.r64(l + L_GROUPS + 8), (l + L_BUF_BARRIERS + 40) as u64);
    }
}

#[test]
fn barrier_order_full_texture_array_flushes_before_new_group() {
    for (thunk, flavor) in [(EMIT_GFX_THUNK, GFX), (EMIT_COMPUTE_THUNK, COMPUTE)] {
        let mut f = world(thunk);
        f.overflow_clears = true;
        let (tex, _) = texture(&mut f, 0, 1, 1, 5, 7);
        let l = CTX + flavor.list_off;
        let unused_group = l + L_GROUPS + 32;
        let untouched = 0x1122_3344_5566_7788;
        f.put32(l + L_GROUP_COUNT, 2);
        f.put32(l + L_GROUPS, 1);
        f.put32(l + L_GROUPS + 4, MAX_BARRIERS);
        f.put64(l + L_GROUPS + 8, (l + L_TEX_BARRIERS + 64) as u64);
        f.put32(l + L_GROUPS + 16, 2);
        f.put32(l + L_GROUPS + 20, 1);
        f.put64(l + L_GROUPS + 24, (l + L_BUF_BARRIERS + 40) as u64);
        f.put32(l + L_TEX_COUNT, MAX_BARRIERS);
        f.put32(l + L_BUF_COUNT, 1);
        f.put64(unused_group, untouched);
        emit_texture(&mut f, flavor, l, tex, 5, 6, FULL);
        assert_eq!(f.effects.len(), 1);
        assert_eq!(f.overflow_next_group, vec![untouched]);
        assert_eq!(f.r64(unused_group), untouched);
        assert_eq!(f.r32(l + L_GROUP_COUNT), 1);
        assert_eq!(f.r32(l + L_TEX_COUNT), 1);
        assert_eq!(f.r32(l + L_GROUPS), 1);
        assert_eq!(f.r64(l + L_GROUPS + 8), (l + L_TEX_BARRIERS + 64) as u64);
    }
}

#[test]
fn barrier_order_payload_is_complete_before_counters_and_pending_flag() {
    for (thunk, flavor) in [(EMIT_GFX_THUNK, GFX), (EMIT_COMPUTE_THUNK, COMPUTE)] {
        for kind in 0..3 {
            let mut f = world(thunk);
            let (tex, _) = texture(&mut f, 0, 1, 1, 5, 7);
            let l = CTX + flavor.list_off;
            let (count, last_field) = if kind == 0 {
                append_buffer(&mut f, flavor, CTX, l, 5, 6, tex);
                (L_BUF_COUNT, L_BUF_BARRIERS + 40 + 32)
            } else {
                let r = if kind == 1 { FULL } else { Range { w0: 0, w1: 0x21, w2: 0x1001 } };
                emit_texture(&mut f, flavor, l, tex, 5, 6, r);
                (L_TEX_COUNT, L_TEX_BARRIERS + 64 + 0x38)
            };
            let order = |a| f.write_order.iter().position(|&b| b == a).unwrap();
            assert!(order(l + last_field) < order(l + count), "record before barrier count");
            assert!(order(l + count) < order(l + L_GROUP_COUNT), "count before group count");
            assert!(order(l + L_GROUP_COUNT) < order(CTX + CTX_FLAGS), "group count before pending flag");
            assert_eq!(f.r32(l + count), 1);
            assert_eq!(f.r8(CTX + CTX_FLAGS) & 2, 2);
        }
    }
}

#[test]
fn barrier_order_full_group_array_can_join_existing_kind() {
    assert_eq!(super::super::batch3::barrier_slot(MAX_GROUPS, 2, 1), Some((MAX_GROUPS, false, 2)));
    let mut f = world(EMIT_GFX_THUNK);
    let (tex, _) = texture(&mut f, 0, 1, 1, 5, 7);
    let l = CTX + LIST_GFX;
    let last = l + L_GROUPS + (MAX_GROUPS as usize - 1) * 16;
    f.put32(l + L_GROUP_COUNT, MAX_GROUPS);
    f.put32(last, 2);
    f.put32(last + 4, 1);
    f.put64(last + 8, (l + L_BUF_BARRIERS + 40) as u64);
    f.put32(l + L_BUF_COUNT, 1);
    append_buffer(&mut f, GFX, CTX, l, 5, 6, tex);
    assert!(f.effects.is_empty());
    assert_eq!(f.r32(l + L_GROUP_COUNT), MAX_GROUPS);
    assert_eq!(f.r32(l + L_BUF_COUNT), 2);
    assert_eq!(f.r32(last + 4), 2);
    assert_eq!(f.r64(last + 8), (l + L_BUF_BARRIERS + 40) as u64);
}

#[test]
fn barrier_order_alias_member_finishes_before_root_flush_and_transition() {
    // The documented alias contract moves the member to 0x11c before
    // emitting the root's transition out of 0x1c. Arrange for the root to
    // exhaust its array, after the member has joined a buffer group.
    let mut f = world(EMIT_GFX_THUNK);
    f.overflow_clears = true;
    let (root, root_rec) = texture(&mut f, 0, 1, 1, 0x1C, 7);
    let (member, member_rec) = texture(&mut f, 1, 1, 1, 5, 7);
    f.put16(member + 0x10, 0);
    let group = 0x6000_0000;
    f.put64(root + 0x30, group as u64);
    f.put64(group, 2);
    f.put32(group + 0x14, 1);
    f.put64(group + 0x18, member as u64);
    let l = CTX + LIST_GFX;
    f.put32(l + L_GROUP_COUNT, 2);
    f.put32(l + L_GROUPS, 1);
    f.put32(l + L_GROUPS + 4, MAX_BARRIERS);
    f.put64(l + L_GROUPS + 8, (l + L_TEX_BARRIERS + 64) as u64);
    f.put32(l + L_GROUPS + 16, 2);
    f.put32(l + L_GROUPS + 20, 1);
    f.put64(l + L_GROUPS + 24, (l + L_BUF_BARRIERS + 40) as u64);
    f.put32(l + L_TEX_COUNT, MAX_BARRIERS);
    f.put32(l + L_BUF_COUNT, 1);
    let untouched = 0x1122_3344_5566_7788;
    f.put64(l + L_GROUPS + 32, untouched);
    front(&mut f, CTX, 0, root, FULL, 5);
    assert_eq!(f.overflow_counts, vec![(2, MAX_BARRIERS, 2)]);
    assert_eq!(f.overflow_last_buffer_resource, vec![f.r64(member + 0x20)]);
    assert_eq!(f.overflow_next_group, vec![untouched]);
    assert_eq!(f.r32(l + L_TEX_COUNT), 1);
    assert_eq!(f.r32(l + L_BUF_COUNT), 0);
    assert_eq!(f.r64(l + L_TEX_BARRIERS + 64 + 0x18), f.r64(root + 0x20));
    assert_eq!(f.r32(l + L_TEX_BARRIERS + 64 + 0x38), 1);
    assert_eq!(column(&f, root_rec, 1), vec![(5, 7)]);
    assert_eq!(column(&f, member_rec, 1), vec![(0x1000_001C, 7)]);
}

#[test]
fn compute_alias_callback_keeps_its_exact_arguments_and_runs_before_root_flush() {
    let mut f = world(EMIT_COMPUTE_THUNK);
    f.overflow_clears = true;
    let (root, _) = texture(&mut f, 0, 1, 1, 0x1C, 7);
    let (member, _) = texture(&mut f, 1, 1, 1, 5, 7);
    let group = 0x6000_0000;
    f.put64(root + 0x30, group as u64);
    f.put64(group, 2);
    f.put32(group + 0x14, 1);
    f.put64(group + 0x18, member as u64);

    let list = CTX + LIST_COMPUTE;
    f.put32(list + L_GROUP_COUNT, 1);
    f.put32(list + L_GROUPS, 1);
    f.put32(list + L_GROUPS + 4, MAX_BARRIERS);
    f.put64(list + L_GROUPS + 8, (list + L_TEX_BARRIERS + 64) as u64);
    f.put32(list + L_TEX_COUNT, MAX_BARRIERS);

    emit_texture(&mut f, COMPUTE, list, root, 0x1C, 5, FULL);

    assert_eq!(f.alias_compute, vec![(CTX, 0, member, FULL, 0x11C)]);
    assert_eq!(
        f.effects,
        vec![format!("alias_c {member:#x}"), format!("overflow {:#x}", COMPUTE.list_off)],
        "the alias member transition finishes before the root's full-array flush"
    );
    assert_eq!(f.r32(list + L_TEX_COUNT), 1, "the root barrier follows the flush");
    assert_eq!(
        f.r64(list + L_GROUPS + 8),
        (list + L_TEX_BARRIERS + 64) as u64
    );
}

#[test]
fn compute_alias_callback_is_skipped_for_member_roots_and_disabled_contexts() {
    for disable in [false, true] {
        let mut f = world(EMIT_COMPUTE_THUNK);
        let (root, _) = texture(&mut f, 0, 1, 1, 0x1C, 7);
        let (member, _) = texture(&mut f, 1, 1, 1, 5, 7);
        let group = 0x6000_0000;
        f.put64(root + 0x30, group as u64);
        f.put64(group, 2);
        f.put32(group + 0x14, 1);
        f.put64(group + 0x18, member as u64);
        if disable {
            f.put(CTX + CTX_ENABLE, &[0]);
        } else {
            f.put(root + 0x10, &[0x84]);
        }

        emit_texture(
            &mut f,
            COMPUTE,
            CTX + LIST_COMPUTE,
            root,
            0x1C,
            5,
            FULL,
        );
        assert!(f.alias_compute.is_empty(), "disable={disable}");
    }
}

#[test]
fn b152_compute_alias_never_initializes_unknown_entries() {
    for (levels, array, known) in [(1,1,vec![]),(1,1,vec![0]),
        (2,2,vec![]),(2,2,vec![0,1,2,3]),(2,2,vec![0,3])] {
        let mut f=world(EMIT_COMPUTE_THUNK);
        let nsub=usize::from(levels)*usize::from(array);
        let (tex,rec)=texture(&mut f,0,levels,array,5,6);
        for &i in &known {
            f.put32(rec+0x88+(3*nsub+i)*8,7);
        }
        assert!(compute_alias_known(&mut f,CTX,0,tex,FULL,0x11c));
        let expected:Vec<_>=(0..nsub).map(|i|if known.contains(&i) {(0x1000_001c,7)} else {(5,6)}).collect();
        assert_eq!(column(&f,rec,nsub),expected);
        assert_eq!(f.r64(CTX+CTX_TAIL_A),(CTX+0x47a38) as u64);
        if known.is_empty() {
            assert_eq!(f.r32(CTX+LIST_COMPUTE+L_GROUP_COUNT),0);
        }
    }
}

#[test]
fn b152_compute_alias_member_finishes_before_root_barrier_flush() {
    let mut f=world(EMIT_COMPUTE_THUNK);
    f.alias_compute_native=true;
    f.overflow_clears=true;
    let (root,root_rec)=texture(&mut f,0,1,1,0x1c,7);
    let (member,member_rec)=texture(&mut f,1,1,1,5,7);
    f.put16(member+0x10,0);
    let group=0x6000_0000;
    f.put64(root+0x30,group as u64);
    f.put64(group,2);
    f.put32(group+0x14,1);
    f.put64(group+0x18,member as u64);
    let l=CTX+LIST_COMPUTE;
    f.put32(l+L_GROUP_COUNT,2);
    f.put32(l+L_GROUPS,1);
    f.put32(l+L_GROUPS+4,MAX_BARRIERS);
    f.put64(l+L_GROUPS+8,(l+L_TEX_BARRIERS+64) as u64);
    f.put32(l+L_GROUPS+16,2);
    f.put32(l+L_GROUPS+20,1);
    f.put64(l+L_GROUPS+24,(l+L_BUF_BARRIERS+40) as u64);
    f.put32(l+L_TEX_COUNT,MAX_BARRIERS);
    f.put32(l+L_BUF_COUNT,1);
    front(&mut f,CTX,0,root,FULL,5);
    assert_eq!(f.overflow_counts,vec![(2,MAX_BARRIERS,2)]);
    assert_eq!(f.overflow_last_buffer_resource,vec![f.r64(member+0x20)]);
    assert_eq!(column(&f,root_rec,1),vec![(5,7)]);
    assert_eq!(column(&f,member_rec,1),vec![(0x1000_001c,7)]);
    assert_eq!(f.r64(CTX+CTX_TAIL_A),(CTX+0x47a38) as u64);
}

#[test]
fn a_context_of_another_class_is_asked_to_emit() {
    let mut f = world(0xDEAD00);
    let (tex, rec) = texture(&mut f, 0, 1, 1, 5, 7);
    front(&mut f, CTX, 0, tex, FULL, 6);
    assert_eq!(f.effects, vec![format!("virtual {:#x} 0x5 0x6", 0xDEAD00)]);
    assert_eq!(column(&f, rec, 1), vec![(6, 7)]);
}

#[test]
fn chain_b_is_recorded_in_mode_2_only() {
    let mut f = world(EMIT_GFX_THUNK);
    let (tex, rec) = texture(&mut f, 0, 1, 1, 5, 7);
    front(&mut f, CTX, 0, tex, FULL, 6);
    let node = f.r64(rec + 0x28 + 8) as usize;
    assert_ne!(node, 0, "mode 2 records the last state");
    assert_eq!(f.r64(node + 8), tex as u64);
    assert_eq!(f.r16(node + 0x10) & 0x1FF, 6);
    let mut g = world(EMIT_GFX_THUNK);
    g.put(CTX + CTX_MODE, &[1]);
    let (tex, rec) = texture(&mut g, 0, 1, 1, 5, 7);
    front(&mut g, CTX, 0, tex, FULL, 6);
    assert_eq!(g.r64(rec + 0x28 + 8), 0, "mode 1 records nothing");
}

// A mixed first-use range should have the same first/last-state chains
// and in-list barriers as recording the individual subresources, with
// unknown entries first as in the documented front-end contract.
fn compare_mixed_first_uses(usage: u16, flag: u8, mode: u8, thunk: usize, list: usize) {
    let make = || {
        let mut f = world(thunk);
        f.put(CTX + CTX_MODE, &[mode]);
        let (tex, rec) = texture(&mut f, 0, 4, 1, 5, 7);
        let col = rec + 0x84 + 3 * 4 * 8;
        f.put32(col + 8 + 4, 6);
        f.put32(col + 24 + 4, 6);
        f.put32(col + 16, 6);
        (f, tex, rec)
    };
    let (mut expected, tex, rec) = make();
    let one = |mip| Range { w0: mip, w1: 0x21, w2: 0x4001 };
    for mip in [1, 3, 0, 2] {
        front(&mut expected, CTX, flag, tex, one(mip), usage);
    }
    let (mut actual, tex, _) = make();
    front(&mut actual, CTX, flag, tex, FULL, usage);
    let l = CTX + list;
    assert_eq!(column(&actual, rec, 4), column(&expected, rec, 4));
    assert_eq!(actual.r32(l + L_TEX_COUNT), expected.r32(l + L_TEX_COUNT),
        "only previously known mips may emit in-list barriers");
    for i in 1..=expected.r32(l + L_TEX_COUNT) as usize {
        let at = l + L_TEX_BARRIERS + i * 64;
        for off in (0..60).step_by(4) {
            assert_eq!(actual.r32(at + off), expected.r32(at + off), "barrier {i} field {off}");
        }
    }
    let a = actual.r64(rec + 8) as usize;
    let b = actual.r64(rec + 0x30) as usize;
    assert_ne!(a, 0);
    assert_eq!(actual.r64(a + 0x10) & 0xFF_FFFF_FFFF,
        expected.r64(expected.r64(rec + 8) as usize + 0x10) & 0xFF_FFFF_FFFF);
    assert_eq!(b != 0, expected.r64(rec + 0x30) != 0);
    if b != 0 {
        assert_eq!(actual.r64(b + 0x10) & 0xF_FFFF_FFFF,
            expected.r64(expected.r64(rec + 0x30) as usize + 0x10) & 0xF_FFFF_FFFF);
    }
}

#[test]
fn mixed_first_use_forced_uav_is_not_a_second_use() {
    for (thunk, list) in [(EMIT_GFX_THUNK, LIST_GFX), (EMIT_COMPUTE_THUNK, LIST_COMPUTE)] {
        for mode in [1, 2] {
            compare_mixed_first_uses(5, 1, mode, thunk, list);
        }
    }
}

#[test]
fn mixed_first_use_forced_transition_does_not_publish_unknown_mips() {
    compare_mixed_first_uses(6, 1, 2, EMIT_GFX_THUNK, LIST_GFX);
}

#[test]
fn mixed_first_use_unforced_control() {
    compare_mixed_first_uses(5, 0, 2, EMIT_GFX_THUNK, LIST_GFX);
    compare_mixed_first_uses(6, 0, 2, EMIT_COMPUTE_THUNK, LIST_COMPUTE);
}

#[test]
fn bits_are_packed_ten_and_nine_per_subresource() {
    let mut f = world(EMIT_GFX_THUNK);
    let node = POOL + 0x1000;
    for i in 0..0x30 {
        f.put(node + i, &[0xFF]);
    }
    set_bits_a(&mut f, node, 5, 0x1AB, 0);
    let bits = f.r64(node + 0x10 + 6);
    assert_eq!(
        (bits >> 2) & 0x3FF,
        0x1AB,
        "subresource 5 starts at bit 50 of the area"
    );
    set_bits_b(&mut f, node, 7, 0x0CD);
    let bits = f.r64(node + 0x10 + 7);
    assert_eq!((bits >> 7) & 0x1FF, 0xCD, "subresource 7 starts at bit 63");
}

// ---- the offline check against the title's own instructions ----

struct Case {
    name: String,
    func: String,
    args: Vec<u64>,
    ret: Option<u64>,
    mem: Vec<(usize, Vec<u8>)>,
    written: Vec<(usize, Vec<u8>)>,
}

fn unhex(s: &str) -> Vec<u8> {
    assert!(
        s.len().is_multiple_of(2),
        "vector bytes must contain whole hex pairs"
    );
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
        .collect()
}

fn parse(text: &str) -> Vec<Case> {
    let hex = |s: &str| u64::from_str_radix(s, 16).unwrap();
    let mut out = Vec::new();
    let mut cur: Option<Case> = None;
    for line in text.lines() {
        let w: Vec<&str> = line.split(' ').collect();
        match w[0] {
            "CASE" => {
                assert!(cur.is_none(), "vector CASE before the previous END");
                cur = Some(Case {
                    name: w[1].to_string(),
                    func: w[2].to_string(),
                    args: w[3].split(',').map(hex).collect(),
                    ret: (w[4] != "-").then(|| hex(w[4])),
                    mem: vec![],
                    written: vec![],
                })
            }
            "MEM" => cur
                .as_mut()
                .unwrap()
                .mem
                .push((hex(w[1]) as usize, unhex(w[2]))),
            "WRITTEN" => cur
                .as_mut()
                .unwrap()
                .written
                .push((hex(w[1]) as usize, unhex(w[2]))),
            "END" => out.push(cur.take().unwrap()),
            _ => {}
        }
    }
    assert!(cur.is_none(), "vector file ends before END");
    assert!(!out.is_empty(), "vector file contains no complete cases");
    out
}

fn range_at(f: &Fake, a: usize) -> Range {
    Range {
        w0: f.r16(a),
        w1: f.r16(a + 2),
        w2: f.r16(a + 4),
    }
}

/// Runs one vector case; the error names the first difference.
fn run_case(c: &Case) -> Result<(), String> {
    let mut f = Fake::default();
    // the image's usage table is the identity for ids 0..=0x22; the title's inline code for the alias members writes
    // the state `0x1000001C` as a constant, so its read of the table's entry is not in the vector
    for i in 0..0x23u32 {
        f.put32(USAGE_STATE + i as usize * 4, i);
    }
    for (a, b) in &c.mem {
        f.put(*a, b);
    }
    let a = &c.args;
    let mut ret = None;
    match c.func.as_str() {
        "front" => {
            let r = range_at(&f, a[3] as usize);
            front(
                &mut f,
                a[0] as usize,
                a[1] as u8,
                a[2] as usize,
                r,
                a[4] as u16,
            );
        }
        "track" => {
            let r = range_at(&f, a[3] as usize);
            ret = Some(u64::from(track(
                &mut f,
                a[0] as usize,
                a[1] as u8,
                a[2] as usize,
                r,
                a[4] as u16,
                a[5] as u8,
            )));
        }
        "first_use" => {
            let r = range_at(&f, a[3] as usize);
            first_use(
                &mut f,
                a[0] as usize,
                a[1] as u8,
                a[2] as usize,
                r,
                a[4] as u16,
            );
        }
        "emit" | "emit_c" => {
            let r = range_at(&f, a[4] as usize);
            let fl = if c.func == "emit" { GFX } else { COMPUTE };
            emit_texture(
                &mut f,
                fl,
                a[0] as usize,
                a[1] as usize,
                a[2] as u32,
                a[3] as u32,
                r,
            );
        }
        "publish_b" => {
            let r = range_at(&f, a[2] as usize);
            publish_b(&mut f, a[0] as usize, a[1] as usize, r, a[3] as u32);
        }
        "b_node" => ret = Some(b_node(&mut f, a[0] as usize, a[1] as usize) as u64),
        "texb" => texture_barrier_from_desc(&mut f, a[0] as usize, a[1] as usize),
        "layout" => ret = Some(u64::from(layout(a[0] as u16, a[1] as u32))),
        "norm" => ret = Some(u64::from(normalise(a[0] as u8, a[1] as u32))),
        "need" => {
            let table = |id: u32| f.r32(USAGE_STATE + id as usize * 4);
            ret = Some(u64::from(need_barrier(
                a[0] as u8,
                a[2] as u32,
                a[3] as u32,
                a[1] as u32,
                table,
            )));
        }
        other => return Err(format!("unknown function {other}")),
    }
    if ret.is_some() && c.ret.is_none() {
        return Err("vector is missing the expected return value".into());
    }
    if let (Some(want), Some(got)) = (c.ret, ret) {
        let mask = match c.func.as_str() {
            "b_node" => u64::MAX,
            "layout" | "norm" => 0xFFFF_FFFF,
            "need" => 0xFF,
            _ => 1,
        };
        if want & mask != got & mask {
            return Err(format!(
                "the result differs: the original returned {:#x}, ours {:#x}",
                want & mask,
                got & mask
            ));
        }
    }
    if let Some(e) = f.effects.first() {
        return Err(format!("an effect the interpreter cannot follow: {e}"));
    }
    let mut expected: HashMap<usize, u8> = HashMap::new();
    for (a, b) in &c.written {
        for (i, x) in b.iter().enumerate() {
            expected.insert(a + i, *x);
        }
    }
    let mut addrs: Vec<usize> = expected.keys().chain(f.wrote.keys()).copied().collect();
    addrs.sort_unstable();
    addrs.dedup();
    for a in addrs {
        let ours = f.wrote.get(&a).copied().or_else(|| f.mem.get(&a).copied());
        let theirs = expected.get(&a).copied().or_else(|| f.mem.get(&a).copied());
        if ours != theirs {
            return Err(format!(
                "byte {a:#x}: the original left {theirs:x?}, ours {ours:x?} (initial {:x?}, the original wrote it: {}, ours wrote it: {})",
                f.mem.get(&a),
                expected.contains_key(&a),
                f.wrote.contains_key(&a)
            ));
        }
    }
    Ok(())
}

#[test]
fn vector_check_compares_the_expected_return_value() {
    let cases = parse(
        "CASE good norm 1,3 1\nEND\nCASE wrong norm 1,3 2\nEND\nCASE missing norm 1,3 -\nEND\n",
    );
    assert_eq!(cases.len(), 3);
    assert!(run_case(&cases[0]).is_ok());
    assert!(run_case(&cases[1]).unwrap_err().contains("result differs"));
    assert!(
        run_case(&cases[2])
            .unwrap_err()
            .contains("missing the expected return")
    );
}

#[test]
#[should_panic(expected = "no complete cases")]
fn vector_check_rejects_empty_input() {
    parse("");
}

#[test]
#[should_panic(expected = "ends before END")]
fn vector_check_rejects_truncated_input_after_a_valid_case() {
    parse("CASE good norm 1,3 1\nEND\nCASE truncated norm 1,3 1\n");
}

#[test]
#[should_panic(expected = "previous END")]
fn vector_check_rejects_overwritten_cases() {
    parse("CASE lost norm 1,3 1\nCASE good norm 1,3 1\nEND\n");
}

#[test]
#[should_panic(expected = "whole hex pairs")]
fn vector_check_rejects_incomplete_hex_bytes() {
    parse("CASE bad norm 1,3 1\nMEM 100 abc\nEND\n");
}

/// `VICTORY_L2_VECTORS=<file> cargo test -p victory-rhi tracker_model::tests::vectors -- --exact --ignored --nocapture`:
/// every case of a vector file made by an interpreter running the title's tracker instructions (kept outside the
/// repository: it is derived from the title) must come out byte for byte, results included.
#[test]
#[ignore]
fn vectors() {
    let path =
        std::env::var("VICTORY_L2_VECTORS").expect("set VICTORY_L2_VECTORS to the vector file");
    let cases = parse(&std::fs::read_to_string(path).unwrap());
    let (mut bad, mut per): (usize, HashMap<String, (usize, usize)>) = (0, HashMap::new());
    for c in &cases {
        let r = run_case(c);
        let e = per.entry(c.func.clone()).or_default();
        e.0 += 1;
        if let Err(why) = r {
            e.1 += 1;
            bad += 1;
            if bad <= 12 {
                eprintln!("MISMATCH {} {} args {:x?}: {why}", c.name, c.func, c.args);
            }
        }
    }
    eprintln!("cases per function (total, mismatches): {per:?}");
    assert_eq!(bad, 0, "{bad} of {} cases differ", cases.len());
}

#[test]
fn a_pool_that_needs_a_new_chunk_is_left_to_the_title() {
    let mut f = world(EMIT_GFX_THUNK);
    let (tex, rec) = texture(&mut f, 0, 1, 1, 9, 6);
    f.put32(rec + 0x50 + 3 * 4, 6);
    // the limit is above the cursor and not above the end of the block: the title's pool takes a new chunk
    f.put32(CTX + CTX_POOL + 0x20, 0x110);
    f.put32(CTX + CTX_POOL + 0x10, 0x100);
    front(&mut f, CTX, 0, tex, FULL, 6);
    assert!(f.effects[0].starts_with("pool_grow 0x1"), "{:?}", f.effects);
    // the title's function moved the cursor itself (here: nothing), the model takes the 4 extra bytes back
    assert_eq!(f.r32(CTX + CTX_POOL + 0x10), 0x100 - 4);
    assert_eq!(
        f.r64(rec + 8),
        0x7000_0000,
        "the block the title's pool gave"
    );
}

#[test]
fn the_dual_plane_split_makes_one_barrier_or_two() {
    // a depth-stencil texture (format 0x14, dual-plane bit): plane values that agree give one barrier for both planes,
    // others one per plane
    let mut f = world(EMIT_GFX_THUNK);
    let (tex, _) = texture(&mut f, 0, 1, 1, 0x15, 7);
    f.put(tex + 0xE, &[0x40]);
    f.put(tex + 0x3F, &[0x14]);
    let r = Range {
        w0: 0,
        w1: 0x21,
        w2: 0x1001,
    };
    emit_texture(&mut f, GFX, CTX + LIST_GFX, tex, 0x15, 0x13, r);
    let l = CTX + LIST_GFX;
    assert_eq!(
        f.r32(l + L_TEX_COUNT),
        2,
        "usages 0x15 and 0x13 differ between the planes: one barrier per plane"
    );
    let (a, b) = (l + L_TEX_BARRIERS + 64, l + L_TEX_BARRIERS + 128);
    assert_eq!(
        (f.r32(a + 0x30), f.r32(b + 0x30)),
        (0, 1),
        "first plane, second plane"
    );
    assert_eq!((f.r32(a + 0x34), f.r32(b + 0x34)), (1, 1));
    let mut g = world(EMIT_GFX_THUNK);
    let (tex, _) = texture(&mut g, 0, 1, 1, 0x6, 7);
    g.put(tex + 0xE, &[0x40]);
    g.put(tex + 0x3F, &[0x14]);
    emit_texture(&mut g, GFX, CTX + LIST_GFX, tex, 6, 7, r);
    assert_eq!(
        g.r32(l + L_TEX_COUNT),
        1,
        "equal values: one barrier for both planes"
    );
    assert_eq!(g.r32(l + L_TEX_BARRIERS + 64 + 0x34), 2, "two planes");
}

#[test]
fn leaving_the_aliased_state_discards() {
    let mut f = world(EMIT_GFX_THUNK);
    let (tex, _) = texture(&mut f, 0, 1, 1, 0x1C, 7);
    let r = Range {
        w0: 0,
        w1: 0x21,
        w2: 0x1001,
    };
    emit_texture(&mut f, GFX, CTX + LIST_GFX, tex, 0x1C, 5, r);
    let at = CTX + LIST_GFX + L_TEX_BARRIERS + 64;
    assert_eq!(f.r32(at + 0x38), 1, "discard");
    let mut g = world(EMIT_GFX_THUNK);
    let (tex, _) = texture(&mut g, 0, 1, 1, 0x1C, 7);
    emit_texture(&mut g, GFX, CTX + LIST_GFX, tex, 0x1C, 0x1D, r);
    assert_eq!(g.r32(at + 0x38), 0, "no discard into 0x1D");
}
