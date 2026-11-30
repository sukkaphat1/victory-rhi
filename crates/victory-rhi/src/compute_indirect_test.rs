//! Authored inputs: actual Victory CPU-side signature and resource objects,
//! plus a simulated recording context and call-logging list.
use super::*;
use victory_gpu::object::{Object, Iid, guid};
use std::sync::atomic::AtomicUsize;

struct Owned(usize);
impl Drop for Owned {
    fn drop(&mut self) {
        unsafe {
            let entry = method(self.0, 0x10);
            let release: extern "win64" fn(usize) -> u32 = std::mem::transmute(entry);
            release(self.0);
        }
    }
}
unsafe fn method(object: usize, slot: usize) -> usize {
    unsafe { *((object as *const usize).read() as *const usize).add(slot / 8) }
}

pub(super) struct IndirectFixture {
    _device: Owned,
    dispatch: Owned,
    mesh: Owned,
    wrong: Owned,
    buffer: Owned,
    image: Vec<usize>,
    base: usize,
    old_base: usize,
    pub(super) ring: usize,
}
impl Drop for IndirectFixture {
    fn drop(&mut self) { shadow::BASE.store(self.old_base, Relaxed); }
}
impl IndirectFixture {
    pub(super) fn new() -> Self {
        #[repr(C)]
        struct SignatureDesc { stride: u32, count: u32, args: *const [u32;4], nodes: u32 }
        #[repr(C)]
        struct ResourceDesc {
            dimension: u32, alignment: u64, width: u64, height: u32,
            depth: u16, mips: u16, format: u32, samples: u32, quality: u32,
            layout: u32, flags: u32,
        }
        unsafe {
            let mut device: *const Object = std::ptr::null();
            assert_eq!(victory_gpu::device::create(std::ptr::null(), &victory_gpu::device::CHECKED_VERSION,
                &victory_gpu::device::IID, &mut device),0);
            let dev = Owned(device as usize);
            let create_sig: extern "win64" fn(usize,*const SignatureDesc,usize,*const Iid,*mut usize)->i32 =
                std::mem::transmute(method(dev.0,0x148));
            let sig_iid = guid(0xc36a797c,0xec80,0x4f0a,[0x89,0x85,0xa7,0xb2,0x47,0x50,0x82,0xd1]);
            let make_sig = |kind,stride| {
                let args=[kind,0,0,0];
                let mut out=0;
                assert_eq!(create_sig(dev.0,&SignatureDesc{stride,count:1,args:&args,nodes:0},0,&sig_iid,&mut out),0);
                Owned(out)
            };
            let dispatch=make_sig(2,12);
            let mesh=make_sig(0x69,12);
            let wrong=make_sig(2,16);
            let create_buffer: extern "win64" fn(usize,*const [u32;5],u32,*const ResourceDesc,u32,usize,*const Iid,*mut usize)->i32 =
                std::mem::transmute(method(dev.0,0xd8));
            let mut buffer=0;
            let res_iid=guid(0x696442be,0xa72e,0x4059,[0xbc,0x79,0x5b,0x5c,0x98,0x04,0x0f,0xad]);
            let desc=ResourceDesc{dimension:1,alignment:0,width:256,height:1,depth:1,mips:1,
                format:0,samples:1,quality:0,layout:1,flags:0};
            assert_eq!(create_buffer(dev.0,&[1,0,0,0,0],0,&desc,0,0,&res_iid,&mut buffer),0);
            let buffer=Owned(buffer);
            let address: extern "win64" fn(usize)->u64=std::mem::transmute(method(buffer.0,0x58));
            let ring=address(buffer.0) as usize;
            assert_ne!(ring,0);
            let image=vec![0usize;(SIG_DISPATCH-DIRTY_MASKS+16)/8];
            let base=image.as_ptr() as usize-DIRTY_MASKS;
            let old_base=shadow::BASE.swap(base,Relaxed);
            let mut f=Self{_device:dev,dispatch,mesh,wrong,buffer,image,base,old_base,ring};
            for (off,value) in [(DIRTY_MASKS,usize::MAX),(DIRTY_MASKS+8,usize::MAX),
                (SIG_DISPATCH,f.dispatch.0),(SIG_MESH,f.mesh.0),(RING_RESOURCE,f.buffer.0),
                (RING_CURSOR_BASE,ring),(0x75D_F1B8,ring),(0x75D_F1D0,256)] {
                f.set(off,value);
            }
            f
        }
    }
    fn set(&mut self, off: usize, value: usize) {
        self.image[(off-DIRTY_MASKS)/8]=value;
    }
    pub(super) fn argument(&self, flags: u16, extra: u32) -> [usize;5] {
        let mut arg=[0usize;5];
        arg[2]=flags as usize | ((extra as usize)<<32);
        arg[4]=self.buffer.0;
        arg
    }
}

static ORIGINAL: AtomicUsize=AtomicUsize::new(0);
extern "win64" fn original(_:usize,_:usize,_:u32) { ORIGINAL.fetch_add(1,Relaxed); }
extern "win64" fn original_mesh(_:usize,_:usize) { ORIGINAL.fetch_add(1,Relaxed); }
extern "win64" fn indirect(l:usize,s:usize,n:u32,r:usize,off:u64,c:usize,co:u64) {
    calllog::push(calllog::list_call(ls::EXECUTE_INDIRECT,l as u64,&[s as u64,n as u64,r as u64,off,c as u64,co],&[]));
}
extern "win64" fn constants(l:usize,p:u32,n:u32,a:usize,off:u32) {
    let bytes=unsafe { std::slice::from_raw_parts(a as *const u8,n as usize*4) };
    calllog::push(calllog::list_call(ls::COMPUTE_CONSTANTS,l as u64,&[p as u64,n as u64,off as u64],bytes));
}

#[test]
#[ignore = "requires VICTORY_XBOX_MESH_INDIRECT=1 explicit mesh opt-in"]
fn indirect16_actual_wrappers_match_model_and_reject_before_state_changes() {
    let mut f=IndirectFixture::new();
    let sites=[&INDIRECT_G,&INDIRECT_G_RING,&INDIRECT_MESH];
    let old_modes:Vec<_>=REPLACE_INDIRECT.iter().map(|v|v.swap(true,Relaxed)).collect();
    let old_tramps:Vec<_>=sites.iter().enumerate().map(|(i,s)|s.tramp.swap(
        if i==2 {original_mesh as *const () as usize} else {original as *const () as usize},Relaxed)).collect();
    let old_flush:Vec<_>=REPLACE_FLUSH.iter().map(|v|v.swap(true,Relaxed)).collect();
    ORIGINAL.store(0,Relaxed);
    let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut table=vec![0usize;0x498/8];
        table[ls::EXECUTE_INDIRECT as usize/8]=indirect as *const () as usize;
        table[ls::COMPUTE_CONSTANTS as usize/8]=constants as *const () as usize;
        let mut list=vec![0usize;0x600/8];list[0]=table.as_ptr() as usize;
        let mut state=vec![0usize;0x128/8];
        state[0x108/8]=0x0100_0000_ffff_ffff;
        let arg=f.argument(0x2040,16);
        for kind in 0..3 {
            let flavor=if kind==2 {FLAVOR_LIST}else{FLAVOR_MAIN};
            let mut ctx=vec![0usize;0x48000/8];
            let c=ctx.as_mut_ptr() as usize;
            ctx[0x10/8]=state.as_ptr() as usize;
            ctx[flavor.list_at/8]=list.as_ptr() as usize;
            ctx[flavor.mask_at/8]=1usize<<38;
            ctx[flavor.consts_at/8]=0xFEED;
            let input=if kind==0 {arg.as_ptr() as usize}else{f.ring+32};
            let offset=if kind==2 {0}else{4};
            let plan=if flavor.main {main_plan(&probe(),c).unwrap()} else {list_plan(&probe(),c).unwrap()};
            let mut expected:Vec<_>=plan.0.iter().map(|&(a,n)|snap::read(a,n)).collect();
            let mut calls=Vec::new();
            let mut m=Mem::new(&plan.0,&mut expected,&real_bytes,f.base);
            assert_eq!(match kind {0=>model_indirect_g(&mut m,&mut calls,c,input,offset),
                1=>model_indirect_ring(&mut m,&mut calls,c,input,offset),_=>model_indirect_mesh(&mut m,&mut calls,c,input)},Out::Done);
            let (_,actual)=calllog::scope(||match kind {0=>indirect_g_w(c,input,offset),1=>indirect_ring_w(c,input,offset),_=>indirect_mesh_w(c,input)});
            assert_eq!(ORIGINAL.load(Relaxed),0,"supported indirect called original");
            assert!(calllog::compare(&calls,&actual).is_ok(),"{actual:?} != {calls:?}");
            let after:Vec<_>=plan.0.iter().map(|&(a,n)|snap::read(a,n)).collect();
            assert!(snap::diff(&plan.0,&expected,&after).is_ok());
        }
        let mut ctx=vec![0usize;0x48000/8];
        ctx[0x10/8]=state.as_ptr() as usize;
        ctx[FLAVOR_MAIN.list_at/8]=list.as_ptr() as usize;
        ctx[FLAVOR_MAIN.mask_at/8]=1usize<<38;
        let c=ctx.as_mut_ptr() as usize;
        let initial=ctx.clone();
        // Checked extra offset, range, alignment, mismatched signature, ring
        // metadata, and unresolved callback all fall back before flushing.
        let (_,log)=calllog::scope(||{
            indirect_g_w(c,arg.as_ptr() as usize,u32::MAX);
            indirect_g_w(c,arg.as_ptr() as usize,244);
            indirect_g_w(c,arg.as_ptr() as usize,1);
            indirect_ring_w(c,f.ring-4,4);
            indirect_ring_w(c,f.ring+248,0);
            f.set(SIG_DISPATCH,f.wrong.0);
            indirect_g_w(c,arg.as_ptr() as usize,0);
            f.set(SIG_DISPATCH,f.dispatch.0);
            f.set(0x75D_F1B8,f.ring+4);
            indirect_ring_w(c,f.ring,0);
            f.set(0x75D_F1B8,f.ring);
            // A valid indirect argument is not permission to flush a
            // callback or a table which still needs the original ring.
            ctx[FLAVOR_MAIN.mask_at/8]=(1usize<<38)|CALLBACK_BITS as usize;
            ctx[0x122C0/8]=1;
            indirect_g_w(c,arg.as_ptr() as usize,0);
            ctx[FLAVOR_MAIN.mask_at/8]=initial[FLAVOR_MAIN.mask_at/8];
            ctx[0x122C0/8]=0;
        });
        assert_eq!(ORIGINAL.load(Relaxed),8);
        assert!(log.is_empty());
        assert_eq!(ctx,initial);
    }));
    for i in 0..3 {REPLACE_INDIRECT[i].store(old_modes[i],Relaxed);sites[i].tramp.store(old_tramps[i],Relaxed);}
    for i in 0..2 {REPLACE_FLUSH[i].store(old_flush[i],Relaxed);}
    if let Err(e)=result {std::panic::resume_unwind(e);}
}

/// Run alone with `VICTORY_XBOX_MESH_INDIRECT` unset. This proves the new
/// Xbox signature does not enter the host path by default: the title's
/// original mesh wrapper runs before any list state or command is changed.
#[test]
#[ignore = "run alone with VICTORY_XBOX_MESH_INDIRECT unset"]
fn indirect17_mesh_default_off_uses_original_without_mutation() {
    assert!(std::env::var_os("VICTORY_XBOX_MESH_INDIRECT").is_none());
    let mut f = IndirectFixture::new();
    let old_mode = REPLACE_INDIRECT[2].swap(true, Relaxed);
    let old_tramp = INDIRECT_MESH
        .tramp
        .swap(original_mesh as *const () as usize, Relaxed);
    let old_fallback = INDIRECT_FALLBACK[2].load(Relaxed);
    let old_replaced = INDIRECT_REPLACED[2].load(Relaxed);
    ORIGINAL.store(0, Relaxed);

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut table = vec![0usize; 0x498 / 8];
        table[ls::EXECUTE_INDIRECT as usize / 8] = indirect as *const () as usize;
        table[ls::COMPUTE_CONSTANTS as usize / 8] = constants as *const () as usize;
        let mut list = vec![0usize; 0x600 / 8];
        list[0] = table.as_ptr() as usize;
        let mut state = vec![0usize; 0x128 / 8];
        state[0x108 / 8] = 0x0100_0000_ffff_ffff;
        let mut ctx = vec![0usize; 0x48000 / 8];
        ctx[0x10 / 8] = state.as_ptr() as usize;
        ctx[FLAVOR_LIST.list_at / 8] = list.as_ptr() as usize;
        ctx[FLAVOR_LIST.mask_at / 8] = 1usize << 38;
        ctx[FLAVOR_LIST.consts_at / 8] = 0xFEED;
        let c = ctx.as_mut_ptr() as usize;
        let before = ctx.clone();

        let (_, calls) = calllog::scope(|| indirect_mesh_w(c, f.ring + 32));
        assert_eq!(ORIGINAL.load(Relaxed), 1, "default-off must call the original");
        assert_eq!(INDIRECT_FALLBACK[2].load(Relaxed), old_fallback + 1);
        assert_eq!(INDIRECT_REPLACED[2].load(Relaxed), old_replaced);
        assert!(calls.is_empty(), "fallback must not record host list commands");
        assert_eq!(ctx, before, "fallback must not mutate title recording state");
    }));

    REPLACE_INDIRECT[2].store(old_mode, Relaxed);
    INDIRECT_MESH.tramp.store(old_tramp, Relaxed);
    if let Err(error) = result {
        std::panic::resume_unwind(error);
    }
}
