//! Original five-view backing contract. Keep all title addresses and
//! descriptor records intact; qualify the existing writable section port
//! instead of substituting an upload buffer for shader-writable C/D/E.
use std::sync::{Mutex,OnceLock};
use victory_gpu::RingSection;
use super::tracker_close::read;

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Geometry {
    start:usize,
    ab:usize,
    ring:usize,
    block:usize,
    bytes:usize,
    region_bytes:usize,
    count:u32,
    size:u32,
    gpu:usize,
    gpu_copy:usize,
    delta:usize,
    d:usize,
    e:usize,
    resource:usize,
    object:usize,
}

impl Geometry {
    fn valid(self)->bool {
        // One contiguous descriptor interval followed by the ring.
        // Preserve the original inline 32-bit address representation:
        // this candidate does not introduce any new guest GPU address.
        self.start!=0 && self.ring==self.block
            && self.ab!=0 && self.ab%32==0
            && self.start.checked_add(self.ab)==Some(self.ring)
            && self.count!=0 && self.count<=65536 && self.size!=0
            && (self.count as usize).checked_mul(self.size as usize)==Some(self.bytes)
            && self.bytes==self.region_bytes && self.bytes%32==0
            && self.ring.checked_add(self.bytes)==Some(self.d) && self.d<self.e
            && self.gpu!=0 && self.gpu_copy==self.gpu
            && self.gpu==self.ring.wrapping_add(self.delta)
            && self.start.checked_add(self.ab).is_some()
            && self.gpu.checked_add(self.bytes).is_some_and(|end|end as u64<=1u64<<32)
            && self.gpu.checked_sub(self.ab).is_some_and(|at|
                at!=0 && at==self.start.wrapping_add(self.delta))
            && self.resource!=0 && self.object!=0
    }

    fn section_fits(self,section:RingSection)->bool {
        self.valid() && section.start()==self.start && section.end()>self.e
            && self.gpu.checked_add(section.end()-self.ring)
                .is_some_and(|end|end as u64<=1u64<<32)
    }

    fn indirect_fits(self,resource:usize,offset:u64,bytes:usize)->bool {
        resource==self.resource && bytes!=0 && offset%4==0
            && offset.checked_add(bytes as u64).is_some_and(|end|end<=self.bytes as u64)
    }
}

fn snapshot(base:usize)->Option<Geometry> {
    if base==0 {return None;}
    // One small contiguous read of the actual ring globals instead of
    // a syscall per field on the recording fast path.
    const FIRST:usize=0x75df0e8;
    const END:usize=0x75df1d8;
    let bytes=read::<[u8;END-FIRST]>(base.checked_add(FIRST)?)?;
    let q=|rva:usize|usize::from_le_bytes(bytes[rva-FIRST..rva-FIRST+8].try_into().unwrap());
    let dword=|rva:usize|u32::from_le_bytes(bytes[rva-FIRST..rva-FIRST+4].try_into().unwrap());
    let g=Geometry {
        start:q(0x75df188), ab:q(0x75df190),
        ring:q(0x75df140),block:q(0x75df1b8),
        bytes:q(0x75df1d0),region_bytes:q(0x75df168),
        count:dword(0x75df1c8),size:dword(0x75df1cc),
        gpu:q(0x75df138),gpu_copy:q(0x75df120),
        delta:read(base.checked_add(0x75e73b0)?)?,d:q(0x75df148),e:q(0x75df150),
        resource:q(0x75df108),object:q(0x75df0e8),
    };
    g.valid().then_some(g)
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Published {
    base:usize,
    geometry:Geometry,
    section:RingSection,
}

#[derive(Default)]
struct Lifecycle {
    epoch:u64,
    published:Option<Published>,
}

impl Lifecycle {
    fn retire(&mut self)->Option<u64> {
        self.published=None;
        self.epoch=self.epoch.checked_add(1).unwrap_or(u64::MAX);
        (self.epoch!=u64::MAX).then_some(self.epoch)
    }

    fn publish(&mut self,epoch:u64,value:Published)->bool {
        if !self.can_publish(epoch) {return false;}
        self.published=Some(value);
        true
    }

    fn can_publish(&self,epoch:u64)->bool {
        epoch==self.epoch && epoch!=u64::MAX && self.published.is_none()
    }
}

static LIFE:Mutex<Lifecycle>=Mutex::new(Lifecycle {epoch:0,published:None});

pub(super) fn requested()->bool {
    static ON:OnceLock<bool>=OnceLock::new();
    *ON.get_or_init(||std::env::var_os("VICTORY_RING_SHARED_BACKING").is_some_and(|v|v=="1"))
}

pub(super) fn retire() {
    if !requested() {return;}
    let mut life=LIFE.lock().unwrap_or_else(|e|e.into_inner());
    life.retire();
    victory_gpu::retire_ring_section();
}

/// Called after the real descriptor/renderer initializer returns success.
/// The original initializer owns the resource and mapping lifetime here.
/// No address, resource, descriptor or original init result is changed.
pub(super) fn publish(base:usize)->bool {
    if !requested() || !super::ring_provenance::backing_lifecycle_installed() {return false;}
    let epoch=LIFE.lock().unwrap_or_else(|e|e.into_inner()).epoch;
    let Some(geometry)=snapshot(base) else {return false;};
    let Some(section)=victory_gpu::capture_ring_section(geometry.start,geometry.ring,geometry.d,geometry.e) else {return false;};
    if !geometry.section_fits(section)
        || !unsafe {section.buffer_matches(geometry.resource,geometry.gpu)}
        || snapshot(base)!=Some(geometry) {
        return false;
    }
    let mut life=LIFE.lock().unwrap_or_else(|e|e.into_inner());
    if !life.can_publish(epoch)
        || !victory_gpu::descriptor::split_main_heap_exact(geometry.start as u64,
            geometry.ab as u64,geometry.bytes as u64)
        || !victory_gpu::register_ring_section(section) {
        return false;
    }
    life.publish(epoch,Published {base,geometry,section})
}

/// The opt-in replacement must name the same live initialized backing,
/// not just a pointer that happens to fall in a reused virtual range.
/// This is checked before new recording/ownership mutation. The
/// original recording-thread lifetime still owns the operation.
fn current(base:usize)->Option<Published> {
    let (epoch,p)={
        let life=LIFE.try_lock().ok()?;
        (life.epoch,life.published?)
    };
    if p.base!=base || snapshot(base)!=Some(p.geometry)
        || !victory_gpu::registered_ring_section_live(p.section)
        || !unsafe {p.section.buffer_matches(p.geometry.resource,p.geometry.gpu)} {return None;}
    let life=LIFE.try_lock().ok()?;
    (life.epoch==epoch && life.published==Some(p)).then_some(p)
}

pub(super) fn ready(base:usize)->bool {
    !requested() || current(base).is_some()
}

pub(super) fn indirect_ready(base:usize,resource:usize,offset:u64,bytes:usize)->bool {
    !requested() || current(base).is_some_and(|p|
        p.geometry.indirect_fits(resource,offset,bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry()->Geometry {
        Geometry {start:0x100000,ab:0x30000,ring:0x130000,block:0x130000,
            bytes:0x80000,region_bytes:0x80000,count:2,size:0x40000,
            gpu:0x230000,gpu_copy:0x230000,delta:0x100000,
            d:0x1b0000,e:0x1c0000,resource:0x100,object:0x200}
    }

    #[test]
    fn b187_five_region_geometry_preserves_delta_and_low_inline_addresses() {
        let g=geometry();
        assert!(g.valid());
        for invalid in [
            Geometry {ab:g.ab-32,..g},
            Geometry {block:g.block+32,..g},
            Geometry {count:3,..g},
            Geometry {region_bytes:g.bytes+0x10000,..g},
            Geometry {gpu_copy:g.gpu+32,..g},
            Geometry {delta:g.delta+32,..g},
            Geometry {d:g.d-32,..g},
            Geometry {e:g.d,..g},
            Geometry {resource:0,..g},
            Geometry {gpu:0xffff0000,gpu_copy:0xffff0000,
                delta:0xffff0000-g.ring,..g},
        ] {assert!(!invalid.valid(),"{invalid:?}");}
        let negative=Geometry {gpu:0x30000,gpu_copy:0x30000,
            delta:0x30000usize.wrapping_sub(g.ring),..g};
        // The translated A/B start would be null, so refuse it.
        assert!(!negative.valid());
        assert!(Geometry {gpu:0x40000,gpu_copy:0x40000,
            delta:0x40000usize.wrapping_sub(g.ring),..g}.valid());
    }

    #[test]
    fn b187_ring_indirect_is_exact_resource_and_record_extent() {
        let g=geometry();
        assert!(g.indirect_fits(g.resource,0,12));
        assert!(g.indirect_fits(g.resource,(g.bytes-20) as u64,20));
        assert!(!g.indirect_fits(g.resource+8,0,12));
        assert!(!g.indirect_fits(g.resource,(g.bytes-16) as u64,20));
        assert!(!g.indirect_fits(g.resource,1,12));
        assert!(!g.indirect_fits(g.resource,u64::MAX-3,12));
        let mut life=Lifecycle::default();
        assert_eq!(life.retire(),Some(1));
        assert!(life.can_publish(1));
        assert_eq!(life.retire(),Some(2));
        assert!(!life.can_publish(1));
        assert!(life.can_publish(2));
        life.epoch=u64::MAX-1;
        assert_eq!(life.retire(),None);
        assert!(!life.can_publish(u64::MAX));
        assert_eq!(life.retire(),None);
    }
}
