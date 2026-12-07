//! Exact deferred section and original ring source ownership.
use super::{Deferred, HostList, Step, fail};

impl HostList {
    pub(crate) fn defer_committed_copy(&self,dst:usize,src:usize,len:usize) {
        if len==0 {return;}
        let mut deferred=self.deferred();
        deferred.record_committed_copy(dst,src,len);
        drop(deferred);
        self.changed_something();
    }
}

impl Deferred {
    /// The CopyMemoryToMemoryX CPU fallback is a whole committed-range
    /// memmove, not the ordinary partial-memory copy. Record both actual
    /// endpoints without allowing the card-step planner to take it.
    fn record_committed_copy(&mut self,dst:usize,src:usize,len:usize) {
        if dst==0 || src==0 || dst.checked_add(len).is_none() || src.checked_add(len).is_none() {
            fail(format_args!("invalid committed copy {src:#x}->{dst:#x}+{len:#x}"));
        }
        self.hold_ring_copy(dst,src,len);
        self.hold_native_range(dst,len);
        self.hold_native_range(src,len);
        self.copies.push(Step::CommittedCopy(dst,src,len));
        self.title_written_range(Some((dst,len)));
    }

    pub(super) fn run_committed_copy(&self,dst:usize,src:usize,len:usize) {
        committed_copy_if(dst,src,len,|at,n|crate::texture::committed(at as *const u8,n),
            || {
                if !self.copy_ring_ranges(dst,src,len) {
                    // Preserve the preexisting legacy committed-memory
                    // path, including overlap. Tracked endpoints never
                    // fall through to this raw pointer operation.
                    unsafe {std::ptr::copy(src as *const u8,dst as *mut u8,len);}
                }
            });
    }

    pub(super) fn section_access(&self) -> bool {
        !self.ring_fills.is_empty() || crate::port::ordering_used() && self.copies.iter().any(|step| match step {
            Step::Refresh(shadow, ..) | Step::GpuWrite(shadow, ..) => shadow.ordered_section(),
            _ => false,
        })
    }

    pub(super) fn original_ring_access(&self)->bool {
        !self.ring_fills.is_empty() || self.copies.iter().any(|step|match step {
            Step::Refresh(shadow,..)|Step::GpuWrite(shadow,..)=>shadow.ring_occurrence().is_some(),
            _=>false,
        })
    }

    /// Validate the current guest-to-physical identity of every retained
    /// section read/write under the title mapping read guard. Merely
    /// retaining the resource cannot validate a remapped raw address.
    pub(super) fn section_mappings_current(&self) -> bool {
        self.ring_fills.values().all(|source|source.current()) && self.tracked_texture_order_current() && self.copies.iter().all(|step| match step {
            Step::Refresh(shadow, at, len) | Step::GpuWrite(shadow, at, len)
                if shadow.ordered_section() && *len != 0 =>
                    shadow.section_bytes(*at, *len).is_some_and(|expected|
                        crate::port::canonical_view_matches(*at, *len, expected, &shadow.buffer,
                            shadow.ring_occurrence())),
            _ => true,
        })
    }

    /// Strict prelude capture runs after all deferred CPU steps. A
    /// later overlapping title mutation would reorder that read.
    /// Only positive same-publication physical receipts can prove
    /// a later raw copy disjoint; unknown writers still refuse.
    fn tracked_texture_order_current(&self)->bool {
        // Bound metadata and work under the existing mapping guard.
        let mut writes=[None;32];
        let mut count=0;
        let mut unknown=false;
        for step in self.copies.iter().rev() {
            match step {
                Step::Copy(dst,_,len)|Step::CommittedCopy(dst,_,len) if !unknown=>{
                    if count==writes.len() {unknown=true;continue;}
                    if let Some(&receipt)=self.ring_fills.get(&(*dst,*len)) {
                        writes[count]=Some(receipt);
                        count+=1;
                    } else {unknown=true;}
                }
                Step::Placed(_)|Step::Run(_)=>unknown=true,
                Step::Texture(staging) if staging.late_source_capture()=>{
                    if let Some(&source)=self.ring_fills.get(&staging.memory())
                        && (unknown || writes[..count].iter().any(|write|
                            !write.is_some_and(|dest|source.disjoint_ring(dest)))) {
                        return false;
                    }
                }
                _=>{},
            }
        }
        true
    }

    pub(super) fn hold_ring_fill(&mut self, at:usize,len:usize) {
        let _=self.hold_ring_read(at,len);
    }

    pub(super) fn hold_ring_read(&mut self,at:usize,len:usize)->Option<crate::port::RingFillSource> {
        if len==0 || !crate::port::ring_fill_tracking() {return None;}
        let source=crate::port::RingFillSource::record(at,len)
            .unwrap_or_else(||fail(format_args!("unproved raw ring CPU read source {at:#x}+{len:#x}")));
        self.hold_ring_range(at,len,source);
        Some(source)
    }

    pub(super) fn record_host_read(&mut self,from:usize,len:usize,work:impl Fn(&[u8])+Send+'static) {
        let end=from.checked_add(len).unwrap_or_else(||fail(format_args!("overflowing deferred host read")));
        let receipt=self.hold_ring_read(from,len);
        self.hold_native_range(from,len);
        self.copies.push(Step::Host(Box::new(move || run_host_read(from,len,receipt,&work)),(from,end)));
    }

    pub(super) fn record_plane_read(&mut self,read:(usize,usize),work:impl Fn(Option<crate::port::RingFillSource>)+Send+'static) {
        let receipt=self.hold_ring_read(read.0,read.1);
        self.hold_native_range(read.0,read.1);
        self.copies.push(Step::Plane(read,Box::new(move || {
            if receipt.is_none() && read.1!=0 && crate::port::ring_fill_tracking() {
                fail(format_args!("missing movie plane ring receipt"));
            }
            work(receipt);
        })));
    }

    pub(super) fn record_texture_read(&mut self,staging:std::sync::Arc<crate::texture::Staging>) {
        let (at,len)=staging.memory();
        if self.hold_ring_read(at,len).is_some() {
            // A second mutable staging upload for the same native
            // texture cannot preserve two command-position contents.
            // Do not allocate a second payload or silently use the last.
            if self.copies.iter().any(|step| matches!(step,Step::Texture(old)
                if old.staging_serial()==staging.staging_serial())) {
                fail(format_args!("multiple tracked texture occurrences require immutable sources"));
            }
        }
        self.hold_native_range(at,len);
        self.copies.push(Step::Texture(staging));
    }

    pub(super) fn texture_ring_source(&self,staging:&crate::texture::Staging)->Option<crate::port::RingFillSource> {
        let range=staging.memory();
        let receipt=self.ring_fills.get(&range).copied();
        if range.1!=0 && receipt.is_none() && crate::port::ring_fill_tracking() {
            fail(format_args!("missing recorded texture ring source"));
        }
        receipt
    }

    /// Capture both raw title Copy endpoints atomically. The existing
    /// receipt table also covers cached Fill sources at those addresses.
    pub(super) fn hold_ring_copy(&mut self,dst:usize,src:usize,len:usize)->bool {
        if len==0 || !crate::port::ring_fill_tracking() {return false;}
        let (to,from)=crate::port::RingFillSource::record_copy(dst,src,len)
            .unwrap_or_else(||fail(format_args!("unproved raw ring copy {src:#x}->{dst:#x}+{len:#x}")));
        self.hold_ring_range(dst,len,to);
        self.hold_ring_range(src,len,from);
        true
    }

    pub(super) fn record_placed_ring(&mut self,dst:usize,src:usize,len:usize)
        ->Option<(crate::port::RingFillSource,crate::port::RingFillSource)> {
        if !self.hold_ring_copy(dst,src,len) {return None;}
        self.hold_native_range(dst,len);
        self.hold_native_range(src,len);
        Some((self.ring_fills[&(dst,len)],self.ring_fills[&(src,len)]))
    }

    fn hold_ring_range(&mut self,at:usize,len:usize,source:crate::port::RingFillSource) {
        if self.ring_fills.get(&(at,len)).is_some_and(|old|*old!=source) {
            fail(format_args!("raw ring CPU range changed within a recording {at:#x}+{len:#x}"));
        }
        self.ring_fills.insert((at,len),source);
    }

    /// Run the tracked Copy itself, not a post-hoc identity comparison.
    /// Return false only when neither endpoint was tracked. An incomplete
    /// receipt must never select the unchecked legacy destination write.
    pub(super) fn copy_ring_ranges(&self,dst:usize,src:usize,len:usize)->bool {
        match (self.ring_fills.get(&(dst,len)),self.ring_fills.get(&(src,len))) {
            (None,None) if len==0 || !crate::port::ring_fill_tracking()=>false,
            (Some(&to),Some(&from))=>{
                crate::port::RingFillSource::copy_title_checked(to,from)
                    .unwrap_or_else(||fail(format_args!("raw ring copy lost its recorded endpoint {src:#x}->{dst:#x}+{len:#x}")));
                true
            }
            _=>fail(format_args!("incomplete raw ring copy receipt {src:#x}->{dst:#x}+{len:#x}")),
        }
    }

    pub(super) fn ring_range_conflicts(&self,at:usize,len:usize,spans:&[crate::inplace::SectionBytes])->bool {
        self.ring_fills.get(&(at,len)).is_some_and(|range|range.conflicts(spans))
    }

}

fn committed_copy_if(dst:usize,src:usize,len:usize,mut committed:impl FnMut(usize,usize)->bool,copy:impl FnOnce()) {
    if len!=0 && committed(src,len) && committed(dst,len) {copy();}
}

#[test]
fn cpu_b204_late_texture_capture_accepts_only_proven_disjoint_ring_copies() {
    use crate::inplace::SectionBytes;
    use crate::port::RingFillSource;
    let source=0x10000;
    let dest=0x20000;
    let len=64;
    let staging=crate::texture::test_ring_staging(source,len,42,true);
    let receipt=|at,stamp,section,offset|RingFillSource::test_receipt(at,len,stamp,
        SectionBytes::new(section,offset,len as u64));
    let mut d=Deferred::default();
    d.copies.push(Step::Texture(staging));
    d.ring_fills.insert((source,len),receipt(source,7,9,0));
    d.copies.push(Step::Copy(dest,0x30000,len));
    for (stamp,section,offset,allowed) in [
        (7,9,64,true),(7,9,32,false),(8,9,64,false),(7,10,64,false),
    ] {
        d.ring_fills.insert((dest,len),receipt(dest,stamp,section,offset));
        assert_eq!(d.tracked_texture_order_current(),allowed);
    }
    d.ring_fills.insert((dest,len),RingFillSource::test_receipt(dest,len,7,None));
    assert!(!d.tracked_texture_order_current());
    d.ring_fills.remove(&(dest,len));
    assert!(!d.tracked_texture_order_current());
    d.ring_fills.insert((dest,len),receipt(dest,7,9,64));
    d.copies[1]=Step::CommittedCopy(dest,0x30000,len);
    assert!(d.tracked_texture_order_current());
    d.copies.push(Step::Run(Box::new(||{})));
    assert!(!d.tracked_texture_order_current());
    d.copies.pop();
    for _ in 0..32 {d.copies.push(Step::Copy(dest,0x30000,len));}
    assert!(!d.tracked_texture_order_current(),"bounded metadata overflow refuses");
}

#[cfg(test)]
#[test]
fn cpu_b200_committed_copy_preserves_whole_range_and_overlap() {
    let mut bytes=[1u8,2,3,4,5,6];
    let src=bytes.as_mut_ptr() as usize;
    let dst=src+1;
    let mut checks=Vec::new();
    committed_copy_if(dst,src,4,|at,n|{checks.push((at,n));at==src},||panic!("incomplete destination"));
    assert_eq!(checks,[(src,4),(dst,4)]);
    assert_eq!(bytes,[1,2,3,4,5,6]);
    committed_copy_if(dst,src,4,|_,_|false,||panic!("incomplete source"));
    committed_copy_if(dst,src,0,|_,_|panic!("empty copy"),||panic!("empty copy"));
    committed_copy_if(dst,src,4,|_,_|true,||unsafe{std::ptr::copy(src as *const u8,dst as *mut u8,4)});
    assert_eq!(bytes,[1,1,2,3,4,6]);
}

#[test]
fn cpu_b200_committed_copy_records_and_runs_both_endpoints() {
    const CHILD:&str="VICTORY_TEST_B200_COMMITTED_COPY_CHILD";
    let Some(mode)=std::env::var_os(CHILD) else {
        for mode in ["0","1"] {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","host::ring_fills::cpu_b200_committed_copy_records_and_runs_both_endpoints","--nocapture"])
                .env(CHILD,mode).env("VICTORY_PORT_CONSTANTS","1")
                .env("VICTORY_PORT_SECTION_ORDER","1").env("VICTORY_RING_SHARED_BACKING",mode)
                .output().unwrap();
            assert!(output.status.success(),"{}\n{}",String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
        }
        return;
    };
    let mut bytes=[1u8,2,3,4,5,6];
    let src=bytes.as_mut_ptr() as usize;
    let dst=src+1;
    let mut deferred=Deferred::default();
    deferred.record_committed_copy(dst,src,4);
    assert_eq!(deferred.ring_fills.len(),if mode=="1" {2} else {0});
    assert!(!deferred.synchronous_replayable());
    assert!(matches!(deferred.copies.as_slice(),[Step::CommittedCopy(d,s,4)] if (*d,*s)==(dst,src)));
    bytes[0]=7;
    let &Step::CommittedCopy(d,s,n)=&deferred.copies[0] else {unreachable!()};
    deferred.run_committed_copy(d,s,n);
    assert_eq!(bytes,[7,7,2,3,4,6]);
    assert_eq!(std::mem::take(&mut deferred).ring_fills.len(),if mode=="1" {2} else {0});
    assert!(deferred.ring_fills.is_empty());
}

/// Execute a host-only transform of a recorded title range. The legacy
/// path retains the original one-allocation kernel read / pinned fallback.
/// The opted-in path uses the same one snapshot, but never dereferences
/// a title pointer or invokes the transform under the publication leaves.
pub(super) fn run_host_read(from:usize,len:usize,receipt:Option<crate::port::RingFillSource>,work:impl FnOnce(&[u8])) {
    if len==0 {work(&[]);return;}
    if let Some(source)=receipt {
        source.with_host_bytes(work).unwrap_or_else(||
            fail(format_args!("raw ring host read lost its recorded source {from:#x}+{len:#x}")));
        return;
    }
    if crate::port::ring_fill_tracking() {
        fail(format_args!("missing raw ring host read receipt {from:#x}+{len:#x}"));
    }
    let mut read=vec![0u8;len];
    if super::read_into(from as *const u8,&mut read) {
        work(&read);
    } else {
        let _mapping=crate::watch::title_memory_reading();
        // SAFETY: this legacy caller validated its title buffer range
        // before recording, and the mapping cannot move under the read.
        work(unsafe {std::slice::from_raw_parts(from as *const u8,len)});
    }
}

#[test]
fn cpu_b193_deferred_texture_retains_recorded_source_and_staging() {
    const CHILD:&str="VICTORY_TEST_B193_DEFERRED_TEXTURE_CHILD";
    let Some(mode)=std::env::var_os(CHILD) else {
        for mode in ["0","1"] {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","host::ring_fills::cpu_b193_deferred_texture_retains_recorded_source_and_staging","--nocapture"])
                .env(CHILD,mode).env("VICTORY_PORT_CONSTANTS","1")
                .env("VICTORY_PORT_SECTION_ORDER","1").env("VICTORY_RING_SHARED_BACKING",mode)
                .output().unwrap();
            assert!(output.status.success(),"{}\n{}",String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
        }
        return;
    };
    let tracked=mode=="1";
    let mut input=[1u8,2,3,4];
    let staging=crate::texture::test_ring_staging(input.as_ptr() as usize,input.len(),17,false);
    let weak=std::sync::Arc::downgrade(&staging);
    let mut deferred=Deferred::default();
    deferred.record_texture_read(staging);
    let Step::Texture(recorded)=&deferred.copies[0] else {panic!("not an actual Texture step")};
    let receipt=deferred.texture_ring_source(recorded);
    assert_eq!(receipt.is_some(),tracked);
    assert_eq!(deferred.section_access(),tracked);
    assert_eq!(deferred.original_ring_access(),tracked);
    input[0]=9;
    if let Some(source)=receipt {
        let mut scratch=[0u8;4];
        assert_eq!(source.with_host_scratch(&mut scratch,|bytes|assert_eq!(bytes,[9,2,3,4])),Some(()));
    }
    let retired=std::mem::take(&mut deferred);
    assert!(deferred.ring_fills.is_empty());
    assert!(weak.upgrade().is_some());
    drop(retired);
    assert!(weak.upgrade().is_none());
    let late=crate::texture::test_ring_staging(input.as_ptr() as usize,input.len(),18,true);
    deferred.record_texture_read(late);
    deferred.copies.push(Step::Run(Box::new(||{})));
    assert_eq!(deferred.tracked_texture_order_current(),!tracked);
    deferred.copies.swap(0,1);
    assert!(deferred.tracked_texture_order_current());
}

#[test]
fn cpu_b192_deferred_plane_and_placed_record_exact_ranges() {
    const CHILD:&str="VICTORY_TEST_B192_DEFERRED_PLANE_CHILD";
    let Some(mode)=std::env::var_os(CHILD) else {
        for mode in ["0","1"] {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","host::ring_fills::cpu_b192_deferred_plane_and_placed_record_exact_ranges","--nocapture"])
                .env(CHILD,mode).env("VICTORY_PORT_CONSTANTS","1")
                .env("VICTORY_PORT_SECTION_ORDER","1").env("VICTORY_RING_SHARED_BACKING",mode)
                .output().unwrap();
            assert!(output.status.success(),"{}\n{}",String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
        }
        return;
    };
    let mut d=Deferred::default();
    let input=[1u8,3,9];
    let mut title=[0u8;3];
    let src=input.as_ptr() as usize;
    let dst=title.as_mut_ptr() as usize;
    let tracked=mode=="1";
    let pair=d.record_placed_ring(dst,src,3);
    assert_eq!(pair.is_some(),tracked);
    if let Some((to,from))=pair {
        assert_eq!(crate::port::RingFillSource::copy_title_mirror(to,from).unwrap(),input);
        assert_eq!(title,input);
    }
    let out=std::sync::Arc::new(std::sync::Mutex::new([0u8;3]));
    let upload=out.clone();
    d.record_plane_read((src,3),move |receipt| {
        assert_eq!(receipt.is_some(),tracked);
        if let Some(receipt)=receipt {receipt.with_host_scratch(&mut *upload.lock().unwrap(),|_|()).unwrap();}
        else {assert!(super::read_into(src as *const u8,&mut *upload.lock().unwrap()));}
    });
    let Step::Plane(range,work)=&d.copies[0] else {panic!("not a Plane step")};
    assert_eq!(*range,(src,3));
    work();
    assert_eq!(*out.lock().unwrap(),input);
    assert_eq!(d.section_access(),tracked);
    assert_eq!(d.original_ring_access(),tracked);
    let old=std::mem::take(&mut d);
    assert!(d.ring_fills.is_empty());
    assert_eq!(old.ring_fills.len(),if tracked {2} else {0});
}

#[test]
fn cpu_b191_deferred_host_read_runs_recorded_transform() {
    const CHILD:&str="VICTORY_TEST_B191_DEFERRED_HOST_CHILD";
    let Some(mode)=std::env::var_os(CHILD) else {
        for mode in ["0","1"] {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","host::ring_fills::cpu_b191_deferred_host_read_runs_recorded_transform","--nocapture"])
                .env(CHILD,mode).env("VICTORY_PORT_CONSTANTS","1")
                .env("VICTORY_PORT_SECTION_ORDER","1").env("VICTORY_RING_SHARED_BACKING",mode)
                .output().unwrap();
            assert!(output.status.success(),"{}\n{}",String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
        }
        return;
    };
    let mut deferred=Deferred::default();
    let mut input=[1u8,3,9];
    let from=input.as_ptr() as usize;
    let output=std::sync::Arc::new(std::sync::Mutex::new([0u8;6]));
    let out=output.clone();
    deferred.record_host_read(from,input.len(),move |bytes|
        crate::primitive::expand_rects(bytes,&mut *out.lock().unwrap(),1,&[]));
    let tracked=mode=="1";
    assert_eq!(deferred.ring_fills.contains_key(&(from,input.len())),tracked);
    assert_eq!(deferred.section_access(),tracked);
    assert_eq!(deferred.original_ring_access(),tracked);
    // This is submission-time data, not a recording-time snapshot.
    input[0]=7;
    let Step::Host(work,range)=&deferred.copies[0] else {panic!("missing actual recorded Host step")};
    assert_eq!(*range,(from,from+input.len()));
    work();
    assert_eq!(*output.lock().unwrap(),[7,3,9,7,9,7]);
    let old=std::mem::take(&mut deferred);
    assert!(deferred.ring_fills.is_empty());
    assert_eq!(old.ring_fills.len(),usize::from(tracked));
    run_host_read(0,0,None,|bytes|assert!(bytes.is_empty()));
}

#[test]
fn cpu_b190_deferred_copy_receipts_follow_recording_lifetime() {
    const CHILD:&str="VICTORY_TEST_B190_DEFERRED_COPY_CHILD";
    let Some(mode)=std::env::var_os(CHILD) else {
        for mode in ["0","1"] {
            let output=std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact","host::ring_fills::cpu_b190_deferred_copy_receipts_follow_recording_lifetime","--nocapture"])
                .env(CHILD,mode).env("VICTORY_PORT_CONSTANTS","1")
                .env("VICTORY_PORT_SECTION_ORDER","1").env("VICTORY_RING_SHARED_BACKING",mode)
                .output().unwrap();
            assert!(output.status.success(),"{}\n{}",String::from_utf8_lossy(&output.stdout),String::from_utf8_lossy(&output.stderr));
        }
        return;
    };
    let mut deferred=Deferred::default();
    let input=[0x78u8;16];
    let mut middle=[0u8;16];
    let mut output=[0u8;16];
    let (src,mid,dst)=(input.as_ptr() as usize,middle.as_mut_ptr() as usize,output.as_mut_ptr() as usize);
    let tracked=mode=="1";
    assert_eq!(deferred.hold_ring_copy(mid,src,16),tracked);
    deferred.copies.push(Step::Copy(mid,src,16));
    assert_eq!(deferred.hold_ring_copy(dst,mid,16),tracked);
    deferred.copies.push(Step::Copy(dst,mid,16));
    assert_eq!(deferred.section_access(),tracked);
    assert_eq!(deferred.original_ring_access(),tracked);
    assert!(!deferred.synchronous_replayable());
    {
        let _mapping=crate::watch::title_memory_reading_now().unwrap();
        assert!(deferred.section_mappings_current());
    }
    for step in &deferred.copies {
        let &Step::Copy(to,from,len)=step else {unreachable!()};
        assert_eq!(deferred.copy_ring_ranges(to,from,len),tracked);
    }
    assert_eq!(middle,if tracked {input} else {[0;16]});
    assert_eq!(output,middle);
    let old=std::mem::take(&mut deferred);
    assert!(deferred.ring_fills.is_empty());
    assert_eq!(old.ring_fills.len(),if tracked {3} else {0});
    assert_eq!(old.section_access(),tracked);
}
