//! Authored fixture: register two title buffers, use the production address
//! lookup, let the GPU read refreshed CPU bytes and write back new bytes.
use super::*;
use crate::host::transition;

fn placed(buffer: &ID3D12Resource) -> bool {
    // The native buffer allocator attaches an IUnknown to retain the heap
    // piece until the last resource reference. Committed resources lack it.
    const KEY: GUID = GUID::from_u128(0x4ad534bf_99c0_4f5b_8e77_77b2100976ae);
    let mut raw: *mut c_void = std::ptr::null_mut();
    let mut bytes = size_of::<*mut c_void>() as u32;
    let found = unsafe { buffer.GetPrivateData(&KEY, &mut bytes, Some((&raw mut raw).cast())) }.is_ok();
    if found && !raw.is_null() {
        // GetPrivateData AddRefs a stored interface.
        drop(unsafe { IUnknown::from_raw(raw) });
        true
    } else {
        false
    }
}

#[test]
#[ignore = "native registered title buffer GPU comparison; run alone"]
fn native_title_registered_buffer_roundtrip() {
    let host = crate::host::host().expect("native device");
    let _ = host.log_messages();
    let len = 4096u64;
    let mut a = vec![0xA5u8; len as usize];
    let mut b = vec![0x3Cu8; len as usize];
    let at = a.as_mut_ptr() as u64;
    let bt = b.as_mut_ptr() as u64;
    crate::shadow::register(1, at, len);
    crate::shadow::register(2, bt, len);
    let a_shadow = crate::shadow::find(at, len).expect("registered title buffer A");
    let b_shadow = crate::shadow::find(bt, len).expect("registered title buffer B");
    assert!(placed(&a_shadow.buffer), "registered title A did not use native placement");
    assert!(placed(&b_shadow.buffer), "registered title B did not use native placement");
    assert!(!placed(&host.shared_buffer_now(len).expect("ordinary shared").0));
    assert_eq!(a_shadow.span(), (at, len));
    assert_eq!(b_shadow.span(), (bt, len));
    assert_eq!(a_shadow.offset(at + 256), 256);
    assert_ne!(a_shadow.gpu(at), b_shadow.gpu(bt));
    let list = host.new_list().expect("list");
    let back = host.read_back_buffer(len).expect("readback");
    a_shadow.refresh(&list, at, len);
    b_shadow.refresh(&list, bt, len);
    b_shadow.gpu_writes(&list, bt, len);
    unsafe {
        list.list.ResourceBarrier(&[
            transition(&a_shadow.buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&b_shadow.buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.list.CopyBufferRegion(&back, 0, &a_shadow.buffer, 0, len);
        list.list.CopyBufferRegion(&b_shadow.buffer, 0, &a_shadow.buffer, 0, len);
        list.list.ResourceBarrier(&[
            transition(&a_shadow.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
            transition(&b_shadow.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON),
        ]);
    }
    let weak = std::sync::Arc::downgrade(&a_shadow);
    crate::shadow::unregister(1, at);
    drop(a_shadow);
    assert!(weak.upgrade().is_some(), "recorded list must retain A");
    list.close();
    host.execute_sync_internal(&list);
    let mut mapped = std::ptr::null_mut();
    unsafe {
        back.Map(0, None, Some(&mut mapped)).expect("readback map");
        assert!(std::slice::from_raw_parts(mapped.cast::<u8>(), len as usize).iter().all(|&v| v == 0xA5));
        back.Unmap(0, None);
        assert!(host.device.GetDeviceRemovedReason().is_ok());
    }
    assert!(b.iter().all(|&v| v == 0xA5), "GPU writes must land in title memory");
    assert!(a.iter().all(|&v| v == 0xA5), "source remains unchanged");
    list.reset();
    assert!(weak.upgrade().is_none());
    crate::shadow::unregister(2, bt);
    drop(b_shadow);
    assert_eq!(host.log_messages(), None, "debug layer reported an error");
    eprintln!("native registered title buffer roundtrip passed: CPU refresh, GPU copy, CPU copy-back, recording lifetime");
}
