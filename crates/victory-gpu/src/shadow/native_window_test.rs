//! Authored physical comparison of real unregistered title-memory lookups.
use super::*;
use crate::host::transition;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, IUnknown, Interface};
use windows_sys::Win32::System::Memory::*;

fn placed(buffer: &ID3D12Resource) -> bool {
    const KEY: GUID = GUID::from_u128(0x4ad534bf_99c0_4f5b_8e77_77b2100976ae);
    let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut bytes = size_of::<*mut std::ffi::c_void>() as u32;
    if unsafe { buffer.GetPrivateData(&KEY, &mut bytes, Some((&raw mut raw).cast())) }.is_ok() && !raw.is_null() {
        drop(unsafe { IUnknown::from_raw(raw) });
        true
    } else {
        false
    }
}

#[test]
#[ignore = "physical native title window comparison; run alone"]
fn native_window_and_exact_view_roundtrip() {
    let expected = std::env::var_os("VICTORY_EXPECT_NATIVE_WINDOW").is_some_and(|v| v == "1");
    let host = host().expect("native device");
    let _ = host.log_messages();
    let allocation = unsafe {
        VirtualAlloc(std::ptr::null(), 2 * WINDOW as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
    }.cast::<u8>();
    assert!(!allocation.is_null());
    let base = (allocation as u64).next_multiple_of(WINDOW);
    let (at, bt) = (base + 4096, base + 128 * 1024);
    let len = 4096u64;
    unsafe {
        (at as *mut u8).write_bytes(0xA5, len as usize);
        (bt as *mut u8).write_bytes(0x3C, len as usize);
    }
    assert!(in_buffer(at, len).is_none());
    let window = find_any(at, len).expect("loose title window");
    let view = exact(bt, len).expect("exact title view");
    assert!(window.window && window.card.is_none() && !window.in_place());
    assert_eq!(window.span(), (base, WINDOW));
    assert_eq!(view.span(), (bt, len));
    assert_eq!(placed(&window.buffer), expected, "loose window allocation path");
    assert_eq!(placed(&view.buffer), expected, "exact view allocation path");
    assert_ne!(window.buffer.as_raw(), view.buffer.as_raw());
    assert_eq!(window.offset(at), 4096);
    assert_eq!(view.offset(bt), 0);
    assert_eq!(window.gpu(at), unsafe { window.buffer.GetGPUVirtualAddress() } + 4096);
    assert!(!placed(&host.shared_buffer_now(len).expect("ordinary shared buffer").0));
    // An exact view of the same title range is still a different host
    // allocation. No guest CPU pointer or backing range was substituted.
    let list = host.new_list().expect("list");
    let readback = host.read_back_buffer(len).expect("readback");
    window.refresh(&list, at, len);
    view.refresh(&list, bt, len);
    view.gpu_writes(&list, bt, len);
    unsafe {
        list.list.ResourceBarrier(&[
            transition(&window.buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&view.buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        list.list.CopyBufferRegion(&readback, 0, &window.buffer, window.offset(at), len);
        list.list.CopyBufferRegion(&view.buffer, 0, &window.buffer, window.offset(at), len);
        list.list.ResourceBarrier(&[
            transition(&window.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON),
            transition(&view.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON),
        ]);
    }
    let weak = Arc::downgrade(&window);
    LOOSE.write().unwrap().remove(&(base, WINDOW));
    drop(window);
    assert!(weak.upgrade().is_some(), "recorded list retains the window after cache removal");
    list.close();
    host.execute_sync_internal(&list);
    let mut data = std::ptr::null_mut();
    unsafe {
        readback.Map(0, None, Some(&mut data)).expect("readback map");
        assert!(std::slice::from_raw_parts(data.cast::<u8>(), len as usize).iter().all(|&b| b == 0xA5));
        readback.Unmap(0, None);
        assert!(std::slice::from_raw_parts(bt as *const u8, len as usize).iter().all(|&b| b == 0xA5));
        assert!(host.device.GetDeviceRemovedReason().is_ok());
    }
    list.reset();
    assert!(weak.upgrade().is_none());
    EXACT.lock().unwrap().1.remove(&(bt, len));
    drop(view);
    drop(list);
    crate::watch::title_memory_freed(allocation as usize, 2 * WINDOW as usize);
    assert_ne!(unsafe { VirtualFree(allocation.cast(), 0, MEM_RELEASE) }, 0);
    assert_eq!(host.log_messages(), None);
    eprintln!("loose window/exact view readback and title copy-back passed (native expected {expected})");
}

#[test]
#[ignore = "physical two-sided title address arena; run alone"]
fn native_address_arena_shared_sides() {
    let expected = std::env::var_os("VICTORY_EXPECT_NATIVE_WINDOW").is_some_and(|v| v == "1");
    let host = host().expect("native device");
    let _ = host.log_messages();
    let mut bytes = vec![0x5Au8; 64 << 10];
    let (at, len) = (bytes.as_mut_ptr() as u64, bytes.len() as u64);
    let arena = by_address(at, len).expect("address arena");
    let card = arena.card.as_ref().expect("two sides");
    // Set VICTORY_MEMORY_CARD_MB=0 for both sides to be shared memory,
    // which is the production fallback of by_address.
    let staging = card.staging.resource().expect("address arena retains GPU-visible CPU side");
    assert_eq!(placed(staging), expected, "CPU side");
    assert_eq!(placed(&arena.buffer), expected, "shader-visible shared side");
    assert_ne!(staging.as_raw(), arena.buffer.as_raw());
    let list = host.new_list().expect("list");
    let readback = host.read_back_buffer(len).expect("readback");
    arena.refresh(&list, at, len);
    unsafe {
        list.list.ResourceBarrier(&[transition(&arena.buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.list.CopyBufferRegion(&readback, 0, &arena.buffer, 0, len);
        list.list.ResourceBarrier(&[transition(&arena.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
    }
    list.close();
    host.execute_sync_internal(&list);
    let mut data = std::ptr::null_mut();
    unsafe {
        readback.Map(0, None, Some(&mut data)).expect("readback map");
        assert_eq!(std::slice::from_raw_parts(data.cast::<u8>(), len as usize), bytes);
        readback.Unmap(0, None);
        assert!(host.device.GetDeviceRemovedReason().is_ok());
    }
    list.reset();
    drop(arena);
    assert_eq!(host.log_messages(), None);
    eprintln!("two-sided address arena readback passed (native expected {expected})");
}
