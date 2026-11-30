//! Authored physical check of the typed replacement's ordered calls.
//! The bridge uses a native D3D12 list, not the original title's objects.
use super::*;
use std::{cell::RefCell, mem::ManuallyDrop};
use windows::Win32::Graphics::{Direct3D::{D3D_FEATURE_LEVEL_12_0, Fxc::D3DCompile, ID3DBlob}, Direct3D12::*, Dxgi::*};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, s};

struct Native {
    list: ID3D12GraphicsCommandList,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    indirect: Option<(ID3D12CommandSignature, ID3D12Resource)>,
}
thread_local! { static NATIVE: RefCell<Option<Native>> = const { RefCell::new(None) }; }
fn native(f: impl FnOnce(&Native)) { NATIVE.with(|n| f(n.borrow().as_ref().unwrap())); }
extern "win64" fn pipeline(_: usize, _: usize) { native(|n| unsafe { n.list.SetPipelineState(&n.pipeline) }); }
extern "win64" fn signature(_: usize, _: usize) { native(|n| unsafe { n.list.SetComputeRootSignature(&n.root) }); }
extern "win64" fn uav(_: usize, p: u32, a: u64) { native(|n| unsafe { n.list.SetComputeRootUnorderedAccessView(p,a) }); }
extern "win64" fn constants(_: usize, p: u32, count: u32, values: usize, offset: u32) {
    native(|n| unsafe { n.list.SetComputeRoot32BitConstants(p,count,values as *const _,offset) });
}
fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    unsafe { list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: ManuallyDrop::new(None) }) },
    }]); }
}
extern "win64" fn barriers(_: usize, _: u32, _: usize) { native(|n| uav_barrier(&n.list)); }
extern "win64" fn dispatch(_: usize, x: u32, y: u32, z: u32) { native(|n| unsafe { n.list.Dispatch(x,y,z) }); }
extern "win64" fn dispatch_indirect(_:usize,_:usize,count:u32,_:usize,offset:u64,_:usize,_:u64) {
    native(|n| unsafe {
        let (signature,buffer)=n.indirect.as_ref().unwrap();
        n.list.ExecuteIndirect(signature,count,buffer,offset,None,0);
    });
}

#[test]
#[ignore = "physical RTX 3060 required; hold the exclusive GPU lock"]
fn compute_flush12_physical_ordered_dispatches() {
    physical_ordered_dispatches(false);
}

#[test]
#[ignore = "physical RTX 3060 required; hold the exclusive GPU lock"]
fn compute_indirect16_physical_ordered_dispatches() {
    physical_ordered_dispatches(true);
}

fn physical_ordered_dispatches(use_indirect:bool) {
    const SOURCE: &str = "#define RS \"RootConstants(num32BitConstants=2,b0),UAV(u0)\"\ncbuffer C:register(b0){uint index;uint value;}\nRWByteAddressBuffer result:register(u0);\n[RootSignature(RS)] [numthreads(1,1,1)] void main(){uint v=value;if(index!=0)v+=result.Load((index-1)*4);result.Store(index*4,v);}";
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter = (0..16).map_while(|i| factory.EnumAdapters1(i).ok()).find(|a| {
            a.GetDesc1().is_ok_and(|d| d.VendorId == 0x10de && String::from_utf16_lossy(&d.Description).contains("RTX 3060"))
        }).expect("RTX 3060 not found");
        eprintln!("physical adapter: {}",String::from_utf16_lossy(&adapter.GetDesc1().unwrap().Description).trim_end_matches('\0'));
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap();
        let device = device.unwrap();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0,D3D12_COMMAND_LIST_TYPE_DIRECT,&allocator,None).unwrap();
        list.Close().unwrap();
        let fence: ID3D12Fence = device.CreateFence(0,D3D12_FENCE_FLAG_NONE).unwrap();
        let event = CreateEventW(None,false,false,None).unwrap();
        let mut code: Option<ID3DBlob> = None;
        D3DCompile(SOURCE.as_ptr().cast(),SOURCE.len(),s!("authored"),None,None,s!("main"),s!("cs_5_1"),0,0,&mut code,None).unwrap();
        let code = code.unwrap();
        let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(),code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0,bytes).unwrap();
        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
            ..Default::default()
        };
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&pso_desc).unwrap();
        drop(ManuallyDrop::into_inner(pso_desc.pRootSignature));
        let make = |kind, state, flags| {
            let mut b: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: kind, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default() },
                D3D12_HEAP_FLAG_NONE, &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256, Height: 1, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_UNKNOWN,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags, ..Default::default() }, state, None, &mut b).unwrap();
            b.unwrap()
        };
        let output = make(D3D12_HEAP_TYPE_DEFAULT,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let readback = make(D3D12_HEAP_TYPE_READBACK,D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_FLAG_NONE);
        let poison=make(D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ,D3D12_RESOURCE_FLAG_NONE);
        let mut mapped=std::ptr::null_mut();
        poison.Map(0,None,Some(&mut mapped)).unwrap();
        mapped.cast::<u8>().write_bytes(0xA5,256);
        poison.Unmap(0,None);
        // Deliberately spaced nonzero records; nearby words are zero.
        let indirect_fixture=use_indirect.then(super::compute_indirect_test::IndirectFixture::new);
        let native_indirect=if use_indirect {
            let arguments=make(D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ,D3D12_RESOURCE_FLAG_NONE);
            let arg=D3D12_INDIRECT_ARGUMENT_DESC { Type:D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,..Default::default() };
            let desc=D3D12_COMMAND_SIGNATURE_DESC { ByteStride:12,NumArgumentDescs:1,pArgumentDescs:&arg,NodeMask:0 };
            let mut sig:Option<ID3D12CommandSignature>=None;
            device.CreateCommandSignature(&desc,None::<&ID3D12RootSignature>,&mut sig).unwrap();
            let mut mapped=std::ptr::null_mut();
            arguments.Map(0,None,Some(&mut mapped)).unwrap();
            mapped.cast::<u8>().write_bytes(0,256);
            for at in [20usize,48,76] {
                std::ptr::copy_nonoverlapping([1u32,1,1].as_ptr(),mapped.cast::<u8>().add(at).cast::<u32>(),3);
            }
            arguments.Unmap(0,None);
            Some((sig.unwrap(),arguments))
        } else {None};
        let transition = |before, after| D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE, Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // Borrowed COM pointer; output stays live through the fence.
                    pResource: std::mem::transmute_copy(&output), Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before, StateAfter: after,
                })
            }};
        NATIVE.with(|n| *n.borrow_mut()=Some(Native {list:list.clone(),root:root.clone(),pipeline:pso.clone(),indirect:native_indirect}));
        let mut vt=vec![0usize;0x498/8];
        for (slot, entry) in [(ls::SET_PIPELINE,pipeline as *const () as usize),(ls::COMPUTE_ROOT_SIGNATURE,signature as *const () as usize),
            (ls::COMPUTE_UAV,uav as *const () as usize),(ls::COMPUTE_CONSTANTS,constants as *const () as usize),
            (ls::BARRIER_GROUPS,barriers as *const () as usize),(ls::DISPATCH,dispatch as *const () as usize),
            (ls::EXECUTE_INDIRECT,dispatch_indirect as *const () as usize)] {
            vt[usize::from(slot)/8]=entry;
        }
        let mut token=0;
        for values in [[10u32,20,30],[4,5,6]] {
            let want=[values[0],values[0]+values[1],values.iter().sum()];
            for mode in 0..3 {
                allocator.Reset().unwrap();
                list.Reset(&allocator,None).unwrap();
                // Every submission must write its own output. A missing
                // indirect call cannot pass by reading the previous result.
                let to_dest=transition(D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_DEST);
                list.ResourceBarrier(std::slice::from_ref(&to_dest));
                list.CopyBufferRegion(&output,0,&poison,0,256);
                let to_write=transition(D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                list.ResourceBarrier(std::slice::from_ref(&to_write));
                if mode==0 {
                    list.SetPipelineState(&pso);list.SetComputeRootSignature(&root);
                    list.SetComputeRootUnorderedAccessView(1,output.GetGPUVirtualAddress());
                    for (index,value) in values.into_iter().enumerate() {
                        if index!=0 {uav_barrier(&list);}
                        let words=[index as u32,value];
                        list.SetComputeRoot32BitConstants(0,2,words.as_ptr().cast(),0);
                        list.Dispatch(1,1,1);
                    }
                } else {
                    let f=if mode==1 || use_indirect {FLAVOR_MAIN}else{FLAVOR_LIST};
                    let mut fake_list=vec![0usize;0x600/8];
                    fake_list[0]=vt.as_ptr() as usize;
                    let fake_pso=[0usize;8];
                    let mut state=vec![0usize;0x128/8];
                    state[0x118/8]=1;state[0x120/8]=fake_pso.as_ptr() as usize;
                    state[0x108/8]=0x0200_0000_ffff_ffff;
                    state[0x110/8]=0x0000_0000_0101_0000;
                    let mut ctx=vec![0usize;0x48000/8];
                    ctx[0x10/8]=state.as_ptr() as usize;
                    ctx[f.list_at/8]=fake_list.as_ptr() as usize;
                    ctx[(f.obj_at+0x48)/8]=fake_list.as_ptr() as usize;
                    ctx[0xDB00/8]=output.GetGPUVirtualAddress() as usize;
                    for (index,value) in values.into_iter().enumerate() {
                        ctx[f.mask_at/8]=((1u64<<37)|(1u64<<38)) as usize;
                        ctx[f.consts_at/8]=((value as u64)<<32 | index as u64) as usize;
                        if index!=0 {ctx[(f.obj_at+0x1B1A0)/8]=1;}
                        if let Some(fixture)=&indirect_fixture {
                            let at=20+index*28;
                            let arg=fixture.argument(0x2040,16);
                            if mode==1 {
                                assert!(replace_indirect(ctx.as_mut_ptr() as usize,0,arg.as_ptr() as usize,(at-16) as u32,true));
                            } else {
                                assert!(replace_indirect(ctx.as_mut_ptr() as usize,1,fixture.ring+at-4,4,true));
                            }
                        } else {
                            assert!(replace_dispatch(ctx.as_mut_ptr() as usize,f,1,1,1,true));
                        }
                        assert_eq!(ctx[f.mask_at/8],0);
                    }
                }
                let to_copy=transition(D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE);
                list.ResourceBarrier(std::slice::from_ref(&to_copy));
                list.CopyBufferRegion(&readback,0,&output,0,12);
                let to_uav=transition(D3D12_RESOURCE_STATE_COPY_SOURCE,D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                list.ResourceBarrier(std::slice::from_ref(&to_uav));
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                token+=1;
                queue.Signal(&fence,token).unwrap();
                fence.SetEventOnCompletion(token,event).unwrap();
                assert_eq!(WaitForSingleObject(event,10000).0,0);
                let mut data=std::ptr::null_mut();
                readback.Map(0,None,Some(&mut data)).unwrap();
                assert_eq!(std::slice::from_raw_parts(data.cast::<u32>(),3),want,"mode {mode}");
                readback.Unmap(0,None);
                device.GetDeviceRemovedReason().unwrap();
            }
        }
        NATIVE.with(|n| n.borrow_mut().take());
        let _=windows::Win32::Foundation::CloseHandle(event);
        eprintln!("direct and both {} replacement paths: 18 ordered shader words matched over six submissions",
            if use_indirect {"indirect"}else{"direct"});
    }
}
