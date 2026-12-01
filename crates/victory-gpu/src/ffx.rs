//! The title's FidelityFX upscale (FSR 4 in the Series S profile) replaced by
//! a bilinear stretch, when DLSS is not taking it. FSR 4 is an INT8 network
//! (ten compute dispatches): on a card without DP4A (Maxwell) it is most of
//! the GPU frame. `victory_hle::modules::fidelityfx` answers the title's
//! upscale `ffxDispatch` with [`stretch`], which records a compute pass of
//! ours at that place of the title's list: each output texel samples the
//! rendered part of the colour input linearly (clamped, no sharpening, no
//! history). `VICTORY_FSR=native` keeps the title's own.
//!
//! shortcut: the jitter the title still applies to its render is not taken
//! out (FSR would), so the picture shimmers a little.
//!
//! Ported from the NVIDIA branch's `ffx.rs`, run through `crate::list::external`
//! as DLSS is.

use std::sync::atomic::{AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::s;

use crate::object::This;

/// Whether the title's upscale is replaced by the stretch
/// (`VICTORY_FSR` other than `native`).
pub fn replaced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("VICTORY_FSR").is_ok_and(|v| v == "native");
        tracing::info!(
            on,
            "the title's upscaler replaced by a linear stretch (VICTORY_FSR=native: not)"
        );
        on
    })
}

/// The stretch of the `render` texels of `color` onto the `output` texels
/// of `upscale` size, recorded at this place of title list `list`. False if
/// the title's own upscaler must run (nothing is recorded then).
pub fn stretch_on(
    list: This,
    color: This,
    output: This,
    render: (u32, u32),
    upscale: (u32, u32),
) -> bool {
    let plausible = |(w, h): (u32, u32)| (1..=16384).contains(&w) && (1..=16384).contains(&h);
    // A texture each way, the output one a shader can write.
    let (Some(c), Some(o)) = (
        crate::resource::host_copy(color),
        crate::resource::host_copy(output),
    ) else {
        return false;
    };
    if !plausible(render)
        || !plausible(upscale)
        || crate::host::legal_state(&o.texture, UNORDERED_ACCESS) != UNORDERED_ACCESS
        || crate::host::legal_state(&c.texture, NON_PIXEL_SHADER_RESOURCE)
            != NON_PIXEL_SHADER_RESOURCE
        || stretcher().is_none()
    {
        return false;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            ?render,
            ?upscale,
            "the title's upscale dispatch, replaced by a linear stretch (first one)"
        );
    });
    // SAFETY: title objects that live until the list has run.
    struct Textures(This, This);
    unsafe impl Send for Textures {}
    impl Textures {
        fn get(&self) -> (This, This) {
            (self.0, self.1)
        }
    }
    let textures = Textures(color, output);
    crate::list::external(
        list,
        Box::new(move |host| {
            let (color, output) = textures.get();
            let Some(stretch) = stretcher() else {
                return false;
            };
            if crate::external::prepare_input(host, color).is_none() {
                return false;
            }
            let (Some((c, _)), Some((o, _))) = (
                crate::external::host_texture(host, color, NON_PIXEL_SHADER_RESOURCE),
                crate::external::host_texture(host, output, UNORDERED_ACCESS),
            ) else {
                return false;
            };
            let done = stretch.record(&host.list, &c, &o, render, upscale);
            if done {
                crate::external::output_written(host, output, &o);
            }
            done
        }),
    )
}

const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
const UNORDERED_ACCESS: u32 = 0x8;

/// The stretch: a compute pipeline and a ring of descriptor pairs.
pub(crate) struct Stretch {
    pub(crate) root: ID3D12RootSignature,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) heap: ID3D12DescriptorHeap,
    step: u32,
    next: AtomicUsize,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Stretch {}
// SAFETY: as above.
unsafe impl Sync for Stretch {}

/// Descriptor pairs in the ring (one pair a dispatch; the title upscales
/// once a frame).
const SLOTS: u32 = 256;

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0), UAV(u0)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer C : register(b0) { float2 used; float2 size; };
Texture2D<float4> src : register(t0);
RWTexture2D<float4> dst : register(u0);
SamplerState linear_ : register(s0);
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID) {
    if (any((float2)id >= size)) return;
    float2 uv = ((float2)id + 0.5) / size * used;
    dst[id] = src.SampleLevel(linear_, uv, 0);
}
"#;

fn stretcher() -> Option<&'static Stretch> {
    static MADE: std::sync::OnceLock<Option<Stretch>> = std::sync::OnceLock::new();
    MADE.get_or_init(|| match make() {
        Ok(s) => Some(s),
        Err(e) => {
            tracing::warn!(error = %e, "no linear stretch for the upscaler");
            None
        }
    })
    .as_ref()
}

fn make() -> windows::core::Result<Stretch> {
    let device = &crate::host::host()
        .ok_or_else(windows::core::Error::empty)?
        .device;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the calls; out pointers ours.
    unsafe {
        let compiled = D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            s!("stretch"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        );
        if let Err(e) = compiled {
            if let Some(errors) = errors {
                let text = std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                );
                tracing::warn!("linear stretch: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.GetBufferPointer(),
                BytecodeLength: code.GetBufferSize(),
            },
            ..Default::default()
        };
        let pso = device.CreateComputePipelineState(&desc)?;
        let heap: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2 * SLOTS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        Ok(Stretch {
            root,
            pso,
            heap,
            step,
            next: AtomicUsize::new(0),
        })
    }
}

/// A typed format for a view of a texture of `format`.
fn typed(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R32G32B32A32_TYPELESS => DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R16G16_TYPELESS => DXGI_FORMAT_R16G16_FLOAT,
        f => f,
    }
}

impl Stretch {
    /// Records the stretch of `color` (its `used` texels) onto `output`
    /// (`size` texels), both in the states the shader needs, on `list`.
    /// Sets the list's compute root signature, pipeline and view heaps:
    /// the caller has its own bound again.
    pub(crate) fn record(
        &self,
        list: &ID3D12GraphicsCommandList,
        color: &ID3D12Resource,
        output: &ID3D12Resource,
        used: (u32, u32),
        size: (u32, u32),
    ) -> bool {
        let device = match crate::host::host() {
            Some(h) => &h.device,
            None => return false,
        };
        // SAFETY: live resources; an open list; a pair of our ring no frame
        // in flight reads (256 frames ago).
        unsafe {
            let (cd, od) = (color.GetDesc(), output.GetDesc());
            if cd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
                || od.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
                || !od
                    .Flags
                    .contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
            {
                return false;
            }
            let slot = (self.next.fetch_add(1, Ordering::Relaxed) % SLOTS as usize) as u32;
            let cpu = self.heap.GetCPUDescriptorHandleForHeapStart();
            let gpu = self.heap.GetGPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu.ptr + ((2 * slot + i) * self.step) as usize,
            };
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: typed(cd.Format),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MipLevels: 1,
                        ..Default::default()
                    },
                },
            };
            device.CreateShaderResourceView(color, Some(&srv), at(0));
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: typed(od.Format),
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV::default(),
                },
            };
            device.CreateUnorderedAccessView(output, None, Some(&uav), at(1));
            let consts = [
                used.0 as f32 / cd.Width as f32,
                used.1 as f32 / cd.Height as f32,
                size.0 as f32,
                size.1 as f32,
            ]
            .map(f32::to_bits);
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRoot32BitConstants(0, 4, consts.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(
                1,
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: gpu.ptr + u64::from(2 * slot * self.step),
                },
            );
            list.Dispatch(size.0.div_ceil(8), size.1.div_ceil(8), 1);
            list.ResourceBarrier(&[crate::indirect::uav_barrier()]);
        }
        true
    }
}
