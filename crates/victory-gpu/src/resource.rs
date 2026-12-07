//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

#[cfg(windows)]
pub(crate) mod alias_ownership;

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[cfg(windows)]
impl ResourceDesc {
    /// The texture of this one's levels from `base` on.
    fn from_level(&self, base: u32) -> ResourceDesc {
        let mut d = *self;
        if base > 0 {
            d.width = (d.width >> base).max(1);
            d.height = (d.height >> base).max(1);
            d.mip_levels -= base as u16;
        }
        d
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
        let refused = REFUSED.get_or_init(|| {
            STAND_INS.map(|(f, to)| {
                let Some(host) = crate::host::host() else {
                    return false;
                };
                let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                    ..Default::default()
                };
                // SAFETY: a plain query into our own structure.
                let asked = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut support).cast(),
                        size_of_val(&support) as u32,
                    )
                };
                let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                    | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
                let refused = asked.is_err() || support.Support1.0 & both != both;
                if refused {
                    tracing::info!(format = f, stand_in = to, "the host does not render to this format: a stand-in is used");
                }
                refused
            })
        });
        if refused[i] {
            return STAND_INS[i].1;
        }
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[cfg(windows)]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
#[cfg(windows)]
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The colour twin of title texture `this`, if it has one.
#[cfg(windows)]
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).and_then(|made| made.1)
}

/// The twin's texture, for the unordered access views of `this`.
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    twin.map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    let twin = twin?;
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `VICTORY_DEPTH_TWINS=0` makes none (such views stay null),
/// `VICTORY_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `VICTORY_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    span: Option<std::sync::Arc<alias_ownership::SpanOwner>>,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            crate::host::not_resident(),
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    let _ = crate::host::resident(&host.device, &texture);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            let _ = crate::host::resident(&host.device, &texture);
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS, false, span.clone()))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS, false, span)),
        behind: std::sync::atomic::AtomicU32::new(0),
        through,
        plane,
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// Views made in another format than their typed host texture's, since the
/// start ([`note_cast`]).
pub(crate) static CAST_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes a `kind` of view ("render target", "shader resource", ...) whose
/// title format `view` is not its typed host texture's `own`: D3D12 has
/// such a view read or write in the texture's format (shader views are
/// given it, `descriptor::host::fits`) or leaves it to the driver (render
/// targets), so an sRGB view of UNORM memory loses its conversion - linear
/// light stored in 8 bits without it keeps few steps in the dark. Each pair
/// is said once, with what the host allows of format casts.
/// shortcut: instrumentation for the posterised colours on NVIDIA
/// (2026-11-26); typeless host textures and the same format pass silently.
#[cfg(windows)]
pub(crate) fn note_cast(kind: &'static str, own: u32, view: u32) {
    if view == 0 || view == own || target_format(view) == own {
        return;
    }
    let typeless = family(own) == own && family(own + 1) == own;
    if typeless {
        return;
    }
    CAST_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<std::collections::BTreeSet<(&'static str, u32, u32)>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 128 && seen.insert((kind, own, view)) {
        let (fully_typed, relaxed) = casting_support();
        tracing::info!(
            kind,
            texture_format = own,
            view_format = view,
            same_family = family(own) == family(view),
            srgb_pair = SRGB.iter().any(|&(s, l)| (s == view && l == own) || (s == own && l == view)),
            host_casts_fully_typed = fully_typed,
            host_relaxed_casts = relaxed,
            "a view in another format than its typed host texture"
        );
    }
}

/// Whether the host may view a typed texture in another format of its
/// family (`CastingFullyTypedFormatSupported`), and in castable formats
/// named at creation (`RelaxedFormatCastingSupported`).
#[cfg(windows)]
pub(crate) fn casting_support() -> (bool, bool) {
    use windows::Win32::Graphics::Direct3D12::*;
    static SUPPORT: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *SUPPORT.get_or_init(|| {
        let Some(host) = crate::host::host() else {
            return (false, false);
        };
        let mut o3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
        let mut o12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: feature structures of their sizes.
        let (a, b) = unsafe {
            (
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS3,
                    (&raw mut o3).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS3>() as u32,
                ),
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS12,
                    (&raw mut o12).cast(),
                    size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
                ),
            )
        };
        let support = (
            a.is_ok() && o3.CastingFullyTypedFormatSupported.as_bool(),
            b.is_ok() && o12.RelaxedFormatCastingSupported.as_bool(),
        );
        tracing::info!(fully_typed = support.0, relaxed = support.1, "host format casting");
        support
    })
}

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

/// Byte ranges changed by a texture-to-buffer copy. Both layouts use the
/// destination footprint's dimensions; the scratch pitch is host aligned.
/// Only copied blocks (not row/slice padding or untouched texels) land.
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NativeReadbackRows {
    pub(crate) span: u64,
    pub(crate) size: u64,
    pub(crate) row: u64,
    pub(crate) pitch: u64,
    pub(crate) host_pitch: u64,
    column: u64,
    first: u64,
    rows: u64,
    slice_rows: u64,
    slices: u64,
}

#[cfg(windows)]
impl NativeReadbackRows {
    pub(crate) fn ranges(self) -> impl Iterator<Item = (u64, u64, u64)> {
        (0..self.slices).flat_map(move |z| (0..self.rows).map(move |y| {
            let line = self.first + z * self.slice_rows + y;
            (line * self.pitch + self.column, line * self.host_pitch + self.column, self.row)
        }))
    }
}

impl PlacedFootprint {
    #[cfg(test)]
    pub(crate) fn test_shape(offset: u64, format: u32, width: u32, height: u32,
        depth: u32, row_pitch: u32) -> Self {
        Self { offset, format, width, height, depth, row_pitch }
    }

    /// The texel extent of this placed source/destination footprint.
    pub(crate) fn dimensions(&self) -> (u32, u32, u32) {
        (self.width, self.height, self.depth)
    }

    /// Buffer-to-texture is the reverse of native readback: only the source
    /// rows actually sampled by the box need to be staged. The driver
    /// describes the destination plane, including its actual format.
    #[cfg(windows)]
    pub(crate) fn native_upload_rows(
        &self,
        destination: &windows::Win32::Graphics::Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT,
        dest_rows: u32, dest_row: u64,
        origin: [u32; 3], source_box: Option<[u32; 6]>,
        whole_only: bool,
    ) -> Option<(Self, NativeReadbackRows)> {
        if self.format != destination.Format.0 as u32 { return None; }
        let (element, block) = element(self.format)?;
        let block = u32::try_from(block).ok()?;
        let [sw, sh, sd] = [self.width, self.height, self.depth];
        let [dw, dh, dd] = [destination.Width, destination.Height, destination.Depth];
        if [sw, sh, sd, dw, dh, dd].contains(&0)
            || u64::from(dw.div_ceil(block)).checked_mul(element)? != dest_row
            || dh.div_ceil(block) != dest_rows
        { return None; }
        if whole_only && (source_box.is_some() || origin != [0;3] || [sw,sh,sd] != [dw,dh,dd]) {
            return None;
        }
        let [l,t,f,r,b,k] = source_box.unwrap_or([0,0,0,sw,sh,sd]);
        let [x,y,z] = origin;
        if l >= r || t >= b || f >= k || r > sw || b > sh || k > sd { return None; }
        let [w,h,d] = [r-l,b-t,k-f];
        let [end_x,end_y,end_z] = [x.checked_add(w)?,y.checked_add(h)?,z.checked_add(d)?];
        if end_x > dw || end_y > dh || end_z > dd { return None; }
        if ![l,t,x,y].iter().all(|n| n.is_multiple_of(block))
            || (!w.is_multiple_of(block) && (r != sw || end_x != dw))
            || (!h.is_multiple_of(block) && (b != sh || end_y != dh))
        { return None; }
        let (footprint,[size,full_row,full_rows,pitch]) = self.host_rows()?;
        if pitch < full_row || full_rows == 0 { return None; }
        let host_pitch = u64::from(footprint.row_pitch);
        let span = pitch.checked_mul(full_rows-1)?.checked_add(full_row)?;
        let slice_rows = u64::from(sh.div_ceil(block));
        let first = u64::from(f).checked_mul(slice_rows)?.checked_add(u64::from(t/block))?;
        let rows = u64::from(h.div_ceil(block));
        let slices = u64::from(d);
        let column = u64::from(l/block).checked_mul(element)?;
        let row = u64::from(w.div_ceil(block)).checked_mul(element)?;
        if column.checked_add(row)? > full_row { return None; }
        let last = first.checked_add((slices-1).checked_mul(slice_rows)?)?.checked_add(rows-1)?;
        if last >= full_rows
            || last.checked_mul(pitch)?.checked_add(column)?.checked_add(row)? > span
            || last.checked_mul(host_pitch)?.checked_add(column)?.checked_add(row)? > size
        { return None; }
        Some((footprint,NativeReadbackRows { span,size,row,pitch,host_pitch,column,first,rows,slice_rows,slices }))
    }

    /// A native readback plan uses the driver's source-plane footprint, not
    /// the original texture's packed format or inferred mip dimensions.
    #[cfg(windows)]
    pub(crate) fn native_readback_rows(
        &self,
        source: &windows::Win32::Graphics::Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT,
        source_rows: u32, source_row: u64,
        origin: [u32; 3], source_box: Option<[u32; 6]>,
        whole_only: bool,
    ) -> Option<(Self, NativeReadbackRows)> {
        if self.format != source.Format.0 as u32 { return None; }
        let (element, block) = element(self.format)?;
        let block = u32::try_from(block).ok()?;
        let [sw, sh, sd] = [source.Width, source.Height, source.Depth];
        let [dw, dh, dd] = [self.width, self.height, self.depth];
        if [sw, sh, sd, dw, dh, dd].contains(&0)
            || u64::from(sw.div_ceil(block)).checked_mul(element)? != source_row
            || sh.div_ceil(block) != source_rows
        { return None; }
        if whole_only && (source_box.is_some() || origin != [0; 3] || [sw, sh, sd] != [dw, dh, dd]) {
            return None;
        }
        let [l, t, f, r, b, k] = source_box.unwrap_or([0, 0, 0, sw, sh, sd]);
        let [x, y, z] = origin;
        if l >= r || t >= b || f >= k || r > sw || b > sh || k > sd { return None; }
        let [w, h, d] = [r-l, b-t, k-f];
        let [end_x, end_y, end_z] = [x.checked_add(w)?, y.checked_add(h)?, z.checked_add(d)?];
        if end_x > dw || end_y > dh || end_z > dd { return None; }
        // BC copies start on blocks; non-aligned ends are legal only at
        // both matching resource edges. Other cases remain unsupported.
        if ![l, t, x, y].iter().all(|n| n.is_multiple_of(block))
            || (!w.is_multiple_of(block) && (r != sw || end_x != dw))
            || (!h.is_multiple_of(block) && (b != sh || end_y != dh))
        { return None; }
        let (footprint, [size, full_row, full_rows, pitch]) = self.host_rows()?;
        if pitch < full_row || full_rows == 0 { return None; }
        let host_pitch = u64::from(footprint.row_pitch);
        let span = pitch.checked_mul(full_rows - 1)?.checked_add(full_row)?;
        let slice_rows = u64::from(dh.div_ceil(block));
        let first = u64::from(z).checked_mul(slice_rows)?.checked_add(u64::from(y / block))?;
        let rows = u64::from(h.div_ceil(block));
        let slices = u64::from(d);
        let column = u64::from(x / block).checked_mul(element)?;
        let row = u64::from(w.div_ceil(block)).checked_mul(element)?;
        if column.checked_add(row)? > full_row { return None; }
        let last = first.checked_add((slices-1).checked_mul(slice_rows)?)?.checked_add(rows-1)?;
        if last >= full_rows
            || last.checked_mul(pitch)?.checked_add(column)?.checked_add(row)? > span
            || last.checked_mul(host_pitch)?.checked_add(column)?.checked_add(row)? > size
        { return None; }
        Some((footprint, NativeReadbackRows { span, size, row, pitch, host_pitch, column, first, rows, slice_rows, slices }))
    }

    /// Exact full-subresource shape, excluding the title's row pitch.
    #[cfg(windows)]
    pub(crate) fn matches_host_shape(&self, host: &windows::Win32::Graphics::Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT) -> bool {
        self.format == host.Format.0 as u32
            && self.width == host.Width && self.height == host.Height
            && self.depth == 1 && host.Depth == 1
            && self.width != 0 && self.height != 0
    }

    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block).checked_mul(u64::from(self.depth))?;
        let last = u64::from(self.width).div_ceil(block).checked_mul(element)?;
        u64::from(self.row_pitch).checked_mul(lines.saturating_sub(1))?.checked_add(last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block).checked_mul(u64::from(self.depth))?.max(1);
        let row = u64::from(self.width).div_ceil(block).checked_mul(element)?;
        let pitch = row.max(1).checked_next_multiple_of(256)?;
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch.checked_mul(lines)?, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block) = element(format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_alignment)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries in an upload buffer.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        // A valid individual footprint can still overflow when placed after
        // the preceding resources. Validate the offset and end before
        // publishing this entry, using the same failure contract as footprint.
        let placement = footprint(desc).and_then(|one| {
            let offset = total.size.checked_next_multiple_of(one.alignment)?;
            let end = offset.checked_add(one.size)?;
            Some((one, offset, end))
        });
        let Some((one, offset, end)) = placement else {
            tracing::warn!(?desc, "no representable placement for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = end;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

/// As a [`PageMapper`], many at once: `(to, from, len)` each, in order.
pub type ManyPageMapper = fn(&[(u64, u64, u64)]) -> bool;

static MANY_PAGE_MAPPER: std::sync::OnceLock<ManyPageMapper> = std::sync::OnceLock::new();

/// The runtime's mapper of many pages at once.
pub fn use_many_page_mapper(mapper: ManyPageMapper) {
    let _ = MANY_PAGE_MAPPER.set(mapper);
}

pub(crate) fn many_page_mapper() -> Option<ManyPageMapper> {
    MANY_PAGE_MAPPER.get().copied()
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: std::sync::Arc<Memory>,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory: std::sync::Arc::new(memory),
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    // Texture staging can survive the guest wrapper. Keep its allocation
    // separately reference-counted, without changing ordinary buffers.
    CommittedTexture(std::sync::Arc<Memory>),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
    /// A native mapped host buffer returned by the title-buffer allocator
    /// replacement. Its CPU mapping is the title's address; its GPU address
    /// and D3D12 resource are the same allocation.
    #[cfg(windows)]
    Native {
        owner: std::sync::Arc<NativeTitleBuffer>,
        offset: usize,
    },
}

/// One allocation made by the original title-buffer interface, backed by a
/// native host buffer. The mapped pointer is returned to the title and the
/// same resource is used by Shadow and every GPU consumer.
#[cfg(windows)]
pub(crate) struct NativeTitleBuffer {
    backing: NativeHostBacking,
    pub(crate) data: *mut u8,
    pub(crate) gpu: u64,
    pub(crate) size: u64,
    // Actual mapped resource width, including private alignment padding.
    physical: u64,
    pub(crate) cpu: usize,
    pub(crate) mapped: usize,
    /// Unique publication identity, never reused with the CPU address.
    pub(crate) generation: u64,
    constructor_thread: std::thread::ThreadId,
    constructed: std::sync::atomic::AtomicBool,
    destroying: std::sync::atomic::AtomicBool,
    memory_class: u32,
    primary_out: usize,
    primary_width: u64,
    // The actual device 0x428 output for the initializing object. This is
    // not inferred from a later address-only lookup.
    primary_resource: std::sync::atomic::AtomicUsize,
    // Kept by the underlying heap notice until actual mapping unmap, even
    // if a descriptor holds only a COM resource and no NativeTitleBuffer.
    mapping_lifetime: std::sync::Weak<()>,
}

#[cfg(windows)]
enum NativeHostBacking {
    D3D12(windows::Win32::Graphics::Direct3D12::ID3D12Resource),
    // CPU fixture uses the same real section notice without forging a
    // D3D12 interface or initializing a device.
    #[cfg(test)]
    CpuNotice { _notice: windows::core::IUnknown },
}

#[cfg(windows)]
unsafe impl Send for NativeTitleBuffer {}
#[cfg(windows)]
unsafe impl Sync for NativeTitleBuffer {}

// A pooled buffer is persistently mapped until its final COM Release,
// not just until the last Resource/Shadow wrapper goes away. Descriptor
// slots can hold the native COM resource without holding this Rust Arc.
// A section-backed buffer instead retains its heap's mapping notice.
// Neither kind may unmap on destruction of this wrapper.

#[cfg(windows)]
type NativeTitleBufferMap = std::sync::Mutex<NativeTitleRegistry>;

#[cfg(windows)]
type NativeTitleRegistry = NativeRegistry<NativeTitleBuffer>;

struct NativeRegistry<T> {
    live: std::collections::HashMap<usize, std::sync::Arc<T>>,
    retired: Vec<RetiredNativeRange>,
}

impl<T> Default for NativeRegistry<T> {
    fn default() -> Self {
        Self { live: Default::default(), retired: Vec::new() }
    }
}

#[cfg(windows)]
impl NativeTitleBuffer {
    pub(crate) fn buffer(&self) -> &windows::Win32::Graphics::Direct3D12::ID3D12Resource {
        match &self.backing {
            NativeHostBacking::D3D12(buffer) => buffer,
            #[cfg(test)]
            NativeHostBacking::CpuNotice { .. } => panic!("CPU fixture cannot call D3D12"),
        }
    }

    pub(crate) fn accessible(&self) -> bool {
        !self.destroying.load(std::sync::atomic::Ordering::Acquire)
            && (self.constructed.load(std::sync::atomic::Ordering::Acquire)
                || self.constructor_thread == std::thread::current().id())
    }
}

/// A logical free is not the physical unmap. Until the heap's mapping
/// notice releases and the unmap succeeds, this range is not an original
/// allocator pointer and cannot be admitted as a new address Resource.
struct RetiredNativeRange {
    cpu: usize,
    physical: u64,
    lifetime: std::sync::Weak<()>,
}

fn retired_native_overlap(retired: &mut Vec<RetiredNativeRange>, address: usize, len: u64) -> bool {
    retired.retain(|r| r.lifetime.strong_count() != 0);
    let Some(end) = usize::try_from(len).ok().and_then(|n| address.checked_add(n)) else {
        return true;
    };
    len != 0 && retired.iter().any(|r| {
        r.cpu < end && usize::try_from(r.physical).ok()
            .and_then(|n| r.cpu.checked_add(n)).is_none_or(|limit| address < limit)
    })
}

#[cfg(windows)]
fn native_title_buffers() -> &'static NativeTitleBufferMap {
    static BUFFERS: std::sync::OnceLock<NativeTitleBufferMap> = std::sync::OnceLock::new();
    BUFFERS.get_or_init(Default::default)
}

#[cfg(windows)]
static NATIVE_TITLE_USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(windows)]
pub(crate) fn native_title_used() -> bool {
    NATIVE_TITLE_USED.load(std::sync::atomic::Ordering::Acquire)
}

/// Both allocation and hook installation use the same admission gate.
/// A pointer may escape only once all raw CPU/GPU consumers are proved.
#[cfg(windows)]
pub const fn native_title_admission_ready() -> bool {
    const COMMAND_POSITION_CPU_CONTRACT_COMPLETE: bool = false;
    COMMAND_POSITION_CPU_CONTRACT_COMPLETE
}

/// A constructor owns this exact generation until its original result is
/// known. Dropping an uncommitted ticket rolls back only its own allocation;
/// the original failure branch may already have released it.
#[cfg(windows)]
pub struct NativeTitleConstruction(Option<std::sync::Arc<NativeTitleBuffer>>);

#[cfg(windows)]
impl NativeTitleConstruction {
    pub fn pointer(&self) -> usize {
        self.0.as_ref().map_or(0, |owner| owner.cpu)
    }

    /// Constructor failure has its own checked callsite, and may free only
    /// the allocation from this constructor's ticket.
    pub fn failure_lease(&self) -> Option<NativeTitleDestruction> {
        self.0.as_ref().map(|owner| NativeTitleDestruction(owner.clone()))
    }

    /// Publish only the resource actually returned by the checked original
    /// constructor. The same allocation must still own the registry entry
    /// and the original constructor's CPU pointer, not a later alias.
    pub fn commit(mut self, cpu: usize, resource: usize, width: u64) -> bool {
        let Some(owner) = self.0.as_ref() else { return false; };
        let registry = native_title_buffers().lock().unwrap_or_else(|e| e.into_inner());
        if cpu != owner.cpu || resource == 0 || width != owner.primary_width || !owner.accessible()
            || owner.primary_resource.load(std::sync::atomic::Ordering::Acquire) != resource
            || !registry.live.get(&cpu).is_some_and(|live| std::sync::Arc::ptr_eq(live, owner))
            || !crate::shadow::native_resource_owner(resource, cpu as u64, Some(width))
                .is_some_and(|registered| std::sync::Arc::ptr_eq(&registered, owner))
        {
            return false;
        }
        owner.constructed.store(true, std::sync::atomic::Ordering::Release);
        drop(registry);
        self.0.take();
        true
    }
}

#[cfg(windows)]
impl Drop for NativeTitleConstruction {
    fn drop(&mut self) {
        let Some(owner) = self.0.take() else { return; };
        let mut registry = native_title_buffers().lock().unwrap_or_else(|e| e.into_inner());
        if retire_exact_native(&mut registry, &owner) {
            drop(registry);
            finish_native_free(owner);
        }
    }
}

/// Replaces the original default-memory allocation for supported title
/// buffers. The RHI hook has already filtered to memory classes 2/3 and
/// applied the original size/alignment rounding. The title's CPU pointer and
/// remapped address are both registered before its resource constructor.
#[cfg(windows)]
pub fn allocate_native_title_buffer(
    size: u64,
    alignment: u64,
    remap_cpu: u64,
    remap_size: u64,
    remap_gpu: u64,
    memory_class: u32,
    primary_out: usize,
    primary_width: u64,
) -> Option<NativeTitleConstruction> {
    // The RHI hook has already filtered the exact buffer callsite, selected
    // memory class 2/3, and applied the allocator's size/alignment rounding.
    // Keep the experiment opt-in; otherwise the original XMem path runs.
    // Raw CPU transforms (rectangle expansion, movie planes and texture
    // staging) can follow GPU writes inside a single original recording.
    // Their command-position implementation and original caller coverage
    // are required before a native pointer can escape to the title. The
    // original allocator remains in charge even with the pool flag set.
    if !matches!(memory_class, 2 | 3) || primary_out == 0 || primary_width == 0 || primary_width > size
        || !native_title_request_ok(size, alignment,
        native_title_admission_ready() && crate::pool::native_title_on()) {
        return None;
    }
    let host = crate::host::host()?;
    // D3D12 CBVs round up to 256 bytes. Keep the guest's logical extent
    // separately and reserve the padded physical bytes before publication.
    let width = size.checked_next_multiple_of(256)?;
    let physical_width = width.checked_next_multiple_of(65536)?;
    let admit = |cpu: u64| native_title_guest_range(
        cpu, physical_width, alignment, remap_cpu, remap_size, remap_gpu
    ).is_some();
    // Only publish backing with an explicit mapping lifetime and a bounded
    // section budget. Driver Map pointers cannot prove when their address
    // stops naming this allocation (and may exceed the title's 40-bit VA).
    // A refused section placement leaves the original allocator in charge.
    let (buffer, data, mapping_lifetime) =
        crate::port::allocate_owned_title_buffer(&host.device, width, admit)?;
    // SAFETY: a live buffer placed over the owned section.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let physical = unsafe { buffer.GetDesc() }.Width;
    if physical < width || gpu == 0 || gpu.checked_add(physical).is_none() {
        return None;
    }
    let cpu = data as usize;
    let mapped = native_title_guest_range(cpu as u64, physical, alignment, remap_cpu, remap_size, remap_gpu)? as usize;
    publish_native_title_buffer(NativeHostBacking::D3D12(buffer), cpu, mapped, gpu, size, physical,
        mapping_lifetime, memory_class, primary_out, primary_width)
}

#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
fn publish_native_title_buffer(
    backing: NativeHostBacking, cpu: usize, mapped: usize, gpu: u64, size: u64, physical: u64,
    mapping_lifetime: std::sync::Weak<()>, memory_class: u32, primary_out: usize, primary_width: u64,
) -> Option<NativeTitleConstruction> {
    if !alias_ownership::track_mapping(cpu as u64, physical, mapping_lifetime.clone()) {
        return None;
    }
    static NEXT_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let generation = NEXT_GENERATION.fetch_update(
        std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed,
        |n| n.checked_add(1),
    ).ok()?;
    let owner = std::sync::Arc::new(NativeTitleBuffer {
        backing,
        data: cpu as *mut u8,
        gpu,
        size,
        physical,
        cpu,
        mapped,
        generation,
        constructor_thread: std::thread::current().id(),
        constructed: std::sync::atomic::AtomicBool::new(false),
        destroying: std::sync::atomic::AtomicBool::new(false),
        memory_class,
        primary_out,
        primary_width,
        primary_resource: std::sync::atomic::AtomicUsize::new(0),
        mapping_lifetime,
    });
    let mut buffers = native_title_buffers()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    buffers.live
        .try_reserve(if mapped == cpu { 1 } else { 2 })
        .ok()?;
    // Reserve retirement capacity before any title pointer escapes. The
    // original free is infallible; it must never need to allocate a ticket.
    let live_count = buffers.live.len();
    buffers.retired.try_reserve(live_count.checked_add(1)?).ok()?;
    // The admitted remap is identity. Reject any intersection, not merely
    // equal base keys: a mapping must have one canonical native owner.
    if retired_native_overlap(&mut buffers.retired, cpu, physical)
        || !matches!(native_title_range(&buffers.live, cpu, physical, |o| (o.cpu, o.size, o.physical)), NativeRange::Unknown)
        || (mapped != cpu && buffers.live.contains_key(&mapped)) {
        return None;
    }
    buffers.live.insert(cpu, owner.clone());
    if mapped != cpu {
        buffers.live.insert(mapped, owner.clone());
    }
    NATIVE_TITLE_USED.store(true, std::sync::atomic::Ordering::Release);
    Some(NativeTitleConstruction(Some(owner)))
}

#[cfg(windows)]
fn native_title_buffer_at(buffers: &mut NativeTitleRegistry, address: usize, len: u64) -> NativeRange<NativeTitleBuffer> {
    native_registry_lease(buffers, address, len,
        |owner| (owner.cpu, owner.size, owner.physical), NativeTitleBuffer::accessible)
}

/// Native allocations have one canonical CPU range. An address inside it
/// can be an original Resource alias, not a new owner. Reject a request
/// crossing an allocation boundary; never publish a borrowed pointer for
/// a partially owned native allocation.
pub(crate) enum NativeRange<T> {
    Unknown,
    Owned(std::sync::Arc<T>, usize),
    Conflict,
}

fn native_registry_lease<T>(
    registry: &mut NativeRegistry<T>, address: usize, len: u64,
    extent: impl Fn(&T) -> (usize, u64, u64),
    accessible: impl Fn(&T) -> bool,
) -> NativeRange<T> {
    if retired_native_overlap(&mut registry.retired, address, len) {
        return NativeRange::Conflict;
    }
    match native_title_range(&registry.live, address, len, extent) {
        NativeRange::Owned(owner, _) if !accessible(&owner) => NativeRange::Conflict,
        other => other,
    }
}

/// Acquire the exact live allocation under the allocator lock. Free either
/// precedes this operation (Conflict) or follows the strong owner lease.
/// The lease, not a second address lookup, must select a Resource/Shadow.
/// In particular an allocation's numeric address cannot serve as identity.
#[cfg(windows)]
pub(crate) fn native_title_lease(address: u64, len: u64) -> NativeRange<NativeTitleBuffer> {
    if !native_title_used() { return NativeRange::Unknown; }
    let Ok(at) = usize::try_from(address) else { return NativeRange::Conflict; };
    let mut registry = native_title_buffers().lock().unwrap_or_else(|e| e.into_inner());
    native_title_buffer_at(&mut registry, at, len.max(1))
}

fn native_title_range<T>(
    buffers: &std::collections::HashMap<usize, std::sync::Arc<T>>,
    address: usize,
    len: u64,
    extent: impl Fn(&T) -> (usize, u64, u64),
) -> NativeRange<T> {
    let Some(end) = usize::try_from(len).ok().and_then(|n| address.checked_add(n)) else {
        return NativeRange::Conflict;
    };
    if len == 0 { return NativeRange::Conflict; }
    let mut found = NativeRange::Unknown;
    for (&key, owner) in buffers {
        let (base, size, physical) = extent(owner);
        if key != base || size == 0 { continue; }
        let Some(limit) = usize::try_from(physical).ok().and_then(|n| base.checked_add(n)) else {
            return NativeRange::Conflict;
        };
        if base < end && address < limit {
            let Some(logical_end) = usize::try_from(size).ok().and_then(|n| base.checked_add(n)) else {
                return NativeRange::Conflict;
            };
            if !matches!(found, NativeRange::Unknown) || address < base || end > logical_end || logical_end > limit {
                return NativeRange::Conflict;
            }
            found = NativeRange::Owned(owner.clone(), address - base);
        }
    }
    found
}

/// Raw deferred CPU operations have no Resource pointer. Pin every live
/// native allocation intersecting their range before the title can free it.
/// A copy can cross allocation boundaries or start outside native memory.
#[cfg(windows)]
pub(crate) fn native_title_range_owners(address: usize, len: usize) -> Option<Vec<std::sync::Arc<NativeTitleBuffer>>> {
    if !NATIVE_TITLE_USED.load(std::sync::atomic::Ordering::Acquire) || len == 0 {
        return Some(Vec::new());
    }
    let mut buffers = native_title_buffers().lock().unwrap_or_else(|e| e.into_inner());
    // Reject a new raw deferred read/write after logical free rather than
    // treating a retired mapping as ordinary CPU memory. Capture all live
    // owners in the same critical section as the retirement check.
    address.checked_add(len)?;
    if retired_native_overlap(&mut buffers.retired, address, len as u64) { return None; }
    let owners = native_title_intersecting_owners(&buffers.live, address, len, |owner| (owner.cpu, owner.physical));
    owners.iter().all(|owner| owner.accessible()).then_some(owners)
}

fn native_title_intersecting_owners<T>(
    buffers: &std::collections::HashMap<usize, std::sync::Arc<T>>,
    address: usize,
    len: usize,
    extent: impl Fn(&T) -> (usize, u64),
) -> Vec<std::sync::Arc<T>> {
    let Some(end) = address.checked_add(len) else { return Vec::new(); };
    if len == 0 { return Vec::new(); }
    buffers.iter().filter_map(|(&key, owner)| {
        let (base, size) = extent(owner);
        // Registry aliases must not acquire duplicate references. Native
        // allocation admission currently requires CPU and mapped identity.
        if key != base || size == 0 { return None; }
        let limit = base.checked_add(usize::try_from(size).ok()?)?;
        (base < end && address < limit).then(|| owner.clone())
    }).collect()
}

/// The title's address arithmetic is preserved. A different CPU/GPU
/// alias would require proof that raw CPU consumers can dereference both
/// aliases; do not manufacture such an alias in the native allocation.
fn native_title_guest_range(
    cpu: u64, size: u64, alignment: u64,
    remap_cpu: u64, remap_size: u64, remap_gpu: u64,
) -> Option<u64> {
    if cpu == 0 || size == 0 || alignment == 0 || !cpu.is_multiple_of(alignment) { return None; }
    let end = cpu.checked_add(size)?;
    if end > 1u64 << 40 { return None; }
    let remap_end = remap_cpu.checked_add(remap_size)?;
    if remap_size != 0 && cpu < remap_end && remap_cpu < end {
        if cpu < remap_cpu || end > remap_end || remap_gpu != remap_cpu { return None; }
    }
    let mapped = native_title_alias(cpu, remap_cpu, remap_size, remap_gpu);
    (mapped == cpu).then_some(mapped)
}

/// The address passed to the title's resource constructor: the CPU pointer,
/// translated only when it lies inside the title's current remap window.
fn native_title_alias(cpu: u64, remap_cpu: u64, remap_size: u64, remap_gpu: u64) -> u64 {
    // Match 0x6DC20 exactly: `remap_cpu > cpu` or wrapped
    // `remap_cpu + remap_size <= cpu` leaves the pointer alone; otherwise
    // the GPU base is added to the CPU-relative offset (both additions wrap).
    let end = remap_cpu.wrapping_add(remap_size);
    if remap_cpu > cpu || end <= cpu {
        cpu
    } else {
        remap_gpu.wrapping_add(cpu.wrapping_sub(remap_cpu))
    }
}

fn native_title_request_ok(size: u64, alignment: u64, enabled: bool) -> bool {
    enabled
        && size != 0
        && size <= crate::pool::native_title_max_width()
        && alignment >= 16
        && alignment.is_power_of_two()
        && alignment <= 128
}

/// The original GPU allocator's matching free. Only allocations made by our
/// wrapper are removed; every other pointer remains on the original path.
#[cfg(windows)]
#[derive(Debug, PartialEq, Eq)]
pub enum NativeTitleFree {
    Original,
    Released,
    InvalidNative,
}

#[cfg(windows)]
fn native_free_route<T>(
    live: &std::collections::HashMap<usize, std::sync::Arc<T>>,
    retired: &mut Vec<RetiredNativeRange>,
    memory_class: u32,
    cpu: usize,
    extent: impl Fn(&T) -> (usize, u64, u64),
) -> NativeTitleFree {
    if cpu == 0 || cpu == usize::MAX { return NativeTitleFree::Original; }
    if live.contains_key(&cpu) {
        // Both admitted classes go to the same original heap. Do not
        // consume a live owner through the low-class original free.
        return if native_free_class(memory_class) { NativeTitleFree::Released }
            else { NativeTitleFree::InvalidNative };
    }
    if retired_native_overlap(retired, cpu, 1)
        || !matches!(native_title_range(live, cpu, 1, extent), NativeRange::Unknown)
    { NativeTitleFree::InvalidNative } else { NativeTitleFree::Original }
}

/// Original 0x1086B0 compares BL, not EBX. The destructor sets only CL,
/// and its low byte can carry the original owned-memory flag as well.
/// Preserve the original high-heap branch while requiring our admitted
/// low-two-bit memory class.
fn native_free_class(memory_class: u32) -> bool {
    matches!(memory_class & 3, 2 | 3)
}

/// Captures the exact allocation before the original destructor releases
/// its Resource. The subsequent raw pointer free must name this generation.
#[cfg(windows)]
#[derive(Clone)]
pub struct NativeTitleDestruction(std::sync::Arc<NativeTitleBuffer>);

#[cfg(windows)]
pub fn native_title_destruction(resource: usize, cpu: usize, memory_class: u32) -> Option<NativeTitleDestruction> {
    if !native_title_used() || resource == 0 || cpu == 0 { return None; }
    let mut registry = native_title_buffers().lock().unwrap_or_else(|e| e.into_inner());
    let NativeRange::Owned(owner, 0) = native_title_buffer_at(&mut registry, cpu, 1) else { return None; };
    if !owner.constructed.load(std::sync::atomic::Ordering::Acquire)
        || memory_class & 3 != owner.memory_class
        || owner.primary_resource.load(std::sync::atomic::Ordering::Acquire) != resource
        || !crate::shadow::native_resource_owner(resource, cpu as u64, Some(owner.primary_width))
            .is_some_and(|registered| std::sync::Arc::ptr_eq(&registered, &owner))
    {
        return None;
    }
    // Prevent new address-only bindings as soon as destruction begins,
    // not just when the original function reaches its later raw free.
    owner.destroying.store(true, std::sync::atomic::Ordering::Release);
    Some(NativeTitleDestruction(owner))
}

/// The checked destructor has no exact primary Resource lease. An ordinary
/// pointer still belongs to the original free path, but an address match
/// alone cannot authorize retirement of a native allocation.
#[cfg(windows)]
pub fn native_title_unowned_destruction(memory_class: u32, cpu: usize) -> NativeTitleFree {
    if !native_title_used() { return NativeTitleFree::Original; }
    let mut registry = native_title_buffers().lock().unwrap_or_else(|e| e.into_inner());
    let NativeRegistry { live, retired } = &mut *registry;
    unowned_destructor_route(native_free_route(live, retired, memory_class, cpu, |o| (o.cpu, o.size, o.physical)))
}

fn unowned_destructor_route(route: NativeTitleFree) -> NativeTitleFree {
    match route {
        NativeTitleFree::Original => NativeTitleFree::Original,
        _ => NativeTitleFree::InvalidNative,
    }
}

#[cfg(windows)]
impl NativeTitleDestruction {
    pub fn release(&self, memory_class: u32, cpu: usize) -> NativeTitleFree {
        if cpu != self.0.cpu || memory_class & 3 != self.0.memory_class {
            return NativeTitleFree::InvalidNative;
        }
        let mut buffers = native_title_buffers().lock().unwrap_or_else(|e| e.into_inner());
        if !retire_exact_native(&mut buffers, &self.0) {
            return NativeTitleFree::InvalidNative;
        }
        drop(buffers);
        finish_native_free(self.0.clone());
        NativeTitleFree::Released
    }
}

#[cfg(windows)]
fn retire_exact_native(buffers: &mut NativeTitleRegistry, owner: &std::sync::Arc<NativeTitleBuffer>) -> bool {
    let retired = retire_registry_owner(buffers, owner, |o| (o.cpu, o.mapped, o.physical, o.mapping_lifetime.clone()));
    if retired {
        owner.destroying.store(true, std::sync::atomic::Ordering::Release);
    }
    retired
}

fn retire_registry_owner<T>(
    buffers: &mut NativeRegistry<T>, owner: &std::sync::Arc<T>,
    extent: impl FnOnce(&T) -> (usize, usize, u64, std::sync::Weak<()>),
) -> bool {
    let (cpu, mapped, physical, lifetime) = extent(owner);
    if !remove_exact_native_aliases(&mut buffers.live, cpu, owner, |_| (cpu, mapped)) {
        return false;
    }
    buffers.retired.push(RetiredNativeRange {
        cpu, physical, lifetime,
    });
    true
}

#[cfg(windows)]
fn finish_native_free(owner: std::sync::Arc<NativeTitleBuffer>) {
    // Logical free invalidates CPU-address caches and readback tickets
    // before the native memory can be reused. The mapping remains held
    // by recorded commands and native resources through completion.
    crate::descriptor::forget_native_records(owner.generation);
    crate::watch::title_memory_freed(owner.cpu, owner.physical as usize);
    crate::host::retire(owner);
}

fn remove_exact_native_aliases<T>(
    buffers: &mut std::collections::HashMap<usize, std::sync::Arc<T>>,
    address: usize,
    expected: &std::sync::Arc<T>,
    aliases: impl FnOnce(&T) -> (usize, usize),
) -> bool {
    if !buffers.get(&address).is_some_and(|owner| std::sync::Arc::ptr_eq(owner, expected)) {
        return false;
    }
    remove_native_title_aliases(buffers, address, aliases)
}

fn remove_native_title_aliases<T>(
    buffers: &mut std::collections::HashMap<usize, std::sync::Arc<T>>,
    address: usize,
    aliases: impl FnOnce(&T) -> (usize, usize),
) -> bool {
    let Some(owner) = buffers.get(&address) else {
        return false;
    };
    let (cpu, mapped) = aliases(owner);
    if address != cpu && address != mapped
        || !buffers.get(&cpu).is_some_and(|o| std::sync::Arc::ptr_eq(owner, o))
        || !buffers.get(&mapped).is_some_and(|o| std::sync::Arc::ptr_eq(owner, o))
    {
        return false;
    }
    buffers.remove(&cpu);
    buffers.remove(&mapped);
    true
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Independent address exclusion survives remaps/alias-table replacement.
    #[cfg(windows)]
    alias_span: Option<std::sync::Arc<alias_ownership::SpanOwner>>,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    #[cfg(windows)]
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// The bytes the host gives it.
    bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// Made without memory of its own (`crate::tiles`): the tiles its
    /// levels have been given. Its `bytes` are 0: what it holds of the card
    /// is counted there.
    pub(crate) tiled: Option<std::sync::Arc<crate::tiles::Tiled>>,
    /// Only the private sparse publication path sets this provenance.
    /// Generic acquisition excludes this native resource; the private SRV
    /// acquisition transfers a range lease before exposing it. The serial
    /// names the exact independently available ordinary fallback.
    sparse_fallback_serial: Option<u64>,
    /// Fully covered private owner without an ordinary allocation. It
    /// never satisfies generic native acquisition or the paired SRV path.
    single_native_private: bool,
    /// A late required ordinary consumer has requested recovery. Keep
    /// the private generation through failed allocation/source attempts.
    single_native_fallback_requested: std::sync::atomic::AtomicBool,
    /// A newly recreated ordinary generation must finish its required
    /// recovery before a raw reader receives an untracked native borrow.
    single_native_recovery: bool,
    /// A raw ordinary borrower cannot be proven quiescent from Arc/COM
    /// counts. Once exposed, exclude this identity from migration.
    raw_exposed: std::sync::atomic::AtomicBool,
    /// CPU-only geometry and source ownership of the exact completed
    /// sparse upload. Never enters the ordinary per-resource staging cache.
    pub(crate) sparse_source: Option<std::sync::Arc<crate::texture::Staging>>,
    /// The title's level its level 0 is ([`held_only`]): larger levels have
    /// no place in it.
    pub(crate) base: u32,
    /// Tells host copies apart that one texture had one after the other.
    pub(crate) serial: u64,
    /// Made in place of one with fewer levels: the slots that show that one
    /// are made again once this one was filled whole.
    pub(crate) grown: std::sync::atomic::AtomicBool,
    /// What the last submitted upload put in it.
    pub(crate) holds: std::sync::Arc<Holds>,
    /// Who makes its first upload (`crate::texture::ahead`).
    pub(crate) ahead: std::sync::atomic::AtomicU8,
    /// First submitted ordinary recovery for this exact native identity.
    pub(crate) recovery_after: std::sync::atomic::AtomicU64,
    /// Latest submitted ordinary snapshot/native write for this exact
    /// identity. Zero denotes a worker-only completed snapshot.
    pub(crate) snapshot_after: std::sync::atomic::AtomicU64,
    /// Only an independently committed host texture has no placed-resource
    /// activation/aliasing dependency on the normal graphics queue.
    pub(crate) ahead_committed: bool,
    /// This allocation came from the placed-resource pool and needs its
    /// one-time aliasing barrier before its first native use.
    pub(crate) pooled: bool,
    /// Committed only when the submission/prelude containing that barrier
    /// is being assembled; dropped recordings leave it clear.
    pub(crate) aliasing_done: std::sync::atomic::AtomicBool,
    /// Host-side copy/resolve output, committed only when its owning list is
    /// submitted. A dropped recording must not suppress a later title upload.
    pub(crate) host_written: std::sync::atomic::AtomicBool,
    /// Changes whenever title memory or its mapping invalidates that output.
    /// Pending submission callbacks compare this before publishing it.
    pub(crate) host_written_generation: std::sync::atomic::AtomicU64,
    /// The texture's flags (asked once: the runtime takes 100 ns to say, and
    /// every texture of every draw is asked about).
    flags: u32,
    /// Retain the title span while a native recording can still refer to it.
    alias_span: Option<alias_ownership::NativeSpan>,
}

/// What a host copy was filled with last: the first level of it and the
/// hash of the title memory it was read from.
#[cfg(windows)]
pub(crate) type Holds = std::sync::Mutex<Option<(u32, crate::texture::Digest)>>;

/// [`HostTexture::serial`] of the last one made.
#[cfg(windows)]
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
#[cfg(windows)]
type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
#[cfg(windows)]
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only by
    /// [`let_go_idle`] and when the title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// The last full committed ordinary generation. When `made` is a
    /// sparse generation, ordinary consumers keep using this independent
    /// copy even while sparse descriptors and command lists retain `made`.
    ordinary: std::sync::Mutex<Option<Made>>,
    /// Sticky publication evidence, including generations since swept.
    /// A first-private claim must never accept an empty-slot ABA.
    native_published: std::sync::atomic::AtomicBool,
    /// One queued or running worker claim. The mask coalesces requests
    /// for the exact pair of generations, never across a replacement.
    sparse_demand: std::sync::Mutex<Option<SparseDemand>>,
    /// Recent actual private SRV demand, not a guessed sweep request.
    qualified_sparse: std::sync::Mutex<Option<SparseHistory>>,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// Sparse use is independent of ordinary activity. A hot ordinary
    /// consumer must not keep an unused duplicate sparse owner alive.
    sparse_used: std::sync::atomic::AtomicU64,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// An exact memory-allocation failure of this texture, not a global
    /// guess from another allocation. No native identity was published.
    retry_at: std::sync::atomic::AtomicU64,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// The lowest level a view asked for since it had no host copy
    /// ([`want_level`]; `u32::MAX`: none said).
    wanted: std::sync::atomic::AtomicU32,
    /// The next host copy takes the place of one with fewer levels.
    grown: std::sync::atomic::AtomicBool,
    /// The next identity replaces one whose worker completion was
    /// unproved; static publication requires an ordinary completion.
    ahead_recover: std::sync::atomic::AtomicBool,
}

#[cfg(windows)]
struct PendingResidency {
    /// None is a private first-residency flight. A replacement must
    /// compare this exact old native serial before changing the owner.
    replaces: Option<u64>,
    sparse: bool,
    ordinary_serial: u64,
    requested: u32,
    single_native: bool,
    flight: ResidencyFlight,
}

#[cfg(windows)]
enum ResidencyFlight {
    Replacement(Box<crate::texture::ahead::InitialSparse>),
    Restore(Box<crate::texture::ahead::InPlaceRestore>),
    SoleRestore(std::sync::Arc<crate::texture::ahead::BackgroundRestore>),
}

#[cfg(windows)]
impl ResidencyFlight {
    fn status(&self) -> crate::texture::ahead::InitialStatus {
        match self {
            Self::Replacement(flight) => flight.status(),
            Self::Restore(flight) => flight.status(),
            Self::SoleRestore(flight) => flight.status(),
        }
    }
    fn expired(&self) -> bool {
        match self {
            Self::Replacement(flight) => flight.expired(),
            Self::Restore(flight) => flight.expired(),
            Self::SoleRestore(flight) => flight.expired(),
        }
    }
    fn replacement(&self) -> bool { matches!(self, Self::Replacement(_)) }
}

#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SparseGenerations {
    current: u64,
    ordinary: u64,
}

#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SparseDemand {
    generations: SparseGenerations,
    requested: u32,
    required: bool,
    single_native: bool,
}

#[cfg(windows)]
impl SparseDemand {
    fn merge(&mut self, other: Self) -> bool {
        if self.generations != other.generations || self.single_native != other.single_native
            || other.requested == 0 {
            return false;
        }
        // A speculative mask must never become mandatory merely because
        // a draw arrives while the same worker claim is queued.
        if other.required && !self.required {
            self.requested = other.requested;
        } else if other.required == self.required {
            self.requested |= other.requested;
        }
        self.required |= other.required;
        true
    }
}

/// Per-mip recency, allocated only after a qualified paired SRV demand.
/// A continuing coarse-mip request must not extend the lifetime of an
/// old high-detail request. Allocation refusal disables prediction only.
#[cfg(windows)]
struct SparseHistory {
    generations: SparseGenerations,
    observed: u32,
    seen: Vec<u64>,
}

#[cfg(windows)]
impl SparseHistory {
    fn observe(slot: &mut Option<Self>, demand: SparseDemand, now: u64) {
        if !demand.required || demand.single_native || demand.requested == 0 || demand.requested >> 16 != 0 {
            return;
        }
        if slot.is_none() {
            let mut seen = Vec::new();
            if seen.try_reserve_exact(16).is_err() { return; }
            seen.resize(16, 0);
            *slot = Some(Self { generations: demand.generations, observed: 0, seen });
        }
        let history = slot.as_mut().expect("allocated history");
        if history.generations != demand.generations {
            history.generations = demand.generations;
            history.observed = 0;
        }
        for mip in 0..16 {
            if demand.requested & (1 << mip) != 0 {
                history.seen[mip] = now;
            }
        }
        history.observed |= demand.requested;
    }
}

/// A queue/flight owns the exact guest wrapper, not a borrowed address.
/// Drop clears the claim before releasing that reference, outside all
/// resource registry/native generation locks.
#[cfg(windows)]
struct SparseWork {
    identity: TextureIdentityPin,
    generations: SparseGenerations,
    claimed: bool,
    predictive: bool,
}

#[cfg(windows)]
impl SparseWork {
    fn demand(&self) -> Option<SparseDemand> {
        resource(self.identity.resource()).host.sparse_demand.lock()
            .unwrap_or_else(|e| e.into_inner()).as_ref()
            .filter(|demand| demand.generations == self.generations)
            .copied()
    }

    fn release_claim(&mut self) -> Option<SparseDemand> {
        if !self.claimed { return None; }
        self.claimed = false;
        let mut claim = resource(self.identity.resource()).host.sparse_demand.lock()
            .unwrap_or_else(|e| e.into_inner());
        if claim.as_ref().is_some_and(|demand| demand.generations == self.generations) {
            claim.take()
        } else {
            None
        }
    }
}

#[cfg(windows)]
impl Drop for SparseWork {
    fn drop(&mut self) {
        let _ = self.release_claim();
        if self.predictive {
            PREDICTIVE_SPARSE_WORK.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        }
    }
}

#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextureAccess {
    Ordinary,
    /// A worker may prepare an ordinary generation, but never publishes a
    /// sparse one. Used by the ordinary ahead path.
    Speculative,
    /// Starts or polls sparse residency only after a ready ordinary
    /// generation is available to serve as its fallback.
    SparsePrefetch,
    /// Only a caller with an independently established finite,
    /// immutable SRV contract may ask for this access.
    SparseRead,
}

#[cfg(windows)]
impl TextureAccess {
    fn may_publish_sparse(self) -> bool { matches!(self, Self::SparsePrefetch | Self::SparseRead) }
    fn ordinary(self) -> bool { matches!(self, Self::Ordinary | Self::Speculative) }
}

#[cfg(windows)]
fn candidate_matches_access(replaces: Option<u64>, current: Option<u64>,
    sparse: bool, access: TextureAccess) -> bool {
    replaces == current && (if sparse { access.may_publish_sparse() } else { access.ordinary() })
}

#[cfg(windows)]
fn ordinary_generation<T>(made: Option<T>, fallback: Option<T>, is_sparse: impl Fn(&T) -> bool) -> Option<T> {
    match made {
        Some(made) if is_sparse(&made) => fallback,
        Some(made) => Some(made),
        None => fallback,
    }
}

#[cfg(windows)]
fn sparse_generation<T>(made: Option<T>, requested: u32, is_sparse: impl Fn(&T) -> bool,
    recoverable: impl Fn(&T) -> u32) -> Option<T> {
    made.filter(|made| is_sparse(made) && requested != 0 && requested & !recoverable(made) == 0)
}

#[cfg(windows)]
fn sparse_publication_allowed(ordinary_ready: bool, sparse_complete: bool, source_current: bool) -> bool {
    ordinary_ready && sparse_complete && source_current
}

#[cfg(windows)]
#[test]
fn cpu_residency74_candidate_cannot_replace_another_generation_or_escape_to_generic_consumers() {
    use TextureAccess::*;
    assert!(candidate_matches_access(Some(11), Some(11), true, SparseRead));
    assert!(candidate_matches_access(Some(11), Some(11), true, SparsePrefetch));
    assert!(candidate_matches_access(Some(11), Some(11), false, Ordinary));
    assert!(!candidate_matches_access(Some(11), Some(11), false, SparseRead));
    assert!(!candidate_matches_access(Some(11), Some(12), true, SparseRead));
    assert!(!candidate_matches_access(None, Some(11), false, Ordinary));
    assert!(!candidate_matches_access(Some(11), Some(11), true, Ordinary));
    assert!(!candidate_matches_access(None, None, true, Speculative));
    assert!(!candidate_matches_access(Some(11), None, false, SparseRead));
}

#[cfg(windows)]
#[test]
fn cpu_residency75_ordinary_generation_survives_a_pinned_sparse_generation() {
    use std::sync::Arc;
    #[derive(Debug)]
    struct Copy { sparse: bool, recoverable: u32 }

    let sparse = Arc::new(Copy { sparse: true, recoverable: 0b111 });
    let ordinary = Arc::new(Copy { sparse: false, recoverable: 0 });
    let list_pin = sparse.clone();
    let selected = ordinary_generation(Some(sparse.clone()), Some(ordinary.clone()), |copy| copy.sparse);

    assert!(selected.is_some_and(|copy| Arc::ptr_eq(&copy, &ordinary)));
    assert_eq!(Arc::strong_count(&sparse), 2);
    assert!(list_pin.sparse);
}

#[cfg(windows)]
#[test]
fn cpu_residency76_incomplete_sparse_range_uses_ordinary_generation() {
    use std::sync::Arc;
    #[derive(Debug)]
    struct Copy { sparse: bool, recoverable: u32 }

    let sparse = Arc::new(Copy { sparse: true, recoverable: 0b001 });
    let ordinary = Arc::new(Copy { sparse: false, recoverable: 0 });
    let list_pin = sparse.clone();
    assert!(sparse_generation(Some(sparse.clone()), 0b010, |copy| copy.sparse,
        |copy| copy.recoverable).is_none());
    let selected = ordinary_generation(Some(sparse.clone()), Some(ordinary.clone()), |copy| copy.sparse);

    assert!(selected.is_some_and(|copy| Arc::ptr_eq(&copy, &ordinary)));
    assert_eq!(Arc::strong_count(&sparse), 2);
    assert!(list_pin.sparse);
}

#[cfg(windows)]
#[test]
fn cpu_residency77_first_sparse_publication_requires_a_ready_ordinary_fallback() {
    assert!(!sparse_publication_allowed(false, true, true));
    assert!(!sparse_publication_allowed(true, false, true));
    assert!(!sparse_publication_allowed(true, true, false));
    assert!(sparse_publication_allowed(true, true, true));
}

/// Whether a texture the title places in memory is read, kept and uploaded
/// from the first level its views show on (`VICTORY_HELD_LEVELS=0`: whole,
/// as before). Such a title describes every level of a texture and views it
/// from the first one it holds; the memory of the larger ones is the next
/// texture's, or nothing. Of two recorded world frames the levels some slot
/// shows are 1.2 and 1.6 GB of the 6.3 and 6.7 GB of such host copies, and
/// most of what was found "changed" and uploaded again was other textures'
/// bytes.
#[cfg(windows)]
pub(crate) fn held_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HELD_LEVELS").is_none_or(|v| v != "0"))
        && !crate::tiles::ordinary_full_fallback()
}

/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After victory-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &victory_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first.min(layout.first_tail_mip).min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size { first } else { 0 }
}

/// The level a host copy begins at for views that start at `first`: one the
/// host can have as a texture's level 0 ([`read_from`]; block-compressed
/// formats in whole blocks).
#[cfg(windows)]
fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    if first == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 1
        || desc.sample_count > 1
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = read_from(layout, first).min(u32::from(desc.mip_levels) - 1);
    let whole = |side: u64| side != 0 && side.is_multiple_of(block);
    while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
        base -= 1;
    }
    base
}

/// The bytes of title memory a placed texture with the resource description
/// `desc` is read from for a view that starts at level `first`; `None` as
/// [`placed_bytes`]. Remembered: asked for every slot that is looked at.
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    if first == 0 || !held_only() {
        return placed_bytes(desc);
    }
    type Known = std::collections::HashMap<([u32; 14], u32), Option<u64>>;
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::default();
    }
    KNOWN.with(|known| {
        *known.borrow_mut().entry((*desc, first)).or_insert_with(|| {
            let whole = placed_bytes(desc)?;
            // SAFETY: 56 bytes in the description's layout.
            let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                return Some(whole);
            };
            let layout = &t.planes[0].layout;
            Some(layout.bytes_from(read_from(layout, first)).min(whole))
        })
    })
}

/// Host copies replaced by ones with more levels, for as long as a thread
/// that asked for one may still be about to record its use
/// ([`host_resource`]): when, and the copy.
#[cfg(windows)]
static REPLACED: std::sync::Mutex<Vec<(u64, Made)>> = std::sync::Mutex::new(Vec::new());

/// Since the start: host copies made with a first level other than the
/// title's, and their bytes; host copies replaced by one with more levels;
/// bytes of title memory such copies' textures take whole.
#[cfg(windows)]
pub(crate) static HELD: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A view of the placed texture `this` that starts at level `first` is made
/// or brought up to date: a host copy without that level is replaced by one
/// with it (made and filled at the next use; the slots that show the old
/// one go on showing it until that is done).
#[cfg(windows)]
pub(crate) fn want_level(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !held_only() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !r.host.placed.load(Relaxed) {
        return;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let mut ordinary = r.host.ordinary.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if let Some(fallback) = ordinary.take() {
            *made = Some(fallback);
        }
    }
    let Some((host, _)) = made.as_ref() else {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    };
    if host.base == 0 || host.base <= base_level(&r.desc, first) {
        return;
    }
    r.host.wanted.store(first, Relaxed);
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(this);
    r.host.grown.store(true, Relaxed);
    HELD[2].fetch_add(1, Relaxed);
    if let Some(old) = made.take() {
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    }
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Membership-only texture classification for descriptor paths. The table
/// removes an identity before its Resource is freed, so this never
/// dereferences an untrusted guest pointer.
#[cfg(windows)]
pub(crate) fn is_live_texture(this: This) -> bool {
    !this.is_null() && textures().contains(&(this as usize))
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[cfg(windows)]
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, AliasTarget>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

#[cfg(windows)]
struct AliasTarget {
    owner: usize,
    desc: ResourceDesc,
    end: u64,
    address_backed: bool,
}

/// The exact native texture acquired from a registered allocation.
/// A copy need not dereference the original title resource again.
#[cfg(windows)]
pub(crate) struct AliasSource {
    pub(crate) owner: usize,
    pub(crate) native: std::sync::Arc<HostTexture>,
    _pin: AliasPin,
}

#[cfg(windows)]
fn register_alias_target(this: This, r: &Resource) {
    let start = r.data() as u64;
    let Some(end) = footprint(&r.desc).and_then(|f| start.checked_add(f.size)).filter(|&end| end > start) else { return; };
    TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner()).insert(start, AliasTarget {
        owner: this as usize, desc: r.desc, end,
        address_backed: matches!(r.backing, Backing::Address(_)),
    });
}

#[cfg(windows)]
pub(crate) struct AliasPin(This);

#[cfg(windows)]
impl Drop for AliasPin {
    fn drop(&mut self) {
        resource_release(self.0);
    }
}

/// HLE mappings can change underneath an address-backed resource.
#[cfg(windows)]
pub(crate) fn forget_address_aliases(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let start = at as u64;
    let Some(end) = start.checked_add(len as u64) else {
        crate::texture::invalidate_all_host_written();
        forget_all_address_aliases();
        return;
    };
    crate::texture::invalidate_host_written_range(at, len);
    // Range invalidation above already retires matching host-written
    // records. Never dereference a removed registry owner's raw pointer
    // after releasing the registry lock: its final Release may have run.
    TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner())
        .retain(|&base, entry| !(entry.address_backed && base < end && start < entry.end));
}

/// Clears address-backed alias entries when a freed allocation has no
/// discoverable extent. The caller also invalidates all host-written records.
#[cfg(windows)]
pub(crate) fn forget_all_address_aliases() {
    TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner())
        .retain(|_, entry| !entry.address_backed);
}

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
#[cfg(windows)]
pub(crate) fn alias_of(this: This) -> Option<AliasSource> {
    let pin = pin_alias(this)?;
    // Never create a host resource or release a pin under the registry
    // lock. Preserve lazy target creation, and hold the native copy itself
    // through the recording, independently of the guest wrapper.
    let native = host_copy(pin.0)?;
    let owner = pin.0 as usize;
    let start = resource(this).data() as u64;
    let still_registered = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner())
        .get(&start).is_some_and(|entry| entry.owner == owner);
    still_registered.then_some(AliasSource { owner, native, _pin: pin })
}

#[cfg(windows)]
fn pin_alias(this: This) -> Option<AliasPin> {
    alias_target(this, |target| {
        let ptr = target.owner as This;
        // SAFETY: Resource::drop removes this entry before freeing the box.
        // The table lock protects storage, and a zero refcount cannot revive.
        unsafe { object::try_add_live_ref(ptr) }.then_some(AliasPin(ptr))
    })
}

#[cfg(windows)]
pub(crate) fn has_alias_target(this: This) -> bool {
    alias_target(this, |_| Some(())).is_some()
}

/// Unlike has_alias_target, this does not depend on the alias-copy option,
/// matching formats, placement flags, or the compatibility table's latest
/// owner. The caller retains a live guest identity.
#[cfg(windows)]
pub(crate) fn private_span_receipt(this: This) -> Option<alias_ownership::SpanReceipt> {
    if this.is_null() { return None; }
    resource(this).alias_span.as_ref()?.clear_receipt(None)
}

#[cfg(windows)]
pub(crate) fn private_span_current(this: This, receipt: alias_ownership::SpanReceipt) -> bool {
    !this.is_null() && resource(this).alias_span.as_ref().is_some_and(|span| span.current(receipt))
}

#[cfg(windows)]
fn exact_alias_span_len(desc: &ResourceDesc) -> Option<u64> {
    if desc.dimension == BUFFER { return (desc.width != 0).then_some(desc.width); }
    // Do not turn the approximate unsupported-format allocation fallback
    // into proof that an adjacent texture is disjoint.
    let layout = texture_layout(desc)?;
    let alignment = desc.alignment.max(layout.alignment);
    if !alignment.is_power_of_two() { return None; }
    layout.size.checked_next_multiple_of(alignment).filter(|&n| n != 0)
}

#[cfg(windows)]
fn alias_target<T>(this: This, take: impl FnOnce(&AliasTarget) -> Option<T>) -> Option<T> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    // The index owns the description, not a borrowed title object.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let target = targets.get(&(r.data() as u64))?;
    let other = target.owner;
    let o = &target.desc;
    const DEPTH: u32 = 0x2;
    let same = one(o)
        && o.dimension == r.desc.dimension
        && o.width == r.desc.width
        && o.height == r.desc.height
        && o.mip_levels == r.desc.mip_levels
        && o.depth_or_array_size == r.desc.depth_or_array_size
        && o.flags & DEPTH == 0
        && target_format(o.format) == o.format
        && element(o.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format));
    if !same && r.desc.sample_count <= 1 {
        // What shaders wrote there is on the card in the other texture; this
        // one is filled from title memory, which they never reached. Each
        // kind of pair is said once.
        static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 6]>> =
            std::sync::Mutex::new(std::collections::BTreeSet::new());
        let pair = [
            r.desc.width as u32,
            r.desc.height,
            r.desc.format,
            o.width as u32,
            o.height,
            o.format,
        ];
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() < 64 && said.insert(pair) {
            tracing::warn!(
                view = ?this,
                texture = ?other,
                "a placed texture lies where a texture the host writes does, and is not like it (width, height, format of each): {pair:?}, levels {} and {}, layers {} and {}",
                r.desc.mip_levels, o.mip_levels, r.desc.depth_or_array_size, o.depth_or_array_size
            );
        }
    }
    same.then(|| take(target)).flatten()
}

/// Says (once per kind of pair, at most 64 lines) that the texture the
/// title placed at `address` ([`texture_at`]), `this`, lies inside the
/// memory of a texture the host renders to or writes without starting
/// where that texture starts. [`alias_of`] finds only a view at the very
/// start; one placed further in (a level, a layer, a corner of an atlas) is
/// filled from title memory, which the host's writes never reach: what
/// lay there before (another texture's bytes) or zeros. Diagnostics for
/// textures that read as noise or black where the title rendered them.
#[cfg(windows)]
fn placed_inside_target(address: u64, this: This) {
    let hit = {
        let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
        targets.range(..address).next_back().map(|(&start, target)| (start, target.owner, target.desc))
    };
    let Some((start, other, o)) = hit else {
        return;
    };
    let r = resource(this);
    let Some(size) = footprint(&o).map(|f| f.size) else {
        return;
    };
    if address >= start.saturating_add(size) {
        return;
    }
    static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 8]>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    let pair = [
        r.desc.width as u32,
        r.desc.height,
        r.desc.format,
        u32::from(r.desc.mip_levels),
        o.width as u32,
        o.height,
        o.format,
        u32::from(o.mip_levels),
    ];
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() < 64 && said.insert(pair) {
        tracing::warn!(
            view = ?this,
            texture = ?other,
            offset = format_args!("{:#x}", address - start),
            target_bytes = size,
            target_flags = format_args!("{:#x}", o.flags),
            "a placed texture lies inside the memory of a texture the host writes, not at its start: it is filled from title memory, which the host's writes never reach (width, height, format, levels of each): {pair:?}"
        );
    }
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    let r = resource(this);
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let ordinary = r.host.ordinary.lock().unwrap_or_else(|e| e.into_inner());
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && made.is_none()
        && ordinary.is_none()
}

/// Only a replacement after abandonment or refused recovery is eligible
/// for retry under the allocation cooldown; ordinary permanent refusals
/// retain their existing behavior.
fn retry_recovery_allocation(recovering: bool, cooldown: bool) -> bool {
    recovering && cooldown
}

#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextureAllocationFailure {
    Memory,
    ResidencyProbeMemory,
    Unavailable,
    Unsupported,
    DeviceLost,
}

#[cfg(windows)]
impl TextureAllocationFailure {
    fn from_error(error: &windows::core::Error) -> Self {
        use windows::Win32::Graphics::Dxgi::*;
        match error.code() {
            windows::Win32::Foundation::E_OUTOFMEMORY => Self::Memory,
            DXGI_ERROR_DEVICE_REMOVED | DXGI_ERROR_DEVICE_RESET | DXGI_ERROR_DEVICE_HUNG => Self::DeviceLost,
            _ => Self::Unsupported,
        }
    }

    fn retry_at(self, now: u64, retry_memory: bool) -> Option<u64> {
        match self {
            Self::Memory | Self::ResidencyProbeMemory if retry_memory => Some(now.saturating_add(500)),
            Self::Unavailable => Some(now.saturating_add(500)),
            _ => None,
        }
    }

    fn from_probe_error(error: &windows::core::Error) -> Self {
        if error.code() == crate::host::RESIDENCY_PROBE_PENDING {
            return Self::Unavailable;
        }
        match Self::from_error(error) {
            Self::Memory => Self::ResidencyProbeMemory,
            failure => failure,
        }
    }
}

#[cfg(windows)]
type TextureAllocation = Result<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, bool, bool),
    TextureAllocationFailure>;

#[cfg(test)]
#[test]
fn cpu_virtual_fallback_allocation_failure_is_local_and_retryable() {
    use TextureAllocationFailure::*;
    let oom = windows::core::Error::from_hresult(windows::Win32::Foundation::E_OUTOFMEMORY);
    let unsupported = windows::core::Error::from_hresult(windows::Win32::Foundation::E_INVALIDARG);
    assert_eq!(TextureAllocationFailure::from_error(&oom), Memory);
    assert_eq!(TextureAllocationFailure::from_probe_error(&oom), ResidencyProbeMemory);
    let pending = windows::core::Error::from_hresult(crate::host::RESIDENCY_PROBE_PENDING);
    assert_eq!(TextureAllocationFailure::from_probe_error(&pending), Unavailable);
    assert_eq!(TextureAllocationFailure::from_error(&unsupported), Unsupported);
    let lost = windows::core::Error::from_hresult(windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED);
    assert_eq!(TextureAllocationFailure::from_error(&lost), DeviceLost);
    assert_eq!(Memory.retry_at(100, true), Some(600));
    assert_eq!(Memory.retry_at(100, false), None);
    assert_eq!(ResidencyProbeMemory.retry_at(100, true), Some(600));
    assert_eq!(Unsupported.retry_at(100, true), None);
    assert_eq!(DeviceLost.retry_at(100, true), None);
    assert_eq!(Unavailable.retry_at(100, true), Some(600));
    assert_eq!(Memory.retry_at(u64::MAX - 1, true), Some(u64::MAX));
}

#[cfg(test)]
#[test]
fn cpu_review55_replacement_pressure_is_not_permanent_refusal() {
    assert!(retry_recovery_allocation(true, true));
    assert!(!retry_recovery_allocation(true, false));
    assert!(!retry_recovery_allocation(false, true));
    assert!(!retry_recovery_allocation(false, false));
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
fn hosted_candidate(this: This, make: bool) -> Option<Made> {
    hosted_candidate_mode(this, make, TextureAccess::Ordinary)
}

#[cfg(windows)]
fn ordinary_fallback_ready(copy: &HostTexture) -> bool {
    copy.tiled.is_none()
        && copy.base == 0
        && copy.ahead_committed
        && !copy.pooled
        && !copy.host_written.load(std::sync::atomic::Ordering::Acquire)
        && matches!(copy.ahead.load(std::sync::atomic::Ordering::Acquire),
            crate::texture::ahead::DONE | crate::texture::ahead::RECOVERED)
}

#[cfg(windows)]
fn sparse_prefetch_eligible(this: This, r: &Resource, clear: *const c_void) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const TEXTURE_2D: u32 = 3;
    if !crate::tiles::sparse_policy_enabled()
        || !crate::tiles::wanted()
        || !r.host.placed.load(Relaxed)
        || !clear.is_null()
        || has_alias_target(this)
        || private_span_receipt(this).is_none()
        || r.desc.flags & 7 != 0
        || !fills(&r.desc)
        || r.desc.dimension != TEXTURE_2D
        || !(1..=64).contains(&r.desc.depth_or_array_size)
        || !(2..=16).contains(&r.desc.mip_levels)
        || r.desc.sample_count > 1
        || !texture_layout(&r.desc).is_some_and(|layout| layout.planes.len() == 1
            && layout.planes[0].layout.addressable() && !layout.planes[0].layout.desc.swizzle.xor())
    {
        return false;
    }
    let bytes = footprint(&r.desc).map_or(0, |footprint| footprint.size);
    let start = r.data() as u64;
    bytes >= crate::tiles::floor()
        && usize::try_from(bytes).ok().is_some_and(|len| crate::watch::private_source_committed(start as usize, len))
        && crate::descriptor::host::next_start(start, start.saturating_add(bytes)).is_none()
        && crate::descriptor::host::first_viewed(start).is_none_or(|first| first == 0)
}

#[cfg(windows)]
fn make_ordinary_fallback(r: &Resource, single_native: bool) -> Option<Made> {
    make_ordinary_fallback_attempt(r, single_native, None).ok()
}

#[cfg(windows)]
fn single_native_fallback_permitted(copy: &HostTexture) -> bool {
    copy.tiled.as_ref().is_some_and(|tiled| tiled.permits_ordinary_recovery())
}

/// Finish a one-way ordinary recovery only after its exact initialization
/// has landed and the old private native identity is no longer borrowed.
/// Caller holds both generation locks; extra local clones are explicit.
#[cfg(windows)]
fn recovered_ordinary_pair(this: This, old: &Made, new: &Made, extra: usize, finished: u64) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    let (sparse, twin) = old;
    let (ordinary, ordinary_twin) = new;
    SINGLE_NATIVE_ADMISSION && twin.is_none() && ordinary_twin.is_none()
        && sparse.single_native_private && sparse.single_native_fallback_requested.load(Acquire)
        && sparse.serial != ordinary.serial && !sparse.raw_exposed.load(Acquire)
        && !sparse.host_written.load(Acquire) && !has_alias_target(this)
        && single_native_fallback_permitted(sparse)
        && ordinary_fallback_ready(ordinary) && ordinary.snapshot_after.load(Acquire) <= finished
        && crate::texture::ahead::external_recovery_ready(ordinary)
        && std::sync::Arc::strong_count(sparse) == 1 + extra
        && crate::host::references(&sparse.texture) == 1
        && sparse.tiled.as_ref().is_some_and(|tiled| std::sync::Arc::strong_count(tiled) == 2)
}

#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OrdinaryFallbackFailure {
    Refused,
    Memory { retry_at: u64 },
}

/// Only the exact failed allocation's owner may retry inside its local
/// cooldown, after releasing additional idle physical heap owners.
#[cfg(windows)]
fn ordinary_fallback_attempt_allowed(now: u64, deadline: u64, retry: Option<u64>) -> bool {
    match retry {
        None => now >= deadline,
        Some(exact) => exact != 0 && exact == deadline,
    }
}

#[cfg(windows)]
fn make_ordinary_fallback_attempt(r: &Resource, single_native: bool,
    retry: Option<u64>) -> Result<Made, OrdinaryFallbackFailure> {
    use OrdinaryFallbackFailure::*;
    use std::sync::atomic::Ordering::Relaxed;
    if r.host.refused.load(Relaxed) {
        return Err(Refused);
    }
    if !ordinary_fallback_attempt_allowed(crate::host::coarse_ms(), r.host.retry_at.load(Relaxed), retry) {
        crate::residency::note_staging_deferred();
        return Err(Refused);
    }
    let clear = r.host.clear.as_ref().map_or(std::ptr::null(), |clear| std::ptr::from_ref(clear).cast::<c_void>());
    let backing = if single_native { TextureBacking::RequiredFallback }
        else { TextureBacking::Ordinary { independent: true } };
    let (texture, committed, pooled) = match host_texture(&r.desc, r.host.state, clear, backing) {
        Ok(texture) => texture,
        Err(failure) => {
            if let Some(retry_at) = failure.retry_at(crate::host::coarse_ms(), true) {
                r.host.retry_at.store(retry_at, Relaxed);
                crate::residency::note_staging_deferred();
                if failure == TextureAllocationFailure::Memory {
                    return Err(Memory { retry_at });
                }
            } else if single_native {
                // The old private owner is still intact. This previously
                // supported shape must remain retryable on a late miss.
                r.host.retry_at.store(crate::host::coarse_ms().saturating_add(1000), Relaxed);
                crate::residency::note_staging_deferred();
            } else {
                r.host.refused.store(true, Relaxed);
            }
            return Err(Refused);
        }
    };
    if !committed || pooled {
        return Err(Refused);
    }
    let state = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
    let mut copy = HostTexture::new(texture, state, false, r.alias_span.clone());
    copy.base = 0;
    copy.ahead_committed = true;
    copy.pooled = false;
    if single_native {
        // Static descriptors must not see uninitialized replacement
        // contents; required consumers follow the ordinary recovery path.
        copy.ahead.store(crate::texture::ahead::RECOVERY_NEEDED, Relaxed);
        copy.single_native_recovery = true;
    }
    copy.filled = fills(&r.desc);
    if copy.filled {
        KINDS[0].fetch_add(1, Relaxed);
        KINDS[1].fetch_add(copy.bytes, Relaxed);
    }
    if r.host.gone.load(Relaxed) {
        KINDS[4].fetch_add(1, Relaxed);
        KINDS[5].fetch_add(copy.bytes, Relaxed);
    }
    KINDS[6].fetch_add(1, Relaxed);
    r.host.retry_at.store(0, Relaxed);
    r.host.used.store(crate::host::moment(), Relaxed);
    Ok((std::sync::Arc::new(copy), None))
}

#[cfg(windows)]
#[test]
fn cpu_b96_exact_ordinary_retry_does_not_override_another_deadline() {
    assert!(ordinary_fallback_attempt_allowed(0, 0, None));
    assert!(!ordinary_fallback_attempt_allowed(10, 500, None));
    assert!(ordinary_fallback_attempt_allowed(10, 500, Some(500)));
    assert!(!ordinary_fallback_attempt_allowed(10, 501, Some(500)));
    assert!(!ordinary_fallback_attempt_allowed(10, 0, Some(500)));
    assert!(!ordinary_fallback_attempt_allowed(10, 0, Some(0)));
}

// No environment option can open the incomplete sparse-only recording
// contract. A future qualified consumer must establish how a closed list
// handles a changed source without an already-recorded ordinary pair.
#[cfg(windows)]
const SINGLE_NATIVE_ADMISSION: bool = false;

#[cfg(windows)]
fn start_sparse_candidate(this: This, r: &Resource, ordinary: Option<&Made>,
    replaces: Option<u64>, requested: u32, single_native: bool) -> Option<PendingResidency> {
    if ordinary.is_some_and(|ordinary| ordinary.1.is_some() || !ordinary_fallback_ready(&ordinary.0))
        || (ordinary.is_none() && (!single_native || replaces.is_some())) {
        return None;
    }
    let clear = r.host.clear.as_ref().map_or(std::ptr::null(), |clear| std::ptr::from_ref(clear).cast::<c_void>());
    if !sparse_prefetch_eligible(this, r, clear) {
        return None;
    }
    if !crate::tiles::private_candidate_room() {
        crate::residency::note_staging_deferred();
        return None;
    }
    let (texture, _, _) = host_texture(&r.desc, 0, clear, TextureBacking::Reserved).ok()?;
    let host = crate::host::host_made()?;
    let tiled = crate::tiles::Tiled::make(&host.device, &texture, u32::from(r.desc.mip_levels))?;
    let (coverage, mapped_bytes) = tiled.private_coverage(requested)?;
    if single_native {
        if !SINGLE_NATIVE_ADMISSION || !single_native_coverage(requested, coverage, tiled.every_level())
            || mapped_bytes == 0 {
            return None;
        }
    } else if !sparse_partial_benefit(coverage, tiled.every_level(), mapped_bytes, ordinary?.0.bytes) {
        return None;
    }
    if !crate::tiles::private_candidate_room() { return None; }
    let flight = crate::texture::ahead::InitialSparse::start_masked(this,
        HostTexture::new_tiled(texture, 0, tiled, r.alias_span.clone()), requested)?;
    Some(PendingResidency { replaces, sparse: true,
        ordinary_serial: ordinary.map_or(0, |ordinary| ordinary.0.serial), requested, single_native,
        flight: ResidencyFlight::Replacement(Box::new(flight)) })
}

#[cfg(windows)]
fn sparse_candidate_matches(current: u64, ordinary: u64, candidate: &PendingResidency) -> bool {
    sparse_candidate_generations(current, ordinary, candidate.replaces, candidate.ordinary_serial, candidate.sparse)
}

#[cfg(windows)]
fn sparse_candidate_generations(current: u64, ordinary: u64, replaces: Option<u64>,
    expected_ordinary: u64, sparse: bool) -> bool {
    current != 0 && ordinary != 0
        && candidate_matches_access(replaces, Some(current), sparse, TextureAccess::SparseRead)
        && ordinary == expected_ordinary
}

#[cfg(windows)]
fn sparse_replacement_unowned(sparse: bool, arc_owners: usize, native_owners: u32) -> bool {
    !sparse || (arc_owners == 2 && native_owners == 1)
}

#[cfg(windows)]
fn sparse_replacement_demand(requested: u32, retained: u32, pressure: bool) -> u32 {
    requested | if pressure { 0 } else { retained }
}

#[cfg(windows)]
#[test]
fn cpu_b81_sparse_candidate_requires_both_generations_and_quiescence() {
    assert!(sparse_candidate_generations(9, 9, Some(9), 9, true));
    assert!(sparse_candidate_generations(11, 9, Some(11), 9, true));
    assert!(!sparse_candidate_generations(12, 9, Some(11), 9, true));
    assert!(!sparse_candidate_generations(11, 10, Some(11), 9, true));
    assert!(!sparse_candidate_generations(11, 9, None, 9, true));
    assert!(!sparse_candidate_generations(11, 9, Some(11), 9, false));
    assert!(sparse_replacement_unowned(false, 5, 3));
    assert!(sparse_replacement_unowned(true, 2, 1));
    assert!(!sparse_replacement_unowned(true, 3, 1));
    assert!(!sparse_replacement_unowned(true, 2, 2));
    assert_eq!(sparse_replacement_demand(0b0010, 0b1100, false), 0b1110);
    assert_eq!(sparse_replacement_demand(0b0010, 0b1100, true), 0b0010);
}

/// Only a bounded worker may construct/poll/finish a private generation.
/// The recording thread only offers a demand and never waits for space.
#[cfg(windows)]
fn prepare_sparse_range(this: This, requested: u32, required: bool) -> bool {
    if !crate::tiles::sparse_policy_enabled() || (required && requested == 0) {
        return false;
    }
    let Some(identity) = try_pin_sparse_work(this) else { return false; };
    let r = resource(this);
    let levels = u32::from(r.desc.mip_levels);
    if !(2..=16).contains(&levels) || requested >> levels != 0 { return false; }
    let Some((current, fallback)) = sparse_work_generations(r) else { return false; };
    let generations = SparseGenerations { current: current.0.serial, ordinary: fallback.0.serial };
    let now = crate::host::coarse_ms();
    let demand = if required {
        let demand = SparseDemand { generations, requested, required: true, single_native: false };
        if let Ok(mut observed) = r.host.qualified_sparse.try_lock() {
            SparseHistory::observe(&mut observed, demand, now);
        }
        demand
    } else {
        if !crate::host::long_ago(r.host.used.load(std::sync::atomic::Ordering::Relaxed), 500, 2) {
            return false;
        }
        let observed = r.host.qualified_sparse.try_lock().ok();
        let Some(demand) = observed.and_then(|observed| qualified_prediction(observed.as_ref(), generations, now)) else {
            return false;
        };
        // Prediction is a residency optimization, not speculative
        // source refresh for already covered mips. Required consumers
        // still validate exact content, including changed source.
        if current.0.tiled.as_ref().is_some_and(|tiled| demand.requested & !tiled.completed_sampleable_mask() == 0) {
            return false;
        }
        demand
    };
    if demand.requested == (1u32 << levels) - 1 { return false; }
    if !required && current.0.tiled.is_none() && !ordinary_duplicate_allowed(&current, &fallback) {
        return false;
    }
    drop(current);
    drop(fallback);
    offer_sparse_work(identity, demand, sparse_worker_sender)
}

/// Only the dedicated qualified consumer may request the single-native
/// path. A first owner is private until source and fence proof completes;
/// a concurrent ordinary first use wins without waiting on this worker.
#[cfg(windows)]
fn prepare_single_native(this: This, requested: u32) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    if !SINGLE_NATIVE_ADMISSION || !crate::tiles::sparse_policy_enabled() || requested == 0 {
        return false;
    }
    let Some(identity) = try_pin_sparse_work(this) else { return false; };
    let r = resource(this);
    let levels = u32::from(r.desc.mip_levels);
    if !(2..=16).contains(&levels) || requested >> levels != 0 { return false; }
    let Ok(made) = r.host.made.try_lock() else { return false; };
    let Ok(ordinary) = r.host.ordinary.try_lock() else { return false; };
    if ordinary.is_some() { return false; }
    let (serial, ordinary_serial) = match made.as_ref() {
        None if !r.host.native_published.load(Acquire) && !r.host.refused.load(Acquire)
            && !r.host.ahead_recover.load(Acquire) => (0, 0),
        Some((copy, None)) if single_native_owner_ready(copy)
            && !copy.single_native_fallback_requested.load(Acquire) => (copy.serial, 0),
        Some((copy, None)) if ordinary_fallback_ready(copy)
            && !copy.raw_exposed.load(Acquire) => (copy.serial, copy.serial),
        _ => return false,
    };
    let demand = SparseDemand {
        generations: SparseGenerations { current: serial, ordinary: ordinary_serial },
        requested, required: true, single_native: true,
    };
    drop(ordinary);
    drop(made);
    offer_sparse_work(identity, demand, sparse_worker_sender)
}

#[cfg(windows)]
fn first_private_available(r: &Resource, made: &Option<Made>, ordinary: &Option<Made>) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    SINGLE_NATIVE_ADMISSION && made.is_none() && ordinary.is_none()
        && !r.host.native_published.load(Acquire) && !r.host.refused.load(Acquire)
        && !r.host.ahead_recover.load(Acquire)
}

/// Completed coverage may include inseparable packed siblings, but
/// never stand in for a missing requested mip or unknown native group.
#[cfg(windows)]
fn single_native_coverage(requested: u32, completed: u32, all: u32) -> bool {
    requested != 0 && requested & !all == 0
        && completed & !all == 0 && completed & requested == requested
}

#[cfg(windows)]
#[test]
fn cpu_b89_single_native_coverage_accepts_only_complete_requested_groups() {
    let all = 0b1111;
    assert!(single_native_coverage(0b0010, 0b1010, all));
    assert!(single_native_coverage(0b0100, 0b1100, all));
    assert!(single_native_coverage(0b0110, 0b1110, all));
    assert!(!single_native_coverage(0b0110, 0b1010, all));
    assert!(!single_native_coverage(0, 0b1000, all));
    assert!(!single_native_coverage(0b10000, 0b11000, all));
    assert!(!single_native_coverage(0b0010, 0b11010, all));
    assert!(!SINGLE_NATIVE_ADMISSION);
}

#[cfg(windows)]
fn single_native_owner_ready(copy: &HostTexture) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    SINGLE_NATIVE_ADMISSION && copy.single_native_private
        && copy.sparse_fallback_serial.is_none()
        && copy.tiled.as_ref().is_some_and(|tiled| !tiled.restore_uncertain())
        && copy.sparse_source.is_some() && !copy.raw_exposed.load(Acquire)
        && copy.base == 0 && !copy.pooled && copy.flags() & 0xf == 0
        && !copy.host_written.load(Acquire)
        && copy.ahead.load(Acquire) == crate::texture::ahead::DONE
}

/// Exact sole owner check while the caller retains the guest identity.
/// No coverage check here: a legitimate restore/refresh permit temporarily
/// excludes sampling. Tile/queue exclusion is a separate requirement.
#[cfg(windows)]
pub(crate) fn single_native_refresh_owner(this: This, expected: &std::sync::Arc<HostTexture>) -> bool {
    if this.is_null() || !single_native_owner_ready(expected) || has_alias_target(this)
        || private_span_receipt(this).is_none() {
        return false;
    }
    let r = resource(this);
    let Ok(made) = r.host.made.try_lock() else { return false; };
    let Ok(ordinary) = r.host.ordinary.try_lock() else { return false; };
    ordinary.is_none() && made.as_ref().is_some_and(|(copy, twin)|
        twin.is_none() && std::sync::Arc::ptr_eq(copy, expected))
        && single_native_owner_ready(expected) && !has_alias_target(this)
        && private_span_receipt(this).is_some()
}

#[cfg(windows)]
fn qualified_prediction(observed: Option<&SparseHistory>, generations: SparseGenerations,
    now: u64) -> Option<SparseDemand> {
    let history = observed?;
    if history.generations != generations { return None; }
    let mut requested = 0;
    for (mip, &at) in history.seen.iter().enumerate() {
        if history.observed & (1 << mip) != 0 && now.checked_sub(at).is_some_and(|age| age <= 5000) {
            requested |= 1 << mip;
        }
    }
    (requested != 0).then_some(SparseDemand { generations, requested, required: false, single_native: false })
}

#[cfg(windows)]
fn prediction_adds_coverage(queued: u32, recent: u32, resident: u32, levels: u16) -> Option<u32> {
    if !(2..=16).contains(&levels) { return None; }
    let all = (1u32 << levels) - 1;
    let requested = queued & recent;
    (requested & !all == 0 && requested != all && requested & !resident != 0).then_some(requested)
}

#[cfg(windows)]
#[test]
fn cpu_b102_prediction_expires_individual_mips_and_never_promotes_speculation() {
    let generations = SparseGenerations { current: 11, ordinary: 9 };
    let required = |requested| SparseDemand { generations, requested, required: true, single_native: false };
    let mut history = None;
    SparseHistory::observe(&mut history, required(1), 100);
    SparseHistory::observe(&mut history, required(4), 4000);
    assert_eq!(qualified_prediction(history.as_ref(), generations, 5100).unwrap().requested, 5);
    assert_eq!(qualified_prediction(history.as_ref(), generations, 5101).unwrap().requested, 4);
    assert!(qualified_prediction(history.as_ref(), generations, 9001).is_none());
    let next = SparseGenerations { current: 12, ordinary: 9 };
    SparseHistory::observe(&mut history, SparseDemand { generations: next, ..required(2) }, 5102);
    assert!(qualified_prediction(history.as_ref(), generations, 5102).is_none());
    assert_eq!(qualified_prediction(history.as_ref(), next, 5102).unwrap().requested, 2);
    let mut claim = SparseDemand { required: false, ..required(1) };
    assert!(claim.merge(required(4)));
    assert_eq!(claim, required(4));
    assert!(claim.merge(SparseDemand { required: false, ..required(2) }));
    assert_eq!(claim, required(4));
    assert!(claim.merge(required(8)));
    assert_eq!(claim, required(12));
    assert_eq!(prediction_adds_coverage(5, 4, 0, 4), Some(4));
    assert_eq!(prediction_adds_coverage(5, 4, 4, 4), None);
    assert_eq!(prediction_adds_coverage(15, 15, 0, 4), None);
    assert_eq!(prediction_adds_coverage(16, 16, 0, 4), None);
    assert_eq!(prediction_adds_coverage(1, 1, 0, 32), None);
}

#[cfg(windows)]
static PREDICTIVE_SPARSE_WORK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(windows)]
fn offer_sparse_work<S: SparseOffer>(identity: TextureIdentityPin, demand: SparseDemand,
    sender: impl FnOnce() -> Option<S>) -> bool {
    let r = resource(identity.resource());
    if demand.requested == 0 { return false; }
    let Ok(mut claim) = r.host.sparse_demand.try_lock() else { return false; };
    if let Some(active) = claim.as_mut() {
        return active.merge(demand);
    }
    let Some(sender) = sender() else { return false; };
    // Reserve most queue/flight capacity for actual draws.
    let predictive = !demand.required;
    if predictive && PREDICTIVE_SPARSE_WORK.fetch_update(
        std::sync::atomic::Ordering::AcqRel, std::sync::atomic::Ordering::Acquire,
        |n| (n < 2).then_some(n + 1)).is_err() {
        return false;
    }
    *claim = Some(demand);
    let work = SparseWork { identity, generations: demand.generations, claimed: true, predictive };
    match sender.try_offer(work) {
        Ok(()) => true,
        Err(mut work) => {
            *claim = None;
            work.claimed = false;
            drop(claim);
            drop(work);
            false
        }
    }
}

#[cfg(windows)]
fn try_pin_sparse_work(this: This) -> Option<TextureIdentityPin> {
    let all = TEXTURES.try_lock().ok()?;
    if this.is_null() || !all.contains(&(this as usize)) || !unsafe { object::try_add_live_ref(this) } {
        return None;
    }
    drop(all);
    Some(TextureIdentityPin(this as usize))
}

#[cfg(windows)]
fn sparse_work_generations(r: &Resource) -> Option<(Made, Made)> {
    let made = r.host.made.try_lock().ok()?;
    let ordinary = r.host.ordinary.try_lock().ok()?;
    let current = made.as_ref()?.clone();
    let fallback = ordinary_generation(Some(current.clone()), ordinary.clone(),
        |generation| generation.0.tiled.is_some())?;
    (ordinary_fallback_ready(&fallback.0) && fallback.1.is_none()).then_some((current, fallback))
}

#[cfg(windows)]
fn sparse_work_matches(work: &SparseWork, current: &Made, fallback: &Made) -> bool {
    work.generations == (SparseGenerations { current: current.0.serial, ordinary: fallback.0.serial })
}

#[cfg(windows)]
fn sparse_replaceable(copy: &std::sync::Arc<HostTexture>) -> bool {
    copy.tiled.is_none() || sparse_replacement_unowned(true,
        std::sync::Arc::strong_count(copy), crate::host::references(&copy.texture))
}

#[cfg(windows)]
fn ordinary_duplicate_eligible(same_owner: bool, arc_owners: usize, native_owners: u32) -> bool {
    // When made is ordinary, it has two local snapshot clones; when
    // made is sparse, the fallback has just one local clone.
    arc_owners == (if same_owner { 3 } else { 2 }) && native_owners == 1
}

#[cfg(windows)]
fn ordinary_duplicate_allowed(current: &Made, fallback: &Made) -> bool {
    ordinary_duplicate_eligible(std::sync::Arc::ptr_eq(&current.0, &fallback.0),
        std::sync::Arc::strong_count(&fallback.0), crate::host::references(&fallback.0.texture))
}

#[cfg(windows)]
fn sparse_partial_benefit(coverage: u32, all: u32, mapped_bytes: u64, ordinary_bytes: u64) -> bool {
    // Actual expanded native tile bytes, not mip count or an arbitrary
    // percentage. A second allocation at least as large as the ordinary
    // texture cannot benefit a future single-resident implementation.
    coverage != 0 && coverage & !all == 0 && coverage != all
        && ordinary_bytes != u64::MAX && mapped_bytes != 0 && mapped_bytes < ordinary_bytes
}

#[cfg(windows)]
fn single_native_migration_eligible(enabled: bool, required: bool, exact_pair: bool,
    unowned: bool, raw_exposed: bool, ordinary_landed: bool, complete: bool) -> bool {
    enabled && required && exact_pair && unowned && !raw_exposed && ordinary_landed && complete
}

#[cfg(windows)]
fn single_native_old_ready(current: &Made, fallback: &Made) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    let (_, finished) = crate::host::submissions();
    let copy = &current.0;
    single_native_migration_eligible(SINGLE_NATIVE_ADMISSION, true,
        std::sync::Arc::ptr_eq(copy, &fallback.0) && current.1.is_none() && fallback.1.is_none(),
        ordinary_duplicate_allowed(current, fallback),
        copy.raw_exposed.load(Acquire),
        ordinary_fallback_ready(copy) && copy.snapshot_after.load(Acquire) <= finished,
        true)
}

/// Exact owner transfer. The caller proves identity, completed coverage,
/// source and exclusion under both generation locks before moving owners.
/// On refusal neither slot changes; the candidate remains caller-owned.
#[cfg(windows)]
fn commit_single_native<T>(made: &mut Option<T>, ordinary: &Option<T>,
    candidate: &mut Option<T>, eligible: bool) -> Option<T> {
    if !eligible || ordinary.is_some() || made.is_none() || candidate.is_none() {
        return None;
    }
    made.replace(candidate.take().expect("validated candidate"))
}

/// Allocate before modifying ownership. A failed late allocation does
/// not consume the current private owner or a retryable ordinary slot.
#[cfg(windows)]
fn install_missing_ordinary<T: Clone>(ordinary: &mut Option<T>,
    allocate: impl FnOnce() -> Option<T>) -> Option<T> {
    if let Some(owner) = ordinary.as_ref() { return Some(owner.clone()); }
    let candidate = allocate()?;
    *ordinary = Some(candidate.clone());
    Some(candidate)
}

/// The made and ordinary generation locks serialize both allocation and
/// publication. A refused allocation exposes no ordinary owner and must
/// not permanently disqualify the existing exact private owner. The
/// allocation's retry deadline remains independently enforced.
#[cfg(windows)]
fn install_single_native_fallback<T: Clone>(ordinary: &mut Option<T>,
    requested: &std::sync::atomic::AtomicBool, allocate: impl FnOnce() -> Option<T>) -> Option<T> {
    let candidate = install_missing_ordinary(ordinary, allocate)?;
    requested.store(true, std::sync::atomic::Ordering::Release);
    Some(candidate)
}

#[cfg(windows)]
#[test]
fn cpu_b95_failed_fallback_does_not_poison_private_owner() {
    use std::sync::atomic::{AtomicBool, Ordering::Acquire};
    let requested = AtomicBool::new(false);
    let mut ordinary: Option<u64> = None;
    assert_eq!(install_single_native_fallback(&mut ordinary, &requested, || None), None);
    assert!(ordinary.is_none());
    assert!(!requested.load(Acquire));
    assert_eq!(install_single_native_fallback(&mut ordinary, &requested, || Some(42)), Some(42));
    assert_eq!(ordinary, Some(42));
    assert!(requested.load(Acquire));
    assert_eq!(install_single_native_fallback(&mut ordinary, &requested, || panic!("existing exact owner")), Some(42));
    assert!(requested.load(Acquire));
}

#[cfg(windows)]
#[test]
fn cpu_b87_single_native_migration_is_exact_and_failure_preserves_owner() {
    use std::sync::Arc;
    assert!(!SINGLE_NATIVE_ADMISSION);
    assert!(single_native_migration_eligible(true, true, true, true, false, true, true));
    for denied in [
        (false, true, true, true, false, true, true),
        (true, false, true, true, false, true, true),
        (true, true, false, true, false, true, true),
        (true, true, true, false, false, true, true),
        (true, true, true, true, true, true, true),
        (true, true, true, true, false, false, true),
        (true, true, true, true, false, true, false),
    ] {
        assert!(!single_native_migration_eligible(denied.0, denied.1, denied.2, denied.3,
            denied.4, denied.5, denied.6));
    }
    let original = Arc::new(9u64);
    let private = Arc::new(11u64);
    let mut made = Some(original.clone());
    let mut ordinary = None;
    let mut candidate = Some(private.clone());
    assert!(commit_single_native(&mut made, &ordinary, &mut candidate, false).is_none());
    assert!(Arc::ptr_eq(made.as_ref().unwrap(), &original));
    assert!(Arc::ptr_eq(candidate.as_ref().unwrap(), &private));
    let retired = commit_single_native(&mut made, &ordinary, &mut candidate, true).unwrap();
    assert!(Arc::ptr_eq(&retired, &original));
    assert!(candidate.is_none() && ordinary.is_none());
    assert!(Arc::ptr_eq(made.as_ref().unwrap(), &private));
    assert!(install_missing_ordinary(&mut ordinary, || None).is_none());
    assert!(ordinary.is_none());
    assert!(Arc::ptr_eq(made.as_ref().unwrap(), &private));
    let recreated = Arc::new(12u64);
    let copy = install_missing_ordinary(&mut ordinary, || Some(recreated.clone())).unwrap();
    assert!(Arc::ptr_eq(&copy, &recreated));
    assert!(Arc::ptr_eq(made.as_ref().unwrap(), &private));
    assert!(Arc::ptr_eq(&install_missing_ordinary(&mut ordinary, || panic!("already owned")).unwrap(), &recreated));
    let (retired, ()) = promote_ordinary(&mut made, &mut ordinary, |_, _| Some(())).unwrap();
    assert!(Arc::ptr_eq(&retired, &private));
    assert!(Arc::ptr_eq(made.as_ref().unwrap(), &recreated));
    assert!(ordinary.is_none());
}

#[cfg(windows)]
#[test]
fn cpu_b84_duplicate_admission_requires_qualified_partial_exclusive_demand() {
    let generations = SparseGenerations { current: 11, ordinary: 9 };
    let mut demand = SparseDemand { generations, requested: 2, required: false, single_native: false };
    let mut history = None;
    SparseHistory::observe(&mut history, demand, 100);
    assert!(qualified_prediction(history.as_ref(), generations, 100).is_none());
    assert!(demand.merge(SparseDemand { generations, requested: 4, required: true, single_native: false }));
    assert!(demand.required);
    assert_eq!(demand.requested, 4);
    SparseHistory::observe(&mut history, demand, 100);
    assert_eq!(qualified_prediction(history.as_ref(), generations, 5100),
        Some(SparseDemand { required: false, ..demand }));
    assert!(qualified_prediction(history.as_ref(), generations, 5101).is_none());
    assert!(qualified_prediction(history.as_ref(), generations, 99).is_none());
    assert!(qualified_prediction(history.as_ref(), SparseGenerations {
        current: 12, ordinary: 9 }, 100).is_none());
    assert!(qualified_prediction(history.as_ref(), SparseGenerations {
        current: 11, ordinary: 10 }, 100).is_none());
    assert!(ordinary_duplicate_eligible(true, 3, 1));
    assert!(!ordinary_duplicate_eligible(true, 4, 1));
    assert!(ordinary_duplicate_eligible(false, 2, 1));
    assert!(!ordinary_duplicate_eligible(false, 3, 1));
    assert!(!ordinary_duplicate_eligible(false, 2, 2));
    assert!(sparse_partial_benefit(0b110, 0b111, 65536, 131072));
    assert!(!sparse_partial_benefit(0b111, 0b111, 65536, 131072));
    assert!(!sparse_partial_benefit(0b110, 0b111, 131072, 131072));
    assert!(!sparse_partial_benefit(0b110, 0b111, 196608, 131072));
    assert!(!sparse_partial_benefit(0b110, 0b111, 65536, u64::MAX));
}

#[cfg(windows)]
fn sparse_work_start(work: &SparseWork) -> Option<PendingResidency> {
    if !crate::tiles::private_candidate_room() { return None; }
    let this = work.identity.resource();
    let r = resource(this);
    let request = work.demand()?;
    let mut requested = request.requested;
    if request.single_native && work.generations.current == 0 && work.generations.ordinary == 0 {
        let made = r.host.made.try_lock().ok()?;
        let ordinary = r.host.ordinary.try_lock().ok()?;
        if !request.required || !first_private_available(r, &made, &ordinary) { return None; }
        drop(ordinary);
        drop(made);
        return start_sparse_candidate(this, r, None, None, requested, true);
    }
    if request.single_native && work.generations.ordinary == 0 {
        if !SINGLE_NATIVE_ADMISSION || !request.required || has_alias_target(this) { return None; }
        let current = {
            let made = r.host.made.try_lock().ok()?;
            let ordinary = r.host.ordinary.try_lock().ok()?;
            let (copy, twin) = made.as_ref()?;
            if ordinary.is_some() || twin.is_some() || copy.serial != work.generations.current
                || !single_native_owner_ready(copy)
                || copy.single_native_fallback_requested.load(std::sync::atomic::Ordering::Acquire)
                || std::sync::Arc::strong_count(copy) != 1
                || crate::host::references(&copy.texture) != 1 { return None; }
            copy.clone()
        };
        if single_native_source_current(this, &current, requested) { return None; }
        let tiled = current.tiled.as_ref()?;
        let demand = requested | tiled.completed_sampleable_mask();
        let permit = {
            let made = r.host.made.try_lock().ok()?;
            let ordinary = r.host.ordinary.try_lock().ok()?;
            if ordinary.is_some() || !made.as_ref().is_some_and(|(copy, twin)|
                twin.is_none() && std::sync::Arc::ptr_eq(copy, &current))
                || !single_native_owner_ready(&current) || has_alias_target(this)
                || current.single_native_fallback_requested.load(std::sync::atomic::Ordering::Acquire)
                || !sparse_replaceable(&current) { return None; }
            tiled.begin_restore(requested)?
        };
        let flight = crate::texture::ahead::BackgroundRestore::start(this, current.clone(), permit)?;
        return Some(PendingResidency {
            replaces: Some(current.serial), sparse: true, ordinary_serial: 0,
            requested: demand, single_native: true, flight: ResidencyFlight::SoleRestore(flight),
        });
    }
    let (current, fallback) = sparse_work_generations(r)?;
    if !sparse_work_matches(work, &current, &fallback)
        || !sparse_replaceable(&current.0) {
        return None;
    }
    if !request.required {
        if !crate::host::long_ago(r.host.used.load(std::sync::atomic::Ordering::Relaxed), 500, 2) { return None; }
        let observed = r.host.qualified_sparse.try_lock().ok()?;
        let recent = qualified_prediction(observed.as_ref(), work.generations, crate::host::coarse_ms())?;
        drop(observed);
        let resident = current.0.tiled.as_ref().map_or(0, |tiled| tiled.completed_sampleable_mask());
        requested = prediction_adds_coverage(requested, recent.requested, resident, r.desc.mip_levels)?;
    } else if current.0.tiled.is_some() && sparse_source_current(this, &current.0, requested) {
        return None;
    }
    let retained = current.0.tiled.as_ref().map_or(0, |tiled| tiled.completed_sampleable_mask());
    let demand = sparse_replacement_demand(requested, retained, false);
    let single_native = SINGLE_NATIVE_ADMISSION && request.single_native && request.required
        && current.0.tiled.is_none();
    if request.single_native && !single_native { return None; }
    if single_native && !single_native_old_ready(&current, &fallback) { return None; }
    if let Some(tiled) = &current.0.tiled {
        let (coverage, bytes) = tiled.private_coverage(demand)?;
        if !sparse_partial_benefit(coverage, tiled.every_level(), bytes, fallback.0.bytes) {
            return None;
        }
        // The exact made owner and this local Arc must be the only
        // HostTexture owners; an outstanding descriptor or mapping
        // flight prevents mutation. Claim the tile exclusion before
        // letting another recorder acquire the native identity.
        let permit = {
            let made = r.host.made.try_lock().ok()?;
            if made.as_ref().is_some_and(|(copy, _)| std::sync::Arc::ptr_eq(copy, &current.0))
                && sparse_replaceable(&current.0) {
                tiled.begin_restore(requested)
            } else {
                None
            }
        };
        if let Some(permit) = permit {
            // A refused restore keeps the ordinary fallback. A later
            // demand may retry or replace the unusable sparse generation.
            let flight = crate::texture::ahead::InPlaceRestore::start(this, current.0.clone(), permit)?;
            return Some(PendingResidency {
                replaces: Some(current.0.serial), sparse: true, ordinary_serial: fallback.0.serial,
                requested: demand, single_native: false, flight: ResidencyFlight::Restore(Box::new(flight)),
            });
        }
    }
    // A new native allocation is avoidable while ordinary consumers
    // already hold the committed copy. Same-native restore may still
    // reuse the existing sparse owner without another allocation.
    if !ordinary_duplicate_allowed(&current, &fallback) { return None; }
    start_sparse_candidate(this, r, Some(&fallback), Some(current.0.serial), demand, single_native)
}

/// Publication of a genuinely unused resource: neither ordinary
/// allocation nor raw native exposure happened while the flight ran.
#[cfg(windows)]
fn publish_first_private(work: &SparseWork, candidate: PendingResidency) -> Option<u32> {
    use std::sync::atomic::Ordering::{Release, Relaxed};
    if !candidate.single_native || candidate.replaces.is_some() || candidate.ordinary_serial != 0
        || work.generations != (SparseGenerations { current: 0, ordinary: 0 })
        || !work.demand().is_some_and(|demand| demand.single_native && demand.required)
        || !crate::tiles::private_candidate_publication_room() { return None; }
    let this = work.identity.resource();
    let r = resource(this);
    let ResidencyFlight::Replacement(flight) = candidate.flight else { return None; };
    let mut copy = flight.finish(this)?;
    let tiled = copy.tiled.as_ref()?;
    let coverage = tiled.completed_sampleable_mask();
    if !single_native_coverage(candidate.requested, coverage, tiled.every_level())
        || !crate::texture::ahead::sole_victim_reconstruction_bounded(&copy) { return None; }
    let mut made = r.host.made.try_lock().ok()?;
    let ordinary = r.host.ordinary.try_lock().ok()?;
    if !first_private_available(r, &made, &ordinary) || has_alias_target(this) { return None; }
    copy.single_native_private = true;
    copy.filled = fills(&r.desc);
    if copy.filled { KINDS[0].fetch_add(1, Relaxed); KINDS[1].fetch_add(copy.bytes, Relaxed); }
    KINDS[6].fetch_add(1, Relaxed);
    *made = Some((std::sync::Arc::new(copy), None));
    r.host.native_published.store(true, Release);
    let now = crate::host::moment();
    r.host.used.store(now, Relaxed);
    r.host.sparse_used.store(now, Relaxed);
    // No generic descriptor notification: these are private-only native
    // owners, and a static callback could force ordinary materialization.
    drop(ordinary);
    drop(made);
    Some(coverage)
}

#[cfg(windows)]
fn sparse_work_publish(work: &SparseWork, candidate: PendingResidency) -> Option<u32> {
    use std::sync::atomic::Ordering::Relaxed;
    if candidate.single_native && candidate.replaces.is_none() {
        return publish_first_private(work, candidate);
    }
    if candidate.single_native && candidate.ordinary_serial == 0 {
        let this = work.identity.resource();
        let r = resource(this);
        if candidate.replaces != Some(work.generations.current)
            || work.generations.ordinary != 0 { return None; }
        let ResidencyFlight::SoleRestore(flight) = candidate.flight else { return None; };
        let current = {
            let made = r.host.made.try_lock().ok()?;
            let ordinary = r.host.ordinary.try_lock().ok()?;
            let (copy, twin) = made.as_ref()?;
            if ordinary.is_some() || twin.is_some() || copy.serial != work.generations.current
                || !single_native_owner_ready(copy) || !flight.matches_copy(copy)
                || has_alias_target(this) { return None; }
            copy.clone()
        };
        let completed = flight.finish(this, &current)?;
        let coverage = completed.coverage;
        if !single_native_refresh_owner(this, &current)
            || !single_native_coverage(candidate.requested, coverage, current.tiled.as_ref()?.every_level()) {
            return None;
        }
        // A joined transfer's physical completion only informs
        // coalesced work scheduling; it does not certify source
        // currency or a usable descriptor.
        if completed.source_current {
            r.host.sparse_used.store(crate::host::moment(), Relaxed);
        }
        return Some(coverage);
    }
    let this = work.identity.resource();
    let r = resource(this);
    let (current, fallback) = sparse_work_generations(r)?;
    if !sparse_work_matches(work, &current, &fallback)
        || !sparse_candidate_matches(current.0.serial, fallback.0.serial, &candidate) {
        return None;
    }
    let requested = candidate.requested;
    let single_native = candidate.single_native;
    let flight = match candidate.flight {
        ResidencyFlight::Restore(flight) => {
            if !flight.matches_copy(&current.0) || !ordinary_fallback_ready(&fallback.0)
                || has_alias_target(this) { return None; }
            // A completed restore does not allocate or replace a resource.
            // Even if the budget has fallen since submission, publish the
            // exact initialized coverage so normal retirement can reclaim it.
            let coverage = flight.finish(this)?;
            r.host.sparse_used.store(crate::host::moment(), Relaxed);
            return (coverage & requested == requested).then_some(coverage);
        }
        ResidencyFlight::Replacement(flight) => flight,
        ResidencyFlight::SoleRestore(_) => return None,
    };
    // A speculative replacement may finish after the mip observations
    // expire. Its completed flight can be safely retired instead of
    // publishing an unnecessary second native allocation. Never reject
    // an already-applied same-native restore on this policy.
    let live_demand = work.demand()?;
    if !live_demand.required {
        let observed = r.host.qualified_sparse.try_lock().ok()?;
        let recent = qualified_prediction(observed.as_ref(), work.generations, crate::host::coarse_ms())?;
        let resident = current.0.tiled.as_ref().map_or(0, |tiled| tiled.completed_sampleable_mask());
        prediction_adds_coverage(requested & live_demand.requested, recent.requested, resident, r.desc.mip_levels)?;
    }
    if !sparse_replaceable(&current.0) || !ordinary_duplicate_allowed(&current, &fallback)
        || !crate::tiles::private_candidate_publication_room() {
        return None;
    }
    // Exact source digest capture and native fence proof outside locks.
    let mut sparse = flight.finish(this)?;
    let coverage = sparse.tiled.as_ref()?.completed_sampleable_mask();
    if coverage & requested != requested { return None; }
    let full = sparse.tiled.as_ref()?.every_level();
    if single_native && !crate::texture::ahead::sole_victim_reconstruction_bounded(&sparse) {
        return None;
    }
    let mut made = r.host.made.try_lock().ok()?;
    let mut ordinary = r.host.ordinary.try_lock().ok()?;
    if !made.as_ref().is_some_and(|(copy, _)| std::sync::Arc::ptr_eq(copy, &current.0))
        || !sparse_replaceable(&current.0)
        || !ordinary_duplicate_allowed(&current, &fallback)
        || (current.0.tiled.is_some() && !ordinary.as_ref().is_some_and(|(copy, _)|
            std::sync::Arc::ptr_eq(copy, &fallback.0)))
        || has_alias_target(this)
        || !sparse_publication_allowed(ordinary_fallback_ready(&fallback.0), sparse.tiled.is_some(), true) {
        return None;
    }
    if single_native && (!single_native_old_ready(&current, &fallback)
        || ordinary.is_some() || !single_native_coverage(requested, coverage, full)) {
        return None;
    }
    sparse.filled = fills(&r.desc);
    sparse.single_native_private = single_native;
    sparse.sparse_fallback_serial = (!single_native).then_some(fallback.0.serial);
    if sparse.filled {
        KINDS[0].fetch_add(1, Relaxed);
        KINDS[1].fetch_add(sparse.bytes, Relaxed);
    }
    KINDS[6].fetch_add(1, Relaxed);
    let mut owner = Some((std::sync::Arc::new(sparse), None));
    let replaced = if single_native {
        // Keep the candidate's exact serial. Never populate an ordinary
        // slot with a reserved resource or retire before all checks pass.
        commit_single_native(&mut made, &ordinary, &mut owner, true)
    } else {
        let retired = made.replace(owner.take().expect("candidate")).expect("validated current");
        if retired.0.tiled.is_some() { Some(retired) } else { ordinary.replace(retired) }
    };
    r.host.used.store(crate::host::moment(), Relaxed);
    r.host.sparse_used.store(crate::host::moment(), Relaxed);
    drop(ordinary);
    drop(made);
    if let Some(old) = replaced {
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    }
    if !single_native { crate::descriptor::texture_made(this as usize); }
    Some(coverage)
}

#[cfg(windows)]
const SPARSE_QUEUE_LIMIT: usize = 8;
#[cfg(windows)]
const SPARSE_FLIGHT_LIMIT: usize = 4;

#[cfg(windows)]
trait SparseOffer {
    fn try_offer(self, work: SparseWork) -> Result<(), SparseWork>;
}

#[cfg(all(windows, test))]
impl SparseOffer for std::sync::mpsc::SyncSender<SparseWork> {
    fn try_offer(self, work: SparseWork) -> Result<(), SparseWork> {
        use std::sync::mpsc::TrySendError::*;
        self.try_send(work).map_err(|error| match error { Full(work) | Disconnected(work) => work })
    }
}

#[cfg(windows)]
struct SparseQueue {
    state: std::sync::Mutex<(bool, std::collections::VecDeque<SparseWork>)>,
    changed: std::sync::Condvar,
}

#[cfg(windows)]
impl SparseQueue {
    fn new() -> Self {
        Self { state: std::sync::Mutex::new((true, std::collections::VecDeque::new())),
            changed: std::sync::Condvar::new() }
    }

    fn next(&self, interval: std::time::Duration) -> Option<SparseWork> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = if state.0 && state.1.is_empty() {
            self.changed.wait_timeout(state, interval).unwrap_or_else(|e| e.into_inner()).0
        } else { state };
        // Producers hold their claim mutex while offering work. Never
        // block on a claim while holding this queue; inspect coalesced
        // demand using try_lock so an upgraded prediction gets priority.
        let index = state.1.iter().position(|work| {
            if !work.predictive { return true; }
            resource(work.identity.resource()).host.sparse_demand.try_lock().ok()
                .is_some_and(|claim| claim.as_ref().is_some_and(|demand|
                    demand.generations == work.generations && demand.required))
        }).unwrap_or(0);
        state.1.remove(index)
    }

    fn close(&self) {
        let work = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.0 = false;
            std::mem::take(&mut state.1)
        };
        // Drop claims outside the queue mutex, including during unwind.
        drop(work);
        self.changed.notify_all();
    }
}

#[cfg(windows)]
impl SparseOffer for std::sync::Arc<SparseQueue> {
    fn try_offer(self, work: SparseWork) -> Result<(), SparseWork> {
        let Ok(mut state) = self.state.try_lock() else { return Err(work); };
        if !state.0 || state.1.len() == SPARSE_QUEUE_LIMIT
            || state.1.try_reserve(1).is_err() { return Err(work); }
        state.1.push_back(work);
        self.changed.notify_one();
        Ok(())
    }
}

#[cfg(windows)]
struct SparseQueueOwner(std::sync::Arc<SparseQueue>);

#[cfg(windows)]
impl Drop for SparseQueueOwner {
    fn drop(&mut self) { self.0.close(); }
}

#[cfg(windows)]
fn sparse_worker_sender() -> Option<std::sync::Arc<SparseQueue>> {
    static SENDER: std::sync::Mutex<Option<std::sync::Arc<SparseQueue>>> =
        std::sync::Mutex::new(None);
    let mut sender = SENDER.try_lock().ok()?;
    if sender.is_none() {
        let tx = std::sync::Arc::new(SparseQueue::new());
        let owner = SparseQueueOwner(tx.clone());
        std::thread::Builder::new().name("private texture preparation".into())
            .spawn(move || sparse_worker(owner)).ok()?;
        *sender = Some(tx);
    }
    sender.clone()
}

#[cfg(windows)]
fn sparse_worker(receiver: SparseQueueOwner) {
    use crate::texture::ahead::InitialStatus;
    let mut active: Vec<(SparseWork, PendingResidency)> = Vec::with_capacity(SPARSE_FLIGHT_LIMIT);
    let interval = std::time::Duration::from_millis(4);
    loop {
        let mut i = 0;
        while i < active.len() {
            let (work, candidate) = &active[i];
            let status = candidate.flight.status();
            if status == InitialStatus::Pending && !candidate.flight.expired() {
                i += 1;
                continue;
            }
            // Completed-but-still-pinned old generations can wait only
            // until the original flight expires; never block this worker.
            if status == InitialStatus::Complete && candidate.flight.replacement() && !candidate.flight.expired()
                && !crate::tiles::active_pressure()
                && sparse_work_generations(resource(work.identity.resource()))
                    .is_some_and(|(current, ordinary)| sparse_work_matches(work, &current, &ordinary)
                        && !sparse_replaceable(&current.0)) {
                i += 1;
                continue;
            }
            let (mut work, candidate) = active.swap_remove(i);
            let coverage = if status == InitialStatus::Complete {
                sparse_work_publish(&work, candidate)
            } else {
                // The restore flight owns the exact mutation exclusion.
                // Drop quarantines pending work and permanently invalidates
                // failed signals. A bounded timeout alone must not poison
                // a generation whose exact chain later completes.
                drop(candidate);
                None
            };
            let requested = work.release_claim();
            if let Some(coverage) = coverage
                && let Some(requested) = requested
                && requested.required && requested.requested & !coverage != 0 {
                // Demand coalesced during the flight. Reoffer the full
                // union against the new exact pair, subject to queue cap.
                if requested.single_native {
                    prepare_single_native(work.identity.resource(), requested.requested);
                } else {
                    prepare_sparse_range(work.identity.resource(), requested.requested, true);
                }
            }
        }
        if active.len() == SPARSE_FLIGHT_LIMIT || crate::tiles::optional_allocation_paused() {
            std::thread::sleep(interval);
            continue;
        }
        if active.is_empty() {
            // No capture or pending private operation borrows this
            // thread's transient source buffer while it waits for work.
            crate::texture::trim_capture_scratch(false);
        }
        let Some(work) = receiver.0.next(if active.is_empty() {
            std::time::Duration::from_millis(250)
        } else { interval }) else { continue; };
        if let Some(candidate) = sparse_work_start(&work) {
            active.push((work, candidate));
        }
    }
}

#[cfg(windows)]
fn hosted_candidate_mode(this: This, make: bool, access: TextureAccess) -> Option<Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let mut ordinary = r.host.ordinary.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if let Some(fallback) = ordinary.take() {
            *made = Some(fallback);
        }
    }
    if let Some(current) = made.as_ref().cloned() {
        if current.0.tiled.is_some() {
            if access.ordinary() {
                if current.0.single_native_private && !single_native_fallback_permitted(&current.0) {
                    return None;
                }
                if let Some(fallback) = ordinary_generation(made.clone(), ordinary.clone(),
                    |generation| generation.0.tiled.is_some())
                {
                    if make { r.host.used.store(crate::host::moment(), Relaxed); }
                    // The sole private owner is retained throughout late
                    // ordinary allocation and initialization. Only once
                    // recovery has landed and no private native consumer
                    // remains may the exact ordinary owner replace it.
                    if current.0.single_native_private {
                        let retired = promote_ordinary(&mut made, &mut ordinary, |old, new|
                            recovered_ordinary_pair(this, old, new, 1, crate::host::submissions().1).then_some(()));
                        drop(ordinary);
                        drop(made);
                        drop(current);
                        if let Some((retired, ())) = retired {
                            crate::host::retire(retired);
                        }
                    }
                    return Some(fallback);
                }
                if !make {
                    return None;
                }
                if current.0.single_native_private && access == TextureAccess::Speculative {
                    // A prediction is not an ordinary requirement.
                    return None;
                }
                let fallback = if current.0.single_native_private {
                    install_single_native_fallback(&mut ordinary,
                        &current.0.single_native_fallback_requested, || make_ordinary_fallback(r, true))
                } else {
                    install_missing_ordinary(&mut ordinary, || make_ordinary_fallback(r, false))
                }?;
                drop(ordinary);
                drop(made);
                crate::descriptor::texture_made(this as usize);
                return Some(fallback);
            }
            return None;
        }
        if access.ordinary() && make {
            r.host.used.store(crate::host::moment(), Relaxed);
        }
        return access.ordinary().then(|| made.clone()).flatten();
    }
    if access == TextureAccess::SparseRead {
        return None;
    }
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        if crate::host::coarse_ms() < r.host.retry_at.load(Relaxed) {
            crate::residency::note_staging_deferred();
            return None;
        }
        // In a future admitted sparse mode, establish the device's stable
        // capability before choosing either native texture layout. This
        // is the existing allocation boundary, not descriptor lookup.
        if crate::tiles::sparse_policy_enabled() {
            let _ = crate::host::host();
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // A sparse generation is published only after this independent,
        // committed ordinary copy has completed its first source snapshot.
        const TEXTURE_2D: u32 = 3;
        let shape_fits = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels > 1
            && r.desc.sample_count <= 1;
        let recovering = r.host.ahead_recover.load(Relaxed);
        if retry_recovery_allocation(recovering, crate::residency::upload_refused()) {
            crate::residency::note_staging_deferred();
            return None;
        }
        let sparse_fallback = !recovering && sparse_prefetch_eligible(this, r, clear);
        // The levels views show ([`held_only`]), those of the slots shaders
        // pick by index among them.
        let mut base = 0;
        if !recovering && !sparse_fallback && shape_fits && r.host.placed.load(Relaxed) && held_only() && !has_alias_target(this) {
            let wanted = r.host.wanted.load(Relaxed);
            let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
            let first = wanted.min(viewed);
            if first != u32::MAX {
                base = base_level(&r.desc, first);
            }
        }
        let (mut host, twin) = {
            let backing = TextureBacking::Ordinary { independent: recovering || sparse_fallback };
            let (texture, committed, pooled) = match host_texture(&r.desc.from_level(base), r.host.state, clear, backing) {
            Ok(texture) => texture,
            Err(failure) => {
                // An abandoned copy requires a different identity, but a
                // transient allocation failure must not permanently disable
                // that replacement or an opt-in ordinary fallback. No
                // descriptor sees a failed native allocation.
                if let Some(retry_at) = failure.retry_at(crate::host::coarse_ms(),
                    recovering || crate::tiles::virtual_streaming())
                {
                    r.host.retry_at.store(retry_at, Relaxed);
                    crate::residency::note_staging_deferred();
                } else {
                    r.host.refused.store(true, Relaxed);
                }
                return None;
            }
        };
        let twin = twin_texture(&r.desc, &texture, r.alias_span.clone());
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth texture with unordered access"
            );
        }
        let state = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
        let mut host = HostTexture::new(texture, state, pooled, r.alias_span.clone());
        host.base = base;
        host.ahead_committed = committed;
        host.pooled = pooled;
        (host, twin)
        };
        r.host.retry_at.store(0, Relaxed);
        if r.host.ahead_recover.swap(false, Relaxed) {
            host.ahead.store(crate::texture::ahead::RECOVERY_NEEDED, Relaxed);
        }
        host.grown.store(r.host.grown.swap(false, Relaxed), Relaxed);
        if base > 0 {
            HELD[0].fetch_add(1, Relaxed);
            HELD[1].fetch_add(host.bytes, Relaxed);
            HELD[3].fetch_add(footprint(&r.desc).map_or(0, |f| f.size), Relaxed);
        }
        host.filled = fills(&r.desc);
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
        }
        KINDS[6].fetch_add(1, Relaxed);
        *made = Some((std::sync::Arc::new(host), twin));
        r.host.native_published.store(true, std::sync::atomic::Ordering::Release);
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
    }
    let now = crate::host::moment();
    if r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
    }
    made.clone()
}

/// Every ordinary consumer reserves access before receiving a native
/// identity. Pending work is waited for without holding the resource lock.
/// An unproved worker submission can never be used by another queue.
#[cfg(windows)]
fn hosted(this: This, make: bool) -> Option<Made> {
    hosted_mode(this, make, TextureAccess::Ordinary)
}

#[cfg(windows)]
fn hosted_mode(this: This, make: bool, access: TextureAccess) -> Option<Made> {
    loop {
        let candidate = hosted_candidate_mode(this, make, access)?;
        // The non-creating query is not an admission path for a sparse
        // native identity, and generic consumers must never acquire one.
        if candidate.0.tiled.is_some() && !access.may_publish_sparse() { return None; }
        let admitted = crate::texture::ahead::listed(&candidate.0);
        let r = resource(this);
        let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let mut ordinary = r.host.ordinary.lock().unwrap_or_else(|e| e.into_inner());
        let current_made = made.as_ref().is_some_and(|current| std::sync::Arc::ptr_eq(&current.0, &candidate.0));
        let current_ordinary = ordinary.as_ref().is_some_and(|current| std::sync::Arc::ptr_eq(&current.0, &candidate.0));
        if !current_made && !current_ordinary {
            continue;
        }
        if admitted {
            if make {
                r.host.used.store(crate::host::moment(), std::sync::atomic::Ordering::Relaxed);
            }
            return Some(candidate);
        }
        // ABANDONED can only be reached from PENDING. An ordinary
        // consumer never received that identity; a worker retains its
        // resources until proven completion or process teardown.
        let old = if current_made { made.take() } else { ordinary.take() };
        if let Some(old) = old {
            r.host.ahead_recover.store(true, std::sync::atomic::Ordering::Relaxed);
            REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
        }
        if !make {
            return None;
        }
    }
}

/// The late bindless pass may inspect a candidate without admitting an
/// ordinary consumer. It must never hand the candidate's native resource
/// to a descriptor or list.
#[cfg(windows)]
pub(crate) fn ahead_candidate(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() || !at_title_address(this) {
        return None;
    }
    hosted_candidate_mode(this, true, TextureAccess::Speculative).map(|made| made.0)
}

/// Only an explicitly qualified private SRV constructor may call this.
/// Ordinary fallback remains possible; the caller must still acquire
/// exact range pins and validate the native identity before recording.
#[cfg(windows)]
pub(crate) fn sparse_read_copy(this: This, requested: u32)
    -> Option<(std::sync::Arc<HostTexture>, crate::tiles::SampleablePin)> {
    if this.is_null() || requested == 0 || !crate::tiles::sparse_policy_enabled() {
        return None;
    }
    let _identity = pin_texture_identity_live(this)?;
    // Drop the temporary current-generation Arc before trying to replace
    // a quiescent generation. A demand miss never waits for private work.
    if let Some(copy) = existing_sparse_copy(this) {
        // An unpinned snapshot cannot authorize native sampling. Acquire
        // the exact range under the same tile lock used by active eviction,
        // then independently verify the source/current identity.
        if copy.sparse_fallback_serial.is_some()
            && let Some(range) = copy.tiled.as_ref().and_then(|tiled| tiled.pin_sampleable(requested))
            && sparse_source_current(this, &copy, requested)
        {
            note_sparse_use(this, &copy);
            return Some((copy, range));
        }
    }
    prepare_sparse_range(this, requested, true);
    // This draw takes the ordinary path. A later request sees a published
    // generation only after the worker has completed and validated it.
    // Do not repeat the full source check on the recording thread.
    None
}

/// Future qualified one-native consumers only. The existing paired SRV
/// constructor must never substitute this acquisition for its guaranteed
/// ordinary fallback. Caller retains the live guest identity through submission.
#[cfg(windows)]
pub(crate) fn single_native_mip_mask(this: This) -> Option<u32> {
    if !SINGLE_NATIVE_ADMISSION || this.is_null() || !crate::tiles::sparse_policy_enabled() {
        return None;
    }
    let _identity = pin_texture_identity_live(this)?;
    let r = resource(this);
    let levels = u32::from(r.desc.mip_levels);
    (r.desc.dimension == 3 && (2..=16).contains(&levels)).then(|| (1u32 << levels) - 1)
}

/// Native-equivalent geometry for the read-only reserved allocation.
/// No host allocation, ordinary lookup or unpinned native exposure.
/// The descriptor constructor must recheck its exact final native shape.
#[cfg(windows)]
pub(crate) fn single_native_view_shape(this: This)
    -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC> {
    use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};
    if !SINGLE_NATIVE_ADMISSION || this.is_null() || !crate::tiles::sparse_policy_enabled() {
        return None;
    }
    // Shape probes can run inside descriptor eligibility checks without
    // a retained guest lease. Read only while the registry owns the
    // wrapper; do not take/drop a possibly final COM-style guest ref.
    let all = TEXTURES.try_lock().ok()?;
    if !all.contains(&(this as usize)) { return None; }
    let r = resource(this);
    let d = &r.desc;
    if d.dimension != 3 || d.flags & 0xf != 0 || d.sample_count != 1
        || !(2..=16).contains(&d.mip_levels)
        || !(1..=64).contains(&d.depth_or_array_size)
        || d.width == 0 || d.height == 0 { return None; }
    let mut format = pc_format(d.format);
    // Same read-only typeless conversion as host_texture_as.
    if let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == format) {
        format = typeless;
    }
    Some(D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0, Width: d.width, Height: d.height,
        DepthOrArraySize: d.depth_or_array_size, MipLevels: d.mip_levels,
        Format: DXGI_FORMAT(format as i32),
        SampleDesc: DXGI_SAMPLE_DESC { Count: d.sample_count, Quality: d.sample_quality },
        Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
        Flags: D3D12_RESOURCE_FLAGS(0),
    })
}

#[cfg(windows)]
pub(crate) fn single_native_read_copy(this: This, requested: u32)
    -> Option<(std::sync::Arc<HostTexture>, crate::tiles::SampleablePin)> {
    if !SINGLE_NATIVE_ADMISSION || this.is_null() || requested == 0
        || !crate::tiles::sparse_policy_enabled() { return None; }
    let _identity = pin_texture_identity_live(this)?;
    let mut exact = None;
    if let Some(copy) = existing_sparse_copy(this) {
        require_private_restore_certain(&copy);
        if single_native_owner_ready(&copy) { exact = Some(copy.serial); }
        if copy.single_native_private
            && let Some(range) = copy.tiled.as_ref().and_then(|tiled| tiled.pin_sampleable(requested))
            && single_native_source_current(this, &copy, requested) {
            note_sparse_use(this, &copy);
            return Some((copy, range));
        }
        // The private-table caller can retain a null demand descriptor
        // for this exact in-flight restore. Do not block the recording
        // thread or trigger independent ordinary backing merely because
        // the worker has not published its completed proof yet.
        if exact.is_some() && copy.tiled.as_ref().is_some_and(|tiled| tiled.restore_in_progress()) {
            return None;
        }
    }
    if let Some(serial) = exact {
        // A mandatory miss must not start another speculative flight
        // between the immediate attempt and the sealed pending-demand
        // acquisition. The latter needs to reserve this exact owner.
        return restore_single_native_required(this, serial, requested);
    }
    prepare_single_native(this, requested);
    None
}

/// A queued or active restore of this exact sole generation may land
/// while a mandatory recorder is trying to acquire it. Do not wait on
/// unrelated work or retain an Arc that would prevent its exclusion.
#[cfg(windows)]
fn exact_single_native_pending(r: &Resource, serial: u64) -> bool {
    serial != 0 && r.host.sparse_demand.try_lock().ok().is_some_and(|claim|
        claim.as_ref().is_some_and(|demand| demand.single_native
            && demand.generations == (SparseGenerations { current: serial, ordinary: 0 })))
}

#[cfg(windows)]
fn require_private_restore_certain(copy: &HostTexture) {
    if copy.single_native_private
        && copy.tiled.as_ref().is_none_or(|tiled| tiled.restore_uncertain())
    {
        crate::host::fail(format_args!(
            "sole-native restore has unproved completion (serial {})", copy.serial));
    }
}

/// Try the exact quiescent owner before asking for an independent
/// ordinary allocation. A range pin must not be held while taking the
/// exclusive restore permit. A bounded wait for an existing flight is
/// outside every resource/claim/descriptor ownership lock.
#[cfg(windows)]
fn restore_single_native_required(this: This, serial: u64, requested: u32)
    -> Option<(std::sync::Arc<HostTexture>, crate::tiles::SampleablePin)> {
    use crate::texture::ahead::{InPlaceRestore, SubmissionRefresh::*};
    use std::sync::atomic::Ordering::Acquire;
    let r = resource(this);
    let began = std::time::Instant::now();
    // A speculative flight may be queued behind other work. Do not spend
    // the required restore's entire fence budget waiting for that queue.
    const PENDING_WAIT: std::time::Duration = std::time::Duration::from_millis(8);
    loop {
        let current = {
            let made = r.host.made.try_lock().ok()?;
            let ordinary = r.host.ordinary.try_lock().ok()?;
            let (copy, twin) = made.as_ref()?;
            if ordinary.is_some() || twin.is_some() || copy.serial != serial { return None; }
            copy.clone()
        };
        require_private_restore_certain(&current);
        if !single_native_owner_ready(&current) || has_alias_target(this) { return None; }
        let tiled = current.tiled.as_ref()?;
        if let Some(range) = tiled.pin_sampleable(requested) {
            if single_native_source_current(this, &current, requested) {
                note_sparse_use(this, &current);
                return Some((current, range));
            }
            // The source changed. Release the temporary sampling lease
            // before testing whether exclusive recovery is possible.
            drop(range);
        }
        let permit = {
            let made = r.host.made.try_lock().ok()?;
            let ordinary = r.host.ordinary.try_lock().ok()?;
            if ordinary.is_some() || !made.as_ref().is_some_and(|(copy, twin)|
                twin.is_none() && std::sync::Arc::ptr_eq(copy, &current))
                || !single_native_owner_ready(&current) || has_alias_target(this)
                || current.single_native_fallback_requested.load(Acquire) { return None; }
            if sparse_replaceable(&current) {
                tiled.begin_required_restore(requested)
            } else { None }
        };
        if let Some(permit) = permit {
            // No resource lock or temporary sampleable pin is held.
            match InPlaceRestore::restore_required(this, current.clone(), requested, permit) {
                Ready => {
                    let range = tiled.pin_sampleable(requested)?;
                    if !single_native_source_current(this, &current, requested) { return None; }
                    note_sparse_use(this, &current);
                    return Some((current, range));
                }
                Refused => {
                    require_private_restore_certain(&current);
                    return None;
                }
                Uncertain => crate::host::fail(format_args!(
                    "required sole-native restore has unproved completion (serial {serial})")),
            }
        }
        require_private_restore_certain(&current);
        // Release the local native owner before a queued worker can
        // acquire its own exclusive permit. Pending is not a successful
        // recovery; once the actual permit exists, the private-table
        // caller can record a null demand instead of waiting here.
        if tiled.restore_in_progress() { return None; }
        drop(current);
        if began.elapsed() >= PENDING_WAIT || !exact_single_native_pending(r, serial) { return None; }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// Distinct recording-only demand lease: permits retaining the exact
/// sole private identity for a sealed pending SRV, not sampling it.
/// The caller must retain a guest identity and require submission-time
/// recovery/proof or refuse execution. Never use this in a generic path.
#[cfg(windows)]
pub(crate) fn single_native_pending_copy(this: This, requested: u32)
    -> Option<(std::sync::Arc<HostTexture>, crate::tiles::DemandPin)> {
    use std::sync::atomic::Ordering::Acquire;
    if !SINGLE_NATIVE_ADMISSION || this.is_null() || requested == 0
        || !crate::tiles::sparse_policy_enabled() { return None; }
    let _identity = pin_texture_identity_live(this)?;
    let copy = existing_sparse_copy(this)?;
    require_private_restore_certain(&copy);
    if copy.single_native_fallback_requested.load(Acquire)
        || !single_native_refresh_owner(this, &copy) { return None; }
    let range = copy.tiled.as_ref()?.pin_pending(requested)?;
    // Retain only a null demand while preflighting source commitment.
    // The selected union includes all currently mapped groups, newly
    // demanded groups and native packed siblings, not just the SRV.
    // An active partial restore with retained level lineage includes its
    // planned union; legacy/full or unproven lineage retains whole-source preflight.
    use crate::tiles::PendingSourceScope;
    let scope = range.source_scope()?;
    let committed = match scope {
        PendingSourceScope::Selected(coverage) =>
            crate::texture::ahead::pending_selected_source_committed(this, &copy, coverage),
        PendingSourceScope::Whole => {
            let (memory, desc) = texture_memory(this)?;
            let bytes = usize::try_from(footprint(&desc)?.size).ok()?;
            bytes != 0 && (memory as usize).checked_add(bytes).is_some()
                && crate::texture::committed(memory, bytes)
        }
    };
    // The owner lock must not span the memory query. An overlapping
    // submission could grow the mapped union during the check; refuse
    // if that would require bytes we did not check. Commitment is not
    // currency: the eventual submission must still restore and validate.
    if !committed || !scope.covers(range.source_scope()?) { return None; }
    if copy.single_native_fallback_requested.load(Acquire)
        || !single_native_refresh_owner(this, &copy) { return None; }
    note_sparse_use(this, &copy);
    Some((copy, range))
}

/// Revalidate the exact sole private owner at recording and submission.
/// The caller must already retain the requested range lease and guest identity.
/// Any ordinary materialization, source mismatch, or identity change
/// invalidates the private read and requires the explicit fallback path.
#[cfg(windows)]
pub(crate) fn single_native_source_current(this: This, copy: &std::sync::Arc<HostTexture>, requested: u32) -> bool {
    if !single_native_refresh_owner(this, copy) { return false; }
    let Some(tiled) = copy.tiled.as_ref() else { return false; };
    let all = tiled.every_level();
    if !single_native_coverage(requested, tiled.completed_sampleable_mask(), all) { return false; }
    let source_current = match crate::texture::ahead::private_range_current(this, copy, requested) {
        Some(current) => current,
        None => crate::texture::recoverable_sparse_mask(this, copy) & requested == requested,
    };
    if !source_current { return false; }
    single_native_refresh_owner(this, copy)
        && single_native_coverage(requested, tiled.completed_sampleable_mask(), all)
}

/// Required submission-time fallback preparation. The returned ordinary
/// identity is a recovery candidate, NOT proof of initialized contents.
/// Host must prepare its exact required ordinary upload before rewriting
/// descriptors; on refusal abort/retry, retaining the original private
/// owner and all recorded pins. A changed source is a reason to call this,
/// so do not require the private source to still match.
#[cfg(windows)]
pub(crate) fn materialize_single_native_ordinary(this: This, expected: &std::sync::Arc<HostTexture>,
    settled: Option<&crate::host::SettledPrivateSubmission<'_>>)
    -> Option<std::sync::Arc<HostTexture>> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    if !SINGLE_NATIVE_ADMISSION || this.is_null() || !expected.single_native_private
        || expected.sparse_fallback_serial.is_some()
        || expected.host_written.load(Acquire) || has_alias_target(this) { return None; }
    if !single_native_fallback_permitted(expected) { return None; }
    let _identity = pin_texture_identity_live(this)?;
    let r = resource(this);
    // Before requesting independently committed backing, make room
    // from already empty tile heaps, not from still-mapped or pending
    // groups. Do not hold resource identity locks while collecting.
    let mut lane = None;
    if let Some(proof) = settled {
        let eligible = {
            let made = r.host.made.try_lock().ok()?;
            let ordinary = r.host.ordinary.try_lock().ok()?;
            ordinary.is_none() && made.as_ref().is_some_and(|(copy, twin)|
                twin.is_none() && std::sync::Arc::ptr_eq(copy, expected))
                && single_native_fallback_permitted(expected)
                && crate::host::coarse_ms() >= r.host.retry_at.load(Relaxed)
        };
        if eligible {
            lane = crate::tiles::RecoveryCapacity::begin(proof);
        }
        if let Some(lane) = lane.as_ref() && let Some(host) = crate::host::host_made() {
            use windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_LAYOUT_UNKNOWN;
            // The reserved resource has the exact host format, dimensions
            // and flags. Query the equivalent ordinary layout, not the
            // current number of mapped sparse tiles.
            let mut desc = unsafe { expected.texture.GetDesc() };
            desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
            desc.Alignment = 0;
            let need = unsafe { host.device.GetResourceAllocationInfo(0, &[desc]) }.SizeInBytes;
            if let Some([budget, used, ..]) = host.video_memory() {
                let reserve = crate::shadow::card_room_kept().saturating_add(targets_room_kept(budget));
                let heaps = committed_recovery_trim_count(budget, used, room_line(budget), reserve, need);
                let bytes = crate::tiles::trim_for_required_committed(heaps, proof, lane);
                if bytes != 0 {
                    tracing::debug!(retired_heap_bytes = bytes, requested_bytes = need,
                        "released idle sparse heaps before committed texture recovery");
                }
            }
        }
    }
    let attempt = |retry| -> Result<std::sync::Arc<HostTexture>, OrdinaryFallbackFailure> {
        use OrdinaryFallbackFailure::Refused;
        let made = r.host.made.try_lock().map_err(|_| Refused)?;
        let mut ordinary = r.host.ordinary.try_lock().map_err(|_| Refused)?;
        if !made.as_ref().is_some_and(|(copy, twin)| twin.is_none()
            && std::sync::Arc::ptr_eq(copy, expected)) || has_alias_target(this)
            || expected.host_written.load(Acquire)
            || !single_native_fallback_permitted(expected) { return Err(Refused); }
        let new = ordinary.is_none();
        let (copy, twin) = if let Some(owner) = ordinary.as_ref() {
            owner.clone()
        } else {
            let candidate = make_ordinary_fallback_attempt(r, true, retry)?;
            *ordinary = Some(candidate.clone());
            expected.single_native_fallback_requested.store(true, std::sync::atomic::Ordering::Release);
            candidate
        };
        let state = copy.ahead.load(Acquire);
        if twin.is_some() || !copy.single_native_recovery || copy.tiled.is_some()
            || copy.base != 0 || copy.pooled || !copy.ahead_committed || copy.host_written.load(Acquire)
            || !crate::texture::ahead::snapshot_owned(state)
            || !crate::texture::ahead::ordinary_upload_allowed(&copy.ahead) || has_alias_target(this) {
            return Err(Refused);
        }
        r.host.used.store(crate::host::moment(), Relaxed);
        drop(ordinary);
        drop(made);
        if new { crate::descriptor::texture_made(this as usize); }
        Ok(copy)
    };
    match attempt(None) {
        Ok(copy) => Some(copy),
        Err(OrdinaryFallbackFailure::Memory { retry_at }) => {
            let (Some(proof), Some(lane)) = (settled, lane.as_ref()) else { return None; };
            // A native allocation really failed. Retry only after more
            // wholly idle heaps were actually removed from pool ownership.
            // No resource locks span collection; recheck exact identity
            // and local cooldown on retry. Global upload cooldown remains.
            let mut bytes = crate::tiles::trim_for_required_committed(2, proof, lane);
            if bytes == 0 && proof.remaining_committed_heap_trim() != 0 {
                // Reusable tiles alone do not release physical backing.
                // Seek only a reconstructible victim whose eligible
                // groups can empty a whole heap. Exact landed receipts
                // and the subsequent real trim are both mandatory.
                if relieve_required_pressure_inner(this, expected, None, 64 << 20, proof)
                    == crate::tiles::RequiredPressureRelief::Reclaimed {
                    bytes = crate::tiles::trim_for_required_committed(2, proof, lane);
                }
            }
            if bytes == 0 { return None; }
            tracing::debug!(retired_heap_bytes = bytes, "retrying exact committed fallback allocation");
            attempt(Some(retry_at)).ok()
        }
        Err(OrdinaryFallbackFailure::Refused) => None,
    }
}

#[cfg(windows)]
fn committed_recovery_trim_count(budget: u64, used: u64, line: u64, reserve: u64, need: u64) -> usize {
    if budget == 0 || line == 0 || need == 0 || need == u64::MAX { return 0; }
    const HEAP: u64 = 64 << 20;
    used.saturating_add(reserve).saturating_add(need)
        .saturating_sub(line.min(budget)).div_ceil(HEAP).min(2) as usize
}

#[cfg(windows)]
#[test]
fn cpu_b96_committed_recovery_uses_native_size_and_bounded_real_deficit() {
    const MIB: u64 = 1 << 20;
    assert_eq!(committed_recovery_trim_count(12<<30, 8000*MIB, 9000*MIB, 500*MIB, 100*MIB), 0);
    assert_eq!(committed_recovery_trim_count(12<<30, 8400*MIB, 9000*MIB, 500*MIB, 101*MIB), 1);
    assert_eq!(committed_recovery_trim_count(12<<30, 8500*MIB, 9000*MIB, 500*MIB, 100*MIB), 2);
    assert_eq!(committed_recovery_trim_count(12<<30, 8500*MIB, 9000*MIB, 500*MIB, u64::MAX), 0);
    assert_eq!(committed_recovery_trim_count(0, 1, 1, 1, 1), 0);
    assert_eq!(committed_recovery_trim_count(12<<30, u64::MAX, 9000*MIB, 500*MIB, 100*MIB), 2);
}

#[cfg(windows)]
fn note_sparse_use(this: This, copy: &std::sync::Arc<HostTexture>) {
    let r = resource(this);
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.as_ref().is_some_and(|(current, _)| std::sync::Arc::ptr_eq(current, copy)) {
        let now = crate::host::moment();
        r.host.used.store(now, std::sync::atomic::Ordering::Relaxed);
        r.host.sparse_used.store(now, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Revalidates the immutable source snapshot behind a sparse descriptor.
/// The caller uses this at submission time; a pin alone proves mapping
/// lifetime, not that title memory stayed unchanged after recording.
#[cfg(windows)]
pub(crate) fn private_read_identity_current(this: This,
    expected: &std::sync::Arc<HostTexture>,
    paired: Option<&std::sync::Arc<HostTexture>>) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    // The caller owns a live guest identity and the exact native copy.
    // Do not construct or recover anything at the final issue boundary.
    if this.is_null() || expected.host_written.load(Acquire)
        || expected.ahead.load(Acquire) != crate::texture::ahead::DONE
        || expected.base != 0 || expected.flags() & 0x7 != 0 || expected.pooled
        || expected.tiled.is_none() {
        return false;
    }
    let Some(span) = resource(this).alias_span.as_ref() else { return false; };
    if !expected.alias_span.as_ref().is_some_and(|native| native.belongs_to(span))
        || paired.is_some_and(|copy| !copy.alias_span.as_ref().is_some_and(|native| native.belongs_to(span)))
        || span.clear_receipt(Some(1 + usize::from(paired.is_some()))).is_none() {
        return false;
    }
    match paired {
        None => single_native_refresh_owner(this, expected),
        Some(ordinary) => !expected.single_native_private
            && expected.sparse_fallback_serial == Some(ordinary.serial)
            && ordinary_fallback_ready(ordinary)
            && is_current_copy(this, expected)
            && is_current_copy(this, ordinary)
            && !has_alias_target(this),
    }
}

/// Validate source bytes separately from the retained native identities.
#[cfg(windows)]
pub(crate) fn sparse_source_current(this: This, expected: &std::sync::Arc<HostTexture>, requested: u32) -> bool {
    if this.is_null() || requested == 0 || expected.tiled.is_none()
        || expected.ahead.load(std::sync::atomic::Ordering::Acquire) != crate::texture::ahead::DONE
        || expected.base != 0 || expected.flags() & 0x7 != 0 || expected.pooled
        || expected.host_written.load(std::sync::atomic::Ordering::Acquire)
        || has_alias_target(this) || private_span_receipt(this).is_none()
    {
        return false;
    }
    // A missing or uncompleted group cannot be a sparse hit. Avoid the
    // full source capture on that miss, but never cache a digest on hits.
    if !expected.tiled.as_ref().is_some_and(|tiled|
        tiled.completed_sampleable_mask() & requested == requested) {
        return false;
    }
    if !existing_sparse_copy(this).is_some_and(|current| std::sync::Arc::ptr_eq(&current, expected)) {
        return false;
    }
    // Native ordinary writes may supersede guest bytes even when the
    // sparse generation itself was never writable.
    let Some(ordinary) = existing_ordinary_copy(this) else { return false; };
    if expected.sparse_fallback_serial != Some(ordinary.serial)
        || !ordinary_fallback_ready(&ordinary) {
        return false;
    }
    // Fresh per-request proof is authoritative when available. A failed
    // proof must not be rescued by the legacy full-chain digest path.
    let source_current = match crate::texture::ahead::private_range_current(this, expected, requested) {
        Some(current) => current,
        None => {
            let recoverable = crate::texture::recoverable_sparse_mask(this, expected);
            sparse_generation(Some(expected.clone()), requested,
                |generation| generation.tiled.is_some(), |_| recoverable).is_some()
        }
    };
    source_current
        && !expected.host_written.load(std::sync::atomic::Ordering::Acquire)
        && ordinary_fallback_ready(&ordinary)
        && is_current_copy(this, &ordinary)
        && !has_alias_target(this)
        && private_span_receipt(this).is_some()
        && existing_sparse_copy(this).is_some_and(|current| std::sync::Arc::ptr_eq(&current, expected))
}

/// The descriptor sweep may defer its own speculative work, unlike a
/// required draw. This keeps a private first upload from being immediately
/// abandoned by the sweep's ordinary host_resource lookup.
#[cfg(windows)]
pub(crate) fn sparse_prefetch_pending(this: This) -> bool {
    if !crate::tiles::wanted() || !crate::tiles::sparse_policy_enabled()
        || this.is_null() { return false; }
    let Some(_identity) = pin_texture_identity_live(this) else { return false; };
    if !at_title_address(this) { return false; }
    let mips = u32::from(resource(this).desc.mip_levels);
    if !(2..=16).contains(&mips) { return false; }
    // Only recent qualified draw evidence for these exact generations
    // can supply speculative demand. Do not guess a coarse group.
    prepare_sparse_range(this, 0, false)
}

/// Pins the guest Resource while an ahead job owns a staging snapshot. The
/// texture registry protects storage against final Release; the serial check
/// prevents pinning a replacement after the candidate was obtained.
#[cfg(windows)]
pub(crate) fn pin_ahead(this: This, serial: u64) -> bool {
    if this.is_null() {
        return false;
    }
    let all = textures();
    if !all.contains(&(this as usize)) || !unsafe { object::try_add_live_ref(this) } {
        return false;
    }
    let current = existing_ordinary_copy(this).is_some_and(|copy| copy.serial == serial);
    drop(all);
    if !current {
        resource_release(this);
    }
    current
}

/// Keeps the exact guest wrapper alive across submission callbacks. The
/// address is opaque and may cross threads only while this reference exists.
#[cfg(windows)]
pub(crate) struct TextureIdentityPin(usize);

#[cfg(windows)]
impl TextureIdentityPin {
    pub(crate) fn resource(&self) -> This { self.0 as This }
}

#[cfg(windows)]
impl Drop for TextureIdentityPin {
    fn drop(&mut self) {
        resource_release(self.0 as This);
    }
}

#[cfg(windows)]
pub(crate) fn pin_texture_identity(
    this: This,
    expected: &std::sync::Arc<HostTexture>,
) -> Option<TextureIdentityPin> {
    if !pin_ahead(this, expected.serial) {
        return None;
    }
    let pin = TextureIdentityPin(this as usize);
    is_current_copy(this, expected)
        .then_some(pin)
}

/// Acquires a live Resource identity lease before a sparse descriptor path
/// reads any Resource fields. The TEXTURES registry lock linearizes the
/// membership check with final Release before the strong object reference is
/// acquired. The caller must subsequently validate the selected sparse copy
/// and requested mip range with `sparse_source_current`.
#[cfg(windows)]
pub(crate) fn pin_texture_identity_live(this: This) -> Option<TextureIdentityPin> {
    if this.is_null() {
        return None;
    }
    let all = textures();
    if !all.contains(&(this as usize)) || !unsafe { object::try_add_live_ref(this) } {
        return None;
    }
    drop(all);
    Some(TextureIdentityPin(this as usize))
}

/// Under the Resource's made lock, install the exact completed job staging
/// only while this same host-copy identity still owns the PENDING claim.
#[cfg(windows)]
pub(crate) fn promote_ahead_staging(
    this: This,
    copy: &std::sync::Arc<HostTexture>,
    staging: std::sync::Arc<crate::texture::Staging>,
) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let ordinary = r.host.ordinary.lock().unwrap_or_else(|e| e.into_inner());
    let exact = copy.ahead_committed && !copy.pooled
        && (made.as_ref().is_some_and(|(current, _)| std::sync::Arc::ptr_eq(current, copy))
            || ordinary.as_ref().is_some_and(|(current, _)| std::sync::Arc::ptr_eq(current, copy)))
        && copy.ahead.load(std::sync::atomic::Ordering::Acquire) == crate::texture::ahead::PENDING;
    // Keep the Resource identity locked through both cache insertion and
    // PENDING->DONE. want_level cannot replace it in the gap between them.
    let cached = exact && crate::texture::cache_ahead_staging(this as usize, copy.serial, staging);
    crate::texture::ahead::finish_admission(&copy.ahead, cached)
}

/// Non-exposing query, used only for completed-ahead status.
#[cfg(windows)]
pub(crate) fn ahead_finished(this: This) -> bool {
    !this.is_null() && hosted_candidate(this, false).is_some_and(|made| {
        crate::texture::ahead::finished(&made.0)
            && crate::texture::worker_publication_current(this, &made.0)
    })
}

/// A flip for an ahead upload must make its descriptor from precisely
/// the completed host copy, not whatever replacement the title has now.
#[cfg(windows)]
pub(crate) fn publication_copy(this: This, serial: u64, worker: bool) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    let (copy, _) = hosted_candidate(this, false)?;
    crate::texture::ahead::ordinary_landed(&copy);
    if copy.single_native_recovery() && !crate::texture::ahead::external_recovery_ready(&copy) {
        return None;
    }
    if !crate::texture::ahead::publication_matches(
        copy.ahead.load(std::sync::atomic::Ordering::Acquire), copy.serial, serial, worker,
    ) || !crate::texture::worker_publication_current(this, &copy) {
        return None;
    }
    (is_current_copy(this, &copy)
        && crate::texture::ahead::publication_matches(
            copy.ahead.load(std::sync::atomic::Ordering::Acquire), copy.serial, serial, worker,
        )).then_some(copy)
}

#[cfg(windows)]
pub(crate) fn static_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    let (copy, _) = hosted_candidate(this, true)?;
    crate::texture::ahead::ordinary_landed(&copy);
    if !crate::texture::ahead::static_admission(&copy)
        || !crate::texture::worker_publication_current(this, &copy) {
        return None;
    }
    is_current_copy(this, &copy).then_some(copy)
}

/// An ordinary list may record a recovery upload, but a static
/// descriptor must not publish its native identity before that fence.
#[cfg(windows)]
pub(crate) fn ahead_publication_deferred(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return false;
    }
    let ordinary = existing_ordinary_copy(this);
    r.host.ahead_recover.load(std::sync::atomic::Ordering::Relaxed)
        || ordinary.as_ref().is_some_and(|copy| crate::texture::ahead::publication_deferred(copy))
}

/// Unlike static first-publication deferral, this persists for every
/// ordinary consumer of a worker/recovery-derived native identity.
#[cfg(windows)]
pub(crate) fn ahead_preparation_required(this: This) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    if this.is_null() || resource(this).desc.dimension == BUFFER {
        return false;
    }
    let r = resource(this);
    let ordinary = existing_ordinary_copy(this);
    r.host.ahead_recover.load(Acquire)
        || ordinary.as_ref().is_some_and(|copy| {
            crate::texture::ahead::requires_preparation(copy.ahead.load(Acquire))
        })
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    if !host.raw_ordinary_borrow() { return None; }
    // SAFETY: as in `host_resource`.
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4–6 GiB cards do not bypass the budget check early.
#[cfg(any(windows, test))]
fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to [`texture_floor_bytes`] bytes of them, beyond that while the card's
/// memory in use by this process is under nine tenths of the budget the system
/// gives it ([`room_percent`] says another share; `VICTORY_TEXTURE_BUDGET_MB`
/// sets a limit on those copies' bytes instead). Past the budget the system moves the card's memory into the PC's,
/// which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn texture_budget_limit() -> Option<u64> {
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let mb = std::env::var("VICTORY_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb.saturating_mul(1 << 20))
    })
}

#[cfg(windows)]
pub(crate) fn room(memory: Option<crate::pool::TextureBudgetSample>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    // (With the tiles of the copies made level by level, whose own bytes
    // count as none: `crate::tiles`.)
    let filled = KINDS[1].load(Relaxed).saturating_add(crate::tiles::given_total());
    if let Some(limit) = texture_budget_limit() {
        return filled < limit;
    }
    let floor = texture_floor_bytes(memory.map(|sample| sample.memory[0]));
    if filled < floor {
        return true;
    }
    match memory {
        // What is kept for card copies of title buffers not made yet
        // (`crate::shadow::card_room_kept`) and for the render targets a
        // world makes in its first frame ([`targets_room_kept`]) counts as
        // used.
        Some(sample) => {
            let [budget, used, ..] = sample.memory;
            used.saturating_sub(sample.free_credit()) + crate::shadow::card_room_kept() + targets_room_kept(budget)
                < room_line(budget)
        }
        None => filled < WITHOUT_BUDGET,
    }
}

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: `VICTORY_CARD_ROOM_FOR_TARGETS_MB` (unset: a third of the
/// card's `budget`, at most 3,072; 0: none, as before) less what such
/// copies hold now.
///
/// The 3,072 MB were measured at 1440p on a 12 GB card, where the targets
/// level off at 2.1-2.9 GB. On a GTX 970 (budget 3,336 MB) at the Series S
/// profile's 960x540 they level off at about 1,200 MB: never the half of
/// 3,072 that gives the reserve up, so 1,875 MB stayed kept for the whole
/// session, the queue answered "no room" from the first world frame, and
/// 4,362 title textures never got a copy (models came late or without
/// their detail). A third of the budget (3,072 from about 9 GB on) gives
/// such a card 1,112 MB, given up once its targets hold 556.
///
/// Measured (runs 193, 197, 198): 652 MB of them before the world, 2,255
/// to 2,352 MB right after its first frame, 2,800 to 3,100 MB two minutes
/// on, none of them idle (run 198's census). They are made with no room
/// test, in the same frame as the card copies of title buffers (762 MB),
/// after the texture queue has filled the card to its line with textures
/// written while the world loaded (7.3 GB of them at the first world frame
/// of run 193, of which 2.3 GB were let go again within 13 seconds). The
/// card then stood at 99 to 100.5 % of its budget, buffer copies were
/// turned down for good (31 of 95 made: the frame 355 ms where 95 give
/// 238), and the queue was refused from the first world frame on. With
/// their room kept, the queue stops that much earlier while the world
/// loads and gets it back as the targets are made.
///
/// Once the world's targets are made (half of the reserve or more) and
/// have not grown by 64 MiB for `VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS`
/// (20,000; 0: kept for the run, as before), nothing is kept: at 1440p the
/// targets level off at 2.1-2.9 GB, and the rest of the 3,072 MB (990 MB
/// at the first world frame, 160-640 MB in play) stayed reserved for
/// targets that never came while thousands of textures waited for room
/// (2026-11-26 diag run 16:28, 10:59:54: 8,722 MB in use + 836 MB kept
/// for targets against a line of 9,527 MB). The reserve comes back when
/// the targets grow by 64 MiB again (a new scene's), for as long again.
#[cfg(windows)]
pub(crate) fn targets_room_kept(budget: u64) -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static ASKED: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mb| mb.min(8192) << 20)
    });
    let most = asked.unwrap_or_else(|| targets_room_default(budget));
    static SETTLE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let settle = *SETTLE.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(20_000)
    });
    // Every host texture's bytes less those of the copies the title fills.
    let targets = HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed));
    // The targets' bytes at their last change of 64 MiB or more, and when
    // they last grew by that much.
    static GREW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    let now = crate::host::now_ms();
    let (last, since) = (GREW[0].load(Relaxed), GREW[1].load(Relaxed));
    let (last, since) = targets_seen(last, since, targets, now);
    GREW[0].store(last, Relaxed);
    GREW[1].store(since, Relaxed);
    targets_kept(most, targets, now.saturating_sub(since), settle)
}

/// [`targets_room_kept`]'s reserve when no number is asked: a third of the
/// card's budget, at most 3,072 MiB (3,072 when the budget is not known).
#[cfg(any(windows, test))]
fn targets_room_default(budget: u64) -> u64 {
    const MOST: u64 = 3072 << 20;
    if budget == 0 { MOST } else { (budget / 3).min(MOST) }
}

/// [`targets_room_kept`]'s record of the targets' bytes (`last`) and of
/// when they last grew by 64 MiB (`since`, ms), with `targets` now: a fall
/// of 64 MiB lowers the record (so that growing back counts as growth), a
/// growth of 64 MiB raises it and restarts the clock.
#[cfg(any(windows, test))]
fn targets_seen(last: u64, since: u64, targets: u64, now: u64) -> (u64, u64) {
    const STEP: u64 = 64 << 20;
    if targets >= last.saturating_add(STEP) {
        (targets, now)
    } else if targets.saturating_add(STEP) <= last {
        (targets, since)
    } else {
        (last, since)
    }
}

/// What [`targets_room_kept`] keeps of `most`: what the targets do not
/// hold yet, or nothing once they hold half of it or more and have not
/// grown for `settle` ms (`still_ms`; `settle` 0: always kept).
#[cfg(any(windows, test))]
fn targets_kept(most: u64, targets: u64, still_ms: u64, settle: u64) -> u64 {
    if settle > 0 && targets >= most / 2 && still_ms >= settle {
        0
    } else {
        most.saturating_sub(targets)
    }
}

/// What [`room`] weighs now, in MB, for the log: the card's budget, its
/// use, the free part of the texture blocks, what is kept for card copies
/// of title buffers and for render targets, and the line. `None` without
/// the system's numbers, or under `VICTORY_TEXTURE_BUDGET_MB` (which
/// weighs the textures' own bytes instead).
#[cfg(windows)]
pub(crate) fn room_terms(memory: Option<crate::pool::TextureBudgetSample>) -> Option<[u64; 6]> {
    if std::env::var_os("VICTORY_TEXTURE_BUDGET_MB").is_some() {
        return None;
    }
    let sample = memory?;
    let [budget, used, ..] = sample.memory;
    Some(
        [
            budget,
            used,
            sample.free_credit(),
            crate::shadow::card_room_kept(),
            targets_room_kept(budget),
            room_line(budget),
        ]
        .map(|bytes| bytes >> 20),
    )
}

/// [`room`] as it was at most a tenth of a second ago, for a question
/// asked of many textures a frame ([`room`] asks the system each time).
#[cfg(windows)]
pub(crate) fn room_lately() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // The tenth of a second of the last asking, counted from 1, and its
    // answer in the lowest bit.
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = room(crate::pool::sample_texture_budget(|| crate::host::host().and_then(|h| h.video_memory())));
    LAST.store((tenth << 1) | u64::from(room), Relaxed);
    room
}

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): 90 unless
/// `VICTORY_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a
/// tenth of the budget, 1,020 MB of 10,200, stays unused while thousands of
/// textures wait (runs 170-174); the card copies of title buffers from
/// 1 MiB up take 449 MB more of the card than before (941 against 492),
/// and 94 gives the textures about that much back.
///
/// Unless that switch is set the line is [`line_for`] the budget instead.
#[cfg(windows)]
pub(crate) fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(90, |percent| percent.clamp(50, 97))
    })
}

/// The line [`room`] weighs the card's use against, in bytes of a budget
/// of `budget`: `VICTORY_TEXTURE_ROOM_PERCENT`'s share of it if set, else
/// [`line_for`] it.
#[cfg(windows)]
pub(crate) fn room_line(budget: u64) -> u64 {
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *SET.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_ROOM_PERCENT").is_some()) {
        budget / 100 * room_percent()
    } else {
        line_for(budget)
    }
}

/// The budget less what is left free for the host's own needs that are
/// made with no room test (render target bursts, buffer copies, upload
/// buffers): 768 MiB or a twentieth of the budget, whichever is more; never
/// under 90 % of it. A flat 90 % left 1,060 MB of a 10,600 MB budget unused
/// while new textures waited (2026-11-26 16:52 run: "no room" at 9,526 to
/// 9,881 MB weighed against 9,519 to 9,583); this gives about 290 MB of it
/// to textures there, and keeps 90 % on cards of 7.5 GB or less.
#[cfg(any(windows, test))]
fn line_for(budget: u64) -> u64 {
    budget.saturating_sub((768u64 << 20).max(budget / 20)).max(budget / 100 * 90)
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
#[cfg(windows)]
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the filler words and with them: whichever `texture_at` keeps.
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, key)).or_else(|| map.get(&(address, *desc))).map(|&r| r as This)
}

/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
#[cfg(windows)]
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let ordinary = r.host.ordinary.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = made.as_ref().map_or(0, |(host, twin)| host.bytes + twin.as_ref().map_or(0, |twin| twin.colour.bytes))
        + ordinary.as_ref().map_or(0, |(host, twin)| host.bytes + twin.as_ref().map_or(0, |twin| twin.colour.bytes));
    Some(if made.is_some() || ordinary.is_some() {
        (2, bytes, memory)
    } else {
        (u8::from(r.host.gone.load(Relaxed)), footprint(&r.desc).map_or(0, |f| f.size), memory)
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`VICTORY_CARD_ACCOUNTING=1`; `draw.rs`
/// `card_accounting` says when, and hands over the queue's side: `room`
/// as the pass found it, `due` its counts, `never` and `gone` the memory
/// of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
#[cfg(windows)]
pub(crate) fn card_accounting(room: bool, due: [u64; 5], never: Vec<(u64, u64)>, gone: Vec<(u64, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    // (The last: made level by level, its bytes are those of its tiles.)
    let mut copies: Vec<(usize, ResourceDesc, u64, bool)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    {
        let all = textures();
        for &at in all.iter() {
            // SAFETY: as in `let_go_idle`.
            let r = unsafe { &*(at as *const Resource) };
            if !fills(&r.desc) {
                continue;
            }
            let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let ordinary = r.host.ordinary.lock().unwrap_or_else(|e| e.into_inner());
            let mut found = false;
            for (host, _) in made.iter().chain(ordinary.iter()) {
                found = true;
                copies.push(match &host.tiled {
                    Some(tiled) => (r.data() as usize, r.desc, tiled.given_bytes(), true),
                    None => (r.data() as usize, r.desc, host.bytes, false),
                });
            }
            if !found {
                without[usize::from(r.host.gone.load(Relaxed))] += 1;
            }
        }
    }
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since.iter_mut().zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]]).zip(&BEFORE) {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        // Of the copies: made level by level, and the bytes of their tiles.
        let mut on_demand = [0u64; 2];
        for &(memory, desc, bytes, by_level) in &copies {
            c[0] += 1;
            c[1] += bytes;
            if by_level {
                on_demand[0] += 1;
                on_demand[1] += bytes;
                continue;
            }
            let Some(layout) = texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0 || crate::texture::committed(memory as *const u8, layout.size as usize) {
                continue;
            }
            c[3] += 1;
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`victory_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips.iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail) {
                let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == 0);
                }
            }
            if tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail..].iter().map(texels).sum::<u64>();
                }
            }
            c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
            c[5] += u64::from(!any);
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [copies_n, copies_mb, unmapped_mb, partly, largest, nothing, unknown] =
            [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] = [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [never_n, never_mb, never_whole, never_whole_mb, never_part, never_part_mb, never_none] =
            [never[0], never[1] >> 20, never[2], never[3] >> 20, never[4], never[5] >> 20, never[6]];
        let [gone_n, gone_mb, gone_whole, gone_whole_mb, gone_part, gone_part_mb, gone_none] =
            [gone[0], gone[1] >> 20, gone[2], gone[3] >> 20, gone[4], gone[5] >> 20, gone[6]];
        let [let_go, let_go_mb, again, again_mb, made] = [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        let [by_level_n, by_level_mb] = [on_demand[0], on_demand[1] >> 20];
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own; of the host \
             copies {by_level_n} are made level by level and hold {by_level_mb} MB of tiles (in the MB alive, not in the levels not mapped)"
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("card accounting".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
/// Called before a submission starts, by the thread that submits.
/// `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(windows)]
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    // Recovery publication is not idle eviction. A texture may be hot,
    // or never requested again after the last sparse recording releases
    // its pin. Neither case should keep two native generations forever.
    finish_ordinary_recoveries();
    const IDLE_FRAMES: u64 = 4;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    // Copies replaced by ones with more levels, as any let go.
    {
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, keep): (Vec<_>, Vec<_>) =
            replaced.drain(..).partition(|(at, _)| crate::host::long_ago(*at, 1000, IDLE_FRAMES));
        *replaced = keep;
        drop(replaced);
        for (_, made) in gone {
            crate::host::retire(made);
        }
    }
    let memory = crate::pool::sample_texture_budget(|| crate::host::host().and_then(|h| h.video_memory()));
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *KEEP
        .get_or_init(|| !matches!(std::env::var("VICTORY_TEXTURE_KEEP").as_deref(), Ok("0") | Ok("1")));
    let (idle_ms, most) = match memory {
        Some(sample) if keep => {
            let [budget, used, ..] = sample.memory;
            let used = used.saturating_sub(sample.free_credit())
                + crate::shadow::card_room_kept()
                + targets_room_kept(budget);
            crate::host::vram_keep_below(budget, used, room_line(budget))
        }
        _ => (crate::host::vram_idle_ms(memory.map(|sample| sample.memory)), u64::MAX),
    };
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut first) = (0u64, 0u64, None);
    let all = textures();
    // With a limit, the longest idle first.
    let mut by_age: Vec<(u64, usize)> = Vec::new();
    if most != u64::MAX {
        for &at in all.iter() {
            // SAFETY: as below.
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if used != 0 && fills(&r.desc) && crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                by_age.push((used & 0xffff_ffff, at));
            }
        }
        by_age.sort_unstable();
    }
    // Without one, while textures are kept for minutes, a part of them at
    // each look, the next one at the next: a play has over 100,000
    // (`VICTORY_TEXTURE_SWEEP=whole`: all each time, as before).
    const PART: usize = 8192;
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole = *WHOLE.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_some_and(|v| v == "whole"));
    let part = if most != u64::MAX {
        0
    } else if whole || idle_ms < 60_000 {
        usize::MAX
    } else {
        PART
    };
    let from = if part == PART { FROM.load(Relaxed) } else { 0 };
    let mut looked = 0;
    let began = std::time::Instant::now();
    for at in all.range(from..).take(part).copied().chain(by_age.iter().map(|&(_, at)| at)) {
        if bytes >= most {
            break;
        }
        looked += 1;
        if part == PART {
            FROM.store(if looked == PART { at + 1 } else { 0 }, Relaxed);
        }
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        // Private candidates are bounded worker-owned flights; the sweep
        // may evict an idle generation and its stale work will be refused.
        // (Without its lock first: most were used lately or have none.)
        let used = r.host.used.load(Relaxed);
        if used == 0 || !fills(&r.desc) || !crate::host::long_ago(used, idle_ms, IDLE_FRAMES) || crate::texture::host_wrote(at) {
            continue;
        }
        let (gone, no_copies, recover) = {
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let mut ordinary = r.host.ordinary.lock().unwrap_or_else(|e| e.into_inner());
            let idle = |host: &std::sync::Arc<HostTexture>| {
                crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, IDLE_FRAMES)
                    && std::sync::Arc::strong_count(host) == 1
                    && crate::host::references(&host.texture) == 1
            };
            let mut gone = Vec::new();
            let mut recover = false;
            if let Some((host, _)) = made.as_ref() {
                if host.tiled.is_some() {
                    let pending_recovery = host.single_native_private
                        && host.single_native_fallback_requested.load(std::sync::atomic::Ordering::Acquire)
                        && !ordinary.as_ref().is_some_and(|(copy, _)| ordinary_fallback_ready(copy)
                            && copy.snapshot_after.load(std::sync::atomic::Ordering::Acquire)
                                <= crate::host::submissions().1);
                    if idle(host) && !pending_recovery {
                        recover |= crate::texture::ahead::publication_deferred(host);
                        if let Some(old) = made.take() { gone.push(old); }
                        // Keep the ordinary fallback until the sparse
                        // generation has retired. It can be promoted back to
                        // made on the next ordinary request.
                        if ordinary.as_ref().is_some_and(|(host, _)| idle(host)) {
                            if let Some(old) = ordinary.take() {
                                recover |= crate::texture::ahead::publication_deferred(&old.0);
                                gone.push(old);
                            }
                        }
                    }
                } else if idle(host) {
                    recover |= crate::texture::ahead::publication_deferred(host);
                    if let Some(old) = made.take() { gone.push(old); }
                    if ordinary.as_ref().is_some_and(|(host, _)| idle(host)) {
                        if let Some(old) = ordinary.take() {
                            recover |= crate::texture::ahead::publication_deferred(&old.0);
                            gone.push(old);
                        }
                    }
                }
            } else if ordinary.as_ref().is_some_and(|(host, _)| idle(host)) {
                if let Some(old) = ordinary.take() {
                    recover |= crate::texture::ahead::publication_deferred(&old.0);
                    gone.push(old);
                }
            }
            let no_copies = made.is_none() && ordinary.is_none();
            if no_copies && !gone.is_empty() {
                crate::texture::unstage(at as This);
                r.host.wanted.store(u32::MAX, Relaxed);
            }
            (gone, no_copies, recover)
        };
        if !gone.is_empty() {
            if no_copies {
                r.host.gone.store(true, Relaxed);
                if recover { r.host.ahead_recover.store(true, Relaxed); }
            }
        }
        for (host, twin) in gone {
            KINDS[2].fetch_add(1, Relaxed);
            // Reserved textures report zero committed resource bytes. Count
            // their actually mapped tiles toward this sweep's retirement
            // target, rather than evicting every idle reserved texture.
            // This is retired texture payload, not an assertion that the
            // native heap has already been released or its fence completed.
            let retired_bytes = if crate::tiles::virtual_streaming() {
                host.tiled.as_ref().map_or(host.bytes, |tiled| tiled.given_bytes())
            } else {
                host.bytes
            } + twin.as_ref().map_or(0, |twin| twin.colour.bytes);
            KINDS[3].fetch_add(retired_bytes, Relaxed);
            went += 1;
            bytes = bytes.saturating_add(retired_bytes);
            if first.is_none() {
                first = Some(at);
            }
            crate::host::retire((host, twin));
        }
    }
    SWEPT_US[0].fetch_add(1, Relaxed);
    SWEPT_US[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    SWEPT_US[2].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
}

/// Bounded completion-driven recovery of private/ordinary pairs. Never
/// evict the replacement or claim memory credit before native retirement.
/// Registry membership pins the guest object; all destruction is outside
/// the registry and generation locks.
#[cfg(windows)]
fn finish_ordinary_recoveries() {
    use std::sync::atomic::{AtomicUsize, Ordering::{Acquire, Relaxed}};
    if !SINGLE_NATIVE_ADMISSION { return; }
    const SCAN: usize = 512;
    const LIMIT: usize = 8;
    static FROM: AtomicUsize = AtomicUsize::new(0);
    let Ok(all) = TEXTURES.try_lock() else { return; };
    let mut candidates: [Option<TextureIdentityPin>; LIMIT] = std::array::from_fn(|_| None);
    let mut count = 0;
    let mut next = FROM.load(Relaxed);
    for &at in all.range(next..).take(SCAN) {
        next = at.saturating_add(1);
        let r = unsafe { &*(at as *const Resource) };
        let Ok(made) = r.host.made.try_lock() else { continue; };
        if made.as_ref().is_some_and(|(old, _)| old.single_native_private
            && old.single_native_fallback_requested.load(Acquire))
            && unsafe { object::try_add_live_ref(at as This) } {
            candidates[count] = Some(TextureIdentityPin(at));
            count += 1;
            if count == LIMIT { break; }
        }
    }
    if all.range(next..).next().is_none() { next = 0; }
    FROM.store(next, Relaxed);
    drop(all);
    for pin in candidates.into_iter().flatten() {
        let this = pin.resource();
        let r = resource(this);
        let Ok(mut made) = r.host.made.try_lock() else { continue; };
        let Ok(mut ordinary) = r.host.ordinary.try_lock() else { continue; };
        let retired = promote_ordinary(&mut made, &mut ordinary, |old, new|
            recovered_ordinary_pair(this, old, new, 0, crate::host::submissions().1).then_some(()));
        drop(ordinary);
        drop(made);
        if let Some((retired, ())) = retired { crate::host::retire(retired); }
    }
}

/// Whole-generation retirement still requires complete exclusion, unlike
/// the range-only eviction path below.
#[cfg(windows)]
fn sparse_demotion_eligible(aged: bool, ordinary_ready: bool, arc_owners: usize,
    native_owners: u32, tile_owners: usize, bytes: u64, limit: u64) -> bool {
    aged && ordinary_ready && arc_owners == 1 && native_owners == 1
        // HostTexture and its attached native destruction notice only.
        && tile_owners == 2 && bytes != 0 && bytes <= limit
}

/// Transfer the exact already-existing ordinary owner, without recreating
/// it, changing its serial or touching the ordinary staging cache.
#[cfg(windows)]
fn promote_ordinary<T, R>(made: &mut Option<T>, ordinary: &mut Option<T>,
    eligible: impl FnOnce(&T, &T) -> Option<R>) -> Option<(T, R)> {
    let charge = eligible(made.as_ref()?, ordinary.as_ref()?)?;
    let retired = made.replace(ordinary.take().expect("checked ordinary owner"))
        .expect("checked sparse owner");
    Some((retired, charge))
}

#[cfg(windows)]
fn try_sparse_pressure_demotion(this: This, r: &Resource, limit: u64) -> Option<(Made, u64)> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    let mut made = r.host.made.try_lock().ok()?;
    let mut ordinary = r.host.ordinary.try_lock().ok()?;
    let retired = promote_ordinary(&mut *made, &mut *ordinary, |(sparse, sparse_twin), (fallback, fallback_twin)| {
        let tiled = sparse.tiled.as_ref()?;
        if sparse_twin.is_some() || fallback_twin.is_some()
            || sparse.serial == fallback.serial || sparse.flags() & 0x7 != 0
            || sparse.host_written.load(Acquire) || has_alias_target(this)
            || sparse.ahead.load(Acquire) != crate::texture::ahead::DONE {
            return None;
        }
        let bytes = tiled.given_bytes();
        sparse_demotion_eligible(
            crate::host::long_ago(r.host.sparse_used.load(Relaxed), 2000, 8),
            ordinary_fallback_ready(fallback), std::sync::Arc::strong_count(sparse),
            crate::host::references(&sparse.texture), std::sync::Arc::strong_count(tiled),
            bytes, limit).then_some(bytes)
    });
    // A pending worker claim is intentionally NOT cleared here. Its
    // captured sparse serial no longer matches made, and its own RAII
    // cleanup releases the exact claim and guest lease. A concurrent
    // publisher must acquire made and revalidate the same identity.
    drop(ordinary);
    drop(made);
    retired
}

#[cfg(windows)]
#[test]
fn cpu_b82_pressure_demotion_preserves_exact_ordinary_owner_and_claim() {
    use std::sync::Arc;
    let eligible = |aged, ready, arc, native, tiles, bytes, limit|
        sparse_demotion_eligible(aged, ready, arc, native, tiles, bytes, limit);
    assert!(eligible(true, true, 1, 1, 2, 4, 4));
    assert!(!eligible(false, true, 1, 1, 2, 4, 4));
    assert!(!eligible(true, false, 1, 1, 2, 4, 4));
    assert!(!eligible(true, true, 2, 1, 2, 4, 4));
    assert!(!eligible(true, true, 1, 2, 2, 4, 4));
    assert!(!eligible(true, true, 1, 1, 3, 4, 4));
    assert!(!eligible(true, true, 1, 1, 2, 0, 4));
    assert!(!eligible(true, true, 1, 1, 2, 5, 4));
    let ordinary_owner = Arc::new((9u64, Arc::new("ordinary staging")));
    let mut ordinary = Some(ordinary_owner.clone());
    let mut made = Some(Arc::new((11u64, Arc::new("sparse source"))));
    let claim = SparseDemand {
        generations: SparseGenerations { current: 11, ordinary: 9 },
        requested: 2,
        required: true,
        single_native: false,
    };
    assert!(promote_ordinary(&mut made, &mut ordinary, |_, _| None::<u64>).is_none());
    assert_eq!(made.as_ref().unwrap().0, 11);
    assert!(Arc::ptr_eq(ordinary.as_ref().unwrap(), &ordinary_owner));
    let (retired, charge) = promote_ordinary(&mut made, &mut ordinary, |_, _| Some(4)).unwrap();
    assert_eq!((retired.0, charge), (11, 4));
    assert!(ordinary.is_none());
    assert!(Arc::ptr_eq(made.as_ref().unwrap(), &ordinary_owner));
    assert_eq!(*made.as_ref().unwrap().1, "ordinary staging");
    assert!(!sparse_candidate_generations(made.as_ref().unwrap().0, 9,
        Some(claim.generations.current), claim.generations.ordinary, true));
}

/// Only generations published by the private SRV path have range-only
/// native consumption. Never infer that guarantee from Arc counts.
#[cfg(windows)]
fn sparse_range_eviction_eligible(provenance: Option<u64>, ordinary: u64,
    exact_pair: bool, ordinary_ready: bool, read_only: bool) -> bool {
    ordinary != 0 && provenance == Some(ordinary) && exact_pair
        && ordinary_ready && read_only
}

#[cfg(windows)]
fn range_eviction_pair_ready(sparse: &Made, ordinary: &Made) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    let copy = &sparse.0;
    sparse_range_eviction_eligible(copy.sparse_fallback_serial, ordinary.0.serial,
        copy.tiled.is_some() && sparse.1.is_none() && ordinary.1.is_none()
            && copy.serial != ordinary.0.serial,
        ordinary_fallback_ready(&ordinary.0),
        copy.base == 0 && !copy.pooled && copy.flags() & 0xf == 0
            && !copy.host_written.load(Acquire)
            && copy.ahead.load(Acquire) == crate::texture::ahead::DONE
            && copy.sparse_source.is_some())
}

#[cfg(windows)]
#[test]
fn cpu_b85_live_sparse_eviction_requires_private_provenance_and_exact_pair() {
    assert!(sparse_range_eviction_eligible(Some(9), 9, true, true, true));
    assert!(!sparse_range_eviction_eligible(None, 9, true, true, true));
    assert!(!sparse_range_eviction_eligible(Some(9), 10, true, true, true));
    assert!(!sparse_range_eviction_eligible(Some(9), 9, false, true, true));
    assert!(!sparse_range_eviction_eligible(Some(9), 9, true, false, true));
    assert!(!sparse_range_eviction_eligible(Some(9), 9, true, true, false));
    assert!(!sparse_range_eviction_eligible(Some(0), 0, true, true, true));
}

/// At the serialized ordinary DIRECT submission boundary only. Private
/// sparse reads cannot acquire a sampling native identity without an exact
/// SampleablePin. Generic copy/resource/static access is ordinary-only.
/// The retained descriptor pins protect every mapped group a recording can
/// sample, while state/barrier/retirement owners need not pin unused groups.
/// Tiled::evict_active atomically excludes live pins, packed siblings,
/// writes, restore/reservation work and unproved source groups, and retains
/// retired leases through the exact mapping fence.
#[cfg(windows)]
pub(crate) fn evict_active_sparse() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    if !crate::tiles::wanted() || !crate::tiles::active_pressure() { return; }
    const SCAN: usize = 128;
    // The source proof may hash a full guest texture. Bound the number
    // of candidate captures on each submitting thread as well as bytes.
    const PROOFS: usize = 4;
    const LIMIT: u64 = 16 << 20;
    static FROM: AtomicUsize = AtomicUsize::new(0);
    // Demotion is optional pressure relief, not a budget credit. Throttle
    // to at most one extra generation in a four-frame/one-second window.
    static LAST_DEMOTION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let Ok(all) = TEXTURES.try_lock() else { return; };
    let from = FROM.load(Relaxed);
    let mut next = 0;
    // The sweep runs under pressure: bounded guest pins need no heap allocation.
    let mut candidates: [Option<TextureIdentityPin>; PROOFS] = std::array::from_fn(|_| None);
    let mut count = 0;
    for &at in all.range(from..).take(SCAN) {
        next = at.saturating_add(1);
        let r = unsafe { &*(at as *const Resource) };
        if !fills(&r.desc) { continue; }
        let Ok(made) = r.host.made.try_lock() else { continue; };
        if made.as_ref().is_some_and(|(copy, _)| copy.tiled.is_some()
            && copy.sparse_fallback_serial.is_some())
            && unsafe { object::try_add_live_ref(at as This) } {
            candidates[count] = Some(TextureIdentityPin(at));
            count += 1;
            if count == PROOFS { break; }
        }
    }
    if next == from || next == 0 || all.range(next..).next().is_none() { next = 0; }
    FROM.store(next, Relaxed);
    drop(all);
    let mut remaining = LIMIT;
    for pin in candidates.into_iter().flatten() {
        if remaining == 0 || !crate::tiles::active_pressure() { break; }
        let this = pin.0 as This;
        let r = resource(this);
        let last = LAST_DEMOTION.load(Relaxed);
        if (last == 0 || crate::host::long_ago(last, 1000, 4))
            && let Some((retired, bytes)) = try_sparse_pressure_demotion(this, r, remaining)
        {
            LAST_DEMOTION.store(crate::host::moment(), Relaxed);
            remaining = remaining.saturating_sub(bytes);
            // Only count the requested retirement toward this pass's cap.
            // Native/lease destruction and fence reclamation determine
            // actual available memory; never credit bytes here.
            crate::host::retire(retired);
            continue;
        }
        let Some((sparse, fallback)) = sparse_work_generations(r) else { continue; };
        if !range_eviction_pair_ready(&sparse, &fallback)
            || has_alias_target(this) {
            continue;
        }
        // Capture outside the identity lock: source validation may enter
        // descriptor/watch locks. Our clone and guest pin keep both owners
        // alive while no residency change is made.
        let Some(source) = crate::texture::capture_eviction_source(this, &sparse.0) else { continue; };
        let Ok(made) = r.host.made.try_lock() else { continue; };
        let Ok(ordinary) = r.host.ordinary.try_lock() else { continue; };
        if !made.as_ref().is_some_and(|(current, _)| std::sync::Arc::ptr_eq(current, &sparse.0))
            || !ordinary.as_ref().is_some_and(|(current, _)| std::sync::Arc::ptr_eq(current, &fallback.0))
            || has_alias_target(this)
            || !range_eviction_pair_ready(&sparse, &fallback) {
            continue;
        }
        let Some(tiled) = &sparse.0.tiled else { continue; };
        match tiled.evict_active(&sparse.0.texture, source, remaining) {
            crate::tiles::ActiveEviction::Queued { bytes, .. } => {
                remaining = remaining.saturating_sub(bytes);
                // The sparse snapshot owns its own geometry and coverage;
                // do not discard the independent ordinary staging cache.
            }
            crate::tiles::ActiveEviction::Refused => {}
            crate::tiles::ActiveEviction::Uncertain => {
                // The exact mapping flight quarantines issued leases.
                // No more pressure operations in this submission.
                break;
            }
        }
    }
}

/// The preferred mandatory victims are exact paired sparse owners.
/// A separate more restrictive policy below admits reconstructible sole
/// owners. Active worker claims protect either kind of candidate.
#[cfg(windows)]
fn required_pressure_victim(serial: u64, excluded: u64, paired: bool,
    idle: bool, raw_exposed: bool, claimed: bool) -> bool {
    serial != 0 && serial != excluded && paired && idle && !raw_exposed && !claimed
}

#[cfg(windows)]
#[test]
fn cpu_b91_required_pressure_excludes_target_unpaired_and_busy_owners() {
    assert!(required_pressure_victim(2, 1, true, true, false, false));
    assert!(!required_pressure_victim(1, 1, true, true, false, false));
    assert!(!required_pressure_victim(0, 1, true, true, false, false));
    assert!(!required_pressure_victim(2, 1, false, true, false, false));
    assert!(!required_pressure_victim(2, 1, true, false, false, false));
    assert!(!required_pressure_victim(2, 1, true, true, true, false));
    assert!(!required_pressure_victim(2, 1, true, true, false, true));
}

/// Self relief is distinct from choosing other victims: only the exact
/// sole owner of the required read can shrink, preserving its demand.
#[cfg(windows)]
fn self_pressure_eligible(exact: bool, sole: bool, ready: bool,
    fallback_requested: bool, claimed: bool, aliased: bool) -> bool {
    exact && sole && ready && !fallback_requested && !claimed && !aliased
}

#[cfg(windows)]
#[test]
fn cpu_b91_self_pressure_requires_exact_unclaimed_sole_owner() {
    assert!(self_pressure_eligible(true, true, true, false, false, false));
    assert!(!self_pressure_eligible(false, true, true, false, false, false));
    assert!(!self_pressure_eligible(true, false, true, false, false, false));
    assert!(!self_pressure_eligible(true, true, false, false, false, false));
    assert!(!self_pressure_eligible(true, true, true, true, false, false));
    assert!(!self_pressure_eligible(true, true, true, false, true, false));
    assert!(!self_pressure_eligible(true, true, true, false, false, true));
}

/// Issue a bounded unmap only after proving the target's existing
/// contents are reproducible. The settled token excludes older GPU
/// execution; the tile owner still protects all outstanding demand.
#[cfg(windows)]
fn issue_required_self_relief(this: This, target: &std::sync::Arc<HostTexture>,
    requested: u32, remaining: u64, proof: &crate::host::SettledPrivateSubmission<'_>)
    -> crate::tiles::ActiveEviction {
    use crate::tiles::ActiveEviction::*;
    use std::sync::atomic::Ordering::Acquire;
    let Some(tiled) = &target.tiled else { return Refused; };
    if requested == 0 || requested & !tiled.every_level() != 0
        || remaining == 0 { return Refused; }
    if tiled.restore_uncertain() {
        return Uncertain;
    }
    if !single_native_refresh_owner(this, target)
        || target.single_native_fallback_requested.load(Acquire) { return Refused; }
    // Source capture can enter descriptor/watch locks. No resource
    // generation or worker-claim lock may be held across this proof.
    let Some(source) = crate::texture::capture_eviction_source(this, target) else { return Refused; };
    let r = resource(this);
    let Ok(made) = r.host.made.try_lock() else { return Refused; };
    let Ok(ordinary) = r.host.ordinary.try_lock() else { return Refused; };
    let Ok(claim) = r.host.sparse_demand.try_lock() else { return Refused; };
    if tiled.restore_uncertain() {
        return Uncertain;
    }
    if !self_pressure_eligible(made.as_ref().is_some_and(|(current, twin)|
        twin.is_none() && std::sync::Arc::ptr_eq(current, target)),
        ordinary.is_none(), single_native_owner_ready(target),
        target.single_native_fallback_requested.load(Acquire),
        claim.is_some(), has_alias_target(this)) {
        return Refused;
    }
    // Non-waiting issue under exact resource/claim exclusion. The tile
    // permit protects requested, pinned, pending and coarsest groups.
    tiled.evict_required_self(&target.texture, source, requested, remaining, false, proof)
}

/// Unlike the target's own unused groups, unrelated sole-native victims
/// must be cold and must fit the whole-chain required restore contract.
/// The cost proof deliberately does not promise future physical room.
#[cfg(windows)]
fn sole_pressure_victim(serial: u64, excluded: u64, exact: bool, sole: bool,
    ready: bool, aged: bool, fallback_requested: bool, claimed: bool,
    aliased: bool, bounded: bool) -> bool {
    serial != 0 && serial != excluded && aged && bounded
        && self_pressure_eligible(exact, sole, ready, fallback_requested, claimed, aliased)
}

#[cfg(windows)]
#[test]
fn cpu_b95_sole_pressure_victim_requires_exact_cold_reconstructible_owner() {
    let eligible = |serial, exact, sole, ready, aged, fallback, claim, alias, bounded|
        sole_pressure_victim(serial, 1, exact, sole, ready, aged, fallback, claim, alias, bounded);
    assert!(eligible(2, true, true, true, true, false, false, false, true));
    assert!(!eligible(1, true, true, true, true, false, false, false, true));
    assert!(!eligible(2, false, true, true, true, false, false, false, true));
    assert!(!eligible(2, true, false, true, true, false, false, false, true));
    assert!(!eligible(2, true, true, false, true, false, false, false, true));
    assert!(!eligible(2, true, true, true, false, false, false, false, true));
    assert!(!eligible(2, true, true, true, true, true, false, false, true));
    assert!(!eligible(2, true, true, true, true, false, true, false, true));
    assert!(!eligible(2, true, true, true, true, false, false, true, true));
    assert!(!eligible(2, true, true, true, true, false, false, false, false));
}

/// Only called from the settled private occurrence, using either the
/// mandatory recovery allowance or the periodic pressure allowance.
#[cfg(windows)]
fn issue_required_sole_victim(this: This, excluded: u64, remaining: u64,
    proof: &crate::host::SettledPrivateSubmission<'_>, periodic: bool,
    whole_heap: bool) -> crate::tiles::ActiveEviction {
    use crate::tiles::ActiveEviction::*;
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    let r = resource(this);
    let copy = {
        let Ok(made) = r.host.made.try_lock() else { return Refused; };
        let Ok(ordinary) = r.host.ordinary.try_lock() else { return Refused; };
        let Ok(claim) = r.host.sparse_demand.try_lock() else { return Refused; };
        let Some((copy, twin)) = made.as_ref() else { return Refused; };
        if !sole_pressure_victim(copy.serial, excluded, twin.is_none(), ordinary.is_none(),
            single_native_owner_ready(copy),
            crate::host::long_ago(r.host.sparse_used.load(Relaxed), 5000, 16),
            copy.single_native_fallback_requested.load(Acquire), claim.is_some(),
            has_alias_target(this), true) { return Refused; }
        copy.clone()
    };
    let Some(tiled) = &copy.tiled else { return Refused; };
    if tiled.restore_uncertain() { return Refused; }
    // Source proof and full reconstruction geometry outside all
    // resource locks; the guest pin and exact native Arc remain live.
    if !crate::texture::ahead::sole_victim_reconstruction_bounded(&copy) { return Refused; }
    let Some(source) = crate::texture::capture_eviction_source(this, &copy) else { return Refused; };
    let Ok(made) = r.host.made.try_lock() else { return Refused; };
    let Ok(ordinary) = r.host.ordinary.try_lock() else { return Refused; };
    let Ok(claim) = r.host.sparse_demand.try_lock() else { return Refused; };
    if !sole_pressure_victim(copy.serial, excluded,
        made.as_ref().is_some_and(|(current, twin)| twin.is_none() && std::sync::Arc::ptr_eq(current, &copy)),
        ordinary.is_none(), single_native_owner_ready(&copy) && !tiled.restore_uncertain(),
        crate::host::long_ago(r.host.sparse_used.load(Relaxed), 5000, 16),
        copy.single_native_fallback_requested.load(Acquire), claim.is_some(),
        has_alias_target(this), true) { return Refused; }
    // No explicit demand from this occurrence on the unrelated victim.
    // Protect its coarsest logical level in addition to the tile owner's
    // coarsest completed group and all sampleable/pending reservations.
    let all = tiled.every_level();
    if all == 0 { return Refused; }
    let coarsest = 1 << (31 - all.leading_zeros());
    if periodic {
        tiled.evict_active_sole(&copy.texture, source, coarsest, remaining, proof)
    } else {
        tiled.evict_required_self(&copy.texture, source, coarsest, remaining, whole_heap, proof)
    }
}

/// Automatic pressure relief for cold sole owners. Reuse the exact
/// mandatory victim checks; never force a queue drain or speculate about
/// completed credit. Leave mandatory recovery its own allowance.
#[cfg(windows)]
pub(crate) fn evict_cold_sole_sparse(proof: &crate::host::SettledPrivateSubmission<'_>) -> bool {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    use crate::tiles::ActiveEviction::*;
    if !SINGLE_NATIVE_ADMISSION || !crate::tiles::sparse_policy_enabled()
        || !crate::tiles::active_pressure() { return true; }
    const SCAN: usize = 128;
    const PROOFS: usize = 2;
    static FROM: AtomicUsize = AtomicUsize::new(0);
    let Ok(all) = TEXTURES.try_lock() else { return true; };
    let from = FROM.load(Relaxed);
    let mut next = 0;
    let mut candidates: [Option<TextureIdentityPin>; PROOFS] = std::array::from_fn(|_| None);
    let mut count = 0;
    for &at in all.range(from..).take(SCAN) {
        next = at.saturating_add(1);
        let r = unsafe { &*(at as *const Resource) };
        if !fills(&r.desc) { continue; }
        let Ok(made) = r.host.made.try_lock() else { continue; };
        if !crate::host::long_ago(r.host.sparse_used.load(Relaxed), 5000, 16)
            || !made.as_ref().is_some_and(|(copy, twin)|
                twin.is_none() && single_native_owner_ready(copy)) { continue; }
        if unsafe { object::try_add_live_ref(at as This) } {
            candidates[count] = Some(TextureIdentityPin(at));
            count += 1;
            if count == PROOFS { break; }
        }
    }
    if next == 0 || next == from || all.range(next..).next().is_none() { next = 0; }
    FROM.store(next, Relaxed);
    drop(all);
    let mut remaining = 16 << 20;
    for pin in candidates.into_iter().flatten() {
        if remaining == 0 || !crate::tiles::active_pressure() { break; }
        match issue_required_sole_victim(pin.resource(), 0, remaining, proof, true, false) {
            Queued { bytes, .. } => remaining = remaining.saturating_sub(bytes),
            Refused => {}
            Uncertain => return false,
        }
    }
    true
}

/// Bounded mandatory pressure relief at an already-settled, serialized
/// private submission. This is a retry opportunity, NOT a reservation:
/// only landed tile returns count, and the caller must repeat the normal
/// exact capacity checks. Returning pool tiles does not prove capacity for
/// a separate committed ordinary allocation.
#[cfg(windows)]
pub(crate) fn relieve_required_pressure(resource: This, target: &std::sync::Arc<HostTexture>,
    requested: u32, bytes: u64,
    proof: &crate::host::SettledPrivateSubmission<'_>) -> crate::tiles::RequiredPressureRelief {
    relieve_required_pressure_inner(resource, target, Some(requested), bytes, proof)
}

/// None selects committed-fallback relief: never retire target groups,
/// and issue at most one exact victim retirement that may empty a heap.
#[cfg(windows)]
fn relieve_required_pressure_inner(resource: This, target: &std::sync::Arc<HostTexture>,
    requested: Option<u32>, bytes: u64,
    proof: &crate::host::SettledPrivateSubmission<'_>) -> crate::tiles::RequiredPressureRelief {
    use crate::tiles::RequiredPressureRelief::*;
    use std::sync::atomic::{AtomicUsize, Ordering::{Acquire, Relaxed}};
    if !SINGLE_NATIVE_ADMISSION || !crate::tiles::sparse_policy_enabled()
        || resource.is_null() || target.serial == 0 || requested == Some(0) || bytes == 0 { return Refused; }
    let Some(_identity) = pin_texture_identity_live(resource) else { return Refused; };
    let exclude_serial = target.serial;
    let Some(tiled) = &target.tiled else { return Refused; };
    if tiled.restore_uncertain() {
        return Uncertain;
    }
    if requested.is_some_and(|mask| mask & !tiled.every_level() != 0) || !single_native_refresh_owner(resource, target)
        || target.single_native_fallback_requested.load(Acquire) { return Refused; }
    const SCAN: usize = 256;
    const PROOFS: usize = 8;
    static FROM: AtomicUsize = AtomicUsize::new(0);
    let Some(mut allowance) = proof.claim_pressure_relief(bytes) else { return Refused; };
    let since = crate::tiles::retirement_credit();
    // Collect a previously issued, now landed return before evicting more.
    if requested.is_some() && crate::tiles::reclaim_required_retirements(since, std::time::Duration::ZERO) {
        return Reclaimed;
    }
    // Prefer reclaiming unneeded groups of the target itself, rather
    // than sacrificing another texture. Issued bytes are only a work
    // cap. Wait for this exact target's mapping to land before retry.
    let mut self_reclaimed = false;
    let mut wait_spent = std::time::Duration::ZERO;
    if let Some(requested) = requested {
    match issue_required_self_relief(resource, target, requested, allowance.remaining(), proof) {
        crate::tiles::ActiveEviction::Queued { bytes, receipt, .. } => {
            if !allowance.issued(bytes) { return Uncertain; }
            let Some(tiled) = &target.tiled else { return Uncertain; };
            let began = std::time::Instant::now();
            match tiled.reclaim_required_self(&receipt, std::time::Duration::from_millis(16)) {
                Reclaimed => self_reclaimed = true,
                // Never substitute unrelated reclaimed bytes for the
                // exact target's missing mapping completion proof.
                Refused => return Refused,
                Uncertain => return Uncertain,
            }
            wait_spent = began.elapsed();
        }
        crate::tiles::ActiveEviction::Refused => {}
        crate::tiles::ActiveEviction::Uncertain => {
            allowance.uncertain();
            return Uncertain;
        }
    }
    }
    if allowance.remaining() == 0 { return if self_reclaimed { Reclaimed } else { Refused }; }
    let Ok(all) = TEXTURES.try_lock() else {
        return if self_reclaimed { Reclaimed } else { Refused };
    };
    let from = FROM.load(Relaxed);
    let mut next = 0;
    // Bounded mandatory collection must not grow the process heap under
    // commitment exhaustion. Take at most the existing number of pins.
    let mut candidates: [Option<TextureIdentityPin>; PROOFS] = std::array::from_fn(|_| None);
    let mut sole_candidates: [Option<TextureIdentityPin>; PROOFS] = std::array::from_fn(|_| None);
    let mut paired_count = 0;
    let mut sole_count = 0;
    for &at in all.range(from..).take(SCAN) {
        next = at.saturating_add(1);
        if at == resource as usize { continue; }
        let r = unsafe { &*(at as *const Resource) };
        if !fills(&r.desc) { continue; }
        let Ok(made) = r.host.made.try_lock() else { continue; };
        let Ok(ordinary) = r.host.ordinary.try_lock() else { continue; };
        let Ok(claim) = r.host.sparse_demand.try_lock() else { continue; };
        if paired_count < PROOFS && made.as_ref().zip(ordinary.as_ref()).is_some_and(|(sparse, fallback)|
            required_pressure_victim(sparse.0.serial, exclude_serial,
                !sparse.0.single_native_private && range_eviction_pair_ready(sparse, fallback),
                crate::host::long_ago(r.host.sparse_used.load(Relaxed), 2000, 8),
                sparse.0.raw_exposed.load(Acquire), claim.is_some()))
            && unsafe { object::try_add_live_ref(at as This) } {
            candidates[paired_count] = Some(TextureIdentityPin(at));
            paired_count += 1;
        } else if sole_count < PROOFS && made.as_ref().is_some_and(|(copy, twin)|
            sole_pressure_victim(copy.serial, exclude_serial, twin.is_none(), ordinary.is_none(),
                single_native_owner_ready(copy),
                crate::host::long_ago(r.host.sparse_used.load(Relaxed), 5000, 16),
                copy.single_native_fallback_requested.load(Acquire), claim.is_some(), false, true))
            && unsafe { object::try_add_live_ref(at as This) } {
            sole_candidates[sole_count] = Some(TextureIdentityPin(at));
            sole_count += 1;
        }
        if paired_count == PROOFS && sole_count == PROOFS { break; }
    }
    if next == 0 || next == from || all.range(next..).next().is_none() { next = 0; }
    FROM.store(next, Relaxed);
    drop(all);
    let mut receipts: [Option<crate::tiles::RetirementReceipt>; PROOFS] =
        std::array::from_fn(|_| None);
    let mut receipt_count = 0;
    let mut proofs = 0;
    for pin in candidates.into_iter().flatten() {
        if allowance.remaining() == 0 || proofs == PROOFS || (requested.is_none() && receipt_count != 0) { break; }
        let this = pin.resource();
        let r = self::resource(this);
        let Some((sparse, fallback)) = sparse_work_generations(r) else { continue; };
        if sparse.0.serial == exclude_serial || sparse.0.single_native_private
            || !range_eviction_pair_ready(&sparse, &fallback) || has_alias_target(this) {
            continue;
        }
        // Hash the immutable source geometry outside every resource lock.
        proofs += 1;
        let Some(source) = crate::texture::capture_eviction_source(this, &sparse.0) else { continue; };
        let result = {
            let Ok(made) = r.host.made.try_lock() else { continue; };
            let Ok(ordinary) = r.host.ordinary.try_lock() else { continue; };
            let Ok(claim) = r.host.sparse_demand.try_lock() else { continue; };
            if !made.as_ref().is_some_and(|(current, twin)|
                twin.is_none() && std::sync::Arc::ptr_eq(current, &sparse.0))
                || !ordinary.as_ref().is_some_and(|(current, twin)|
                    twin.is_none() && std::sync::Arc::ptr_eq(current, &fallback.0))
                || !required_pressure_victim(sparse.0.serial, exclude_serial,
                    !sparse.0.single_native_private && range_eviction_pair_ready(&sparse, &fallback),
                    crate::host::long_ago(r.host.sparse_used.load(Relaxed), 2000, 8),
                    sparse.0.raw_exposed.load(Acquire), claim.is_some())
                || has_alias_target(this) { continue; }
            let Some(tiled) = &sparse.0.tiled else { continue; };
            // Non-waiting issue; the tile owner excludes every live read,
            // pending demand, write, reservation and inseparable sibling.
            tiled.evict_required_pressure(&sparse.0.texture, source, allowance.remaining(), requested.is_none(), proof)
        };
        match result {
            crate::tiles::ActiveEviction::Queued { bytes, receipt, .. } => {
                // Issued bytes limit work only, never grant allocation credit.
                if !allowance.issued(bytes) { return Uncertain; }
                receipts[receipt_count] = Some(receipt);
                receipt_count += 1;
            }
            crate::tiles::ActiveEviction::Refused => {}
            crate::tiles::ActiveEviction::Uncertain => {
                allowance.uncertain();
                return Uncertain;
            }
        }
    }
    for pin in sole_candidates.into_iter().flatten() {
        if allowance.remaining() == 0 || proofs == PROOFS || (requested.is_none() && receipt_count != 0) { break; }
        proofs += 1;
        match issue_required_sole_victim(pin.resource(), exclude_serial, allowance.remaining(), proof, false, requested.is_none()) {
            crate::tiles::ActiveEviction::Queued { bytes, receipt, .. } => {
                if !allowance.issued(bytes) { return Uncertain; }
                receipts[receipt_count] = Some(receipt);
                receipt_count += 1;
            }
            crate::tiles::ActiveEviction::Refused => {}
            crate::tiles::ActiveEviction::Uncertain => {
                allowance.uncertain();
                return Uncertain;
            }
        }
    }
    // No registry, resource, claim or tile lock spans the bounded wait.
    if receipt_count == 0 {
        return if self_reclaimed { Reclaimed } else { Refused };
    }
    crate::tiles::reclaim_required_receipts(&receipts[..receipt_count],
        std::time::Duration::from_millis(16).saturating_sub(wait_spent))
}

/// Since the start: looks of [`let_go_idle`], their microseconds, and the
/// longest one's.
#[cfg(windows)]
pub(crate) static SWEPT_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// For the memory line: the host copies the sweep never lets go
/// ([`let_go_idle`] takes only copies of textures the title fills that the
/// host never copied into), by what would say they are dead weight. A
/// count and the bytes (twins included) of: the copies the host renders to
/// or writes; of them, those whose title memory is not mapped now (its
/// first page); those nothing has used for 30 seconds and 60 frames and
/// that no list and no slot holds; those that are both; the copies of
/// textures the title fills that the host copied into; and, of the first,
/// the placed ones. Render-target copies grew from 2,319 MB at the world's
/// first frame to 3,075 MB 150 s later in run 197 and never shrank, while
/// 26,517 copies of filled textures were let go to stay under the card's
/// line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn targets_census() -> [u64; 12] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut c = [0u64; 12];
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, twin)) = made.as_ref() else {
            continue;
        };
        let copied_into = host.filled && crate::texture::host_wrote_exact(at, host);
        if host.filled && !copied_into {
            continue;
        }
        let bytes = host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
        let mut add = |i: usize| {
            c[i] += 1;
            c[i + 1] += bytes;
        };
        if copied_into {
            add(8);
            continue;
        }
        add(0);
        let placed = r.host.placed.load(Relaxed);
        // Its first page: what is there of a texture starts there.
        let unmapped = placed && !crate::texture::committed(r.data().cast_const(), 1);
        let idle = crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60)
            && std::sync::Arc::strong_count(host) == 1
            && crate::host::references(&host.texture) == 1;
        if unmapped {
            add(2);
        }
        if idle {
            add(4);
        }
        if unmapped && idle {
            add(6);
        }
        if placed {
            add(10);
        }
    }
    c
}

/// For the memory line: title textures with a host copy the host renders
/// to or writes and those copies' bytes (twins included); title textures
/// without a host copy and the bytes of title memory they are; host copies
/// of textures the title fills and their bytes; of all title textures,
/// the placed ones with a host copy; the bytes of the twins alone (the
/// layer's own: the console has no second texture for a depth texture
/// shaders write); and, of the host copies of placed textures the title
/// fills, the bytes of those whose title memory is not mapped any more and
/// of those a descriptor slot still shows (the card holds a texture the
/// title has given up for as long as a slot shows it). The last two are
/// estimates from every 16th such texture: asking Windows about the memory
/// of all 16,000 takes too long.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census() -> [u64; 10] {
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    let mut placed_filled = 0u64;
    let all = textures();
    for &at in all.iter() {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let ordinary = r.host.ordinary.lock().unwrap_or_else(|e| e.into_inner());
        let mut found = false;
        for (host, twin) in made.iter().chain(ordinary.iter()) {
            found = true;
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(std::sync::atomic::Ordering::Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
        }
        if !found {
            count[2] += 1;
            count[3] += footprint(&r.desc).map_or(0, |f| f.size);
        }
    }
    count
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for `texture`.
#[cfg(windows)]
fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: plain queries on a live resource and device.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

#[cfg(windows)]
impl HostTexture {
    pub(crate) fn ahead_bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    pub(crate) fn single_native_recovery(&self) -> bool {
        self.single_native_recovery
    }

    /// Raw borrowers have no immutable ownership token. Exclude these
    /// identities permanently from future one-native migration, and never
    /// let a lazy recovery's uninitialized native copy escape this way.
    pub(crate) fn raw_ordinary_borrow(&self) -> bool {
        use std::sync::atomic::Ordering::{Acquire, Release};
        if self.tiled.is_some() { return false; }
        if self.single_native_recovery {
            crate::texture::ahead::ordinary_landed(self);
            if !crate::texture::ahead::external_recovery_ready(self) {
                return false;
            }
        }
        // Publish the untracked-borrow exclusion before exposing the raw
        // object. Another borrower seeing true also sees this exclusion.
        if !self.raw_exposed.load(Acquire) && let Some(span) = &self.alias_span {
            span.escaped();
        }
        self.raw_exposed.store(true, Release);
        true
    }

    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32, pooled: bool,
        alias_span: Option<std::sync::Arc<alias_ownership::SpanOwner>>) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        let alias_span = alias_span.map(|owner| {
            let span = alias_ownership::SpanOwner::native(owner);
            if !span.attach(&texture) { span.escaped(); }
            span
        });
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes,
            filled: false,
            tiled: None,
            sparse_fallback_serial: None,
            single_native_private: false,
            single_native_fallback_requested: std::sync::atomic::AtomicBool::new(false),
            single_native_recovery: false,
            raw_exposed: std::sync::atomic::AtomicBool::new(false),
            sparse_source: None,
            base: 0,
            serial: SERIAL.fetch_add(1, Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            recovery_after: std::sync::atomic::AtomicU64::new(0),
            snapshot_after: std::sync::atomic::AtomicU64::new(0),
            ahead_committed: false,
            pooled,
            aliasing_done: std::sync::atomic::AtomicBool::new(false),
            host_written: std::sync::atomic::AtomicBool::new(false),
            host_written_generation: std::sync::atomic::AtomicU64::new(0),
            flags,
            alias_span,
        }
    }

    /// A texture made without memory of its own (`crate::tiles`): counted
    /// as a host texture of no bytes.
    fn new_tiled(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        tiled: std::sync::Arc<crate::tiles::Tiled>,
        alias_span: Option<std::sync::Arc<alias_ownership::SpanOwner>>,
    ) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a live texture.
        let flags = unsafe { texture.GetDesc() }.Flags.0 as u32;
        let alias_span = alias_span.map(|owner| {
            let span = alias_ownership::SpanOwner::native(owner);
            if !span.attach(&texture) { span.escaped(); }
            span
        });
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes: 0,
            filled: false,
            tiled: Some(tiled),
            sparse_fallback_serial: None,
            single_native_private: false,
            single_native_fallback_requested: std::sync::atomic::AtomicBool::new(false),
            single_native_recovery: false,
            raw_exposed: std::sync::atomic::AtomicBool::new(false),
            sparse_source: None,
            base: 0,
            serial: SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            recovery_after: std::sync::atomic::AtomicU64::new(0),
            snapshot_after: std::sync::atomic::AtomicU64::new(0),
            ahead_committed: false,
            pooled: false,
            aliasing_done: std::sync::atomic::AtomicBool::new(false),
            host_written: std::sync::atomic::AtomicBool::new(false),
            host_written_generation: std::sync::atomic::AtomicU64::new(0),
            flags,
            alias_span,
        }
    }
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    let (host, _) = hosted(this, true)?;
    if !host.raw_ordinary_borrow() { return None; }
    let before = host
        .state
        .swap(wanted, std::sync::atomic::Ordering::Relaxed);
    (before != wanted).then(|| (host.texture.as_raw(), before))
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    if !host.raw_ordinary_borrow() { return None; }
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Whether `this` is a valid title resource created by this runtime.
#[cfg(windows)]
pub(crate) fn is_resource(this: This) -> bool {
    let mut table = [0; size_of::<usize>()];
    crate::host::read_into(this.cast(), &mut table)
        && usize::from_ne_bytes(table) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// A title texture's host copy if it is made; not made here.
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// Reads only an already-published native identity without admitting it to
/// another consumer or waiting for an ahead worker.
#[cfg(windows)]
/// Generic lookup is ordinary-only. A native sparse read must acquire
/// a range lease through sparse_read_copy instead.
pub(crate) fn existing_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    existing_ordinary_copy(this)
}

/// The ordinary generation remains independently addressable while the
/// active generation is sparse. Ordinary descriptors and upload jobs must
/// use this identity rather than the sparse owner in `made`.
#[cfg(windows)]
pub(crate) fn existing_ordinary_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() || resource(this).desc.dimension == BUFFER {
        return None;
    }
    let r = resource(this);
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((copy, _)) = made.as_ref().filter(|(copy, _)| copy.tiled.is_none()) {
        return Some(copy.clone());
    }
    let ordinary = r.host.ordinary.lock().unwrap_or_else(|e| e.into_inner());
    ordinary.as_ref().map(|(copy, _)| copy.clone())
}

/// The sparse generation is published only as `made`; ordinary fallback
/// owners never satisfy a sparse descriptor lookup.
#[cfg(windows)]
fn existing_sparse_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() || resource(this).desc.dimension == BUFFER {
        return None;
    }
    let made = resource(this).host.made.lock().unwrap_or_else(|e| e.into_inner());
    made.as_ref().filter(|(copy, _)| copy.tiled.is_some()).map(|(copy, _)| copy.clone())
}

/// Checks identity in the generation selected by the expected copy's kind.
#[cfg(windows)]
pub(crate) fn is_current_copy(this: This, expected: &std::sync::Arc<HostTexture>) -> bool {
    let current = if expected.tiled.is_some() {
        existing_sparse_copy(this)
    } else {
        existing_ordinary_copy(this)
    };
    current.is_some_and(|current| std::sync::Arc::ptr_eq(&current, expected))
}

#[cfg(windows)]
pub(crate) fn existing_copy_for(this: This, expected: &std::sync::Arc<HostTexture>) -> Option<std::sync::Arc<HostTexture>> {
    is_current_copy(this, expected).then(|| expected.clone())
}

/// Snapshot descriptor identities without borrowing a freed guest wrapper
/// or releasing a guest reference under a descriptor slot lock. Lock order
/// is TEXTURES -> made -> ordinary, as for the ahead identity lookup.
#[cfg(windows)]
pub(crate) fn descriptor_generations(this: This) -> (Option<(u64, u32)>, Option<u64>) {
    with_descriptor_generations(this, |_, ordinary, sparse| (
        ordinary.map(|copy| (copy.serial, copy.base)),
        sparse.map(|copy| copy.serial),
    )).unwrap_or((None, None))
}

/// Read only small identity/status values while the registry protects the
/// guest storage. In particular, do not acquire and release a final guest
/// reference while a descriptor caller holds a slot lock.
#[cfg(windows)]
fn with_descriptor_generations<T>(
    this: This,
    read: impl FnOnce(&Resource, Option<&HostTexture>, Option<&HostTexture>) -> T,
) -> Option<T> {
    let all = textures();
    if !all.contains(&(this as usize)) {
        return None;
    }
    let r = resource(this);
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((copy, _)) = made.as_ref() {
        if copy.tiled.is_none() {
            return Some(read(r, Some(copy), None));
        }
        let ordinary = r.host.ordinary.lock().unwrap_or_else(|e| e.into_inner());
        return Some(read(r, ordinary.as_ref().map(|(copy, _)| copy.as_ref()), Some(copy)));
    }
    let ordinary = r.host.ordinary.lock().unwrap_or_else(|e| e.into_inner());
    Some(read(r, ordinary.as_ref().map(|(copy, _)| copy.as_ref()), None))
}

#[cfg(windows)]
pub(crate) fn descriptor_copy_current(this: This, expected: &HostTexture) -> bool {
    with_descriptor_generations(this, |_, ordinary, sparse| {
        let current = if expected.tiled.is_some() { sparse } else { ordinary };
        current.is_some_and(|copy| std::ptr::eq(copy, expected))
    }).unwrap_or(false)
}

#[cfg(windows)]
pub(crate) fn descriptor_ordinary_status(this: This) -> (bool, bool, Option<u32>) {
    use std::sync::atomic::Ordering::Acquire;
    with_descriptor_generations(this, |r, ordinary, _| {
        let recovering = r.host.ahead_recover.load(Acquire);
        let deferred = recovering || ordinary.is_some_and(crate::texture::ahead::publication_deferred);
        let strict = recovering || ordinary.is_some_and(|copy|
            crate::texture::ahead::requires_preparation(copy.ahead.load(Acquire)));
        (deferred, strict, ordinary.map(HostTexture::flags))
    }).unwrap_or((false, false, None))
}

#[cfg(windows)]
enum TextureBacking {
    Ordinary { independent: bool },
    RequiredFallback,
    Reserved,
}

/// A host texture with native layout and flags. Reserved textures
/// acquire backing tiles separately.
#[cfg(windows)]
fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    backing: TextureBacking,
) -> TextureAllocation {
    use windows::Win32::Graphics::Direct3D12::*;
    let reserved = matches!(backing, TextureBacking::Reserved);
    let pooled = matches!(backing, TextureBacking::Ordinary { independent: false });
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return Err(TextureAllocationFailure::Unsupported);
    }
    let host = crate::host::host().ok_or(TextureAllocationFailure::Unsupported)?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // A texture the title fills, whose every subresource is uploaded before
    // anything reads it: cut from a block (what the piece held before shows
    // in no texel).
    if pooled && fills(desc)
        && d.sample_count <= 1
        && clear_value.is_none()
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
        // SAFETY: the description has the host layout, as below.
        && let Some(t) = unsafe {
            crate::pool::texture(
                &host.device,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32),
            )
        }
    {
        crate::host::name(&t, || {
            format!("texture {}x{} f{} flags {:#x} (in a block)", d.width, d.height, d.format, d.flags)
        });
        return Ok((t, false, true));
    }
    let mut texture: Option<ID3D12Resource> = None;
    let made = if reserved {
        // The card's own layout of 64 KiB tiles, which a reserved texture
        // must have.
        d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
        // SAFETY: as below; a texture the title fills has no clear value.
        unsafe {
            host.device.CreateReservedResource(
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                None,
                &mut texture,
            )
        }
    } else {
        // SAFETY: the description has the host layout (checked size, same
        // fields); the out pointer is ours.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                // The same layout: format, then color or depth and stencil.
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                &mut texture,
            )
        }
    };
    if let Err(e) = &made {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, desc = ?d, reserved, "no host texture");
        return Err(TextureAllocationFailure::from_error(e));
    }
    if !reserved
        && made.is_ok()
        && let Some(t) = &texture
        && let Err((failure, e)) = crate::host::resident(&host.device, t)
            .map_err(|e| (TextureAllocationFailure::from_error(&e), e))
            .and_then(|()| {
                let result = if matches!(backing, TextureBacking::RequiredFallback) {
                    crate::host::mapped_for_required_texture(&host.device)
                } else {
                    crate::host::mapped(&host.device)
                };
                result.map_err(|e| (TextureAllocationFailure::from_probe_error(&e), e))
            })
    {
        if !pooled || crate::tiles::virtual_streaming() {
            crate::residency::allocation_error(&e);
        }
        tracing::warn!(error = %e, desc = ?d, "a host texture is not resident");
        return Err(failure);
    }
    if let Some(t) = &texture {
        crate::host::name(t, || {
            format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
        });
    }
    texture.map(|texture| (texture, !reserved, false)).ok_or(TextureAllocationFailure::Unavailable)
}

/// A host copy made without memory of its own (`crate::tiles`), as a
/// submission-time step of a list holds it.
#[cfg(windows)]
#[derive(Clone)]
pub(crate) struct OnDemand(std::sync::Arc<HostTexture>);

// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
#[cfg(windows)]
unsafe impl Send for OnDemand {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for OnDemand {}

#[cfg(windows)]
impl OnDemand {
    /// Bind mapping operations to the same native generation as the copy
    /// command. Never resolve another copy from the resource's address.
    pub(crate) fn from_copy(copy: &std::sync::Arc<HostTexture>) -> Option<Self> {
        copy.tiled.as_ref()?;
        Some(Self(copy.clone()))
    }

    pub(crate) fn matches_resource(&self, texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> bool {
        use windows::core::Interface;
        self.0.texture.as_raw() == texture.as_raw()
    }

    pub(crate) fn tiled(&self) -> Option<&crate::tiles::Tiled> {
        self.0.tiled.as_deref()
    }

    pub(crate) fn uploaded_checked(&self, held: u32, memory: u64) -> crate::tiles::RequiredMapping {
        use crate::tiles::RequiredMapping;
        let Some(tiled) = &self.0.tiled else { return RequiredMapping::Refused; };
        let result = tiled.uploaded_checked(&self.0.texture, held,
            room(crate::pool::sample_texture_budget(|| crate::host::host_made().and_then(|h| h.video_memory()))));
        match result {
            RequiredMapping::Ready { changed: true, .. } =>
                crate::descriptor::host::levels_changed_after(memory),
            RequiredMapping::Refused => {
                crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::descriptor::host::levels_waiting(memory);
            }
            _ => {}
        }
        result
    }

    /// [`crate::tiles::Tiled::uploaded`]; `memory`: where the texture's
    /// title memory starts (its slots are made again if the first level
    /// they may show changed).
    /// Held levels get tiles only while the card has room ([`room`]).
    /// Returns whether a level is still without its tiles: the caller
    /// records the upload again later.
    pub(crate) fn uploaded(&self, held: u32, memory: u64) -> bool {
        let Some(tiled) = &self.0.tiled else {
            return false;
        };
        let (changed, waiting) = tiled.uploaded(&self.0.texture, held, room(crate::pool::sample_texture_budget(|| crate::host::host().and_then(|h| h.video_memory()))));
        if changed {
            if crate::tiles::virtual_streaming() {
                crate::descriptor::host::levels_changed_after(memory);
            } else {
                crate::descriptor::host::levels_changed(memory);
            }
        }
        if waiting {
            crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        waiting
    }

    /// [`crate::tiles::Tiled::card_wrote`]; `memory` as above.
    pub(crate) fn card_wrote(&self, levels: u32, memory: u64) {
        if let Some(tiled) = &self.0.tiled
            && tiled.card_wrote(&self.0.texture, levels)
        {
            crate::descriptor::host::levels_changed(memory);
        }
    }
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// The native D3D subresources represented by a title texture. Unknown
/// layouts return `None`, so callers cannot publish a partial write as whole.
#[cfg(windows)]
pub(crate) fn texture_subresources(this: This) -> Option<u32> {
    let desc = resource(this).desc;
    let layout = texture_layout(&desc)?;
    let mips = layout.planes.first()?.layout.mips.len() as u32;
    let layers = if desc.dimension == TEXTURE_3D { 1 } else { u32::from(desc.depth_or_array_size) };
    mips.checked_mul(layers)?.checked_mul(layout.planes.len() as u32)
}

/// A deferred upload retains the actual committed or placed allocation,
/// without creating a cycle with the title COM wrapper. An externally
/// mapped address is not an owned allocation and cannot provide this lease.
#[cfg(windows)]
pub(crate) fn texture_heap_backing(this: This) -> Option<std::sync::Arc<Memory>> {
    if this.is_null() { return None; }
    let r = resource(this);
    if r.desc.dimension == BUFFER { return None; }
    match &r.backing {
        Backing::CommittedTexture(memory) => Some(memory.clone()),
        Backing::Placed { heap, .. } => {
            // SAFETY: the live placed resource owns a reference to this heap.
            Some(unsafe { &*heap.cast::<Heap>() }.memory.clone())
        }
        _ => None,
    }
}

/// Whether resource `this` lies in memory the title mapped itself (made at
/// an address): the only resource memory that can be unmapped while the
/// resource lives. A committed resource's memory and a heap's are ours,
/// allocated and zeroed whole when they were made.
pub(crate) fn at_title_address(this: This) -> bool {
    !this.is_null() && matches!(resource(this).backing, Backing::Address(_))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

#[cfg(windows)]
pub(crate) fn native_title_resource(this: This) -> bool {
    // The ordinary fallback must not probe extra resource pointers while
    // native allocation is disabled. Publication sets this bit before a
    // native resource can escape.
    native_title_used() && !this.is_null() && matches!(resource(this).backing, Backing::Native { .. })
}

/// Explicit shared buffer commands must keep their GPU command position.
/// Resolve a section resource by its live object, not a guessed address
/// alias. The native allocation case remains independent of the port.
#[cfg(windows)]
pub(crate) fn ordered_shared_buffer(this: This) -> bool {
    if native_title_resource(this) { return true; }
    if !crate::port::ordering() { return false; }
    let Some((base, len)) = buffer_bytes(this) else { return false; };
    len != 0 && crate::shadow::ordered_section_resource(this as usize, base as u64, base as u64, 1).is_some()
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            Backing::CommittedTexture(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (&*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
            #[cfg(windows)]
            Backing::Native { ref owner, offset } => unsafe { owner.data.add(offset) },
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = (state, clear);
    // Interface-only probes and failed creations are not live allocations.
    if !object::is(iid, &RESOURCE_IIDS) {
        return object::answer(RESOURCE, iid, None, out);
    }
    if out.is_null() {
        return crate::object::S_FALSE;
    }
    let mut resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        alias_span: None,
        #[cfg(windows)]
        host: Hosted {
            made: std::sync::Mutex::new(None),
            ordinary: std::sync::Mutex::new(None),
            native_published: std::sync::atomic::AtomicBool::new(false),
            sparse_demand: std::sync::Mutex::new(None),
            qualified_sparse: std::sync::Mutex::new(None),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            sparse_used: std::sync::atomic::AtomicU64::new(0),
            refused: std::sync::atomic::AtomicBool::new(false),
            retry_at: std::sync::atomic::AtomicU64::new(0),
            gone: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            wanted: std::sync::atomic::AtomicU32::new(u32::MAX),
            grown: std::sync::atomic::AtomicBool::new(false),
            ahead_recover: std::sync::atomic::AtomicBool::new(false),
        },
    });
    // Register before either texture/descriptor publication or buffer
    // registration. Expensive layout work is outside the ownership lock.
    #[cfg(windows)]
    if alias_ownership::enabled() {
        resource.alias_span = alias_ownership::track(resource.data() as u64,
            exact_alias_span_len(&resource.desc));
    }
    // The host copy waits for the texture's first use ([`Hosted`]).
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        crate::texback::replaced(resource.data() as usize);
        if !fills(&desc) {
            register_alias_target(at as This, &resource);
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    #[cfg(windows)]
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register_resource(
            at, resource.data() as u64, desc.width,
            matches!(resource.backing, Backing::Committed(_) | Backing::Native { .. }),
            match &resource.backing {
                Backing::Native { owner, .. } => Some(owner.clone()),
                _ => None,
            },
        );
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        if let Backing::Native { owner, .. } = &self.backing {
            // The primary pointer is only an identity while this exact
            // Resource lives. A later alias might reuse its Box address.
            // A destructor that already acquired a strong lease is not
            // affected by this removal.
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            let _ = owner.primary_resource.compare_exchange(
                address, 0, std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            );
        }
        // Out of the table of textures first: the sweep looks at the ones
        // in it, under its lock.
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            crate::texback::released(address);
            textures().remove(&address);
            if !fills(&self.desc) {
                let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                let at = self.data() as u64;
                if targets.get(&at).is_some_and(|entry| entry.owner == address) {
                    targets.remove(&at);
                }
            }
        }
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        if let Some((host, twin)) = self.host.ordinary.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        if desc.dimension == BUFFER {
            Backing::Committed(memory)
        } else {
            Backing::CommittedTexture(std::sync::Arc::new(memory))
        },
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    crate::calllog::note2(crate::calllog::CREATE_COMMITTED3, [u64::from(heap_flags), u64::from(_layout), u64::from(_castable_count)], 0, heap.cast(), size_of::<HeapProperties>(), desc.cast(), size_of::<ResourceDesc>());
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    crate::calllog::note(crate::calllog::CREATE_AT_ADDRESS, [address, u64::from(layout), 0, 0], 0, desc.cast(), size_of::<ResourceDesc>());
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 || (desc.dimension == BUFFER &&
        (desc.width == 0 || address.checked_add(desc.width).is_none())) {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    // A buffer allocated by the original title allocator may already be a
    // native host resource. Return the same resource through the ordinary
    // Resource object so descriptors, recording and lifetime code keep the
    // exact allocation identity. Unknown addresses keep the original path.
    if native_title_used() {
        // The original allocation's free cannot retire it between alias
        // classification and registration of this Resource. No other path
        // holds the shadow registry while acquiring this allocator lock.
        let mut buffers = native_title_buffers().lock().unwrap_or_else(|e| e.into_inner());
        let len = if desc.dimension == BUFFER { desc.width }
            else { footprint(&desc).map_or(1, |f| f.size.max(1)) };
        match native_title_buffer_at(&mut buffers, address as usize, len) {
            NativeRange::Owned(owner, offset) => {
                // This allocation interface has no texture-layout contract.
                // Never let a texture alias become an unowned CPU fallback.
                if desc.dimension != BUFFER { return E_INVALIDARG; }
                let pending_primary = !owner.constructed.load(std::sync::atomic::Ordering::Acquire);
                if pending_primary && (offset != 0 || len != owner.primary_width || layout != u32::MAX || out as usize != owner.primary_out
                    || owner.primary_resource.load(std::sync::atomic::Ordering::Acquire) != 0)
                {
                    return E_INVALIDARG;
                }
                let result = hand_out_resource(
                    desc,
                    // Keep the guest-visible heap properties identical to the
                    // original default-memory XMem allocation. CUSTOM/WRITE_BACK
                    // is only the private host backing used by D3D12.
                    DEFAULT,
                    0,
                    Backing::Native { owner: owner.clone(), offset },
                    COMMON,
                    clear,
                    iid,
                    out,
                );
                if pending_primary && result == S_OK && !out.is_null() {
                    // SAFETY: successful hand_out_resource wrote one Resource
                    // to the caller's output. No reference is transferred here.
                    let primary = unsafe { out.read() } as usize;
                    let _ = owner.primary_resource.compare_exchange(
                        0, primary, std::sync::atomic::Ordering::AcqRel,
                        std::sync::atomic::Ordering::Acquire,
                    );
                }
                return result;
            }
            NativeRange::Conflict => return E_INVALIDARG,
            NativeRange::Unknown => {}
        }
    }
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use.
#[cfg(windows)]
static PLACED_TEXTURES: std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. Diagnostics builds
/// only: nothing outside `copystat` (itself diagnostics-only) consumes
/// [`placed_filler_twins`], so a build without that feature carries
/// neither this set nor its own mutex, nor the per-call tracking in
/// [`texture_at`] that would otherwise take it on every placed-texture
/// lookup, hit or not.
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]). Diagnostics builds
/// only; see [`PLACED_RAW`].
#[cfg(all(windows, feature = "diagnostics"))]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`].
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Width, height and format of texture `this` (`None` for a buffer), for
/// `crate::texback`'s kinds.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1)
        .then_some((r.desc.width, r.desc.height, r.desc.format))
}

/// Texture `this`'s console layout (one plane), where it lies in title
/// memory and the bytes that layout takes, for `crate::texback`; `None` for
/// a buffer or a texture with planes.
#[cfg(windows)]
pub(crate) fn title_texture(this: This) -> Option<(victory_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [plane] = &t.planes[..] else {
        return None;
    };
    Some((plane.layout.clone(), r.data() as usize, t.size as usize))
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

#[cfg(windows)]
fn placed_filler() -> bool {
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILLER").is_some_and(|v| v == "1"))
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing, which must not count as a use).
#[cfg(windows)]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    if !placed_filler() {
        key[1] = 0;
        key[13] = 0;
    }
    let map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    let found = map.get(&(address, key))?;
    Some(*found as This)
}

/// From which level on the title texture's host copy was filled, and from
/// which bytes (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_held(resource: This) -> Option<(u32, crate::texture::Digest)> {
    *made_copy(resource)?.holds.lock().unwrap_or_else(|e| e.into_inner())
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    // This is a texture-layout cache, not a native buffer lease. The
    // constructor rejects buffer-backed texture aliases, so its cache-hit
    // path must obey the same contract before returning an old Resource.
    if native_title_used() {
        let size = placed_bytes(desc).unwrap_or(1);
        if !matches!(native_title_lease(address, size), NativeRange::Unknown) {
            return None;
        }
    }
    // Words 1 and 13 of the description are the filler of its layout
    // (after the dimension, and at the end): the title leaves there what
    // its stack held, and two views of one texture that differed only in
    // them each got a resource and a host copy of their own, on a card
    // that fills at world entry. They are not part of what a texture is.
    // `VICTORY_PLACED_FILLER=1`: kept in the key, as before.
    // Only the diagnostics-only filler-twins tracking below reads `raw`;
    // the functional cache key is `key` alone.
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let mut key = *desc;
    if !placed_filler() {
        key[1] = 0;
        key[13] = 0;
    }
    let desc = &key;
    let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`). Diagnostics builds only: without
    // that feature this whole block -- its mutex, its set, and its O(seen
    // so far at this address) scan on every new raw description -- does
    // not exist, not just "does nothing"; see `PLACED_RAW`.
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    if let Some(&r) = map.get(&(address, *desc)) {
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), out as usize);
    crate::texture::placed_in_host_written(address, desc);
    placed_inside_target(address, out);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
pub(crate) extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "system" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = match &r.backing {
        #[cfg(windows)]
        // The title sees its original console GPU address (the remapped
        // alias), not the host D3D12 GPU VA used by Shadow's native views.
        Backing::Native { owner, offset } => (owner.mapped + offset) as u64,
        _ => r.data() as u64,
    };
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::CommittedTexture(ref m) => format!("committed texture, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
            #[cfg(windows)]
            Backing::Native { .. } => "native mapped title buffer".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

#[cfg(all(test, windows))]
pub(crate) fn test_address_buffer(address: usize, width: u64) -> This {
    let template = test_buffer(width);
    let desc = resource(template).desc;
    assert_eq!(resource_release(template), 0);
    let mut out = std::ptr::null();
    assert_eq!(create_at_address(std::ptr::null(), address as u64, &desc, 0,
        std::ptr::null(), &RESOURCE_IIDS[0], &mut out), S_OK);
    out
}

#[cfg(all(test, windows))]
pub(crate) fn test_native_recording_buffer() -> (usize, This, std::sync::Weak<()>) {
    let (cpu, notice, lifetime) = crate::port::native_title_cpu_fixture();
    let mut primary: This = std::ptr::null();
    let desc = ResourceDesc {
        dimension: BUFFER, alignment: 0, width: 256, height: 1,
        depth_or_array_size: 1, mip_levels: 1, format: 0,
        sample_count: 1, sample_quality: 0, layout: 1, flags: 0,
    };
    let ticket = publish_native_title_buffer(
        NativeHostBacking::CpuNotice { _notice: notice }, cpu, cpu, 0x100000,
        512, 65536, lifetime.clone(), 2, (&raw mut primary) as usize, 256,
    ).unwrap();
    assert_eq!(create_at_address(std::ptr::null(), cpu as u64, &desc, u32::MAX,
        std::ptr::null(), &RESOURCE_IIDS[0], &raw mut primary), S_OK);
    assert!(ticket.commit(cpu, primary as usize, 256));
    (cpu, primary, lifetime)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn native_upload_rows36_exact_source_box_volume_and_padding() {
        use windows::Win32::Graphics::{Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT, Dxgi::Common::DXGI_FORMAT};
        let title = PlacedFootprint { offset: 13, format: 28, width: 8, height: 5, depth: 3, row_pitch: 40 };
        let dest = D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT(28), Width: 10, Height: 10, Depth: 4, RowPitch: 256 };
        let region = Some([2,1,1,5,3,3]);
        let (packed,plan) = title.native_upload_rows(&dest,10,40,[1,2,0],region,false).unwrap();
        assert_eq!((packed.offset,packed.row_pitch,plan.span,plan.size),(0,256,592,3840));
        let ranges=plan.ranges().collect::<Vec<_>>();
        assert_eq!(ranges,[(248,1544,12),(288,1800,12),(448,2824,12),(488,3080,12)]);
        let mut src=vec![0x11;plan.span as usize];
        let mut scratch=vec![0x55;plan.size as usize];
        for &(at,to,len) in &ranges {
            src[at as usize..(at+len) as usize].fill(0x22);
            scratch[to as usize..(to+len) as usize].copy_from_slice(&src[at as usize..(at+len) as usize]);
        }
        for (i,v) in scratch.into_iter().enumerate() {
            let copied=ranges.iter().any(|&(_,to,len)|(to..to+len).contains(&(i as u64)));
            assert_eq!(v,if copied{0x22}else{0x55});
        }
        assert!(title.native_upload_rows(&dest,10,40,[8,2,0],region,false).is_none());
        assert!(title.native_upload_rows(&dest,10,40,[1,2,3],region,false).is_none());
        assert!(title.native_upload_rows(&dest,10,39,[1,2,0],region,false).is_none());
        assert!(title.native_upload_rows(&dest,10,40,[1,2,0],region,true).is_none());
        assert!(PlacedFootprint { row_pitch: 31, ..title }.native_upload_rows(&dest,10,40,[0;3],None,false).is_none());
        assert!(PlacedFootprint { height:u32::MAX,depth:u32::MAX,row_pitch:u32::MAX,..title }.bytes().is_none());
    }

    #[cfg(windows)]
    #[test]
    fn native_upload_rows36_block_edges_and_whole_plane() {
        use windows::Win32::Graphics::{Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT, Dxgi::Common::DXGI_FORMAT};
        let title=PlacedFootprint { offset: 512,format:71,width:7,height:7,depth:1,row_pitch:256 };
        let dest=D3D12_SUBRESOURCE_FOOTPRINT {Format:DXGI_FORMAT(71),Width:7,Height:7,Depth:1,RowPitch:256};
        let (_,p)=title.native_upload_rows(&dest,2,16,[4,4,0],Some([4,4,0,7,7,1]),false).unwrap();
        assert_eq!(p.ranges().collect::<Vec<_>>(),[(264,264,8)]);
        assert!(title.native_upload_rows(&dest,2,16,[0;3],Some([4,4,0,7,7,1]),false).is_none());
        assert!(title.native_upload_rows(&dest,2,16,[4,4,0],Some([1,1,0,5,5,1]),false).is_none());
        let (_,p)=title.native_upload_rows(&dest,2,16,[0;3],None,true).unwrap();
        assert_eq!(p.ranges().collect::<Vec<_>>(),[(0,0,16),(256,256,16)]);
        assert!(title.native_upload_rows(&dest,2,16,[0;3],Some([0,0,0,7,7,1]),true).is_none());
    }

    #[cfg(windows)]
    #[test]
    fn native_readback_full_shape_and_checked_host_extent() {
        use windows::Win32::Graphics::{Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT, Dxgi::Common::DXGI_FORMAT};
        let title = PlacedFootprint { offset: 512, format: 28, width: 20, height: 3, depth: 1, row_pitch: 96 };
        let host = D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT(28), Width: 20, Height: 3, Depth: 1, RowPitch: 256 };
        assert!(title.matches_host_shape(&host));
        assert_eq!(title.host_rows().unwrap().1, [768, 80, 3, 96]);
        assert!(!title.matches_host_shape(&D3D12_SUBRESOURCE_FOOTPRINT { Width: 19, ..host }));
        assert!(!title.matches_host_shape(&D3D12_SUBRESOURCE_FOOTPRINT { Height: 2, ..host }));
        assert!(!title.matches_host_shape(&D3D12_SUBRESOURCE_FOOTPRINT { Depth: 2, ..host }));
        assert!(!title.matches_host_shape(&D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT(29), ..host }));
        let oversized = PlacedFootprint { height: u32::MAX, depth: u32::MAX, ..title };
        assert!(oversized.host_rows().is_none());
    }

    #[cfg(windows)]
    #[test]
    fn native_readback_partial_volume_rows_match_written_bytes_only() {
        use windows::Win32::Graphics::{Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT, Dxgi::Common::DXGI_FORMAT};
        let title = PlacedFootprint { offset: 512, format: 28, width: 8, height: 5, depth: 3, row_pitch: 40 };
        let source = D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT(28), Width: 10, Height: 10, Depth: 4, RowPitch: 256 };
        let region = Some([2, 4, 0, 5, 6, 2]);
        let (_, plan) = title.native_readback_rows(&source, 10, 40, [1, 2, 1], region, false).unwrap();
        assert_eq!(plan.span, 592);
        assert_eq!(plan.size, 3840);
        let ranges = plan.ranges().collect::<Vec<_>>();
        assert_eq!(ranges, [(284, 1796, 12), (324, 2052, 12), (484, 3076, 12), (524, 3332, 12)]);
        // Model the actual row loop. No untouched texels or row/slice padding land.
        let mut dst = vec![0x55; plan.span as usize];
        let mut scratch = vec![0xee; plan.size as usize];
        for &(at, from, len) in &ranges {
            scratch[from as usize..(from+len) as usize].fill(0x33);
            dst[at as usize..(at+len) as usize].copy_from_slice(&scratch[from as usize..(from+len) as usize]);
        }
        for (i, value) in dst.into_iter().enumerate() {
            let written = ranges.iter().any(|&(at, _, len)| (at..at+len).contains(&(i as u64)));
            assert_eq!(value, if written { 0x33 } else { 0x55 });
        }
        assert!(title.native_readback_rows(&source, 10, 40, [6, 2, 1], region, false).is_none());
        assert!(title.native_readback_rows(&source, 10, 40, [1, 2, 2], region, false).is_none());
        assert!(title.native_readback_rows(&source, 10, 39, [1, 2, 1], region, false).is_none());
        assert!(title.native_readback_rows(&source, 10, 40, [1, 2, 1], region, true).is_none());
        assert!(title.native_readback_rows(&source, 10, 40, [0; 3], Some([0, 0, 0, 11, 1, 1]), false).is_none());
    }

    #[cfg(windows)]
    #[test]
    fn native_readback_block_edges_and_full_plane_admission() {
        use windows::Win32::Graphics::{Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT, Dxgi::Common::DXGI_FORMAT};
        let title = PlacedFootprint { offset: 0, format: 71, width: 7, height: 7, depth: 1, row_pitch: 24 };
        let source = D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT(71), Width: 7, Height: 7, Depth: 1, RowPitch: 256 };
        let (_, plan) = title.native_readback_rows(&source, 2, 16, [4, 4, 0], Some([4, 4, 0, 7, 7, 1]), false).unwrap();
        assert_eq!(plan.ranges().collect::<Vec<_>>(), [(32, 264, 8)]);
        assert!(title.native_readback_rows(&source, 2, 16, [0, 0, 0], Some([4, 4, 0, 7, 7, 1]), false).is_none());
        assert!(title.native_readback_rows(&source, 2, 16, [1, 0, 0], Some([0, 0, 0, 4, 4, 1]), false).is_none());
        let (_, full) = title.native_readback_rows(&source, 2, 16, [0; 3], None, true).unwrap();
        assert_eq!(full.ranges().collect::<Vec<_>>(), [(0, 0, 16), (24, 256, 16)]);
        assert!(title.native_readback_rows(&source, 2, 16, [0; 3], Some([0, 0, 0, 7, 7, 1]), true).is_none());
        assert!(PlacedFootprint { row_pitch: 15, ..title }.native_readback_rows(&source, 2, 16, [0; 3], None, false).is_none());
    }

    #[test]
    fn native_title_guest_bounds_and_range_admission() {
        let base = 1u64 << 32;
        let end = 1u64 << 40;
        assert_eq!(native_title_guest_range(base, 256, 128, 0, 0, 0), Some(base));
        assert_eq!(native_title_guest_range(end - 256, 256, 128, 0, 0, 0), Some(end - 256));
        assert_eq!(native_title_guest_range(base, 256, 128, base, 256, base), Some(base));
        for (cpu, size, align, remap, extent, gpu) in [
            (0, 256, 128, 0, 0, 0),
            (base, 0, 128, 0, 0, 0),
            (base + 1, 256, 128, 0, 0, 0),
            (end - 128, 256, 128, 0, 0, 0),
            (u64::MAX - 127, 256, 128, 0, 0, 0),
            (base, 256, 128, base + 128, 256, base + 128),
            (base, 256, 128, base, 256, base + 256),
            (base, 256, 128, u64::MAX - 10, 20, 0),
        ] {
            assert_eq!(native_title_guest_range(cpu, size, align, remap, extent, gpu), None);
        }
    }

    #[test]
    fn native_title_view33_exact_interior_and_padding_ownership() {
        use std::sync::Arc;
        // logical size differs from the actual mapped resource width.
        let a = Arc::new((0x1000usize, 0x180u64, 0x200u64));
        let b = Arc::new((0x1200usize, 0x100u64, 0x100u64));
        let mut buffers = std::collections::HashMap::from([
            (a.0, a.clone()), (b.0, b.clone()), (0x8000, a.clone()),
        ]);
        let select = |address, len| native_title_range(&buffers, address, len, |o| *o);
        let NativeRange::Owned(view, bias) = select(0x1080, 0x100) else { panic!("interior view lost"); };
        assert!(Arc::ptr_eq(&view, &a));
        assert_eq!(bias, 0x80);
        assert!(matches!(select(0x1000, 0x180), NativeRange::Owned(_, 0)));
        assert!(matches!(select(0x1180, 1), NativeRange::Conflict)); // padding
        assert!(matches!(select(0x117f, 2), NativeRange::Conflict));
        assert!(matches!(select(0x0fff, 2), NativeRange::Conflict));
        assert!(matches!(select(0x11ff, 2), NativeRange::Conflict));
        assert!(matches!(select(0x1200, 0x100), NativeRange::Owned(_, 0)));
        assert!(matches!(select(0x1300, 1), NativeRange::Unknown));
        assert!(matches!(select(0x1000, 0), NativeRange::Conflict));
        assert!(matches!(select(usize::MAX, 2), NativeRange::Conflict));
        let weak = Arc::downgrade(&a);
        buffers.clear();
        drop(a);
        assert!(weak.upgrade().is_some()); // resource alias survives logical free
        drop(view);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn native_title_deferred_ranges_hold_all_intersecting_owners() {
        use std::sync::Arc;
        let mut buffers = std::collections::HashMap::new();
        let a = Arc::new((100usize, 64u64));
        let b = Arc::new((164usize, 64u64));
        let c = Arc::new((228usize, 64u64));
        for owner in [&a, &b, &c] {
            buffers.insert(owner.0, owner.clone());
        }
        buffers.insert(1000, a.clone()); // registry alias, not another owner
        let select = |address, len| {
            native_title_intersecting_owners(&buffers, address, len, |owner| *owner)
        };
        let held = select(99, 129);
        assert_eq!(held.len(), 2);
        assert!(held.iter().any(|o| Arc::ptr_eq(o, &a)));
        assert!(held.iter().any(|o| Arc::ptr_eq(o, &b)));
        assert!(!held.iter().any(|o| Arc::ptr_eq(o, &c)));
        assert_eq!(select(164, 64).len(), 1);
        assert_eq!(select(163, 2).len(), 2);
        assert!(select(292, 1).is_empty());
        assert!(select(100, 0).is_empty());
        assert!(select(usize::MAX, 2).is_empty());
        let weak_a = Arc::downgrade(&a);
        let weak_b = Arc::downgrade(&b);
        buffers.clear();
        drop(a);
        drop(b);
        assert!(weak_a.upgrade().is_some() && weak_b.upgrade().is_some());
        drop(held);
        assert!(weak_a.upgrade().is_none() && weak_b.upgrade().is_none());
    }

    #[test]
    fn native_title_allocation_is_opt_in_and_bounded() {
        assert!(!native_title_admission_ready());
        assert!(native_title_request_ok(4096, 16, true));
        assert!(native_title_request_ok(4097, 128, true));
        assert!(native_title_request_ok(32 << 20, 128, true));
        assert!(!native_title_request_ok(4096, 16, false));
        assert!(!native_title_request_ok(0, 16, true));
        assert!(!native_title_request_ok((32 << 20) + 1, 16, true));
        assert!(!native_title_request_ok(4096, 0, true));
        assert!(!native_title_request_ok(4096, 1, true));
        assert!(!native_title_request_ok(4096, 24, true));
        assert!(!native_title_request_ok(4096, 256, true));
    }

    #[test]
    fn native_title_alias_matches_the_title_remap_window() {
        let (cpu, size, gpu) = (0x1000u64, 0x2000u64, 0x8000u64);
        assert_eq!(native_title_alias(cpu, cpu, size, gpu), gpu);
        assert_eq!(
            native_title_alias(cpu + size - 1, cpu, size, gpu),
            gpu + size - 1
        );
        assert_eq!(native_title_alias(cpu + size, cpu, size, gpu), cpu + size);
        assert_eq!(native_title_alias(cpu - 1, cpu, size, gpu), cpu - 1);
        assert_eq!(native_title_alias(cpu + 32, 0, size, gpu), gpu + cpu + 32);
        assert_eq!(native_title_alias(cpu + 32, cpu, size, 0), 32);
        assert_eq!(
            native_title_alias(u64::MAX - 7, u64::MAX - 15, 0x40, gpu),
            u64::MAX - 7,
            "wrapped remap end is compared as in the title"
        );
        assert_eq!(native_title_alias(cpu + 32, cpu, size, u64::MAX - 8), 23);
    }

    #[test]
    fn native_title_release_removes_both_addresses_but_keeps_live_owners() {
        struct AliasOwner {
            cpu: usize,
            mapped: usize,
        }

        for release_address in [0x1000usize, 0x8000usize] {
            let mut buffers = std::collections::HashMap::new();
            let owner = std::sync::Arc::new(AliasOwner {
                cpu: 0x1000,
                mapped: 0x8000,
            });
            let resource_or_list_owner = owner.clone();
            buffers.insert(owner.cpu, owner.clone());
            buffers.insert(owner.mapped, owner.clone());
            drop(owner);

            assert!(remove_native_title_aliases(&mut buffers, release_address, |owner| {
                (owner.cpu, owner.mapped)
            }));
            assert!(buffers.is_empty());
            // Removing the allocator registry must not unmap a resource that
            // a Resource, Shadow or recorded list still owns.
            assert_eq!(std::sync::Arc::strong_count(&resource_or_list_owner), 1);
        }
    }

    #[test]
    fn native_title_release_does_not_claim_an_unknown_pointer() {
        struct AliasOwner {
            cpu: usize,
            mapped: usize,
        }
        let owner = std::sync::Arc::new(AliasOwner {
            cpu: 0x1000,
            mapped: 0x8000,
        });
        let mut buffers = std::collections::HashMap::new();
        buffers.insert(owner.cpu, owner.clone());
        buffers.insert(owner.mapped, owner);
        assert!(!remove_native_title_aliases(&mut buffers, 0x9000, |owner| {
            (owner.cpu, owner.mapped)
        }));
        assert_eq!(buffers.len(), 2);
    }

    #[test]
    fn native_title_free_route_rejects_interior_padding_wrong_class_and_retired() {
        use NativeTitleFree::*;
        let mut live = std::collections::HashMap::new();
        let allocation = std::sync::Arc::new((0x1000usize, 0x80u64, 0x100u64));
        let mapping = std::sync::Arc::new(());
        let mut retired = Vec::new();
        live.insert(0x1000, allocation.clone());
        let route = |live: &_, retired: &mut _, class, at| native_free_route(live, retired, class, at, |o| *o);
        assert_eq!(route(&live, &mut retired, 2, 0x1000), Released);
        assert_eq!(route(&live, &mut retired, 3, 0x1000), Released);
        assert_eq!(route(&live, &mut retired, 0x1234_0006, 0x1000), Released);
        assert_eq!(route(&live, &mut retired, 0xabcd_00ff, 0x1000), Released);
        assert_eq!(route(&live, &mut retired, 0x1234_0005, 0x1000), InvalidNative);
        assert_eq!(unowned_destructor_route(route(&live, &mut retired, 6, 0x1000)), InvalidNative);
        assert_eq!(unowned_destructor_route(route(&live, &mut retired, 6, 0x2000)), Original);
        assert_eq!(route(&live, &mut retired, 1, 0x1000), InvalidNative);
        assert_eq!(route(&live, &mut retired, 2, 0x1010), InvalidNative);
        assert_eq!(route(&live, &mut retired, 2, 0x1080), InvalidNative);
        assert_eq!(route(&live, &mut retired, 2, 0x1100), Original);
        assert_eq!(route(&live, &mut retired, 2, 0), Original);
        assert_eq!(route(&live, &mut retired, 2, usize::MAX), Original);
        assert!(remove_native_title_aliases(&mut live, 0x1000, |o| (o.0, o.0)));
        retired.push(RetiredNativeRange { cpu: 0x1000, physical: 0x100, lifetime: std::sync::Arc::downgrade(&mapping) });
        // A descriptor retains the mapping even after the Rust owner drops.
        drop(allocation);
        assert_eq!(route(&live, &mut retired, 3, 0x1000), InvalidNative);
        assert_eq!(route(&live, &mut retired, 3, 0x10ff), InvalidNative);
        assert!(retired_native_overlap(&mut retired, 0x0ff0, 32));
        assert!(!retired_native_overlap(&mut retired, 0x1100, 16));
        drop(mapping);
        assert_eq!(route(&live, &mut retired, 2, 0x1000), Original);
        assert!(retired.is_empty());
    }

    #[test]
    fn native_title_alias_free_is_transactional_on_conflicting_identity() {
        let mut live = std::collections::HashMap::new();
        let first = std::sync::Arc::new((0x1000, 0x2000));
        let other = std::sync::Arc::new((0x2000, 0x2000));
        live.insert(0x1000, first.clone());
        live.insert(0x2000, other.clone());
        assert!(!remove_native_title_aliases(&mut live, 0x1000, |o| *o));
        assert!(std::sync::Arc::ptr_eq(&live[&0x1000], &first));
        assert!(std::sync::Arc::ptr_eq(&live[&0x2000], &other));
    }

    #[test]
    fn native_title_lease_linearizes_with_free_and_constructor_rollback() {
        use std::sync::{Arc, Barrier, Mutex};
        use std::sync::atomic::{AtomicBool, Ordering};
        struct Allocation {
            generation: u64,
            mapping: Arc<()>,
            ready: AtomicBool,
        }
        fn lease(registry: &mut NativeRegistry<Allocation>) -> NativeRange<Allocation> {
            native_registry_lease(registry, 0x1010, 16, |_| (0x1000, 128, 256),
                |o| o.ready.load(Ordering::Acquire))
        }
        fn retire(registry: &mut NativeRegistry<Allocation>, owner: &Arc<Allocation>) -> bool {
            retire_registry_owner(registry, owner, |o| (0x1000, 0x1000, 256, Arc::downgrade(&o.mapping)))
        }
        let original = Arc::new(Allocation { generation: 1, mapping: Arc::new(()), ready: AtomicBool::new(false) });
        let descriptor = original.mapping.clone();
        let mut registry = NativeRegistry::default();
        registry.live.insert(0x1000, original.clone());
        assert!(matches!(lease(&mut registry), NativeRange::Conflict), "unpublished constructor");
        original.ready.store(true, Ordering::Release);
        let registry = Mutex::new(registry);
        let acquired = Barrier::new(2);
        let freed = Barrier::new(2);
        std::thread::scope(|threads| {
            threads.spawn(|| {
                let NativeRange::Owned(owner, offset) = lease(&mut registry.lock().unwrap()) else {
                    panic!("expected live lease");
                };
                assert_eq!(offset, 16);
                acquired.wait();
                freed.wait();
                assert_eq!(owner.generation, 1);
                assert!(Arc::ptr_eq(&owner, &original));
                assert!(matches!(lease(&mut registry.lock().unwrap()), NativeRange::Conflict));
            });
            acquired.wait();
            assert!(retire(&mut registry.lock().unwrap(), &original));
            assert!(!retire(&mut registry.lock().unwrap(), &original), "original free followed by constructor rollback");
            freed.wait();
        });
        // A descriptor-only mapping reference keeps the retired address
        // unavailable even after the allocation wrapper drops.
        let old = Arc::downgrade(&original);
        drop(original);
        assert!(old.upgrade().is_none());
        assert!(matches!(lease(&mut registry.lock().unwrap()), NativeRange::Conflict));
        drop(descriptor);
        assert!(matches!(lease(&mut registry.lock().unwrap()), NativeRange::Unknown));
        // Reuse is allowed only after physical retirement. An old ticket
        // with another identity cannot remove the newer allocation.
        let newer = Arc::new(Allocation { generation: 2, mapping: Arc::new(()), ready: AtomicBool::new(true) });
        let stale = Arc::new(Allocation { generation: 1, mapping: Arc::new(()), ready: AtomicBool::new(true) });
        let mut registry = registry.lock().unwrap();
        registry.live.insert(0x1000, newer.clone());
        assert!(!retire(&mut registry, &stale));
        assert!(matches!(lease(&mut registry), NativeRange::Owned(o, 16) if Arc::ptr_eq(&o, &newer)));
    }

    #[test]
    fn a8_unorm_is_not_in_the_r8_typeless_family() {
        // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
        // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
        // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
        // so it must stand alone rather than fold into R8_TYPELESS.
        assert_eq!(family(60), 60);
        for f in 61..=64 {
            assert_eq!(family(f), 60);
        }
        assert_eq!(family(65), 65);
        // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
        assert_eq!(family(59), 53);
        assert_eq!(family(66), 66);
    }

    type Release = extern "system" fn(This) -> u32;
    type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
    type Address = extern "system" fn(This) -> u64;

    const PROPERTIES: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };

    fn buffer(width: u64) -> ResourceDesc {
        ResourceDesc {
            dimension: BUFFER,
            alignment: 0,
            width,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        }
    }

    #[cfg(windows)]
    #[test]
    fn native_title_descriptor_records_retain_source_generation_through_copy() {
        use crate::descriptor::{self, View};
        use NativeTitleFree::*;
        let (cpu, notice, lifetime) = crate::port::native_title_cpu_fixture();
        let mut primary: This = std::ptr::null();
        let mut ordinary = [0u32; 8];
        let cbv = [cpu as u32, (cpu as u64 >> 32) as u32, 256, 0];
        descriptor::create_cbv(std::ptr::null(), &cbv, ordinary.as_mut_ptr() as u64);
        let ordinary_words = [ordinary[0], ordinary[1], ordinary[2]];
        assert!(!descriptor::native_record_words(ordinary_words));
        assert_eq!(descriptor::view_record(ordinary_words), Some(View::Constant(cpu as u64, 256)));

        let ticket = publish_native_title_buffer(
            NativeHostBacking::CpuNotice { _notice: notice }, cpu, cpu, 0x100000,
            512, 65536, lifetime.clone(), 2, (&raw mut primary) as usize, 256,
        ).unwrap();
        let owner = ticket.0.as_ref().unwrap().clone();
        assert_eq!(create_at_address(std::ptr::null(), cpu as u64, &buffer(256),
            u32::MAX, std::ptr::null(), &RESOURCE_IIDS[0], &raw mut primary), S_OK);
        assert!(ticket.commit(cpu, primary as usize, 256));
        assert!(descriptor::view_record_pinned(ordinary_words).is_none(),
            "a preexisting inline descriptor cannot name a new native generation");

        let mut source = [0u32; 8];
        let mut copied = [0u32; 8];
        descriptor::create_cbv(std::ptr::null(), &cbv, source.as_mut_ptr() as u64);
        descriptor::copy_simple(std::ptr::null(), 1, copied.as_mut_ptr() as u64,
            source.as_ptr() as u64, 0);
        assert_eq!(source, copied);
        let words = [copied[0], copied[1], copied[2]];
        assert!(descriptor::native_record_words(words));
        let (view, pin) = descriptor::view_record_pinned(words).unwrap();
        assert_eq!(view, View::Constant(cpu as u64, 256));
        let pin = pin.unwrap();
        assert!(std::sync::Arc::ptr_eq(&pin, &owner));
        assert!(descriptor::view_record(words).is_none(), "naked decoder must refuse native identity");
        descriptor::create_cbv(std::ptr::null(), &cbv, source.as_mut_ptr() as u64);
        assert_eq!([source[0], source[1], source[2]], words);

        let oversized = [cbv[0], cbv[1], 513, 0];
        descriptor::create_cbv(std::ptr::null(), &oversized, source.as_mut_ptr() as u64);
        let invalid = [source[0], source[1], source[2]];
        assert!(descriptor::native_record_words(invalid));
        assert!(descriptor::view_record_pinned(invalid).is_none());

        let mut placed_resource = [0u32; 14];
        placed_resource[0] = BUFFER;
        placed_resource[4] = 256;
        let mut placed_desc = [0u32; 16];
        placed_desc[10] = cbv[0];
        placed_desc[11] = cbv[1];
        descriptor::create_placed_srv(std::ptr::null(), &placed_resource, &placed_desc,
            source.as_mut_ptr() as u64);
        let placed_words = [source[0], source[1], source[2]];
        let (placed, placed_pin) = descriptor::view_record_pinned(placed_words).unwrap();
        assert_eq!(placed, View::Placed(false, placed_resource, placed_desc));
        assert!(std::sync::Arc::ptr_eq(&placed_pin.unwrap(), &owner));

        let destruction = native_title_destruction(primary as usize, cpu, 2).unwrap();
        assert!(descriptor::view_record_pinned(words).is_none(), "destruction closes new record binds");
        assert_eq!(resource_release(primary), 0);
        assert_eq!(destruction.release(2, cpu), Released);
        assert!(descriptor::view_record_pinned(words).is_none());
        assert!(descriptor::view_record_pinned(placed_words).is_none());
        drop(destruction);
        drop(owner);
        assert_ne!(lifetime.strong_count(), 0, "captured recording still owns the mapping");
        drop(pin);
        crate::port::native_title_cpu_collect();
        if std::env::var("VICTORY_BURY_LAG").as_deref() == Ok("0") {
            assert_eq!(lifetime.strong_count(), 0);
            assert!(matches!(native_title_lease(cpu as u64, 1), NativeRange::Unknown));
            let (notice, next_lifetime) = crate::port::native_title_cpu_fixture_at(cpu);
            primary = std::ptr::null();
            let next = publish_native_title_buffer(
                NativeHostBacking::CpuNotice { _notice: notice }, cpu, cpu, 0x200000,
                512, 65536, next_lifetime.clone(), 2, (&raw mut primary) as usize, 256,
            ).unwrap();
            assert_eq!(create_at_address(std::ptr::null(), cpu as u64, &buffer(256),
                u32::MAX, std::ptr::null(), &RESOURCE_IIDS[0], &raw mut primary), S_OK);
            assert!(next.commit(cpu, primary as usize, 256));
            assert!(descriptor::view_record_pinned(words).is_none());
            assert!(descriptor::view_record_pinned(placed_words).is_none());
            assert!(descriptor::view_record_pinned(ordinary_words).is_none());
            descriptor::create_cbv(std::ptr::null(), &cbv, source.as_mut_ptr() as u64);
            let fresh_words = [source[0], source[1], source[2]];
            assert_ne!(words, fresh_words);
            assert!(descriptor::view_record_pinned(fresh_words).is_some());
            let next_destruction = native_title_destruction(primary as usize, cpu, 2).unwrap();
            assert_eq!(resource_release(primary), 0);
            assert_eq!(next_destruction.release(2, cpu), Released);
            drop(next_destruction);
            crate::port::native_title_cpu_collect();
            assert_eq!(next_lifetime.strong_count(), 0);
        }
        assert!(descriptor::view_record_pinned(words).is_none(),
            "a copied token must remain stale even when the address is no longer registered");
    }

    #[cfg(windows)]
    #[test]
    fn native_title_primary_resource_constructor_destructor_lifecycle() {
        use NativeTitleFree::*;
        use std::sync::atomic::Ordering;
        assert!(!native_title_admission_ready());
        // Real CPU section and COM mapping notice; no D3D12 device or fake
        // ID3D12Resource. The title-side Resource is the production object,
        // created by the actual slot 0x428 method and released by its ABI.
        let (cpu, notice, lifetime) = crate::port::native_title_cpu_fixture();
        let descriptor = notice.clone();
        let mut primary: This = std::ptr::null();
        let ticket = publish_native_title_buffer(
            NativeHostBacking::CpuNotice { _notice: notice }, cpu, cpu, 0x100000,
            512, 65536, lifetime.clone(), 2, (&raw mut primary) as usize, 256,
        ).unwrap();
        let owner = ticket.0.as_ref().unwrap().clone();
        let make = |address: usize, width: u64, out: *mut This| create_at_address(
            std::ptr::null(), address as u64, &buffer(width), u32::MAX,
            std::ptr::null(), &RESOURCE_IIDS[0], out,
        );
        let mut unrelated = std::ptr::null();
        assert_eq!(make(cpu, 256, &raw mut unrelated), E_INVALIDARG);
        assert!(unrelated.is_null());
        assert_eq!(make(cpu, 128, &raw mut primary), E_INVALIDARG);
        assert_eq!(make(cpu + 16, 256, &raw mut primary), E_INVALIDARG);
        assert_eq!(create_at_address(std::ptr::null(), cpu as u64, &buffer(256), 0,
            std::ptr::null(), &RESOURCE_IIDS[0], &raw mut primary), E_INVALIDARG);
        assert!(primary.is_null());
        assert_eq!(owner.primary_resource.load(Ordering::Acquire), 0);
        assert_eq!(make(cpu, 256, &raw mut primary), S_OK);
        assert_eq!(owner.primary_resource.load(Ordering::Acquire), primary as usize);
        assert_eq!(make(cpu, 256, &raw mut unrelated), E_INVALIDARG);
        assert!(native_title_destruction(primary as usize, cpu, 2).is_none());
        assert!(ticket.commit(cpu, primary as usize, 256));
        assert!(owner.constructed.load(Ordering::Acquire));
        assert_eq!(gpu_address(primary), cpu as u64);
        let mut data = std::ptr::null_mut();
        assert_eq!(map(primary, 0, std::ptr::null(), &raw mut data), S_OK);
        assert_eq!(data as usize, cpu);
        // Original init writes are visible through the exact resource.
        unsafe { data.add(15).write(0x5a); }

        // A separately created interior alias must not own allocation free.
        assert_eq!(make(cpu + 256, 128, &raw mut unrelated), S_OK);
        assert!(native_title_destruction(unrelated as usize, cpu, 2).is_none());
        assert_eq!(resource_release(unrelated), 0);
        assert!(native_title_destruction(primary as usize, cpu, 3).is_none());
        let pin = crate::shadow::pin_buffer(cpu as u64 + 16, Some(16)).unwrap();
        assert_eq!(pin.resource, primary as usize);
        let lease = native_title_destruction(primary as usize, cpu, 0xdead_0006).unwrap();
        assert!(owner.destroying.load(Ordering::Acquire));
        assert!(crate::shadow::pin_buffer(cpu as u64 + 16, Some(16)).is_none());
        assert!(native_title_destruction(primary as usize, cpu, 2).is_none());
        assert_eq!(native_title_unowned_destruction(2, cpu), InvalidNative);
        assert_eq!(make(cpu, 256, &raw mut unrelated), E_INVALIDARG);
        // The verified original destructor performs Release first, then
        // free. A previously pinned recording can still use the old object.
        assert_eq!(resource_release(primary), 1);
        assert_eq!(lease.release(3, cpu), InvalidNative);
        assert_eq!(lease.release(2, cpu + 16), InvalidNative);
        assert_eq!(lease.release(0xdead_0006, cpu), Released);
        assert_eq!(lease.release(2, cpu), InvalidNative);
        assert!(matches!(native_title_lease(cpu as u64, 1), NativeRange::Conflict));
        assert_eq!(map(pin.resource as This, 0, std::ptr::null(), &raw mut data), S_OK);
        assert_eq!(unsafe { data.add(15).read() }, 0x5a);
        assert_eq!(resource_release(pin.resource as This), 0);
        assert_eq!(owner.primary_resource.load(Ordering::Acquire), 0);
        assert!(crate::shadow::native_resource_owner(primary as usize, cpu as u64, None).is_none());
        drop(lease);
        drop(owner);
        crate::port::native_title_cpu_collect();
        assert_ne!(lifetime.strong_count(), 0, "descriptor notice still holds mapping");
        assert_eq!(unsafe { data.add(15).read() }, 0x5a);
        drop(descriptor);
        crate::port::native_title_cpu_collect();
        // Run this fixture in isolation with VICTORY_BURY_LAG=0 to prove
        // actual final unmap; normal suites may retain a fence-lag owner.
        if std::env::var("VICTORY_BURY_LAG").as_deref() == Ok("0") {
            assert_eq!(lifetime.strong_count(), 0);
            assert!(matches!(native_title_lease(cpu as u64, 1), NativeRange::Unknown));
        }
    }

    #[cfg(windows)]
    #[test]
    fn native_title_primary_constructor_failure_free_is_exact_and_idempotent() {
        use NativeTitleFree::*;
        let (cpu, notice, lifetime) = crate::port::native_title_cpu_fixture();
        let mut primary: This = std::ptr::null();
        let ticket = publish_native_title_buffer(
            NativeHostBacking::CpuNotice { _notice: notice }, cpu, cpu, 0x200000,
            256, 65536, lifetime.clone(), 3, (&raw mut primary) as usize, 256,
        ).unwrap();
        // An interface failure leaves no primary Resource, exactly as the
        // original negative HRESULT branch expects.
        let bad_iid = [0u8; 16];
        assert_eq!(create_at_address(std::ptr::null(), cpu as u64, &buffer(256), u32::MAX,
            std::ptr::null(), (&bad_iid as *const [u8; 16]).cast(), &raw mut primary),
            crate::object::E_NOINTERFACE);
        assert!(primary.is_null());
        let lease = ticket.failure_lease().unwrap();
        assert_eq!(native_title_unowned_destruction(3, cpu), InvalidNative);
        assert_eq!(lease.release(2, cpu), InvalidNative);
        assert_eq!(lease.release(3, cpu), Released);
        drop(ticket); // original free already retired exact owner
        assert_eq!(lease.release(3, cpu), InvalidNative);
        assert!(matches!(native_title_lease(cpu as u64, 1), NativeRange::Conflict));
        drop(lease);
        crate::port::native_title_cpu_collect();
        if std::env::var("VICTORY_BURY_LAG").as_deref() == Ok("0") {
            assert_eq!(lifetime.strong_count(), 0);
        }
    }

    #[cfg(windows)]
    #[test]
    fn native_title_primary_last_resource_release_precedes_original_free() {
        use NativeTitleFree::*;
        use std::sync::atomic::Ordering;
        let (cpu, notice, lifetime) = crate::port::native_title_cpu_fixture();
        let mut primary: This = std::ptr::null();
        let ticket = publish_native_title_buffer(
            NativeHostBacking::CpuNotice { _notice: notice }, cpu, cpu, 0x300000,
            128, 65536, lifetime.clone(), 3, (&raw mut primary) as usize, 128,
        ).unwrap();
        assert_eq!(create_at_address(std::ptr::null(), cpu as u64, &buffer(128),
            u32::MAX, std::ptr::null(), &RESOURCE_IIDS[0], &raw mut primary), S_OK);
        assert!(ticket.commit(cpu, primary as usize, 128));
        let lease = native_title_destruction(primary as usize, cpu, 3).unwrap();
        let weak_owner = std::sync::Arc::downgrade(&lease.0);
        // No recorded reference in this case. The actual production
        // Release destroys the box before the original raw free call.
        assert_eq!(resource_release(primary), 0);
        assert_eq!(lease.0.primary_resource.load(Ordering::Acquire), 0);
        assert!(crate::shadow::native_resource_owner(primary as usize, cpu as u64, None).is_none());
        assert!(crate::shadow::pin_buffer(cpu as u64, Some(1)).is_none());
        assert_eq!(native_title_unowned_destruction(3, cpu), InvalidNative);
        assert_eq!(lease.release(3, cpu), Released);
        assert_eq!(lease.release(3, cpu), InvalidNative);
        assert_ne!(lifetime.strong_count(), 0);
        drop(lease);
        crate::port::native_title_cpu_collect();
        if std::env::var("VICTORY_BURY_LAG").as_deref() == Ok("0") {
            assert!(weak_owner.upgrade().is_none());
            assert_eq!(lifetime.strong_count(), 0);
        }
    }

    fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            width,
            height,
            format,
            mip_levels: mips,
            layout: 0,
            ..buffer(0)
        }
    }

    #[cfg(windows)]
    #[test]
    fn cpu_texture_identity_pin_retains_guest_resource_until_drop() {
        // A title-address texture wrapper only; this proves the COM lifetime
        // lease without creating a D3D12 device or touching physical VRAM.
        let desc = texture(64, 64, 28, 1);
        let size = footprint(&desc).unwrap().size as usize;
        let memory = vec![0u8; size];
        // texture_at() is a permanent cache owner; releasing its borrowed
        // pointer would leave a dangling entry in PLACED_TEXTURES.
        let null = std::ptr::null();
        let mut guest = null;
        assert_eq!(create_at_address(null, memory.as_ptr() as u64, &desc, 0,
            null.cast(), &RESOURCE_IIDS[0], &mut guest), S_OK);
        let address = guest as usize;
        let pin = pin_texture_identity_live(guest).expect("live registered texture");

        assert_eq!(resource_release(guest), 1, "the sparse pin owns the remaining reference");
        assert!(textures().contains(&address));
        assert_eq!(resource(pin.0 as This).data(), memory.as_ptr() as *mut u8);

        drop(pin);
        assert!(!textures().contains(&address), "final pin drop unregisters before freeing");
        assert!(pin_texture_identity_live(guest).is_none());
        assert_eq!(descriptor_generations(guest), (None, None));
    }

    #[cfg(windows)]
    #[test]
    fn cpu_b174_actual_guest_spans_exclude_partial_aliases_and_retained_generations() {
        let desc = texture(64, 64, 28, 1);
        let size = exact_alias_span_len(&desc).unwrap() as usize;
        let memory = vec![0u8; size * 3];
        let at = memory.as_ptr() as u64;
        let null = std::ptr::null();
        let create = |addr: u64, d: &ResourceDesc| {
            let mut guest = null;
            assert_eq!(create_at_address(null, addr, d, 0, null.cast(),
                &RESOURCE_IIDS[0], &mut guest), S_OK);
            guest
        };
        let source = create(at, &desc);
        let adjacent = create(at + size as u64, &desc);
        assert!(private_span_receipt(source).is_some());
        let writer = create(at + 4, &ResourceDesc { flags: 4, ..desc });
        let owner = resource(writer).alias_span.clone().unwrap();
        let native = alias_ownership::SpanOwner::native(owner);
        assert!(!has_alias_target(source)); // different address/ordinary lookup
        assert!(private_span_receipt(source).is_none());
        forget_address_aliases(at as usize, size);
        assert!(private_span_receipt(source).is_none());
        assert_eq!(resource_release(writer), 0);
        assert!(private_span_receipt(source).is_none());
        drop(native);
        assert!(private_span_receipt(source).is_some());
        let buffer = create(at + 8, &buffer(16));
        assert!(private_span_receipt(source).is_none());
        assert_eq!(resource_release(buffer), 0);
        assert!(private_span_receipt(source).is_some());
        assert_eq!(resource_release(adjacent), 0);
        assert_eq!(resource_release(source), 0);
    }

    #[cfg(windows)]
    #[test]
    fn cpu_b82_sparse_worker_queue_bounds_coalescing_and_identity() {
        // The real admission path, with a deliberately tiny channel and
        // CPU-only title wrappers. No native host or worker is created.
        let desc = texture(64, 64, 28, 2);
        let size = footprint(&desc).unwrap().size as usize;
        let memory = [vec![0u8; size], vec![0u8; size]];
        let null = std::ptr::null();
        let mut a = null;
        let mut b = null;
        for (out, bytes) in [(&mut a, &memory[0]), (&mut b, &memory[1])] {
            assert_eq!(create_at_address(null, bytes.as_ptr() as u64, &desc, 0,
                null.cast(), &RESOURCE_IIDS[0], out), S_OK);
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let generations = SparseGenerations { current: 11, ordinary: 9 };
        let offer = |guest, generations, requested| offer_sparse_work(
            try_pin_sparse_work(guest).expect("live guest"),
            SparseDemand { generations, requested, required: true, single_native: false }, || Some(tx.clone()));
        assert!(offer(a, generations, 0b01));
        assert!(offer(a, generations, 0b10), "same identity merges while queue is full");
        assert!(!offer_sparse_work(try_pin_sparse_work(a).expect("live guest"),
            SparseDemand { generations, requested: 0b11, required: true, single_native: true },
            || Some(tx.clone())), "paired claim cannot become a single-native migration");
        assert!(!offer(a, SparseGenerations { current: 12, ordinary: 9 }, 0b10));
        assert!(!offer(a, SparseGenerations { current: 11, ordinary: 10 }, 0b10));
        assert!(!offer(b, generations, 0b01), "a second texture cannot exceed queue capacity");
        assert!(resource(b).host.sparse_demand.lock().unwrap().is_none(), "refusal rolls back claim");
        assert_eq!(resource_release(a), 1, "queued job owns the last guest reference");
        let mut work = rx.try_recv().unwrap();
        assert_eq!(work.demand().map(|demand| demand.requested), Some(0b11));
        assert!(offer(a, generations, 0b01), "in-flight demand also merges");
        assert_eq!(work.release_claim().map(|demand| demand.requested), Some(0b11));
        drop(work);
        assert!(!is_live_texture(a), "worker releases identity after clearing claim");
        assert!(offer(b, generations, 0b10), "queue capacity is reusable");
        assert!(!exact_single_native_pending(resource(b), generations.current),
            "paired flight is not a sole-native restore");
        let work = rx.try_recv().unwrap();
        drop(work); // cancellation/disconnect path
        assert!(resource(b).host.sparse_demand.lock().unwrap().is_none());
        // No native owner is needed to represent first-private work. The
        // hard gate remains closed at the public entry point, even though
        // the shared bounded queue can carry its distinct intent.
        assert!(single_native_mip_mask(b).is_none());
        let first = SparseGenerations { current: 0, ordinary: 0 };
        assert!(offer_sparse_work(try_pin_sparse_work(b).expect("live guest"),
            SparseDemand { generations: first, requested: 0b11, required: true, single_native: true },
            || Some(tx.clone())));
        let work = rx.try_recv().unwrap();
        assert!(work.demand().is_some_and(|demand| demand.single_native
            && demand.generations == first && demand.requested == 0b11));
        assert!(!exact_single_native_pending(resource(b), 0),
            "first allocation is not an existing native restore");
        drop(work);
        let sole = SparseGenerations { current: 19, ordinary: 0 };
        assert!(offer_sparse_work(try_pin_sparse_work(b).expect("live guest"),
            SparseDemand { generations: sole, requested: 0b10, required: true, single_native: true },
            || Some(tx.clone())));
        assert!(exact_single_native_pending(resource(b), 19));
        assert!(!exact_single_native_pending(resource(b), 20));
        let work = rx.try_recv().unwrap();
        assert!(exact_single_native_pending(resource(b), 19), "in-flight claim remains exact");
        drop(work);
        assert!(!exact_single_native_pending(resource(b), 19), "canceled flight clears claim");
        assert_eq!(resource_release(b), 0);
    }

    #[cfg(windows)]
    #[test]
    fn cpu_b110_sparse_queue_prefers_live_required_claims_and_cleans_up_on_close() {
        use std::sync::atomic::Ordering::Acquire;
        let prior = PREDICTIVE_SPARSE_WORK.load(Acquire);
        let desc = texture(64, 64, 28, 2);
        let size = footprint(&desc).unwrap().size as usize;
        let memory = [vec![0u8; size], vec![0u8; size], vec![0u8; size]];
        let null = std::ptr::null();
        let mut guests = [null; 3];
        for (out, bytes) in guests.iter_mut().zip(&memory) {
            assert_eq!(create_at_address(null, bytes.as_ptr() as u64, &desc, 0,
                null.cast(), &RESOURCE_IIDS[0], out), S_OK);
        }
        let [a, b, c] = guests;
        let queue = std::sync::Arc::new(SparseQueue::new());
        let generations = SparseGenerations { current: 11, ordinary: 9 };
        let offer = |guest, required, requested| offer_sparse_work(
            try_pin_sparse_work(guest).expect("live guest"),
            SparseDemand { generations, requested, required, single_native: false },
            || Some(queue.clone()));
        assert!(offer(a, false, 1));
        assert!(offer(b, true, 2));
        assert!(offer(c, false, 1));
        // Upgrade the existing queued claim rather than adding another
        // guest pin, and replace its speculative mip mask.
        assert!(offer(c, true, 2));
        assert_eq!(PREDICTIVE_SPARSE_WORK.load(Acquire), prior + 2);
        let first = queue.next(std::time::Duration::ZERO).unwrap();
        assert_eq!(first.identity.resource(), b);
        drop(first);
        let second = queue.next(std::time::Duration::ZERO).unwrap();
        assert_eq!(second.identity.resource(), c);
        assert_eq!(second.demand().unwrap().requested, 2);
        drop(second);
        assert!(resource(b).host.sparse_demand.lock().unwrap().is_none());
        assert!(resource(c).host.sparse_demand.lock().unwrap().is_none());
        // The queue owns the last reference of A until closure.
        assert_eq!(resource_release(a), 1);
        queue.close();
        assert!(!is_live_texture(a));
        assert_eq!(PREDICTIVE_SPARSE_WORK.load(Acquire), prior);
        assert!(!offer(b, true, 1));
        assert!(resource(b).host.sparse_demand.lock().unwrap().is_none());
        assert!(queue.next(std::time::Duration::ZERO).is_none());
        assert_eq!(resource_release(b), 0);
        assert_eq!(resource_release(c), 0);
    }

    fn heap(size: u64) -> This {
        let desc = HeapDesc {
            size,
            properties: PROPERTIES,
            alignment: 0,
            flags: 0,
        };
        let mut heap = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
            S_OK
        );
        heap
    }

    /// Only a resource made at an address the title mapped can lose its
    /// memory while it lives (`crate::texture::staged` asks only of those).
    #[test]
    fn only_resources_at_a_title_address_may_lose_their_memory() {
        let null = std::ptr::null();
        let committed = test_buffer(256);
        assert!(!at_title_address(committed));
        let heap = heap(KIB_64);
        let mut placed = null;
        assert_eq!(create_placed(null, heap, 0, &texture(64, 64, 28, 1), 0, null.cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
        assert!(!at_title_address(placed));
        let title = vec![0u8; KIB_64 as usize];
        let mut at = null;
        assert_eq!(
            create_at_address(null, title.as_ptr() as u64, &texture(64, 64, 28, 1), 0, null.cast(), &RESOURCE_IIDS[0], &mut at),
            S_OK
        );
        assert!(at_title_address(at));
        assert!(!at_title_address(null));
        for r in [committed, placed, at, heap] {
            slot::<Release>(r, 0x10)(r);
        }
    }

    #[test]
    fn thin_address22_only_committed_allocations_have_proven_owner() {
        let null = std::ptr::null();
        let committed = test_buffer(256);
        let base = resource(committed).data() as u64;
        let desc = resource(committed).desc;
        let key = crate::shadow::pin_buffer(base + 8, Some(16)).unwrap();
        assert_eq!(key.start, base);
        assert_eq!(key.resource, committed as usize);
        assert_eq!(resource_release(committed), 1);

        let mut alias = null;
        assert_eq!(create_at_address(null, base, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut alias), S_OK);
        assert!(crate::shadow::pin_buffer(base + 8, Some(16)).is_none());
        assert!(crate::shadow::pin_buffer(base + 8, None).is_none());
        assert_eq!(resource_release(alias), 0);
        assert_eq!(resource_release(committed), 0);

        // An address resource does not own the memory it views, even if
        // there is exactly one registry entry at its address.
        let memory = vec![0u8; 256];
        let at = memory.as_ptr() as u64;
        let mut raw = null;
        assert_eq!(create_at_address(null, at, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut raw), S_OK);
        assert!(crate::shadow::pin_buffer(at + 8, Some(16)).is_none());
        assert_eq!(resource_release(raw), 0);

        let heap = heap(KIB_64);
        let mut placed = null;
        assert_eq!(create_placed(null, heap, 0, &desc, 0, null.cast(), &RESOURCE_IIDS[0], &mut placed), S_OK);
        let at = resource(placed).data() as u64;
        assert!(crate::shadow::pin_buffer(at + 8, Some(16)).is_none());
        assert_eq!(resource_release(placed), 0);
        assert_eq!(heap_release(heap), 0);
    }

    #[test]
    fn heaps_are_zeroed_aligned_memory() {
        let heap = heap(1 << 20);
        // SAFETY: a heap we just made.
        let memory = unsafe { &(*heap.cast::<Heap>()).memory };
        assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
        let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
        slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
        // SAFETY: written above.
        assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

        let bad = HeapDesc {
            size: 1 << 20,
            properties: PROPERTIES,
            alignment: 3,
            flags: 0,
        };
        let mut out = std::ptr::null();
        assert_eq!(
            create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
            E_INVALIDARG
        );
    }

    #[test]
    fn device_setup_heap_properties_and_resources_at_addresses() {
        let device = crate::device::device();
        // GetCustomHeapProperties (0xd0): the struct comes back through the
        // hidden first argument, which is also returned.
        type Custom =
            extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
        let mut p = PROPERTIES;
        let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
        assert_eq!(back, &raw mut p);
        assert_eq!(
            (
                p.kind,
                p.cpu_pages,
                p.pool,
                p.creation_nodes,
                p.visible_nodes
            ),
            (4, 3, 1, 1, 1),
            "upload: custom, write-back, L0"
        );
        slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
        assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

        // 0x428: a buffer over memory the title owns, as the title asks.
        type At = extern "system" fn(
            This,
            u64,
            *const ResourceDesc,
            u32,
            *const c_void,
            *const Iid,
            *mut This,
        ) -> HRESULT;
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let create = slot::<At>(device, 0x428);
        let desc = buffer(0x1_0000);
        let null = std::ptr::null();
        assert_eq!(
            create(
                device,
                address,
                &desc,
                u32::MAX,
                null,
                &RESOURCE_IIDS[0],
                &mut r
            ),
            0
        );
        assert_eq!(slot::<Address>(r, 0x58)(r), address);
        assert_eq!(slot::<Release>(r, 0x10)(r), 0);
        // The title's memory is still there after the release.
        assert_eq!(memory[0xffff], 0);
        assert_ne!(
            create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
            0
        );
    }

    #[test]
    #[cfg(windows)]
    fn native19_placed_texture_upload_owner_survives_device_release() {
        type CreateHeap = extern "system" fn(This, *const HeapDesc, *const Iid, *mut This) -> HRESULT;
        type CreatePlaced = extern "system" fn(This, This, u64, *const ResourceDesc, u32,
            *const c_void, *const Iid, *mut This) -> HRESULT;
        let device = crate::device::device();
        let null = std::ptr::null();
        let mut h = null;
        let desc = HeapDesc { size: 2 * KIB_64, properties: PROPERTIES, alignment: 0, flags: 0 };
        assert_eq!(slot::<CreateHeap>(device, 0xe0)(device, &desc, &HEAP_IIDS[0], &mut h), S_OK);
        let d = texture(64, 64, 28, 1);
        let mut a = null;
        let mut b = null;
        let create = slot::<CreatePlaced>(device, 0xe8);
        for out in [&mut a, &mut b] {
            assert_eq!(create(device, h, KIB_64, &d, 0, null.cast(), &RESOURCE_IIDS[0], out), S_OK);
        }
        let mut pa = std::ptr::null_mut();
        let mut pb = std::ptr::null_mut();
        assert_eq!(slot::<Map>(a, 0x40)(a, 0, null.cast(), &mut pa), S_OK);
        assert_eq!(slot::<Map>(b, 0x40)(b, 0, null.cast(), &mut pb), S_OK);
        assert_eq!(pa, pb);
        let lease = texture_heap_backing(a).unwrap();
        assert_eq!(pa as u64, lease.address() + KIB_64);
        assert!(std::sync::Arc::ptr_eq(&lease, &texture_heap_backing(b).unwrap()));
        let weak = std::sync::Arc::downgrade(&lease);
        unsafe { pa.write(0xA7) };
        assert_eq!(slot::<Release>(h, 0x10)(h), 2);
        assert_eq!(slot::<Release>(a, 0x10)(a), 0);
        assert_eq!(slot::<Release>(b, 0x10)(b), 0);
        assert_eq!(std::sync::Arc::strong_count(&lease), 1);
        // A deferred upload can still read the actual allocation after
        // all device objects have gone, exactly as Staging does.
        assert_eq!(unsafe { pa.read() }, 0xA7);
        drop(lease);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    #[cfg(windows)]
    fn cpu_b190_committed_texture_staging_backing_outlives_guest_resource() {
        let d = texture(64, 64, 28, 1);
        let mut r = std::ptr::null();
        assert_eq!(create_committed(std::ptr::null(), &PROPERTIES, 0, &d, 0,
            std::ptr::null(), &RESOURCE_IIDS[0], &mut r), S_OK);
        let (data, _) = texture_memory(r).unwrap();
        // This is the same backing lease acquired by make_staging and
        // cloned by mirrorless_geometry, not a duplicate texture payload.
        let lease = texture_heap_backing(r).unwrap();
        assert_eq!(lease.address(), data as u64);
        let mirrorless = lease.clone();
        let weak = std::sync::Arc::downgrade(&lease);
        unsafe { data.cast_mut().write(0xa7); }
        assert_eq!(resource_release(r), 0);
        assert_eq!(std::sync::Arc::strong_count(&lease), 2);
        assert_eq!(unsafe { data.read() }, 0xa7);
        drop(lease);
        assert!(weak.upgrade().is_some());
        assert_eq!(unsafe { data.read() }, 0xa7);
        drop(mirrorless);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    #[cfg(windows)]
    fn free_notify29_unguarded_extent_invalidates_only_overlapping_alias_and_readback() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RESERVE, MEM_RELEASE, PAGE_READWRITE};
        type At = extern "system" fn(This, u64, *const ResourceDesc, u32,
            *const c_void, *const Iid, *mut This) -> HRESULT;
        let device = crate::device::device();
        let create = slot::<At>(device, 0x428);
        let null: This = std::ptr::null();
        let d = texture(64, 64, 28, 1);
        let target = ResourceDesc { flags: 4, ..d };
        let bytes = footprint(&target).unwrap().size as usize;
        // A fresh allocation, independent of any existing guarded address.
        let memory = unsafe { VirtualAlloc(std::ptr::null(), 2 * bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!memory.is_null());
        let at = memory as usize;
        let mut sources = [null; 2];
        let mut views = [null; 2];
        for i in 0..2 {
            let address = (at + i * bytes) as u64;
            assert_eq!(create(device, address, &target, 0, null.cast(), &RESOURCE_IIDS[0], &mut sources[i]), S_OK);
            assert_eq!(create(device, address, &d, 0, null.cast(), &RESOURCE_IIDS[0], &mut views[i]), S_OK);
            resource(views[i]).host.placed.store(true, std::sync::atomic::Ordering::Relaxed);
            assert!(has_alias_target(views[i]));
        }
        let first = crate::texback::test_ticket_validity(sources[0] as usize, at, at + bytes);
        let adjacent = crate::texback::test_ticket_validity(sources[1] as usize, at + bytes, at + 2 * bytes);
        assert!(first() && adjacent());
        assert!(crate::watch::no_guard_notes(at, 2 * bytes));
        // Notify of a partial free ending exactly at the adjacent texture.
        // The old guard-only path returned without invalidating either owner.
        crate::watch::title_memory_freed(at + bytes - 1, 1);
        let overlapping = (has_alias_target(views[0]), first());
        let neighboring = (has_alias_target(views[1]), adjacent());
        for resource in sources.into_iter().chain(views) {
            assert_eq!(slot::<Release>(resource, 0x10)(resource), 0);
        }
        assert_ne!(unsafe { VirtualFree(memory, 0, MEM_RELEASE) }, 0);
        assert_eq!(overlapping, (false, false));
        assert_eq!(neighboring, (true, true));
    }

    #[test]
    #[cfg(windows)]
    fn native19_address_alias_pin_release_remap_and_failed_probe() {
        type At = extern "system" fn(This, u64, *const ResourceDesc, u32,
            *const c_void, *const Iid, *mut This) -> HRESULT;
        let device = crate::device::device();
        let create = slot::<At>(device, 0x428);
        let null: This = std::ptr::null();
        let mut memory = vec![0u8; 2 * KIB_64 as usize];
        let at = memory.as_mut_ptr() as u64;
        let d = texture(64, 64, 28, 1);
        let target = ResourceDesc { flags: 4, ..d };
        let mut source = null;
        let mut view = null;
        assert_eq!(create(device, at, &target, 0, null.cast(), &RESOURCE_IIDS[0], &mut source), S_OK);
        assert_eq!(create(device, at, &d, 0, null.cast(), &RESOURCE_IIDS[0], &mut view), S_OK);
        // The synthetic placed-SRV path sets this bit in texture_at.
        resource(view).host.placed.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(texture_heap_backing(view).is_none());
        assert!(has_alias_target(view));
        // Null output and unsupported IID must not replace the live target.
        assert_eq!(create(device, at, &target, 0, null.cast(), &RESOURCE_IIDS[0], std::ptr::null_mut()), crate::object::S_FALSE);
        let bad_iid = [0xff; 16];
        let mut refused = null;
        assert_eq!(create(device, at, &target, 0, null.cast(), &bad_iid, &mut refused), crate::object::E_NOINTERFACE);
        assert!(refused.is_null());
        let pin = pin_alias(view).unwrap();
        assert_eq!(pin.0, source);
        // Final guest Release is not final while the registry lookup owns a pin.
        assert_eq!(slot::<Release>(source, 0x10)(source), 1);
        assert!(has_alias_target(view));
        drop(pin);
        assert!(!has_alias_target(view));
        assert!(pin_alias(view).is_none());
        // A replacement target can be acquired; invalidating an adjacent
        // half-open range does not remove it, an overlap does.
        assert_eq!(create(device, at, &target, 0, null.cast(), &RESOURCE_IIDS[0], &mut source), S_OK);
        let end = at + footprint(&target).unwrap().size;
        forget_address_aliases(end as usize, 1);
        assert!(has_alias_target(view));
        forget_address_aliases(at as usize, 0);
        assert!(has_alias_target(view));
        forget_address_aliases((end - 1) as usize, 1);
        assert!(!has_alias_target(view));
        assert_eq!(slot::<Release>(source, 0x10)(source), 0);
        assert_eq!(slot::<Release>(view, 0x10)(view), 0);
        memory[0] = 0x5A; // borrowed title storage remains caller owned.
        assert_eq!(memory[0], 0x5A);
    }

    #[test]
    #[cfg(windows)]
    fn native18_address_device_resource_tracks_live_hle_section_and_extent() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory as mem;
        type At = extern "system" fn(This, u64, *const ResourceDesc, u32,
            *const c_void, *const Iid, *mut This) -> HRESULT;
        let device = crate::device::device();
        let create = slot::<At>(device, 0x428);
        let null = std::ptr::null();
        // A real Windows section and the same public allocation/view
        // notifications as xmem, not a host D3D12 device.
        unsafe {
            let section = mem::CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_COMMIT, 0, 2 * KIB_64 as u32, std::ptr::null());
            assert!(!section.is_null());
            let view = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, KIB_64 as u32, KIB_64 as usize);
            assert!(!view.Value.is_null());
            let at = view.Value as usize;
            let handle = section as usize;
            crate::inplace::title_memory_section(handle, 2 * KIB_64, true);
            crate::inplace::title_memory_view(at, KIB_64 as usize, handle, KIB_64);
            assert_eq!(crate::inplace::native_section_span(at + 64, 256),
                Some((at, KIB_64 as usize, handle, KIB_64)));
            assert_eq!(crate::inplace::native_section_span(at, KIB_64 as usize + 1), None);
            let address = at as u64 + 64;
            let mut r = std::ptr::null();
            assert_eq!(create(device, address, &buffer(256), u32::MAX, null,
                &RESOURCE_IIDS[0], &mut r), S_OK);
            let mut data = std::ptr::null_mut();
            assert_eq!(slot::<Map>(r, 0x40)(r, 0, null, &mut data), S_OK);
            assert_eq!(data as u64, address);
            assert_eq!(slot::<Address>(r, 0x58)(r), address);
            assert_eq!(crate::shadow::in_buffer(address + 255, 1), Some((address, 256)));
            assert_eq!(crate::shadow::in_buffer(address + 256, 1), None);
            data.add(255).write(0xA5);
            assert_eq!(slot::<Release>(r, 0x10)(r), 0);
            assert_eq!(crate::shadow::in_buffer(address, 1), None);
            assert_eq!((at as *const u8).add(64 + 255).read(), 0xA5,
                "device wrapper never owns or unmaps the title's view");
            // A region must not be placed against an unregistered or
            // out-of-capacity allocation, even if a view record remains.
            crate::inplace::title_memory_section_gone(handle);
            assert_eq!(crate::inplace::native_section_span(at, 1), None);
            crate::inplace::title_memory_section(handle, KIB_64, true);
            assert_eq!(crate::inplace::native_section_span(at, 1), None);
            crate::inplace::views_gone(at, KIB_64 as usize);
            crate::inplace::title_memory_section_gone(handle);
            assert_ne!(mem::UnmapViewOfFile(view), 0);
            assert_ne!(CloseHandle(section), 0);
            // Bad buffer extents fail before registry insertion/overflow.
            let mut bad = std::ptr::null();
            assert_eq!(create(device, address, &buffer(0), u32::MAX, null,
                &RESOURCE_IIDS[0], &mut bad), E_INVALIDARG);
            assert_eq!(create(device, u64::MAX - 7, &buffer(16), u32::MAX, null,
                &RESOURCE_IIDS[0], &mut bad), E_INVALIDARG);
            assert!(bad.is_null());
        }
    }

    #[test]
    fn resource_creation_is_noted_for_the_shadow_log() {
        use crate::calllog;
        calllog::ANY.store(true, std::sync::atomic::Ordering::Relaxed);
        let desc = buffer(0x1_0000);
        let memory = vec![0u8; 0x1_0000];
        let address = memory.as_ptr() as u64;
        let mut r = std::ptr::null();
        let null: *const c_void = std::ptr::null();
        let this: This = std::ptr::null();
        let (hr, log) = calllog::scope(|| {
            create_at_address(this, address, &desc, 7, null, &RESOURCE_IIDS[0], &mut r)
        });
        assert_eq!(hr, 0);
        let [call] = &log[..] else { panic!("one call: {log:?}") };
        assert_eq!((call.slot, call.args), (calllog::CREATE_AT_ADDRESS, [address, 7, 0, 0]));
        assert_eq!(call.desc.as_ref().map(Vec::len), Some(size_of::<ResourceDesc>()));
        let release = crate::object::slot::<extern "system" fn(This) -> u32>(r, 0x10);
        release(r);
        // outside a scope nothing is kept
        let mut r2 = std::ptr::null();
        let _ = create_at_address(this, address, &desc, 7, null, &RESOURCE_IIDS[0], &mut r2);
        crate::object::slot::<extern "system" fn(This) -> u32>(r2, 0x10)(r2);
    }

    #[test]
    fn sizes_cover_every_mip() {
        let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
        assert_eq!(size(&buffer(256)), Some(KIB_64));
        // Textures take their console layout and its alignment (4 KiB
        // standard swizzle when the description leaves it to the library):
        // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
        // the console.
        let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
        let rgba = texture(256, 256, 28, 0);
        assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
        let bc7 = footprint(&texture(512, 512, 98, 10));
        let console = AllocationInfo {
            size: 0x56000,
            alignment: 0x1000,
        };
        assert_eq!(bc7, Some(console));
        assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
        // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
        assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
        assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
        // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
        let linear = ResourceDesc {
            layout: 1,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&linear).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            0
        );
        let display = ResourceDesc {
            layout: 0x10a,
            ..texture(100, 60, 28, 1)
        };
        assert_eq!(
            texture_layout(&display).unwrap().planes[0]
                .layout
                .desc
                .swizzle
                .0,
            10
        );

        let mut info = AllocationInfo {
            size: 0,
            alignment: 0,
        };
        let descs = [buffer(100), texture(256, 256, 28, 0)];
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(
            info,
            AllocationInfo {
                size: KIB_64 + size(&descs[1]).unwrap(),
                alignment: KIB_64
            }
        );
        allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
        assert_eq!(info.size, u64::MAX);
    }

    #[test]
    fn allocation_info_rejects_end_overflow() {
        let largest = u64::MAX & !(KIB_64 - 1);
        let descs = [buffer(largest), buffer(1)];
        assert_eq!(footprint(&descs[0]).unwrap().size, largest);
        assert_eq!(footprint(&descs[1]).unwrap().size, KIB_64);
        let mut each = Vec::new();
        // Test the production helper directly first, so a regression panics
        // within the test rather than across the device's non-unwinding ABI.
        let total = place(descs.iter(), |_, info| each.push((info.offset, info.alignment, info.size)));
        assert_eq!(total, AllocationInfo { size: u64::MAX, alignment: 0 });
        assert_eq!(each, [(0, KIB_64, largest), (u64::MAX, 0, u64::MAX)]);
        let mut info = AllocationInfo { size: 0, alignment: 0 };
        allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
        assert_eq!(info, total);
    }

    #[test]
    fn allocation_info_rejects_alignment_overflow() {
        let largest = u64::MAX & !(KIB_64 - 1);
        let aligned = ResourceDesc { alignment: MIB_4, ..buffer(1) };
        let descs = [buffer(largest), aligned];
        assert_eq!(footprint(&aligned).unwrap().alignment, MIB_4);
        let mut each = Vec::new();
        let total = place(descs.iter(), |_, info| each.push((info.offset, info.alignment, info.size)));
        assert_eq!(total, AllocationInfo { size: u64::MAX, alignment: 0 });
        assert_eq!(each, [(0, KIB_64, largest), (u64::MAX, 0, u64::MAX)]);

        // The newer device method must report the same failure and mark the
        // offending entry, rather than publishing a wrapped offset.
        let descs = descs.map(|desc| ResourceDesc1 { desc, mip_region: [0; 3] });
        let mut entries = std::array::from_fn::<_, 2, _>(|_| AllocationInfo1 {
            offset: 0, alignment: 0, size: 0
        });
        let mut info = AllocationInfo { size: 0, alignment: 0 };
        allocation_info2(&mut info, std::ptr::null(), 0, 2, descs.as_ptr(), entries.as_mut_ptr());
        assert_eq!(info, total);
        assert_eq!(entries.map(|i| (i.offset, i.alignment, i.size)), [each[0], each[1]]);
    }

    #[test]
    fn allocation_info_preserves_representable_boundaries() {
        let largest = u64::MAX & !(KIB_64 - 1);
        let descs = [buffer(largest - KIB_64), buffer(1)];
        let mut each = Vec::new();
        let total = place(descs.iter(), |_, info| each.push((info.offset, info.alignment, info.size)));
        assert_eq!(total, AllocationInfo { size: largest, alignment: KIB_64 });
        assert_eq!(each, [(0, KIB_64, largest - KIB_64), (largest - KIB_64, KIB_64, KIB_64)]);
        let descs = [buffer(1), ResourceDesc { alignment: MIB_4, ..buffer(1) }];
        let mut each = Vec::new();
        let total = place(descs.iter(), |_, info| each.push((info.offset, info.alignment, info.size)));
        assert_eq!(total, AllocationInfo { size: MIB_4 + KIB_64, alignment: MIB_4 });
        assert_eq!(each, [(0, KIB_64, KIB_64), (MIB_4, MIB_4, KIB_64)]);
    }

    #[test]
    fn upload_footprints_follow_the_pc_rules() {
        let null = std::ptr::null();
        let mut layouts = [NO_FOOTPRINT; 2];
        let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
        let mut footprints = |desc: &ResourceDesc, first, count| {
            let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
            copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
            (layouts, rows, sizes, total)
        };
        // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
        let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
        assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
        // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
        // packed row, rounded up to 512.
        assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
        assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
        assert_eq!(t, l[1].offset + 256 * 29 + 200);
        // BC1: rows of 4x4 blocks, 8 bytes each.
        let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
        assert_eq!((r[0], s[0]), (16, 128));
        let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
        assert_eq!(t, u64::MAX, "no second subresource");
    }

    #[test]
    fn depth_stencil_footprints_follow_the_pc_plane_order() {
        // Native D3D12 reports the same layout for both depth/stencil families
        // and their view formats. Mips vary fastest, then array slices, then planes.
        let expected = [
            (512, 39, 16, 8),
            (4_608, 39, 8, 4),
            (6_656, 39, 16, 8),
            (10_752, 39, 8, 4),
            (12_800, 60, 16, 8),
            (16_896, 60, 8, 4),
            (18_944, 60, 16, 8),
            (23_040, 60, 8, 4),
        ];
        for format in (19..=22).chain(44..=47) {
            let desc = ResourceDesc {
                depth_or_array_size: 2,
                ..texture(16, 8, format, 2)
            };
            let mut layouts = [NO_FOOTPRINT; 8];
            let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
            copyable_footprints(
                std::ptr::null(),
                &desc,
                0,
                8,
                512,
                layouts.as_mut_ptr(),
                rows.as_mut_ptr(),
                sizes.as_mut_ptr(),
                &mut total,
            );

            assert_eq!(
                layouts.map(|l| (l.offset, l.format, l.width, l.height)),
                expected,
                "format {format}"
            );
            assert!(
                layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
                "format {format}"
            );
            assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
            assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
            assert_eq!(total, 24_072, "format {format}");
            assert!(subresource(&desc, 8).is_none(), "format {format}");
        }
    }

    /// A 4x4 texture filled from a title buffer through our list and queue,
    /// then read back from the host GPU.
    #[cfg(windows)]
    #[test]
    fn buffer_data_reaches_the_host_texture() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else {
            assert!(std::env::var_os("VICTORY_COMPARE_RECORDING").is_none(), "physical adapter required");
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let iid = &RESOURCE_IIDS[0];
        const COPY_DEST: u32 = 0x400;
        let (mut image, mut source) = (null, null);
        let rgba = texture(4, 4, 28, 1);
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &rgba,
                COPY_DEST,
                null.cast(),
                iid,
                &mut image
            ),
            S_OK
        );
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &buffer(1024),
                0,
                null.cast(),
                iid,
                &mut source
            ),
            S_OK
        );
        let (data, _) = buffer_bytes(source).unwrap();
        // SAFETY: the buffer holds 1024 bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }

        let queue_iid = guid(
            0x0ec870a6,
            0x5d7e,
            0x4c22,
            [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
        );
        let allocator_iid = guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32; 4];
        assert_eq!(
            crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
            S_OK
        );
        assert_eq!(
            crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
            S_OK
        );
        assert_eq!(
            crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
            S_OK
        );
        if std::env::var_os("VICTORY_COMPARE_RECORDING").is_some() {
            let wanted = std::env::var_os("VICTORY_THIN").is_some_and(|v| v == "1");
            assert_eq!(crate::list::thin::on(), wanted, "requested recording mode not active");
        }

        #[repr(C)]
        struct Location {
            resource: This,
            kind: u32,
            footprint: PlacedFootprint,
        }
        let rows = PlacedFootprint {
            offset: 0,
            format: 28,
            width: 4,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let to = Location {
            resource: image,
            kind: 0,
            footprint: PlacedFootprint { offset: 0, ..rows },
        };
        let from = Location {
            resource: source,
            kind: 1,
            footprint: rows,
        };
        type Copy =
            extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
        slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
        if std::env::var_os("VICTORY_COMPARE_RECORDING").is_some() {
            crate::queue::before_sync();
            crate::host::settle_now(0);
        }

        // Read the host texture back into a readback buffer.
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        let (_, before) = host_transition(image, 0x800).unwrap();
        // The upload list holds the texture until it is reset.
        if std::env::var_os("VICTORY_COMPARE_RECORDING").is_none() {
            assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
        }
        use windows::core::Interface;
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows,
        };
        let out_from = Location {
            resource: host_image.as_raw().cast_const().cast(),
            kind: 0,
            footprint: to.footprint,
        };
        // SAFETY: an open list, live resources, locations in the host layout.
        unsafe {
            back.list.ResourceBarrier(&[crate::host::transition(
                host_image,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            back.list.CopyTextureRegion(
                (&raw const out_to).cast(),
                0,
                0,
                0,
                (&raw const out_from).cast(),
                None,
            );
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
        }
        if std::env::var_os("VICTORY_COMPARE_RECORDING").is_some() {
            assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
            eprintln!("actual thin={} : 64 authored texel bytes matched", crate::list::thin::on());
        }
    }

    /// Exercise actual graphics clear/copy calls in the same order through
    /// immediate and thin list tables. The thin recording retains the
    /// explicit copy source even if the caller releases it before close.
    #[cfg(windows)]
    #[test]
    #[ignore = "physical D3D12 comparison; run once per VICTORY_THIN mode"]
    fn ordered_target_clears_and_copies_survive_recording() {
        use windows::Win32::Graphics::Direct3D12::*;
        let host = crate::host::host().expect("physical GPU required");
        let null = std::ptr::null();
        let rgba = ResourceDesc { flags: 1, ..texture(4, 4, 28, 1) };
        let make = || {
            let mut image = null;
            assert_eq!(create_committed(null, &PROPERTIES, 0, &rgba, 4, null.cast(), &RESOURCE_IIDS[0], &mut image), S_OK);
            image
        };
        let source = make();
        let targets = [make(), make()];
        let queue_iid = guid(0x0ec870a6, 0x5d7e, 0x4c22, [0x8c,0xfc,0x5b,0xaa,0xe0,0x76,0x16,0xed]);
        let allocator_iid = guid(0x6102dee4, 0xaf59, 0x4b09, [0xb9,0x99,0xb4,0x4d,0x73,0xf0,0x9b,0x24]);
        let list_iid = guid(0x5b160d0f, 0xac1b, 0x4185, [0x8b,0xa8,0xb3,0xae,0x42,0xa5,0xa4,0x55]);
        let (mut queue, mut allocator, mut list) = (null, null, null);
        let queue_desc = [0u32;4];
        assert_eq!(crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue), S_OK);
        assert_eq!(crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator), S_OK);
        assert_eq!(crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list), S_OK);
        let thin = std::env::var_os("VICTORY_THIN").is_some_and(|v| v == "1");
        assert_eq!(crate::list::thin::on(), thin);
        let mut record = [0u64;16];
        let handle = record.as_mut_ptr() as u64;
        crate::descriptor::create_rtv(null, source, null.cast(), handle);
        type Clear = extern "system" fn(This, u64, *const [f32;4], u32, *const u8);
        type Copy = extern "system" fn(This, This, This);
        for (target, color) in targets.into_iter().zip([[1.,0.,0.,1.],[0.,1.,0.,1.]]) {
            slot::<Clear>(list, 0x1a0)(list, handle, &color, 0, null.cast());
            slot::<Copy>(list, 0x88)(list, target, source);
        }
        // The recorded clear arguments must not refer back to this record.
        crate::descriptor::create_rtv(null, targets[0], null.cast(), handle);
        if thin {
            assert!(slot::<Release>(source, 0x10)(source) > 0, "copy source must remain owned by the recording");
        }
        assert_eq!(slot::<extern "system" fn(This)->HRESULT>(list, 0x48)(list), S_OK);
        slot::<extern "system" fn(This,u32,*const This)>(queue,0x50)(queue,1,&list);
        crate::queue::before_sync();
        crate::host::settle_now(0);
        if !thin {
            assert_eq!(slot::<Release>(source, 0x10)(source), 0);
        }
        let readback = host.read_back_buffer(2048).unwrap();
        let back = host.new_list().unwrap();
        for (i, target) in targets.into_iter().enumerate() {
            let native = host_resource(target).unwrap();
            let (_, before) = host_transition(target, 0x800).unwrap();
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(native.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(readback.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: i as u64 * 1024,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: 4, Height: 4, Depth: 1, RowPitch: 256,
                        },
                    }
                },
            };
            unsafe {
                back.list.ResourceBarrier(&[crate::host::transition(native, D3D12_RESOURCE_STATES(before as i32), D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                back.list.CopyTextureRegion(&dst,0,0,0,&src,None);
            }
            // These location structures do not own the resource references
            // after recording; release our temporary clones.
            drop(std::mem::ManuallyDrop::into_inner(src.pResource));
            drop(std::mem::ManuallyDrop::into_inner(dst.pResource));
        }
        back.close();
        host.execute_sync_internal(&back);
        unsafe {
            let mut mapped = std::ptr::null_mut();
            readback.Map(0,None,Some(&mut mapped)).unwrap();
            let bytes = std::slice::from_raw_parts(mapped.cast::<u8>(),2048);
            for (i, color) in [[255,0,0,255],[0,255,0,255]].into_iter().enumerate() {
                for row in 0..4 {
                    let at = i*1024+row*256;
                    for pixel in bytes[at..at+16].chunks_exact(4) {
                        assert_eq!(pixel, color, "target {i}, row {row}");
                    }
                }
            }
            readback.Unmap(0,None);
            assert!(host.device.GetDeviceRemovedReason().is_ok());
        }
        for target in targets { slot::<Release>(target,0x10)(target); }
        slot::<Release>(list,0x10)(list);
        slot::<Release>(allocator,0x10)(allocator);
        slot::<Release>(queue,0x10)(queue);
        eprintln!("actual thin={thin}: 128 graphics clear/copy bytes matched");
    }

    /// A 16-bit depth texture the title also asks unordered access for gets
    /// a colour twin, and the host copies one into the other, both ways: a
    /// pattern put into the twin is copied to the depth texture, the twin
    /// is overwritten with zeros, and the pattern comes back from the depth
    /// texture. A copy the host does not allow ends the test (with the
    /// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
    /// build).
    #[cfg(windows)]
    #[test]
    fn a_depth_texture_and_its_twin_copy_into_each_other() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 55, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // Both R16 typeless: one a depth texture, one with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (53, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four 16-bit texels, 256 bytes apart as copies place
        // them: the pattern, then as many zeros.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..8 {
                pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(2048).unwrap();
        // SAFETY: the buffer's mapping, 2048 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
            std::ptr::write_bytes(data.add(1024), 0, 1024);
        }
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();

        // A texture's one subresource; the four rows of a buffer at `offset`.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(53),
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let (written, tested, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;
        let list = host.new_list().unwrap();
        // SAFETY: an open list and live resources; the two textures are one
        // size in one format family.
        unsafe {
            let l = &list.list;
            // The pattern into the twin, the twin into the depth texture.
            l.ResourceBarrier(&[moved(twin, written, dest), moved(host_depth, tested, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyResource(host_depth, twin);
            // Zeros over the twin, then the depth texture back into it.
            l.ResourceBarrier(&[moved(twin, source, dest)]);
            l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
            l.ResourceBarrier(&[moved(host_depth, dest, source)]);
            l.CopyResource(twin, host_depth);
            // The twin read back; both textures to the states they had.
            l.ResourceBarrier(&[moved(twin, dest, source)]);
            l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
            l.ResourceBarrier(&[
                moved(twin, source, written),
                moved(host_depth, source, tested),
            ]);
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for row in 0..4 {
            let at = row * 256;
            assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
        }
    }

    /// A depth texture with a stencil plane that the title also asks
    /// unordered access for gets a twin of the stencil plane, and what
    /// shaders write there is in the stencil plane once the list is closed:
    /// a pattern put into the twin is read back from the plane.
    #[cfg(windows)]
    #[test]
    fn a_stencil_planes_twin_reaches_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 45, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(twin) = twin_resource(depth) else {
            return; // twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
        // R24G8 typeless with depth, R8 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (60, 4));

        // Four rows of four texels, 256 bytes apart as copies place them.
        let mut pattern = vec![0u8; 1024];
        for row in 0..4 {
            for b in 0..4 {
                pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
            }
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            // Room for the rows as the host places them (512 bytes apart
            // for the stencil plane on NVIDIA, not 256).
            Width: 4096,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .unwrap();
        }
        let readback = readback.unwrap();
        // How the host lays the stencil plane (subresource 1) out in a buffer.
        let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query writing one footprint.
        unsafe {
            host.device
                .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
        }
        let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(60),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };

        // A subresource of a texture; rows of a buffer.
        let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let moved = crate::host::transition;

        // The pattern into the twin, where a shader would write it.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(twin, written, dest)]);
            l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
            l.ResourceBarrier(&[moved(twin, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twin: closing it copies the
        // twin into the stencil plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The stencil plane read back from the state the list left it in.
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources; a whole subresource.
        unsafe {
            let l = &back.list;
            l.ResourceBarrier(&[moved(host_depth, state, source)]);
            let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[moved(host_depth, source, state)]);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 4096,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
        };
        let pitch = plane.Footprint.RowPitch as usize;
        for row in 0..4 {
            let (at, from) = (row * pitch, row * 256);
            assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
        }
    }

    /// The depth plane of a depth-stencil texture is drawn from the plane's
    /// twin when the list that wrote the twin closes: class numbers are put
    /// into the twin of a texture in the console's 16-bit depth-stencil
    /// format, and draws with the depth test "equal" at the depth the
    /// title's lighting computes for a class (the number times the float
    /// nearest 1/65535) then cover the texels of that class and no other.
    #[cfg(windows)]
    #[test]
    fn a_depth_planes_twin_is_drawn_into_the_plane() {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
        use windows::core::s;
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        const DEPTH_WRITE: u32 = 0x10;
        let desc = ResourceDesc {
            flags: 6,
            ..texture(4, 4, 118, 1)
        };
        let mut depth = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &desc,
                DEPTH_WRITE,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut depth
            ),
            S_OK
        );
        let host_depth = host_resource(depth).unwrap();
        let Some(plane) = twin_plane_resource(depth) else {
            return; // these twins are turned off
        };
        // SAFETY: live resources.
        let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
        // R24G8 typeless with depth, R16 typeless with unordered access.
        assert_eq!((d.Format.0, d.Flags.0), (44, 2));
        assert_eq!((t.Format.0, t.Flags.0), (53, 4));

        // Four rows of four class numbers (16 bits each), 256 bytes apart
        // as copies place them. 128 and 129 are the classes whose 24-bit
        // depth lies nearest a half step.
        const CLASSES: [u16; 16] = [
            8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
        ];
        let mut pattern = vec![0u8; 1024];
        for (i, class) in CLASSES.into_iter().enumerate() {
            let at = i / 4 * 256 + i % 4 * 2;
            pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
        }
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: the buffer's mapping, 1024 bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
        let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        // The colour target the draws cover: 4x4, 8 bits a texel.
        let target = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT(61),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut made,
                    )
                    .unwrap();
            }
            made.unwrap()
        };
        let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: DXGI_FORMAT(format),
                Width: 4,
                Height: 4,
                Depth: 1,
                RowPitch: 256,
            },
        };
        // A texture's one subresource; rows of a buffer.
        let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: placed,
                },
            }
        };
        let (written, source, dest, tested, drawn) = (
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let moved = crate::host::transition;

        // The class numbers into the twin, where a shader would write them.
        let fill = host.new_list().unwrap();
        // SAFETY: an open list and live resources.
        unsafe {
            let l = &fill.list;
            l.ResourceBarrier(&[moved(plane, written, dest)]);
            l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
            l.ResourceBarrier(&[moved(plane, dest, written)]);
        }
        fill.close();
        host.execute(&[&fill]);

        // A list in which a shader writes the twins: closing it draws the
        // depth plane's twin into the plane.
        let list = host.new_list().unwrap();
        assert!(list.twin_use(depth, true, true));
        list.twins_written();
        list.close();
        host.execute(&[&list]);

        // The draws: a triangle over the target at the depth of a class,
        // as the title's lighting places its rectangles.
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float z = float(number) * asfloat(0x37800080);
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT(61);
        // SAFETY: plain creation; the description points at live data.
        let (signature, pipeline) = unsafe {
            let signature: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&signature),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // As the title's lighting: test "equal", nothing written.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT(45),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState =
                host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (signature, pipeline)
        };
        let state = host_copy(depth).unwrap().state.load(Relaxed);
        let state = D3D12_RESOURCE_STATES(state as i32);
        let colour = host.rtv(Some(&target), None);
        let depth_view = host.dsv(
            host_depth,
            Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT(45),
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                ..Default::default()
            }),
        );
        let back = host.new_list().unwrap();
        // SAFETY: an open list and live resources and views.
        unsafe {
            let l = &back.list;
            if state != tested {
                l.ResourceBarrier(&[moved(host_depth, state, tested)]);
            }
            l.ClearRenderTargetView(colour, &[0.0; 4], None);
            l.SetGraphicsRootSignature(&signature);
            l.SetPipelineState(&pipeline);
            l.OMSetRenderTargets(1, Some(&colour), false, Some(&depth_view));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            }]);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            // Classes 65 and 129 are drawn; the others are not.
            for class in [65u32, 129] {
                l.SetGraphicsRoot32BitConstant(0, class, 0);
                l.DrawInstanced(3, 1, 0, 0);
            }
            l.ResourceBarrier(&[moved(&target, drawn, source)]);
            let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
        let read = unsafe {
            readback
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut mapped),
                )
                .unwrap();
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
        };
        for (i, class) in CLASSES.into_iter().enumerate() {
            let covered = read[i / 4 * 256 + i % 4] != 0;
            let drawn = matches!(class, 65 | 129);
            assert_eq!(covered, drawn, "texel {i}, class {class}");
        }
    }

    #[test]
    fn committed_and_placed_resources_map_at_their_gpu_address() {
        let null = std::ptr::null();
        let mut committed = null;
        let hr = create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(256),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut committed,
        );
        assert_eq!(hr, S_OK);
        let mut data = std::ptr::null_mut();
        assert_eq!(
            slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
            S_OK
        );
        assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
        // SAFETY: the buffer is at least 256 zeroed bytes.
        assert_eq!(unsafe { *data.add(255) }, 0);
        assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

        let heap = heap(4 * KIB_64);
        let place = |offset, desc: &ResourceDesc, out: &mut This| {
            create_placed(
                null,
                heap,
                offset,
                desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                out,
            )
        };
        let mut placed = null;
        assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
        // SAFETY: a heap we made.
        let base = unsafe { (&*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
        assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
        let mut other = null;
        assert_eq!(
            place(4 * KIB_64, &buffer(1), &mut other),
            E_INVALIDARG,
            "past the end"
        );
        assert_eq!(
            place(100, &buffer(1), &mut other),
            E_INVALIDARG,
            "misaligned"
        );
        // The resource keeps the heap alive.
        assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
        assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
    }

    #[test]
    fn texture_floor_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(texture_floor_bytes(None), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(4 * GIB)), GIB);
        assert_eq!(texture_floor_bytes(Some(6 * GIB)), 6 * GIB / 4);
        assert_eq!(texture_floor_bytes(Some(8 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(12 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(24 * GIB)), 2 * GIB);
        assert_eq!(texture_floor_bytes(Some(32 * GIB)), 2 * GIB);
    }

    /// The texture queue's line: the budget less 768 MiB or 5 %, never under
    /// 90 % of it.
    #[test]
    fn room_line_follows_the_budget() {
        const MIB: u64 = 1 << 20;
        // 10,600 MB: 768 MiB free (92.8 %), not 1,060 MB.
        assert_eq!(line_for(10_600 * MIB), 9_832 * MIB);
        // 24 GB: 5 % free.
        assert_eq!(line_for(24_000 * MIB), 22_800 * MIB);
        // 6 GB: 90 % (768 MiB would be more than a tenth).
        assert_eq!(line_for(6_000 * MIB), 6_000 * MIB / 100 * 90);
        assert_eq!(line_for(0), 0);
    }

    /// The room kept for render targets goes once the world's targets are
    /// made and have stopped growing, and comes back when they grow again.
    #[test]
    fn room_for_targets_is_given_up_once_they_settle() {
        const MIB: u64 = 1 << 20;
        let most = 3072 * MIB;
        // Before the world: kept, however long.
        assert_eq!(targets_kept(most, 652 * MIB, 60_000, 20_000), 2420 * MIB);
        // The world's first frames: still growing.
        assert_eq!(targets_kept(most, 2083 * MIB, 5_000, 20_000), 989 * MIB);
        // Settled: nothing kept.
        assert_eq!(targets_kept(most, 2432 * MIB, 20_000, 20_000), 0);
        // `VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS=0`: kept as before.
        assert_eq!(targets_kept(most, 2432 * MIB, 600_000, 0), 640 * MIB);

        // Growth of 64 MiB restarts the clock; less does not.
        assert_eq!(targets_seen(2000 * MIB, 1_000, 2050 * MIB, 9_000), (2000 * MIB, 1_000));
        assert_eq!(targets_seen(2000 * MIB, 1_000, 2064 * MIB, 9_000), (2064 * MIB, 9_000));
        // A fall lowers the record without restarting it, so growing back
        // counts as growth.
        let (last, since) = targets_seen(2400 * MIB, 1_000, 1000 * MIB, 9_000);
        assert_eq!((last, since), (1000 * MIB, 1_000));
        assert_eq!(targets_seen(last, since, 2400 * MIB, 30_000), (2400 * MIB, 30_000));

        // Without a number asked the reserve follows the card: a third of a
        // GTX 970's budget, given up once its 960x540 targets have settled.
        assert_eq!(targets_room_default(3336 * MIB), 1112 * MIB);
        assert_eq!(targets_room_default(11229 * MIB), 3072 * MIB);
        assert_eq!(targets_room_default(0), 3072 * MIB);
        let small = targets_room_default(3336 * MIB);
        assert_eq!(targets_kept(small, 1197 * MIB, 20_000, 20_000), 0);
        assert_eq!(targets_kept(small, 400 * MIB, 5_000, 20_000), 712 * MIB);
    }

    /// A placed texture viewed from a later level has a host copy of that
    /// and the smaller levels; a view from an earlier one gets another.
    #[cfg(windows)]
    #[test]
    fn a_placed_texture_is_kept_from_the_level_viewed() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if crate::host::host().is_none() || !held_only() {
            return;
        }
        // 256x256 BC7, nine levels, 4 KiB blocks.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = placed_bytes(&desc).unwrap();
        let part = placed_bytes_from(&desc, 2).unwrap();
        assert!(part * 8 < whole, "{part} of {whole}");
        assert_eq!(placed_bytes_from(&desc, 0), Some(whole));
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        let texture = texture_at(at as u64, &desc).unwrap();
        want_level(texture, 2);
        let copy = host_copy(texture).unwrap();
        // SAFETY: a live texture.
        let d = unsafe { copy.texture.GetDesc() };
        assert_eq!((copy.base, d.Width, d.Height, d.MipLevels), (2, 64, 64, 7));
        want_level(texture, 5);
        assert_eq!(host_copy(texture).unwrap().serial, copy.serial);
        want_level(texture, 0);
        let more = host_copy(texture).unwrap();
        // SAFETY: as above.
        let d = unsafe { more.texture.GetDesc() };
        assert_eq!((more.base, d.Width, d.MipLevels), (0, 256, 9));
        assert!(more.serial != copy.serial && more.grown.load(std::sync::atomic::Ordering::Relaxed));
    }
}
