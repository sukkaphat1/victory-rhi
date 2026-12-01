//! The first batch of shadowed functions (`VICTORY_HOOK_<NAME>=check`, or `VICTORY_HOOK_SHADOW_ALL=1`): the
//! descriptor creation wrappers and the small helpers around them (rhi-map 6.1), each with our model of what it does.
//!
//! In each, the title's function runs (through its trampoline); ours is then run on the same inputs, and what it would
//! call on the device is compared with what the original called (`calllog`), or its result with the original's.
//! Every model was written from the disassembly of the retail build; the doc comment of each says what it takes and
//! why running both is safe.
//!
//! What stays out of the batch, and why: the handle getters `0xCC2A60` / `0x14A6A30` (pop the free list), the
//! table copies and `0x4ECC940` / `0x343E80` (the XG layout; large and calls `XGSuggestSwizzleMode`), the small
//! format table lookup `0x4D9F3C0` (its first instructions are a relative jump: no room for a stub).

use victory_gpu::calllog::{self, Call};
use super::shadow::{self, FLUSH_VISIBLE, Shadow, base};
use super::tramp::{Jump, ShadowSite};
use super::{Site, descriptor_flush};
use std::sync::atomic::Ordering::Relaxed;

#[path = "texture_views.rs"]
mod texture_views;

// ---- reading the title's memory (inputs, and the globals the original reads too) ----

fn r8(a: usize) -> u8 {
    // SAFETY: a field of an object (or a global) the title's function itself reads at this address.
    unsafe { (a as *const u8).read_unaligned() }
}
fn r16(a: usize) -> u16 {
    // SAFETY: as `r8`.
    unsafe { (a as *const u16).read_unaligned() }
}
fn r32(a: usize) -> u32 {
    // SAFETY: as `r8`.
    unsafe { (a as *const u32).read_unaligned() }
}
fn r64(a: usize) -> usize {
    // SAFETY: as `r8`.
    unsafe { (a as *const usize).read_unaligned() }
}
/// `n` bytes at `ptr` (none for a null pointer).
fn bytes(ptr: usize, n: usize) -> Option<Vec<u8>> {
    // SAFETY: a description the title passed, of the size the device method reads.
    (ptr != 0).then(|| unsafe { std::slice::from_raw_parts(ptr as *const u8, n) }.to_vec())
}

/// The title's globals, as offsets in the image.
const SAMPLER_DELTA: usize = 0x75E_7010;
const GPU_REMAP_CPU_BASE: usize = 0x9E1_DAC0;
const GPU_REMAP_SIZE: usize = 0x9E1_DAC8;
const GPU_REMAP_GPU_BASE: usize = 0x9E1_DAD0;
/// A word: texture views at or above this index (minus one) go to the placed path.
const SRV_LIMIT: usize = 0xA94_3AB8;

// ---- the shadowed functions ----

macro_rules! site {
    ($name:literal, $rva:literal, $expected:expr, $insns:expr, $jump:expr) => {
        ShadowSite { site: Site { name: $name, rva: $rva, expected: $expected }, insns: $insns, jump: $jump }
    };
}

// push rsi; sub rsp, 0x20; mov rsi, r8; mov r8, rdx; mov rdx, rcx (14 bytes): the two creation wrappers.
const WRAP_PROLOGUE: &[&[u8]] =
    &[&[0x56], &[0x48, 0x83, 0xEC, 0x20], &[0x4C, 0x89, 0xC6], &[0x49, 0x89, 0xD0], &[0x48, 0x89, 0xCA]];

/// `0x164EE0 (resource, SRV description, handle)`: `device->CreateShaderResourceView(resource, desc, handle)` (slot
/// `0x90`), then the flush `(handle, 0)`. Shadow-safe: the device call only records the view in the handle's slot,
/// the flush writes cache lines back; nothing is allocated and no title state changes. The first 14 bytes are
/// straight-line (no branch goes into them).
pub(super) static SRV: Shadow = Shadow::new(
    "SRV_CREATE",
    site!(
        "SRV_CREATE",
        0x164E_E0,
        &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x4C, 0x89, 0xC6, 0x49, 0x89, 0xD0, 0x48, 0x89, 0xCA, 0x48, 0x8B, 0x0D, 0x0B, 0x4E, 0x5F, 0x08, 0x49, 0x89, 0xF1, 0x48, 0x8B, 0x01, 0xFF, 0x90, 0x90, 0x00, 0x00, 0x00],
        WRAP_PROLOGUE,
        Jump::Abs12
    ),
);

/// `0x4ECC800 (resource description 56 bytes, view description 64 bytes, handle)`: device slot `0x230` (a view of
/// memory the title placed), then the flush `(handle, 0)`. Shadow-safe as `SRV_CREATE`.
pub(super) static PLACED_SRV: Shadow = Shadow::new(
    "PLACED_SRV_CREATE",
    site!(
        "PLACED_SRV_CREATE",
        0x4EC_C800,
        &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x4C, 0x89, 0xC6, 0x49, 0x89, 0xD0, 0x48, 0x89, 0xCA, 0x48, 0x8B, 0x0D, 0xEB, 0xD4, 0x88, 0x03, 0x49, 0x89, 0xF1, 0x48, 0x8B, 0x01, 0xFF, 0x90, 0x30, 0x02, 0x00, 0x00],
        WRAP_PROLOGUE,
        Jump::Abs12
    ),
);

/// `0x16475F0 (resource, UAV description, handle)`: device slot `0x98` with no counter resource, then the flush
/// `(handle, 0)`. Shadow-safe as `SRV_CREATE`. Only 11 bytes can move (the next instruction is rip-relative), so the
/// start is overwritten by a 5-byte jump to an island.
pub(super) static UAV: Shadow = Shadow::new(
    "UAV_CREATE",
    site!(
        "UAV_CREATE",
        0x164_75F0,
        &[0x56, 0x48, 0x83, 0xEC, 0x30, 0x49, 0x89, 0xD1, 0x48, 0x89, 0xCA, 0x48, 0x8B, 0x0D, 0xFE, 0x26, 0x11, 0x07, 0x4C, 0x89, 0xC6, 0x48, 0x8B, 0x01, 0x4C, 0x89, 0x44, 0x24, 0x20, 0x45, 0x31, 0xC0, 0xFF, 0x90, 0x98, 0x00, 0x00, 0x00],
        &[&[0x56], &[0x48, 0x83, 0xEC, 0x30], &[0x49, 0x89, 0xD1], &[0x48, 0x89, 0xCA]],
        Jump::Near5
    ),
);

/// `0x12B9800 (console sampler description 108 bytes, handle)`: device slot `0x1E8`, then the flush `(handle, 1)`
/// (the sampler copy). Shadow-safe as `SRV_CREATE`; 11 movable bytes, 5-byte jump.
pub(super) static SAMPLER: Shadow = Shadow::new(
    "SAMPLER_CREATE",
    site!(
        "SAMPLER_CREATE",
        0x12B_9800,
        &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xD6, 0x48, 0x89, 0xCA, 0x48, 0x8B, 0x0D, 0xEE, 0x04, 0x4A, 0x07, 0x49, 0x89, 0xF0, 0x48, 0x8B, 0x01, 0xFF, 0x90, 0xE8, 0x01, 0x00, 0x00],
        &[&[0x56], &[0x48, 0x83, 0xEC, 0x20], &[0x48, 0x89, 0xD6], &[0x48, 0x89, 0xCA]],
        Jump::Near5
    ),
);

/// `0x4ECC830 (pointer, type)`: type 0 writes the descriptor's cache lines back (nothing for the log but the call);
/// any other type is `device->CopyDescriptorsSimple(1, pointer + [0x75E7010], pointer, 1)` (slot `0xC0`). Shadow-safe:
/// it is the function the title already calls for every descriptor. The movable start is 9 bytes (a conditional jump
/// follows): 5-byte jump.
pub(super) static FLUSH: Shadow = Shadow::new(
    "DESCRIPTOR_FLUSH",
    ShadowSite {
        site: Site { name: "DESCRIPTOR_FLUSH", rva: descriptor_flush::SITE.rva, expected: descriptor_flush::SITE.expected },
        insns: &[&[0x48, 0x83, 0xEC, 0x28], &[0x49, 0x89, 0xC9], &[0x85, 0xD2]],
        jump: Jump::Near5,
    },
);

/// `0xCC2960 (texture view object, RTV description)`: the object's `+8` is the texture (`+0x3E` dimension code,
/// `+0x3C` array size, `+0x3F` format, `+0x41` multisample flag, `+0x20` the resource); a handle comes from the free
/// list (`0xCC2A60`) and is stored in the object's `+0x20`; then device slot `0xA0` with a description of 6 words
/// built from the texture and the title's description. Shadow-safe because ours does not pop the free list: it takes
/// the handle the original stored (read after the original returns) as an input, and checks everything else.
pub(super) static RTV: Shadow = Shadow::new(
    "RTV_CREATE",
    site!(
        "RTV_CREATE",
        0xCC_2960,
        &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x40, 0x48, 0x8D, 0x5C, 0x24, 0x20, 0x48, 0x89, 0xCF, 0x48, 0x89, 0xD6, 0x48, 0x89, 0xD9, 0xE8, 0xE6, 0x00, 0x00, 0x00],
        &[&[0x56], &[0x57], &[0x53], &[0x48, 0x83, 0xEC, 0x40], &[0x48, 0x8D, 0x5C, 0x24, 0x20]],
        Jump::Abs12
    ),
);

/// `0x14A6940 (texture view object, DSV description)`: as `RTV_CREATE` with the depth description (format, dimension,
/// flags = `[desc+0x10]` + 2 x (`[desc+0x11]` for the stencil formats `0x76` and `0x14`), union), device slot `0xA8`.
/// Shadow-safe on the same terms (the handle is the original's).
pub(super) static DSV: Shadow = Shadow::new(
    "DSV_CREATE",
    site!(
        "DSV_CREATE",
        0x14A_6940,
        &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x40, 0x48, 0x8D, 0x5C, 0x24, 0x28, 0x48, 0x89, 0xCF, 0x48, 0x89, 0xD6, 0x48, 0x89, 0xD9, 0xE8, 0xD6, 0x00, 0x00, 0x00],
        &[&[0x56], &[0x57], &[0x53], &[0x48, 0x83, 0xEC, 0x40], &[0x48, 0x8D, 0x5C, 0x24, 0x28]],
        Jump::Abs12
    ),
);

/// `0x4ECC890 (destination, source)`: copies a view description by its dimension (`[src+4]`): the 12 byte header and
/// the part of the union that dimension has. Pure memory copy. Shadow-safe: ours reads the same source bytes and
/// compares them with what the original wrote (nothing is written by ours).
static COPY: Shadow = Shadow::new(
    "SRV_DESC_COPY",
    site!(
        "SRV_DESC_COPY",
        0x4EC_C890,
        &[0x48, 0x8B, 0x02, 0x48, 0x89, 0x01, 0x48, 0xC1, 0xE8, 0x20, 0x44, 0x8B, 0x42, 0x08, 0xFF, 0xC8, 0x44, 0x89, 0x41, 0x08, 0x83, 0xF8, 0x09, 0x77, 0x42, 0x4C, 0x8D, 0x05, 0xEC, 0x19, 0x88, 0x01, 0x49, 0x63, 0x04, 0x80, 0x4C, 0x01, 0xC0, 0xFF, 0xE0],
        &[&[0x48, 0x8B, 0x02], &[0x48, 0x89, 0x01], &[0x48, 0xC1, 0xE8, 0x20], &[0x44, 0x8B, 0x42, 0x08]],
        Jump::Abs12
    ),
);

/// `0x4ECC8F0 (texture) -> GPU address`: `[tex+0x18]` (CPU address) mapped through the remap globals (`0x9E1DAC0` base,
/// `0x9E1DAC8` size, `0x9E1DAD0` GPU base): inside the range `cpu - base + gpu base`, else unchanged. When `[tex+0x20]`
/// is not null the title calls a virtual method first; ours leaves that case out (skipped, counted). Pure.
static GPU_ADDRESS: Shadow = Shadow::new(
    "VIEW_GPU_ADDRESS",
    site!(
        "VIEW_GPU_ADDRESS",
        0x4EC_C8F0,
        &[0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xC8, 0x48, 0x8B, 0x49, 0x20, 0x48, 0x85, 0xC9, 0x75, 0x30, 0x48, 0x8B, 0x40, 0x18, 0x48, 0x8B, 0x0D, 0xB5, 0x11, 0xF5, 0x04, 0x48, 0x39, 0xC1, 0x76, 0x05, 0x48, 0x83, 0xC4, 0x28, 0xC3, 0x48, 0x8B, 0x15, 0xAC, 0x11, 0xF5, 0x04, 0x48, 0x01, 0xCA, 0x48, 0x39, 0xC2, 0x76, 0xEC, 0x48, 0x29, 0xC8, 0x48, 0x03, 0x05, 0xA2, 0x11, 0xF5, 0x04],
        &[&[0x48, 0x83, 0xEC, 0x28], &[0x48, 0x89, 0xC8], &[0x48, 0x8B, 0x49, 0x20], &[0x48, 0x85, 0xC9]],
        Jump::Abs12
    ),
);

/// `0x4ECC510 (view object, mip, mode)`: picks the shader view of a texture (`obj+8`): builds the SRV description
/// (format `[tex+0x3F]`, mapping from `mode`, dimension 4 / 5 / 8 / 9 from the texture's shape) and creates it through
/// `0x164EE0` (when `word[tex+0x12] - 1 < word[0xA943AB8]`, the resource `[tex+0x20]`) or `0x4ECC800` (placed). Ours
/// reproduces the choice and the description; the placed path's resource description (made by the XG layout code) is
/// not compared. Shadow-safe: only creation calls, no allocation.
static CHOOSER: Shadow = Shadow::new(
    "TEXTURE_SRV",
    site!(
        "TEXTURE_SRV",
        0x4EC_C510,
        &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0xD0, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x79, 0x08, 0x48, 0x89, 0xCE, 0x0F, 0xB6, 0x47, 0x3F, 0x89, 0x44, 0x24, 0x28, 0x83, 0xFA, 0x0F, 0x0F, 0x84, 0x37, 0x01, 0x00, 0x00, 0xB9, 0x88, 0x16, 0x00, 0x00, 0x41, 0x83, 0xF8, 0x02, 0x0F, 0x85, 0x7B, 0x02, 0x00, 0x00, 0x89, 0x4C, 0x24, 0x30, 0x44, 0x0F, 0xB7, 0x47, 0x3C, 0x0F, 0xB6, 0x4F, 0x3E, 0x41, 0x83, 0xF8, 0x02, 0x41, 0x0F, 0x93, 0xC1, 0x45, 0x89, 0xCA, 0x80, 0xF9, 0x02, 0x0F, 0x83, 0x12, 0x01, 0x00, 0x00, 0x48, 0x8D, 0x5F, 0x38, 0x45, 0x84, 0xD2, 0x0F, 0x85, 0xE6, 0x01],
        &[&[0x41, 0x56], &[0x56], &[0x57], &[0x55], &[0x53], &[0x48, 0x81, 0xEC, 0xD0, 0x00, 0x00, 0x00]],
        Jump::Abs12
    ),
);

/// All of them, with their wrappers.
fn all() -> [(&'static Shadow, usize); 10] {
    [
        (&SRV, srv_w as *const () as usize),
        (&PLACED_SRV, placed_w as *const () as usize),
        (&UAV, uav_w as *const () as usize),
        (&SAMPLER, sampler_w as *const () as usize),
        (&FLUSH, flush_w as *const () as usize),
        (&RTV, rtv_w as *const () as usize),
        (&DSV, dsv_w as *const () as usize),
        (&COPY, copy_w as *const () as usize),
        (&GPU_ADDRESS, gpu_w as *const () as usize),
        (&CHOOSER, chooser_w as *const () as usize),
    ]
}

/// Installs checked shadows or explicit texture-view replacements before the title runs.
pub(super) fn install(base: usize, size: usize) {
    shadow::BASE.store(base, Relaxed);
    for (s, wrapper) in all() {
        if super::Mode::of(s.name) == super::Mode::On
            && let Some((i, target, end)) = texture_views::replacement(s)
        {
            // Keep the descriptor comparison experiment on the original.
            // The chooser requires the already-installed notification layer.
            if super::layer_descriptors::mode() == super::Mode::Check
                || (s.name == "TEXTURE_SRV" && !super::layer_descriptors::installed())
                || end > size {
                eprintln!("VIctory: {} replacement skipped: descriptor layer or globals unavailable", s.name);
                continue;
            }
            if shadow::install_replacement(base, size, s, target).is_ok() {
                texture_views::mark(i);
            }
            continue;
        }
        if !shadow::wanted(s.name) {
            continue;
        }
        if shadow::install(base, size, s, wrapper).is_ok() {
            if s.name == "DESCRIPTOR_FLUSH" {
                FLUSH_VISIBLE.store(true, Relaxed);
            }
            eprintln!("VIctory: VICTORY_HOOK_{}=check", s.name);
        }
    }
}

/// The shadow summary: one line of per-function figures (none when nothing is installed).
#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    let parts: Vec<String> =
        all().iter().filter(|(s, _)| s.stats.installed.load(Relaxed)
            && !texture_views::replacement(s).is_some_and(|(i,_,_)| texture_views::installed(i)))
            .map(|(s, _)| s.stats.line()).collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

#[cfg(feature = "diagnostics")]
pub(super) fn texture_view_summary() -> Option<String> { texture_views::summary() }

// ---- the wrapper machinery ----

/// Runs the original with the device-call log open, runs `model` into a second log, compares them.
fn shadowed<R>(
    s: &Shadow,
    run: impl FnOnce() -> R,
    model: impl FnOnce(&mut Vec<Call>),
    inputs: impl FnOnce() -> String,
) -> R {
    s.stats.calls.fetch_add(1, Relaxed);
    let (r, orig) = calllog::scope(run);
    let mut ours = Vec::new();
    model(&mut ours);
    s.stats.verdict_logs(&orig, &ours, inputs);
    r
}

/// What ours would call for the flush `(ptr, ty)`.
fn model_flush(log: &mut Vec<Call>, ptr: usize, ty: u32) {
    if FLUSH_VISIBLE.load(Relaxed) {
        log.push(Call::new(calllog::FLUSH, [u64::from(ty), 0, 0, 0], ptr as u64, None));
    }
    if ty != 0 {
        let delta = r64(base() + SAMPLER_DELTA);
        log.push(Call::new(calllog::COPY_SIMPLE, [1, ptr.wrapping_add(delta) as u64, ptr as u64, 1], 0, None));
    }
}

// ---- SRV 0x164EE0 ----

type Fn3 = extern "win64" fn(usize, usize, usize);

fn model_srv(log: &mut Vec<Call>, resource: usize, desc: Option<Vec<u8>>, handle: usize) {
    log.push(Call { desc, ..Call::new(calllog::CREATE_SRV, [resource as u64, 0, 0, 0], handle as u64, None) });
    model_flush(log, handle, 0);
}

extern "win64" fn srv_w(resource: usize, desc: usize, handle: usize) {
    // SAFETY: the stub is the title's function with this signature.
    let orig: Fn3 = unsafe { std::mem::transmute(SRV.original()) };
    shadowed(
        &SRV,
        || orig(resource, desc, handle),
        |log| model_srv(log, resource, bytes(desc, 40), handle),
        || format!("resource {resource:#x}, desc {desc:#x}, handle {handle:#x}"),
    );
}

// ---- placed SRV 0x4ECC800 ----

fn placed_call(slot: u16, res: usize, view: usize, handle: usize) -> Option<Call> {
    let (a, b) = (bytes(res, 56)?, bytes(view, 64)?);
    let mut all = a;
    all.extend_from_slice(&b);
    Some(Call::new(slot, [0, 0, 0, 56], handle as u64, Some(&all)))
}

extern "win64" fn placed_w(res: usize, view: usize, handle: usize) {
    // SAFETY: as `srv_w`.
    let orig: Fn3 = unsafe { std::mem::transmute(PLACED_SRV.original()) };
    shadowed(
        &PLACED_SRV,
        || orig(res, view, handle),
        |log| {
            log.extend(placed_call(calllog::PLACED_SRV, res, view, handle));
            model_flush(log, handle, 0);
        },
        || format!("resource desc {res:#x}, view desc {view:#x}, handle {handle:#x}"),
    );
}

// ---- UAV 0x16475F0 ----

extern "win64" fn uav_w(resource: usize, desc: usize, handle: usize) {
    // SAFETY: as `srv_w`.
    let orig: Fn3 = unsafe { std::mem::transmute(UAV.original()) };
    shadowed(
        &UAV,
        || orig(resource, desc, handle),
        |log| {
            log.push(Call {
                desc: bytes(desc, 40),
                ..Call::new(calllog::CREATE_UAV, [resource as u64, 0, 0, 0], handle as u64, None)
            });
            model_flush(log, handle, 0);
        },
        || format!("resource {resource:#x}, desc {desc:#x}, handle {handle:#x}"),
    );
}

// ---- sampler 0x12B9800 ----

extern "win64" fn sampler_w(desc: usize, handle: usize) {
    // SAFETY: the stub is the title's function with this signature.
    let orig: extern "win64" fn(usize, usize) = unsafe { std::mem::transmute(SAMPLER.original()) };
    shadowed(
        &SAMPLER,
        || orig(desc, handle),
        |log| {
            log.push(Call {
                desc: bytes(desc, 108),
                ..Call::new(calllog::CREATE_SAMPLER_X, [0; 4], handle as u64, None)
            });
            model_flush(log, handle, 1);
        },
        || format!("desc {desc:#x}, handle {handle:#x}"),
    );
}

// ---- flush 0x4ECC830 ----

extern "win64" fn flush_w(ptr: usize, ty: u32) {
    // SAFETY: as `sampler_w`.
    let orig: extern "win64" fn(usize, u32) = unsafe { std::mem::transmute(FLUSH.original()) };
    shadowed(
        &FLUSH,
        || {
            // The wrapper is where the flush is seen: its own entry first, then what the original calls.
            calllog::push(Call::new(calllog::FLUSH, [u64::from(ty), 0, 0, 0], ptr as u64, None));
            orig(ptr, ty)
        },
        |log| model_flush(log, ptr, ty),
        || format!("pointer {ptr:#x}, type {ty}"),
    );
}

// ---- RTV 0xCC2960 and DSV 0x14A6940 ----

fn words(w: &[u32; 6]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The RTV description ours builds for `(object, description)`: the texture's shape and the title's description.
fn rtv_words(tex: usize, desc: usize) -> [u32; 6] {
    let mut w = [0u32; 6];
    let override_format = r8(desc + 0xC);
    w[0] = u32::from(if override_format == 0 { r8(tex + 0x3F) } else { override_format });
    let dim_code = u32::from(r8(tex + 0x3E));
    let array = r16(tex + 0x3C);
    let multisampled = r8(tex + 0x41) != 0;
    if dim_code.wrapping_sub(1) < 2 {
        match (multisampled, array >= 2) {
            (true, true) => {
                w[1] = 7;
                (w[2], w[3]) = (r32(desc + 4), r32(desc + 8));
            }
            (true, false) => w[1] = 6,
            (false, false) => {
                w[1] = 4;
                w[2] = r32(desc);
            }
            (false, true) => {
                w[1] = 5;
                (w[2], w[3], w[4]) = (r32(desc), r32(desc + 4), r32(desc + 8));
            }
        }
    } else if dim_code == 3 {
        w[1] = 8;
        (w[2], w[3], w[4]) = (r32(desc), r32(desc + 4), r32(desc + 8));
    } else if dim_code == 0 {
        w[1] = 2;
    }
    w
}

fn dsv_words(tex: usize, desc: usize) -> [u32; 6] {
    let mut w = [0u32; 6];
    let format = u32::from(r8(tex + 0x3F));
    w[0] = format;
    let stencil = u8::from(format == 0x76 || format == 0x14);
    w[2] = u32::from(r8(desc + 0x10)) + u32::from(stencil & r8(desc + 0x11)) * 2;
    let array = r8(tex + 0x3E) != 3 && r16(tex + 0x3C) >= 2;
    if r8(tex + 0x41) != 0 {
        if array {
            w[1] = 6;
            (w[3], w[4]) = (r32(desc + 4), r32(desc + 8));
        } else {
            w[1] = 5;
        }
    } else if array {
        w[1] = 4;
        (w[3], w[4], w[5]) = (r32(desc), r32(desc + 4), r32(desc + 8));
    } else {
        w[1] = 3;
        w[3] = r32(desc);
    }
    w
}

/// The public view model has a defined RTV mapping for texture dimensions 1–3
/// and the device's D3D12 RTV dimensions 4–8. Unknown dimensions or formats
/// remain on the original path.
pub(super) fn supported_rtv_words(tex: usize, desc: usize) -> Option<[u32; 6]> {
    if tex == 0 || desc == 0 || tex.checked_add(0x42).is_none() || desc.checked_add(0x10).is_none()
    {
        return None;
    }
    let dimension = r8(tex + 0x3E);
    let array_size = r16(tex + 0x3C);
    let format = if r8(desc + 0xC) == 0 {
        r8(tex + 0x3F)
    } else {
        r8(desc + 0xC)
    };
    if !matches!(dimension, 1..=3) || array_size == 0 || format == 0 {
        return None;
    }
    let words = rtv_words(tex, desc);
    (matches!(words[1], 4..=8)).then_some(words)
}

/// The public view model emits only DSV dimensions 3–6 for the supported
/// texture dimensions 1–3. The descriptor flags include the documented
/// read-only stencil adjustment.
pub(super) fn supported_dsv_words(tex: usize, desc: usize) -> Option<[u32; 6]> {
    if tex == 0 || desc == 0 || tex.checked_add(0x42).is_none() || desc.checked_add(0x14).is_none()
    {
        return None;
    }
    let dimension = r8(tex + 0x3E);
    let array_size = r16(tex + 0x3C);
    let format = r8(tex + 0x3F);
    if !matches!(dimension, 1..=3) || array_size == 0 || format == 0 {
        return None;
    }
    let words = dsv_words(tex, desc);
    (matches!(words[1], 3..=6)).then_some(words)
}

fn model_view(log: &mut Vec<Call>, slot: u16, obj: usize, desc: usize, build: fn(usize, usize) -> [u32; 6]) {
    let tex = r64(obj + 8);
    let handle = r64(obj + 0x20);
    let resource = r64(tex + 0x20);
    log.push(Call::new(slot, [resource as u64, 0, 0, 0], handle as u64, Some(&words(&build(tex, desc)))));
}

extern "win64" fn rtv_w(obj: usize, desc: usize) {
    // SAFETY: as `sampler_w`.
    let orig: extern "win64" fn(usize, usize) = unsafe { std::mem::transmute(RTV.original()) };
    shadowed(
        &RTV,
        || orig(obj, desc),
        |log| model_view(log, calllog::CREATE_RTV, obj, desc, rtv_words),
        || format!("object {obj:#x}, desc {desc:#x}"),
    );
}

extern "win64" fn dsv_w(obj: usize, desc: usize) {
    // SAFETY: as `sampler_w`.
    let orig: extern "win64" fn(usize, usize) = unsafe { std::mem::transmute(DSV.original()) };
    shadowed(
        &DSV,
        || orig(obj, desc),
        |log| model_view(log, calllog::CREATE_DSV, obj, desc, dsv_words),
        || format!("object {obj:#x}, desc {desc:#x}"),
    );
}

// ---- description copy 0x4ECC890 ----

/// Where (offset, length) the copy writes for a source with dimension `dim` (`[src+4]`): the 12-byte header, then the
/// dimension's part of the union.
pub fn copy_ranges(dim: u32) -> Vec<(usize, usize)> {
    let mut v = vec![(0, 12)];
    if let Some(len) = copy_union_len(dim) {
        v.push((0x10, len));
    }
    v
}

fn copy_union_len(dim: u32) -> Option<usize> {
    match dim.wrapping_sub(1) {
        0 | 4 => Some(0x18),
        1 | 7 | 8 => Some(0xC),
        2 | 9 => Some(0x14),
        3 => Some(0x10),
        5 => Some(4),
        6 => Some(8),
        _ => None,
    }
}

extern "win64" fn copy_w(dst: usize, src: usize) {
    // SAFETY: as `sampler_w`.
    let orig: extern "win64" fn(usize, usize) = unsafe { std::mem::transmute(COPY.original()) };
    COPY.stats.calls.fetch_add(1, Relaxed);
    orig(dst, src);
    if dst != src && dst.abs_diff(src) < 0x28 {
        COPY.stats.skip(); // overlapping: the source may have changed under the copy
        return;
    }
    let ranges = copy_ranges(r32(src + 4));
    let (mut written, mut expected) = (Vec::new(), Vec::new());
    for (off, len) in ranges {
        written.extend(bytes(dst + off, len).unwrap_or_default());
        expected.extend(bytes(src + off, len).unwrap_or_default());
    }
    COPY.stats.verdict_values(&written, &expected, || format!("dst {dst:#x}, src {src:#x}, dimension {}", r32(src + 4)));
}

// ---- GPU address 0x4ECC8F0 ----

/// The CPU to GPU address remap: `cpu` inside `[base, base + size)` goes to `cpu - base + gpu`, otherwise unchanged.
pub fn remap(cpu: usize, base: usize, size: usize, gpu: usize) -> usize {
    if base > cpu || base.wrapping_add(size) <= cpu { cpu } else { (cpu - base).wrapping_add(gpu) }
}

extern "win64" fn gpu_w(tex: usize) -> usize {
    // SAFETY: as `sampler_w`.
    let orig: extern "win64" fn(usize) -> usize = unsafe { std::mem::transmute(GPU_ADDRESS.original()) };
    GPU_ADDRESS.stats.calls.fetch_add(1, Relaxed);
    if r64(tex + 0x20) != 0 {
        GPU_ADDRESS.stats.skip(); // a virtual method decides the address
        return orig(tex);
    }
    let result = orig(tex);
    let b = base();
    let ours = remap(r64(tex + 0x18), r64(b + GPU_REMAP_CPU_BASE), r64(b + GPU_REMAP_SIZE), r64(b + GPU_REMAP_GPU_BASE));
    GPU_ADDRESS.stats.verdict_values(&result, &ours, || format!("texture {tex:#x}, cpu {:#x}", r64(tex + 0x18)));
    result
}

// ---- texture view chooser 0x4ECC510 ----

/// What the chooser decided: the SRV description (40 bytes, with the ranges that are defined), or the placed view.
#[derive(Debug, PartialEq, Eq)]
pub enum Choice {
    /// `0x164EE0`: the description (the title's stack padding is not defined) and its defined ranges.
    Srv { desc: [u8; 40], defined: Vec<std::ops::Range<usize>> },
    /// `0x4ECC800`: the 64-byte view description; `gpu_known` says whether `[view + 0x28]` (the GPU address) is ours.
    Placed { view: [u8; 64], gpu_at: bool },
}

/// The texture's fields the chooser reads.
#[derive(Clone, Copy, Debug, Default)]
pub struct Texture {
    pub format: u8,        // +0x3F
    pub levels: u8,        // +0x42
    pub array: u16,        // +0x3C
    pub dim_code: u8,      // +0x3E
    pub flags44: u8,       // +0x44
    pub flags45: u8,       // +0x45
    pub sampler_limit_id: u16, // +0x12
}

fn put(buf: &mut [u8], at: usize, v: u32) {
    buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// The chooser's decision, from the texture's fields: pure (`limit` is the word at `0xA943AB8`, `gpu` the address from
/// `0x4ECC8F0`, or none when not known).
pub fn choose(t: &Texture, mip_arg: u32, mode: u32, limit: u16, gpu: Option<u64>) -> Choice {
    let (mut s, dim, union_len, mip, total) = texture_srv_fields(t, mip_arg, mode);
    let srv = (t.sampler_limit_id.wrapping_sub(1)) < limit;
    // A cube (dimension 9) of a texture that is not pre-tiled, placed, and not at its last mip: the shift of the
    // mip goes into the resource description, and the view starts at mip 0.
    let shifted = dim == 9 && t.flags44 & 0x10 == 0 && !srv && mip != total.wrapping_sub(1);
    if srv && !shifted {
        return Choice::Srv { desc: s, defined: vec![0..12, 16..16 + union_len] };
    }
    if shifted {
        put(&mut s, 16, 0);
    }
    let mut view = [0u8; 64];
    for (off, len) in copy_ranges(dim) {
        view[off..off + len].copy_from_slice(&s[off..off + len]);
    }
    if let Some(g) = gpu {
        view[0x28..0x30].copy_from_slice(&g.to_le_bytes());
    }
    put(&mut view, 0x3C, if t.flags45 & 0x40 != 0 { 0xFFFF_FFFC } else { 3 });
    Choice::Placed { view, gpu_at: gpu.is_some() }
}

/// Shared field construction; the live native SRV path does not allocate
/// the comparison-only vector of defined ranges.
fn texture_srv_fields(t: &Texture, mip_arg: u32, mode: u32) -> ([u8; 40], u32, usize, u32, u32) {
    let fmt = u32::from(t.format);
    let total = u32::from(t.levels);
    let mip = if mip_arg == 0xF { total.wrapping_sub(1) } else { mip_arg };
    let mapping = if mode == 2 { 0x1688 } else { (mode & 0xFFFF_EFFF) ^ 0x1924 };
    let arr = u32::from(t.array);
    let code = t.dim_code;
    let multi = arr >= 2;
    let mut s = [0u8; 40];
    put(&mut s, 0, fmt);
    put(&mut s, 8, mapping);
    let levels = total.wrapping_sub(mip);
    let plane = u32::from(t.format == 0x16);
    let union_len;
    let dim;
    if (multi && code < 2) || (code == 2 && arr >= 7) || (t.flags45 as i8) < 0 {
        dim = 5;
        put(&mut s, 16, mip);
        put(&mut s, 20, levels);
        put(&mut s, 24, 0);
        put(&mut s, 28, if code == 3 { 1 } else { arr });
        put(&mut s, 32, plane);
        put(&mut s, 36, 0);
        union_len = 24;
    } else if code == 2 {
        dim = 9;
        put(&mut s, 16, mip);
        put(&mut s, 20, levels);
        put(&mut s, 24, 0);
        union_len = 12;
    } else if code == 3 && multi {
        dim = 8;
        put(&mut s, 16, mip);
        put(&mut s, 20, levels);
        put(&mut s, 24, 0);
        union_len = 12;
    } else {
        dim = 4;
        put(&mut s, 16, mip);
        put(&mut s, 20, levels);
        put(&mut s, 24, plane);
        put(&mut s, 28, 0);
        union_len = 16;
    }
    put(&mut s, 4, dim);
    (s, dim, union_len, mip, total)
}

fn read_texture(tex: usize) -> Texture {
    Texture {
        format: r8(tex + 0x3F),
        levels: r8(tex + 0x42),
        array: r16(tex + 0x3C),
        dim_code: r8(tex + 0x3E),
        flags44: r8(tex + 0x44),
        flags45: r8(tex + 0x45),
        sampler_limit_id: r16(tex + 0x12),
    }
}

extern "win64" fn chooser_w(obj: usize, mip: u32, mode: u32) {
    // SAFETY: as `sampler_w`.
    let orig: extern "win64" fn(usize, u32, u32) = unsafe { std::mem::transmute(CHOOSER.original()) };
    shadowed(
        &CHOOSER,
        || orig(obj, mip, mode),
        |log| {
            let tex = r64(obj + 8);
            let handle = r64(obj + 0x18);
            let b = base();
            let t = read_texture(tex);
            let limit = r16(b + SRV_LIMIT);
            let resource = r64(tex + 0x20);
            // The GPU address ours knows is the plain remap (a null `[tex+0x20]`); otherwise it stays out of the check.
            let gpu = (resource == 0).then(|| {
                remap(r64(tex + 0x18), r64(b + GPU_REMAP_CPU_BASE), r64(b + GPU_REMAP_SIZE), r64(b + GPU_REMAP_GPU_BASE))
                    as u64
            });
            match choose(&t, mip, mode, limit, gpu) {
                Choice::Srv { desc, defined } => {
                    log.push(
                        Call::new(calllog::CREATE_SRV, [resource as u64, 0, 0, 0], handle as u64, Some(&desc))
                            .caring(&defined),
                    );
                    model_flush(log, handle, 0);
                }
                Choice::Placed { view, gpu_at } => {
                    // The 56-byte resource description (the XG layout's) is not compared; the view's GPU address
                    // is when ours knows it.
                    let mut all = vec![0u8; 56];
                    all.extend_from_slice(&view);
                    let mut call = Call::new(calllog::PLACED_SRV, [0, 0, 0, 56], handle as u64, Some(&all)).caring(&[56..120]);
                    if !gpu_at {
                        call = call.ignoring(&[(56 + 0x28)..(56 + 0x30)]);
                    }
                    log.push(call);
                    model_flush(log, handle, 0);
                }
            }
        },
        || format!("object {obj:#x}, mip {mip:#x}, mode {mode}"),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tex() -> Texture {
        Texture { format: 0x1C, levels: 10, array: 1, dim_code: 1, flags44: 0, flags45: 0, sampler_limit_id: 1 }
    }

    fn word(b: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
    }

    #[test]
    fn a_plain_texture_gets_a_2d_view_on_the_srv_path() {
        // limit 5: id 1 -> (1 - 1) < 5: the SRV path.
        let Choice::Srv { desc, defined } = choose(&tex(), 0, 2, 5, None) else { panic!("not the SRV path") };
        assert_eq!((word(&desc, 0), word(&desc, 4), word(&desc, 8)), (0x1C, 4, 0x1688));
        assert_eq!((word(&desc, 16), word(&desc, 20), word(&desc, 24), word(&desc, 28)), (0, 10, 0, 0));
        assert_eq!(defined, vec![0..12, 16..32]);
        // mode other than 2: the mapping is derived from it; mip 0xF is the last mip.
        let Choice::Srv { desc, .. } = choose(&tex(), 0xF, 0x1234, 5, None) else { panic!() };
        assert_eq!(word(&desc, 8), (0x1234 & 0xFFFF_EFFF) ^ 0x1924);
        assert_eq!((word(&desc, 16), word(&desc, 20)), (9, 1));
        // the 0x16 format asks for plane slice 1
        let t = Texture { format: 0x16, ..tex() };
        let Choice::Srv { desc, .. } = choose(&t, 0, 2, 5, None) else { panic!() };
        assert_eq!(word(&desc, 24), 1);
    }

    #[test]
    fn arrays_cubes_and_volumes() {
        let t = Texture { array: 6, ..tex() };
        let Choice::Srv { desc, defined } = choose(&t, 0, 2, 5, None) else { panic!() };
        assert_eq!((word(&desc, 4), word(&desc, 28)), (5, 6), "2d array of 6");
        assert_eq!(defined[1], 16..40);
        let cube = Texture { dim_code: 2, flags44: 0x10, ..tex() };
        let Choice::Srv { desc, defined } = choose(&cube, 0, 2, 5, None) else { panic!() };
        assert_eq!(word(&desc, 4), 9);
        assert_eq!(defined[1], 16..28);
        let volume = Texture { dim_code: 3, array: 4, ..tex() };
        let Choice::Srv { desc, .. } = choose(&volume, 0, 2, 5, None) else { panic!() };
        assert_eq!(word(&desc, 4), 8);
        // a sign bit in +0x45 forces the array form, and a volume then has one slice
        let forced = Texture { dim_code: 3, flags45: 0x80, ..tex() };
        let Choice::Srv { desc, .. } = choose(&forced, 0, 2, 5, None) else { panic!() };
        assert_eq!((word(&desc, 4), word(&desc, 28)), (5, 1));
        // a cube array of 7 or more
        let big = Texture { dim_code: 2, array: 7, ..tex() };
        let Choice::Srv { desc, .. } = choose(&big, 0, 2, 5, None) else { panic!() };
        assert_eq!(word(&desc, 4), 5);
    }

    #[test]
    fn the_placed_path_and_the_shifted_cube() {
        // limit 0: nothing is below it: placed.
        let Choice::Placed { view, gpu_at } = choose(&tex(), 0, 2, 0, Some(0x1122_3344_5566)) else { panic!() };
        assert!(gpu_at);
        assert_eq!((word(&view, 0), word(&view, 4), word(&view, 8)), (0x1C, 4, 0x1688));
        assert_eq!(&view[0x28..0x30], &0x1122_3344_5566u64.to_le_bytes());
        assert_eq!(word(&view, 0x3C), 3);
        let t = Texture { flags45: 0x40, ..tex() };
        let Choice::Placed { view, gpu_at } = choose(&t, 0, 2, 0, None) else { panic!() };
        assert!(!gpu_at);
        assert_eq!(word(&view, 0x3C), 0xFFFF_FFFC);
        // a cube at mip 3 of 10, not pre-tiled, placed: the view starts at mip 0
        let cube = Texture { dim_code: 2, ..tex() };
        let Choice::Placed { view, .. } = choose(&cube, 3, 2, 0, None) else { panic!() };
        assert_eq!((word(&view, 4), word(&view, 16), word(&view, 20)), (9, 0, 7));
        // at the last mip, or pre-tiled, it is not shifted
        let Choice::Placed { view, .. } = choose(&cube, 9, 2, 0, None) else { panic!() };
        assert_eq!(word(&view, 16), 9);
        let tiled = Texture { flags44: 0x10, ..cube };
        let Choice::Placed { view, .. } = choose(&tiled, 3, 2, 0, None) else { panic!() };
        assert_eq!(word(&view, 16), 3);
    }

    #[test]
    fn every_site_moves_movable_bytes_and_plans() {
        use super::super::tramp::{moved_bytes, plan};
        for (s, wrapper) in all() {
            let moved = moved_bytes(&s.site).unwrap_or_else(|e| panic!("{e}"));
            assert!(moved.len() >= s.site.jump.len(), "{}", s.name);
            // As if the image held the expected bytes: the plan builds, the stub resumes after the moved bytes.
            let p = plan(&s.site, s.site.site.expected, 0x1_4000_0000, 0x1_4F00_0000, 0x1_4F00_0100, wrapper)
                .unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(p.stub.len(), moved.len() + 14, "{}", s.name);
            assert_eq!(p.island.is_some(), s.site.jump == Jump::Near5, "{}", s.name);
        }
        // every function has its own name
        let mut names: Vec<_> = all().iter().map(|(s, _)| s.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 10);
    }

    #[test]
    fn copy_ranges_by_dimension() {
        assert_eq!(copy_ranges(0), vec![(0, 12)]);
        assert_eq!(copy_ranges(4), vec![(0, 12), (0x10, 0x10)]);
        assert_eq!(copy_ranges(5), vec![(0, 12), (0x10, 0x18)]);
        assert_eq!(copy_ranges(9), vec![(0, 12), (0x10, 0xC)]);
        assert_eq!(copy_ranges(6), vec![(0, 12), (0x10, 4)]);
        assert_eq!(copy_ranges(7), vec![(0, 12), (0x10, 8)]);
        assert_eq!(copy_ranges(10), vec![(0, 12), (0x10, 0x14)]);
        assert_eq!(copy_ranges(11), vec![(0, 12)]);
    }

    #[test]
    fn the_address_remap() {
        assert_eq!(remap(0x500, 0x1000, 0x100, 0x9000), 0x500, "below the range");
        assert_eq!(remap(0x1000, 0x1000, 0x100, 0x9000), 0x9000);
        assert_eq!(remap(0x10FF, 0x1000, 0x100, 0x9000), 0x90FF);
        assert_eq!(remap(0x1100, 0x1000, 0x100, 0x9000), 0x1100, "the end is outside");
    }

    #[test]
    fn views_are_built_from_the_texture() {
        // A fake texture: format 0x1C, dimension code 1, array 1, 2d. Fields at the title's offsets.
        let mut t = vec![0u8; 0x80];
        t[0x3F] = 0x1C;
        t[0x3E] = 1;
        t[0x3C] = 1;
        let mut desc = vec![0u8; 0x20];
        desc[0] = 7; // mip slice
        let w = rtv_words(t.as_ptr() as usize, desc.as_ptr() as usize);
        assert_eq!(w, [0x1C, 4, 7, 0, 0, 0]);
        desc[0xC] = 0x2A; // a format override
        assert_eq!(rtv_words(t.as_ptr() as usize, desc.as_ptr() as usize)[0], 0x2A);
        // arrays
        t[0x3C] = 4;
        desc[0..12].copy_from_slice(&[1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]);
        assert_eq!(rtv_words(t.as_ptr() as usize, desc.as_ptr() as usize)[..5], [0x2A, 5, 1, 2, 3]);
        // depth: stencil format 0x76 with the stencil bit
        t[0x3F] = 0x76;
        t[0x3C] = 1;
        desc[0x10] = 1;
        desc[0x11] = 1;
        let d = dsv_words(t.as_ptr() as usize, desc.as_ptr() as usize);
        assert_eq!((d[0], d[1], d[2], d[3]), (0x76, 3, 3, 1));
        t[0x3F] = 0x28; // not a stencil format
        assert_eq!(dsv_words(t.as_ptr() as usize, desc.as_ptr() as usize)[2], 1);
    }
}
