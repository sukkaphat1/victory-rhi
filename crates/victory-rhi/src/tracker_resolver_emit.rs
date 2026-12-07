//! Callback-free graphics emission for the already-admitted sealed
//! first-use resolver. The ordinary tracker model remains the only
//! barrier encoder. No native pressure callback can run in this path.
use super::{m, rd, wr, Host, Range, Flavor, GFX, Mode, shadow};
use crate::{batch2, batch3, tracker_close::{read, writable}};

pub(crate) fn emit_supported(base: usize, size: usize) -> bool {
    // The resolver installs before batch2/3. Respect their requested
    // comparison/replacement modes, including SHADOW_ALL, rather than
    // silently bypass an independently selected observation.
    let sites = batch2::resolver_emit_sites();
    let check = |rva: usize, expected: &[u8]| {
        rva.checked_add(expected.len()).is_some_and(|end| end <= size)
            && base.checked_add(rva).and_then(read::<[u8;16]>)
                .is_some_and(|bytes| bytes.as_slice() == expected)
    };
    sites.into_iter().chain([batch3::resolver_append_site()]).all(|site| {
        Mode::of(site.name) == Mode::Off && !shadow::wanted(site.name)
            && check(site.rva, site.expected)
    })
        && check(0x4dbffb0, super::LAYOUT_BYTES)
        && check(0x4dc0050, super::BARRIER_THUNK_BYTES)
        && check(0x99f0, super::TEX_BARRIER_BYTES)
}

/// Preflight every pass before the first write. A two-plane split that
/// would flush between its passes is not partially replaced.
fn prepare(ctx: usize, tex: usize, old: u32, new: u32, range: Range) -> Option<usize> {
    let from = old & 0xffff;
    let to = new & 0xffff;
    if from > 0x22 || to > 0x22 || from == 0x1c { return None; }
    let list = ctx.checked_add(m::LIST_GFX)?;
    let end = list.checked_add(m::L_GROUP_COUNT + 24)?;
    let tex_end = tex.checked_add(0x44)?;
    if ctx == 0 || tex == 0 || (tex < end && ctx < tex_end) { return None; }
    let flags = read::<u16>(tex.checked_add(0x10)?)?;
    let resource = read::<usize>(tex.checked_add(0x20)?)?;
    let mode = read::<u8>(ctx.checked_add(m::CTX_MODE)?)?;
    if resource == 0 || mode > 2 { return None; }
    let (kind, count_off, stride, records, passes) = if flags & 0x1f80 == 0x980 {
        let [lo, hi, dim, fmt, _, _, levels] = read::<[u8;7]>(tex + 0x3c)?;
        let slices = if dim == 3 { 1 } else { u16::from_le_bytes([lo,hi]) };
        // B194 emits either a full single-subresource sentinel or a
        // narrowed explicit range with zeroed low w2 bits. Do not
        // interpret arbitrary full/partial shapes here.
        if levels == 0 || levels > 15 || slices == 0 || slices > 2047 { return None; }
        if range == m::FULL {
            if levels != 1 || slices != 1 { return None; }
        } else {
            let rect = m::Rect::of(range)?;
            if rect.mips != 1 || rect.slices != 1 || rect.levels != u32::from(levels)
                || rect.first_mip >= u32::from(levels) || rect.first_slice >= u32::from(slices)
                || range.w2 >= 0xf000 || range.w2 & 0xfff != 0 { return None; }
        }
        let dual = read::<u8>(tex + 0xe)? & 0x40 != 0 && matches!(fmt,0x14|0x76);
        let (_, _, passes, _) = m::texture_values(mode, old, new, dual);
        (1, m::L_TEX_COUNT, 64, m::L_TEX_BARRIERS, passes)
    } else {
        if range != m::FULL { return None; }
        (2, m::L_BUF_COUNT, 40, m::L_BUF_BARRIERS, 1)
    };
    let [groups, globals, textures, buffers] = read::<[u32;4]>(list + m::L_GROUP_COUNT)?;
    // Opaque global-group payloads are not part of this replacement.
    if globals != 0 || batch3::resolver_groups_valid(list)? != groups { return None; }
    let count = if kind == 1 { textures } else { buffers };
    let last = if groups == 0 { 0 } else {
        read::<u32>(list + m::L_GROUPS + (groups as usize-1)*16)?
    };
    let next_group = groups.checked_add(u32::from(last != kind))?;
    let next_count = count.checked_add(passes)?;
    if next_group == 0 || next_group > m::MAX_GROUPS || next_count > m::MAX_BARRIERS {
        return None;
    }
    let group_at = list + m::L_GROUPS + (next_group as usize-1)*16;
    let first = list + records + (count as usize+1)*stride;
    if !writable(group_at,16) || !writable(first,passes as usize*stride)
        || !writable(ctx + m::CTX_FLAGS,1) || read::<u8>(ctx + m::CTX_FLAGS).is_none()
        || !writable(list + count_off,4) { return None; }
    Some(list)
}

/// The default context is owned by the original close thread throughout
/// this call. All writes have been bounded and there is no external
/// callback between admission and publication. Unexpected callback
/// selection is a contract failure, not permission to replay the emit.
pub(super) struct NoCallbacks;
impl Host for NoCallbacks {
    fn r8(&self, a: usize) -> u8 { rd(a) }
    fn r16(&self, a: usize) -> u16 { rd(a) }
    fn r32(&self, a: usize) -> u32 { rd(a) }
    fn r64(&self, a: usize) -> u64 { rd(a) }
    fn w8(&mut self, a: usize, v: u8) { wr(a,v) }
    fn w16(&mut self, a: usize, v: u16) { wr(a,v) }
    fn w32(&mut self, a: usize, v: u32) { wr(a,v) }
    fn w64(&mut self, a: usize, v: u64) { wr(a,v) }
    fn g(&self, _: usize) -> usize { unexpected() }
    fn skip(&mut self) { unexpected() }
    fn barrier_overflow(&mut self, _: Flavor, _: usize, _: usize) { unexpected() }
    fn pool_grow(&mut self, _: usize, _: u64) -> usize { unexpected() }
    fn call_virtual_emit(&mut self, _: usize, _: usize, _: usize, _: u32, _: u32, _: Range) { unexpected() }
    fn call_alias_member_compute(&mut self, _: usize, _: u32, _: usize, _: Range, _: u32) { unexpected() }
}
fn unexpected() -> ! {
    eprintln!("VIctory: unexpected callback in admitted resolver barrier append; refusing replay");
    std::process::abort()
}

pub(crate) fn try_emit(ctx: usize, tex: usize, old: u32, new: u32, range: Range) -> bool {
    // The original emitter returns immediately for equal low state
    // words other than UAV usage 5; no resource/array access is needed.
    if old & 0xffff == new & 0xffff && old & 0xffff != 5 { return true; }
    let Some(list) = prepare(ctx, tex, old, new, range) else { return false; };
    m::emit_texture(&mut NoCallbacks, GFX, list, tex, old, new, range);
    true
}
