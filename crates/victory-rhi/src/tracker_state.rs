//! Replace the documented tracker range/usage family, preserving original
//! memory and calling conventions. The layer comparison model uses the same
//! arithmetic; no resolver, allocation or record retirement is substituted.
use super::*;
const COUNT: usize = 6;
const TRACK_COUNT: usize = 0xA94_3AB8;
static STATS: [RingReplacement; COUNT] = [const { RingReplacement::new() }; COUNT];

pub(super) fn replacement(s: &Shadow) -> Option<(usize, usize, usize)> {
    Some(match s.name {
        "USAGE_SYNC" => (0, sync as *const () as usize, 0),
        "USAGE_ACCESS" => (1, access as *const () as usize, 0),
        "RANGE_PACK" => (2, pack as *const () as usize, 0),
        "RANGE_SELECT" => (3, select as *const () as usize, 0),
        "RANGE_DEFAULT" => (4, default_range as *const () as usize, 0),
        "TRACK_RECORD_SIZE" => (5, size as *const () as usize, TRACK_TABLE + 8),
        _ => return None,
    })
}

#[cfg(feature = "diagnostics")]
pub(super) fn installed(i: usize) -> bool {
    STATS[i].installed.load(Relaxed)
}
pub(super) fn mark_installed(i: usize) {
    STATS[i].installed.store(true, Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary() -> Option<String> {
    let parts: Vec<_> = super::all()
        .iter()
        .filter_map(|(site, _)| {
            let (i, _, _) = replacement(site)?;
            let s = &STATS[i];
            installed(i).then(|| {
                format!(
                    "{} {} handled, {} original fallback",
                    site.name,
                    s.handled.load(Relaxed),
                    s.fallback.load(Relaxed)
                )
            })
        })
        .collect();
    (!parts.is_empty()).then(|| parts.join("; "))
}

fn handled<T>(i: usize, value: T) -> T {
    STATS[i].handled.fetch_add(1, Relaxed);
    value
}
fn fallback(i: usize) {
    STATS[i].fallback.fetch_add(1, Relaxed);
}

extern "win64" fn sync(usage: u32, edx: u32, r8d: u32) -> u32 {
    handled(0, usage_sync(usage as u16, edx as u8 != 0, r8d != 0))
}
extern "win64" fn access(usage: u32, edx: u32) -> u32 {
    handled(1, usage_access(usage as u16, edx != 0))
}

// These checks bound arithmetic and disallow an ambiguous overlapping
// copy. They do not certify arbitrary pointers; the original caller owns
// the live input, texture and output.
fn extent(at: usize, len: usize) -> Option<()> {
    (at != 0 && at.checked_add(len).is_some()).then_some(())
}

fn range_bytes(inp: usize, out: usize, tex: usize, choose: bool) -> Option<[u8; 6]> {
    extent(out, 6)?;
    if choose {
        extent(tex, 0x12)?;
        if r16(tex + 0x10) & 0x1F80 != 0x0980 {
            // The default branch does not read the input range.
            return Some(DEFAULT_RANGE);
        }
    }
    extent(inp, 6)?;
    if inp.abs_diff(out) < 6 {
        return None;
    }
    // SAFETY: caller's range, checked disjoint from output.
    let bytes = unsafe { (inp as *const [u8; 6]).read_unaligned() };
    if u16::from_le_bytes([bytes[4], bytes[5]]) <= 0xEFFF {
        return Some(bytes);
    }
    extent(tex, 0x43)?;
    // Do not normalize in place if the output would overwrite the texture.
    if out < tex + 0x43 && tex < out + 6 {
        return None;
    }
    Some(range_pack(bytes, &range_tex(tex)))
}

fn write_range(out: usize, bytes: [u8; 6]) {
    // SAFETY: the original output contract, after preflight of its extent.
    unsafe {
        (out as *mut [u8; 6]).write_unaligned(bytes);
    }
}

fn range_call(i: usize, site: &Shadow, inp: usize, out: usize, tex: usize, choose: bool) {
    if let Some(bytes) = range_bytes(inp, out, tex, choose) {
        write_range(out, bytes);
        handled(i, ());
    } else {
        fallback(i);
        // SAFETY: existing checked trampoline and original ABI.
        let original: extern "win64" fn(usize, usize, usize) =
            unsafe { std::mem::transmute(site.original()) };
        original(inp, out, tex);
    }
}
extern "win64" fn pack(inp: usize, out: usize, tex: usize) {
    range_call(2, &RANGE_PACK, inp, out, tex, false)
}
extern "win64" fn select(inp: usize, out: usize, tex: usize) {
    range_call(3, &RANGE_SELECT, inp, out, tex, true)
}
extern "win64" fn default_range(out: usize) {
    if extent(out, 6).is_some() {
        write_range(out, DEFAULT_RANGE);
        handled(4, ());
    } else {
        fallback(4);
        let original: extern "win64" fn(usize) =
            unsafe { std::mem::transmute(RANGE_DEFAULT.original()) };
        original(out);
    }
}

fn checked_size(id: u32, count: usize, table: usize) -> Option<usize> {
    let i = usize::from(id as u16).checked_sub(1)?;
    if i >= count {
        return None;
    }
    extent(table, count.checked_mul(8)?)?;
    let rec = r64(table + i * 8);
    extent(rec, 0x82)?;
    Some(record_size(r16(rec + 0x80)) as usize)
}
extern "win64" fn size(id: u32) -> usize {
    if let Some(n) = checked_size(id, r64(gp(TRACK_COUNT)), r64(gp(TRACK_TABLE))) {
        handled(5, n)
    } else {
        fallback(5);
        let original: extern "win64" fn(u32) -> usize =
            unsafe { std::mem::transmute(TRACK_RECORD_SIZE.original()) };
        original(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    static CALLS: AtomicU64 = AtomicU64::new(0);
    extern "win64" fn original_range(_: usize, _: usize, _: usize) {
        CALLS.fetch_add(1, Relaxed);
    }
    struct Restore<'a>(&'a Shadow, usize);
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            self.0.tramp.store(self.1, Relaxed);
        }
    }
    fn install_stub(site: &Shadow) -> Restore<'_> {
        Restore(
            site,
            site.tramp
                .swap(original_range as *const () as usize, Relaxed),
        )
    }

    #[test]
    fn tracker_state19_usage_exact_argument_widths() {
        // Independent expected values from the documented usage maps,
        // including low byte vs full dword flags and invalid ids.
        assert_eq!(sync(0x10002, 0x100, 1), 0x80);
        assert_eq!(sync(2, 1, 0), 0x88);
        assert_eq!(sync(0, 1, 1), 1);
        assert_eq!(sync(34, 0, 0), 1);
        assert_eq!(access(0x10011, 0x100), 0x20);
        assert_eq!(access(17, 0), 0x40);
        assert_eq!(access(34, 1), 0);
        assert_eq!(access(22, 0), 0x8000_0000);
    }

    #[test]
    fn tracker_state19_live_ranges_write_exact_six_bytes_or_fallback() {
        let _p = install_stub(&RANGE_PACK);
        let _s = install_stub(&RANGE_SELECT);
        let old_calls = CALLS.load(Relaxed);
        let mut tex = [0u8; 0x43];
        tex[0x10..0x12].copy_from_slice(&0x0980u16.to_le_bytes());
        tex[0x3c..0x3e].copy_from_slice(&3u16.to_le_bytes());
        tex[0x3e] = 2;
        tex[0x3f] = 0x14;
        tex[0x42] = 5;
        let explicit = [0x21u8, 0, 0x42, 0, 0x12, 0x20];
        let whole = [0xffu8; 6];
        let mut dst = [0xa5u8; 8];
        let out = dst.as_mut_ptr() as usize + 1;
        pack(explicit.as_ptr() as usize, out, tex.as_ptr() as usize);
        assert_eq!(dst, [0xa5, 0x21, 0, 0x42, 0, 0x12, 0x20, 0xa5]);
        select(whole.as_ptr() as usize, out, tex.as_ptr() as usize);
        assert_eq!(dst, [0xa5, 0, 0, 0x75, 0, 3, 0x50, 0xa5]);
        tex[0x3e] = 3;
        pack(whole.as_ptr() as usize, out, tex.as_ptr() as usize);
        assert_eq!(dst, [0xa5, 0, 0, 0x35, 0, 1, 0x50, 0xa5]);
        tex[0x10] = 0;
        tex[0x11] = 0;
        select(0, out, tex.as_ptr() as usize);
        assert_eq!(dst, [0xa5, 0, 0, 0x21, 0, 1, 0x10, 0xa5]);
        default_range(out);
        assert_eq!(dst, [0xa5, 0, 0, 0x21, 0, 1, 0x10, 0xa5]);
        assert_eq!(CALLS.load(Relaxed), old_calls);
        let before = dst;
        pack(out, out, tex.as_ptr() as usize);
        pack(out - 1, out, tex.as_ptr() as usize);
        pack(whole.as_ptr() as usize, out, 0);
        assert_eq!(dst, before);
        assert_eq!(CALLS.load(Relaxed), old_calls + 3);
    }

    #[test]
    fn tracker_state19_record_size_respects_live_table_bounds() {
        let mut a = [0u8; 0x82];
        let mut b = [0u8; 0x82];
        a[0x80..].copy_from_slice(&1u16.to_le_bytes());
        b[0x80..].copy_from_slice(&25u16.to_le_bytes());
        let table = [a.as_ptr() as usize, b.as_ptr() as usize, 0];
        let p = table.as_ptr() as usize;
        assert_eq!(checked_size(1, 3, p), Some(18));
        assert_eq!(checked_size(0x10002, 3, p), Some(48));
        assert_eq!(checked_size(0, 3, p), None);
        assert_eq!(checked_size(3, 3, p), None);
        assert_eq!(checked_size(4, 3, p), None);
        assert_eq!(checked_size(1, usize::MAX, p), None);
        assert_eq!(checked_size(1, 3, 0), None);
    }
}
