//! Bounded ownership and lowering of the documented enhanced group ABI.
//! This is the host list path, not replacement of a title RHI entrypoint.
use crate::{host, object::This, resource};
use std::sync::{Arc, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

const MAX_GROUPS: usize = 256;
const MAX_RECORDS: usize = 1024;
const TEX: u32 = 1;
const BUF: u32 = 2;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_TRACKER_BARRIER_GROUPS")
            .ok()
            .as_deref()
            == Some("1")
    })
}

fn stride(kind: u32) -> Option<usize> {
    match kind {
        TEX => Some(8),
        BUF => Some(5),
        _ => None,
    }
}
fn resource_at(kind: u32, record: &[u64]) -> This {
    record[if kind == TEX { 3 } else { 2 }] as This
}
pub(super) struct Snapshot {
    pub(super) words: Vec<u64>,
    pub(super) resources: Vec<This>,
}
fn counts(kind: u32, count: usize, totals: &mut [usize; 2]) -> Option<usize> {
    let stride = stride(kind)?;
    if count == 0 || count > MAX_RECORDS {
        return None;
    }
    let total = &mut totals[kind as usize - 1];
    *total = total.checked_add(count)?;
    if *total > MAX_RECORDS {
        return None;
    }
    count.checked_mul(stride)
}

/// Consume every temporary header and record before returning to the caller.
/// Reject foreign objects and incomplete group lists before taking references.
pub(super) fn capture(count: u32, groups: *const u8) -> Option<Snapshot> {
    let n = count as usize;
    if n == 0 || n > MAX_GROUPS || groups.is_null() {
        return None;
    }
    let header_len = n.checked_mul(16)?;
    (groups as usize).checked_add(header_len)?;
    let mut headers = vec![0u8; header_len];
    if !host::read_into(groups, &mut headers) {
        return None;
    }
    let mut snapshot = Snapshot {
        words: Vec::new(),
        resources: Vec::new(),
    };
    let mut totals = [0usize; 2];
    for header in headers.chunks_exact(16) {
        let tag = u64::from_le_bytes(header[..8].try_into().ok()?);
        let (kind, count) = (tag as u32, (tag >> 32) as usize);
        let at = u64::from_le_bytes(header[8..].try_into().ok()?) as usize;
        let nwords = counts(kind, count, &mut totals)?;
        let bytes = nwords.checked_mul(8)?;
        if at == 0 || at.checked_add(bytes).is_none() {
            return None;
        }
        let mut contents = vec![0u8; bytes];
        if !host::read_into(at as *const u8, &mut contents) {
            return None;
        }
        snapshot.words.push(tag);
        let start = snapshot.words.len();
        snapshot.words.extend(
            contents
                .chunks_exact(8)
                .map(|word| u64::from_le_bytes(word.try_into().unwrap())),
        );
        for record in snapshot.words[start..].chunks_exact(stride(kind)?) {
            let r = resource_at(kind, record);
            // The original caller owns a live reference during this call.
            if r.is_null() || !resource::is_resource(r) {
                return None;
            }
            snapshot.resources.push(r);
        }
    }
    Some(snapshot)
}

struct Group<'a> {
    kind: u32,
    records: &'a [u64],
}
fn parse(count: u32, words: &[u64]) -> Option<Vec<Group<'_>>> {
    if count == 0 || count as usize > MAX_GROUPS {
        return None;
    }
    let mut totals = [0usize; 2];
    let mut rest = words;
    let mut groups = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let (&tag, tail) = rest.split_first()?;
        let kind = tag as u32;
        let n = counts(kind, (tag >> 32) as usize, &mut totals)?;
        let records = tail.get(..n)?;
        rest = tail.get(n..)?;
        groups.push(Group { kind, records });
    }
    rest.is_empty().then_some(groups)
}

// The creator's usage table and the installed D3D12 definitions agree
// for these exact color layouts and access pairs. No queue/depth guesses.
fn color_state(layout: u32, access: u32) -> Option<u32> {
    match (layout, access) {
        (2, 8) => Some(D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32),
        (3, 16) => Some(D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32),
        (6, 128) => Some(
            (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)
                .0 as u32,
        ),
        (7, 2048) => Some(D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32),
        (8, 1024) => Some(D3D12_RESOURCE_STATE_COPY_DEST.0 as u32),
        _ => None,
    }
}
fn whole_color_state(record: &[u64]) -> Option<u32> {
    let r: &[u64; 8] = record.try_into().ok()?;
    if r[0] & 0x8000_0000_8000_0000 != 0
        || r[4] != 0xFFFF_FFFF
        || r[5] != 0
        || r[6] != 0
        || r[7] as u32 != 0
    {
        return None;
    }
    color_state(r[2] as u32, r[1] as u32)?;
    color_state((r[2] >> 32) as u32, (r[1] >> 32) as u32)
}

// Preflight the entire group. Do not create a host texture as a side
// effect of a barrier, or apply half of an unsupported group.
fn plan(group: &Group<'_>) -> Option<Vec<(Arc<resource::HostTexture>, u32)>> {
    if group.kind != TEX {
        return None;
    }
    let mut result = Vec::new();
    let mut distinct = std::collections::HashSet::new();
    for r in group.records.chunks_exact(8) {
        let state = whole_color_state(r)?;
        let object = resource_at(TEX, r);
        // CPU-filled copies may be remade or sourced from another target.
        // Only host-owned targets have the required stable content contract.
        if !resource::is_resource(object) || resource::title_fills(object) {
            return None;
        }
        let copy = resource::made_copy(object)?;
        let before = color_state(r[2] as u32, r[1] as u32)?;
        if copy.flags() & 2 != 0
            || copy.base != 0
            || copy.tiled.is_some()
            || host::legal_for(copy.flags(), before) != before
            || host::legal_for(copy.flags(), state) != state
            || !distinct.insert(copy.texture.as_raw() as usize)
        {
            return None;
        }
        result.push((copy, state));
    }
    Some(result)
}

/// Retain the prior global UAV wait, and preserve group order if a proven
/// transition is inserted. With no supported transitions, emit just the
/// old single wait. Unknown groups/ranges remain conservative.
pub(super) fn execute(
    list: &host::HostList,
    count: u32,
    words: &[u64],
    mut wait: impl FnMut(),
) -> bool {
    let Some(groups) = parse(count, words) else {
        return false;
    };
    let mut needs_wait = true;
    for group in groups {
        if needs_wait {
            wait();
            needs_wait = false;
        }
        if let Some(transitions) = plan(&group) {
            for (copy, state) in transitions {
                list.settle(&copy, state);
            }
            needs_wait = true;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn enhanced_groups19_stream_is_bounded_and_ordered() {
        let mut words = vec![u64::from(BUF) | 1 << 32];
        words.extend([1, 2, 3, 4, 5]);
        words.push(u64::from(TEX) | 1 << 32);
        words.extend([11, 12, 13, 14, 15, 16, 17, 18]);
        let parsed = parse(2, &words).unwrap();
        assert_eq!(parsed[0].kind, BUF);
        assert_eq!(parsed[0].records, &[1, 2, 3, 4, 5]);
        assert_eq!(parsed[1].kind, TEX);
        assert_eq!(parsed[1].records, &[11, 12, 13, 14, 15, 16, 17, 18]);
        assert!(parse(1, &words).is_none());
        assert!(parse(2, &words[..words.len() - 1]).is_none());
        assert!(parse(1, &[1 << 32, 0, 0]).is_none());
        assert!(parse(1, &[u64::from(TEX) | 1025 << 32]).is_none());
        let mut excessive = vec![u64::from(BUF) | 1024 << 32];
        excessive.resize(1 + 1024 * 5, 0);
        excessive.push(u64::from(BUF) | 1 << 32);
        excessive.extend([0; 5]);
        assert!(parse(2, &excessive).is_none());
    }
    #[test]
    fn enhanced_groups19_only_whole_color_transitions_lower() {
        let r = [
            1 | 1 << 32,
            16 | 128 << 32,
            3 | 6 << 32,
            1,
            0xFFFF_FFFF,
            0,
            0,
            0,
        ];
        assert_eq!(whole_color_state(&r), Some(0xC0));
        let mut b = r;
        b[2] = 3 | 8 << 32;
        b[1] = 16 | 1024 << 32;
        assert_eq!(whole_color_state(&b), Some(0x400));
        b[4] = 1;
        assert_eq!(whole_color_state(&b), None);
        b = r;
        b[7] = 1;
        assert_eq!(whole_color_state(&b), None);
        b = r;
        b[0] |= 0x80000000;
        assert_eq!(whole_color_state(&b), None);
        b = r;
        b[2] = 3 | 5 << 32;
        assert_eq!(whole_color_state(&b), None);
        b = r;
        b[1] = 16 | 0xC0 << 32;
        assert_eq!(whole_color_state(&b), None);
    }
    #[test]
    fn enhanced_groups19_capture_copies_and_checks_resources() {
        let buffer = resource::test_buffer(64);
        let mut records = [1u64, 2, buffer as u64, 0, u64::MAX];
        let mut header = [u64::from(BUF) | 1 << 32, records.as_ptr() as u64];
        let shot = capture(1, header.as_ptr().cast()).unwrap();
        let expected = records;
        records.fill(0);
        header[1] = records.as_ptr() as u64;
        assert_eq!(shot.resources, [buffer]);
        assert_eq!(shot.words[1..], expected);
        assert!(capture(1, header.as_ptr().cast()).is_none());
        header[1] = 1;
        assert!(capture(1, header.as_ptr().cast()).is_none());
        assert!(capture(1, std::ptr::null()).is_none());
        assert_eq!(resource::resource_release(buffer), 0);
    }
}
