//! The bounded, already-documented buffer-barrier recording path.
//! These entrypoints preserve the title's existing arrays and list ABI.
//! The original retains ownership of lazy allocation, array-pressure flushes,
//! the tracker, list close/reset, and submission.
use super::{barrier_slot, usage_access, usage_sync};

const GROUPS: usize = 0xA0;
const RECORDS: usize = 0x11178; // first record is RECORDS + 40
const COUNTERS: usize = 0x1B1A0;
const MAX_GROUPS: u32 = 256;
const MAX_RECORDS: u32 = 1024;
const MAX_RECORD_END: usize = COUNTERS + 24;

struct Append {
    obj: usize,
    group: usize,
    count: u32,
    first: bool,
    record: usize,
    words: [u64; 5],
    group_total: u32,
    record_total: u32,
    ctx_flags: usize,
    flags: u8,
}

/// Preflight all inputs before touching title memory. A valid original call
/// provides live pointers to the recording-thread context, descriptor and
/// resource wrapper. Only the documented non-pressure array path is taken.
unsafe fn prepare_append(obj: usize, desc_ptr: usize) -> Option<Append> {
    if obj == 0 || desc_ptr == 0 { return None; }
    obj.checked_add(MAX_RECORD_END)?;
    let ctx_flags = obj.checked_sub(0x12780)?.checked_add(0x24)?;
    // SAFETY: the original entrypoint's ABI provides the live memory; the
    // range/count checks below bound every read into the known arrays.
    unsafe {
        let read32 = |at: usize| (at as *const u32).read_unaligned();
        let read64 = |at: usize| (at as *const u64).read_unaligned();
        let groups = read32(obj + COUNTERS);
        let records = read32(obj + COUNTERS + 12);
        if groups > MAX_GROUPS || records >= MAX_RECORDS || (groups == 0 && records != 0) {
            return None;
        }
        let last = if groups == 0 { 0 } else {
            read32(obj + GROUPS + (groups as usize - 1) * 16)
        };
        if last > 2 { return None; }
        let (group_total, fresh, record_total) = barrier_slot(groups, last, records)?;
        let group = obj + GROUPS + (group_total as usize - 1) * 16;
        let record = obj + RECORDS + record_total as usize * 40;
        let seen = if fresh { 0 } else { read32(group + 4) };
        // An existing buffer group must name the contiguous suffix of the
        // same array. Do not extend unknown/external storage.
        if seen > records { return None; }
        if seen != 0 {
            let expected = obj + RECORDS + (records - seen + 1) as usize * 40;
            if read64(group + 8) != expected as u64 { return None; }
        }
        let desc = read64(desc_ptr) as usize;
        if desc == 0 { return None; }
        desc.checked_add(0x20)?;
        let tex = read64(desc + 8) as usize;
        let wrapper = read64(desc + 0x18) as usize;
        if tex == 0 || wrapper == 0 { return None; }
        let flag = *(tex.checked_add(0x12295)? as *const u8) != 0;
        let resource = read64(wrapper.checked_add(0x20)?);
        if resource == 0 { return None; }
        let before = (desc as *const u16).read_unaligned();
        let after = ((desc + 0x10) as *const u16).read_unaligned();
        let pair = |a: u32, b: u32| u64::from(a) | (u64::from(b) << 32);
        Some(Append {
            obj, group, count: seen + 1, first: seen == 0, record,
            words: [
                pair(usage_sync(before, flag, false), usage_sync(after, flag, false)),
                pair(usage_access(before, false), usage_access(after, false)),
                resource, 0, u64::MAX,
            ],
            group_total, record_total, ctx_flags,
            flags: *(ctx_flags as *const u8) | 2,
        })
    }
}

/// Return false before any write when the original must handle the call.
pub(super) unsafe fn append(obj: usize, desc: usize) -> bool {
    let Some(p) = (unsafe { prepare_append(obj, desc) }) else { return false };
    // SAFETY: every write was preflighted against the original context/array
    // contract; no allocation, callback or fallible operation follows.
    unsafe {
        let write32 = |at: usize, v: u32| (at as *mut u32).write_unaligned(v);
        let write64 = |at: usize, v: u64| (at as *mut u64).write_unaligned(v);
        write64(p.group, 2 | (u64::from(p.count) << 32));
        if p.first { write64(p.group + 8, p.record as u64); }
        for (i, word) in p.words.into_iter().enumerate() {
            write64(p.record + i * 8, word);
        }
        write32(p.obj + COUNTERS + 12, p.record_total);
        write32(p.obj + COUNTERS, p.group_total);
        (p.ctx_flags as *mut u8).write(p.flags);
    }
    true
}

#[derive(Clone, Copy)]
pub(super) struct Flush {
    pub(super) list: usize,
    obj: usize,
    entry: usize,
    count: u32,
}

/// The existing list is required. The original makes a list lazily if it
/// does not yet exist. Forward the group's exact original pointer and count:
/// normal and thin list methods already consume these arguments at the call.
pub(super) unsafe fn prepare_flush(obj: usize) -> Option<Flush> {
    if obj == 0 { return None; }
    obj.checked_add(MAX_RECORD_END)?;
    // SAFETY: the original's live list object and newer list vtable.
    unsafe {
        let q = |at: usize| (at as *const usize).read_unaligned();
        let count = ((obj + COUNTERS) as *const u32).read_unaligned();
        if count > MAX_GROUPS { return None; }
        let list = q(obj + 0x48);
        if list == 0 { return None; }
        let table = q(list);
        if table == 0 { return None; }
        let entry = q(table.checked_add(0x490)?);
        if entry == 0 { return None; }
        Some(Flush { list, obj, entry, count })
    }
}

/// A compute tracker overflow with a live list can send the complete
/// existing texture/buffer groups without entering the title's lazy path.
/// Validate the published array coverage before the single virtual call.
/// Global or externally stored groups retain the original flush.
pub(super) unsafe fn prepare_tracker_overflow(obj: usize) -> Option<Flush> {
    use crate::tracker_close::{read, writable};
    use crate::tracker_model::{L_BUF_BARRIERS, L_TEX_BARRIERS};
    if obj == 0 { return None; }
    let counters = obj.checked_add(COUNTERS)?;
    let [groups, globals, textures, buffers] = read::<[u32; 4]>(counters)?;
    if groups == 0 || groups > MAX_GROUPS || globals != 0
        || textures > MAX_RECORDS || buffers > MAX_RECORDS
        || !writable(counters, 24) { return None; }
    let group_base = obj.checked_add(GROUPS)?;
    let mut seen = [0u32; 2];
    for i in 0..groups as usize {
        let at = group_base.checked_add(i.checked_mul(16)?)?;
        let [kind, ptr] = read::<[u64; 2]>(at)?;
        let (index, records, stride, total) = match kind as u32 {
            1 => (0, L_TEX_BARRIERS, 64, textures),
            2 => (1, L_BUF_BARRIERS, 40, buffers),
            _ => return None,
        };
        let count = (kind >> 32) as u32;
        if count == 0 || seen[index].checked_add(count)? > total { return None; }
        let first = obj.checked_add(records)?.checked_add(
            (seen[index] as usize + 1).checked_mul(stride)?)?;
        if ptr != first as u64 { return None; }
        if !writable(first, (count as usize).checked_mul(stride)?) { return None; }
        seen[index] += count;
    }
    if seen != [textures, buffers] { return None; }
    // The tracker owns this list object and its arrays throughout the
    // flush, as required by the original entry. Read the exact live ABI.
    let list = read::<usize>(obj.checked_add(0x48)?)?;
    if list == 0 { return None; }
    let table = read::<usize>(list)?;
    if table == 0 { return None; }
    let entry = read::<usize>(table.checked_add(0x490)?)?;
    if entry == 0 { return None; }
    Some(Flush { list, obj, entry, count: groups })
}

/// This is also the barrier operation in the compute flush plan. Keep the
/// call before clearing counters, exactly as the original did.
pub(super) unsafe fn execute_flush(p: Flush) {
    // SAFETY: preflight captured the live list method and the title's own
    // group storage. The method consumes its arguments before returning.
    unsafe {
        let call: extern "win64" fn(usize, u32, usize) = std::mem::transmute(p.entry);
        call(p.list, p.count, p.obj + GROUPS);
        std::ptr::write_bytes((p.obj + COUNTERS) as *mut u8, 0, 24);
    }
}
