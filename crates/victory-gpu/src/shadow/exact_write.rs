//! Bounded occurrence-owned shader result using the existing CPU mirror
//! and actual native producer copies. No second blanket mirror.
use super::{Shadow, Arc, first_difference, last_difference, merge_cpu_title, merge_card_title};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

const MAX_BYTES: usize = 4096;
const MAX_RANGES: usize = 8;

type Range = (usize, usize);

struct Part {
    range: Range,
    offset: usize,
    before: Vec<u8>,
}

struct ExactSet {
    shadow: Arc<Shadow>,
    number: u64,
    ranges: Vec<Range>,
    epoch: u64,
    parts: Vec<Part>,
}

pub(crate) struct ExactCpuWrite(ExactSet);
pub(crate) struct ExactCardWrite(ExactSet);
pub(crate) struct ConfirmedCardWrite(ExactSet);

fn current(epoch: u64, at: usize, len: usize, reading: &crate::watch::Reading) -> bool {
    crate::watch::soft().is_none()
        && crate::watch::private_changes_disjoint(epoch, at, len)
        && crate::watch::committed_private(at, len)
        && crate::inplace::capture_section_spans_now(at, len, reading)
            .is_some_and(|spans| spans.is_empty())
}

/// Only exact, disjoint original declarations. The total immutable payload
/// is bounded independently of the shadow allocation and gaps between ranges.
fn bounded_ranges(ranges: &[Range]) -> Option<Vec<Range>> {
    if ranges.is_empty() || ranges.len() > MAX_RANGES { return None; }
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable();
    let mut bytes = 0usize;
    let mut end = 0;
    for &(lo, hi) in &sorted {
        let len = hi.checked_sub(lo)?;
        if len == 0 || lo < end { return None; }
        bytes = bytes.checked_add(len)?;
        if bytes > MAX_BYTES { return None; }
        end = hi;
    }
    Some(sorted)
}

impl Shadow {
    /// One access pin for the complete bounded set. Recursively taking a
    /// read pin for every range could deadlock behind a queued reclaimer.
    /// Commit only pages of actual declarations, never their intervening gap.
    fn pin_exact_ranges(&self, offsets: impl Iterator<Item = (usize, usize)>)
        -> Option<std::sync::RwLockReadGuard<'_, ()>> {
        let Some(super::Card { staging: super::CardCpu::Private(cpu), .. }) = &self.card else {
            return None;
        };
        let pin = cpu.pin();
        for (offset, len) in offsets {
            if !super::required_cpu_access(|| cpu.ensure(offset, len), super::sweep_cold_private_cpu) {
                crate::host::fail(format_args!("required exact shader mirror commitment failed at {offset:#x}+{len:#x}"));
            }
        }
        pin
    }

    /// A sole occurrence must own the complete declaration set, not a
    /// subset or a coincident virtual address belonging to another flight.
    fn exact_set_owner(&self, number: u64, ranges: &[Range]) -> bool {
        if super::PREPARED.load(super::Ordering::Acquire) != number { return false; }
        let Ok(pending) = self.pending.try_lock() else { return false; };
        if pending.len() != ranges.len() || !ranges.iter().all(|r| pending.contains(r)) {
            return false;
        }
        !super::relay() || self.flights.try_lock().is_ok_and(|flights| {
            flights.0.len() == ranges.len() && ranges.iter().all(|range|
                flights.0.get(range).is_some_and(|owners| owners.as_slice() == [number]))
        })
    }

    fn capture_set(self: &Arc<Self>, number: u64, ranges: &[Range], epoch: u64,
        card: bool) -> Option<ExactSet> {
        let ranges = bounded_ranges(ranges)?;
        if number == 0 || self.in_place() || self.carded() != card
            || self.window || self.mapped || self.data.is_null()
            || !self.exact_set_owner(number, &ranges) { return None; }
        let start = usize::try_from(self.start).ok()?;
        let mut offsets = Vec::with_capacity(ranges.len());
        for &(at, end) in &ranges {
            let len = end - at;
            let offset = at.checked_sub(start)?;
            let limit = offset.checked_add(len)?;
            if limit > self.len as usize || self.pieces(offset, limit).len() != 1 {
                return None;
            }
            offsets.push((offset, len));
        }
        // Pin private card baseline pages before taking the mapping lease.
        // No gap or unrelated bytes are accessed or copied.
        let _pin = self.pin_exact_ranges(offsets.iter().copied());
        let reading = crate::watch::title_memory_reading_now()?;
        if !ranges.iter().all(|&(at, end)| current(epoch, at, end - at, &reading)) {
            return None;
        }
        let _merging = self.merging.try_read().ok()?;
        let before = self.before.try_lock().ok()?;
        let mut parts = Vec::with_capacity(ranges.len());
        for (&range, &(offset, len)) in ranges.iter().zip(&offsets) {
            let actual = unsafe { std::slice::from_raw_parts(self.data.add(offset), len) };
            if !card {
                let snapshot = before.as_ref()?;
                if snapshot.capacity() < offset + len { return None; }
                // writing_for initialized the original disjoint ranges;
                // take_snapshots completed the optional wide jobs.
                let historical = unsafe { std::slice::from_raw_parts(snapshot.as_ptr().add(offset), len) };
                if historical != actual { return None; }
            }
            parts.push(Part { range, offset, before: actual.to_vec() });
        }
        Some(ExactSet { shadow: self.clone(), number, ranges, epoch, parts })
    }

    pub(crate) fn capture_exact_cpu_set(self: &Arc<Self>, number: u64,
        ranges: &[Range], epoch: u64) -> Option<ExactCpuWrite> {
        self.capture_set(number, ranges, epoch, false).map(ExactCpuWrite)
    }

    pub(crate) fn capture_exact_card_set(self: &Arc<Self>, number: u64,
        ranges: &[Range], epoch: u64) -> Option<ExactCardWrite> {
        self.capture_set(number, ranges, epoch, true).map(ExactCardWrite)
    }

    #[cfg(test)]
    fn capture_exact_cpu_write(self: &Arc<Self>, number: u64,
        range: Range, epoch: u64) -> Option<ExactCpuWrite> {
        self.capture_exact_cpu_set(number, &[range], epoch)
    }

    #[cfg(test)]
    fn capture_exact_card_write(self: &Arc<Self>, number: u64,
        range: Range, epoch: u64) -> Option<ExactCardWrite> {
        self.capture_exact_card_set(number, &[range], epoch)
    }
}

impl ExactSet {
    fn owner(&self) -> bool { self.shadow.exact_set_owner(self.number, &self.ranges) }

    fn mapped(&self, reading: &crate::watch::Reading) -> bool {
        self.ranges.iter().all(|&(at, end)| current(self.epoch, at, end - at, reading))
    }

    fn sources(&self) -> Vec<(&ID3D12Resource, u64, u64)> {
        self.parts.iter().map(|p| (&self.shadow.buffer, p.offset as u64, p.before.len() as u64)).collect()
    }

    fn bytes(&self) -> usize { self.parts.iter().map(|p| p.before.len()).sum() }

    fn split_native(&self, native: &[u8]) -> Option<Vec<Vec<u8>>> {
        if native.len() != self.bytes() { return None; }
        let mut at = 0;
        Some(self.parts.iter().map(|p| {
            let end = at + p.before.len();
            let bytes = native[at..end].to_vec();
            at = end;
            bytes
        }).collect())
    }

    /// Freeze every postimage before publishing any CPU guard. For carded
    /// ranges the native copy is already frozen; verify the baseline here.
    fn freeze(&self, card: bool) -> Option<Vec<Vec<u8>>> {
        if !self.owner() { return None; }
        let _pin = self.shadow.pin_exact_ranges(self.parts.iter().map(|p|
            (p.offset, p.before.len())));
        let reading = crate::watch::title_memory_reading_now()?;
        if !self.mapped(&reading) { return None; }
        let _merging = self.shadow.merging.try_read().ok()?;
        let before = self.shadow.before.try_lock().ok()?;
        let mut result = Vec::with_capacity(self.parts.len());
        for p in &self.parts {
            let len = p.before.len();
            let actual = unsafe { std::slice::from_raw_parts(self.shadow.data.add(p.offset), len) };
            if card {
                if actual != p.before { return None; }
            } else {
                let snapshot = before.as_ref()?;
                if snapshot.capacity() < p.offset + len { return None; }
                let historical = unsafe { std::slice::from_raw_parts(snapshot.as_ptr().add(p.offset), len) };
                if historical != p.before { return None; }
            }
            result.push(actual.to_vec());
        }
        Some(result)
    }

    /// Keep the entire owner set pending through publication. Every range
    /// is preflighted after ALL guards, before the first kernel write.
    /// A kernel failure after partial publication is terminal; no group
    /// retirement or mirror advancement occurs on that failed attempt.
    fn publish<G>(self, issued: Option<u64>, native: Option<&[u8]>,
        mut prepare: impl FnMut(usize, usize) -> G) -> Option<usize> {
        if issued != Some(self.epoch) { return None; }
        let card = native.is_some();
        let frozen = self.freeze(card)?;
        let gpu = if let Some(native) = native { self.split_native(native)? } else { frozen };
        let changed: Vec<_> = self.parts.iter().zip(&gpu).map(|(p, gpu)|
            first_difference(gpu, &p.before).map(|first|
                (first, last_difference(gpu, &p.before).unwrap_or(first) + 1))).collect();
        let guards: Vec<_> = self.parts.iter().zip(&changed).filter_map(|(p, change)|
            change.map(|(first, last)| prepare(p.range.0 + first, last - first))).collect();
        // No shadow lock, mapping lease or mirror pin across guard creation.
        let pin = self.shadow.pin_exact_ranges(self.parts.iter().map(|p|
            (p.offset, p.before.len())));
        let written = {
            let reading = crate::watch::title_memory_reading_now()?;
            if !self.mapped(&reading) || !self.owner() { return None; }
            let _merging = self.shadow.merging.try_write().ok()?;
            let before = self.shadow.before.try_lock().ok()?;
            let mut publications = Vec::with_capacity(self.parts.len());
            for ((p, gpu), change) in self.parts.iter().zip(&gpu).zip(&changed) {
                let len = p.before.len();
                let live = unsafe { std::slice::from_raw_parts(self.shadow.data.add(p.offset), len) };
                if card {
                    if live != p.before { return None; }
                } else {
                    let snapshot = before.as_ref()?;
                    if snapshot.capacity() < p.offset + len { return None; }
                    let historical = unsafe { std::slice::from_raw_parts(snapshot.as_ptr().add(p.offset), len) };
                    if historical != p.before || live != gpu { return None; }
                }
                let publication = if let Some((first, last)) = *change {
                    let mut title = vec![0; last - first];
                    if !crate::host::read_private_landing(&reading, p.range.0 + first, &mut title) {
                        return None;
                    }
                    let was = title.clone();
                    if card {
                        merge_card_title(&gpu[first..last], &p.before[first..last], &mut title);
                    } else {
                        merge_cpu_title(&gpu[first..last], &p.before[first..last], &mut title);
                    }
                    Some((first, title, was))
                } else { None };
                publications.push(publication);
            }
            let mut written = 0;
            // No mirror changes or range retirement until every checked
            // publication has succeeded. Unchanged ranges still proved.
            for (p, publication) in self.parts.iter().zip(&publications) {
                let Some((first, title, was)) = publication else { continue; };
                let mut i = 0;
                while i < title.len() {
                    if title[i] == was[i] { i += 1; continue; }
                    let lo = i;
                    while i < title.len() && title[i] != was[i] { i += 1; }
                    if !crate::host::write_private_landing(&reading, p.range.0 + first + lo, &title[lo..i]) {
                        return None;
                    }
                    written += i - lo;
                }
            }
            for (p, publication) in self.parts.iter().zip(&publications) {
                if let Some((first, title, _)) = publication {
                    unsafe { std::slice::from_raw_parts_mut(self.shadow.data.add(p.offset + *first), title.len()) }
                        .copy_from_slice(title);
                }
            }
            written
        };
        drop(pin);
        drop(guards);
        if !self.owner() { return None; }
        for (p, change) in self.parts.iter().zip(&changed) {
            if let Some((first, last)) = *change {
                if card { self.shadow.card_changed(p.offset + first, p.offset + last); }
                else { self.shadow.changed(p.offset + first, p.offset + last); }
            }
        }
        self.shadow.copy_back_done(self.number, &self.ranges);
        Some(written)
    }
}

impl ExactCpuWrite {
    pub(crate) fn land(self, issued: Option<u64>) -> Option<usize> {
        self.0.publish(issued, None, crate::watch::kernel_writing)
    }

    #[cfg(test)]
    fn land_with<G>(self, issued: Option<u64>, prepare: impl FnMut(usize, usize) -> G) -> Option<usize> {
        self.0.publish(issued, None, prepare)
    }
}

impl ExactCardWrite {
    pub(crate) fn sources(&self) -> Vec<(&ID3D12Resource, u64, u64)> { self.0.sources() }

    pub(crate) fn confirm_before(self, native: &[u8]) -> Option<ConfirmedCardWrite> {
        let parts = self.0.split_native(native)?;
        if !self.0.parts.iter().zip(&parts).all(|(p, native)| p.before == *native) {
            return None;
        }
        self.0.freeze(true)?;
        Some(ConfirmedCardWrite(self.0))
    }
}

impl ConfirmedCardWrite {
    pub(crate) fn sources(&self) -> Vec<(&ID3D12Resource, u64, u64)> { self.0.sources() }

    pub(crate) fn land(self, issued: Option<u64>, native: Vec<u8>) -> Option<usize> {
        self.0.publish(issued, Some(&native), crate::watch::kernel_writing)
    }

    #[cfg(test)]
    fn land_with<G>(self, issued: Option<u64>, native: Vec<u8>,
        prepare: impl FnMut(usize, usize) -> G) -> Option<usize> {
        self.0.publish(issued, Some(&native), prepare)
    }
}

#[test]
fn cpu_b196_exact_card_shader_requires_native_preimage_and_preserves_card_policy() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, MEM_RELEASE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let raw = unsafe { VirtualAlloc(std::ptr::null(), MAX_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    assert!(!raw.is_null());
    let at = raw as usize;
    let mut mirror = vec![0u8; MAX_BYTES];
    let shadow = Shadow::unbacked(at as u64, mirror.as_mut_ptr(), MAX_BYTES as u64, true);
    let range = (at + 16, at + 24);
    super::preparing(61);
    shadow.writing(range.0, 8);
    let epoch = crate::watch::changes();
    let candidate = shadow.capture_exact_card_write(61, range, epoch).unwrap();
    assert!(candidate.confirm_before(&[9; 8]).is_none());
    assert!(shadow.writes_pending());
    let exact = shadow.capture_exact_card_write(61, range, epoch).unwrap().confirm_before(&[0; 8]).unwrap();
    unsafe { raw.cast::<u8>().add(17).write(77); raw.cast::<u8>().add(18).write(55); }
    let post = vec![7, 8, 0, 0, 0, 9, 0, 0];
    assert_eq!(exact.land(Some(epoch), post), Some(3));
    assert!(!shadow.writes_pending());
    assert_eq!(&mirror[16..24], &[7,8,55,0,0,9,0,0]);
    assert_eq!(unsafe { std::slice::from_raw_parts(raw.cast::<u8>().add(16), 8) }, &mirror[16..24]);
    assert_eq!(shadow.card_dirty_now(), vec![(16,22)]);
    let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
    assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
    drop(free);
}

#[test]
fn cpu_b196_exact_card_shader_refuses_replaced_destination_without_retiring() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, MEM_DECOMMIT, MEM_RELEASE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let raw = unsafe { VirtualAlloc(std::ptr::null(), MAX_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    assert!(!raw.is_null());
    let at = raw as usize;
    let mut mirror = vec![0u8; MAX_BYTES];
    let shadow = Shadow::unbacked(at as u64, mirror.as_mut_ptr(), MAX_BYTES as u64, true);
    let range = (at + 16, at + 24);
    super::preparing(62);
    shadow.writing(range.0, 8);
    let epoch = crate::watch::changes();
    let exact = shadow.capture_exact_card_write(62, range, epoch).unwrap().confirm_before(&[0; 8]).unwrap();
    assert_eq!(exact.land_with(Some(epoch), vec![7; 8], |_, _| {
        let mut free = crate::watch::title_memory_preparing_free(at, MAX_BYTES, MEM_DECOMMIT);
        assert_ne!(unsafe { VirtualFree(raw, MAX_BYTES, MEM_DECOMMIT) }, 0);
        free.certify_private_free();
        drop(free);
        assert_eq!(unsafe { VirtualAlloc(raw, MAX_BYTES, MEM_COMMIT, PAGE_READWRITE) }, raw);
        unsafe { raw.cast::<u8>().write_bytes(99, MAX_BYTES); }
    }), None);
    assert!(shadow.writes_pending());
    assert!(shadow.card_dirty_now().is_empty());
    assert_eq!(&mirror[16..24], &[0; 8]);
    assert_eq!(unsafe { std::slice::from_raw_parts(raw.cast::<u8>().add(16), 8) }, &[99; 8]);
    shadow.copy_back_done(62, &[range]);
    let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
    assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
    drop(free);
}

#[test]
fn cpu_b195_exact_cpu_shader_write_preserves_conflicts_and_retires_only_on_publication() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, MEM_RELEASE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let raw = unsafe { VirtualAlloc(std::ptr::null(), MAX_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    assert!(!raw.is_null());
    let at = raw as usize;
    let mut host = vec![0u8; MAX_BYTES];
    let shadow = Shadow::unbacked(at as u64, host.as_mut_ptr(), MAX_BYTES as u64, false);
    let range = (at + 16, at + 24);
    super::preparing(41);
    shadow.writing(range.0, 8);
    super::take_snapshots();
    let epoch = crate::watch::changes();
    let capture = shadow.capture_exact_cpu_write(41, range, epoch).unwrap();
    host[16] = 7;
    host[17] = 8;
    host[21] = 9;
    unsafe { raw.cast::<u8>().add(17).write(77); raw.cast::<u8>().add(18).write(55); }
    assert!(shadow.writes_pending());
    assert_eq!(capture.land(Some(epoch)), Some(2));
    assert!(!shadow.writes_pending());
    let bytes = unsafe { std::slice::from_raw_parts(raw.cast::<u8>().add(16), 8) };
    assert_eq!(bytes, &[7,77,55,0,0,9,0,0]);
    assert_eq!(&host[16..24], bytes);
    super::preparing(42);
    shadow.writing(range.0, 8);
    super::take_snapshots();
    let epoch = crate::watch::changes();
    let capture = shadow.capture_exact_cpu_write(42, range, epoch).unwrap();
    host[16] = 42;
    assert_eq!(capture.land(Some(epoch + 2)), None);
    assert!(shadow.writes_pending());
    assert_eq!(bytes[0], 7);
    shadow.copy_back_done(42, &[range]);
    let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
    assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
    drop(free);
}

#[test]
fn cpu_b195_exact_cpu_shader_write_refuses_remap_during_guard_publication() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, MEM_DECOMMIT, MEM_RELEASE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let raw = unsafe { VirtualAlloc(std::ptr::null(), MAX_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    assert!(!raw.is_null());
    let at = raw as usize;
    let mut host = vec![0u8; MAX_BYTES];
    let shadow = Shadow::unbacked(at as u64, host.as_mut_ptr(), MAX_BYTES as u64, false);
    let range = (at + 16, at + 24);
    super::preparing(51);
    shadow.writing(range.0, 8);
    super::take_snapshots();
    let epoch = crate::watch::changes();
    assert!(shadow.capture_exact_cpu_write(50, range, epoch).is_none());
    let capture = shadow.capture_exact_cpu_write(51, range, epoch).unwrap();
    host[16] = 7;
    assert_eq!(capture.land_with(Some(epoch), |_, _| {
        let mut free = crate::watch::title_memory_preparing_free(at, MAX_BYTES, MEM_DECOMMIT);
        assert_ne!(unsafe { VirtualFree(raw, MAX_BYTES, MEM_DECOMMIT) }, 0);
        free.certify_private_free();
        drop(free);
        assert_eq!(unsafe { VirtualAlloc(raw, MAX_BYTES, MEM_COMMIT, PAGE_READWRITE) }, raw);
        unsafe { raw.cast::<u8>().write_bytes(99, MAX_BYTES); }
    }), None);
    assert!(shadow.writes_pending());
    assert_eq!(host[16], 7);
    assert_eq!(unsafe { raw.cast::<u8>().add(16).read() }, 99);
    shadow.copy_back_done(51, &[range]);
    let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
    assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
    drop(free);
}

#[test]
fn cpu_b198_exact_set_bounds_and_complete_declarations() {
    assert_eq!(bounded_ranges(&[(30, 38), (8, 16)]), Some(vec![(8, 16), (30, 38)]));
    assert_eq!(bounded_ranges(&[(1, 9), (9, 17)]), Some(vec![(1, 9), (9, 17)]));
    assert!(bounded_ranges(&[(8, 16), (8, 16)]).is_none());
    assert!(bounded_ranges(&[(8, 16), (15, 18)]).is_none());
    assert!(bounded_ranges(&[(8, 8)]).is_none());
    assert!(bounded_ranges(&[(8, 7)]).is_none());
    assert!(bounded_ranges(&[(1, 4097), (5000, 5001)]).is_none());
    let many: Vec<_> = (0..9).map(|i| (i * 8, i * 8 + 1)).collect();
    assert!(bounded_ranges(&many).is_none());
    assert!(bounded_ranges(&[(1, 2049), (usize::MAX - 2048, usize::MAX)]).is_some());
}

#[test]
fn cpu_b198_cpu_shader_set_lands_all_original_ranges_and_preserves_gaps() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, MEM_RELEASE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let raw = unsafe { VirtualAlloc(std::ptr::null(), 3 * MAX_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    assert!(!raw.is_null());
    let at = raw as usize;
    let mut host = vec![0u8; 3 * MAX_BYTES];
    let shadow = Shadow::unbacked(at as u64, host.as_mut_ptr(), host.len() as u64, false);
    let ranges = [(at + 2 * MAX_BYTES + 16, at + 2 * MAX_BYTES + 24), (at + 16, at + 24)];
    super::preparing(71);
    for (lo, hi) in ranges { shadow.writing(lo, hi - lo); }
    super::take_snapshots();
    let epoch = crate::watch::changes();
    assert!(shadow.capture_exact_cpu_set(71, &ranges[..1], epoch).is_none());
    assert!(shadow.capture_exact_cpu_set(70, &ranges, epoch).is_none());
    assert!(shadow.capture_exact_cpu_set(71, &[ranges[0], (at + 17, at + 24)], epoch).is_none());
    let exact = shadow.capture_exact_cpu_set(71, &ranges, epoch).unwrap();
    host[16..19].copy_from_slice(&[7, 8, 9]);
    host[2 * MAX_BYTES + 16..2 * MAX_BYTES + 18].copy_from_slice(&[1, 2]);
    unsafe {
        raw.cast::<u8>().add(17).write(77);
        raw.cast::<u8>().add(MAX_BYTES).write(123);
        raw.cast::<u8>().add(2 * MAX_BYTES + 17).write(55);
    }
    let mut guarded = 0;
    assert_eq!(exact.land_with(Some(epoch), |_, _| {
        guarded += 1;
        assert!(shadow.exact_set_owner(71, &ranges));
    }), Some(3));
    assert_eq!(guarded, 2);
    assert!(!shadow.writes_pending());
    assert_eq!(&host[16..19], &[7, 77, 9]);
    assert_eq!(&host[2 * MAX_BYTES + 16..2 * MAX_BYTES + 18], &[1, 55]);
    assert_eq!(host[MAX_BYTES], 0);
    assert_eq!(unsafe { raw.cast::<u8>().add(MAX_BYTES).read() }, 123);
    assert_eq!(unsafe { std::slice::from_raw_parts(raw.cast::<u8>().add(16), 3) }, &[7,77,9]);
    let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
    assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
    drop(free);
}

#[test]
fn cpu_b198_card_shader_set_packed_preimage_and_postimage_preserve_exact_ranges() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, MEM_RELEASE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    let raw = unsafe { VirtualAlloc(std::ptr::null(), MAX_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
    assert!(!raw.is_null());
    let at = raw as usize;
    let mut mirror = vec![0u8; MAX_BYTES];
    mirror[80..84].fill(2);
    let shadow = Shadow::unbacked(at as u64, mirror.as_mut_ptr(), MAX_BYTES as u64, true);
    let ranges = [(at + 80, at + 84), (at + 16, at + 20), (at + 40, at + 44)];
    super::preparing(72);
    for (lo, hi) in ranges { shadow.writing(lo, hi - lo); }
    let epoch = crate::watch::changes();
    assert!(shadow.capture_exact_card_set(72, &ranges[..2], epoch).is_none());
    let candidate = shadow.capture_exact_card_set(72, &ranges, epoch).unwrap();
    assert!(candidate.confirm_before(&[0; 12]).is_none());
    assert!(shadow.exact_set_owner(72, &ranges));
    let exact = shadow.capture_exact_card_set(72, &ranges, epoch).unwrap()
        .confirm_before(&[0,0,0,0, 0,0,0,0, 2,2,2,2]).unwrap();
    unsafe {
        raw.cast::<u8>().add(17).write(77);
        raw.cast::<u8>().add(18).write(55);
        raw.cast::<u8>().add(32).write(123);
        raw.cast::<u8>().add(80).write_bytes(2, 4);
        raw.cast::<u8>().add(81).write(88);
    }
    assert_eq!(exact.land(Some(epoch), vec![7,8,0,9, 0,0,0,0, 2,3,2,2]), Some(4));
    assert!(!shadow.writes_pending());
    assert_eq!(&mirror[16..20], &[7,8,55,9]);
    assert_eq!(&mirror[80..84], &[2,3,2,2]);
    assert_eq!(shadow.card_dirty_now(), vec![(16,20),(81,82)]);
    assert_eq!(mirror[32], 0);
    assert_eq!(unsafe { raw.cast::<u8>().add(32).read() }, 123);
    let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
    assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
    drop(free);
}

#[test]
fn cpu_b198_shader_set_later_remap_refuses_before_any_publication_or_retirement() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, MEM_DECOMMIT, MEM_RELEASE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    for card in [false, true] {
        let raw = unsafe { VirtualAlloc(std::ptr::null(), 2 * MAX_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!raw.is_null());
        let at = raw as usize;
        let mut mirror = vec![0u8; 2 * MAX_BYTES];
        let shadow = Shadow::unbacked(at as u64, mirror.as_mut_ptr(), mirror.len() as u64, card);
        let ranges = [(at + 16, at + 24), (at + MAX_BYTES + 16, at + MAX_BYTES + 24)];
        let number = if card { 74 } else { 73 };
        super::preparing(number);
        for (lo, hi) in ranges { shadow.writing(lo, hi - lo); }
        super::take_snapshots();
        let epoch = crate::watch::changes();
        let exact = shadow.capture_set(number, &ranges, epoch, card).unwrap();
        let mut prepare = |lo, _| {
            assert!(shadow.exact_set_owner(number, &ranges));
            if lo >= at + MAX_BYTES {
                let page = at + MAX_BYTES;
                let mut free = crate::watch::title_memory_preparing_free(page, MAX_BYTES, MEM_DECOMMIT);
                assert_ne!(unsafe { VirtualFree(page as *mut _, MAX_BYTES, MEM_DECOMMIT) }, 0);
                free.certify_private_free();
                drop(free);
                assert_eq!(unsafe { VirtualAlloc(page as *const _, MAX_BYTES, MEM_COMMIT, PAGE_READWRITE) } as usize, page);
                unsafe { (page as *mut u8).write_bytes(99, MAX_BYTES); }
            }
        };
        let native = [7u8; 16];
        let result = if card {
            let exact = ExactCardWrite(exact).confirm_before(&[0; 16]).unwrap();
            exact.land_with(Some(epoch), native.to_vec(), &mut prepare)
        } else {
            mirror[16..24].fill(7);
            mirror[MAX_BYTES + 16..MAX_BYTES + 24].fill(7);
            ExactCpuWrite(exact).land_with(Some(epoch), &mut prepare)
        };
        assert_eq!(result, None);
        assert!(shadow.exact_set_owner(number, &ranges));
        assert_eq!(unsafe { raw.cast::<u8>().add(16).read() }, 0);
        assert_eq!(unsafe { raw.cast::<u8>().add(MAX_BYTES + 16).read() }, 99);
        assert_eq!(mirror[16], if card { 0 } else { 7 });
        if card { assert!(shadow.card_dirty_now().is_empty()); }
        shadow.copy_back_done(number, &ranges);
        let free = crate::watch::title_memory_preparing_free(at, 0, MEM_RELEASE);
        assert_ne!(unsafe { VirtualFree(raw, 0, MEM_RELEASE) }, 0);
        drop(free);
    }
}
