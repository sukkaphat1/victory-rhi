//! An occurrence-owned result for one bounded, ordinary CPU-mapped UAV
//! shadow. This uses the existing declaration snapshot and the already
//! mapped GPU buffer, never a second native allocation.
use super::{Shadow, Arc, first_difference, last_difference, merge_cpu_title, merge_card_title};

const MAX_BYTES: usize = 4096;

pub(crate) struct ExactCpuWrite {
    shadow: Arc<Shadow>,
    number: u64,
    range: (usize, usize),
    offset: usize,
    epoch: u64,
    before: Vec<u8>,
}

fn current(epoch: u64, at: usize, len: usize, reading: &crate::watch::Reading) -> bool {
    crate::watch::soft().is_none()
        && crate::watch::private_changes_disjoint(epoch, at, len)
        && crate::watch::committed_private(at, len)
        && crate::inplace::capture_section_spans_now(at, len, reading)
            .is_some_and(|spans| spans.is_empty())
}

impl Shadow {
    /// The declaration must still be the only pending range of this
    /// exact shadow. Relay accounting, where present, must name this
    /// occurrence alone, not just contain a matching virtual address.
    fn exact_cpu_owner(&self, number: u64, range: (usize, usize)) -> bool {
        if super::PREPARED.load(super::Ordering::Acquire) != number { return false; }
        let Ok(pending) = self.pending.try_lock() else { return false; };
        if pending.as_slice() != [range] { return false; }
        !super::relay() || self.flights.try_lock().is_ok_and(|flights| {
            flights.0.len() == 1 && flights.0.get(&range).is_some_and(|owners| owners.as_slice() == [number])
        })
    }

    /// Called after all deferred preparation/snapshot jobs and before
    /// native issue. Admission failure leaves the original path untouched.
    pub(crate) fn capture_exact_cpu_write(self: &Arc<Self>, number: u64,
        range: (usize, usize), epoch: u64) -> Option<ExactCpuWrite> {
        let (at, end) = range;
        let len = end.checked_sub(at)?;
        let offset = at.checked_sub(usize::try_from(self.start).ok()?)?;
        let limit = offset.checked_add(len)?;
        if number == 0 || len == 0 || len > MAX_BYTES || limit > self.len as usize
            || self.in_place() || self.carded() || self.window || self.mapped || self.data.is_null()
            || self.pieces(offset, limit).len() != 1
            || !self.exact_cpu_owner(number, range) { return None; }
        let reading = crate::watch::title_memory_reading_now()?;
        if !current(epoch, at, len, &reading) { return None; }
        let _merging = self.merging.try_read().ok()?;
        let before = self.before.try_lock().ok()?;
        let snapshot = before.as_ref()?;
        if snapshot.capacity() < limit { return None; }
        // writing() initialized exactly the sole pending declaration;
        // take_snapshots() has already completed its optional wide jobs.
        // Only this range is initialized, not the rest of the allocation.
        let historical = unsafe { std::slice::from_raw_parts(snapshot.as_ptr().add(offset), len) };
        let actual = unsafe { std::slice::from_raw_parts(self.data.add(offset), len) };
        if historical != actual { return None; }
        Some(ExactCpuWrite { shadow: self.clone(), number, range, offset, epoch, before: historical.to_vec() })
    }
}

impl ExactCpuWrite {
    pub(crate) fn land(self, issued: Option<u64>) -> Option<usize> {
        self.land_with(issued, crate::watch::kernel_writing)
    }

    // The submission lock and original healthy fence exclude every later
    // GPU writer. Freeze the bounded GPU result before publishing any CPU
    // guards. Refuse stale source/mapping or partial writes, never replay
    // the original optional merge after a failed exact attempt.
    fn land_with<G>(self, issued: Option<u64>, prepare: impl FnOnce(usize, usize) -> G) -> Option<usize> {
        if issued != Some(self.epoch) || !self.shadow.exact_cpu_owner(self.number, self.range) {
            return None;
        }
        let (at, end) = self.range;
        let len = end - at;
        {
            let reading = crate::watch::title_memory_reading_now()?;
            if !current(self.epoch, at, len, &reading) { return None; }
        }
        let gpu = {
            let _merging = self.shadow.merging.try_read().ok()?;
            let before = self.shadow.before.try_lock().ok()?;
            let snapshot = before.as_ref()?;
            if snapshot.capacity() < self.offset + len { return None; }
            let historical = unsafe { std::slice::from_raw_parts(snapshot.as_ptr().add(self.offset), len) };
            if historical != self.before { return None; }
            unsafe { std::slice::from_raw_parts(self.shadow.data.add(self.offset), len) }.to_vec()
        };
        let Some(first) = first_difference(&gpu, &self.before) else {
            // No bytes changed, but the exact owner still retires only
            // after the confirmed native completion and destination check.
            self.shadow.copy_back_done(self.number, &[self.range]);
            return Some(0);
        };
        let last = last_difference(&gpu, &self.before)? + 1;
        let guard = prepare(at + first, last - first);
        let written = {
            let reading = crate::watch::title_memory_reading_now()?;
            if !current(self.epoch, at, len, &reading)
                || !self.shadow.exact_cpu_owner(self.number, self.range) { return None; }
            let _merging = self.shadow.merging.try_write().ok()?;
            let before = self.shadow.before.try_lock().ok()?;
            let snapshot = before.as_ref()?;
            if snapshot.capacity() < self.offset + len { return None; }
            let historical = unsafe { std::slice::from_raw_parts(snapshot.as_ptr().add(self.offset), len) };
            let host = unsafe { std::slice::from_raw_parts_mut(self.shadow.data.add(self.offset), len) };
            if historical != self.before || &*host != gpu.as_slice() { return None; }
            let mut title = vec![0; last - first];
            if !crate::host::read_private_landing(&reading, at + first, &mut title) { return None; }
            let was = title.clone();
            merge_cpu_title(&gpu[first..last], &self.before[first..last], &mut title);
            let mut written = 0;
            let mut i = 0;
            while i < title.len() {
                if title[i] == was[i] { i += 1; continue; }
                let lo = i;
                while i < title.len() && title[i] != was[i] { i += 1; }
                if !crate::host::write_private_landing(&reading, at + first + lo, &title[lo..i]) {
                    return None;
                }
                written += i - lo;
            }
            // Preserve the existing CPU-wins conflict and trimmed mirror
            // policy. Don't advance the mirror on a failed publication.
            host[first..last].copy_from_slice(&title);
            written
        };
        drop(guard);
        self.shadow.changed(self.offset + first, self.offset + last);
        self.shadow.copy_back_done(self.number, &[self.range]);
        Some(written)
    }
}

/// A card-side occurrence starts with an exact CPU baseline, but it is
/// not yet admitted: only a real pre-shader native copy can establish
/// that this baseline equals the source bytes on the card.
pub(crate) struct ExactCardWrite {
    shadow: Arc<Shadow>,
    number: u64,
    range: (usize, usize),
    offset: usize,
    epoch: u64,
    before: Vec<u8>,
}

pub(crate) struct ConfirmedCardWrite(ExactCardWrite);

impl Shadow {
    pub(crate) fn capture_exact_card_write(self: &Arc<Self>, number: u64,
        range: (usize, usize), epoch: u64) -> Option<ExactCardWrite> {
        let (at, end) = range;
        let len = end.checked_sub(at)?;
        let offset = at.checked_sub(usize::try_from(self.start).ok()?)?;
        let limit = offset.checked_add(len)?;
        if number == 0 || len == 0 || len > MAX_BYTES || limit > self.len as usize
            || self.in_place() || !self.carded() || self.window || self.mapped || self.data.is_null()
            || self.pieces(offset, limit).len() != 1
            || !self.exact_cpu_owner(number, range) { return None; }
        // Pin any private CPU mirror before acquiring the title mapping
        // lease. Only the declaration's historical bytes are accessed.
        let access = self.data_range(offset, len);
        let reading = crate::watch::title_memory_reading_now()?;
        if !current(epoch, at, len, &reading) { return None; }
        let _merging = self.merging.try_read().ok()?;
        let _before = self.before.try_lock().ok()?;
        let before = unsafe { std::slice::from_raw_parts(access.ptr(), len) }.to_vec();
        Some(ExactCardWrite { shadow: self.clone(), number, range, offset, epoch, before })
    }
}

impl ExactCardWrite {
    pub(crate) fn source(&self) -> (&windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64, u64) {
        (&self.shadow.buffer, self.offset as u64, self.before.len() as u64)
    }

    /// The pre-copy has actually completed on the native queue. An
    /// unequal preimage means the historical CPU mirror did not prove
    /// this producer (e.g. an earlier untracked store). Refuse before
    /// sending the original shader commands.
    pub(crate) fn confirm_before(self, native: &[u8]) -> Option<ConfirmedCardWrite> {
        if native != self.before || !self.shadow.exact_cpu_owner(self.number, self.range) {
            return None;
        }
        let at = self.range.0;
        let access = self.shadow.data_range(self.offset, self.before.len());
        let reading = crate::watch::title_memory_reading_now()?;
        if !current(self.epoch, at, self.before.len(), &reading) { return None; }
        let merging = self.shadow.merging.try_read().ok()?;
        let before = self.shadow.before.try_lock().ok()?;
        let mirror = unsafe { std::slice::from_raw_parts(access.ptr(), self.before.len()) };
        if mirror != self.before { return None; }
        drop(before);
        drop(merging);
        drop(reading);
        drop(access);
        Some(ConfirmedCardWrite(self))
    }
}

impl ConfirmedCardWrite {
    pub(crate) fn source(&self) -> (&windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64, u64) {
        self.0.source()
    }

    pub(crate) fn land(self, issued: Option<u64>, native: Vec<u8>) -> Option<usize> {
        self.land_with(issued, native, crate::watch::kernel_writing)
    }

    /// The post-copy is a distinct immutable result taken after the
    /// original native occurrence, not a hash flag or a later relay
    /// fetch. Preserve the carded policy: GPU-changed bytes win, the
    /// CPU's other bytes survive. Fail without retiring on any lost
    /// source/destination proof or incomplete publication.
    fn land_with<G>(self, issued: Option<u64>, native: Vec<u8>,
        prepare: impl FnOnce(usize, usize) -> G) -> Option<usize> {
        let ExactCardWrite { shadow, number, range, offset, epoch, before } = self.0;
        let len = before.len();
        if issued != Some(epoch) || native.len() != len || !shadow.exact_cpu_owner(number, range) {
            return None;
        }
        let at = range.0;
        let changed = first_difference(&native, &before).map(|first|
            (first, last_difference(&native, &before).unwrap_or(first) + 1));
        // No mirror pin, shadow lock or mapping lease across arbitrary
        // guard publication.
        {
            let reading = crate::watch::title_memory_reading_now()?;
            if !current(epoch, at, len, &reading) { return None; }
        }
        let guard = changed.map(|(first, last)| prepare(at + first, last - first));
        let access = shadow.data_range(offset, len);
        let written = {
            let reading = crate::watch::title_memory_reading_now()?;
            if !current(epoch, at, len, &reading) || !shadow.exact_cpu_owner(number, range) { return None; }
            let _merging = shadow.merging.try_write().ok()?;
            let _before = shadow.before.try_lock().ok()?;
            let mirror = unsafe { std::slice::from_raw_parts_mut(access.ptr(), len) };
            if mirror != before { return None; }
            if let Some((first, last)) = changed {
                let mut title = vec![0; last - first];
                if !crate::host::read_private_landing(&reading, at + first, &mut title) { return None; }
                let was = title.clone();
                merge_card_title(&native[first..last], &before[first..last], &mut title);
                let mut written = 0;
                let mut i = 0;
                while i < title.len() {
                    if title[i] == was[i] { i += 1; continue; }
                    let lo = i;
                    while i < title.len() && title[i] != was[i] { i += 1; }
                    if !crate::host::write_private_landing(&reading, at + first + lo, &title[lo..i]) {
                        return None;
                    }
                    written += i - lo;
                }
                mirror[first..last].copy_from_slice(&title);
                written
            } else { 0 }
        };
        drop(guard);
        drop(access);
        if let Some((first, last)) = changed {
            // Re-upload the merged interval (including surviving CPU
            // conflicts) and rehash, just as the ordinary card merge.
            shadow.card_changed(offset + first, offset + last);
        }
        shadow.copy_back_done(number, &[range]);
        Some(written)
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
