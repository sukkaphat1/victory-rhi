//! An occurrence-owned result for one bounded, ordinary CPU-mapped UAV
//! shadow. This uses the existing declaration snapshot and the already
//! mapped GPU buffer, never a second native allocation.
use super::{Shadow, Arc, first_difference, last_difference, merge_cpu_title};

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
