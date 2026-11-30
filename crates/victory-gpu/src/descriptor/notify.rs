//! Layer 1, descriptors: the title's own writers tell the layer which descriptor records they wrote
//! (`VICTORY_LAYER_DESCRIPTORS=1|check`, `docs/rhi-replacement-plan.md` "Layer 1: descriptors").
//!
//! [`written`] sets one bit per record in a map of the heap it lies in (and one summary bit per 64 records, so a
//! round does not read the whole map). The heap sync ([`super::sync_heaps`]) takes the map's bits instead of the
//! write watch's pages: the same records go through the same compare with what was last seen and the same
//! classification, only the list of candidate records comes from the writers rather than from the page faults of
//! the watch.
//!
//! With `check` the watch stays and the sync compares: of every record the watch (and the compare) finds changed,
//! was it notified (by a hooked writer), or written by one of the layer's own device methods (`device_wrote`, a
//! write the layer mirrors by itself), or neither (a writer that escaped).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering::*};

/// 0: layer off, 1: on (the map replaces the watch), 2: check (both, compared).
pub(crate) static MODE: AtomicU8 = AtomicU8::new(0);

/// Turns the notification map on: `check` keeps the write watch beside it and compares (`VICTORY_LAYER_DESCRIPTORS=check`),
/// otherwise the map replaces the watch. Called once, before the title runs.
pub fn enable(check: bool) {
    MODE.store(if check { 2 } else { 1 }, SeqCst);
}

pub(crate) fn active() -> bool {
    MODE.load(Relaxed) != 0
}
pub(crate) fn on() -> bool {
    MODE.load(Relaxed) == 1
}
pub(crate) fn checking() -> bool {
    MODE.load(Relaxed) == 2
}

/// One bit per record of a heap, with a summary bit per word of them.
pub(crate) struct NotifyMap {
    start: usize,
    step: usize,
    count: usize,
    /// Records at or past this are not told (the ring uses a watch or a scan): [`NotifyMap::split`].
    limit: AtomicUsize,
    bits: Box<[AtomicU64]>,
    summary: Box<[AtomicU64]>,
}

impl NotifyMap {
    pub(crate) fn new(start: usize, step: usize, count: usize) -> NotifyMap {
        let words = count.div_ceil(64);
        let mk = |n: usize| (0..n).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice();
        NotifyMap { start, step: step.max(1), count, limit: AtomicUsize::new(count), bits: mk(words), summary: mk(words.div_ceil(64)) }
    }

    /// Marks the records `[addr, addr + len)` touches. False when `addr` lies outside the heap.
    pub(crate) fn set(&self, addr: usize, len: usize) -> bool {
        let Some(off) = addr.checked_sub(self.start) else {
            return false;
        };
        let first = off / self.step;
        let limit = self.limit.load(Relaxed).min(self.count);
        if first >= limit {
            return false;
        }
        let last = (off.saturating_add(len.max(1) - 1) / self.step).min(limit - 1);
        for i in first..=last {
            self.bits[i >> 6].fetch_or(1 << (i & 63), Release);
        }
        for w in (first >> 6)..=(last >> 6) {
            self.summary[w >> 6].fetch_or(1 << (w & 63), Release);
        }
        true
    }

    /// Records from `records` on are no longer told or taken.
    pub(crate) fn split(&self, records: usize) {
        self.limit.store(records.min(self.count), Relaxed);
    }

    pub(crate) fn limit(&self) -> usize {
        self.limit.load(Relaxed).min(self.count)
    }

    /// The marked records, ascending, and clears them. A mark made while this runs is in this take or the next.
    pub(crate) fn take(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for (sw, summary) in self.summary.iter().enumerate() {
            let mut s = summary.swap(0, Acquire);
            while s != 0 {
                let w = sw * 64 + s.trailing_zeros() as usize;
                s &= s - 1;
                let mut word = self.bits[w].swap(0, Acquire);
                let limit = self.limit();
                while word != 0 {
                    let i = (w * 64) as u32 + word.trailing_zeros();
                    if (i as usize) < limit {
                        out.push(i);
                    }
                    word &= word - 1;
                }
            }
        }
        out
    }
}

/// What the check compares, per heap.
#[derive(Default)]
struct CheckState {
    hook_last: Vec<u32>,
    dev_last: Vec<u32>,
    cands: Vec<u32>,
}

/// The maps of one heap: the writers' notifications, and (check) the layer's own device writes.
pub(crate) struct Notes {
    pub(crate) hook: NotifyMap,
    pub(crate) dev: NotifyMap,
    /// Serializes the one-time ring handoff with the heap's sync consumer.
    pub(crate) handoff: Mutex<()>,
    ring_rescan: AtomicBool,
    check: Mutex<CheckState>,
}

impl Notes {
    pub(crate) fn new(start: usize, step: usize, count: usize) -> Box<Notes> {
        let dev_count = if checking() { count } else { 0 };
        Box::new(Notes {
            hook: NotifyMap::new(start, step, count),
            dev: NotifyMap::new(start, step, dev_count),
            handoff: Mutex::new(()),
            ring_rescan: AtomicBool::new(false),
            check: Mutex::new(CheckState::default()),
        })
    }

    /// Caller holds handoff; the ring watch (if available) is installed first.
    pub(crate) fn split(&self, records: usize) {
        self.hook.split(records);
        self.dev.split(records);
        self.ring_rescan.store(true, Release);
    }

    fn ring(&self) -> Option<(usize, usize)> {
        let first = self.hook.limit();
        (first < self.hook.count).then(|| {
            (self.hook.start + first * self.hook.step, self.hook.start + self.hook.count * self.hook.step)
        })
    }

    /// Scan the ring once at the handoff, again after an incomplete read,
    /// or every round if the ordinary write watch could not be established.
    pub(crate) fn ring_scan(&self, watched: bool) -> Option<(usize, usize)> {
        let ring = self.ring()?;
        let rescan = self.ring_rescan.swap(false, AcqRel);
        (rescan || !watched).then_some(ring)
    }

    /// A consumed notification is not evidence of a successful read. Keep
    /// unread ranges eligible for the next sync; requeue only descriptor
    /// records in the bitmap, and use the ring scan for the rest.
    pub(crate) fn retry(&self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        self.hook.set(from, to - from);
        if self.ring().is_some_and(|(a, b)| from < b && a < to) {
            self.ring_rescan.store(true, Release);
        }
    }
}

const REGION_COUNT: usize = 4;
// Publish the immutable heap bounds and its map together, in one pointer.
// A reader racing with removal can still use the old (leaked) map, but cannot
// combine one heap's bounds with another heap's map when a slot is reused.
static REGIONS: [AtomicPtr<Notes>; REGION_COUNT] = [const { AtomicPtr::new(std::ptr::null_mut()) }; REGION_COUNT];

/// Counters since the last frame line: notifications, those outside every registered heap, records the sync took from
/// notifications, and (check) changes found of which: notified, written by a device method, escaped.
pub(crate) static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const N_RING: usize = 6;
const N_CALLS: usize = 0;
const N_OUTSIDE: usize = 1;
const N_TAKEN: usize = 2;
const N_COVERED: usize = 3;
const N_DEVICE: usize = 4;
const N_ESCAPED: usize = 5;
/// Heap pages the write watch does not cover with the layer on (a gauge, set at heap creation).
pub(crate) static UNWATCHED_PAGES: AtomicU64 = AtomicU64::new(0);
/// Unnotified changes found since the start (for the totals line), and how many were printed.
static ESCAPED_TOTAL: AtomicU64 = AtomicU64::new(0);
static DEVICE_TOTAL: AtomicU64 = AtomicU64::new(0);
static PRINTED: AtomicU64 = AtomicU64::new(0);
const PRINT_LIMIT: u64 = 24;

/// Makes this heap a region that [`written`] finds. None when all slots are in use.
/// A published map stays alive for the process (writers can race with removal).
pub(crate) fn register(notes: Box<Notes>) -> Option<&'static Notes> {
    let p = Box::into_raw(notes);
    for r in &REGIONS {
        if r.compare_exchange(std::ptr::null_mut(), p, AcqRel, Relaxed).is_ok() {
            // SAFETY: the published allocation is never freed.
            return Some(unsafe { &*p });
        }
    }
    // SAFETY: no slot ever published this pointer.
    drop(unsafe { Box::from_raw(p) });
    None
}

pub(crate) fn unregister(notes: &'static Notes) {
    let p = std::ptr::from_ref(notes).cast_mut();
    for r in &REGIONS {
        if r.compare_exchange(p, std::ptr::null_mut(), AcqRel, Relaxed).is_ok() {
            return;
        }
    }
}

fn find(addr: usize) -> Option<&'static Notes> {
    for r in &REGIONS {
        let p = r.load(Acquire);
        // SAFETY: published maps are leaked, never freed.
        if let Some(n) = unsafe { p.as_ref() }
            && addr.checked_sub(n.hook.start).is_some_and(|off| off < n.hook.count.max(1) * n.hook.step)
        {
            return Some(n);
        }
    }
    None
}

/// Names of the hooked writers, by site number (for the counts of notifications outside every watched heap).
pub(crate) const SITES: [&str; 14] =
    ["other", "push", "flush", "create", "table", "null", "scratch", "placed", "cbv", "rtv", "dsv", "fill", "init", "list"];
static OUTSIDE_BY_SITE: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
static OUTSIDE_LOGGED: AtomicU64 = AtomicU64::new(0);

/// A hooked writer wrote the descriptor records at `[addr, addr + len)` (called after the write).
pub(crate) fn written(addr: usize, len: usize) {
    written_at(0, addr, len);
}

/// As [`written`], from the hooked writer `site` (an index of [`SITES`]).
pub fn written_at(site: usize, addr: usize, len: usize) {
    COUNTS[N_CALLS].fetch_add(1, Relaxed);
    // A single writer range can intersect several placed heaps, or begin
    // outside one. Clip to each registered heap before marking its map.
    // Load the immutable bounds and map together, just as find() does.
    // Inclusive ends avoid wrapping at the top of the address space.
    let last = addr.saturating_add(len.max(1) - 1);
    let mut covered = false;
    for r in &REGIONS {
        let p = r.load(Acquire);
        // SAFETY: published maps are leaked, never freed.
        let Some(n) = (unsafe { p.as_ref() }) else { continue };
        let start = n.hook.start;
        let end = start.saturating_add(n.hook.count.max(1).saturating_mul(n.hook.step) - 1);
        let first = addr.max(start);
        let past = last.min(end);
        if first <= past {
            covered = true;
            // The map still applies its split limit (ring slots are not
            // notified). A range touching only the ring is not "outside".
            n.hook.set(first, (past - first).saturating_add(1));
        }
    }
    if !covered {
        COUNTS[N_OUTSIDE].fetch_add(1, Relaxed);
        OUTSIDE_BY_SITE[site.min(13)].fetch_add(1, Relaxed);
        // (check) where the first few are, one per 1 MiB
        if checking() && OUTSIDE_LOGGED.load(Relaxed) < 16 {
            static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.contains(&(addr >> 20)) {
                seen.push(addr >> 20);
                OUTSIDE_LOGGED.fetch_add(1, Relaxed);
                eprintln!("VIctory: layer 1 check: notification outside the watched heaps: site {}, address {addr:#x}, {len} bytes", SITES[site.min(13)]);
            }
        }
    }
}

/// One of the layer's device methods wrote the record at `addr` (check mode only).
pub(crate) fn device_wrote(addr: usize) {
    if let Some(n) = find(addr) {
        n.dev.set(addr, 1);
    }
}

/// The sync took `n` records from the notification maps.
pub(crate) fn took(n: usize) {
    COUNTS[N_TAKEN].fetch_add(n as u64, Relaxed);
}

/// What the escaped records are: by the first dword of the record now (a view record of the layer, zero, a small
/// number such as a free list's next index, anything else), and where (a histogram by 4096 records, and the heap).
static KINDS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static BUCKETS: Mutex<Vec<(&'static str, u32, u64)>> = Mutex::new(Vec::new());

fn read32(addr: usize) -> Option<[u8; 32]> {
    let mut b = [0u8; 32];
    crate::host::read_into(addr as *const u8, &mut b).then_some(b)
}

fn diagnose(escaped: &[u32], start: usize, step: usize, name: &'static str) {
    if escaped.is_empty() {
        return;
    }
    let mut buckets = BUCKETS.lock().unwrap_or_else(|e| e.into_inner());
    for &c in escaped {
        let bucket = c >> 12;
        match buckets.iter_mut().find(|b| b.0 == name && b.1 == bucket) {
            Some(b) => b.2 += 1,
            None => buckets.push((name, bucket, 1)),
        }
        let first = read32(start + c as usize * step).map_or(u32::MAX, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        let kind = if first == super::VIEW_TAG {
            0
        } else if first == 0 {
            1
        } else if first < (1 << 24) {
            2
        } else {
            3
        };
        KINDS[kind].fetch_add(1, Relaxed);
    }
    drop(buckets);
    // A spread of samples over the round's records (not the lowest ones), with the bytes they hold.
    let left = PRINT_LIMIT.saturating_sub(PRINTED.load(Relaxed)) as usize;
    if left == 0 {
        return;
    }
    let stride = (escaped.len() / left).max(1);
    for &c in escaped.iter().step_by(stride).take(left) {
        PRINTED.fetch_add(1, Relaxed);
        let at = start + c as usize * step;
        let hex = read32(at).map_or("unreadable".to_string(), |b| b.iter().map(|x| format!("{x:02x}")).collect());
        eprintln!(
            "VIctory: layer 1 check: record changed with no notification and no device call: heap {name}, address {at:#x}, offset {:#x}, record {c} (of {} this round), bytes {hex}",
            c as usize * step,
            escaped.len()
        );
    }
}

fn has(sorted: &[u32], i: u32) -> bool {
    sorted.binary_search(&i).is_ok()
}

/// The records of byte ranges `(from, to)` (absolute), merged by page: one range from the page's first marked record
/// to the end of its last, so that each page is read once however many of its records are marked.
pub(crate) fn page_ranges(indices: &[u32], start: usize, step: usize, page: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &i in indices {
        let from = start + i as usize * step;
        let to = from + step;
        match out.last_mut() {
            Some(last) if last.0 & !(page - 1) == from & !(page - 1) => last.1 = to,
            _ => out.push((from, to)),
        }
    }
    out
}

/// One round of the check for a heap: `hook_now` and `dev_now` were taken this round, `changed` are the records the
/// watch's pages and the compare found changed. A change is judged one round late (its notification may come after
/// the page was flagged): covered if notified in this round or the one before, else a device write if the layer's
/// methods wrote it in either, else escaped.
pub(crate) fn check_round(notes: &Notes, hook_now: &[u32], dev_now: &[u32], changed: &[u32], start: usize, step: usize, name: &'static str) {
    // Only the descriptor part is judged; what the ring part changes (constants and tables) is a gauge.
    let limit = notes.hook.limit() as u32;
    let ring = changed.iter().filter(|&&c| c >= limit).count();
    COUNTS[N_RING].fetch_add(ring as u64, Relaxed);
    let changed = &changed[..changed.len() - ring];
    let mut st = notes.check.lock().unwrap_or_else(|e| e.into_inner());
    let cands = std::mem::take(&mut st.cands);
    let mut escaped: Vec<u32> = Vec::new();
    for c in cands {
        if c >= limit {
            // The previous round may predate the initialization handoff.
            COUNTS[N_RING].fetch_add(1, Relaxed);
        } else if has(&st.hook_last, c) || has(hook_now, c) {
            COUNTS[N_COVERED].fetch_add(1, Relaxed);
        } else if has(&st.dev_last, c) || has(dev_now, c) {
            COUNTS[N_DEVICE].fetch_add(1, Relaxed);
            DEVICE_TOTAL.fetch_add(1, Relaxed);
        } else {
            COUNTS[N_ESCAPED].fetch_add(1, Relaxed);
            ESCAPED_TOTAL.fetch_add(1, Relaxed);
            escaped.push(c);
        }
    }
    diagnose(&escaped, start, step, name);
    for &c in changed {
        if has(hook_now, c) {
            COUNTS[N_COVERED].fetch_add(1, Relaxed);
        } else {
            st.cands.push(c);
        }
    }
    st.hook_last = hook_now.to_vec();
    st.dev_last = dev_now.to_vec();
}

/// With the frame line: what the layer's notifications did per frame over `frames`.
pub(crate) fn line(frames: f64, sync_ms: f64) {
    if !active() {
        return;
    }
    let [calls, outside, taken, covered, device, escaped, ring] =
        [N_CALLS, N_OUTSIDE, N_TAKEN, N_COVERED, N_DEVICE, N_ESCAPED, N_RING].map(|i| COUNTS[i].swap(0, Relaxed));
    let mut s = format!(
        "layer 1, descriptors (VICTORY_LAYER_DESCRIPTORS={}): per frame {:.0} notifications ({:.0} outside the watched heaps), \
         {:.0} records synced from them; {} heap pages not write-watched (the descriptor part of the main heap); heap sync {:.2} ms a frame",
        if on() { "1" } else { "check" },
        calls as f64 / frames,
        outside as f64 / frames,
        taken as f64 / frames,
        UNWATCHED_PAGES.load(Relaxed),
        sync_ms
    );
    if checking() {
        let outside: Vec<String> = SITES
            .iter()
            .zip(OUTSIDE_BY_SITE.iter())
            .map(|(n, c)| (n, c.load(Relaxed)))
            .filter(|(_, c)| *c > 0)
            .map(|(n, c)| format!("{n} {c}"))
            .collect();
        let mut top: Vec<(&str, u32, u64)> = BUCKETS.lock().unwrap_or_else(|e| e.into_inner()).clone();
        top.sort_by_key(|b| std::cmp::Reverse(b.2));
        let top: Vec<String> = top.iter().take(6).map(|(n, b, c)| format!("{n} records {}-{}: {c}", b << 12, (b << 12) + 4095)).collect();
        s.push_str(&format!(
            "; outside by writer since the start [{}]; escaped since the start by first dword: {} layer views, {} zero, {} small, {} other; where [{}]",
            outside.join(", "),
            KINDS[0].load(Relaxed),
            KINDS[1].load(Relaxed),
            KINDS[2].load(Relaxed),
            KINDS[3].load(Relaxed),
            top.join("; ")
        ));
        s.push_str(&format!(
            "; ring part changes per frame (gauge, still watched): {:.0}; descriptor part, changes the watch found per frame: {:.1} notified, {:.1} written by a device method only, {:.2} UNNOTIFIED \
             (since the start: {} device-only, {} unnotified)",
            ring as f64 / frames,
            covered as f64 / frames,
            device as f64 / frames,
            escaped as f64 / frames,
            DEVICE_TOTAL.load(Relaxed),
            ESCAPED_TOTAL.load(Relaxed)
        ));
    }
    tracing::info!("{s}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_and_take_records() {
        let m = NotifyMap::new(0x1000, 32, 10_000);
        assert!(m.set(0x1000, 32));
        assert!(m.set(0x1000 + 32 * 70, 64)); // two records
        assert!(m.set(0x1000 + 32 * 9_999, 1));
        assert!(!m.set(0x1000 + 32 * 10_000, 4), "past the heap");
        assert!(!m.set(0xFFF, 4), "before the heap");
        assert_eq!(m.take(), vec![0, 70, 71, 9_999]);
        assert!(m.take().is_empty(), "taken once");
        // a write straddling a record boundary marks both
        m.set(0x1000 + 30, 4);
        assert_eq!(m.take(), vec![0, 1]);
    }

    #[test]
    fn a_split_map_ignores_the_ring_part() {
        let m = NotifyMap::new(0, 32, 1000);
        m.set(32 * 900, 32); // before the split: marked, then dropped by take
        m.split(500);
        assert!(!m.set(32 * 600, 32), "ring part not told");
        assert!(m.set(32 * 499, 64), "straddling the split keeps the descriptor record");
        assert_eq!(m.take(), vec![499]);
    }

    #[test]
    fn range_notification_length_does_not_overflow() {
        let m = NotifyMap::new(0x1000, 32, 4);
        assert!(m.set(0x1020, usize::MAX));
        assert_eq!(m.take(), vec![1, 2, 3]);
    }

    #[test]
    fn marks_from_several_threads_are_all_found() {
        let m = std::sync::Arc::new(NotifyMap::new(0, 16, 100_000));
        let handles: Vec<_> = (0..4usize)
            .map(|t| {
                let m = m.clone();
                std::thread::spawn(move || {
                    for i in (t..100_000).step_by(4) {
                        m.set(i * 16, 16);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let all = m.take();
        assert_eq!(all.len(), 100_000);
        assert!(all.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn page_ranges_merge_by_page() {
        let r = page_ranges(&[0, 1, 3, 128, 130, 300], 0x10_0000, 32, 4096);
        assert_eq!(r, vec![(0x10_0000, 0x10_0000 + 4 * 32), (0x10_0000 + 128 * 32, 0x10_0000 + 131 * 32), (0x10_0000 + 300 * 32, 0x10_0000 + 301 * 32)]);
    }

    #[test]
    fn written_finds_its_heap_and_counts_the_rest() {
        let notes = register(Notes::new(0x4000_0000, 32, 1000)).unwrap();
        written(0x4000_0000 + 64, 32);
        written(0x5000_0000, 32);
        assert_eq!(notes.hook.take(), vec![2]);
        unregister(notes);
        written(0x4000_0000 + 64, 32);
        assert!(notes.hook.take().is_empty());
        // Reuse a slot and address. Removing an old map must not unregister
        // the new map, and its smaller bounds must be used for lookups.
        let next = register(Notes::new(0x4000_0000, 32, 4)).unwrap();
        unregister(notes);
        written(0x4000_0000 + 64, 32);
        written(0x4000_0000 + 4 * 32, 32);
        assert_eq!(next.hook.take(), vec![2]);
        assert!(find(0x4000_0000 + 4 * 32).is_none());
        unregister(next);
    }

    #[test]
    fn the_check_judges_a_round_late() {
        let notes = Notes::new(0, 32, 100);
        // round 1: record 5 changed, not yet notified; record 6 changed and notified
        check_round(&notes, &[6], &[], &[5, 6], 0, 32, "t");
        {
            let st = notes.check.lock().unwrap();
            assert_eq!(st.cands, vec![5]);
        }
        // round 2: record 5's notification arrives; record 9 changed with nothing
        check_round(&notes, &[5], &[], &[9], 0, 32, "t");
        let st = notes.check.lock().unwrap();
        assert_eq!(st.cands, vec![9], "5 was covered one round late");
    }

    #[test]
    fn check_excludes_pre_split_ring_candidates() {
        let memory = vec![0u8; 32 * 8192];
        let start = memory.as_ptr() as usize;
        let notes = Notes {
            hook: NotifyMap::new(start, 32, 8192),
            dev: NotifyMap::new(start, 32, 8192),
            handoff: Mutex::new(()),
            ring_rescan: AtomicBool::new(false),
            check: Mutex::new(CheckState::default()),
        };
        // Both changes were observed before initialization established the
        // split. Only the descriptor-side change is an escaped writer.
        const NAME: &str = "check-split-fixture";
        check_round(&notes, &[], &[], &[2, 5000], start, 32, NAME);
        notes.hook.split(4096);
        notes.dev.split(4096);
        check_round(&notes, &[], &[], &[], start, 32, NAME);
        let buckets = BUCKETS.lock().unwrap();
        let actual: Vec<_> = buckets.iter().filter(|b| b.0 == NAME).map(|b| (b.1, b.2)).collect();
        assert_eq!(actual, vec![(0, 1)], "only the descriptor-side candidate escaped");
    }
}
