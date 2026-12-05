//! Host-memory admission for speculative texture work and reusable upload storage.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

// The texture sweep may run for seconds inside a single submitted frame.
// An uninitialized, expired, or failed OS query cannot grant commit.
struct CommitAdmission {
    generation: AtomicU64,
    sampled_generation: AtomicU64,
    valid_until: AtomicU64,
    available: AtomicU64,
    sampling: AtomicBool,
    retry_at: AtomicU64,
}

impl CommitAdmission {
    const fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            sampled_generation: AtomicU64::new(0),
            valid_until: AtomicU64::new(0),
            available: AtomicU64::new(0),
            sampling: AtomicBool::new(false),
            retry_at: AtomicU64::new(0),
        }
    }

    fn cached(&self, now: u64) -> Option<u64> {
        let generation = self.generation.load(Ordering::Acquire);
        if now >= self.valid_until.load(Ordering::Acquire)
            || self.sampled_generation.load(Ordering::Acquire) != generation {
            return None;
        }
        let bytes = self.available.load(Ordering::Relaxed);
        (self.generation.load(Ordering::Acquire) == generation).then_some(bytes)
    }

    fn changed(&self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
    }

    fn sample(&self, now: u64, query: impl FnOnce() -> Option<u64>) -> u64 {
        if let Some(bytes) = self.cached(now) { return bytes; }
        // A concurrent sampler must not publish the previous, expired
        // measurement as a fresh authorization while querying the OS.
        if self.sampling.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            return 0;
        }
        let result = if let Some(bytes) = self.cached(now) {
            bytes
        } else {
            let generation = self.generation.load(Ordering::Acquire);
            let bytes = query().unwrap_or(0);
            self.available.store(bytes, Ordering::Relaxed);
            self.sampled_generation.store(generation, Ordering::Release);
            self.valid_until.store(now.saturating_add(32), Ordering::Release);
            // A native mutation during the query means the snapshot
            // cannot authorize work; force another OS sample.
            self.cached(now).unwrap_or(0)
        };
        self.sampling.store(false, Ordering::Release);
        result
    }

    fn defer(&self, now: u64) {
        // Match the existing D3D allocation-refusal cooldown. Repeated
        // failures may extend it, never shorten another caller's cooldown.
        self.retry_at.fetch_max(now.saturating_add(500), Ordering::Relaxed);
    }

    fn refused(&self, now: u64) -> bool {
        now < self.retry_at.load(Ordering::Relaxed)
    }

    fn allows(&self, now: u64, query: impl FnOnce() -> Option<u64>, enough: impl FnOnce(u64) -> bool) -> bool {
        if self.refused(now) { return false; }
        let commit = self.sample(now, query);
        // A native refusal may arrive while the OS sample is being taken.
        // Do not grant a new admission from that in-flight measurement.
        !self.refused(now) && enough(commit)
    }
}

static COMMIT: CommitAdmission = CommitAdmission::new();

/// A native allocation reported the OS system commitment limit. Share
/// this pressure evidence with the existing upload admission policy.
/// No device access, allocation retry, or guest budget arithmetic.
pub fn note_host_commit_limit() {
    COMMIT.defer(crate::host::coarse_ms());
}

/// Native backing was successfully committed or released. Invalidate
/// the short admission cache without subtracting guessed bytes from
/// OS commit headroom or touching the allocation-refusal cooldown.
pub fn note_host_commit_changed() {
    COMMIT.changed();
}

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        COMMIT.defer(crate::host::coarse_ms());
    }
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    COMMIT.refused(crate::host::coarse_ms())
}

fn commit_admitted(enough: impl FnOnce(u64) -> bool) -> bool {
    COMMIT.allows(crate::host::coarse_ms(),
        || memory_status().map(|status| status.ullAvailPageFile), enough)
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh 64 MiB upload block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Required, exact submission recovery is not speculative growth.
/// Sample real available commit afresh, leaving the full growth reserve
/// after the requested allocation. Do not clear the global OOM cooldown.
pub(crate) fn required_staging_room(bytes: u64) -> bool {
    memory_status().is_some_and(|status|
        required_staging_commit_room(status.ullAvailPageFile, bytes))
}

/// Private card mirrors consume ordinary pageable process commit. Use
/// an actual fresh OS sample, not the logical VRAM span ledger.
pub(crate) fn private_mirror_room(bytes: u64) -> bool {
    memory_status().is_some_and(|status|
        bytes != 0 && bytes < GIB
            && status.ullAvailPageFile.checked_sub(bytes).is_some_and(|left| left >= GIB))
}

fn required_staging_commit_room(commit: u64, bytes: u64) -> bool {
    bytes != 0 && bytes <= 64 * MIB
        && commit.checked_sub(bytes).is_some_and(|left| has_growth_reserve(left, false))
}

#[test]
fn cpu_b96_required_staging_preserves_real_commit_reserve() {
    assert!(required_staging_commit_room(GIB+64*MIB, 64*MIB));
    assert!(!required_staging_commit_room(GIB+64*MIB-1, 64*MIB));
    assert!(!required_staging_commit_room(u64::MAX, 64*MIB+1));
    assert!(!required_staging_commit_room(u64::MAX, 0));
    assert!(!required_staging_commit_room(0, MIB));
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    commit_admitted(|commit| has_upload_reserve(commit, bake))
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    commit_admitted(|commit| has_growth_reserve(commit, bake))
}

pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB))
}

/// Whether this PC has little RAM: under 24 GiB of physical memory in all
/// (`VICTORY_SMALL_MACHINE=1`: yes, `0`: no). The layer's caches were sized on a 32 GiB PC;
/// on a 16 GiB one the process held 12.6 to 13.9 GB private (run fox-plan1-fix1, 2026-11-27)
/// and the commit limit (30 GB) was nearly reached. Where this is true the caches that only
/// keep idle or made-ahead memory keep less ([`scratch_spare_most`], `crate::ahead`,
/// `crate::pool::room`); nothing that holds live data changes size.
pub(crate) fn small_machine() -> bool {
    static SMALL: OnceLock<bool> = OnceLock::new();
    *SMALL.get_or_init(|| match std::env::var("VICTORY_SMALL_MACHINE").ok().as_deref().map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => memory_status().is_some_and(|s| s.ullTotalPhys < 24 * GIB),
    })
}

/// The most bytes of scratch chunks (4 MiB each, upload memory) kept while no list holds them
/// when `VICTORY_KEEP_FREED` does not keep 1 GiB: 128 MiB, 64 MiB on a [`small_machine`]
/// (209 chunks, 138 MB alive, 22 MB spare in the world frame: the spare ones are few, the
/// saving is the idle tail after a loading screen's lists).
pub(crate) fn scratch_spare_most() -> u64 {
    if small_machine() { 64 << 20 } else { 128 << 20 }
}

fn next_pressure(was: bool, physical: u64, commit: u64) -> bool {
    if was {
        physical < 5 * GIB || commit < 6 * GIB
    } else {
        physical <= 3 * GIB || commit <= 4 * GIB
    }
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh() {
    let Some(status) = memory_status() else { return };
    let (physical, commit) = (status.ullAvailPhys, status.ullAvailPageFile);
    HEADROOM.store(physical.min(commit), Ordering::Relaxed);
    let was = pressured();
    let pressure = next_pressure(was, physical, commit);
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(physical_free_mib = physical >> 20, available_commit_mib = commit >> 20, "host memory pressure cleared");
        }
    }
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

/// True when OS commit headroom is critically low (< 1.5 GiB) or an allocation
/// just failed with `E_OUTOFMEMORY`, requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    !commit_admitted(|commit| commit >= 1536 * MIB)
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(bytes: u64, pressure: bool, critical: bool, limited: bool, staging: u64) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_b145_commit_admission_refuses_unknown_expired_and_failed_samples() {
        let admission = CommitAdmission::new();
        assert_eq!(admission.sample(0, || None), 0);
        assert_eq!(admission.sample(31, || panic!("cached failed sample")), 0);
        assert_eq!(admission.sample(32, || Some(2 * GIB)), 2 * GIB);
        assert_eq!(admission.sample(63, || panic!("cached valid sample")), 2 * GIB);
        // Simulate an ongoing native query with a previous high sample.
        assert_eq!(admission.sample(64, || {
            assert_eq!(admission.sample(64, || panic!("one sampler at a time")), 0);
            None
        }), 0);
        assert!(!has_growth_reserve(admission.sample(65, || panic!("cached failure")), false));
        assert!(has_growth_reserve(admission.sample(96, || Some(2 * GIB)), false));
    }

    #[test]
    fn cpu_b148_native_commit_lifecycle_invalidates_inflight_and_cached_samples() {
        let admission = CommitAdmission::new();
        assert_eq!(admission.sample(0, || Some(8 * GIB)), 8 * GIB);
        // Successful allocation invalidates before the 32ms expiry.
        admission.changed();
        assert_eq!(admission.sample(1, || Some(2 * GIB)), 2 * GIB);
        admission.changed();
        assert_eq!(admission.sample(2, || {
            // A retirement or allocation completed during this query.
            admission.changed();
            Some(8 * GIB)
        }), 0);
        assert_eq!(admission.sample(3, || Some(GIB)), GIB);
        admission.defer(4);
        admission.changed();
        // A release is not permission to cancel an actual refusal.
        assert!(!admission.allows(5, || panic!("cooldown"), |_| true));
        assert!(admission.allows(504, || Some(8 * GIB), |bytes| bytes >= GIB));
    }

    #[test]
    fn cpu_b145_native_commit_refusal_uses_monotonic_upload_cooldown() {
        let admission = CommitAdmission::new();
        assert!(!admission.refused(0));
        admission.defer(10);
        assert!(admission.refused(509));
        admission.defer(100);
        admission.defer(50);
        assert!(admission.refused(599));
        assert!(!admission.refused(600));
        // Fresh OS evidence, not expiration itself, authorizes growth.
        assert!(!admission.allows(599, || panic!("active cooldown"), |n| has_growth_reserve(n, false)));
        assert!(!admission.allows(600, || None, |n| has_growth_reserve(n, false)));
        assert!(admission.allows(632, || Some(2 * GIB), |n| has_growth_reserve(n, false)));
        assert!(!admission.allows(664, || {
            admission.defer(664);
            Some(8 * GIB)
        }, |n| has_growth_reserve(n, false)));
    }

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        assert!(next_pressure(false, 12 * GIB, 4 * GIB));
        assert!(next_pressure(false, 3 * GIB, 16 * GIB));
        assert!(next_pressure(true, 4 * GIB, 7 * GIB));
        assert!(next_pressure(true, 6 * GIB, 5 * GIB));
        assert!(!next_pressure(true, 5 * GIB, 6 * GIB));
        assert!(!next_pressure(false, 4 * GIB, 5 * GIB));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB - 1), 512 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }
}
