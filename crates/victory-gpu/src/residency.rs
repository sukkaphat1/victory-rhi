//! Host-memory admission for speculative texture work and reusable upload storage.
use std::sync::{Mutex, OnceLock};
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
    sample: Mutex<Option<CommitSample>>,
    pending_growth: AtomicU64,
    retry_at: AtomicU64,
}

#[derive(Clone, Copy)]
struct CommitSample {
    generation: u64,
    valid_until: u64,
    available: u64,
}

/// Charge only in-progress native allocation requests, not another
/// persistent accounting of memory already included in the OS sample.
/// A driver may commit while its call is still running; counting those
/// pending bytes twice temporarily is conservative.
pub(crate) struct CommitGrowth<'a> {
    admission: &'a CommitAdmission,
    bytes: u64,
}

impl Drop for CommitGrowth<'_> {
    fn drop(&mut self) {
        // The allocation attempt has returned (including failures).
        // Invalidate earlier OS samples before removing its reservation.
        self.admission.changed();
        self.admission.pending_growth.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

#[derive(Clone, Copy)]
pub(crate) enum UploadGrowth {
    ExistingRequired,
    Speculative,
    BoundedRecovery,
    ReserveProtected,
}

impl CommitAdmission {
    const fn new() -> Self {
        Self {
            generation: AtomicU64::new(0),
            sample: Mutex::new(None),
            pending_growth: AtomicU64::new(0),
            retry_at: AtomicU64::new(0),
        }
    }

    fn cached(&self, now: u64, sample: Option<CommitSample>) -> Option<u64> {
        let sample = sample?;
        let generation = self.generation.load(Ordering::Acquire);
        if now >= sample.valid_until || sample.generation != generation {
            return None;
        }
        let pending = self.pending_growth.load(Ordering::Acquire);
        (self.generation.load(Ordering::Acquire) == generation)
            .then_some(sample.available.saturating_sub(pending))
    }

    fn changed(&self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
    }

    fn fresh_room(&self, query: impl FnOnce() -> Option<u64>) -> Option<u64> {
        let generation = self.generation.load(Ordering::Acquire);
        let available = query()?;
        let pending = self.pending_growth.load(Ordering::Acquire);
        (self.generation.load(Ordering::Acquire) == generation)
            .then_some(available.saturating_sub(pending))
    }

    fn begin_growth(&self, bytes: u64, policy: UploadGrowth, now: u64,
        query: impl FnOnce() -> Option<u64>) -> Option<CommitGrowth<'_>> {
        self.begin_aligned_growth(bytes, 65536, policy, now, query)
    }

    fn begin_aligned_growth(&self, bytes: u64, alignment: u64, policy: UploadGrowth, now: u64,
        query: impl FnOnce() -> Option<u64>) -> Option<CommitGrowth<'_>> {
        if !alignment.is_power_of_two() { return None; }
        let bytes = bytes.checked_next_multiple_of(alignment)?;
        if bytes == 0 { return None; }
        if matches!(policy, UploadGrowth::Speculative) && self.refused(now) {
            return None;
        }
        self.pending_growth.fetch_update(Ordering::AcqRel, Ordering::Acquire,
            |pending| pending.checked_add(bytes)).ok()?;
        self.changed();
        let permit = CommitGrowth { admission: self, bytes };
        // Preserve existing required allocation semantics. Speculative
        // growth and the already-bounded recovery path must leave the
        // real reserve after all concurrent upload requests.
        let admitted = match policy {
            UploadGrowth::ExistingRequired => true,
            UploadGrowth::Speculative => self.fresh_room(query).is_some_and(|left| left >= GIB)
                && !self.refused(now),
            UploadGrowth::BoundedRecovery => bytes <= 64 * MIB
                && self.fresh_room(query).is_some_and(|left| left >= GIB),
            // Preserve the existing optional mirror/section and exact
            // copy-only send limit and actual post-commit reserve. This
            // policy is independent of speculative upload cooldown.
            UploadGrowth::ReserveProtected => bytes < GIB
                && self.fresh_room(query).is_some_and(|left| left >= GIB),
        };
        admitted.then_some(permit)
    }

    fn sample(&self, now: u64, query: impl FnOnce() -> Option<u64>) -> u64 {
        // Generation, expiry and available bytes belong to one snapshot.
        // Independent atomics allowed a reader to combine an old expiry
        // with a new measurement (or vice versa) during publication.
        // Never wait behind another sampler while holding a pool lock.
        let Ok(mut sample) = self.sample.try_lock() else { return 0; };
        if let Some(bytes) = self.cached(now, *sample) { return bytes; }
        let generation = self.generation.load(Ordering::Acquire);
        let available = query().unwrap_or(0);
        *sample = Some(CommitSample { generation, available, valid_until: now.saturating_add(32) });
        // Mutations do not acquire the sample lock, including a native
        // notification during the query. An invalid sample grants nothing.
        self.cached(now, *sample).unwrap_or(0)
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
        let generation = self.generation.load(Ordering::Acquire);
        let commit = self.sample(now, query);
        // A native refusal may arrive while the OS sample is being taken.
        // Do not grant a new admission from that in-flight measurement.
        commit != 0 && enough(commit)
            && self.generation.load(Ordering::Acquire) == generation
            && !self.refused(now)
    }
}

static COMMIT: CommitAdmission = CommitAdmission::new();

/// Called at the actual new native upload/CPU-mapped heap allocation,
/// not at reuse of already allocated pool storage.
pub(crate) fn begin_upload_growth(bytes: u64, policy: UploadGrowth) -> Option<CommitGrowth<'static>> {
    with_growth_priority(policy, crate::tiles::optional_allocation_paused, || {
        COMMIT.begin_growth(bytes, policy, crate::host::coarse_ms(),
            || memory_status().map(|status| status.ullAvailPageFile))
    })
}

/// Placed native buffers are an optional optimization: callers retain
/// their original policy for the exact committed fallback. A required
/// small resource must not unconditionally authorize a fresh 64 MiB
/// pool heap, especially during mandatory restoration. Only the new
/// backing is gated here, not already committed pool ranges.
fn optional_placed_growth_policy(policy: UploadGrowth) -> UploadGrowth {
    match policy {
        UploadGrowth::ExistingRequired => UploadGrowth::Speculative,
        other => other,
    }
}

pub(crate) fn begin_placed_upload_growth(bytes: u64, policy: UploadGrowth) -> Option<CommitGrowth<'static>> {
    begin_upload_growth(bytes, optional_placed_growth_policy(policy))
}

/// Recovery has priority over fresh speculative backing even when the
/// allocator is reached from a worker without title TLS. Recheck after
/// sampling and reserving commit; a dropped permit spends no capacity.
/// Work admitted before a recovery lane begins may still finish.
fn with_growth_priority<T>(policy: UploadGrowth, paused: impl Fn() -> bool,
    reserve: impl FnOnce() -> Option<T>) -> Option<T> {
    let speculative = matches!(policy, UploadGrowth::Speculative);
    if speculative && paused() { return None; }
    let permit = reserve()?;
    if speculative && paused() { return None; }
    Some(permit)
}

/// Private mirror backing uses native page commitments, not D3D heap
/// granularity. New optional mirrors must leave the reserve; restoring
/// an existing mirror is required and retains the native failure policy.
pub(crate) fn begin_private_mirror_growth(bytes: usize, page: usize, required: bool) -> Option<CommitGrowth<'static>> {
    COMMIT.begin_aligned_growth(bytes as u64, page as u64,
        if required { UploadGrowth::ExistingRequired } else { UploadGrowth::ReserveProtected },
        crate::host::coarse_ms(), || memory_status().map(|status| status.ullAvailPageFile))
}

pub(crate) fn upload_growth_policy() -> UploadGrowth {
    if crate::texture::PICKING.get().is_some() && !crate::texture::BAKING.get() {
        UploadGrowth::Speculative
    } else {
        UploadGrowth::ExistingRequired
    }
}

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

/// A native growth refusal is not a failed staging handout if a completed
/// pool range became available in the meantime. Preserve any earlier
/// deferral on this thread, but do not report this satisfied request as due.
pub(crate) fn staging_attempt<T>(attempt: impl FnOnce() -> Option<T>) -> Option<T> {
    let previous = STAGING_DEFERRED.get();
    let result = attempt();
    if result.is_some() || previous {
        STAGING_DEFERRED.set(previous);
    }
    result
}

#[test]
fn cpu_b196_staging_attempt_preserves_prior_deferral_only() {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { STAGING_DEFERRED.set(self.0); }
    }
    let _restore = Restore(take_staging_deferred());
    assert_eq!(staging_attempt(|| {
        note_staging_deferred();
        Some(1)
    }), Some(1));
    assert!(!take_staging_deferred());
    assert_eq!(staging_attempt(|| {
        note_staging_deferred();
        None::<u8>
    }), None);
    assert!(take_staging_deferred());
    note_staging_deferred();
    assert_eq!(staging_attempt(|| Some(2)), Some(2));
    assert!(take_staging_deferred());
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
    COMMIT.fresh_room(|| memory_status().map(|status| status.ullAvailPageFile))
        .is_some_and(|available| required_staging_commit_room(available, bytes))
}

/// Private card mirrors consume ordinary pageable process commit. Use
/// an actual fresh OS sample, not the logical VRAM span ledger.
pub(crate) fn private_mirror_room(bytes: u64) -> bool {
    COMMIT.fresh_room(|| memory_status().map(|status| status.ullAvailPageFile)).is_some_and(|available|
        bytes != 0 && bytes < GIB
            && available.checked_sub(bytes).is_some_and(|left| left >= GIB))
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
    fn cpu_b153_growth_reserves_actual_new_backing_across_allocators() {
        let admission = CommitAdmission::new();
        let first = admission.begin_growth(32 * MIB, UploadGrowth::Speculative, 0,
            || Some(GIB + 64 * MIB)).unwrap();
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 32 * MIB);
        // A pool's new block and the committed fallback of another caller
        // cannot both spend the same headroom.
        assert!(admission.begin_growth(64 * MIB, UploadGrowth::Speculative, 1,
            || Some(GIB + 64 * MIB)).is_none());
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 32 * MIB);
        assert_eq!(admission.sample(1, || Some(GIB + 64 * MIB)), GIB + 32 * MIB);
        let second = admission.begin_growth(32 * MIB - 1, UploadGrowth::BoundedRecovery, 2,
            || Some(GIB + 64 * MIB)).unwrap();
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 64 * MIB);
        assert_eq!(admission.fresh_room(|| Some(GIB + 64 * MIB)), Some(GIB));
        drop(first);
        // The returned allocation is now in the OS sample, never just
        // returned to the old cached headroom as if it had been freed.
        assert_eq!(admission.sample(3, || Some(GIB + 32 * MIB)), GIB);
        drop(second);
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 0);
        assert_eq!(admission.sample(4, || Some(GIB)), GIB);
    }

    #[test]
    fn cpu_b153_growth_refusal_preserves_required_policy_and_releases_charge() {
        let admission = CommitAdmission::new();
        admission.defer(1);
        assert!(admission.begin_growth(MIB, UploadGrowth::Speculative, 2,
            || panic!("cooldown")).is_none());
        let required = admission.begin_growth(1, UploadGrowth::ExistingRequired, 2,
            || panic!("legacy required path retains native decision")).unwrap();
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 65536);
        assert!(admission.begin_growth(64 * MIB + 1, UploadGrowth::BoundedRecovery, 2,
            || panic!("outside bounded recovery")).is_none());
        assert!(admission.begin_growth(MIB, UploadGrowth::BoundedRecovery, 2,
            || { admission.changed(); Some(8 * GIB) }).is_none());
        let recovery = admission.begin_growth(MIB, UploadGrowth::BoundedRecovery, 2,
            || Some(2 * GIB)).unwrap();
        drop(recovery);
        drop(required);
        assert!(admission.refused(2));
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 0);
        assert!(admission.begin_growth(u64::MAX, UploadGrowth::ExistingRequired, 2,
            || None).is_none());
    }

    #[test]
    fn cpu_b156_private_mirror_growth_coordinates_native_page_and_upload_commit() {
        let admission = CommitAdmission::new();
        let mirror = admission.begin_aligned_growth(4097, 4096, UploadGrowth::ReserveProtected, 0,
            || Some(GIB + 65536 + 4096)).unwrap();
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 8192);
        assert!(admission.begin_growth(65536, UploadGrowth::Speculative, 1,
            || Some(GIB + 65536 + 4096)).is_none());
        admission.defer(2);
        let restore = admission.begin_aligned_growth(4096, 4096, UploadGrowth::ExistingRequired, 3,
            || panic!("required restoration must not become optional")).unwrap();
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 12288);
        assert!(admission.begin_aligned_growth(GIB, 4096, UploadGrowth::ReserveProtected, 3,
            || panic!("mirror limit")).is_none());
        assert!(admission.begin_aligned_growth(4096, 4096, UploadGrowth::ReserveProtected, 3,
            || Some(GIB + 12288)).is_none());
        drop(mirror);
        drop(restore);
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 0);
        assert!(admission.refused(3));
        assert!(admission.begin_aligned_growth(1, 0, UploadGrowth::ReserveProtected, 3, || None).is_none());
    }

    #[test]
    fn cpu_b157_worker_upload_growth_obeys_recovery_priority_at_native_boundary() {
        use std::cell::Cell;
        let admission = CommitAdmission::new();
        let paused = Cell::new(true);
        assert!(with_growth_priority(UploadGrowth::Speculative, || paused.get(),
            || -> Option<()> { panic!("paused recovery must not allocate") }).is_none());
        paused.set(false);
        let refused = with_growth_priority(UploadGrowth::Speculative, || paused.get(), || {
            admission.begin_growth(64 * MIB, UploadGrowth::Speculative, 1, || {
                paused.set(true);
                Some(2 * GIB)
            })
        });
        assert!(refused.is_none());
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 0);
        let required = with_growth_priority(UploadGrowth::ExistingRequired, || paused.get(),
            || admission.begin_growth(MIB, UploadGrowth::ExistingRequired, 2, || None)).unwrap();
        let recovery = with_growth_priority(UploadGrowth::BoundedRecovery, || paused.get(),
            || admission.begin_growth(MIB, UploadGrowth::BoundedRecovery, 2, || Some(2 * GIB))).unwrap();
        drop(required);
        drop(recovery);
        paused.set(false);
        let accepted = with_growth_priority(UploadGrowth::Speculative, || paused.get(),
            || admission.begin_growth(MIB, UploadGrowth::Speculative, 3, || Some(2 * GIB))).unwrap();
        drop(accepted);
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 0);
    }

    #[test]
    fn cpu_b201_optional_placed_growth_preserves_exact_required_fallback() {
        use std::cell::Cell;
        let admission = CommitAdmission::new();
        let paused = Cell::new(false);
        let original = UploadGrowth::ExistingRequired;
        let placed = optional_placed_growth_policy(original);
        let begin = |policy, bytes, tick, available| {
            with_growth_priority(policy, || paused.get(), ||
                admission.begin_growth(bytes, policy, tick, || Some(available)))
        };
        let block = 64 * MIB;
        let exact = MIB;
        let available = GIB + block;
        // A mandatory recovery already holds a real reservation. The
        // optional 64 MiB backing must not spend those same bytes.
        let recovery = begin(UploadGrowth::BoundedRecovery, exact, 0, available).unwrap();
        assert!(begin(placed, block, 0, available).is_none());
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), exact);
        // The exact existing-required fallback retains its native decision.
        let fallback = admission.begin_growth(exact, original, 0,
            || panic!("required fallback still uses native decision")).unwrap();
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 2 * exact);
        drop(fallback);
        drop(recovery);
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 0);

        // A mandatory lane may begin during sampling, so the optional
        // placed permit must be dropped at the final priority recheck.
        assert!(with_growth_priority(placed, || paused.get(), || {
            admission.begin_growth(block, placed, 1, || {
                paused.set(true);
                Some(available)
            })
        }).is_none());
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 0);
        assert!(begin(placed, block, 1, available).is_none());
        let mandatory = begin(UploadGrowth::BoundedRecovery, exact, 1, available).unwrap();
        drop(mandatory);
        paused.set(false);
        // A concurrent native commitment mutation invalidates in-flight
        // evidence. A later fresh sample may admit the optional heap.
        assert!(admission.begin_growth(block, placed, 2, || {
            admission.changed();
            Some(available)
        }).is_none());
        assert!(begin(placed, block, 2, available - 1).is_none());
        let accepted = begin(placed, block, 2, available).unwrap();
        drop(accepted);
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 0);
        // Preserve explicit policies, especially the mandatory lane's
        // bounded recovery semantics and independence from OOM cooldown.
        admission.defer(3);
        assert!(begin(placed, block, 3, available).is_none());
        let bounded = optional_placed_growth_policy(UploadGrowth::BoundedRecovery);
        assert!(begin(bounded, block + 1, 3, u64::MAX).is_none());
        let recovery = begin(bounded, block, 3, available).unwrap();
        drop(recovery);
        let protected = optional_placed_growth_policy(UploadGrowth::ReserveProtected);
        assert!(begin(protected, GIB, 3, u64::MAX).is_none());
        assert_eq!(admission.pending_growth.load(Ordering::Acquire), 0);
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
