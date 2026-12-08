//! CPU-filled immutable texture prelude upload. The native growth boundary
//! reserves the aligned commitment, independently of the caller's TLS.

use super::{ALIVE, FrozenCopySource, Host, HostList, Ordering, SettledPrivateSubmission, card_steps, name, upload_ring};
use crate::residency::UploadGrowth;
use crate::texture::StrictCopySource;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Growth {
    Legacy,
    Mirrorless,
    Settled,
}

fn strict_source<T>(bounded: bool, settled: bool, ring: impl FnOnce() -> Option<T>,
    pool: impl FnOnce() -> Option<T>, grow: impl FnOnce(Growth) -> Option<T>) -> Option<T> {
    let growth = if settled { Growth::Settled }
        else if bounded { Growth::Mirrorless } else { Growth::Legacy };
    // A reserve refusal must not fall through to legacy growth.
    ring().or_else(pool).or_else(|| grow(growth))
}

impl HostList {
    pub(crate) fn copy_upload_strict(&self, host: &Host, size: u64, bounded: bool,
        required: bool, settled: Option<&SettledPrivateSubmission<'_>>)
        -> Option<(StrictCopySource, *mut u8)> {
        if size == 0 || size == u64::MAX || (bounded && size > 64 << 20) { return None; }
        if required { crate::texture::ahead::collect_reserved_direct_sources(); }
        let stage = card_steps::stage();
        let ring_source = |lease: super::UploadReservation| {
            let (buffer, base, data) = lease.region();
            (StrictCopySource::frozen(FrozenCopySource {
                buffer, base, lease: Some(lease), dedicated_bytes: 0 }, size), data)
        };
        strict_source(bounded, settled.is_some(), || {
            if stage > 1 { return None; }
            upload_ring::take_aligned_existing(size, 512).map(ring_source)
        }, || {
            if !required { return None; }
            let (piece, buffer, base, data) = crate::pool::staging_reuse_only(host, size)?;
            StrictCopySource::pooled(piece, buffer, base, size, data)
        }, |growth| {
            let (buffer, data) = match growth {
                // The proof already owns the cumulative attempt budget.
                // No ring initialization, new pool backing or shared L0
                // allocation can bypass it.
                Growth::Settled => settled?.allocate_required_upload(host, size)?,
                Growth::Mirrorless => host.upload_buffer_impl(size, false, UploadGrowth::BoundedRecovery,
                    &mut false, &mut false, None)?,
                Growth::Legacy => {
                    if stage <= 1 && let Some(lease) = upload_ring::take_aligned(size, 512) {
                        return Some(ring_source(lease));
                    }
                    if stage > 1 { host.shared_buffer(size)? } else { host.upload_buffer(size)? }
                }
            };
            name(&buffer, || format!("strict frozen upload {size:#x}"));
            ALIVE[6].fetch_add(1, Ordering::Relaxed);
            ALIVE[7].fetch_add(size, Ordering::Relaxed);
            Some((StrictCopySource::frozen(FrozenCopySource {
                buffer, base: 0, lease: None, dedicated_bytes: size }, size), data))
        })
    }
}

#[test]
fn cpu_b201_strict_required_source_reuses_before_bounded_growth() {
    for (bounded, settled, expected) in [
        (false, true, Growth::Settled), (true, true, Growth::Settled),
        (true, false, Growth::Mirrorless), (false, false, Growth::Legacy),
    ] {
        assert_eq!(strict_source(bounded, settled, || Some(7),
            || panic!("ring reuse must not touch the staging pool"),
            |_| panic!("ring reuse must not grow")), Some(7));
        assert_eq!(strict_source(bounded, settled, || None, || Some(8),
            |_| panic!("committed pool reuse must not grow")), Some(8));
        let attempts = std::cell::Cell::new(0);
        assert_eq!(strict_source(bounded, settled, || None, || None, |growth| {
            assert_eq!(growth, expected);
            attempts.set(attempts.get() + 1);
            None::<u8>
        }), None);
        assert_eq!(attempts.get(), 1);
    }
}
