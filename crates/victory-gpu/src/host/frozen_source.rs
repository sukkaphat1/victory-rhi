//! A submission-local immutable upload owner. Kept separate from the
//! submission orchestration so occurrence-level retirement can evolve
//! without expanding the central host module.
use super::{ALIVE, Ordering, UploadReservation};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

/// A submission-local frozen upload, not a replayable recording's scratch.
/// Its sole lease and native buffer move together. The ordinary path pins
/// the shared owner through list retirement; exact one-shot fence receipts
/// may consume it earlier.
pub(crate) struct FrozenCopySource {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) base: u64,
    pub(super) lease: Option<UploadReservation>,
    pub(super) dedicated_bytes: u64,
}

impl FrozenCopySource {
    pub(crate) fn matches(&self, bytes: u64) -> bool {
        frozen_copy_source_matches(self.lease.as_ref(), &self.buffer, self.base, bytes)
    }
}

impl Drop for FrozenCopySource {
    fn drop(&mut self) {
        if self.dedicated_bytes != 0 {
            ALIVE[6].fetch_sub(1, Ordering::Relaxed);
            ALIVE[7].fetch_sub(self.dedicated_bytes, Ordering::Relaxed);
        }
    }
}

/// Recheck the exact suballocation named by an immutable frozen source.
/// Dedicated upload buffers begin at zero and are kept by their COM
/// owner. A ring range instead needs its independently retained lease.
fn frozen_copy_source_matches(lease: Option<&UploadReservation>,
    source: &ID3D12Resource, base: u64, bytes: u64) -> bool {
    match lease {
        None => base == 0,
        Some(lease) => {
            let (buffer, at, _) = lease.region();
            buffer.as_raw() == source.as_raw() && base == at && bytes <= lease.bytes()
        }
    }
}
