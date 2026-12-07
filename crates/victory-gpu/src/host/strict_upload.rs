//! CPU-filled immutable texture prelude upload. The native growth boundary
//! reserves the aligned commitment, independently of the caller's TLS.

use super::{ALIVE, FrozenCopySource, Host, HostList, Ordering, card_steps, name, upload_ring};
use crate::residency::UploadGrowth;

impl HostList {
    pub(crate) fn copy_upload_strict(&self, host: &Host, size: u64, bounded: bool)
        -> Option<(FrozenCopySource, *mut u8)> {
        if size == 0 || size == u64::MAX || (bounded && size > 64 << 20) { return None; }
        let stage = card_steps::stage();
        // A mirrorless occurrence keeps B199's reserve contract. A
        // required fallback with an existing mirror retains its previous
        // allocation policy, but does not publish ownership prematurely.
        if stage <= 1
            && let Some(lease) = if bounded { upload_ring::take_aligned_existing(size, 512) }
                else { upload_ring::take_aligned(size, 512) }
        {
            let (buffer, base, data) = lease.region();
            return Some((FrozenCopySource { buffer, base, lease: Some(lease), dedicated_bytes: 0 }, data));
        }
        // The bounded source is CPU-filled even at card-steps stage 2:
        // no writable shared resource, native pool growth or retry.
        // The legacy mirrored fallback retains its previous choices.
        let (buffer, data) = if bounded {
            host.upload_buffer_impl(size, false, UploadGrowth::BoundedRecovery,
                &mut false, &mut false)?
        } else if stage > 1 {
            host.shared_buffer(size)?
        } else {
            host.upload_buffer(size)?
        };
        name(&buffer, || format!("strict frozen upload {size:#x}"));
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        Some((FrozenCopySource { buffer, base: 0, lease: None, dedicated_bytes: size }, data))
    }
}
