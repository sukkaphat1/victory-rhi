//! CPU-filled immutable texture prelude upload. The native growth boundary
//! reserves the aligned commitment, independently of the caller's TLS.

use super::{ALIVE, FrozenCopySource, Host, HostList, Ordering, card_steps, name, upload_ring};
use crate::residency::UploadGrowth;

impl HostList {
    pub(crate) fn copy_upload_strict(&self, host: &Host, size: u64)
        -> Option<(FrozenCopySource, *mut u8)> {
        if size == 0 || size > 64 << 20 { return None; }
        if card_steps::stage() <= 1
            && let Some(lease) = upload_ring::take_aligned_existing(size, 512)
        {
            let (buffer, base, data) = lease.region();
            return Some((FrozenCopySource { buffer, base, lease: Some(lease), dedicated_bytes: 0 }, data));
        }
        // This source is filled exclusively by the CPU and read by the
        // direct copy prelude, even at card-steps stage 2. No writable
        // shared resource, growing native pool, or unbounded retry.
        let (buffer, data) = host.upload_buffer_impl(size, false, UploadGrowth::BoundedRecovery,
            &mut false, &mut false)?;
        name(&buffer, || format!("strict frozen upload {size:#x}"));
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        Some((FrozenCopySource { buffer, base: 0, lease: None, dedicated_bytes: size }, data))
    }
}
