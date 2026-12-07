//! Bounded, fence-isolated shader producer landing using the existing
//! CPU-mapped shadow. No second native mirror or deferred shared fetch.
use super::{CardWriteEpoch, Declared, HostList, Step, COPY_BACK, fail};
use std::sync::atomic::Ordering;

pub(super) fn capture(runs: &[&HostList], declared: &[Declared], picked: &crate::picked::Ranges,
    epoch: Option<&CardWriteEpoch>, number: u64) -> Option<crate::shadow::ExactCpuWrite> {
    // Only one original explicit range and one isolated recording. No
    // unknown writers, mixed CPU callbacks, or native/section aliases.
    let [run] = runs else { return None; };
    let [(shadow, ranges)] = declared else { return None; };
    let [range] = ranges.as_slice() else { return None; };
    if !picked.written.is_empty() || !picked.looked.is_empty() || crate::picked::marked(run)
        || super::two_queues::on() || crate::resource::native_title_used()
        || crate::watch::soft().is_some() {
        return None;
    }
    {
        let d = run.deferred();
        if d.has_cpu_landing() || !d.back_wanted.is_empty() || !d.before_submit.is_empty()
            || !d.after_submit.is_empty() || !d.recorded_host_writes.is_empty()
            || d.section_access() || !d.native_owners.is_empty() || !d.private_spans.is_empty()
            || !d.sparse_descriptor_pins.is_empty() || !d.prelude_uploads.is_empty()
            || !d.reserved_writes.is_empty() || !d.reserved_preludes.is_empty()
            || !d.copies.iter().all(|s| matches!(s, Step::Fill(..) | Step::Refresh(..) | Step::GpuWrite(..))) {
            return None;
        }
    }
    if range.0 >= range.1 || crate::descriptor::in_shader_heap(range.0, range.1 - range.0) {
        return None;
    }
    let now = crate::watch::changes();
    let epoch = epoch?.issued(now, now)?;
    shadow.capture_exact_cpu_write(number, *range, epoch)
}

/// Called only after the original native fence has completed, while the
/// submission mutex still excludes every later preparation and send.
pub(super) fn land(snapshot: crate::shadow::ExactCpuWrite, issued: Option<u64>) {
    let Some(written) = snapshot.land(issued) else {
        fail(format_args!("strict shader producer lost its immutable source, destination or publication proof"));
    };
    COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
}
