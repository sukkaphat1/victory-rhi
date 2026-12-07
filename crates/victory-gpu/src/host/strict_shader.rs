//! Bounded, fence-isolated shader producer landing using the existing
//! CPU-mapped shadow. No second native mirror or deferred shared fetch.
use super::{Batch, CardPlan, Declared, Host, HostList, Step, COPY_BACK, CARD_WORK, fail};
use crate::shadow::{ExactCpuWrite, ConfirmedCardWrite};
use std::sync::atomic::Ordering;
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{ID3D12Resource, D3D12_RESOURCE_DIMENSION_BUFFER};

pub(super) enum ExactShader {
    Cpu(ExactCpuWrite),
    Card(ConfirmedCardWrite),
}

pub(super) fn capture(host: &Host, submitted: &mut u64, runs: &[&HostList],
    declared: &[Declared], picked: &crate::picked::Ranges, card: Option<&CardPlan>,
    batch: &Batch, number: u64) -> Option<ExactShader> {
    // One original explicit shadow and one isolated recording. No
    // unknown writers, mixed CPU callbacks, or native/section aliases.
    let [run] = runs else { return None; };
    let [(shadow, ranges)] = declared else { return None; };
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
    if ranges.is_empty() || ranges.len() > 8 || ranges.iter().any(|r|
        r.0 >= r.1 || crate::descriptor::in_shader_heap(r.0, r.1 - r.0)) {
        return None;
    }
    let now = crate::watch::changes();
    if shadow.carded() {
        // Require a one-to-one match with the actual native CardPlan.
        // Coalesced/extra/missing declarations are not exact sources.
        let plan = &card?.ranges;
        if plan.len() != ranges.len() || plan.iter().any(|r|
            r.picked || !std::sync::Arc::ptr_eq(shadow, &r.shadow) || !ranges.contains(&r.declared))
            || ranges.iter().any(|range| plan.iter().filter(|r| r.declared == *range).count() != 1) {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        if super::timing() { return None; }
        let observation = batch.card_write_epoch.as_ref()?;
        let epoch = observation.issued(now, now)?;
        let candidate = shadow.capture_exact_card_set(number, ranges, epoch)?;
        // card_before has already enqueued the real upload prelude. A
        // separate same-queue buffer copy now sees the actual preimage.
        // Wait before admitting: a stale CPU baseline selects the
        // unchanged isolated fallback before the producer is issued.
        let pre = fetch_card(host, submitted, &candidate.sources())?;
        let now = crate::watch::changes();
        if observation.issued(now, now) != Some(epoch) { return None; }
        candidate.confirm_before(&pre).map(ExactShader::Card)
    } else {
        let epoch = batch.cpu_write_epoch.as_ref()?.issued(now, now)?;
        shadow.capture_exact_cpu_set(number, ranges, epoch).map(ExactShader::Cpu)
    }
}

/// Reuse the actual synchronous card fetch allocator, list and staging
/// buffer. Both copies get their own confirmed native fence; CPU bytes
/// are frozen before this scratch may be used again. No hash comparison
/// decides whether an exact producer's range is copied.
fn fetch_card(host: &Host, submitted: &mut u64,
    sources: &[(&ID3D12Resource, u64, u64)]) -> Option<Vec<u8>> {
    if sources.is_empty() || sources.len() > 8 { return None; }
    let len = sources.iter().try_fold(0u64, |total, &(_, _, len)| {
        if len == 0 { return None; }
        total.checked_add(len).filter(|&v| v <= 4096)
    })?;
    let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let work = work.as_mut()?;
    if work.out != 1 { return None; }
    if work.fetched.as_ref().is_none_or(|f| f.2 < len) {
        let (buffer, data) = host.shared_buffer(4096)?;
        work.fetched = Some((buffer, data as usize, 4096));
    }
    let (fetched, data, _) = work.fetched.as_ref()?;
    // Check the actual native resources before recording the exact copy;
    // the declaration's logical span alone is not native extent proof.
    let to = unsafe { fetched.GetDesc() };
    if *data == 0 || to.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || len > to.Width {
        return None;
    }
    for &(source, offset, bytes) in sources {
        let from = unsafe { source.GetDesc() };
        if source.as_raw() == fetched.as_raw() || from.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            || offset.checked_add(bytes)? > from.Width {
            return None;
        }
    }
    let target = submitted.checked_add(1).filter(|v| *v != u64::MAX)?;
    let (allocator, list) = &work.fetch;
    let waiting = std::time::Instant::now();
    // Same direct-queue copy boundary as Host::card_back: the prior
    // ExecuteCommandLists call's buffer states decay before this one.
    // The submission lock excludes later producers and previous flights
    // have settled. No allocator reuse before its own exact fence.
    let ran = unsafe {
        (|| -> windows::core::Result<()> {
            allocator.Reset()?;
            list.Reset(allocator, None)?;
            let mut at = 0;
            for &(source, offset, bytes) in sources {
                list.CopyBufferRegion(fetched, at, source, offset, bytes);
                at += bytes;
            }
            list.Close()?;
            host.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
            host.card_sent();
            host.queue.Signal(&host.fence, target)?;
            *submitted = target;
            let was_working = super::working(false);
            super::wait_for_submission(&host.device, &host.fence, target, host.event, target - 1);
            super::stood(waiting);
            super::working(was_working);
            host.device.GetDeviceRemovedReason()?;
            Ok(())
        })()
    };
    if let Err(e) = ran {
        // The shared fetch list may have been reset or executed. Do not
        // fall back to a possibly poisoned allocator/list or scratch.
        fail(format_args!("exact card shader capture failed ({e})"));
    }
    let bytes = unsafe { std::slice::from_raw_parts(*data as *const u8, len as usize) }.to_vec();
    use crate::shadow::CARD_STATS;
    CARD_STATS[3].fetch_add(sources.len() as u64, Ordering::Relaxed);
    CARD_STATS[4].fetch_add(len, Ordering::Relaxed);
    CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
    CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(bytes)
}

/// Called only after the original native fence has completed, while the
/// submission mutex still excludes every later preparation and send.
pub(super) fn land(host: &Host, submitted: &mut u64, snapshot: Option<ExactShader>,
    card: Option<&CardPlan>, back: &[Declared], cpu_epoch: Option<u64>, card_epoch: Option<u64>,
    number: u64) {
    // The legacy CardPlan also includes unrelated uploads when the exact
    // producer is CPU-backed. Preserve its normal accounting/merge.
    if !matches!(snapshot, Some(ExactShader::Card(_))) && let Some(card) = card {
        host.card_back(card, submitted, &mut std::collections::HashSet::new(), card_epoch);
    }
    let written = match snapshot {
        Some(ExactShader::Cpu(snapshot)) => snapshot.land(cpu_epoch),
        Some(ExactShader::Card(snapshot)) => {
            let bytes = fetch_card(host, submitted, &snapshot.sources()).unwrap_or_else(||
                fail(format_args!("exact card shader postimage unavailable")));
            snapshot.land(card_epoch, bytes)
        }
        None => {
            super::hand_back(back, cpu_epoch, Some(number));
            return;
        }
    };
    let Some(written) = written else {
        fail(format_args!("strict shader producer lost its immutable source, destination or publication proof"));
    };
    COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
}
