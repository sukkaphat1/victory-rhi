"""Summarize matched renderer presentation intervals; never launches a title.

Use logs from the same executable and settings, with the benchmark switch
set for both runs. A range is an inclusive start:end of present_sample IDs.
Only complete one-second metric windows inside that range are included.
"""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
FIELD = re.compile(r"\b([a-z_][a-z_0-9]*)=(\d+|true|false)\b")
TARGET = "victory_gpu::virtual_texture_benchmark"
GUEST_TARGET = "victory_hle::title_memory_accounting"
NATIVE_HEAP_TARGET = "victory_hle::native_heap_accounting"
HEAP_COMMITMENT_TARGET = "victory_hle::native_heap_commitment"
CRT_HEAP_TARGET = "victory_hle::crt_heap_accounting"
MISC_HEAP_TARGETS = {
    domain: "victory_hle::" + domain + "_accounting"
    for domain in ("local_heap", "global_heap", "task_heap")
}


def parse(text, *, guest_samples=None, native_heap_samples=None, crt_heap_samples=None, misc_heap_samples=None,
          heap_commitment_samples=None):
    samples, windows = {}, []
    for raw in text.splitlines():
        line = ANSI.sub("", raw)
        guest_event = guest_samples is not None and GUEST_TARGET in line
        heap_event = native_heap_samples is not None and NATIVE_HEAP_TARGET in line
        heap_commitment_event = heap_commitment_samples is not None and HEAP_COMMITMENT_TARGET in line
        crt_event = crt_heap_samples is not None and CRT_HEAP_TARGET in line
        misc_domain = next((domain for domain, target in MISC_HEAP_TARGETS.items() if target in line), None) if misc_heap_samples is not None else None
        if TARGET not in line and not guest_event and not heap_event and not heap_commitment_event and not crt_event and misc_domain is None:
            continue
        fields = {
            k: (v == "true" if v in ("true", "false") else int(v))
            for k, v in FIELD.findall(line)
        }
        if guest_event or heap_event or heap_commitment_event or crt_event or misc_domain is not None:
            sample = fields.get("present_sample")
            if type(sample) is int and sample > 0 and fields.get("sample_valid") is True:
                if misc_domain is not None:
                    misc_heap_samples[misc_domain].append(fields)
                elif heap_commitment_event:
                    heap_commitment_samples.append(fields)
                else:
                    (guest_samples if guest_event else native_heap_samples if heap_event else crt_heap_samples).append(fields)
        elif "presentation interval" in line:
            sample, ns = fields["present_sample"], fields["interval_ns"]
            if sample in samples or ns <= 0:
                raise ValueError("duplicate sample or invalid interval; use one process per log")
            samples[sample] = ns
        elif "presentation window" in line:
            windows.append(fields)
    if not samples:
        raise ValueError("no presentation interval samples; enable benchmark diagnostics")
    start = min(samples)
    if any(sample != start + offset for offset, sample in enumerate(samples)):
        raise ValueError("presentation samples are out of order or missing")
    if any(b["present_end"] <= a["present_end"] for a, b in zip(windows, windows[1:])):
        raise ValueError("metric windows are out of order")
    return samples, windows


def percentile(sorted_values, fraction):
    # Nearest rank, with 0 < fraction <= 1.
    return sorted_values[max(0, math.ceil(len(sorted_values) * fraction) - 1)]


def summarize(text, bounds):
    guest_samples = []
    native_heap_samples = []
    heap_commitment_samples = []
    crt_heap_samples = []
    misc_heap_samples = {domain: [] for domain in MISC_HEAP_TARGETS}
    samples, windows = parse(text, guest_samples=guest_samples, native_heap_samples=native_heap_samples,
                             crt_heap_samples=crt_heap_samples, misc_heap_samples=misc_heap_samples,
                             heap_commitment_samples=heap_commitment_samples)
    first, last = bounds
    if first < min(samples) or last > max(samples) or first > last:
        raise ValueError("requested sample range is not fully captured")
    values = sorted(samples[i] for i in range(first, last + 1))
    seconds = sum(values) / 1e9
    slow_count = max(1, math.ceil(len(values) / 100))
    result = {
        "samples": len(values),
        "duration_seconds": seconds,
        "average_fps": len(values) / seconds,
        "one_percent_low_fps": 1e9 / statistics.mean(values[-slow_count:]),
        "median_frame_ms": statistics.median(values) / 1e6,
        "p95_frame_ms": percentile(values, 0.95) / 1e6,
        "p99_frame_ms": percentile(values, 0.99) / 1e6,
        "max_frame_ms": values[-1] / 1e6,
        "complete_metric_windows": 0,
    }
    guest_samples = [w for w in guest_samples if first <= w["present_sample"] <= last]
    if guest_samples:
        guest_fields = ("owned_section_capacity", "owned_section_committed", "owned_private_capacity",
                        "owned_private_committed", "default_heap_logical_bytes", "tracked_subtotal")
        for w in guest_samples:
            if not all(type(w.get(field)) is int for field in guest_fields):
                raise ValueError("incomplete guest ownership sample")
            subtotal = w["owned_section_committed"] + w["owned_private_committed"] + w["default_heap_logical_bytes"]
            if (w["owned_section_committed"] > w["owned_section_capacity"]
                    or w["owned_private_committed"] > w["owned_private_capacity"]
                    or w["tracked_subtotal"] != subtotal):
                raise ValueError("inconsistent guest ownership sample")
        result["guest_ownership_samples"] = len(guest_samples)
        for field in guest_fields:
            result["guest_" + field + "_max"] = max(w[field] for w in guest_samples)
            result["guest_" + field + "_mean"] = statistics.mean(w[field] for w in guest_samples)
        # Older captures lack this field. Never treat missing coverage as zero.
        issued = [w for w in guest_samples if "issued_physical_pages" in w]
        for w in issued:
            pages = w["issued_physical_pages"]
            if type(pages) is not int or pages < 0 or pages * 65536 > w["owned_section_capacity"]:
                raise ValueError("inconsistent issued physical pages")
        if issued:
            result["guest_issued_physical_page_samples"] = len(issued)
            result["guest_issued_physical_pages_max"] = max(w["issued_physical_pages"] for w in issued)
            result["guest_issued_physical_pages_mean"] = statistics.mean(w["issued_physical_pages"] for w in issued)
        backing = [w for w in guest_samples if "owned_backing_committed_bytes" in w]
        for w in backing:
            if (type(w["owned_backing_committed_bytes"]) is not int
                    or w["owned_backing_committed_bytes"] != w["owned_section_committed"] + w["owned_private_committed"]):
                raise ValueError("inconsistent tracked backing commitment")
        if backing:
            result["guest_backing_commitment_samples"] = len(backing)
            result["guest_owned_backing_committed_bytes_max"] = max(w["owned_backing_committed_bytes"] for w in backing)
            result["guest_owned_backing_committed_bytes_mean"] = statistics.mean(w["owned_backing_committed_bytes"] for w in backing)
    for domain, observations, extra in (("native_heap", native_heap_samples, ("native_heap_created",)),
                                         ("crt_heap", crt_heap_samples, ())):
        rows = [w for w in observations if first <= w["present_sample"] <= last]
        if not rows:
            continue
        fields = (domain + "_logical_bytes", domain + "_blocks",
                  domain + "_unknown_successes") + extra
        for w in rows:
            if not all(type(w.get(field)) is int for field in fields):
                raise ValueError("incomplete " + domain + " sample")
            if w[domain + "_blocks"] == 0 and w[domain + "_logical_bytes"] != 0:
                raise ValueError("inconsistent " + domain + " sample")
        # Concurrent callers can publish spot samples in a different order
        # from observation. Report the counter, not an inferred event rate.
        result[domain + "_samples"] = len(rows)
        for field in fields:
            result[field + "_max"] = max(w[field] for w in rows)
            result[field + "_mean"] = statistics.mean(w[field] for w in rows)
    backing_rows = [w for w in heap_commitment_samples if first <= w["present_sample"] <= last]
    if backing_rows:
        fields = ("observed_heaps", "standalone_heaps", "measured_heaps", "committed_bytes", "extents")
        for w in backing_rows:
            if not all(type(w.get(field)) is int for field in fields):
                raise ValueError("incomplete native heap commitment sample")
            if (not 0 <= w["measured_heaps"] <= w["standalone_heaps"] <= w["observed_heaps"]
                    or w["extents"] < w["measured_heaps"]
                    or (w["measured_heaps"] == 0) != (w["committed_bytes"] == 0)
                    or (w["measured_heaps"] == 0) != (w["extents"] == 0)):
                raise ValueError("inconsistent native heap commitment coverage")
        result["native_heap_commitment_samples"] = len(backing_rows)
        measured = [w for w in backing_rows if w["measured_heaps"] != 0]
        result["native_heap_commitment_measured_samples"] = len(measured)
        for field in fields:
            # A missing walk is not a zero-byte measurement. Never add
            # these spot samples to process or guest tracked totals.
            rows = measured if field in ("committed_bytes", "extents") else backing_rows
            if rows:
                result["native_heap_commitment_" + field + "_max"] = max(w[field] for w in rows)
                result["native_heap_commitment_" + field + "_mean"] = statistics.mean(w[field] for w in rows)
    for domain, observations in misc_heap_samples.items():
        rows = [w for w in observations if first <= w["present_sample"] <= last]
        if not rows:
            continue
        fields = ("logical_bytes", "blocks", "unknown_successes")
        for w in rows:
            if not all(type(w.get(field)) is int for field in fields):
                raise ValueError("incomplete " + domain + " sample")
            if w["blocks"] == 0 and w["logical_bytes"] != 0:
                raise ValueError("inconsistent " + domain + " sample")
        result[domain + "_samples"] = len(rows)
        for field in fields:
            result[domain + "_" + field + "_max"] = max(w[field] for w in rows)
            result[domain + "_" + field + "_mean"] = statistics.mean(w[field] for w in rows)
    selected = [
        (i, w) for i, w in enumerate(windows)
        if w["presents"] > 0
        and w["elapsed_ns"] > 0
        and first <= w["present_end"] - w["presents"] + 1
        and w["present_end"] <= last
    ]
    result["complete_metric_windows"] = len(selected)
    if not selected:
        return result
    rows = [w for _, w in selected]
    elapsed = sum(w["elapsed_ns"] for w in rows) / 1e9
    presents = sum(w["presents"] for w in rows)
    result.update({
        "metric_window_seconds": elapsed,
        "cpu_prepare_ms_per_present": sum(w["cpu_prepare_us"] for w in rows) / 1000 / presents,
        "cpu_texture_prepare_ms_per_present": sum(w["cpu_texture_prepare_us"] for w in rows) / 1000 / presents,
        "texture_prepared_MiB_per_second": sum(w["texture_prepared_bytes"] for w in rows) / (1 << 20) / elapsed,
        "virtual_policy": rows[0]["virtual_policy"],
    })
    if any(w["virtual_policy"] != result["virtual_policy"] for w in rows):
        raise ValueError("virtual policy changed during selected windows")
    for flag in ("sparse_requested", "sparse_admission_ready"):
        if any(flag not in w for w in rows):
            raise ValueError("missing admission state: " + flag)
        result[flag] = rows[0][flag]
        if any(w[flag] != result[flag] for w in rows):
            raise ValueError("admission state changed: " + flag)
    for flag in ("sparse_active", "sparse_copy_ready", "readback_reuse_enabled",
                 "readback_footprint_cache_enabled", "readback_dense_enabled"):
        if all(flag in w for w in rows):
            result[flag] = rows[0][flag]
            if any(w[flag] != result[flag] for w in rows):
                raise ValueError("admission state changed: " + flag)
    # Keep renderer logical spans, retained block capacity, process commit,
    # and DXGI usage separate: these accounting domains overlap.
    for field in ("sparse_live_textures", "sparse_leased_bytes", "sparse_heap_bytes",
                  "logical_staging_bytes", "logical_capture_capacity_bytes", "logical_mirrorless_bytes",
                  "mirrorless_entries", "texture_pool_block_bytes", "staging_pool_block_bytes",
                  "private_card_cpu_commit_bytes", "private_card_cpu_reserved_bytes",
                  "private_card_cpu_metadata_bytes", "private_card_cpu_compressed_bytes", "logical_send_live_bytes",
                  "logical_send_spare_bytes", "send_spare_limit_bytes", "logical_readback_idle_charge_bytes",
                  "readback_footprint_cached_plans", "logical_readback_footprint_cache_bytes"):
        if all(field in w for w in rows):
            result[field + "_max"] = max(w[field] for w in rows)
            result[field + "_mean"] = statistics.mean(w[field] for w in rows)
    if all(all(field in w for field in ("sparse_live_textures", "sparse_leased_bytes",
                                       "sparse_sampleable_pins_total")) for w in rows):
        result["sparse_coverage_windows"] = sum(
            w["sparse_live_textures"] > 0 and w["sparse_leased_bytes"] > 0
            and w["sparse_sampleable_pins_total"] > 0 for w in rows)
    tile_fields = ("tile_pool_capacity_bytes", "tile_pool_live_bytes",
                   "tile_pool_pending_bytes", "tile_pool_free_bytes")
    tile_samples = [w for w in rows if w.get("tile_pool_valid") is True]
    for w in tile_samples:
        if not all(field in w for field in tile_fields):
            raise ValueError("incomplete tile pool snapshot")
        if sum(w[field] for field in tile_fields[1:]) != w[tile_fields[0]]:
            raise ValueError("inconsistent tile pool snapshot")
    if tile_samples:
        result["tile_pool_samples"] = len(tile_samples)
        for field in tile_fields:
            result[field + "_max"] = max(w[field] for w in tile_samples)
            result[field + "_mean"] = statistics.mean(w[field] for w in tile_samples)
    valid = [w for w in rows if w.get("dxgi_valid")]
    if valid:
        result["dxgi_samples"] = len(valid)
        for field in ("local_used", "nonlocal_used", "local_budget", "nonlocal_budget"):
            result[field + "_mean_MiB"] = statistics.mean(w[field] for w in valid) / (1 << 20)
            result[field + "_max_MiB"] = max(w[field] for w in valid) / (1 << 20)
    process = [w for w in rows if w.get("process_memory_valid") is True
               and all(field in w for field in ("process_commit_bytes", "process_working_set_bytes"))]
    if process:
        result["process_memory_samples"] = len(process)
        for field in ("process_commit_bytes", "process_working_set_bytes"):
            result[field + "_mean_MiB"] = statistics.mean(w[field] for w in process) / (1 << 20)
            result[field + "_max_MiB"] = max(w[field] for w in process) / (1 << 20)
    # Cumulative counters are differenced against the preceding window,
    # not the beginning of the process. Never infer a missing baseline.
    for field in (
        "reserved_submitted_bytes_total", "ahead_completed_bytes_total",
        "ordinary_submitted_payload_total", "reserved_submitted_payload_total",
        "ahead_completed_payload_total", "unmeasured_copy_boxes_total",
        "mirrorless_prepared_bytes_total",
        "private_card_cpu_reclaimed_bytes_total", "private_card_cpu_restored_bytes_total",
        "readback_reuse_hits_total", "readback_native_allocations_total",
        "readback_idle_trimmed_charge_bytes_total",
        "readback_footprint_hits_total", "readback_footprint_queries_total",
        "readback_dense_landed_total", "readback_dense_omitted_read_bytes_total",
    ):
        deltas, elapsed_ns = [], 0
        for i, w in selected:
            if i == 0 or field not in w or field not in windows[i - 1]:
                continue
            delta = w[field] - windows[i - 1][field]
            if delta < 0:
                raise ValueError("cumulative counter reset: " + field)
            deltas.append(delta)
            elapsed_ns += w["elapsed_ns"]
        if elapsed_ns:
            result[field.replace("_total", "")] = sum(deltas)
            if field in ("readback_reuse_hits_total", "readback_native_allocations_total",
                         "readback_footprint_hits_total", "readback_footprint_queries_total",
                         "readback_dense_landed_total"):
                result[field.replace("_total", "_per_second")] = sum(deltas) / (elapsed_ns / 1e9)
            elif field != "unmeasured_copy_boxes_total":
                result[field.replace("_total", "_MiB_per_second")] = sum(deltas) / (1 << 20) / (elapsed_ns / 1e9)
    return result


def bounds(value):
    try:
        first, last = map(int, value.split(":"))
        if first < 1 or last < first:
            raise ValueError
        return first, last
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected inclusive positive start:end sample IDs") from exc


def read_log(path):
    data = path.read_bytes()
    # Windows PowerShell redirection can use UTF-16, whereas the renderer
    # itself writes UTF-8 to stderr.
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    return data.decode(encoding, errors="replace")


def validate_comparison(disabled, enabled, mode):
    if mode == "policy":
        if disabled.get("virtual_policy") is not False or enabled.get("virtual_policy") is not True:
            raise ValueError("selected windows must prove disabled and enabled policies")
        if any(run.get(flag) is not False for run in (disabled, enabled)
               for flag in ("sparse_requested", "sparse_admission_ready")):
            raise ValueError("policy-only comparison requires disabled sparse admission")
        if any(run.get("sparse_active", False) for run in (disabled, enabled)):
            raise ValueError("policy-only comparison cannot contain active sparse resources")
        return
    # Isolate sparse mode, not the effects of the ordinary prefetch policy.
    # An environment switch or a compile gate alone is not usage evidence.
    for run in (disabled, enabled):
        if run.get("virtual_policy") is not True or run.get("sparse_admission_ready") is not True:
            raise ValueError("sparse comparison requires the same admitted policy build")
    if (disabled.get("sparse_requested") is not False
            or disabled.get("sparse_active") is not False
            or disabled.get("sparse_live_textures_max") != 0
            or disabled.get("sparse_leased_bytes_max") != 0):
        raise ValueError("baseline must prove no reserved texture usage")
    if (enabled.get("sparse_requested") is not True
            or enabled.get("sparse_active") is not True
            or not enabled.get("sparse_coverage_windows", 0)):
        raise ValueError("candidate lacks reserved allocations with completed descriptor coverage evidence")
    if disabled.get("sparse_copy_ready") != enabled.get("sparse_copy_ready"):
        raise ValueError("COPY-queue build gates differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("disabled", type=Path)
    parser.add_argument("enabled", type=Path)
    parser.add_argument("--disabled-range", type=bounds, required=True)
    parser.add_argument("--enabled-range", type=bounds, required=True)
    parser.add_argument("--mode", choices=("policy", "sparse"), default="policy")
    args = parser.parse_args()
    disabled = summarize(read_log(args.disabled), args.disabled_range)
    enabled = summarize(read_log(args.enabled), args.enabled_range)
    validate_comparison(disabled, enabled, args.mode)
    print(json.dumps({
        "mode": args.mode,
        "disabled": disabled, "enabled": enabled,
        "comparison": {
            "average_fps_change_percent": (enabled["average_fps"] / disabled["average_fps"] - 1) * 100,
            "one_percent_low_change_percent": (enabled["one_percent_low_fps"] / disabled["one_percent_low_fps"] - 1) * 100,
        },
        "limitations": "Presentation intervals, CPU preparation and logical copy traffic, not GPU execution/PCIe counters. Leases include retirement; cumulative descriptor pins prove completed coverage at publication, not shader use. Verify matched scene, visual correctness and actual sparse execution separately.",
    }, indent=2))


if __name__ == "__main__":
    main()
