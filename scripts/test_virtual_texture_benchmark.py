"""Independently authored synthetic logs; no rendering or game execution."""
import unittest
from virtual_texture_benchmark import summarize, parse, validate_comparison, GUEST_TARGET, TARGET


def sample(i, ns):
    return f"{TARGET}: presentation interval present_sample={i} interval_ns={ns}"


def window(end, policy="false", total=0):
    return (
        f"{TARGET}: presentation window present_end={end} presents=100 elapsed_ns=1000000000 "
        f"cpu_prepare_us=300000 cpu_texture_prepare_us=100000 texture_prepared_bytes=1048576 "
        f"dxgi_valid=true local_budget=12884901888 local_used=8589934592 "
        f"nonlocal_budget=4294967296 nonlocal_used=1048576 virtual_policy={policy} sparse_requested=false sparse_admission_ready=false "
        f"reserved_submitted_bytes_total={total} ahead_completed_bytes_total={total}"
    )


class BenchmarkTests(unittest.TestCase):
    def test_fps_and_tail_calculations(self):
        data = "\n".join(sample(i, 10_000_000 if i != 100 else 100_000_000)
                         for i in range(1, 101))
        result = summarize(data, (1, 100))
        self.assertAlmostEqual(result["average_fps"], 100 / 1.09)
        self.assertEqual(result["one_percent_low_fps"], 10)
        self.assertEqual(result["median_frame_ms"], 10)
        self.assertEqual(result["p99_frame_ms"], 10)
        self.assertEqual(result["max_frame_ms"], 100)
        self.assertEqual(result["complete_metric_windows"], 0)

    def test_complete_windows_and_counter_deltas(self):
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 301)] +
                         [window(100, total=1048576), window(200, total=3145728), window(300, total=4194304)])
        result = summarize(data, (101, 299))
        self.assertEqual(result["complete_metric_windows"], 1)
        self.assertEqual(result["cpu_prepare_ms_per_present"], 3)
        self.assertEqual(result["cpu_texture_prepare_ms_per_present"], 1)
        self.assertEqual(result["local_used_max_MiB"], 8192)
        self.assertEqual(result["reserved_submitted_bytes"], 2097152)
        self.assertEqual(result["ahead_completed_bytes_MiB_per_second"], 2)
        self.assertFalse(result["virtual_policy"])

    def test_invalid_samples_and_changed_policy(self):
        for data in (sample(1, 10) + "\n" + sample(3, 10),
                     sample(1, 10) + "\n" + sample(1, 10),
                     sample(1, 0)):
            with self.assertRaises(ValueError):
                parse(data)
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 201)] +
                         [window(100), window(200, policy="true")])
        with self.assertRaises(ValueError):
            summarize(data, (1, 200))

    def test_missing_baseline_is_not_a_transfer_measurement(self):
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 101)] +
                         [window(100, total=1048576)])
        self.assertNotIn("reserved_submitted_bytes", summarize(data, (1, 100)))

    def test_readback_reuse_requires_observed_hits_and_separate_idle_charge(self):
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 301)] + [
            window(100) + " readback_reuse_enabled=true logical_readback_idle_charge_bytes=65536 readback_reuse_hits_total=3 readback_native_allocations_total=7 readback_idle_trimmed_charge_bytes_total=0",
            window(200) + " readback_reuse_enabled=true logical_readback_idle_charge_bytes=131072 readback_reuse_hits_total=9 readback_native_allocations_total=8 readback_idle_trimmed_charge_bytes_total=65536",
            window(300) + " readback_reuse_enabled=true logical_readback_idle_charge_bytes=0 readback_reuse_hits_total=12 readback_native_allocations_total=10 readback_idle_trimmed_charge_bytes_total=196608",
        ])
        result = summarize(data, (101, 299))
        self.assertTrue(result["readback_reuse_enabled"])
        self.assertEqual(result["readback_reuse_hits"], 6)
        self.assertEqual(result["readback_native_allocations"], 1)
        self.assertEqual(result["readback_reuse_hits_per_second"], 6)
        self.assertEqual(result["logical_readback_idle_charge_bytes_max"], 131072)
        self.assertEqual(result["readback_idle_trimmed_charge_bytes"], 65536)
        self.assertNotIn("readback_reuse_hits_MiB_per_second", result)
        self.assertNotIn("readback_reuse_hits", summarize(data, (1, 100)))
        with self.assertRaises(ValueError):
            summarize(data.replace("readback_reuse_hits_total=9", "readback_reuse_hits_total=2"), (101, 299))

    def test_readback_footprint_cache_measures_actual_native_query_avoidance(self):
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 301)] + [
            window(100) + " readback_footprint_cache_enabled=true readback_footprint_cached_plans=2 logical_readback_footprint_cache_bytes=96 readback_footprint_hits_total=3 readback_footprint_queries_total=5",
            window(200) + " readback_footprint_cache_enabled=true readback_footprint_cached_plans=3 logical_readback_footprint_cache_bytes=144 readback_footprint_hits_total=13 readback_footprint_queries_total=6",
            window(300) + " readback_footprint_cache_enabled=true readback_footprint_cached_plans=0 logical_readback_footprint_cache_bytes=0 readback_footprint_hits_total=13 readback_footprint_queries_total=9",
        ])
        result = summarize(data, (101, 299))
        self.assertTrue(result["readback_footprint_cache_enabled"])
        self.assertEqual(result["readback_footprint_hits"], 10)
        self.assertEqual(result["readback_footprint_queries"], 1)
        self.assertEqual(result["readback_footprint_hits_per_second"], 10)
        self.assertEqual(result["readback_footprint_cached_plans_max"], 3)
        self.assertEqual(result["logical_readback_footprint_cache_bytes_max"], 144)
        self.assertNotIn("readback_footprint_hits_MiB_per_second", result)
        self.assertNotIn("readback_footprint_hits", summarize(data, (1, 100)))
        with self.assertRaises(ValueError):
            summarize(data.replace("readback_footprint_hits_total=13", "readback_footprint_hits_total=2"), (101, 299))

    def test_dense_readback_counts_only_completed_landings_and_omitted_reads(self):
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 301)] + [
            window(100) + " readback_dense_enabled=true readback_dense_landed_total=3 readback_dense_omitted_read_bytes_total=1048576",
            window(200) + " readback_dense_enabled=true readback_dense_landed_total=8 readback_dense_omitted_read_bytes_total=3145728",
            window(300) + " readback_dense_enabled=true readback_dense_landed_total=8 readback_dense_omitted_read_bytes_total=3145728",
        ])
        result = summarize(data, (101, 299))
        self.assertTrue(result["readback_dense_enabled"])
        self.assertEqual(result["readback_dense_landed"], 5)
        self.assertEqual(result["readback_dense_landed_per_second"], 5)
        self.assertEqual(result["readback_dense_omitted_read_bytes"], 2097152)
        self.assertEqual(result["readback_dense_omitted_read_bytes_MiB_per_second"], 2)
        self.assertNotIn("readback_dense_landed_MiB_per_second", result)
        self.assertNotIn("readback_dense_landed", summarize(data, (1, 100)))
        with self.assertRaises(ValueError):
            summarize(data.replace("readback_dense_landed_total=8", "readback_dense_landed_total=2"), (101, 299))

    def test_sparse_comparison_requires_actual_residency_not_a_switch(self):
        common = dict(virtual_policy=True, sparse_admission_ready=True, sparse_copy_ready=True)
        baseline = dict(common, sparse_requested=False, sparse_active=False,
                        sparse_live_textures_max=0, sparse_leased_bytes_max=0)
        enabled = dict(common, sparse_requested=True, sparse_active=True,
                       sparse_coverage_windows=1)
        validate_comparison(baseline, enabled, "sparse")
        for change in (dict(sparse_active=False), dict(sparse_coverage_windows=0),
                       dict(sparse_copy_ready=False), dict(sparse_admission_ready=False)):
            with self.assertRaises(ValueError):
                validate_comparison(baseline, dict(enabled, **change), "sparse")
        with self.assertRaises(ValueError):
            validate_comparison(dict(baseline, sparse_leased_bytes_max=65536), enabled, "sparse")

    def test_sparse_metrics_require_resident_owner_and_leases_in_same_window(self):
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 301)] +
                         [window(100) + " sparse_active=false sparse_live_textures=1 sparse_leased_bytes=0 sparse_heap_bytes=0 sparse_sampleable_pins_total=0",
                          window(200) + " sparse_active=false sparse_live_textures=0 sparse_leased_bytes=65536 sparse_heap_bytes=67108864 sparse_sampleable_pins_total=1",
                          window(300) + " sparse_active=false sparse_live_textures=2 sparse_leased_bytes=131072 sparse_heap_bytes=67108864 sparse_sampleable_pins_total=2"])
        result = summarize(data, (1, 300))
        self.assertEqual(result["sparse_coverage_windows"], 1)
        self.assertEqual(result["sparse_live_textures_max"], 2)
        self.assertEqual(result["sparse_heap_bytes_max"], 67108864)

    def test_memory_domains_are_independent_and_missing_samples_are_not_zero(self):
        mib = 1 << 20
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 301)] + [
            window(100) + f" process_memory_valid=true process_commit_bytes={900*mib} process_working_set_bytes={500*mib} logical_mirrorless_bytes={20*mib} logical_staging_bytes={60*mib} staging_pool_block_bytes={64*mib} mirrorless_prepared_bytes_total=0",
            window(200) + f" process_memory_valid=false process_commit_bytes=0 process_working_set_bytes=0 logical_mirrorless_bytes={40*mib} logical_staging_bytes={30*mib} staging_pool_block_bytes={64*mib} mirrorless_prepared_bytes_total={5*mib}",
            window(300) + f" process_memory_valid=true process_commit_bytes={700*mib} process_working_set_bytes={400*mib} logical_mirrorless_bytes={40*mib} logical_staging_bytes={30*mib} staging_pool_block_bytes={64*mib} mirrorless_prepared_bytes_total={9*mib}",
        ])
        result = summarize(data, (1, 300))
        self.assertEqual(result["process_memory_samples"], 2)
        self.assertEqual(result["process_commit_bytes_mean_MiB"], 800)
        self.assertEqual(result["process_working_set_bytes_mean_MiB"], 450)
        self.assertEqual(result["logical_mirrorless_bytes_max"], 40*mib)
        self.assertEqual(result["staging_pool_block_bytes_max"], 64*mib)
        self.assertEqual(result["mirrorless_prepared_bytes"], 9*mib)
        self.assertNotIn("total_memory_bytes", result)

    def test_private_cpu_commit_is_independent_of_staging_and_dxgi(self):
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 201)] + [
            window(100) + " private_card_cpu_commit_bytes=4096 logical_staging_bytes=8192",
            window(200) + " private_card_cpu_commit_bytes=12288 logical_staging_bytes=4096",
        ])
        result = summarize(data, (1, 200))
        self.assertEqual(result["private_card_cpu_commit_bytes_max"], 12288)
        self.assertEqual(result["private_card_cpu_commit_bytes_mean"], 8192)
        self.assertEqual(result["logical_staging_bytes_max"], 8192)

    def test_guest_ownership_spot_samples_are_valid_and_inside_the_interval(self):
        intervals = "\n".join(sample(i, 10_000_000) for i in range(1, 5))
        header = f"{GUEST_TARGET}: sample_valid=true present_sample="
        totals = (
            " owned_section_capacity=8000 owned_section_committed=4000 "
            "owned_private_capacity=6000 owned_private_committed=2000 "
            "default_heap_logical_bytes=512 tracked_subtotal="
        )
        data = "\n".join([intervals, header + "0" + totals + "999",
                          header + "1" + totals + "999",
                          f"{GUEST_TARGET}: sample_valid=false present_sample=2",
                          header + "3" + totals + "6512"])
        result = summarize(data, (2, 4))
        self.assertEqual(result["complete_metric_windows"], 0)
        self.assertEqual(result["guest_ownership_samples"], 1)
        self.assertEqual(result["guest_owned_section_committed_mean"], 4000)
        self.assertEqual(result["guest_tracked_subtotal_max"], 6512)
        self.assertNotIn("process_memory_samples", result)
        self.assertNotIn("guest_ownership_samples", summarize(data, (2, 2)))
        with self.assertRaises(ValueError):
            summarize(data + "\n" + header + "4" + totals + "999", (2, 4))
        with self.assertRaises(ValueError):
            summarize(data + "\n" + header + "4", (2, 4))

    def test_issued_guest_pages_are_not_added_to_retained_backing(self):
        intervals = "\n".join(sample(i, 10_000_000) for i in range(1, 5))
        header = f"{GUEST_TARGET}: sample_valid=true present_sample="
        totals = (" owned_section_capacity=262144 owned_section_committed=131072 "
                  "owned_private_capacity=0 owned_private_committed=0 "
                  "default_heap_logical_bytes=0 tracked_subtotal=131072")
        data = "\n".join([intervals, header + "1" + totals,
                          header + "2" + totals + " issued_physical_pages=4",
                          header + "3" + totals + " issued_physical_pages=0"])
        result = summarize(data, (1, 4))
        self.assertEqual(result["guest_ownership_samples"], 3)
        self.assertEqual(result["guest_issued_physical_page_samples"], 2)
        self.assertEqual(result["guest_issued_physical_pages_max"], 4)
        self.assertEqual(result["guest_issued_physical_pages_mean"], 2)
        self.assertEqual(result["guest_tracked_subtotal_max"], 131072)
        with self.assertRaises(ValueError):
            summarize(data + "\n" + header + "4" + totals + " issued_physical_pages=5", (1, 4))

    def test_native_heap_requests_are_separate_and_coverage_is_explicit(self):
        intervals = "\n".join(sample(i, 10_000_000) for i in range(1, 5))
        target = "victory_hle::native_heap_accounting"
        header = f"{target}: sample_valid=true present_sample="
        data = "\n".join([intervals,
                          header + "1 native_heap_logical_bytes=64 native_heap_blocks=1 native_heap_created=1 native_heap_unknown_successes=0",
                          f"{target}: sample_valid=false present_sample=2",
                          header + "3 native_heap_logical_bytes=96 native_heap_blocks=2 native_heap_created=1 native_heap_unknown_successes=1"])
        result = summarize(data, (1, 4))
        self.assertEqual(result["native_heap_samples"], 2)
        self.assertEqual(result["native_heap_logical_bytes_mean"], 80)
        self.assertEqual(result["native_heap_unknown_successes_max"], 1)
        self.assertNotIn("guest_tracked_subtotal_max", result)
        self.assertNotIn("native_heap_samples", summarize(data, (2, 2)))
        with self.assertRaises(ValueError):
            summarize(data + "\n" + header + "4", (1, 4))
        with self.assertRaises(ValueError):
            summarize(data + "\n" + header + "4 native_heap_logical_bytes=64 native_heap_blocks=0 native_heap_created=1 native_heap_unknown_successes=1", (1, 4))

    def test_crt_heap_requests_never_sum_with_native_heap(self):
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 5)] + [
            "victory_hle::native_heap_accounting: sample_valid=true present_sample=2 native_heap_logical_bytes=96 native_heap_blocks=1 native_heap_created=1 native_heap_unknown_successes=0",
            "victory_hle::crt_heap_accounting: sample_valid=true present_sample=2 crt_heap_logical_bytes=64 crt_heap_blocks=1 crt_heap_unknown_successes=0",
            "victory_hle::crt_heap_accounting: sample_valid=false present_sample=3",
        ])
        result = summarize(data, (1, 4))
        self.assertEqual(result["native_heap_logical_bytes_max"], 96)
        self.assertEqual(result["crt_heap_logical_bytes_max"], 64)
        self.assertEqual(result["crt_heap_samples"], 1)
        self.assertNotIn("guest_tracked_subtotal_max", result)
        self.assertNotIn("crt_heap_samples", summarize(data, (3, 4)))
        with self.assertRaises(ValueError):
            summarize(data + "\nvictory_hle::crt_heap_accounting: sample_valid=true present_sample=4 crt_heap_logical_bytes=64 crt_heap_blocks=0 crt_heap_unknown_successes=0", (1, 4))

    def test_native_heap_commitment_is_separate_and_missing_walk_is_not_zero(self):
        intervals = "\n".join(sample(i, 10_000_000) for i in range(1, 5))
        target = "victory_hle::native_heap_commitment"
        data = "\n".join([intervals,
            f"{target}: sample_valid=true present_sample=1 observed_heaps=3 standalone_heaps=2 measured_heaps=1 committed_bytes=65536 extents=1",
            f"{target}: sample_valid=true present_sample=2 observed_heaps=3 standalone_heaps=2 measured_heaps=0 committed_bytes=0 extents=0",
            f"{target}: sample_valid=false present_sample=3",
            f"{target}: sample_valid=true present_sample=4 observed_heaps=3 standalone_heaps=2 measured_heaps=2 committed_bytes=131072 extents=3",
        ])
        result = summarize(data, (1, 4))
        self.assertEqual(result["native_heap_commitment_samples"], 3)
        self.assertEqual(result["native_heap_commitment_measured_samples"], 2)
        self.assertEqual(result["native_heap_commitment_committed_bytes_mean"], 98304)
        self.assertNotIn("native_heap_commitment_committed_bytes_mean", summarize(data, (2, 2)))
        self.assertNotIn("guest_tracked_subtotal_max", result)
        with self.assertRaises(ValueError):
            summarize(data.replace("measured_heaps=2 committed_bytes=131072", "measured_heaps=3 committed_bytes=131072"), (1, 4))

    def test_misc_heap_domains_and_backing_commitment_remain_independent(self):
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 5)] + [
            f"{GUEST_TARGET}: sample_valid=true present_sample=2 owned_section_capacity=8000 owned_section_committed=4000 owned_private_capacity=6000 owned_private_committed=2000 default_heap_logical_bytes=512 tracked_subtotal=6512 owned_backing_committed_bytes=6000",
            "victory_hle::local_heap_accounting: sample_valid=true present_sample=2 logical_bytes=64 blocks=1 unknown_successes=0",
            "victory_hle::global_heap_accounting: sample_valid=true present_sample=2 logical_bytes=32 blocks=1 unknown_successes=0",
            "victory_hle::task_heap_accounting: sample_valid=true present_sample=2 logical_bytes=96 blocks=1 unknown_successes=1",
            "victory_hle::task_heap_accounting: sample_valid=false present_sample=3",
        ])
        result = summarize(data, (1, 4))
        self.assertEqual(result["guest_owned_backing_committed_bytes_max"], 6000)
        self.assertEqual(result["guest_tracked_subtotal_max"], 6512)
        self.assertEqual(result["local_heap_logical_bytes_max"], 64)
        self.assertEqual(result["global_heap_logical_bytes_max"], 32)
        self.assertEqual(result["task_heap_logical_bytes_max"], 96)
        self.assertEqual(result["task_heap_unknown_successes_max"], 1)
        self.assertNotIn("task_heap_samples", summarize(data, (3, 4)))
        with self.assertRaises(ValueError):
            summarize(data.replace("owned_backing_committed_bytes=6000", "owned_backing_committed_bytes=6512"), (1, 4))
        with self.assertRaises(ValueError):
            summarize(data.replace("logical_bytes=96 blocks=1", "logical_bytes=96 blocks=0"), (1, 4))

    def test_private_reclaim_does_not_confuse_reservation_and_commit(self):
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 201)] + [
            window(100) + " private_card_cpu_reserved_bytes=65536 private_card_cpu_commit_bytes=16384 private_card_cpu_metadata_bytes=128 private_card_cpu_reclaimed_bytes_total=4096 private_card_cpu_restored_bytes_total=0",
            window(200) + " private_card_cpu_reserved_bytes=65536 private_card_cpu_commit_bytes=12288 private_card_cpu_metadata_bytes=128 private_card_cpu_reclaimed_bytes_total=12288 private_card_cpu_restored_bytes_total=4096",
        ])
        result = summarize(data, (1, 200))
        self.assertEqual(result["private_card_cpu_reserved_bytes_max"], 65536)
        self.assertEqual(result["private_card_cpu_commit_bytes_mean"], 14336)
        self.assertEqual(result["private_card_cpu_metadata_bytes_max"], 128)
        self.assertEqual(result["private_card_cpu_reclaimed_bytes"], 8192)
        self.assertEqual(result["private_card_cpu_restored_bytes"], 4096)

    def test_send_cache_capacity_remains_a_subset_of_live_send_storage(self):
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 201)] + [
            window(100) + " logical_send_live_bytes=65536 logical_send_spare_bytes=32768 send_spare_limit_bytes=65536",
            window(200) + " logical_send_live_bytes=32768 logical_send_spare_bytes=0 send_spare_limit_bytes=0",
        ])
        result = summarize(data, (1, 200))
        self.assertEqual(result["logical_send_live_bytes_mean"], 49152)
        self.assertEqual(result["logical_send_spare_bytes_mean"], 16384)
        self.assertEqual(result["send_spare_limit_bytes_max"], 65536)

    def test_compressed_cpu_backing_is_reported_separately_from_os_commit(self):
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 201)] + [
            window(100) + " private_card_cpu_commit_bytes=4096 private_card_cpu_compressed_bytes=128 private_card_cpu_metadata_bytes=256",
            window(200) + " private_card_cpu_commit_bytes=8192 private_card_cpu_compressed_bytes=0 private_card_cpu_metadata_bytes=128",
        ])
        result = summarize(data, (1, 200))
        self.assertEqual(result["private_card_cpu_commit_bytes_mean"], 6144)
        self.assertEqual(result["private_card_cpu_compressed_bytes_max"], 128)
        self.assertEqual(result["private_card_cpu_metadata_bytes_max"], 256)

    def test_tile_pool_partitions_only_coherent_valid_snapshots(self):
        data = "\n".join([sample(i, 10_000_000) for i in range(1, 301)] + [
            window(100) + " tile_pool_valid=true tile_pool_capacity_bytes=65536 tile_pool_live_bytes=32768 tile_pool_pending_bytes=16384 tile_pool_free_bytes=16384",
            window(200) + " tile_pool_valid=false tile_pool_capacity_bytes=0 tile_pool_live_bytes=0 tile_pool_pending_bytes=0 tile_pool_free_bytes=0",
            window(300) + " tile_pool_valid=true tile_pool_capacity_bytes=65536 tile_pool_live_bytes=32768 tile_pool_pending_bytes=0 tile_pool_free_bytes=32768",
        ])
        result = summarize(data, (1, 300))
        self.assertEqual(result["tile_pool_samples"], 2)
        self.assertEqual(result["tile_pool_capacity_bytes_mean"], 65536)
        self.assertEqual(result["tile_pool_pending_bytes_mean"], 8192)
        self.assertEqual(result["tile_pool_free_bytes_mean"], 24576)
        with self.assertRaises(ValueError):
            summarize(data.replace("tile_pool_free_bytes=32768", "tile_pool_free_bytes=1"), (1, 300))


if __name__ == "__main__":
    unittest.main()
