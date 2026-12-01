"""Independently authored synthetic logs; no rendering or game execution."""
import unittest
from virtual_texture_benchmark import summarize, parse, TARGET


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


if __name__ == "__main__":
    unittest.main()
