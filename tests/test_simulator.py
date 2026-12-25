import unittest

from tepd_sim import Request, compare, make_workload, simulate
from tepd_sim.simulator import encode_ms, prefill_ms


class WorkloadTests(unittest.TestCase):
    def test_workload_is_deterministic(self):
        self.assertEqual(make_workload(50, seed=3), make_workload(50, seed=3))

    def test_cached_images_are_counted(self):
        req = Request(arrival_ms=0, prompt_tokens=100, images=3,
                      image_tokens=256, cached_images=3)
        self.assertEqual(req.images_to_encode, 0)
        self.assertEqual(encode_ms(req, skip_cached=True), 0.0)
        self.assertGreater(encode_ms(req, skip_cached=False), 0.0)

    def test_cache_credit_reduces_prefill(self):
        req = Request(arrival_ms=0, prompt_tokens=4096,
                      cached_prefix_tokens=3800)
        self.assertLess(prefill_ms(req, credit_cache=True),
                        prefill_ms(req, credit_cache=False))


class ArchitectureTests(unittest.TestCase):
    def test_unknown_architecture_rejected(self):
        with self.assertRaises(ValueError):
            simulate([], "everything-on-one-laptop")

    def test_tepd_skips_cached_encodes(self):
        workload = make_workload(200, seed=11, image_share=0.8,
                                 cache_hit_share=0.6)
        result = simulate(workload, "tepd")
        self.assertGreater(result.skipped_encodes, 0)
        self.assertEqual(simulate(workload, "pd").skipped_encodes, 0)

    def test_tepd_wins_ttft_on_image_heavy_workload(self):
        workload = make_workload(300, seed=7, image_share=0.6,
                                 cache_hit_share=0.4)
        rows = {row["architecture"]: row for row in compare(workload)}
        self.assertLess(rows["tepd"]["ttft_p95_ms"],
                        rows["monolithic"]["ttft_p95_ms"])
        self.assertLess(rows["tepd"]["ttft_p95_ms"], rows["pd"]["ttft_p95_ms"])

    def test_summary_shape(self):
        row = simulate(make_workload(20), "tepd").summary()
        for key in ("architecture", "ttft_p50_ms", "ttft_p95_ms",
                    "prompt_tokens_per_sec", "cost_units", "pool_sizes"):
            self.assertIn(key, row)


if __name__ == "__main__":
    unittest.main()
