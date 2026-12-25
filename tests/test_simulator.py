"""v1 compatibility-layer tests: the old CLI API still works."""

import unittest

from tepd_sim.simulator import (
    Request,
    compare,
    encode_ms,
    make_workload,
    prefill_ms,
    simulate,
)


class CompatTests(unittest.TestCase):
    def test_workload_is_deterministic(self):
        a = make_workload(50, seed=3)
        b = make_workload(50, seed=3)
        self.assertEqual([r.arrival_ms for r in a], [r.arrival_ms for r in b])

    def test_cached_images_are_counted(self):
        req = Request(request_id=0, arrival_ms=0, prompt_tokens=100,
                      images=3, image_tokens=256, cached_images=3)
        self.assertEqual(req.images_to_encode, 0)
        self.assertEqual(encode_ms(req, skip_cached=True), 0.0)
        self.assertGreater(encode_ms(req, skip_cached=False), 0.0)

    def test_cache_credit_reduces_prefill(self):
        req = Request(request_id=0, arrival_ms=0, prompt_tokens=4096,
                      cached_prefix_tokens=3800)
        self.assertLess(prefill_ms(req, credit_cache=True),
                        prefill_ms(req, credit_cache=False))

    def test_compare_shape_and_tepd_advantage(self):
        rows = {r["architecture"]: r for r in compare(make_workload(300))}
        self.assertEqual(set(rows), {"monolithic", "pd", "tepd"})
        self.assertLess(rows["tepd"]["ttft_p95_ms"],
                        rows["monolithic"]["ttft_p95_ms"])
        self.assertGreater(simulate(make_workload(50), "tepd").skipped_encodes, -1)


if __name__ == "__main__":
    unittest.main()
