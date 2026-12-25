"""Engine invariants and mechanism tests (stdlib unittest, no deps)."""

import unittest

from tepd_sim.engine import (
    SimConfig,
    WorkloadConfig,
    compare,
    make_workload,
    simulate,
    sweep,
)


def run(arch="tepd", **kwargs):
    workload_kwargs = kwargs.pop("workload", {})
    config = SimConfig(architecture=arch,
                       workload=WorkloadConfig(**workload_kwargs), **kwargs)
    return simulate(config).summary()


class WorkloadTests(unittest.TestCase):
    def test_deterministic_for_a_seed(self):
        a = make_workload(WorkloadConfig(requests=50, seed=3))
        b = make_workload(WorkloadConfig(requests=50, seed=3))
        self.assertEqual(
            [(r.arrival_ms, r.prompt_tokens, r.conversation_id) for r in a],
            [(r.arrival_ms, r.prompt_tokens, r.conversation_id) for r in b])

    def test_arrival_patterns_keep_mean_rate(self):
        for pattern in ("steady", "poisson", "burst"):
            workload = make_workload(WorkloadConfig(
                requests=2000, arrival_gap_ms=10, arrival_pattern=pattern))
            mean_gap = workload[-1].arrival_ms / len(workload)
            self.assertAlmostEqual(mean_gap, 10, delta=2.5, msg=pattern)

    def test_prefix_pages_are_chained_and_stable(self):
        workload = make_workload(WorkloadConfig(
            requests=100, cache_hit_share=0.9))
        followups = [r for r in workload if r.cached_prefix_tokens]
        self.assertTrue(followups)
        for req in followups:
            self.assertEqual(req.prefix_pages(), req.prefix_pages())
            self.assertGreater(len(req.prefix_pages()), 0)


class ArchitectureTests(unittest.TestCase):
    def test_unknown_architecture_rejected(self):
        with self.assertRaises(ValueError):
            simulate(SimConfig(architecture="everything-on-one-laptop"))

    def test_tepd_wins_ttft_on_default_workload(self):
        rows = {r["architecture"]: r for r in compare(WorkloadConfig())}
        self.assertLess(rows["tepd"]["ttft_p95_ms"], rows["pd"]["ttft_p95_ms"])
        self.assertLess(rows["pd"]["ttft_p95_ms"],
                        rows["monolithic"]["ttft_p95_ms"])

    def test_all_requests_complete_with_sane_latencies(self):
        for arch in ("monolithic", "pd", "tepd"):
            row = run(arch)
            self.assertEqual(row["requests"], 300)
            self.assertGreater(row["ttft_p50_ms"], 0)
            self.assertGreaterEqual(row["total_p95_ms"], row["ttft_p95_ms"])
            self.assertEqual(len(row["time_series"]), 60)

    def test_encoder_only_exists_in_tepd(self):
        self.assertIn("encoder", run("tepd")["stages"])
        self.assertNotIn("encoder", run("pd")["stages"])
        self.assertNotIn("encoder", run("monolithic")["stages"])


class CacheTests(unittest.TestCase):
    def test_tepd_skips_cached_encodes_others_do_not(self):
        workload = {"image_share": 0.8, "cache_hit_share": 0.6}
        self.assertGreater(run("tepd", workload=workload)["skipped_encodes"], 0)
        self.assertEqual(run("pd", workload=workload)["skipped_encodes"], 0)

    def test_cache_aware_routing_beats_round_robin(self):
        workload = {"cache_hit_share": 0.8, "image_share": 0.6}
        aware = run("tepd", workload=workload, routing_policy="cache_aware")
        robin = run("tepd", workload=workload, routing_policy="round_robin")
        self.assertGreater(aware["cache"]["l1_hit_tokens"],
                           robin["cache"]["l1_hit_tokens"])
        self.assertLess(aware["ttft_p95_ms"], robin["ttft_p95_ms"])

    def test_tiered_cache_only_in_tepd(self):
        workload = {"cache_hit_share": 0.8}
        self.assertGreater(run("tepd", workload=workload)["cache"]["hit_rate"],
                           run("pd", workload=workload)["cache"]["hit_rate"])

    def test_stale_cache_retry_path(self):
        row = run("tepd", workload={"image_share": 0.9, "cache_hit_share": 0.9},
                  stale_cache_prob=1.0)
        self.assertGreater(row["stale_retries"], 0)
        self.assertEqual(row["requests"], 300)  # retries still complete


class ServingOptionTests(unittest.TestCase):
    def test_chunked_prefill_completes_and_helps_p50(self):
        chunked = run("tepd", chunked_prefill=True)
        whole = run("tepd", chunked_prefill=False)
        self.assertEqual(chunked["requests"], whole["requests"])
        self.assertLessEqual(chunked["ttft_p50_ms"], whole["ttft_p50_ms"])

    def test_autoscaling_adds_workers_under_burst(self):
        row = run("tepd",
                  workload={"arrival_pattern": "burst", "arrival_gap_ms": 6},
                  autoscaling=True)
        self.assertTrue(row["scale_events"])
        self.assertGreater(row["stages"]["tokenizer"]["workers"], 8)

    def test_no_autoscaling_no_scale_events(self):
        row = run("tepd", workload={"arrival_pattern": "burst",
                                    "arrival_gap_ms": 6})
        self.assertEqual(row["scale_events"], [])

    def test_pool_overrides_apply(self):
        row = run("tepd", pool_overrides={"tokenizer": 2})
        self.assertEqual(row["stages"]["tokenizer"]["workers"], 2)

    def test_sweep_varies_one_parameter(self):
        points = sweep(WorkloadConfig(requests=100), "image_share",
                       [0.0, 0.5, 1.0])
        self.assertEqual([p["value"] for p in points], [0.0, 0.5, 1.0])
        for point in points:
            self.assertEqual(len(point["results"]), 3)
        with self.assertRaises(ValueError):
            sweep(WorkloadConfig(), "seed", [1])


if __name__ == "__main__":
    unittest.main()
