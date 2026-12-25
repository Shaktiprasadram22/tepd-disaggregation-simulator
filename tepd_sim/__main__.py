"""CLI: compare monolithic vs PD vs TEPD serving on a synthetic workload.

Thin wrapper over the same engine the FastAPI backend uses; for the
interactive dashboard see the README (docker compose up).
"""

from __future__ import annotations

import argparse
import json

from .engine import SimConfig, WorkloadConfig, make_workload, simulate, ARCHITECTURES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tepd_sim",
        description="Simulate tokenize/encode/prefill/decode disaggregation "
                    "for multimodal LLM serving.")
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--image-share", type=float, default=0.45,
                        help="fraction of requests carrying images (0-1)")
    parser.add_argument("--cache-hit-share", type=float, default=0.35,
                        help="fraction of follow-up requests with a cached "
                             "prefix (0-1)")
    parser.add_argument("--arrival-gap-ms", type=float, default=12.0,
                        help="mean gap between request arrivals")
    parser.add_argument("--arrival-pattern",
                        choices=["steady", "poisson", "burst"],
                        default="poisson")
    parser.add_argument("--routing-policy",
                        choices=["cache_aware", "round_robin"],
                        default="cache_aware",
                        help="TEPD prefill routing policy")
    parser.add_argument("--autoscaling", action="store_true",
                        help="autoscale TEPD tokenizer/encoder pools")
    parser.add_argument("--no-chunked-prefill", action="store_true")
    parser.add_argument("--json", action="store_true",
                        help="print machine-readable JSON instead of a table")
    args = parser.parse_args(argv)

    workload_config = WorkloadConfig(
        requests=args.requests, seed=args.seed,
        image_share=args.image_share, cache_hit_share=args.cache_hit_share,
        arrival_gap_ms=args.arrival_gap_ms,
        arrival_pattern=args.arrival_pattern)
    workload = make_workload(workload_config)
    rows = [simulate(SimConfig(
        architecture=arch, workload=workload_config,
        routing_policy=args.routing_policy,
        chunked_prefill=not args.no_chunked_prefill,
        autoscaling=args.autoscaling), workload).summary()
        for arch in ARCHITECTURES]

    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    print(f"Workload: {args.requests} requests, "
          f"{args.image_share:.0%} with images, "
          f"{args.cache_hit_share:.0%} cache-hit follow-ups, seed {args.seed}\n")
    header = (f"{'architecture':<12} {'TTFT p50':>10} {'TTFT p95':>10} "
              f"{'total p95':>10} {'prompt tok/s':>13} {'cost':>6} "
              f"{'skipped encodes':>16}")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row['architecture']:<12} {row['ttft_p50_ms']:>8.1f}ms "
              f"{row['ttft_p95_ms']:>8.1f}ms {row['total_p95_ms']:>8.1f}ms "
              f"{row['prompt_tokens_per_sec']:>13,} {row['cost_units']:>6} "
              f"{row['skipped_encodes']:>16}")
    print("\nStage utilisation / max queue depth:")
    for row in rows:
        stages = ", ".join(
            f"{name}={s['utilisation']:.0%}/q{s['max_queue_depth']}"
            for name, s in row["stages"].items())
        print(f"  {row['architecture']:<12} {stages}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
