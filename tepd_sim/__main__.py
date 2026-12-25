"""CLI: compare monolithic vs PD vs TEPD serving on a synthetic workload."""

from __future__ import annotations

import argparse
import json

from .simulator import compare, make_workload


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
    parser.add_argument("--json", action="store_true",
                        help="print machine-readable JSON instead of a table")
    args = parser.parse_args(argv)

    workload = make_workload(
        args.requests, seed=args.seed, image_share=args.image_share,
        cache_hit_share=args.cache_hit_share,
        arrival_gap_ms=args.arrival_gap_ms)
    rows = compare(workload)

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
    print("\nStage busy time (ms) shows where the work queues:")
    for row in rows:
        stages = ", ".join(f"{k}={v:,}" for k, v in row["stage_busy_ms"].items())
        print(f"  {row['architecture']:<12} {stages}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
