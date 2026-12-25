"""A small discrete-event style simulator for LLM serving architectures.

It compares three ways of organising the same inference pipeline:

* ``monolithic`` -- tokenize, vision-encode and prefill share a pod, and a
  single tokenizer worker serialises requests in front of the GPU.
* ``pd``         -- prefill/decode disaggregation: decode gets its own pool,
  but tokenization and vision encoding still sit on the prefill pod.
* ``tepd``       -- tokenize-encode-prefill-decode disaggregation: every
  stage is an independently scalable pool, images covered by a reusable
  KV-cache prefix skip re-encoding, and exact token counts let the router
  credit cached prefix tokens against prefill work.

This is a teaching model with made-up service-time constants. It shows
*where* queueing and redundant work appear; it is not a benchmark of any
real deployment.
"""

from __future__ import annotations

import heapq
import random
import statistics
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Request:
    """One multimodal chat request arriving at the serving stack."""

    arrival_ms: float
    prompt_tokens: int
    images: int = 0
    image_tokens: int = 0          # token positions reserved per image
    output_tokens: int = 64
    cached_prefix_tokens: int = 0  # prompt tokens already in the KV cache
    cached_images: int = 0         # images fully covered by that prefix

    @property
    def total_prompt_tokens(self) -> int:
        return self.prompt_tokens + self.images * self.image_tokens

    @property
    def uncached_tokens(self) -> int:
        return max(0, self.total_prompt_tokens - self.cached_prefix_tokens)

    @property
    def images_to_encode(self) -> int:
        return max(0, self.images - self.cached_images)


@dataclass(frozen=True)
class Pool:
    """A stage of the pipeline: ``workers`` parallel servers."""

    name: str
    workers: int
    cost_per_worker: float = 1.0   # relative cost units, for comparisons


@dataclass
class StageStats:
    busy_ms: float = 0.0
    jobs: int = 0


@dataclass
class Result:
    architecture: str
    ttft_ms: list[float] = field(default_factory=list)
    total_ms: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    makespan_ms: float = 0.0
    stage_busy_ms: dict[str, float] = field(default_factory=dict)
    pool_sizes: dict[str, int] = field(default_factory=dict)
    cost_units: float = 0.0
    skipped_encodes: int = 0

    @staticmethod
    def _pct(values: list[float], pct: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        index = min(len(ordered) - 1, int(round((pct / 100) * (len(ordered) - 1))))
        return ordered[index]

    def summary(self) -> dict:
        seconds = self.makespan_ms / 1000 if self.makespan_ms else 0.0
        return {
            "architecture": self.architecture,
            "requests": len(self.ttft_ms),
            "ttft_p50_ms": round(statistics.median(self.ttft_ms), 1) if self.ttft_ms else 0.0,
            "ttft_p95_ms": round(self._pct(self.ttft_ms, 95), 1),
            "total_p95_ms": round(self._pct(self.total_ms, 95), 1),
            "prompt_tokens_per_sec": round(self.prompt_tokens / seconds) if seconds else 0,
            "cost_units": self.cost_units,
            "skipped_encodes": self.skipped_encodes,
            "stage_busy_ms": {k: round(v) for k, v in sorted(self.stage_busy_ms.items())},
            "pool_sizes": self.pool_sizes,
        }


# --- service-time model (milliseconds) -------------------------------------
# Constants are illustrative, chosen so each stage can become the bottleneck
# under the workload it is sensitive to.

def tokenize_ms(req: Request) -> float:
    """CPU tokenization scales with prompt length; images add placeholders."""
    return 0.015 * req.total_prompt_tokens + 0.5 * req.images


def encode_ms(req: Request, *, skip_cached: bool) -> float:
    """Vision encoding scales with the number of images actually encoded."""
    images = req.images_to_encode if skip_cached else req.images
    return 18.0 * images


def prefill_ms(req: Request, *, credit_cache: bool) -> float:
    """Prefill is compute-bound; attention adds a quadratic term."""
    tokens = req.uncached_tokens if credit_cache else req.total_prompt_tokens
    return 0.012 * tokens + 1.2e-6 * tokens * tokens


def decode_ms(req: Request) -> float:
    """Decode is memory-bound: roughly constant time per output token."""
    return 4.0 * req.output_tokens


class _PoolRunner:
    """Tracks when each worker in a pool next becomes free."""

    def __init__(self, pool: Pool) -> None:
        self.pool = pool
        self.free_at: list[float] = [0.0] * pool.workers
        heapq.heapify(self.free_at)
        self.stats = StageStats()

    def run(self, ready_ms: float, service_ms: float) -> float:
        """Queue a job; return its completion time."""
        if service_ms <= 0:
            return ready_ms
        earliest = heapq.heappop(self.free_at)
        start = max(ready_ms, earliest)
        finish = start + service_ms
        heapq.heappush(self.free_at, finish)
        self.stats.busy_ms += service_ms
        self.stats.jobs += 1
        return finish


ARCHITECTURES: dict[str, dict[str, Pool]] = {
    # One pod does everything; a single tokenizer worker feeds the GPU, and
    # the vision encoder shares the prefill GPU, so encode and prefill
    # serialise on the same pool.
    "monolithic": {
        "tokenizer": Pool("tokenizer", workers=1, cost_per_worker=0.1),
        "prefill": Pool("prefill", workers=2, cost_per_worker=1.0),
        "decode": Pool("decode", workers=8, cost_per_worker=1.0),
    },
    # Prefill and decode scale independently, but tokenization/encoding
    # still queue in front of (and on) the prefill pods.
    "pd": {
        "tokenizer": Pool("tokenizer", workers=2, cost_per_worker=0.1),
        "prefill": Pool("prefill", workers=2, cost_per_worker=1.0),
        "decode": Pool("decode", workers=8, cost_per_worker=1.0),
    },
    # Every stage scales on its own: cheap CPU tokenizers, a small encoder
    # pool, and prefill GPUs that only do prefill.
    "tepd": {
        "tokenizer": Pool("tokenizer", workers=8, cost_per_worker=0.1),
        "encoder": Pool("encoder", workers=2, cost_per_worker=0.6),
        "prefill": Pool("prefill", workers=2, cost_per_worker=1.0),
        "decode": Pool("decode", workers=8, cost_per_worker=1.0),
    },
}


def simulate(requests: list[Request], architecture: str) -> Result:
    """Run ``requests`` through one architecture and collect metrics."""
    if architecture not in ARCHITECTURES:
        raise ValueError(f"unknown architecture: {architecture!r} "
                         f"(choose from {sorted(ARCHITECTURES)})")
    pools = {name: _PoolRunner(pool)
             for name, pool in ARCHITECTURES[architecture].items()}
    result = Result(
        architecture=architecture,
        pool_sizes={name: pool.workers
                    for name, pool in ARCHITECTURES[architecture].items()},
        cost_units=round(sum(p.workers * p.cost_per_worker
                             for p in ARCHITECTURES[architecture].values()), 2),
    )

    for req in sorted(requests, key=lambda r: r.arrival_ms):
        t = pools["tokenizer"].run(req.arrival_ms, tokenize_ms(req))

        if architecture == "tepd":
            # Encoder is its own pool; cached images are not re-encoded.
            result.skipped_encodes += req.cached_images
            t = pools["encoder"].run(t, encode_ms(req, skip_cached=True))
            # Exact tokens + KV lookup => cached prefix credited to prefill.
            t = pools["prefill"].run(t, prefill_ms(req, credit_cache=True))
        else:
            # Encoding happens on the prefill GPU and every image is
            # re-encoded; without exact routing the cache credit is missed.
            t = pools["prefill"].run(
                t, encode_ms(req, skip_cached=False)
                + prefill_ms(req, credit_cache=False))

        ttft = t - req.arrival_ms
        finish = pools["decode"].run(t, decode_ms(req))
        result.ttft_ms.append(ttft)
        result.total_ms.append(finish - req.arrival_ms)
        result.prompt_tokens += req.total_prompt_tokens
        result.makespan_ms = max(result.makespan_ms, finish)

    result.stage_busy_ms = {name: runner.stats.busy_ms
                            for name, runner in pools.items()}
    return result


def make_workload(requests: int = 300, *, seed: int = 7,
                  image_share: float = 0.45,
                  cache_hit_share: float = 0.35,
                  arrival_gap_ms: float = 12.0) -> list[Request]:
    """Generate a deterministic mixed text/image workload.

    ``cache_hit_share`` of requests are follow-ups in an existing
    conversation: most of their prompt (including their images) is already
    in the KV cache.
    """
    rng = random.Random(seed)
    workload: list[Request] = []
    clock = 0.0
    for _ in range(requests):
        clock += rng.expovariate(1.0 / arrival_gap_ms)
        prompt_tokens = rng.choice([256, 512, 1024, 2048, 4096, 8192])
        images = rng.randint(1, 4) if rng.random() < image_share else 0
        image_tokens = rng.choice([256, 496, 1024]) if images else 0
        cached_prefix = 0
        cached_images = 0
        if rng.random() < cache_hit_share:
            total = prompt_tokens + images * image_tokens
            cached_prefix = int(total * rng.uniform(0.6, 0.95))
            cached_images = images  # follow-up re-sends the same images
        workload.append(Request(
            arrival_ms=clock,
            prompt_tokens=prompt_tokens,
            images=images,
            image_tokens=image_tokens,
            output_tokens=rng.choice([32, 64, 128, 256]),
            cached_prefix_tokens=cached_prefix,
            cached_images=cached_images,
        ))
    return workload


def compare(requests: list[Request]) -> list[dict]:
    """Summaries for all three architectures on the same workload."""
    return [simulate(requests, arch).summary()
            for arch in ("monolithic", "pd", "tepd")]
