"""Discrete-event simulation engine for multimodal LLM serving architectures.

Compares three ways of organising the tokenize -> encode -> prefill -> decode
pipeline, following Cloudflare's TEPD disaggregation article
(https://blog.cloudflare.com/tepd-disaggregation):

* ``monolithic`` -- one tokenizer worker feeds pods where vision encoding
  serialises with prefill on the same GPU; the router knows nothing about
  the KV cache, so a follow-up request only reuses its prefix if it happens
  to land on the pod holding it.
* ``pd``         -- prefill/decode disaggregation: decode scales separately,
  but tokenization and encoding still queue in front of / on prefill pods.
* ``tepd``       -- every stage is an independently scalable pool. Exact
  token counts enable KV-cache-aware routing over a tiered page cache
  (L1 GPU / L2 host DRAM / L3 distributed), and images covered by a cached
  prefix skip re-encoding (with an occasional stale-cache retry).

Modelled mechanisms: FIFO stage pools with queueing, fixed-size KV-cache
pages with chained prefix hashing, tiered cache-hit costs, cache-aware vs
round-robin routing, chunked prefill, continuous-batching decode slots,
tokenizer/encoder autoscaling, and steady/Poisson/burst arrivals.

Service-time constants are illustrative. This shows *where* queueing and
redundant work appear; it is not a benchmark of any real deployment.
"""

from __future__ import annotations

import hashlib
import heapq
import random
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

Architecture = Literal["monolithic", "pd", "tepd"]
ArrivalPattern = Literal["steady", "poisson", "burst"]
RoutingPolicy = Literal["cache_aware", "round_robin"]

ARCHITECTURES: tuple[str, ...] = ("monolithic", "pd", "tepd")
STAGES: tuple[str, ...] = ("tokenizer", "encoder", "prefill", "decode")

# --- service-time model (milliseconds) -------------------------------------
TOKENIZE_MS_PER_TOKEN = 0.015
TOKENIZE_MS_PER_IMAGE = 0.5
ENCODE_MS_PER_IMAGE = 18.0
PREFILL_MS_PER_TOKEN = 0.012
PREFILL_ATTENTION_COEF = 1.2e-6      # quadratic attention term
DECODE_MS_PER_TOKEN = 2.5
DECODE_BATCH_SLOWDOWN = 1.5          # per-sequence slowdown when batching
PAGE_SIZE_TOKENS = 16
# Cost of loading one cached token, by tier, vs recomputing it in prefill.
CACHE_LOAD_MS_PER_TOKEN = {"l1": 0.0005, "l2": 0.004, "l3": 0.010}
POOL_COST = {"tokenizer": 0.1, "encoder": 0.6, "prefill": 1.0, "decode": 1.0}
DEFAULT_POOLS: dict[str, dict[str, int]] = {
    "monolithic": {"tokenizer": 1, "prefill": 4, "decode": 3},
    "pd": {"tokenizer": 2, "prefill": 4, "decode": 3},
    "tepd": {"tokenizer": 8, "encoder": 2, "prefill": 4, "decode": 3},
}
DECODE_BATCH_SIZE = 16               # concurrent sequences per decode worker
AUTOSCALE_INTERVAL_MS = 200.0
AUTOSCALE_QUEUE_THRESHOLD = 4
AUTOSCALE_MAX_MULTIPLIER = 4


@dataclass(frozen=True)
class WorkloadConfig:
    """Shape of the synthetic traffic sent to every architecture."""

    requests: int = 300
    seed: int = 7
    image_share: float = 0.45
    cache_hit_share: float = 0.35
    arrival_gap_ms: float = 12.0
    arrival_pattern: ArrivalPattern = "poisson"


@dataclass(frozen=True)
class SimConfig:
    """One architecture run: workload plus serving-stack options."""

    architecture: str = "tepd"
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    routing_policy: RoutingPolicy = "cache_aware"
    chunked_prefill: bool = True
    chunk_size_tokens: int = 512
    continuous_batching: bool = True
    autoscaling: bool = False
    stale_cache_prob: float = 0.02
    pool_overrides: dict[str, int | None] = field(default_factory=dict)


@dataclass
class Request:
    """One multimodal chat request.

    ``conversation_id`` identifies the cached prefix: follow-up requests in
    the same conversation re-send earlier prompt tokens (and images), which
    is what the KV cache can reuse.
    """

    request_id: int
    arrival_ms: float
    prompt_tokens: int
    images: int = 0
    image_tokens: int = 0
    output_tokens: int = 64
    cached_prefix_tokens: int = 0
    cached_images: int = 0
    conversation_id: int = -1

    @property
    def total_prompt_tokens(self) -> int:
        return self.prompt_tokens + self.images * self.image_tokens

    @property
    def uncached_tokens(self) -> int:
        return max(0, self.total_prompt_tokens - self.cached_prefix_tokens)

    @property
    def images_to_encode(self) -> int:
        return max(0, self.images - self.cached_images)

    def prefix_pages(self) -> list[int]:
        """Chained hashes of the cached prefix's fixed-size KV pages.

        Each page hash mixes in the previous page's hash, mirroring how
        real engines (e.g. vLLM) make a page's identity depend on the whole
        prefix before it: a hit is only valid for an exact prefix match.
        """
        pages = []
        parent = self.conversation_id
        remaining = self.cached_prefix_tokens
        index = 0
        while remaining > 0:
            digest = hashlib.sha256(
                f"{self.conversation_id}:{index}:{parent}".encode()).digest()
            parent = int.from_bytes(digest[:8], "big")
            pages.append(parent)
            remaining -= PAGE_SIZE_TOKENS
            index += 1
        return pages


def make_workload(config: WorkloadConfig) -> list[Request]:
    """Generate a deterministic workload from ``config``.

    Cache-hit requests are follow-ups: they reuse a conversation id, most
    of their prompt is already cached, and their images are re-sent.
    """
    rng = random.Random(config.seed)
    workload: list[Request] = []
    clock = 0.0
    next_conversation = 0
    known_conversations: list[int] = []

    for request_id in range(config.requests):
        if config.arrival_pattern == "steady":
            clock += config.arrival_gap_ms
        elif config.arrival_pattern == "burst":
            # Quiet periods punctuated by bursts: 1 in 10 gaps is long,
            # the rest are near-instant, keeping the same mean rate.
            clock += (config.arrival_gap_ms * 9.1 if rng.random() < 0.1
                      else config.arrival_gap_ms * 0.1)
        else:  # poisson
            clock += rng.expovariate(1.0 / config.arrival_gap_ms)

        prompt_tokens = rng.choice([256, 512, 1024, 2048, 4096, 8192])
        images = rng.randint(1, 4) if rng.random() < config.image_share else 0
        image_tokens = rng.choice([256, 496, 1024]) if images else 0
        cached_prefix = 0
        cached_images = 0
        if known_conversations and rng.random() < config.cache_hit_share:
            conversation_id = rng.choice(known_conversations)
            total = prompt_tokens + images * image_tokens
            cached_prefix = int(total * rng.uniform(0.6, 0.95))
            cached_images = images
        else:
            conversation_id = next_conversation
            next_conversation += 1
            known_conversations.append(conversation_id)

        workload.append(Request(
            request_id=request_id,
            arrival_ms=clock,
            prompt_tokens=prompt_tokens,
            images=images,
            image_tokens=image_tokens,
            output_tokens=rng.choice([32, 64, 128, 256]),
            cached_prefix_tokens=cached_prefix,
            cached_images=cached_images,
            conversation_id=conversation_id,
        ))
    return workload


# --- service times ----------------------------------------------------------

def tokenize_ms(req: Request) -> float:
    return (TOKENIZE_MS_PER_TOKEN * req.total_prompt_tokens
            + TOKENIZE_MS_PER_IMAGE * req.images)


def encode_ms(images: int) -> float:
    return ENCODE_MS_PER_IMAGE * images


def prefill_chunk_ms(chunk_tokens: int, context_tokens: int) -> float:
    """Prefill cost for one chunk attending over ``context_tokens``."""
    return (PREFILL_MS_PER_TOKEN * chunk_tokens
            + PREFILL_ATTENTION_COEF * chunk_tokens
            * (context_tokens + chunk_tokens / 2))


def prefill_ms(tokens: int) -> float:
    return prefill_chunk_ms(tokens, 0)


# --- KV cache ---------------------------------------------------------------

class KVCache:
    """Tiered page cache: per-worker L1, shared L2, distributed L3.

    Only TEPD gets the shared tiers (the article's Mooncake-style store);
    monolithic/PD pods can only reuse pages sitting in their own L1.
    """

    def __init__(self, prefill_workers: int, *, shared_tiers: bool) -> None:
        self.l1: list[set[int]] = [set() for _ in range(prefill_workers)]
        self.l2: set[int] = set()
        self.l3: set[int] = set()
        self.shared_tiers = shared_tiers

    def seed_conversation(self, req: Request, home_worker: int) -> None:
        """Place a follow-up's prefix pages as a previous turn left them."""
        for index, page in enumerate(req.prefix_pages()):
            self.l1[home_worker].add(page)
            if self.shared_tiers:
                if index % 2 == 0:
                    self.l2.add(page)
                self.l3.add(page)

    def lookup(self, req: Request, worker: int) -> dict[str, int]:
        """Cached tokens by tier if ``req`` prefills on ``worker``."""
        hits = {"l1": 0, "l2": 0, "l3": 0}
        remaining = req.cached_prefix_tokens
        for page in req.prefix_pages():
            tokens = min(PAGE_SIZE_TOKENS, remaining)
            remaining -= tokens
            if page in self.l1[worker]:
                hits["l1"] += tokens
            elif self.shared_tiers and page in self.l2:
                hits["l2"] += tokens
            elif self.shared_tiers and page in self.l3:
                hits["l3"] += tokens
        return hits

    def l1_pages(self, req: Request, worker: int) -> int:
        return sum(1 for page in req.prefix_pages() if page in self.l1[worker])

    def store(self, req: Request, worker: int) -> None:
        for page in req.prefix_pages():
            self.l1[worker].add(page)
            if self.shared_tiers:
                self.l2.add(page)
                self.l3.add(page)


# --- discrete-event pools ---------------------------------------------------

@dataclass
class _Job:
    req: Request
    stage: str
    service_ms: float
    enqueued_ms: float
    worker: int = -1            # pinned worker (prefill routing), else -1
    chunk_remaining: int = 0    # prefill tokens left after this chunk
    chunk_context: int = 0      # tokens already in context for attention


class _Pool:
    """FIFO pool of identical workers (or pinned per-worker queues)."""

    def __init__(self, name: str, workers: int, *, pinned: bool = False) -> None:
        self.name = name
        self.workers = workers
        self.pinned = pinned
        self.busy = 0
        self.busy_ms = 0.0
        self.queue: deque[_Job] = deque()
        self.worker_queues: list[deque[_Job]] = [deque() for _ in range(workers)]
        self.worker_busy: list[bool] = [False] * workers
        self.max_queue_depth = 0
        self._queue_area = 0.0      # integral of queue depth over time
        self._last_change_ms = 0.0
        self._worker_area = 0.0     # integral of worker count (autoscaling)
        self._last_worker_change_ms = 0.0

    @property
    def queue_depth(self) -> int:
        if self.pinned:
            return sum(len(q) for q in self.worker_queues)
        return len(self.queue)

    def _touch(self, now: float) -> None:
        self._queue_area += self.queue_depth * (now - self._last_change_ms)
        self._last_change_ms = now
        self.max_queue_depth = max(self.max_queue_depth, self.queue_depth)

    def avg_queue_depth(self, makespan_ms: float) -> float:
        if makespan_ms <= 0:
            return 0.0
        area = self._queue_area + self.queue_depth * (makespan_ms - self._last_change_ms)
        return area / makespan_ms

    def avg_workers(self, makespan_ms: float) -> float:
        if makespan_ms <= 0:
            return float(self.workers)
        area = (self._worker_area
                + self.workers * (makespan_ms - self._last_worker_change_ms))
        return area / makespan_ms

    def add_worker(self, now: float) -> None:
        self._worker_area += self.workers * (now - self._last_worker_change_ms)
        self._last_worker_change_ms = now
        self.workers += 1
        if self.pinned:
            self.worker_queues.append(deque())
            self.worker_busy.append(False)


@dataclass
class RunResult:
    architecture: str
    ttft_ms: list[float] = field(default_factory=list)
    total_ms: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    makespan_ms: float = 0.0
    skipped_encodes: int = 0
    stale_retries: int = 0
    cache_hits: dict[str, int] = field(
        default_factory=lambda: {"l1": 0, "l2": 0, "l3": 0})
    recomputed_tokens: int = 0
    stages: dict[str, dict] = field(default_factory=dict)
    scale_events: list[dict] = field(default_factory=list)
    time_series: list[dict] = field(default_factory=list)
    cost_units: float = 0.0

    @staticmethod
    def _pct(values: list[float], pct: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        index = min(len(ordered) - 1,
                    int(round((pct / 100) * (len(ordered) - 1))))
        return ordered[index]

    def summary(self) -> dict:
        seconds = self.makespan_ms / 1000 if self.makespan_ms else 0.0
        hit_tokens = sum(self.cache_hits.values())
        total_prompt = self.prompt_tokens or 1
        return {
            "architecture": self.architecture,
            "requests": len(self.ttft_ms),
            "ttft_p50_ms": round(statistics.median(self.ttft_ms), 1) if self.ttft_ms else 0.0,
            "ttft_p95_ms": round(self._pct(self.ttft_ms, 95), 1),
            "ttft_p99_ms": round(self._pct(self.ttft_ms, 99), 1),
            "total_p50_ms": round(statistics.median(self.total_ms), 1) if self.total_ms else 0.0,
            "total_p95_ms": round(self._pct(self.total_ms, 95), 1),
            "prompt_tokens_per_sec": round(self.prompt_tokens / seconds) if seconds else 0,
            "requests_per_sec": round(len(self.ttft_ms) / seconds, 1) if seconds else 0.0,
            "makespan_ms": round(self.makespan_ms, 1),
            "cost_units": round(self.cost_units, 2),
            "skipped_encodes": self.skipped_encodes,
            "stale_retries": self.stale_retries,
            "cache": {
                "l1_hit_tokens": self.cache_hits["l1"],
                "l2_hit_tokens": self.cache_hits["l2"],
                "l3_hit_tokens": self.cache_hits["l3"],
                "recomputed_tokens": self.recomputed_tokens,
                "hit_rate": round(hit_tokens / total_prompt, 3),
            },
            "stages": self.stages,
            "scale_events": self.scale_events,
            "time_series": self.time_series,
        }


class _Simulation:
    """Event-driven run of one architecture over one workload."""

    def __init__(self, config: SimConfig, workload: list[Request]) -> None:
        if config.architecture not in ARCHITECTURES:
            raise ValueError(f"unknown architecture: {config.architecture!r} "
                             f"(choose from {list(ARCHITECTURES)})")
        self.config = config
        self.workload = workload
        self.arch = config.architecture
        self.rng = random.Random(config.workload.seed * 1000 + 17)
        pool_sizes = dict(DEFAULT_POOLS[self.arch])
        for stage, size in config.pool_overrides.items():
            if size is not None and stage in pool_sizes:
                pool_sizes[stage] = size
        self.pools: dict[str, _Pool] = {}
        for stage, workers in pool_sizes.items():
            capacity = workers
            if stage == "decode" and config.continuous_batching:
                capacity = workers * DECODE_BATCH_SIZE
            self.pools[stage] = _Pool(stage, capacity, pinned=(stage == "prefill"))
            self.pools[stage].configured_workers = workers  # type: ignore[attr-defined]
        self.cache = KVCache(pool_sizes["prefill"],
                             shared_tiers=(self.arch == "tepd"))
        self._seed_cache()
        self.result = RunResult(architecture=self.arch)
        self.events: list[tuple[float, int, str, object]] = []
        self._seq = 0
        self._round_robin = 0
        self._samples: list[tuple[float, dict[str, tuple[int, float]]]] = []
        self._retried: set[int] = set()
        self._ttft_start: dict[int, float] = {}

    # -- setup ---------------------------------------------------------------
    def _seed_cache(self) -> None:
        prefill_workers = len(self.cache.l1)
        seeded: set[int] = set()
        for req in self.workload:
            if req.cached_prefix_tokens and req.conversation_id not in seeded:
                seeded.add(req.conversation_id)
                home = req.conversation_id % prefill_workers
                self.cache.seed_conversation(req, home)

    def _push(self, when: float, kind: str, payload: object) -> None:
        self._seq += 1
        heapq.heappush(self.events, (when, self._seq, kind, payload))

    # -- pool dispatch ---------------------------------------------------------
    def _enqueue(self, job: _Job, now: float) -> None:
        pool = self.pools[job.stage]
        pool._touch(now)
        job.enqueued_ms = now
        if pool.pinned:
            pool.worker_queues[job.worker].append(job)
        else:
            pool.queue.append(job)
        pool._touch(now)
        self._dispatch(pool, now)

    def _dispatch(self, pool: _Pool, now: float) -> None:
        if pool.pinned:
            for worker in range(pool.workers):
                if not pool.worker_busy[worker] and pool.worker_queues[worker]:
                    pool._touch(now)
                    job = pool.worker_queues[worker].popleft()
                    pool._touch(now)
                    pool.worker_busy[worker] = True
                    self._start(pool, job, now)
        else:
            while pool.busy < pool.workers and pool.queue:
                pool._touch(now)
                job = pool.queue.popleft()
                pool._touch(now)
                pool.busy += 1
                self._start(pool, job, now)

    def _start(self, pool: _Pool, job: _Job, now: float) -> None:
        pool.busy_ms += job.service_ms
        self._push(now + job.service_ms, "complete", job)

    def _complete(self, job: _Job, now: float) -> None:
        pool = self.pools[job.stage]
        if pool.pinned:
            pool.worker_busy[job.worker] = False
        else:
            pool.busy -= 1
        self._advance(job, now)
        self._dispatch(pool, now)

    # -- request flow ----------------------------------------------------------
    def _route_prefill(self, req: Request) -> int:
        """Pick a prefill worker: cache-aware (TEPD) or round-robin."""
        workers = len(self.cache.l1)
        policy = self.config.routing_policy if self.arch == "tepd" else "round_robin"
        if policy == "cache_aware" and req.cached_prefix_tokens:
            pool = self.pools["prefill"]
            best = max(
                range(workers),
                key=lambda w: (self.cache.l1_pages(req, w)
                               - 8 * len(pool.worker_queues[w])),
            )
            return best
        worker = self._round_robin % workers
        self._round_robin += 1
        return worker

    def _prefill_job(self, req: Request, now: float) -> _Job:
        """Build the (first) prefill job, pricing cache hits and misses."""
        worker = self._route_prefill(req)
        hits = self.cache.lookup(req, worker)
        for tier, tokens in hits.items():
            self.result.cache_hits[tier] += tokens
        hit_tokens = sum(hits.values())
        load_ms = sum(hits[tier] * CACHE_LOAD_MS_PER_TOKEN[tier] for tier in hits)
        # Cached tokens the tiers could not serve must be recomputed.
        recompute_tokens = req.total_prompt_tokens - hit_tokens
        self.result.recomputed_tokens += recompute_tokens

        encode_on_prefill = 0.0
        if self.arch != "tepd":
            encode_on_prefill = encode_ms(req.images)

        if self.config.chunked_prefill and recompute_tokens > self.config.chunk_size_tokens:
            chunk = self.config.chunk_size_tokens
            service = (encode_on_prefill + load_ms
                       + prefill_chunk_ms(chunk, hit_tokens))
            return _Job(req, "prefill", service, now, worker=worker,
                        chunk_remaining=recompute_tokens - chunk,
                        chunk_context=hit_tokens + chunk)
        service = encode_on_prefill + load_ms + prefill_chunk_ms(
            recompute_tokens, hit_tokens)
        return _Job(req, "prefill", service, now, worker=worker)

    def _advance(self, job: _Job, now: float) -> None:
        req = job.req
        if job.stage == "tokenizer":
            if self.arch == "tepd":
                self.result.skipped_encodes += req.cached_images
                images = req.images_to_encode
                if images:
                    self._enqueue(_Job(req, "encoder", encode_ms(images), now), now)
                else:
                    self._enqueue(self._prefill_job(req, now), now)
            else:
                self._enqueue(self._prefill_job(req, now), now)

        elif job.stage == "encoder":
            if req.request_id in self._retried and job.chunk_remaining == -1:
                # Stale-cache retry: images encoded, redo a light prefill.
                retry = _Job(req, "prefill",
                             prefill_ms(max(64, req.uncached_tokens // 8)),
                             now, worker=self._route_prefill(req))
                self._enqueue(retry, now)
            else:
                self._enqueue(self._prefill_job(req, now), now)

        elif job.stage == "prefill":
            if job.chunk_remaining > 0:
                chunk = min(self.config.chunk_size_tokens, job.chunk_remaining)
                nxt = _Job(req, "prefill",
                           prefill_chunk_ms(chunk, job.chunk_context), now,
                           worker=job.worker,
                           chunk_remaining=job.chunk_remaining - chunk,
                           chunk_context=job.chunk_context + chunk)
                self._enqueue(nxt, now)  # requeue behind waiting requests
                return
            # Stale KV-lookup view: we skipped encoding an image whose
            # embedding was evicted; prefill fails fast and we retry.
            if (self.arch == "tepd" and req.cached_images
                    and req.request_id not in self._retried
                    and self.rng.random() < self.config.stale_cache_prob):
                self._retried.add(req.request_id)
                self.result.stale_retries += 1
                retry_encode = _Job(req, "encoder",
                                    encode_ms(req.cached_images), now,
                                    chunk_remaining=-1)
                self._enqueue(retry_encode, now)
                return
            self.cache.store(req, job.worker)
            self.result.ttft_ms.append(now - req.arrival_ms)
            per_token = DECODE_MS_PER_TOKEN * (
                DECODE_BATCH_SLOWDOWN if self.config.continuous_batching else 1.0)
            self._enqueue(_Job(req, "decode",
                               per_token * req.output_tokens, now), now)

        elif job.stage == "decode":
            self.result.total_ms.append(now - req.arrival_ms)
            self.result.makespan_ms = max(self.result.makespan_ms, now)

    # -- autoscaling -------------------------------------------------------------
    def _autoscale_check(self, now: float) -> None:
        for stage in ("tokenizer", "encoder"):
            pool = self.pools.get(stage)
            if pool is None:
                continue
            configured = pool.configured_workers  # type: ignore[attr-defined]
            if (pool.queue_depth > AUTOSCALE_QUEUE_THRESHOLD
                    and pool.workers < configured * AUTOSCALE_MAX_MULTIPLIER):
                pool.add_worker(now)
                self.result.scale_events.append(
                    {"t_ms": round(now, 1), "stage": stage,
                     "workers": pool.workers})
                self._dispatch(pool, now)
        if self.events:
            self._push(now + AUTOSCALE_INTERVAL_MS, "autoscale", None)

    # -- main loop -----------------------------------------------------------------
    def run(self) -> RunResult:
        for req in self.workload:
            self._push(req.arrival_ms, "arrival", req)
            self.result.prompt_tokens += req.total_prompt_tokens
        if self.config.autoscaling and self.arch == "tepd":
            self._push(AUTOSCALE_INTERVAL_MS, "autoscale", None)

        while self.events:
            now, _, kind, payload = heapq.heappop(self.events)
            if kind == "arrival":
                req = payload  # type: ignore[assignment]
                self._enqueue(_Job(req, "tokenizer", tokenize_ms(req), now), now)
            elif kind == "complete":
                self._complete(payload, now)  # type: ignore[arg-type]
            elif kind == "autoscale":
                self._autoscale_check(now)
            self._sample(now)

        self._finalise()
        return self.result

    def _sample(self, now: float) -> None:
        snapshot = {}
        for stage, pool in self.pools.items():
            busy = (sum(pool.worker_busy) if pool.pinned else pool.busy)
            snapshot[stage] = (pool.queue_depth,
                               busy / pool.workers if pool.workers else 0.0)
        self._samples.append((now, snapshot))

    def _finalise(self) -> None:
        makespan = self.result.makespan_ms or 1.0
        cost = 0.0
        for stage, pool in self.pools.items():
            configured = pool.configured_workers  # type: ignore[attr-defined]
            # Decode capacity is batch slots; report configured workers.
            avg_workers = pool.avg_workers(makespan)
            if stage == "decode" and self.config.continuous_batching:
                avg_workers /= DECODE_BATCH_SIZE
            cost += avg_workers * POOL_COST[stage]
            self.result.stages[stage] = {
                "workers": pool.workers if stage != "decode" else configured,
                "utilisation": round(pool.busy_ms / (pool.workers * makespan), 3),
                "avg_queue_depth": round(pool.avg_queue_depth(makespan), 2),
                "max_queue_depth": pool.max_queue_depth,
                "busy_ms": round(pool.busy_ms),
            }
        self.result.cost_units = cost
        self.result.time_series = self._downsample(buckets=60)

    def _downsample(self, buckets: int) -> list[dict]:
        if not self._samples:
            return []
        makespan = max(self.result.makespan_ms, self._samples[-1][0], 1.0)
        width = makespan / buckets
        series: list[dict] = []
        index = 0
        samples = self._samples
        for bucket in range(buckets):
            bucket_end = (bucket + 1) * width
            while index + 1 < len(samples) and samples[index + 1][0] <= bucket_end:
                index += 1
            _, snapshot = samples[index]
            series.append({
                "t_ms": round(bucket * width, 1),
                "stages": {
                    stage: {"queue_depth": queue,
                            "utilisation": round(util, 3)}
                    for stage, (queue, util) in snapshot.items()
                },
            })
        return series


def simulate(config: SimConfig,
             workload: list[Request] | None = None) -> RunResult:
    """Run one architecture; generates the workload unless one is supplied."""
    if workload is None:
        workload = make_workload(config.workload)
    return _Simulation(config, workload).run()


def compare(workload_config: WorkloadConfig,
            architectures: tuple[str, ...] = ARCHITECTURES,
            **options: object) -> list[dict]:
    """Run the same workload through several architectures; return summaries."""
    workload = make_workload(workload_config)
    summaries = []
    for arch in architectures:
        config = SimConfig(architecture=arch, workload=workload_config,
                           **options)  # type: ignore[arg-type]
        summaries.append(simulate(config, workload).summary())
    return summaries


SWEEP_PARAMETERS = ("image_share", "cache_hit_share", "arrival_gap_ms", "requests")


def sweep(base: WorkloadConfig, parameter: str, values: list[float],
          architectures: tuple[str, ...] = ARCHITECTURES,
          **options: object) -> list[dict]:
    """Vary one workload parameter; return TTFT/etc. per value per arch."""
    if parameter not in SWEEP_PARAMETERS:
        raise ValueError(f"cannot sweep {parameter!r}; "
                         f"choose from {list(SWEEP_PARAMETERS)}")
    points = []
    for value in values:
        kwargs = {parameter: int(value) if parameter == "requests" else value}
        config = WorkloadConfig(**{**base.__dict__, **kwargs})
        points.append({"value": value,
                       "results": compare(config, architectures, **options)})
    return points
