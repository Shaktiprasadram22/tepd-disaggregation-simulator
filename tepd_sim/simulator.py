"""Compatibility layer over :mod:`tepd_sim.engine`.

The v1 API (``Request``, ``make_workload``, ``simulate``, ``compare``,
``encode_ms``, ``prefill_ms``) is preserved for the CLI and older tests;
all simulation now runs through the v2 discrete-event engine.
"""

from __future__ import annotations

from . import engine
from .engine import Request, RunResult as Result, WorkloadConfig

__all__ = ["Request", "Result", "compare", "encode_ms", "make_workload",
           "prefill_ms", "simulate"]


def encode_ms(req: Request, *, skip_cached: bool) -> float:
    images = req.images_to_encode if skip_cached else req.images
    return engine.encode_ms(images)


def prefill_ms(req: Request, *, credit_cache: bool) -> float:
    tokens = req.uncached_tokens if credit_cache else req.total_prompt_tokens
    return engine.prefill_ms(tokens)


def make_workload(requests: int = 300, *, seed: int = 7,
                  image_share: float = 0.45, cache_hit_share: float = 0.35,
                  arrival_gap_ms: float = 12.0) -> list[Request]:
    return engine.make_workload(WorkloadConfig(
        requests=requests, seed=seed, image_share=image_share,
        cache_hit_share=cache_hit_share, arrival_gap_ms=arrival_gap_ms))


def simulate(requests: list[Request], architecture: str) -> Result:
    return engine.simulate(
        engine.SimConfig(architecture=architecture), requests)


def compare(requests: list[Request]) -> list[dict]:
    return [simulate(requests, arch).summary() for arch in engine.ARCHITECTURES]
