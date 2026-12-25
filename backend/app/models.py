"""API request/response models (pydantic), mirroring the engine config."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Architecture = Literal["monolithic", "pd", "tepd"]


class PoolOverrides(BaseModel):
    """Optional per-stage worker counts; ``None`` keeps the arch default."""

    tokenizer: int | None = Field(default=None, ge=1, le=64)
    encoder: int | None = Field(default=None, ge=1, le=64)
    prefill: int | None = Field(default=None, ge=1, le=64)
    decode: int | None = Field(default=None, ge=1, le=64)


class RunConfig(BaseModel):
    """Workload + serving-stack options for one comparison run."""

    requests: int = Field(default=300, ge=1, le=5000)
    seed: int = 7
    image_share: float = Field(default=0.45, ge=0.0, le=1.0)
    cache_hit_share: float = Field(default=0.35, ge=0.0, le=1.0)
    arrival_gap_ms: float = Field(default=12.0, gt=0.0, le=1000.0)
    arrival_pattern: Literal["steady", "poisson", "burst"] = "poisson"
    routing_policy: Literal["cache_aware", "round_robin"] = "cache_aware"
    chunked_prefill: bool = True
    continuous_batching: bool = True
    autoscaling: bool = False
    architectures: list[Architecture] = Field(
        default=["monolithic", "pd", "tepd"], min_length=1)
    pool_overrides: PoolOverrides = Field(default_factory=PoolOverrides)


class SweepRequest(BaseModel):
    config: RunConfig = Field(default_factory=RunConfig)
    parameter: Literal["image_share", "cache_hit_share",
                       "arrival_gap_ms", "requests"]
    values: list[float] = Field(min_length=1, max_length=12)
