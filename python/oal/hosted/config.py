"""Rates and fixed request settings for the hosted references, read from rates.toml."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).with_name("rates.toml")


@dataclass(frozen=True)
class ModelRate:
    model: str
    display_name: str
    input_per_million: float
    cached_input_per_million: float
    output_per_million: float


@dataclass(frozen=True)
class Usage:
    """Token counts as reported by the API for one response."""

    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0

    @classmethod
    def from_api(cls, usage: Mapping | None) -> Usage:
        if not usage:
            return cls()
        in_details = usage.get("input_tokens_details") or {}
        out_details = usage.get("output_tokens_details") or {}
        return cls(
            input_tokens=int(usage.get("input_tokens") or 0),
            cached_input_tokens=int(in_details.get("cached_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            reasoning_tokens=int(out_details.get("reasoning_tokens") or 0),
        )

    def as_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
        }


@dataclass(frozen=True)
class HostedConfig:
    rates_as_of: str
    models: dict[str, ModelRate]
    default_effort: str
    allowed_efforts: tuple[str, ...]
    max_output_tokens: int
    timeout_s: float
    max_retries: int
    backoff_base_s: float
    backoff_cap_s: float
    default_spend_cap_usd: float

    def rate(self, model: str) -> ModelRate:
        try:
            return self.models[model]
        except KeyError:
            raise KeyError(f"no rate for model {model!r}; known: {sorted(self.models)}") from None

    def cost_usd(self, model: str, usage: Usage) -> float:
        """Cost of measured usage. Cached input uses the cached rate."""
        r = self.rate(model)
        uncached = max(0, usage.input_tokens - usage.cached_input_tokens)
        return (
            uncached * r.input_per_million
            + usage.cached_input_tokens * r.cached_input_per_million
            + usage.output_tokens * r.output_per_million
        ) / 1e6

    def estimate_usd(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Planning estimate with uncached input, as in the docs' example table."""
        return self.cost_usd(model, Usage(input_tokens=input_tokens, output_tokens=output_tokens))


def load_config(path: str | Path = DEFAULT_CONFIG) -> HostedConfig:
    with Path(path).open("rb") as fh:
        raw = tomllib.load(fh)
    models = {
        name: ModelRate(
            model=name,
            display_name=str(m.get("display_name", name)),
            input_per_million=float(m["input_per_million"]),
            cached_input_per_million=float(
                m.get("cached_input_per_million", m["input_per_million"])
            ),
            output_per_million=float(m["output_per_million"]),
        )
        for name, m in raw["models"].items()
    }
    req = raw["request"]
    cfg = HostedConfig(
        rates_as_of=str(raw["rates_as_of"]),
        models=models,
        default_effort=str(req["default_effort"]),
        allowed_efforts=tuple(req["allowed_efforts"]),
        max_output_tokens=int(req["max_output_tokens"]),
        timeout_s=float(req["timeout_s"]),
        max_retries=int(req["max_retries"]),
        backoff_base_s=float(req["backoff_base_s"]),
        backoff_cap_s=float(req["backoff_cap_s"]),
        default_spend_cap_usd=float(raw["budget"]["default_spend_cap_usd"]),
    )
    if cfg.default_effort not in cfg.allowed_efforts:
        raise ValueError("default_effort must be one of allowed_efforts")
    for r in models.values():
        if min(r.input_per_million, r.cached_input_per_million, r.output_per_million) < 0:
            raise ValueError(f"negative rate for {r.model}")
    return cfg
