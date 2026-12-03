"""Estimate what a call cost from its token usage when nothing reports the real figure.

Behind the LiteLLM gateway, every response carries its exact cost (see gateway.SpendMeter), and
detect() logs that as `cost_usd`. When that's missing (talking to Anthropic directly, or the
header didn't come back), detect() logs `cost_usd_est` from this table instead.

Prices are USD per million tokens, Anthropic first-party list prices as of 2026-11-03:
  claude-opus-5-5    $4.00 in, $20.00 out, cache read $0.20, cache write $5.00
  claude-sonnet-5-5  $2.00 in, $10.00 out, cache read $0.10, cache write $2.50
  claude-haiku-5-5   $0.10 in,  $0.50 out, cache read $0.01, cache write $0.125
Cache writes use the 5-minute TTL rate (1.25x input). Haiku 5.5's cache-read rate isn't
published separately, so it uses the usual 0.1x of input. Haiku's rates apply to prompts up to
100K tokens; a Slopbot check is about 2K. Output tokens include thinking.

Only Claude models are listed. The other candidates in evals/models.py are reachable only
through the gateway, and the gateway reports the real cost.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelPrice:
    """USD per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float


PRICES_PER_MTOK: dict[str, ModelPrice] = {
    "claude-opus-5-5": ModelPrice(input=4.00, output=20.00, cache_read=0.20, cache_write=5.00),
    "claude-sonnet-5-5": ModelPrice(input=2.00, output=10.00, cache_read=0.10, cache_write=2.50),
    "claude-haiku-5-5": ModelPrice(input=0.10, output=0.50, cache_read=0.01, cache_write=0.125),
}


def price_for(model: str | None) -> ModelPrice | None:
    """Price for a model name. Tolerates a provider prefix ("anthropic/...") and a date suffix."""
    if not model:
        return None
    name = model.rsplit("/", 1)[-1]
    if name in PRICES_PER_MTOK:
        return PRICES_PER_MTOK[name]
    for known, price in PRICES_PER_MTOK.items():
        if name.startswith(known + "-"):
            return price
    return None


def estimate_cost_usd(model: str | None, usage: Mapping[str, Any]) -> float | None:
    """Estimated USD cost of one call from its usage counts, or None for an unpriced model."""
    price = price_for(model)
    if price is None:
        return None

    def tokens(key: str) -> int:
        return int(usage.get(key) or 0)

    cost = (
        tokens("input_tokens") * price.input
        + tokens("output_tokens") * price.output
        + tokens("cache_read_input_tokens") * price.cache_read
        + tokens("cache_creation_input_tokens") * price.cache_write
    ) / 1_000_000
    return round(cost, 8)
