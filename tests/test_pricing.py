import pytest

from slopbot.pricing import PRICES_PER_MTOK, estimate_cost_usd, price_for


def test_opus_estimate_matches_list_price():
    # 2,000 in at $4/MTok + 500 out at $20/MTok = $0.008 + $0.010
    usage = {"input_tokens": 2000, "output_tokens": 500}
    assert estimate_cost_usd("claude-opus-5-5", usage) == pytest.approx(0.018)


def test_cache_tokens_are_priced_separately():
    usage = {
        "input_tokens": 100,
        "output_tokens": 100,
        "cache_read_input_tokens": 1_000_000,
        "cache_creation_input_tokens": 1_000_000,
    }
    p = PRICES_PER_MTOK["claude-sonnet-5-5"]
    expected = (100 * p.input + 100 * p.output) / 1e6 + p.cache_read + p.cache_write
    assert estimate_cost_usd("claude-sonnet-5-5", usage) == pytest.approx(expected)


def test_model_name_variants():
    assert price_for("anthropic/claude-haiku-5-5") is PRICES_PER_MTOK["claude-haiku-5-5"]
    assert price_for("claude-opus-5-5-20261101") is PRICES_PER_MTOK["claude-opus-5-5"]
    assert price_for("claude-opus-5") is None  # a different model, not a prefix match
    assert price_for(None) is None


def test_unpriced_model_gives_none():
    assert estimate_cost_usd("gpt-6.2-sol", {"input_tokens": 10}) is None


def test_missing_usage_counts_are_zero():
    assert estimate_cost_usd("claude-opus-5-5", {}) == 0.0
