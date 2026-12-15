import pytest
from pytest import approx

from agent.cost import PRICES_PER_1M, estimate_cost
from agent.llm import MODEL


def test_estimate_cost():
    # Test with 0 input and output tokens
    assert estimate_cost(MODEL, 0, 0) == 0.0

    # Test with 1,000,000 input tokens and 0 output tokens
    assert estimate_cost(MODEL, 1_000_000, 0) == PRICES_PER_1M[MODEL][0]

    # Test with 0 input tokens and 1,000,000 output tokens
    assert estimate_cost(MODEL, 0, 1_000_000) == PRICES_PER_1M[MODEL][1]

    # Test with 500,000 input tokens and 500,000 output tokens
    input_price_per_1M, output_price_per_1M = PRICES_PER_1M[MODEL]
    expected_cost = (500_000 / 1_000_000) * input_price_per_1M + (500_000 / 1_000_000) * output_price_per_1M
    assert estimate_cost(MODEL, 500_000, 500_000) == expected_cost

    assert estimate_cost("gemini-3.5-flash-lite", 889, 57) == approx(0.0004092)
    assert estimate_cost("openai/gpt-oss-120b", 1_000_000, 1_000_000) == approx(1.04)  # 0.33 + 0.71
    # - 没有的模型名会报错：用 `with pytest.raises(KeyError):` 包住一次调用。
    with pytest.raises(ValueError):
        estimate_cost("nonexistent-model", 1_000_000, 1_000_000)
