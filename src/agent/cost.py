"""Estimate the USD cost of model calls from token counts.

Challenge 4.1b: fill in the prices (from the official pricing page) and estimate_cost().
"""

PRICES_PER_1M = {  # model name -> (input USD, output USD) per 1M tokens
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "openai/gpt-oss-120b": (0.33, 0.71),
}

def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float: 
# 查不到 model 就让它报错（PRICES_PER_1M[model] 本身就会抛 KeyError）
    if model not in PRICES_PER_1M:
        raise ValueError(f"Unknown model: {model}")
    input_price_per_1M, output_price_per_1M = PRICES_PER_1M[model]
    input_cost = (input_tokens / 1_000_000) * input_price_per_1M
    output_cost = (output_tokens / 1_000_000) * output_price_per_1M
    return input_cost + output_cost
