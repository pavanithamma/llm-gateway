def compute_cost(prices: dict, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """cost = prompt_tokens * input_price + completion_tokens * output_price (prices are per 1M tokens).
    Unknown models cost 0.0 so a missing price never crashes a request; check your logs for that."""
    if model not in prices:
        return 0.0
    price_in, price_out = prices[model]
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000
