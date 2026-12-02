"""The gateway core. Framework-free so it can be tested and called in-process (the exam does this)."""
import time

from .cache import TTLCache, make_key
from .config import Settings, get_settings
from .db import RequestLog
from .pricing import compute_cost
from .reliability import AllProvidersFailed, call_with_fallback
from .router import route


class GatewayError(Exception):
    pass


class Gateway:
    def __init__(self, provider, log: RequestLog, cache: TTLCache, settings: Settings, sleep=None):
        self.provider, self.log, self.cache, self.s = provider, log, cache, settings
        self._sleep = sleep

    async def chat(self, messages: list, policy: str = "router", temperature: float = 0.0,
                   use_cache: bool = True, run_id: str | None = None, tools: list | None = None) -> dict:
        t0 = time.perf_counter()
        s = self.s
        r = route(messages, policy, s.cheap_model, s.strong_model)
        base = dict(run_id=run_id, policy=policy, route_reason=r.reason)

        key = make_key(r.model, messages, temperature, tools)
        cacheable = use_cache and temperature == 0
        if cacheable and (hit := self.cache.get(key)):
            latency = (time.perf_counter() - t0) * 1000
            self.log.log(**base, model=hit["model"], prompt_tokens=0, completion_tokens=0, latency_ms=latency,
                         cost_usd=0.0, status="ok", cached=1, attempts=0, fallback_used=0)
            return {**hit, "cached": True, "cost_usd": 0.0, "latency_ms": latency, "route_reason": r.reason}

        # fallback chain: routed model first, then the other tier
        other = s.strong_model if r.model == s.cheap_model else s.cheap_model
        kwargs = dict(retries=s.retries, base_delay=s.base_delay, timeout=s.timeout)
        if self._sleep:
            kwargs["sleep"] = self._sleep
        try:
            res = await call_with_fallback(self.provider, [r.model, other], messages, temperature, tools=tools, **kwargs)
        except AllProvidersFailed as e:
            latency = (time.perf_counter() - t0) * 1000
            self.log.log(**base, model=r.model, prompt_tokens=0, completion_tokens=0, latency_ms=latency,
                         cost_usd=0.0, status="error", error=str(e)[:500], cached=0, attempts=e.attempts,
                         fallback_used=0)
            raise GatewayError(f"all providers failed: {e}") from e

        c = res.completion
        cost = compute_cost(s.prices, res.model, c.prompt_tokens, c.completion_tokens)
        latency = (time.perf_counter() - t0) * 1000
        self.log.log(**base, model=res.model, prompt_tokens=c.prompt_tokens, completion_tokens=c.completion_tokens,
                     latency_ms=latency, cost_usd=cost, status="ok", error=("; ".join(res.errors)[:500] or None),
                     cached=0, attempts=res.attempts, fallback_used=int(res.fallback_used))
        out = {"content": c.content, "model": res.model, "route_reason": r.reason,
               "usage": {"prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens},
               "tool_calls": c.tool_calls, "cost_usd": cost, "latency_ms": latency, "cached": False,
               "attempts": res.attempts, "fallback_used": res.fallback_used}
        if cacheable:
            self.cache.set(key, out)
        return out


def build_gateway(settings: Settings | None = None, db_path: str | None = None, provider=None) -> Gateway:
    s = settings or get_settings()
    if provider is None:
        if s.provider == "mock":
            from .mock import MockProvider
            provider = MockProvider(s.cheap_model, s.strong_model)
        else:
            from .providers import OpenAICompatProvider
            provider = OpenAICompatProvider(s.base_url, s.api_key)
    return Gateway(provider, RequestLog(db_path or s.db_path), TTLCache(ttl=s.cache_ttl), s)
