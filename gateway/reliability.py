"""Retries with exponential backoff + jitter, then fallback to the next model in the chain."""
import asyncio
import random
from dataclasses import dataclass, field

from .providers import Completion, ProviderError


class AllProvidersFailed(Exception):
    def __init__(self, errors: list, attempts: int):
        super().__init__("; ".join(errors) or "no providers")
        self.errors, self.attempts = errors, attempts


@dataclass
class CallResult:
    completion: Completion
    model: str
    attempts: int
    fallback_used: bool
    errors: list = field(default_factory=list)


async def call_with_fallback(provider, chain, messages, temperature=0.0, retries=2, base_delay=0.2,
                             max_delay=4.0, timeout=30.0, sleep=asyncio.sleep, jitter=random.random, tools=None) -> CallResult:
    errors, attempts = [], 0
    for idx, model in enumerate(chain):
        for attempt in range(retries + 1):
            attempts += 1
            try:
                comp = await provider.complete(model, messages, temperature, timeout, tools)
                return CallResult(comp, model, attempts, idx > 0, errors)
            except ProviderError as e:
                errors.append(f"{model}: {e}")
                if not e.retryable or attempt == retries:
                    break  # give up on this model, move to the next one
                delay = min(max_delay, base_delay * 2 ** attempt) * (0.5 + jitter() / 2)
                await sleep(max(delay, e.retry_after))  # respect Retry-After on 429
    raise AllProvidersFailed(errors, attempts)
