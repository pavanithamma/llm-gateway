"""Offline simulation of a cheap and a strong model, so the whole pipeline runs with no API key.

IMPORTANT: this REPLAYS scripted plans (as native tool calls) from evals/tasks.json. The 'cheap' model is configured to botch
a fixed share of hard tasks. Numbers from the mock prove the pipeline works; they are NOT results for your
resume. Use PROVIDER=openai_compat with real models for that.
"""
import asyncio
import hashlib
import json
import random
from pathlib import Path

from .providers import Completion, ProviderError

ARG_NAME = {"calculator": "expression", "lookup": "topic"}
DEFAULT_TASKS = Path(__file__).resolve().parent.parent / "evals" / "tasks.json"


def _u(*parts) -> float:
    """Deterministic pseudo-random number in [0,1) from the given parts."""
    h = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


class MockProvider:
    def __init__(self, cheap_model, strong_model, tasks_path=DEFAULT_TASKS, error_rates=None, latency=None,
                 cheap_hard_fail=0.6, cheap_easy_fail=0.05, strong_fail=0.04, seed=0):
        self.cheap_model, self.strong_model = cheap_model, strong_model
        self.error_rates = error_rates or {}      # {model: probability of a 503}
        self.latency = latency or {cheap_model: 0.005, strong_model: 0.015}
        self.fail = {"cheap_hard": cheap_hard_fail, "cheap_easy": cheap_easy_fail, "strong": strong_fail}
        self._rng = random.Random(seed)
        self._tasks = {}
        if Path(tasks_path).exists():
            self._tasks = {t["question"]: t for t in json.loads(Path(tasks_path).read_text())}

    def _task_for(self, messages):
        for m in messages:
            if m["role"] == "user" and m["content"].startswith("Task: "):
                return self._tasks.get(m["content"][6:])
        return None

    def _botches(self, model, task) -> bool:
        if model == self.strong_model:
            rate = self.fail["strong"]
        else:
            rate = self.fail["cheap_hard"] if task["difficulty"] == "hard" else self.fail["cheap_easy"]
        return _u(model, task["id"]) < rate

    async def complete(self, model, messages, temperature=0.0, timeout=30.0, tools=None) -> Completion:
        if self._rng.random() < self.error_rates.get(model, 0.0):
            raise ProviderError("mock 503", retryable=True, status=503)
        await asyncio.sleep(self.latency.get(model, 0.01))
        task = self._task_for(messages)
        calls = []
        if task is None:
            content = "Mock reply."
        else:
            n_done = sum(1 for m in messages if m["role"] == "tool")
            plan = task["plan"]
            if self._botches(model, task):
                content = "I think it is 42"
            elif n_done < len(plan):
                step = plan[n_done]
                content = ""
                calls = [{"id": f"call_{n_done}", "name": step["tool"],
                          "arguments": json.dumps({ARG_NAME[step["tool"]]: step["input"]})}]
            else:
                content = task["answer"]
        prompt_tokens = sum(len(str(m.get("content") or "")) for m in messages) // 4 + 1
        completion_tokens = (len(content) + sum(len(c["arguments"]) for c in calls)) // 4 + 1
        return Completion(content, prompt_tokens, completion_tokens, calls)
