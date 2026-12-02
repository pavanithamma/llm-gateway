import asyncio
import json
import unittest
from pathlib import Path

from agent.agent import first_arg, run_task
from agent.tools import calculator, lookup
from evals.scorers import score_answer, score_steps, score_tools
from gateway.cache import TTLCache, make_key
from gateway.config import Settings
from gateway.db import RequestLog
from gateway.mock import MockProvider
from gateway.pricing import compute_cost
from gateway.providers import Completion, ProviderError, parse_chat_response
from gateway.reliability import AllProvidersFailed, call_with_fallback
from gateway.router import route
from gateway.service import Gateway, GatewayError

CHEAP, STRONG = "cheap", "strong"
TASKS = json.loads((Path(__file__).resolve().parent.parent / "evals" / "tasks.json").read_text())


def msgs(text):
    return [{"role": "user", "content": text}]


class ScriptedProvider:
    """Fake provider: per-model list of outcomes (Exception to raise, or str to return)."""

    def __init__(self, script):
        self.script, self.calls = script, []

    async def complete(self, model, messages, temperature=0.0, timeout=30.0, tools=None):
        self.calls.append(model)
        out = self.script[model].pop(0)
        if isinstance(out, Exception):
            raise out
        return Completion(out, 100, 50)


async def no_sleep(_):
    pass


class TestRouter(unittest.TestCase):
    def r(self, text, policy="router"):
        return route(msgs(text), policy, CHEAP, STRONG)

    def test_policies(self):
        self.assertEqual(self.r("hi", "cheap").model, CHEAP)
        self.assertEqual(self.r("hi", "strong").model, STRONG)

    def test_short_simple_goes_cheap(self):
        self.assertEqual(self.r("What is 2+2?").model, CHEAP)

    def test_code_goes_strong(self):
        self.assertEqual(self.r("fix this ```print(1)```").reason, "code_detected")

    def test_cues_go_strong(self):
        self.assertTrue(self.r("Add these, then divide").reason.startswith("multi_step_cue"))
        self.assertEqual(self.r("Round to 2 decimals").model, STRONG)  # regression: 'round' without 'ed'

    def test_long_prompt_goes_strong(self):
        self.assertEqual(self.r("x " * 150).model, STRONG)

    def test_routes_on_first_user_message_only(self):
        convo = msgs("What is 2+2?") + [{"role": "user", "content": "Observation: then then then"}]
        self.assertEqual(route(convo, "router", CHEAP, STRONG).model, CHEAP)


class TestPricing(unittest.TestCase):
    def test_cost(self):
        prices = {"m": (0.5, 1.5)}
        self.assertAlmostEqual(compute_cost(prices, "m", 1_000_000, 1_000_000), 2.0)
        self.assertAlmostEqual(compute_cost(prices, "m", 2000, 1000), 0.0025)
        self.assertEqual(compute_cost(prices, "unknown", 10, 10), 0.0)


class TestCache(unittest.TestCase):
    def test_ttl_and_lru(self):
        now = [0.0]
        c = TTLCache(ttl=10, max_items=2, clock=lambda: now[0])
        c.set("a", 1); c.set("b", 2); c.set("c", 3)
        self.assertIsNone(c.get("a"))      # evicted (LRU)
        self.assertEqual(c.get("b"), 2)
        now[0] = 11
        self.assertIsNone(c.get("b"))      # expired

    def test_key_depends_on_model_and_messages(self):
        self.assertNotEqual(make_key("a", msgs("x"), 0), make_key("b", msgs("x"), 0))
        self.assertEqual(make_key("a", msgs("x"), 0), make_key("a", msgs("x"), 0))


class TestReliability(unittest.IsolatedAsyncioTestCase):
    async def test_retry_then_success(self):
        p = ScriptedProvider({CHEAP: [ProviderError("429", status=429), "ok"]})
        res = await call_with_fallback(p, [CHEAP, STRONG], msgs("q"), sleep=no_sleep)
        self.assertEqual((res.model, res.attempts, res.fallback_used), (CHEAP, 2, False))

    async def test_fallback_after_retries_exhausted(self):
        p = ScriptedProvider({CHEAP: [ProviderError("503")] * 3, STRONG: ["ok"]})
        res = await call_with_fallback(p, [CHEAP, STRONG], msgs("q"), retries=2, sleep=no_sleep)
        self.assertEqual((res.model, res.attempts, res.fallback_used), (STRONG, 4, True))

    async def test_non_retryable_skips_retries(self):
        p = ScriptedProvider({CHEAP: [ProviderError("401", retryable=False)], STRONG: ["ok"]})
        res = await call_with_fallback(p, [CHEAP, STRONG], msgs("q"), sleep=no_sleep)
        self.assertEqual(p.calls, [CHEAP, STRONG])
        self.assertTrue(res.fallback_used)

    async def test_all_fail(self):
        p = ScriptedProvider({CHEAP: [ProviderError("503")] * 3, STRONG: [ProviderError("503")] * 3})
        with self.assertRaises(AllProvidersFailed) as cm:
            await call_with_fallback(p, [CHEAP, STRONG], msgs("q"), retries=2, sleep=no_sleep)
        self.assertEqual(cm.exception.attempts, 6)

    async def test_backoff_grows_and_respects_retry_after(self):
        delays = []

        async def rec(d):
            delays.append(d)

        p = ScriptedProvider({CHEAP: [ProviderError("429", retry_after=5), ProviderError("503"), "ok"]})
        await call_with_fallback(p, [CHEAP], msgs("q"), base_delay=1, jitter=lambda: 1.0, sleep=rec)
        self.assertEqual(delays, [5, 2.0])  # Retry-After wins first; then 1*2**1


class TestGateway(unittest.IsolatedAsyncioTestCase):
    def make(self, script):
        s = Settings(cheap_model=CHEAP, strong_model=STRONG, prices={CHEAP: (1.0, 1.0), STRONG: (10.0, 10.0)})
        p = ScriptedProvider(script)
        return Gateway(p, RequestLog(), TTLCache(), s, sleep=no_sleep), p

    async def test_logs_row_with_cost(self):
        gw, _ = self.make({CHEAP: ["hello"]})
        out = await gw.chat(msgs("hi"))
        row = gw.log.rows()[0]
        self.assertEqual((row["model"], row["prompt_tokens"], row["completion_tokens"], row["status"]), (CHEAP, 100, 50, "ok"))
        self.assertAlmostEqual(row["cost_usd"], 150 / 1e6)
        self.assertEqual(out["route_reason"], "default_short_simple")

    async def test_cache_hit_is_free_and_skips_provider(self):
        gw, p = self.make({CHEAP: ["hello"]})
        await gw.chat(msgs("hi"))
        again = await gw.chat(msgs("hi"))
        self.assertTrue(again["cached"])
        self.assertEqual(len(p.calls), 1)
        self.assertEqual(gw.log.rows()[1]["cost_usd"], 0.0)

    async def test_cache_can_be_bypassed(self):
        gw, p = self.make({CHEAP: ["a", "b"]})
        await gw.chat(msgs("hi"), use_cache=False)
        await gw.chat(msgs("hi"), use_cache=False)
        self.assertEqual(len(p.calls), 2)

    async def test_fallback_logged_and_billed_to_fallback_model(self):
        gw, _ = self.make({CHEAP: [ProviderError("503")] * 3, STRONG: ["ok"]})
        out = await gw.chat(msgs("hi"))
        self.assertEqual(out["model"], STRONG)
        row = gw.log.rows()[0]
        self.assertEqual((row["fallback_used"], row["model"]), (1, STRONG))
        self.assertIn("503", row["error"])  # failed attempts are not hidden by the fallback
        self.assertAlmostEqual(row["cost_usd"], 150 * 10 / 1e6)

    async def test_total_failure_logged_as_error(self):
        gw, _ = self.make({CHEAP: [ProviderError("503")] * 3, STRONG: [ProviderError("503")] * 3})
        with self.assertRaises(GatewayError):
            await gw.chat(msgs("hi"))
        self.assertEqual(gw.log.rows()[0]["status"], "error")
        self.assertEqual(gw.log.summary()["errors"], 1)


class TestAgentParts(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(calculator("17*23"), "391")
        self.assertEqual(calculator("round(3.14159*7**2,2)"), "153.94")
        self.assertEqual(calculator("144/12"), "12")  # float 12.0 formats as 12
        self.assertTrue(calculator("__import__('os').system('ls')").startswith("Error"))
        self.assertTrue(calculator("9**9**9").startswith("Error"))

    def test_lookup_fuzzy(self):
        self.assertEqual(lookup("first moon landing year"), "1969")
        self.assertTrue(lookup("price of bitcoin").startswith("No match"))

    def test_every_task_plan_reaches_expected_answer(self):
        """Guards the mock/tasks against typos: run each scripted plan through the REAL tools."""
        from agent.tools import TOOLS
        for t in TASKS:
            last = None
            for step in t["plan"]:
                last = TOOLS[step["tool"]](step["input"])
            self.assertTrue(score_answer(last, t["answer"]), f"{t['id']}: got {last}, want {t['answer']}")
            self.assertEqual(sorted({s["tool"] for s in t["plan"]}), t["required_tools"])
            self.assertLessEqual(len(t["plan"]) + 1, t["max_steps"], t["id"])


class TestNativeToolCalling(unittest.IsolatedAsyncioTestCase):
    def test_parse_tool_call_response(self):
        data = {"choices": [{"message": {"content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "functions.calculator", "arguments": "{\"expression\": \"17*23\"}"}}]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        c = parse_chat_response(data)
        self.assertEqual(c.content, "")
        self.assertEqual(c.tool_calls, [{"id": "c1", "name": "calculator", "arguments": "{\"expression\": \"17*23\"}"}])
        self.assertEqual((c.prompt_tokens, c.completion_tokens), (10, 5))

    def test_parse_plain_text_response(self):
        c = parse_chat_response({"choices": [{"message": {"content": "391"}}]})
        self.assertEqual((c.content, c.tool_calls), ("391", []))

    def test_first_arg(self):
        self.assertEqual(first_arg('{"expression": "2+2"}'), "2+2")
        self.assertEqual(first_arg("not json"), "not json")

    async def test_agent_completes_multi_tool_task_through_gateway(self):
        task = next(t for t in TASKS if t["id"] == "h01")
        s = Settings(cheap_model=CHEAP, strong_model=STRONG, prices={})
        gw = Gateway(MockProvider(CHEAP, STRONG, strong_fail=0.0), RequestLog(), TTLCache(), s)

        async def chat(messages, tools=None):
            return await gw.chat(messages, policy="strong", use_cache=False, tools=tools)

        trace = await run_task(chat, task["question"])
        self.assertEqual(trace.final, "238")
        self.assertEqual(trace.tools_used, ["lookup", "lookup", "calculator"])
        self.assertEqual(trace.steps, 4)
        self.assertIsNone(trace.error)


class TestScorers(unittest.TestCase):
    def test_answer(self):
        self.assertTrue(score_answer("The answer is 1,464 days", "1464"))
        self.assertTrue(score_answer("1.28", "1.28"))
        self.assertFalse(score_answer("1.3", "1.28"))
        self.assertFalse(score_answer(None, "5"))
        self.assertTrue(score_answer("It is Canberra.", "Canberra"))
        self.assertFalse(score_answer("Sydney", "Canberra"))

    def test_tools_and_steps(self):
        self.assertTrue(score_tools(["lookup", "calculator"], ["calculator", "lookup"]))
        self.assertFalse(score_tools(["lookup"], ["calculator", "lookup"]))
        self.assertTrue(score_steps(4, 5))
        self.assertFalse(score_steps(6, 5))


class TestExamSmoke(unittest.IsolatedAsyncioTestCase):
    async def test_strong_beats_cheap_and_router_is_cheaper_than_strong(self):
        from evals.run_exam import run_policy
        from gateway.service import build_gateway
        s = Settings(cheap_model=CHEAP, strong_model=STRONG, prices={CHEAP: (0.05, 0.08), STRONG: (0.59, 0.79)})
        gw = build_gateway(s, db_path=":memory:", provider=MockProvider(CHEAP, STRONG))
        from evals import report
        res = {p: await run_policy(gw, p, TASKS, p, 4) for p in ("cheap", "strong", "router")}
        sm = report.summarize(res, STRONG)
        self.assertGreater(sm["strong"]["pass_rate"], sm["cheap"]["pass_rate"])
        self.assertLess(sm["router"]["total_cost_usd"], sm["strong"]["total_cost_usd"])
        self.assertGreater(sm["router"]["pass_rate"], sm["cheap"]["pass_rate"])

    async def test_mock_outage_triggers_fallback_end_to_end(self):
        s = Settings(cheap_model=CHEAP, strong_model=STRONG, prices={}, base_delay=0.0)
        gw = Gateway(MockProvider(CHEAP, STRONG, error_rates={CHEAP: 1.0}), RequestLog(), TTLCache(), s)
        out = await gw.chat(msgs("What is 2+2?"))
        self.assertEqual((out["model"], out["fallback_used"]), (STRONG, True))


if __name__ == "__main__":
    unittest.main()
