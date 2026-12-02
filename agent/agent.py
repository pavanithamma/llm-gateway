"""A tiny tool-using agent using the model's NATIVE tool calling. It talks ONLY to the gateway
(via the `chat(messages, tools)` callable you pass in)."""
import json
from dataclasses import dataclass, field

from .tools import TOOL_SPECS, TOOLS

SYSTEM = ("You are a careful assistant with two tools: calculator and lookup. Use calculator for ALL arithmetic "
          "and lookup for facts instead of guessing. When you have the result, reply with ONLY the final answer "
          "(a number or a short phrase), with no explanation.")


@dataclass
class Trace:
    final: str | None = None
    tools_used: list = field(default_factory=list)
    steps: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    models: list = field(default_factory=list)
    routes: list = field(default_factory=list)
    error: str | None = None


def first_arg(arguments: str) -> str:
    """Tool arguments arrive as a JSON string like '{"expression": "17*23"}'. Return the first value."""
    try:
        obj = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return str(arguments)
    if isinstance(obj, dict):
        return str(next(iter(obj.values()), ""))
    return str(obj)


async def run_task(chat, question: str, max_steps: int = 8) -> Trace:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Task: {question}"}]
    trace = Trace()
    for _ in range(max_steps):
        try:
            resp = await chat(messages, TOOL_SPECS)
        except Exception as e:
            trace.error = f"gateway_error: {e}"
            return trace
        trace.steps += 1
        trace.cost_usd += resp["cost_usd"]
        trace.latency_ms += resp["latency_ms"]
        trace.models.append(resp["model"])
        trace.routes.append(resp["route_reason"])

        calls = resp.get("tool_calls") or []
        if not calls:                      # no tool call = the model is giving its final answer
            trace.final = (resp["content"] or "").strip()
            return trace

        messages.append({"role": "assistant", "content": resp["content"] or None,
                         "tool_calls": [{"id": c["id"], "type": "function",
                                         "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]})
        for c in calls:
            if c["name"] in TOOLS:
                trace.tools_used.append(c["name"])
                result = TOOLS[c["name"]](first_arg(c["arguments"]))
            else:
                result = f"Unknown tool '{c['name']}'. Available: {list(TOOLS)}"
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
    trace.error = "max_steps_exceeded"
    return trace
