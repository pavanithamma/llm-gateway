"""Rule-based router. First matching rule wins and the reason is logged with every request.

Routes on the FIRST user message (the task), not the growing conversation, so an agent keeps the same
route for all steps of one task.
"""
import re
from dataclasses import dataclass

CODE_PATTERNS = [r"```", r"\bdef \w+\(", r"traceback", r"stack trace", r"\bSELECT\b.+\bFROM\b"]
MULTI_STEP_CUES = re.compile(r"\b(then|step by step|compare|round(?:ed)?|after that|combined)\b", re.I)
LONG_PROMPT_CHARS = 200


@dataclass
class Route:
    model: str
    reason: str
    policy: str


def _task_text(messages: list) -> str:
    for m in messages:
        if m["role"] == "user":
            return m["content"]
    return ""


def route(messages: list, policy: str, cheap_model: str, strong_model: str) -> Route:
    if policy == "cheap":
        return Route(cheap_model, "policy=always_cheap", policy)
    if policy == "strong":
        return Route(strong_model, "policy=always_strong", policy)

    text = _task_text(messages)
    for pat in CODE_PATTERNS:
        if re.search(pat, text, re.I | re.S):
            return Route(strong_model, "code_detected", policy)
    cue = MULTI_STEP_CUES.search(text)
    if cue:
        return Route(strong_model, f"multi_step_cue:{cue.group(1).lower()}", policy)
    if len(text) > LONG_PROMPT_CHARS:
        return Route(strong_model, f"long_prompt:{len(text)}_chars", policy)
    return Route(cheap_model, "default_short_simple", policy)
