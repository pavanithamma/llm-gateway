"""Three scorers: did it get the answer, use the right tools, and stay within the step budget?
Write/own these yourself: interviewers will ask how they work."""
import re


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9. ]", "", str(s).lower().replace(",", "")).strip()


def _first_number(s: str):
    m = re.search(r"-?\d+(?:\.\d+)?", str(s).replace(",", ""))
    return float(m.group(0)) if m else None


def score_answer(final, expected) -> bool:
    if final is None:
        return False
    try:
        exp = float(str(expected).replace(",", ""))
    except ValueError:  # text answer: normalised equality, or expected appears as a whole word
        return _norm(final) == _norm(expected) or re.search(rf"\b{re.escape(_norm(expected))}\b", _norm(final)) is not None
    got = _first_number(final)
    return got is not None and abs(got - exp) <= max(0.005, 1e-9 * abs(exp))


def score_tools(tools_used: list, required: list) -> bool:
    return set(required).issubset(set(tools_used))


def score_steps(steps: int, max_steps: int) -> bool:
    return steps <= max_steps


def score_task(task: dict, trace) -> dict:
    a = score_answer(trace.final, task["answer"])
    t = score_tools(trace.tools_used, task["required_tools"])
    s = score_steps(trace.steps, task["max_steps"])
    return {"answer": a, "tools": t, "steps": s, "passed": a and t and s and trace.error is None}
