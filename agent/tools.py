"""Agent tools: a safe calculator and a small lookup table (demo data; swap in a real search/API)."""
import ast
import operator as op
import re

_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    try:
        value = _eval(ast.parse(str(expression).strip(), mode="eval").body)
    except Exception as e:  # never let a bad tool call crash the agent
        return f"Error: {e}"
    return format(value, ".10g") if isinstance(value, float) else str(value)


KB = {
    "capital of australia": "Canberra",
    "capital of japan": "Tokyo",
    "year of first moon landing": "1969",
    "atomic number of gold": "79",
    "atomic number of iron": "26",
    "height of mount fuji in meters": "3776",
    "height of mount everest in meters": "8849",
    "height of k2 in meters": "8611",
    "number of human chromosomes": "46",
    "year eiffel tower completed": "1889",
    "boiling point of water in celsius": "100",
    "height of burj khalifa in meters": "828",
    "height of eiffel tower in meters": "330",
    "height of statue of liberty in meters": "93",
    "average distance from earth to moon in km": "384400",
    "speed of light in km per second": "299792",
    "earth circumference in km": "40075",
    "year world war ii ended": "1945",
    "days in a leap year": "366",
}
_STOP = {"of", "the", "in", "a", "an", "to", "is", "what", "how", "for"}


def _tokens(s: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in _STOP}


def lookup(topic: str) -> str:
    q = _tokens(topic)
    best, score = None, 0.0
    for key in KB:
        k = _tokens(key)
        j = len(q & k) / len(q | k) if q | k else 0
        if j > score:
            best, score = key, j
    return KB[best] if best and score >= 0.5 else "No match found. Try different words."


TOOLS = {"calculator": calculator, "lookup": lookup}

# Native function-calling specs (OpenAI-compatible format) sent to the model with each request.
TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression. Supports + - * / // % ** parentheses and round(), abs(), min(), max().",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "lookup",
        "description": "Look up a stored fact by a short topic, e.g. 'height of Mount Everest in meters'.",
        "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]}}},
]
