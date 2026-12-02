"""Turn raw exam results into a summary table, a misroute analysis and a cost-vs-pass-rate chart."""
from pathlib import Path


def summarize(results: dict, strong_model: str) -> dict:
    out = {}
    for policy, rows in results.items():
        n = len(rows)
        calls = sum(r["steps"] for r in rows)
        strong_calls = sum(m == strong_model for r in rows for m in r["models"])
        out[policy] = {
            "tasks": n,
            "pass_rate": sum(r["scores"]["passed"] for r in rows) / n,
            "answer_acc": sum(r["scores"]["answer"] for r in rows) / n,
            "tool_acc": sum(r["scores"]["tools"] for r in rows) / n,
            "step_acc": sum(r["scores"]["steps"] for r in rows) / n,
            "total_cost_usd": sum(r["cost_usd"] for r in rows),
            "avg_latency_ms": sum(r["latency_ms"] for r in rows) / n,
            "strong_call_share": strong_calls / calls if calls else 0.0,
        }
    return out


def misroutes(results: dict, strong_model: str) -> dict:
    """Under the router policy: hard tasks sent to the cheap model, and easy tasks sent to the strong model."""
    rows = results.get("router", [])
    under = [r["id"] for r in rows if r["difficulty"] == "hard" and r["models"] and r["models"][0] != strong_model]
    over = [r["id"] for r in rows if r["difficulty"] == "easy" and r["models"] and r["models"][0] == strong_model]
    return {"hard_sent_to_cheap": under, "easy_sent_to_strong": over}


def comparison(summary: dict):
    if "router" in summary and "strong" in summary and summary["strong"]["total_cost_usd"] > 0:
        s, r = summary["strong"], summary["router"]
        return (1 - r["total_cost_usd"] / s["total_cost_usd"]) * 100, (s["pass_rate"] - r["pass_rate"]) * 100
    return None


def to_markdown(summary: dict, mis: dict, mock: bool) -> str:
    lines = []
    if mock:
        lines += ["> **SIMULATED RUN (mock provider).** Proves the pipeline works. Do NOT quote these numbers on a resume.", ""]
    lines += ["| policy | pass rate | answer | tools | steps | total cost ($) | avg latency (ms) | strong-call share |",
              "|---|---|---|---|---|---|---|---|"]
    for p, s in summary.items():
        lines.append(f"| {p} | {s['pass_rate']:.0%} | {s['answer_acc']:.0%} | {s['tool_acc']:.0%} | {s['step_acc']:.0%} | "
                     f"{s['total_cost_usd']:.6f} | {s['avg_latency_ms']:.0f} | {s['strong_call_share']:.0%} |")
    cmp_ = comparison(summary)
    if cmp_:
        lines += ["", f"**Router vs always-strong:** cost reduced by **{cmp_[0]:.1f}%**, "
                      f"pass rate lower by **{cmp_[1]:.1f} points** (negative = router was better)."]
    if "router" in summary:
        lines += ["", f"Misrouted hard tasks (sent to cheap): {mis['hard_sent_to_cheap'] or 'none'}",
                  f"Over-escalated easy tasks (sent to strong): {mis['easy_sent_to_strong'] or 'none'}"]
    return "\n".join(lines) + "\n"


def make_chart(summary: dict, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(6, 4))
    for p, s in summary.items():
        ax.scatter(s["total_cost_usd"], s["pass_rate"] * 100, s=90)
        ax.annotate(p, (s["total_cost_usd"], s["pass_rate"] * 100), textcoords="offset points", xytext=(6, 6))
    ax.set_xlabel("Total cost for the exam (USD)")
    ax.set_ylabel("Agent pass rate (%)")
    ax.set_title("Cost vs pass rate by routing policy")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return True
