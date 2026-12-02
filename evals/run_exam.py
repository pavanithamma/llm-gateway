"""Run the fixed exam under several routing policies and compare cost vs pass rate.

  python -m evals.run_exam                                  # all 3 policies, in-process
  python -m evals.run_exam --policies strong,router --max-drop 10   # CI gate
"""
import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from agent.agent import run_task
from gateway.config import get_settings
from gateway.service import build_gateway

from . import report
from .scorers import score_task

DEFAULT_TASKS = Path(__file__).resolve().parent / "tasks.json"


async def run_policy(gateway, policy, tasks, run_id, concurrency):
    sem = asyncio.Semaphore(concurrency)

    async def chat(messages, tools=None):
        return await gateway.chat(messages, policy=policy, use_cache=False, run_id=run_id, tools=tools)

    async def one(task):
        async with sem:
            trace = await run_task(chat, task["question"])
        return {"id": task["id"], "difficulty": task["difficulty"], "expected": task["answer"],
                **asdict(trace), "scores": score_task(task, trace)}

    return await asyncio.gather(*[one(t) for t in tasks])


async def main_async(args) -> int:
    settings = get_settings()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gateway = build_gateway(settings, db_path=str(out / "exam.db"))
    tasks = json.loads(Path(args.tasks).read_text())
    stamp = time.strftime("%Y%m%d-%H%M%S")

    results = {}
    for policy in args.policies.split(","):
        print(f"running policy={policy} on {len(tasks)} tasks ...", flush=True)
        results[policy] = await run_policy(gateway, policy, tasks, f"{stamp}-{policy}", args.concurrency)

    summary = report.summarize(results, settings.strong_model)
    mis = report.misroutes(results, settings.strong_model)
    mock = settings.provider == "mock"
    md = report.to_markdown(summary, mis, mock)
    (out / "results.json").write_text(json.dumps({"summary": summary, "misroutes": mis, "results": results}, indent=1))
    (out / "summary.md").write_text(md)
    charted = report.make_chart(summary, out / "cost_vs_pass_rate.png")
    print(md)
    print(f"wrote {out}/results.json, summary.md" + (", cost_vs_pass_rate.png" if charted else ""))

    cmp_ = report.comparison(summary)
    if args.max_drop is not None and cmp_ and cmp_[1] > args.max_drop:
        print(f"FAIL: router pass rate is {cmp_[1]:.1f} points below always-strong (limit {args.max_drop})")
        return 1
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policies", default="cheap,strong,router")
    p.add_argument("--tasks", default=str(DEFAULT_TASKS))
    p.add_argument("--out", default="results")
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--max-drop", type=float, default=None, help="fail if router is this many points below strong")
    sys.exit(asyncio.run(main_async(p.parse_args())))


if __name__ == "__main__":
    main()
