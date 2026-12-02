# LLM Gateway: auto-routing, reliability and agent evals

A backend service that sits between apps and LLMs. It **routes** each request to a cheap or strong model,
**logs** every call (model, tokens, latency, cost), **retries and falls back** when a provider fails,
and ships with an **agent eval harness** that proves whether routing is safe: same exam, three policies,
cost vs pass rate.

```mermaid
flowchart LR
  App[App / Agent] -->|POST /v1/chat| GW[Gateway]
  GW --> R{Router rules}
  R -->|easy| C[Cheap model]
  R -->|hard| S[Strong model]
  GW --> Cache[(TTL cache)]
  GW --> Rel[Retry + backoff + fallback]
  Rel --> C & S
  GW --> DB[(SQLite request log)]
  Exam[evals.run_exam] -->|20-50 tasks x 3 policies| Agent --> GW
  Exam --> Report[summary.md + cost-vs-pass chart]
```

## Quick start (no API key needed)
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -t .      # 26 tests
python -m evals.run_exam                       # simulated exam -> results/
uvicorn gateway.main:app --reload              # API on :8000
curl -s localhost:8000/v1/chat -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 2+2?"}],"policy":"router"}'
curl -s localhost:8000/v1/stats
```

## Run it with REAL models (this is what produces resume numbers)
1. Get a free Groq key. `cp .env.example .env`, then set `PROVIDER=openai_compat` and `LLM_API_KEY=...`
2. **Verify prices** for your two models on the provider's pricing page and set `PRICES_JSON` in `.env`.
3. `python -m evals.run_exam --concurrency 1` (free tiers rate-limit; the retry logic will be exercised for real).
4. Read `results/summary.md`, then inspect **failures** in `results/results.json` before trusting any number.

> The default `mock` provider **replays scripted plans** and is configured to make the cheap model fail 60% of
> hard tasks. It proves the plumbing works. Its numbers are NOT results. Quote only real-model runs.

## Design decisions (be ready to explain these)
- **Router** (`gateway/router.py`): first-match rules: code present → strong; multi-step cue words (`then`, `compare`,
  `round`...) → strong; prompt > 200 chars → strong; else cheap. Every route logs its *reason*.
  It routes on the first user message only, so an agent keeps one route across all steps of a task.
- **Known weakness, on purpose:** keyword rules miss hard tasks with no cue words (see the "misrouted" line in the
  report) and over-escalate easy ones that contain a cue. That gap is the story: the evals *measure* it.
  Next step: add a classifier or confidence-based escalation and show the eval improves.
- **Cost** = `prompt_tokens × input_price + completion_tokens × output_price` (per 1M tokens), from the provider's
  reported usage. Cache hits cost 0. Fallback calls are billed to the model that actually answered.
- **Reliability** (`gateway/reliability.py`): retry on timeout / 429 / 5xx with exponential backoff + jitter, honour
  `Retry-After`; don't retry 4xx auth/validation errors; after retries, fall back to the other tier; if everything
  fails return 502 and log an error row.
- **Cache**: exact-match, only when `temperature == 0`, bypassed by the exam (`use_cache=False`) so policies are compared fairly.
- **Evals** (`evals/scorers.py`): a task passes only if the **answer** is right, the **required tools** were used, and
  it finished within the **step budget**. Separate columns show *why* a policy fails.
- **Why not LiteLLM/Portkey?** Built the core to understand it. The differentiator is evals that show routing is safe.

## What to do next
- [ ] Run real-model exam; fill the resume line with *your* numbers (below).
- [ ] Grow the task set from 26 to 50 (each task is ~4 points of pass rate at 26: small samples are noisy; run 3x).
- [ ] Replace the demo `lookup` KB with a real tool (search API / wiki). Add more distinct failure types.
- [ ] Improve the router, re-run, show the delta. Log it in this README.
- [ ] SQLite → PostgreSQL, in-memory cache → Redis, deploy (AWS: set a zero-spend budget alert FIRST), add live link.
- [ ] Add an architecture screenshot + results chart (`results/cost_vs_pass_rate.png`) to the repo.

## Resume line (fill X and Y from `results/summary.md`)
> Built an LLM gateway with auto-routing, fallback and cost tracking; auto-routing cut LLM cost by **X%** while
> keeping agent eval pass rate within **Y points** of always using the strongest model.
