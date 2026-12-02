# LLM Gateway: auto-routing, reliability and agent evals

A backend service that sits between apps and LLMs. It **routes** each request to a cheap or a strong model,
**logs** every call (model, tokens, latency, cost), **retries and falls back** when a provider fails, and ships with
an **agent eval harness** that tests whether routing is safe: the same exam is run under three policies
(always-cheap, always-strong, router) and compared on cost and pass rate.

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
  Exam[evals.run_exam] -->|26 tasks x 3 policies| Agent --> GW
  Exam --> Report[summary.md + cost-vs-pass chart]
```

## Results (run 1, real models on Groq)

Models: `openai/gpt-oss-20b` (cheap) and `openai/gpt-oss-120b` (strong). 26 tasks, one run, free-tier API.

| policy | pass rate | answer correct | tools correct | total cost (USD) |
|---|---|---|---|---|
| always-cheap | 73% | 96% | 73% | 0.0024 |
| always-strong | 88% | 100% | 88% | 0.0048 |
| **router** | **85%** | **100%** | **85%** | **0.0036** |

**Router vs always-strong: 24% lower cost, 3.8 points lower pass rate (one task out of 26).**

![cost vs pass rate](results_run1/cost_vs_pass_rate.png)

A task passes only if the answer is right, the required tools were used, and the step budget was respected.
Raw per-task output is in `results_run1/results.json`.

### Read these results with care (known limitations)
- **Single run, 26 tasks.** One task is about 3.8 points, so the router/strong gap is within noise.
- **The exam mostly measures tool discipline, not correctness.** 13 of the 14 failed tasks had the *correct final answer*;
  the model skipped a required tool because it already knew the fact (e.g. the Eiffel Tower's year). Only 1 failure was a wrong
  answer (the cheap model gave Everest's height from memory, 8,848 m, instead of the table's 8,849 m).
- **The router is partly tuned to this exam.** The task wording and the router's cue words were written together. The router sent
  4 of 12 hard tasks to the cheap model (no cue words) and 1 easy task to the strong model.
- **Savings are capped near 50% here:** the 120b model costs exactly 2x the 20b model per token on Groq.
- **Latency numbers are unreliable:** the free tier returned about 100 HTTP 429 (rate limit) responses; the gateway retried
  them all successfully, but retry waits are included in the measured latency.
- **One "always-strong" request fell back to the cheap model** after the strong model returned an unparseable tool call, so that
  policy was not perfectly strong. Fallback should be disabled when measuring.

## Quick start (no API key needed)
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -t .        # 30 tests
python -m evals.run_exam                         # offline simulated exam (mock provider) -> results/
uvicorn gateway.main:app --reload                # API on :8000, docs at /docs
```

## Run with real models
1. `cp .env.example .env` (on Windows: `copy .env.example .env`) and set `LLM_API_KEY` in `.env` only. `.env` is git-ignored.
2. Check the model prices on your provider's pricing page and update `PRICES_JSON`.
3. `python -m evals.run_exam --concurrency 1`

> The default `mock` provider replays scripted plans and makes the "cheap" model fail a fixed share of hard tasks.
> It proves the pipeline works; its numbers are **not** results.

## Design decisions
- **Router** (`gateway/router.py`): first-match rules: code present, multi-step cue words (`then`, `compare`, `round`...), or a long
  prompt go to the strong model; everything else goes to the cheap one. Every route logs its reason. It routes on the first user
  message only, so an agent keeps one route across all steps of a task.
- **Cost** = `prompt_tokens x input_price + completion_tokens x output_price` (prices per 1M tokens), using the provider's reported
  usage. Cache hits cost 0. A fallback call is billed to the model that actually answered.
- **Reliability** (`gateway/reliability.py`): retry timeouts, HTTP 429 and 5xx with exponential backoff and jitter, honour
  `Retry-After`; do not retry other 4xx errors; then fall back to the other model; if all fail, return 502 and log an error row.
  Errors from failed attempts are logged even when a fallback succeeds.
- **Native tool calling:** the agent uses the model API's function-calling format. An earlier version asked for hand-written JSON and
  the models' built-in tool format collided with it, causing 400 errors and silent fallbacks.
- **Cache:** exact-match, only for `temperature == 0`, bypassed during exams so policies are compared fairly.
- **Evals** (`evals/scorers.py`): separate scores for answer, required tools, and step budget.

## Roadmap
- [ ] Redesign the exam around private, made-up data so correct answers are impossible without tools.
- [ ] Disable fallback during exams; report latency only for requests with no retries.
- [ ] Grow to 50 tasks, keep a held-out set written after the router is frozen, run 3x and report the range.
- [ ] Smarter router: cheap-first with escalation, then show the before/after on the held-out set.
- [ ] PostgreSQL, Redis, API-key auth, dashboard, deployment.

## License
MIT
