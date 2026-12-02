import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  run_id TEXT,
  policy TEXT,
  route_reason TEXT,
  model TEXT,
  prompt_tokens INTEGER,
  completion_tokens INTEGER,
  latency_ms REAL,
  cost_usd REAL,
  status TEXT,
  error TEXT,
  cached INTEGER,
  attempts INTEGER,
  fallback_used INTEGER
)
"""


class RequestLog:
    """One row per gateway request: model, tokens, latency, cost, success or error."""

    def __init__(self, path: str = ":memory:"):
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute(SCHEMA)
            self._conn.commit()

    def log(self, **row) -> int:
        row.setdefault("ts", time.time())
        cols = ",".join(row)
        qs = ",".join("?" for _ in row)
        with self._lock:
            cur = self._conn.execute(f"INSERT INTO requests ({cols}) VALUES ({qs})", tuple(row.values()))
            self._conn.commit()
            return cur.lastrowid

    def rows(self, run_id: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM requests", ()
        if run_id:
            q, args = q + " WHERE run_id = ?", (run_id,)
        with self._lock:
            return [dict(r) for r in self._conn.execute(q + " ORDER BY id", args)]

    def summary(self, run_id: str | None = None) -> dict:
        rows = self.rows(run_id)
        n = len(rows)
        by_model: dict = {}
        for r in rows:
            m = by_model.setdefault(r["model"], {"requests": 0, "cost_usd": 0.0})
            m["requests"] += 1
            m["cost_usd"] += r["cost_usd"] or 0.0
        return {
            "requests": n,
            "errors": sum(r["status"] == "error" for r in rows),
            "cache_hits": sum(bool(r["cached"]) for r in rows),
            "fallbacks": sum(bool(r["fallback_used"]) for r in rows),
            "total_cost_usd": sum(r["cost_usd"] or 0.0 for r in rows),
            "avg_latency_ms": (sum(r["latency_ms"] or 0 for r in rows) / n) if n else 0.0,
            "by_model": by_model,
        }
