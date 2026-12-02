"""Settings loaded from environment (and a local .env file). No secrets in code."""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.split(" #")[0].strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


_load_dotenv()

# USD per 1M tokens: (input, output). Example numbers: check your provider's pricing page.
DEFAULT_PRICES = {
    "openai/gpt-oss-20b": (0.075, 0.30),
    "openai/gpt-oss-120b": (0.15, 0.60),
}


@dataclass(frozen=True)
class Settings:
    provider: str = "mock"
    base_url: str = "https://api.groq.com/openai/v1"
    api_key: str = ""
    cheap_model: str = "openai/gpt-oss-20b"
    strong_model: str = "openai/gpt-oss-120b"
    db_path: str = "gateway.db"
    cache_ttl: int = 300
    retries: int = 2
    base_delay: float = 0.2
    timeout: float = 30.0
    prices: dict = field(default_factory=lambda: dict(DEFAULT_PRICES))


def get_settings() -> Settings:
    prices = dict(DEFAULT_PRICES)
    if os.getenv("PRICES_JSON"):
        prices.update({k: tuple(v) for k, v in json.loads(os.environ["PRICES_JSON"]).items()})
    return Settings(
        provider=os.getenv("PROVIDER", "mock"),
        base_url=os.getenv("LLM_BASE_URL", Settings.base_url),
        api_key=os.getenv("LLM_API_KEY", ""),
        cheap_model=os.getenv("CHEAP_MODEL", Settings.cheap_model),
        strong_model=os.getenv("STRONG_MODEL", Settings.strong_model),
        db_path=os.getenv("DB_PATH", "gateway.db"),
        prices=prices,
    )
