"""Provider adapters. Every provider exposes: async complete(model, messages, temperature, timeout, tools)."""
from dataclasses import dataclass, field


class ProviderError(Exception):
    """retryable=True for timeouts, 429 and 5xx. retryable=False for bad requests / auth."""

    def __init__(self, message: str, retryable: bool = True, status: int | None = None, retry_after: float = 0.0):
        super().__init__(message)
        self.retryable, self.status, self.retry_after = retryable, status, retry_after


@dataclass
class Completion:
    content: str
    prompt_tokens: int
    completion_tokens: int
    tool_calls: list = field(default_factory=list)  # [{"id": str, "name": str, "arguments": json-string}]


def parse_chat_response(data: dict) -> Completion:
    """Turn an OpenAI-compatible /chat/completions JSON body into a Completion (pure function, easy to test)."""
    msg = data["choices"][0]["message"]
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {})
        calls.append({
            "id": tc.get("id", ""),
            "name": str(fn.get("name", "")).split(".")[-1],  # some models emit 'functions.calculator'
            "arguments": fn.get("arguments") or "{}",
        })
    usage = data.get("usage") or {}
    return Completion(content=msg.get("content") or "", prompt_tokens=usage.get("prompt_tokens", 0),
                      completion_tokens=usage.get("completion_tokens", 0), tool_calls=calls)


class OpenAICompatProvider:
    """Works with Groq, OpenAI, Together, OpenRouter... anything exposing /chat/completions."""

    def __init__(self, base_url: str, api_key: str, client=None):
        import httpx  # imported lazily so the mock path needs no dependencies

        self._httpx = httpx
        self.client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"), headers={"Authorization": f"Bearer {api_key}"}
        )

    async def complete(self, model, messages, temperature=0.0, timeout=30.0, tools=None) -> Completion:
        httpx = self._httpx
        payload = {"model": model, "messages": messages, "temperature": temperature}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        try:
            r = await self.client.post("/chat/completions", json=payload, timeout=timeout)
        except httpx.TimeoutException as e:
            raise ProviderError(f"timeout calling {model}", retryable=True) from e
        except httpx.TransportError as e:
            raise ProviderError(f"network error: {e}", retryable=True) from e

        if r.status_code == 429 or r.status_code >= 500:
            try:
                retry_after = float(r.headers.get("retry-after", 0) or 0)
            except ValueError:
                retry_after = 0.0
            raise ProviderError(f"HTTP {r.status_code}", retryable=True, status=r.status_code, retry_after=retry_after)
        if r.status_code >= 400:
            raise ProviderError(f"HTTP {r.status_code}: {r.text[:300]}", retryable=False, status=r.status_code)
        return parse_chat_response(r.json())
