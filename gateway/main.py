"""FastAPI wrapper. Run: uvicorn gateway.main:app --reload"""
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .service import GatewayError, build_gateway

app = FastAPI(title="LLM Gateway", version="0.1.0")
gateway = build_gateway()


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    policy: Literal["router", "cheap", "strong"] = "router"
    temperature: float = Field(0.0, ge=0, le=2)
    cache: bool = True
    run_id: str | None = None
    tools: list[dict] | None = None


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/v1/chat")
async def chat(req: ChatRequest):
    try:
        return await gateway.chat([m.model_dump(exclude_none=True) for m in req.messages], req.policy,
                                  req.temperature, req.cache, req.run_id, req.tools)
    except GatewayError as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/v1/stats")
async def stats(run_id: str | None = None):
    return gateway.log.summary(run_id)
