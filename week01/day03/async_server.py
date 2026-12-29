import asyncio
import json
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    request_id: str
    prompt: str
    max_tokens: int = Field(default=10, gt=0, le=512)
    token_delay_ms: float = Field(default=50.0, ge=0.0, le=5000.0)


async def _token_event_stream(req: GenerateRequest) -> AsyncIterator[str]:
    for i in range(req.max_tokens):
        if req.token_delay_ms > 0:
            await asyncio.sleep(req.token_delay_ms / 1000.0)

        payload = {
            "request_id": req.request_id,
            "token_index": i,
            "token": f"tok-{i}",
            "is_finished": i == req.max_tokens - 1,
        }

        yield f"data: {json.dumps(payload)}\n\n"


app = FastAPI(title="Mock Async Inference Server")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/generate")
async def generate(req: GenerateRequest) -> StreamingResponse:
    return StreamingResponse(_token_event_stream(req), media_type="text/event-stream")
