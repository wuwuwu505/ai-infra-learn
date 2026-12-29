import asyncio
import json

import httpx
import pytest

from week01.day03.async_benchmark import run_load_test
from week01.day03.async_server import app


def test_health_endpoint() -> None:
    async def _run() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            trust_env=False,
        ) as client:
            return await client.get("/health")

    resp = asyncio.run(_run())
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@pytest.mark.parametrize("bad_max_tokens", [0, -5, 513])
def test_generate_invalid_request_returns_422(bad_max_tokens: int) -> None:
    async def _run() -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            trust_env=False,
        ) as client:
            return await client.post(
                "/v1/generate",
                json={
                    "request_id": "req-bad",
                    "prompt": "hi",
                    "max_tokens": bad_max_tokens,
                    "token_delay_ms": 0.0,
                },
            )

    resp = asyncio.run(_run())
    assert resp.status_code == 422


def test_generate_stream_order_and_finish_flag() -> None:
    async def _run() -> tuple[int, list[dict[str, object]]]:
        chunks: list[dict[str, object]] = []
        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
                trust_env=False,
            ) as client,
            client.stream(
                "POST",
                "/v1/generate",
                json={
                    "request_id": "req-stream",
                    "prompt": "hello",
                    "max_tokens": 4,
                    "token_delay_ms": 0.0,
                },
            ) as resp,
        ):
            status_code = resp.status_code
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                chunks.append(json.loads(line.removeprefix("data: ")))
        return status_code, chunks

    status_code, chunks = asyncio.run(_run())
    assert status_code == 200
    assert len(chunks) == 4
    assert [c["token_index"] for c in chunks] == [0, 1, 2, 3]
    assert [c["token"] for c in chunks] == ["tok-0", "tok-1", "tok-2", "tok-3"]
    assert all(c["request_id"] == "req-stream" for c in chunks)
    assert [c["is_finished"] for c in chunks] == [False, False, False, True]


@pytest.mark.parametrize(
    ("concurrency", "max_tokens", "token_delay_ms"),
    [(0, 5, 0.0), (-1, 5, 0.0), (5, 0, 0.0), (5, 5, -1.0)],
)
def test_run_load_test_invalid_args_raise(
    concurrency: int, max_tokens: int, token_delay_ms: float
) -> None:
    with pytest.raises(ValueError):
        asyncio.run(
            run_load_test(
                url="http://test/v1/generate",
                concurrency=concurrency,
                max_tokens=max_tokens,
                token_delay_ms=token_delay_ms,
                transport=httpx.ASGITransport(app=app),
            )
        )


def test_run_load_test_concurrent_in_memory() -> None:
    summary = asyncio.run(
        run_load_test(
            url="http://test/v1/generate",
            concurrency=10,
            max_tokens=5,
            token_delay_ms=30.0,
            transport=httpx.ASGITransport(app=app),
        )
    )

    assert summary.concurrency == 10
    assert summary.total_tokens == 50
    assert summary.avg_ttft_ms > 0
    assert summary.avg_ttft_ms < summary.avg_e2e_ms
    assert summary.p95_ttft_ms > 0
    assert summary.p95_e2e_ms >= summary.avg_ttft_ms
    assert summary.throughput_tps > 0
    assert summary.total_elapsed_sec < 0.6
