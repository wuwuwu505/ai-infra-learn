import asyncio
import json
import time
from dataclasses import dataclass

import httpx
import numpy as np


@dataclass(frozen=True, slots=True)
class RequestMetrics:
    request_id: str
    num_tokens: int
    ttft_ms: float
    e2e_ms: float


@dataclass(frozen=True, slots=True)
class BenchmarkSummary:
    concurrency: int
    total_tokens: int
    total_elapsed_sec: float
    avg_ttft_ms: float
    p95_ttft_ms: float
    avg_e2e_ms: float
    p95_e2e_ms: float
    throughput_tps: float


async def send_streaming_request(
    client: httpx.AsyncClient,
    url: str,
    request_id: str,
    max_tokens: int,
    token_delay_ms: float,
) -> RequestMetrics:
    req_start = time.perf_counter()
    payload = {
        "request_id": request_id,
        "prompt": f"prompt-{request_id}",
        "max_tokens": max_tokens,
        "token_delay_ms": token_delay_ms,
    }
    num_tokens = 0
    ttft_ms: float | None = None

    async with client.stream("POST", url, json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            chunk = json.loads(line.removeprefix("data: "))
            if chunk["request_id"] != request_id:
                raise RuntimeError(f"Mismatching request_id: {chunk['request_id']}")
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - req_start) * 1000.0
            num_tokens += 1

    if ttft_ms is None or num_tokens == 0:
        raise RuntimeError(f"No Tokens received for {request_id}")

    e2e_ms = (time.perf_counter() - req_start) * 1000.0
    return RequestMetrics(
        request_id=request_id,
        num_tokens=num_tokens,
        ttft_ms=ttft_ms,
        e2e_ms=e2e_ms,
    )


async def run_load_test(
    url: str = "http://127.0.0.1:8000/v1/generate",
    concurrency: int = 20,
    max_tokens: int = 10,
    token_delay_ms: float = 50.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> BenchmarkSummary:
    if concurrency <= 0 or max_tokens <= 0 or token_delay_ms < 0:
        raise ValueError(
            "concurrency and max_tokens must be > 0, token_delay_ms must be >= 0"
        )

    async with httpx.AsyncClient(
        transport=transport,
        timeout=30.0,
        trust_env=False,
    ) as client:
        tasks = [
            send_streaming_request(
                client=client,
                url=url,
                request_id=f"req-{i}",
                max_tokens=max_tokens,
                token_delay_ms=token_delay_ms,
            )
            for i in range(concurrency)
        ]
        total_start = time.perf_counter()
        metrics: list[RequestMetrics] = await asyncio.gather(*tasks)
        total_elapsed = time.perf_counter() - total_start

    ttfts = [m.ttft_ms for m in metrics]
    e2es = [m.e2e_ms for m in metrics]
    total_tokens = sum(m.num_tokens for m in metrics)

    return BenchmarkSummary(
        concurrency=concurrency,
        total_tokens=total_tokens,
        total_elapsed_sec=total_elapsed,
        avg_ttft_ms=float(np.mean(ttfts)),
        p95_ttft_ms=float(np.percentile(ttfts, 95)),
        avg_e2e_ms=float(np.mean(e2es)),
        p95_e2e_ms=float(np.percentile(e2es, 95)),
        throughput_tps=total_tokens / total_elapsed,
    )


def main() -> None:
    summary = asyncio.run(run_load_test())

    print(
        f"concurrency={summary.concurrency} | total_tokens={summary.total_tokens} | "
        f"wall={summary.total_elapsed_sec:.3f}s\n"
        f"TTFT avg={summary.avg_ttft_ms:.1f}ms p95={summary.p95_ttft_ms:.1f}ms | "
        f"E2E avg={summary.avg_e2e_ms:.1f}ms p95={summary.p95_e2e_ms:.1f}ms\n"
        f"throughput={summary.throughput_tps:.1f} tokens/s"
    )


if __name__ == "__main__":
    main()
