import math
import multiprocessing as mp
import time
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class IPCResult:
    mode: str
    size_mb: float
    num_rounds: int
    total_elapsed_sec: float
    avg_ms: float
    checksum_ok: bool


def _queue_worker(req_q: Any, res_q: Any) -> None:
    while True:
        arr = req_q.get()
        if arr is None:
            break
        total = float(arr.sum(dtype=np.float64))
        res_q.put(total)


def _shm_worker(
    shm_name: str, shape: tuple[int, ...], dtype_name: str, req_q: Any, res_q: Any
) -> None:
    shm = SharedMemory(name=shm_name)
    view = np.ndarray(shape, dtype=np.dtype(dtype_name), buffer=shm.buf)
    try:
        while True:
            msg = req_q.get()
            if msg is None:
                break
            total = float(view.sum(dtype=np.float64))
            res_q.put(total)
    finally:
        del view
        shm.close()


def benchmark_queue_ipc(
    num_elements: int = 16_777_216, num_rounds: int = 5
) -> IPCResult:
    if num_elements <= 0 or num_rounds <= 0:
        raise ValueError("num_elements and num_rounds must be positive")

    arr = np.ones(num_elements, dtype=np.float32)
    checksum_ok = True
    ctx = mp.get_context("spawn")
    req_q = ctx.Queue()
    res_q = ctx.Queue()

    p = ctx.Process(target=_queue_worker, args=(req_q, res_q))
    p.start()

    start = time.perf_counter()

    try:
        for i in range(num_rounds):
            arr[0] = float(i)
            req_q.put(arr)
            got = res_q.get()
            expected = (num_elements - 1) + float(i)
            if not math.isclose(got, expected, rel_tol=1e-6):
                checksum_ok = False

        elapsed = time.perf_counter() - start
        avg_ms = (elapsed / num_rounds) * 1000

    finally:
        req_q.put(None)
        p.join()

    result = IPCResult(
        "queue",
        (num_elements * np.dtype(np.float32).itemsize) / (1024 * 1024),
        num_rounds,
        elapsed,
        avg_ms,
        checksum_ok,
    )

    return result


def benchmark_shm_ipc(num_elements: int = 16_777_216, num_rounds: int = 5) -> IPCResult:
    if num_elements <= 0 or num_rounds <= 0:
        raise ValueError("num_elements and num_rounds must be positive")

    nbytes = num_elements * np.dtype(np.float32).itemsize
    size_mb = nbytes / (1024 * 1024)
    shm = SharedMemory(create=True, size=nbytes)

    shm_arr: np.ndarray | None = None
    req_q: Any = None
    p: Any = None

    try:
        checksum_ok = True
        shm_arr = np.ndarray((num_elements,), dtype=np.float32, buffer=shm.buf)
        shm_arr[:] = 1.0

        ctx = mp.get_context("spawn")
        req_q = ctx.Queue()
        res_q = ctx.Queue()

        p = ctx.Process(
            target=_shm_worker, args=(shm.name, shm_arr.shape, "float32", req_q, res_q)
        )
        p.start()

        start = time.perf_counter()

        for i in range(num_rounds):
            shm_arr[0] = float(i)
            req_q.put("go")
            got = res_q.get()
            expected = (num_elements - 1) + float(i)
            if not math.isclose(got, expected, rel_tol=1e-6):
                checksum_ok = False

        elapsed = time.perf_counter() - start
        avg_ms = (elapsed / num_rounds) * 1000

    finally:
        if p is not None and req_q is not None:
            req_q.put(None)
            p.join()
        shm_arr = None
        shm.close()
        shm.unlink()

    results = IPCResult(
        "shared_memory", size_mb, num_rounds, elapsed, avg_ms, checksum_ok
    )

    return results


def main() -> None:
    q_res = benchmark_queue_ipc()
    s_res = benchmark_shm_ipc()
    for r in (q_res, s_res):
        print(
            f"mode: {r.mode:<14} | size: {r.size_mb:>5.1f} MB | "
            f"total: {r.total_elapsed_sec:>7.4f}s | avg: {r.avg_ms:>8.2f} ms | "
            f"ok: {r.checksum_ok}"
        )
    print(f"speedup: {q_res.avg_ms / s_res.avg_ms:.2f}x")


if __name__ == "__main__":
    main()
