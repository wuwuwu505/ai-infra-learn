import multiprocessing as mp
import time
from collections.abc import Callable
from dataclasses import dataclass
from threading import Thread
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    task_name: str
    mode: str
    num_workers: int
    elapsed_sec: float


def cpu_task(n: int) -> int:
    total = 0
    for i in range(n):
        total += i
    return total


def io_task(delay_sec: float) -> None:
    time.sleep(delay_sec)


def _validate_num_workers(num_workers: int) -> None:
    if num_workers <= 0:
        raise ValueError("num_workers must > 0")


def run_serial(
    func: Callable[..., Any], args: tuple[Any, ...], num_workers: int
) -> float:
    _validate_num_workers(num_workers)
    start = time.perf_counter()
    for _ in range(num_workers):
        func(*args)
    return time.perf_counter() - start


def run_threads(
    func: Callable[..., Any], args: tuple[Any, ...], num_workers: int
) -> float:
    _validate_num_workers(num_workers)
    workers: list[Thread] = [Thread(target=func, args=args) for _ in range(num_workers)]
    start = time.perf_counter()
    for t in workers:
        t.start()
    for t in workers:
        t.join()

    return time.perf_counter() - start


def run_processes(
    func: Callable[..., Any],
    args: tuple[Any, ...],
    num_workers: int,
    start_method: Literal["fork", "spawn"] = "spawn",
) -> float:
    _validate_num_workers(num_workers)
    if start_method not in ["fork", "spawn"]:
        raise ValueError("start_method must be 'fork' or 'spawn'")
    if start_method == "fork":
        ctx = mp.get_context("fork")
    elif start_method == "spawn":
        ctx = mp.get_context("spawn")
    else:
        raise ValueError("start_method must be 'fork' or 'spawn'")
    workers = [ctx.Process(target=func, args=args) for _ in range(num_workers)]
    start = time.perf_counter()
    for p in workers:
        p.start()
    for p in workers:
        p.join()
    return time.perf_counter() - start


def run_all_benchmarks(
    num_workers: int = 4, cpu_n: int = 20_000_000, io_delay: float = 0.5
) -> list[BenchmarkResult]:
    _validate_num_workers(num_workers)

    results: list[BenchmarkResult] = []

    tasks: list[tuple[str, Callable[..., Any], tuple[Any, ...]]] = [
        ("cpu", cpu_task, (cpu_n,)),
        ("io", io_task, (io_delay,)),
    ]

    for task_name, func, args in tasks:
        elapsed = run_serial(func, args, num_workers)
        results.append(BenchmarkResult(task_name, "serial", num_workers, elapsed))

        elapsed = run_threads(func, args, num_workers)
        results.append(BenchmarkResult(task_name, "thread", num_workers, elapsed))

        elapsed = run_processes(func, args, num_workers, "fork")
        results.append(BenchmarkResult(task_name, "process_fork", num_workers, elapsed))

        elapsed = run_processes(func, args, num_workers, "spawn")
        results.append(
            BenchmarkResult(task_name, "process_spawn", num_workers, elapsed)
        )

    return results


def main() -> None:
    results = run_all_benchmarks()
    print(
        "--------------------------------------BenchmarkResults--------------------------------------"
    )
    for r in results:
        print(
            f"task_name: {r.task_name:<4} | mode: {r.mode:<14} | num_workers: {r.num_workers} | elapsed_sec: {r.elapsed_sec:>8.4f}s"
        )
    print(
        "--------------------------------------BenchmarkResults--------------------------------------"
    )


if __name__ == "__main__":
    main()
