import pytest

from week01.day03.gil_benchmark import (
    cpu_task,
    io_task,
    run_all_benchmarks,
    run_processes,
    run_serial,
    run_threads,
)


def test_cpu_task_correctness() -> None:
    assert cpu_task(0) == 0
    assert cpu_task(1) == 0
    assert cpu_task(10) == 45


@pytest.mark.parametrize("bad_workers", [0, -1])
def test_invalid_num_workers_raises(bad_workers: int) -> None:
    cpu_n = 10_000_000
    io_delay = 1
    tasks = (cpu_task, (cpu_n,), bad_workers)
    with pytest.raises(ValueError):
        run_serial(*tasks)
    with pytest.raises(ValueError):
        run_threads(*tasks)
    with pytest.raises(ValueError):
        run_processes(*tasks, "fork")
    with pytest.raises(ValueError):
        run_all_benchmarks(bad_workers, cpu_n, io_delay)


def test_invalid_start_method_raises() -> None:
    with pytest.raises(ValueError):
        run_processes(cpu_task, (10,), 2, start_method="invalid")  # type: ignore[arg-type]


def test_run_all_benchmarks_structure() -> None:
    results = run_all_benchmarks(num_workers=2, cpu_n=50_000, io_delay=0.05)
    assert len(results) == 8
    expected = {
        (task, mode)
        for task in ("cpu", "io")
        for mode in ("serial", "thread", "process_fork", "process_spawn")
    }
    actual = {(r.task_name, r.mode) for r in results}
    assert actual == expected
    assert all(r.num_workers == 2 and r.elapsed_sec > 0 for r in results)


def test_io_thread_faster_than_serial() -> None:
    elapsed_serial = run_serial(io_task, (0.08,), 4)
    elapsed_threads = run_threads(io_task, (0.08,), 4)
    assert elapsed_threads < elapsed_serial * 0.6
