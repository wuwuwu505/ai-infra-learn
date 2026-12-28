import pytest

from week01.day03.shm_benchmark import benchmark_queue_ipc, benchmark_shm_ipc


@pytest.mark.parametrize(
    ("num_elements", "num_rounds"), [(0, 5), (-1, 5), (10, 0), (10, -1)]
)
def test_invalid_args_raise(num_elements: int, num_rounds: int) -> None:
    with pytest.raises(ValueError):
        benchmark_queue_ipc(num_elements, num_rounds)
    with pytest.raises(ValueError):
        benchmark_shm_ipc(num_elements, num_rounds)


def test_queue_ipc_small_payload() -> None:
    q_result = benchmark_queue_ipc(num_elements=1024, num_rounds=3)

    assert q_result.mode == "queue"
    assert q_result.num_rounds == 3
    assert q_result.checksum_ok is True
    assert q_result.total_elapsed_sec > 0
    assert q_result.avg_ms > 0


def test_shm_ipc_small_payload() -> None:
    s_result = benchmark_shm_ipc(num_elements=1024, num_rounds=3)

    assert s_result.mode == "shared_memory"
    assert s_result.num_rounds == 3
    assert s_result.checksum_ok is True
    assert s_result.total_elapsed_sec > 0
    assert s_result.avg_ms > 0


@pytest.mark.parametrize("num_elements, num_rounds", [(4_194_304, 3)])
def test_shm_faster_than_queue_on_large_payload(
    num_elements: int, num_rounds: int
) -> None:
    q_result = benchmark_queue_ipc(num_elements, num_rounds)
    s_result = benchmark_shm_ipc(num_elements, num_rounds)

    assert q_result.checksum_ok is True
    assert s_result.checksum_ok is True
    assert q_result.avg_ms > s_result.avg_ms
