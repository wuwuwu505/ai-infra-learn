import logging
from types import GeneratorType

import pytest

from week01.day02.backend_registry import (
    InferenceBackend,
    InferRequest,
    MockAscendBackend,
    MockCPUBackend,
    create_backend,
    list_backends,
    register_backend,
)


def test_default_backends_registered_and_created() -> None:
    backends = list_backends()
    assert "cpu" in backends
    assert "ascend" in backends

    cpu = create_backend("cpu")
    assert isinstance(cpu, MockCPUBackend)

    ascend = create_backend("ascend", device_id=1)
    assert isinstance(ascend, MockAscendBackend)
    assert "npu:1" in ascend.device_info()


def test_instantiate_abstract_backend_raises() -> None:
    with pytest.raises(TypeError):
        InferenceBackend()


def test_register_non_subclass_raises() -> None:
    with pytest.raises(TypeError):

        @register_backend("bad")
        class NotBackend:
            pass


def test_register_duplicate_name_raises() -> None:
    with pytest.raises(ValueError):
        register_backend("cpu")(MockCPUBackend)


def test_create_unknown_backend_raises() -> None:
    with pytest.raises(KeyError) as exc_info:
        create_backend("unknown")
    assert "cpu" in str(exc_info.value)


def test_infer_request_invalid_max_tokens_raises() -> None:
    for bad_max_tokens in (0, -1):
        with pytest.raises(ValueError):
            InferRequest(request_id=1, prompt="hi", max_tokens=bad_max_tokens)


def test_generate_stream_complete() -> None:
    ir = InferRequest(request_id=1, prompt="hello", max_tokens=5)

    for backend_name in ("cpu", "ascend"):
        backend = create_backend(backend_name)
        chunks = list(backend.generate_stream(ir))

        assert len(chunks) == ir.max_tokens

        for i, chunk in enumerate(chunks):
            assert chunk.request_id == ir.request_id
            assert chunk.token_index == i
            assert chunk.token

            if i == ir.max_tokens - 1:
                assert chunk.is_finished is True
            else:
                assert chunk.is_finished is False


def test_stream_is_lazy_generator() -> None:
    req = InferRequest(request_id=1, prompt="hi", max_tokens=3)

    for backend_name in ("cpu", "ascend"):
        backend = create_backend(backend_name)
        stream = backend.generate_stream(req)

        assert isinstance(stream, GeneratorType)

        first = next(stream)
        assert first.token_index == 0
        assert first.is_finished is False

        assert stream.gi_frame is not None


def test_generate_stream_logs_request_id(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    req = InferRequest(request_id=1, prompt="hello", max_tokens=2)

    for backend_name in ("cpu", "ascend"):
        caplog.clear()
        backend = create_backend(backend_name)

        _ = list(backend.generate_stream(req))

        assert str(req.request_id) in caplog.text
