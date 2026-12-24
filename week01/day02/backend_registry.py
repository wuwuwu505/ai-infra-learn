import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, TypeVar

from typing_extensions import override

T = TypeVar("T", bound="InferenceBackend")

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class InferRequest:
    request_id: int
    prompt: str
    max_tokens: int

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be greater than 0")


@dataclass(frozen=True, slots=True)
class TokenChunk:
    request_id: int
    token_index: int
    token: str
    is_finished: bool


class InferenceBackend(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def device_info(self) -> str: ...

    @abstractmethod
    def generate_stream(self, req: InferRequest) -> Iterator[TokenChunk]: ...


_BACKEND_REGISTRY: dict[str, type[InferenceBackend]] = {}


def register_backend(
    name: str,
) -> Callable[[type[T]], type[T]]:
    def decorator(cls: type[T]) -> type[T]:
        if not (isinstance(cls, type) and issubclass(cls, InferenceBackend)):
            raise TypeError(f"{cls!r} must be a subclass of InferenceBackend")
        if name in _BACKEND_REGISTRY:
            raise ValueError(f"Backend {name!r} is already registered")
        _BACKEND_REGISTRY[name] = cls
        return cls

    return decorator


def list_backends() -> list[str]:
    return sorted(_BACKEND_REGISTRY.keys())


def create_backend(name: str, **kwargs: Any) -> InferenceBackend:
    backend_cls = _BACKEND_REGISTRY.get(name)
    if backend_cls is None:
        raise KeyError(f"Unknown backend {name!r}. Available: {list_backends()}")
    return backend_cls(**kwargs)


@register_backend("ascend")
class MockAscendBackend(InferenceBackend):
    def __init__(self, device_id: int = 0) -> None:
        self.device_id: int = device_id

    @property
    @override
    def name(self) -> str:
        return "ascend"

    @override
    def device_info(self) -> str:
        return f"Mock Ascend 910B (npu:{self.device_id})"

    @override
    def generate_stream(self, req: InferRequest) -> Iterator[TokenChunk]:
        logger.info(
            "start inference: backend=%s request_id=%s max_tokens=%d",
            self.name,
            req.request_id,
            req.max_tokens,
        )

        for i in range(req.max_tokens):
            yield TokenChunk(
                request_id=req.request_id,
                token_index=i,
                token=f"token-{i}",
                is_finished=(i == req.max_tokens - 1),
            )

        logger.info(
            "finish inference: backend=%s request_id=%s",
            self.name,
            req.request_id,
        )


@register_backend("cpu")
class MockCPUBackend(InferenceBackend):
    @property
    @override
    def name(self) -> str:
        return "cpu"

    @override
    def device_info(self) -> str:
        return "x86_64 CPU"

    @override
    def generate_stream(self, req: InferRequest) -> Iterator[TokenChunk]:
        logger.info(
            "start inference: backcend=%s request_id=%s max_tokens=%d",
            self.name,
            req.request_id,
            req.max_tokens,
        )

        for i in range(req.max_tokens):
            yield TokenChunk(
                request_id=req.request_id,
                token_index=i,
                token=f"token-{i}",
                is_finished=(i == req.max_tokens - 1),
            )

        logger.info(
            "finish inference: backend=%s request_id=%s",
            self.name,
            req.request_id,
        )
