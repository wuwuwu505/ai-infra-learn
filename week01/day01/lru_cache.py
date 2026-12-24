from __future__ import annotations

from typing import Generic, TypeVar, final

K = TypeVar("K")
V = TypeVar("V")


@final
class _Node(Generic[K, V]):
    __slots__ = ("key", "next", "prev", "value")

    def __init__(self, key: K | None = None, value: V | None = None) -> None:
        self.key: K | None = key
        self.value: V | None = value
        self.prev: _Node[K, V] | None = None
        self.next: _Node[K, V] | None = None


class LRUCache(Generic[K, V]):
    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self.capacity: int = capacity
        self.cache: dict[K, _Node[K, V]] = {}
        self._head: _Node[K, V] = _Node()
        self._tail: _Node[K, V] = _Node()
        self._head.next = self._tail
        self._tail.prev = self._head
        self.hits: int = 0
        self.misses: int = 0

    def get(self, key: K) -> V | None:
        if key is None:
            raise ValueError("key can not be None")

        node = self.cache.get(key)
        if node is None:
            self.misses += 1
            return None
        self.hits += 1
        self._move_to_head(node)
        return node.value

    def _move_to_head(self, node: _Node[K, V]) -> None:
        if node is self._head or node is self._tail:
            raise ValueError("cannot move sentinel node")
        if node is self._head.next:
            return
        self._remove(node)
        self._add_to_head(node)

    def _remove(self, node: _Node[K, V]) -> None:
        if node is self._tail or node is self._head:
            return

        prev_node = node.prev
        next_node = node.next
        assert prev_node is not None and next_node is not None
        next_node.prev = node.prev
        prev_node.next = node.next
        node.prev = None
        node.next = None

    def _add_to_head(self, node: _Node[K, V]) -> None:
        first = self._head.next
        assert first is not None
        node.prev = self._head
        node.next = first
        self._head.next = node
        first.prev = node

    def put(self, key: K, value: V) -> None:
        if self.capacity == 0:
            return

        if key is None:
            raise ValueError("key can not be None")

        node = self.cache.get(key)
        if node is not None:
            node.value = value
            self._move_to_head(node)
            return

        new_node = _Node(key, value)
        self.cache[key] = new_node
        self._add_to_head(new_node)

        # lru
        if len(self.cache) > self.capacity:
            last = self._tail.prev
            assert last is not None and last is not self._head and last.key is not None
            self._remove(last)
            del self.cache[last.key]

    def __len__(self) -> int:
        return len(self.cache)

    def __contains__(self, key: K) -> bool:
        return key in self.cache

    @property
    def stats(self) -> dict[str, int | float]:
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0.0
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": hit_rate,
            "size": len(self.cache),
            "capacity": self.capacity,
        }
