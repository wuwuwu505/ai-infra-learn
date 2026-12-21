import random

import pytest

from week01.lru_cache import LRUCache


def test_negative_capacity_raises() -> None:
    with pytest.raises(ValueError):
        LRUCache(-1)


def test_basic_put_get_and_eviction() -> None:
    cache: LRUCache[str, int] = LRUCache(2)

    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)

    assert len(cache) == 2
    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3


def test_get_reference_recency() -> None:
    cache: LRUCache[str, int] = LRUCache(2)

    cache.put("a", 1)
    cache.put("b", 2)

    assert cache.get("a") == 1
    cache.put("c", 3)
    assert cache.get("a") == 1
    assert cache.get("b") is None
    assert cache.get("c") == 3


def test_put_updates_existing_key_and_refreshes() -> None:
    cache: LRUCache[str, int] = LRUCache(2)

    cache.put("a", 1)
    cache.put("b", 2)

    cache.put("a", 10)
    cache.put("c", 3)

    assert len(cache) == 2
    assert cache.get("b") is None
    assert cache.get("a") == 10
    assert cache.get("c") == 3


def test_edge_capacities() -> None:
    # 0 capacity
    cache0: LRUCache[str, int] = LRUCache(0)
    cache0.put("a", 1)
    assert len(cache0) == 0
    assert cache0.get("a") is None

    cache1: LRUCache[str, int] = LRUCache(1)
    cache1.put("a", 1)
    assert cache1.get("a") == 1
    assert len(cache1) == 1
    cache1.put("b", 2)
    assert cache1.get("a") is None
    assert cache1.get("b") == 2
    assert len(cache1) == 1

    test_negative_capacity_raises()


def test_randomized_invariants() -> None:
    rng = random.Random(42)
    cache: LRUCache[int, int] = LRUCache(10)

    for step in range(1000):
        key = rng.randint(0, 19)
        if rng.random() < 0.5:
            cache.put(key, step)
        else:
            _ = cache.get(key)

        assert len(cache) <= cache.capacity

        # 正向遍历：_head -> _tail
        forward: list[int] = []
        cur = cache._head.next
        while cur is not None and cur is not cache._tail:
            assert cur.key is not None
            forward.append(cur.key)
            assert len(forward) <= cache.capacity  # 防止链表成环导致死循环
            cur = cur.next
        assert cur is cache._tail

        # 反向遍历：_tail -> _head
        backward: list[int] = []
        cur = cache._tail.prev
        while cur is not None and cur is not cache._head:
            assert cur.key is not None
            backward.append(cur.key)
            assert len(backward) <= cache.capacity
            cur = cur.prev
        assert cur is cache._head

        # 正反互逆 + 链表与哈希表严格一致
        assert forward == list(reversed(backward))
        assert len(forward) == len(cache)
        assert set(forward) == set(cache.cache.keys())


def test_contains_does_not_refresh_and_stats() -> None:
    cache: LRUCache[str, int] = LRUCache(2)

    assert cache.stats == {
        "hits": 0,
        "misses": 0,
        "hit_rate": 0.0,
        "size": 0,
        "capacity": 2,
    }

    cache.put("a", 1)
    cache.put("b", 2)
    assert "a" in cache
    cache.put("c", 3)
    assert "a" not in cache
    assert "b" in cache
    assert "c" in cache

    assert cache.get("b") == 2
    assert cache.get("x") is None
    assert cache.stats == {
        "hits": 1,
        "misses": 1,
        "hit_rate": 0.5,
        "size": 2,
        "capacity": 2,
    }
