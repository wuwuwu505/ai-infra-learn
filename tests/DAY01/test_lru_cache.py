import random
from collections import OrderedDict

import pytest

from week01.DAY01.lru_cache import LRUCache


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


def test_single_capacity() -> None:
    cache: LRUCache[str, int] = LRUCache(1)
    cache.put("a", 1)
    assert cache.get("a") == 1
    cache.put("b", 2)
    assert len(cache) == 1
    assert cache.get("a") is None
    assert cache.get("b") == 2


def test_zero_capacity() -> None:
    cache: LRUCache[str, int] = LRUCache(0)
    cache.put("a", 1)
    assert len(cache) == 0
    assert cache.get("a") is None


def test_negative_capacity_raises() -> None:
    with pytest.raises(ValueError):
        LRUCache(-1)


def test_none_key_raise() -> None:
    cache: LRUCache[str | None, int] = LRUCache(1)
    with pytest.raises(ValueError):
        cache.put(None, 1)
    cache.put("a", 1)
    assert cache.get("a") == 1
    with pytest.raises(ValueError):
        cache.get(None)


def test_randomized_invariants() -> None:
    rng = random.Random(42)
    cache: LRUCache[int, int] = LRUCache(10)
    ref: OrderedDict[int, int] = OrderedDict()

    for step in range(1000):
        key = rng.randint(0, 19)
        if rng.random() < 0.5:
            cache.put(key, step)

            ref[key] = step
            ref.move_to_end(key)
            if len(ref) > cache.capacity:
                ref.popitem(last=False)
        else:
            if key in ref:
                ref.move_to_end(key)
                ref_val: int | None = ref[key]
            else:
                ref_val = None
            assert cache.get(key) == ref_val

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
        assert forward == list(reversed(ref.keys()))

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
