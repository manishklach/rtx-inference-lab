"""Reproduce the 5,000-request CPU prefix-cache sweep; CSV goes to stdout."""
import csv
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from prefix_cache import PrefixCache

REQUESTS = 5000
PREFIX = 384
SUFFIX = 128


def sequence(count, pattern):
    rng = random.Random(2026)
    if pattern == "rotation":
        return [i % count for i in range(REQUESTS)]
    if pattern == "uniform":
        return [rng.randrange(count) for _ in range(REQUESTS)]
    # The two hot prefixes share 80% probability; the remainder share 20%.
    return [rng.randrange(2) if rng.random() < 0.8 else rng.randrange(2, count)
            for _ in range(REQUESTS)]


def replay(order, count, capacity):
    cache = PrefixCache(length=PREFIX, capacity=capacity)
    prefixes = [[i] * PREFIX for i in range(count)]
    slot = torch.zeros(1, 2, PREFIX + SUFFIX, 1)
    for i, prefix_id in enumerate(order):
        ids = prefixes[prefix_id] + [100 + i] * SUFFIX
        key = cache.key(ids)
        if not cache.restore(key, slot, len(ids)):
            cache.publish(key, slot)
    assert cache.requests == REQUESTS and cache.prompt_tokens == REQUESTS * (PREFIX + SUFFIX)
    assert cache.reused == cache.hits * PREFIX
    assert cache.evictions == REQUESTS - cache.hits - len(cache.entries)
    return [cache.hits, cache.reused, cache.prompt_tokens, f"{100*cache.hits/REQUESTS:.2f}",
            f"{100*cache.reused/cache.prompt_tokens:.2f}", cache.evictions]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["prefixes","pattern","capacity","hits","reused_tokens","input_tokens",
                     "hit_pct","reuse_pct","evictions"])
    for count in (4, 8, 32):
        for pattern in ("rotation","uniform","hot_two"):
            order = sequence(count, pattern)
            for capacity in (4, 8, 16, 32):
                writer.writerow([count, pattern, capacity, *replay(order, count, capacity)])
