"""Ideal block-aligned reusable prefix, assuming sequential requests and no evictions."""
from compare import random_dataset
from bench.datasets import shared_prefix_dataset


def opportunity(rows, block=16):
    seen = set()
    reused = 0
    hits = 0
    for row in rows:
        ids = row.prompt_ids
        matched = 0
        for end in range(block, len(ids)+1, block):
            prefix = tuple(ids[:end])
            if prefix in seen:
                matched = end
            seen.add(prefix)
        hits += int(matched > 0)
        reused += matched
    total = sum(len(r.prompt_ids) for r in rows)
    return hits, reused, total


if __name__ == "__main__":
    for name, rows in (("random", random_dataset(100,512,128,0.8,0)),
                       ("shared-384", shared_prefix_dataset(100,384,128,128,0.8,0))):
        hits, reused, total = opportunity(rows)
        print(f"{name}: {hits}/{len(rows)} reusable prefixes, {reused}/{total} tokens ({reused/total:.1%})")
