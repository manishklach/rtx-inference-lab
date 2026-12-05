"""Bounded engine-local cache of exact, fixed-length token prefixes."""
from collections import OrderedDict


class PrefixCache:
    def __init__(self, length=384, capacity=4):
        if min(length, capacity) < 1:
            raise ValueError("Positive prefix length and capacity required")
        self.length = length
        self.capacity = capacity
        self.entries = OrderedDict()
        self.reset_counts()

    def reset_counts(self):
        self.requests = self.prompt_tokens = self.hits = self.reused = self.evictions = 0

    def key(self, ids):
        # One fresh query is required to compute first-token logits.
        return tuple(ids[:self.length]) if len(ids) > self.length else None

    def restore(self, key, target, prompt_tokens):
        self.requests += 1
        self.prompt_tokens += prompt_tokens
        if key not in self.entries:
            return 0
        target[:, :, :self.length].copy_(self.entries[key])
        self.entries.move_to_end(key)
        self.hits += 1
        self.reused += self.length
        return self.length

    def publish(self, key, source):
        if key is None or key in self.entries:
            return
        if len(self.entries) == self.capacity:
            self.entries.popitem(last=False)
            self.evictions += 1
        self.entries[key] = source[:, :, :self.length].clone()

    def stats(self):
        return dict(requests=self.requests, prompt_tokens=self.prompt_tokens,
                    hit_requests=self.hits, reused_tokens=self.reused, evictions=self.evictions,
                    resident_bytes=sum(t.numel()*t.element_size() for t in self.entries.values()))
