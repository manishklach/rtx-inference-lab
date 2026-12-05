"""Local implementation of the workload and statistics used in Huang's scheduler benchmark."""
from collections import deque
from dataclasses import dataclass, field, replace
from itertools import accumulate
import random
import statistics
import time


@dataclass(frozen=True)
class Request:
    req_id: int
    prompt_ids: list[int]
    max_tokens: int
    arrival_time: float = 0.0


@dataclass(frozen=True)
class TokenEvent:
    req_id: int
    token_id: int
    finished: bool


@dataclass
class RequestRecord:
    req_id: int
    prompt_len: int
    arrival_time: float
    token_times: list[float] = field(default_factory=list)

    @property
    def output_len(self):
        return len(self.token_times)

    @property
    def ttft(self):
        return self.token_times[0] - self.arrival_time

    @property
    def e2el(self):
        return self.token_times[-1] - self.arrival_time

    @property
    def tpot(self):
        if self.output_len > 1:
            return (self.e2el - self.ttft) / (self.output_len - 1)
        return None

    @property
    def itls(self):
        return [later - earlier for earlier, later in zip(self.token_times, self.token_times[1:])]


def random_dataset(num_requests, input_len, output_len, range_ratio, seed):
    rng = random.Random(seed)

    def length(target):
        low = max(1, int(target * (1 - range_ratio)))
        return rng.randint(low, int(target * (1 + range_ratio)))

    requests = []
    for index in range(num_requests):
        # Keep draw order stable: prompt length, all regular token IDs, output cap.
        prompt = [rng.randrange(151643) for _ in range(length(input_len))]
        requests.append(Request(index, prompt, length(output_len)))
    return requests


def shared_prefix_dataset(num_requests, prefix_len, input_len, output_len, range_ratio, seed):
    rng = random.Random(seed)
    prefix = [rng.randrange(151643) for _ in range(prefix_len)]
    suffixes = random_dataset(num_requests, input_len, output_len, range_ratio, seed + 1)
    return [replace(req, prompt_ids=prefix + req.prompt_ids) for req in suffixes]


def arrival_times(n, rate, burstiness, rng):
    if rate == float("inf"):
        return [0.0] * n
    scale = 1 / (burstiness * rate)
    return list(accumulate(rng.gammavariate(burstiness, scale) for _ in range(n)))


def drive(engine, requests):
    waiting = deque(sorted(requests, key=lambda req: req.arrival_time))
    start = time.perf_counter()
    records = {r.req_id: RequestRecord(r.req_id, len(r.prompt_ids), r.arrival_time) for r in requests}
    while True:
        elapsed = time.perf_counter() - start
        while waiting and waiting[0].arrival_time <= elapsed:
            engine.add_request(waiting.popleft())
        if engine.has_unfinished():
            events = engine.step()
            elapsed = time.perf_counter() - start
            for event in events:
                records[event.req_id].token_times.append(elapsed)
        elif waiting:
            time.sleep(max(0, waiting[0].arrival_time - (time.perf_counter() - start)))
        else:
            return list(records.values()), time.perf_counter() - start


def percentile(values, p):
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100
    left = int(rank)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (rank - left)


def summarize(records, duration, percentiles, slos_ms=None):
    def distribution(seconds):
        values = [x * 1000 for x in seconds]
        return {"mean": statistics.fmean(values), "median": statistics.median(values),
                **{f"p{p:g}": percentile(values, p) for p in percentiles}}

    inputs = sum(r.prompt_len for r in records)
    outputs = sum(r.output_len for r in records)
    result = dict(completed=len(records), duration_s=duration, input_tokens=inputs,
                  output_tokens=outputs, request_throughput=len(records)/duration,
                  output_throughput=outputs/duration, total_token_throughput=(inputs+outputs)/duration,
                  ttft_ms=distribution(r.ttft for r in records),
                  tpot_ms=distribution(r.tpot for r in records if r.tpot is not None),
                  itl_ms=distribution(gap for r in records for gap in r.itls),
                  e2el_ms=distribution(r.e2el for r in records))
    if slos_ms:
        good = sum(all(getattr(r, name) is None or getattr(r, name)*1000 <= limit
                       for name, limit in slos_ms.items()) for r in records)
        result["goodput"] = good / duration
    return result
