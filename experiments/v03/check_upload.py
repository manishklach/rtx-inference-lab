"""Compare both upload paths on identical admission and slot reuse schedules."""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/final")
from bench.datasets import random_dataset
from qwen_compact import CompactQwen


def main():
    rows = random_dataset(23, 48, 12, 0.6, 17)
    engine = CompactQwen(capacity=8, context=128, prefill_budget=128, fused=True)
    engine.mixed = True
    traces = []
    for single_upload in (False, True):
        engine.single_upload = single_upload
        engine.free.sort()  # Start each run with the same slot order.
        for row in rows:
            engine.add_request(row)
        steps = []
        while engine.has_unfinished():
            steps.append([(e.req_id, e.token_id, e.finished) for e in engine.step()])
        traces.append(steps)
    assert traces[0] == traces[1]
    events = [event for step in traces[0] for event in step]
    assert sum(done for _, _, done in events) == len(rows)
    print(json.dumps(dict(requests=len(rows), steps=len(steps), matched_events=len(events))))


if __name__ == "__main__":
    main()
