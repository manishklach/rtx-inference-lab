"""Instrument the pinned rung immediately after argmax; feed the archived tokens back."""

import inspect
import json
import os
import sys
import textwrap
from pathlib import Path
import torch

sys.path.insert(0, os.getcwd())
from bench.datasets import random_dataset
from bench.engine import make
from diagnose import describe


def main():
    requests = random_dataset(100, 512, 128, 0.8, 0)
    ours, final = [
        json.loads(Path(f"/tmp/qwen-{n}-burst.json").read_text())["tokens"]
        for n in ("ours", "final")
    ]
    steps = {
        i: next(j for j, (x, y) in enumerate(zip(a, b)) if x != y)
        for i, (a, b) in enumerate(zip(ours, final))
        if a != b
    }
    eager = "--eager" in sys.argv
    if eager:
        from model.qwen3_lm import Qwen3LM

        Qwen3LM.compile = lambda self: None
    engine = make()
    for r in random_dataset(1, 512, 128, 0.8, 77):
        engine.add_request(r)
    while engine.has_unfinished():
        engine.step()
    if "--free" in sys.argv:
        outputs = [[] for _ in requests]
        for req in requests:
            engine.add_request(req)
        while engine.has_unfinished():
            for event in engine.step():
                outputs[event.req_id].append(event.token_id)
        Path("/tmp/huang-free.json").write_text(json.dumps(outputs))
        return
    cases = {}

    def observe(process, logits, sampled):
        rows, tokens = [], []
        for row, (r, _) in enumerate(process):
            i = r.req_id
            j = r.num_computed + r.num_scheduled - len(requests[i].prompt_ids)
            if j < 0 or j >= len(final[i]):
                continue
            if steps.get(i) == j:
                cases[i] = dict(
                    step=j, **describe(logits[row], ours[i][j], final[i][j])
                )
            rows.append(row)
            tokens.append(final[i][j])
        if rows:
            sampled[rows] = torch.tensor(
                tokens, device=sampled.device, dtype=sampled.dtype
            )

    method = type(engine).schedule
    source = textwrap.dedent(inspect.getsource(method))
    marker = "next_gpu = prefill_out.argmax(-1)"
    assert source.count(marker) == 1
    lines = source.splitlines()
    line = next(i for i, s in enumerate(lines) if marker in s)
    indent = lines[line][: len(lines[line]) - len(lines[line].lstrip())]
    lines.insert(line + 1, indent + "observe(to_process, prefill_out, next_gpu)")
    namespace = dict(method.__globals__, observe=observe)
    exec(compile("\n".join(lines), "<rung-10-compile-observer>", "exec"), namespace)
    engine.schedule = namespace["schedule"].__get__(engine)
    group = next(
        (int(arg.split("=")[1]) for arg in sys.argv if arg.startswith("--group=")), 100
    )
    for offset in range(0, len(requests), group):
        batch = requests[offset : offset + group]
        if not any(req.req_id in steps for req in batch):
            continue
        for req in batch:
            engine.add_request(req)
        while engine.has_unfinished():
            engine.step()
    assert cases.keys() == steps.keys()
    name = "huang-eager" if eager else "huang-logits"
    if group != 100:
        name += f"-group{group}"
    Path(f"/tmp/{name}.json").write_text(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
