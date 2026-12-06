"""Integrate sampled board power over the server's decode windows."""

import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import numpy as np


def energy(samples, start, end):
    times, watts = samples
    if start < times[0] or end > times[-1] or not end > start:
        raise ValueError("Power log does not cover the decode window")
    inner = (times > start) & (times < end)
    x = np.concatenate(([start], times[inner], [end]))
    y = np.interp(x, times, watts)
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) * 0.5))


def run(folder, power):
    folder, power = Path(folder), Path(power)
    opener = gzip.open if power.suffix == ".gz" else open
    with opener(power, "rt", encoding="utf8") as f:
        data = [
            (
                datetime.strptime(t.strip(), "%Y/%m/%d %H:%M:%S.%f")
                .replace(tzinfo=timezone.utc)
                .timestamp(),
                float(w),
            )
            for t, w in csv.reader(f)
        ]
    samples = np.transpose(data)
    if (
        not np.all(np.isfinite(samples))
        or np.any(np.diff(samples[0]) <= 0)
        or np.any(samples[1] < 0)
    ):
        raise ValueError("Invalid power readings")
    rows = []
    for path in sorted(folder.glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            trace = json.load(f)
        start, end = trace["worker_window"]
        rows.append(
            dict(
                trial=path.name,
                arm=path.name.split("-")[-1].split(".")[0],
                joules=energy(samples, start, end),
                tokens=len(trace["ids"]),
                seconds=end - start,
            )
        )
    if not rows:
        raise ValueError("No HTTP traces found")
    result = {}
    for arm in sorted({r["arm"] for r in rows}):
        group = [r for r in rows if r["arm"] == arm]
        joules = sum(r["joules"] for r in group)
        result[arm] = dict(
            board_kwh=joules / 3_600_000,
            mean_watts=joules / sum(r["seconds"] for r in group),
            joules_per_generated_token=joules / sum(r["tokens"] for r in group),
        )
    (folder / "energy.json").write_text(
        json.dumps(dict(summary=result, trials=rows), indent=2)
    )
    print(json.dumps(result, indent=2))
