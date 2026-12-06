"""Plot client throughput and worker/client streaming gaps from the scaling sweep."""
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run import LEVELS, shared_prefix_dataset, validate

HERE = Path(__file__).resolve().parent
rows = shared_prefix_dataset(100,384,128,128,.8,0)
fig, axes = plt.subplots(1,3,figsize=(13,4.2),layout="constrained")
specs = [
    ("Aggregate output", "tokens/s", [(0,0,"Client"),(1,0,"Worker")]),
    ("Median per-user decode", "tokens/s", [(0,2,"Client"),(1,2,"Worker")]),
    ("Streaming gaps", "milliseconds", [(0,4,"Client p95"),(0,5,"Client p99"),
                                        (1,4,"Worker p95"),(1,5,"Worker p99")]),
]
values = {}
for c in LEVELS:
    paths = sorted((HERE/"results").glob(f"block-*/c{c}/binary-burst-1.json"))
    if len(paths) != 4:
        raise ValueError("Expected four balanced runs per concurrency")
    values[c] = [validate(json.loads(p.read_text()),c,rows) for p in paths]

for ax, (title,unit,series) in zip(axes,specs):
    for side,index,label in series:
        vals = [median(v[side][index] for v in values[c]) for c in LEVELS]
        ax.plot(range(4),vals,label=label,color=["#18697c","#ab592c"][side],
                marker="o",linestyle="--" if index==4 else "-")
    ax.set_xticks(range(4),[str(c) for c in LEVELS])
    ax.set_xlabel("Outstanding request limit")
    ax.set_ylabel(unit)
    ax.set_ylim(bottom=0)
    ax.set_title(title)
    ax.legend(frameon=False,fontsize=8)
    ax.grid(axis="y",alpha=.2)
fig.savefig(HERE/"scaling.png",dpi=150)
