"""Plot every remote burst of the persistent-connection experiment."""
from pathlib import Path

import matplotlib.pyplot as plt
from report import profile

folder = Path(__file__).resolve().parent
fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
metrics = [(0, 3500, "End-to-end output (tok/s)"), (3, 54, "Client p99 inter-token gap (ms)"),
           (1, 635, "Client median TTFT (ms)"), (2, 635, "Client p99 TTFT (ms)")]
sessions = sorted((folder / "results").glob("session-*"))
for ax, (column, limit, title) in zip(axes.flat, metrics):
    for i, session in enumerate(sessions, start=1):
        paths = sorted(session.glob("binary-burst-*.json"))
        if len(paths) != 3:
            raise ValueError(f"Incomplete session: {session}")
        vals = [profile(p)[column] for p in paths]
        ax.plot([1, 2, 3], vals, marker="o", linewidth=1.3, label=f"S{i}")
    ax.axhline(limit, color="black", ls="--", lw=1)
    ax.set(xticks=[1, 2, 3], xticklabels=["Fresh", "First reuse", "Second reuse"], title=title)
    ax.spines[["top", "right"]].set_visible(False)
axes[0, 0].legend(ncol=3, fontsize=8)
fig.suptitle("RTX 3090  |  same primed burst, three times per connection set")
fig.savefig(folder / "warm-connections.png", dpi=150)
