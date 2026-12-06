"""Plot the 12 paired warm observations per treatment in session order."""
from matplotlib import pyplot as plt
from report import HERE, score

metrics = [(0, 100, "Worker arrival spread (ms)"), (1, 3500, "Client output (tok/s)"),
           (4, 54, "Client p99 token gap (ms)"), (3, 635, "Client p99 TTFT (ms)")]
fig, axes = plt.subplots(2, 2, figsize=(10, 6.3), layout="constrained")
for mode, label, marker in (("control", "Single copy", "o"), ("copies", "Two copies", "^")):
    paths = [p for p in sorted((HERE/"results").glob(f"*/{mode}/*.json")) if not p.stem.endswith("-1")]
    if len(paths) != 12:
        raise ValueError("Expected six blocks with two warm bursts per treatment")
    rows = [score(p) for p in paths]
    for ax, (index, limit, title) in zip(axes.flat, metrics):
        ax.plot(range(1, 13), [r[index] for r in rows], marker=marker, lw=1, label=label)
        if mode == "control":
            ax.axhline(limit, color="#333", ls="--", lw=1)
        ax.set(title=title, xticks=range(1, 13))
        ax.spines[["right", "top"]].set_visible(False)
for ax in axes[-1]:
    ax.set_xlabel("Warm burst in block order")
axes[0,0].legend()
fig.suptitle("RTX 3090 | 100 simultaneous requests per warm burst")
fig.savefig(HERE / "upload-delivery.png", dpi=160)

fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
for mode, label, offset, color in (("control", "Single copy", -.12, "#465c81"),
                                   ("copies", "Two copies", .12, "#12796f")):
    paths = [p for p in sorted((HERE/"results").glob(f"*/{mode}/*.json")) if not p.stem.endswith("-1")]
    rows = [score(p) for p in paths]
    xs = [n+offset for n in range(1, 13)]
    ax.vlines(xs, [r[5] for r in rows], [r[6] for r in rows], color=color, label=label)
    for col in (5, 6):
        ax.scatter(xs, [r[col] for r in rows], marker="_", color=color)
ax.axhline(100, ls="--", lw=1, color="black")
ax.set(xticks=range(1, 13), xlabel="Warm burst in block order",
       ylabel="Submit to last group (ms, log scale)", yscale="log",
       title="Estimated one-way arrival intervals, including initial transit")
ax.legend()
ax.spines[["right", "top"]].set_visible(False)
fig.savefig(HERE / "one-way-arrival.png", dpi=160)
