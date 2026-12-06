"""Plot each v0.10 warm burst against all four predeclared thresholds."""
import matplotlib.pyplot as plt
from report import HERE, evaluate

fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
for mode, color, marker in (("control", "#405a80", "o"), ("candidate", "#097d73", "^")):
    paths = [p for p in sorted((HERE/"results").glob(f"block-*/{mode}/*.json")) if not p.stem.endswith("-1")]
    if len(paths) != 12:
        raise ValueError(f"Incomplete {mode} traces")
    rows = [evaluate(p) for p in paths]
    for ax, (col, target, title) in zip(axes.flat, (
            (0,3500,"End-to-end throughput (tok/s)"), (3,54,"Client p99 gap (ms)"),
            (1,635,"Client median TTFT (ms)"), (2,635,"Client p99 TTFT (ms)"))):
        ax.plot(range(1,13),[r[col] for r in rows],color=color,marker=marker,lw=1,label=mode)
        if mode == "control":
            ax.axhline(target,color="black",ls="--",lw=1)
        ax.set(xticks=range(1,13),title=title)
        ax.spines[["right","top"]].set_visible(False)
axes[0,0].legend()
for ax in axes[-1]:
    ax.set_xlabel("Warm burst in paired block order")
fig.suptitle("RTX 3090 · redundant prompt uploads in both conditions")
fig.savefig(HERE/"warm-delivery.png",dpi=160)

misses = []
labels = []
for p in sorted((HERE.parent/"upload/results").glob("*/copies/*.json")):
    if p.stem.endswith("-1"):
        continue
    row = evaluate(p)
    if not row[-1]:
        misses.append(row)
        labels.append(f"{p.parent.parent.name[-1]} / {p.stem[-1]}")
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True, layout="constrained")
y = list(range(len(misses)))
worker = [r[6] for r in misses]
left.barh(y,worker,label="Worker to first emission",color="#334c72")
left.barh(y,[r[7] for r in misses],left=worker,label="Rest of client TTFT",color="#73afae")
left.axvline(635,ls="--",lw=1,color="black")
left.set(yticks=y,yticklabels=labels,ylabel="v0.9 block / burst",xlabel="First-token time (ms)")
left.invert_yaxis()
left.legend(fontsize=8)
right.scatter([r[3] for r in misses],y,label="Client p99",color="#12685e")
right.scatter([r[4] for r in misses],y,label="Worker p99",color="#334c72",marker="x")
right.axvline(54,ls="--",lw=1,color="black")
right.set(xlabel="Inter-token gap (ms)",xlim=(0,72))
right.legend(fontsize=8)
fig.suptitle("Seven warm bursts that missed a v0.9 target")
fig.savefig(HERE/"seven-misses.png",dpi=160)
