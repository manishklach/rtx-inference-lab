"""Score paired traces without pooling requests or treating short outputs as 8K runs."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent


def measure(trace):
    ids = [token for _, _, group in trace["chunks"] for token in group]
    if len(ids) != trace["output_tokens"] or not ids:
        raise ValueError("Incomplete token trace")
    times = np.array([t for t, _, group in trace["chunks"] for _ in group])
    worker = np.array([w for _, w, group in trace["chunks"] for _ in group])
    if np.any(np.diff(times) < 0):
        raise ValueError("Out-of-order timestamps")
    seen = set()
    repeated = []
    for i in range(4, len(ids)):
        key = tuple(ids[i-4:i+1])
        repeated.append(key in seen)
        seen.add(key)
    return ids, dict(tokens=len(ids), finish=trace["finish"], ttft_ms=times[0]*1000,
                     p99_ms=np.percentile(np.diff(times)*1000, 99) if len(times)>1 else None,
                     tail_tps=1000/(times[-1]-times[-1001]) if len(times)>1000 else None,
                     tail_repeat_pct=100*np.mean(repeated[-1000:]) if repeated else None,
                     worker_tail_tps=1000/(worker[-1]-worker[-1001]) if len(worker)>1000 else None,
                     calls=trace.get("verification_steps",0),
                     verified_tokens=trace.get("verified_output_tokens",0))


def main():
    import argparse
    parser=argparse.ArgumentParser()
    mode_flags=parser.add_mutually_exclusive_group()
    mode_flags.add_argument("--context", action="store_true", help="Score the long-input diagnostic")
    mode_flags.add_argument("--early", action="store_true", help="Score the secondary natural-EOS diagnostic")
    args=parser.parse_args()
    diagnostic="early" if args.early else "context" if args.context else None
    modes=(diagnostic,) if diagnostic else ("natural","fixed")
    prefix=diagnostic+"-" if diagnostic else ""
    prompts = json.loads((HERE/(prefix+"prompts.json")).read_text())
    rows = []
    for mode in modes:
        for block in ("A","B"):
            for name, prompt in prompts.items():
                root = HERE/"results"/mode
                paths = [root/f"{arm}-{block}"/f"{name}-1.json" for arm in ("control","suffix")]
                control, candidate = [json.loads(p.read_text()) for p in paths]
                digest = hashlib.sha256(prompt.encode()).hexdigest()
                for d in (control, candidate):
                    assert d["prompt_sha256"] == digest
                    assert bool(d.get("eos_suppressed")) == (mode=="fixed")
                assert control["decoder_options"]["suffix_width"] == 0
                assert candidate["decoder_options"]["suffix_width"] == 4
                assert candidate["decoder_options"].get("suffix_start",6800) == (256 if diagnostic else 6800)
                a, base = measure(control)
                b, test = measure(candidate)
                diff = next((i for i,(x,y) in enumerate(zip(a,b),1) if x!=y),None)
                if diff is None and len(a)!=len(b):
                    diff = min(len(a),len(b))+1
                exact = a==b and control["text"]==candidate["text"] and base["finish"]==test["finish"]
                if mode=="fixed" and (len(a)!=8192 or len(b)!=8192):
                    raise ValueError("Incomplete fixed-length trial")
                if test["calls"] == 0 and test["verified_tokens"]:
                    raise ValueError("Verifier reported tokens without calls")
                joint = (test["calls"]>0 and exact and test["tail_tps"] is not None
                         and test["tail_tps"]>300 and test["ttft_ms"]<=base["ttft_ms"]
                         and test["p99_ms"]<=base["p99_ms"])
                row=dict(mode=mode,block=block,prompt=name,exact=exact,first_different_id=diff,
                         verified_joint_pass=joint,
                         mean_tokens_per_verify=(test["verified_tokens"]/test["calls"]
                                                 if test["calls"] else None))
                for arm, metrics in [("control",base),("suffix",test)]:
                    row.update({f"{arm}_{k}":v for k,v in metrics.items()})
                rows.append(row)
    with (HERE/(prefix+"pairs.csv")).open("w", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary=[]
    for mode in modes:
        for name in prompts:
            trials=[r for r in rows if r["mode"]==mode and r["prompt"]==name]
            entry=dict(mode=mode,prompt=name,pairs=len(trials),
                       exact=sum(r["exact"] for r in trials),
                       verifier_used=sum(r["suffix_calls"]>0 for r in trials),
                       above_300=sum((r["suffix_tail_tps"] or 0)>300 for r in trials),
                       ttft_pass=sum(r["suffix_ttft_ms"]<=r["control_ttft_ms"] for r in trials),
                       gap_pass=sum(r["suffix_p99_ms"]<=r["control_p99_ms"] for r in trials),
                       joint=sum(r["verified_joint_pass"] for r in trials))
            for arm in ("control","suffix"):
                for metric in ("tokens","tail_repeat_pct","tail_tps","ttft_ms","p99_ms","calls"):
                    values=[r[arm+"_"+metric] for r in trials if r[arm+"_"+metric] is not None]
                    entry[arm+"_"+metric]=median(values) if values else None
            summary.append(entry)
    with (HERE/(prefix+"summary.csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    plot(rows, list(prompts), modes, prefix)


def plot(rows, names, modes, prefix):
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(len(modes),3,figsize=(12,3.3*len(modes)),layout="constrained",squeeze=False)
    for group, mode in zip(axes,modes):
        for ax, metric, title in zip(group,("tail_tps","ttft_ms","p99_ms"),
                                     ("Final 1K client tok/s","Client TTFT (ms)","Client p99 gap (ms)")):
            for row in rows:
                if row["mode"]!=mode:
                    continue
                center=names.index(row["prompt"])+(0.08 if row["block"]=="B" else -0.08)
                y=[row["control_"+metric],row["suffix_"+metric]]
                if None in y:
                    continue
                x=[center-0.025,center+0.025]
                ax.plot(x,y,color="0.65",lw=0.8)
                ax.scatter(x[0],y[0],color="#385e9c",s=20,label="Control" if center<0 else None)
                ax.scatter(x[1],y[1],color="#b45627",marker="^",s=26,label="Suffix" if center<0 else None)
            ax.set(xticks=range(len(names)),xticklabels=names,title=title,ylabel={"natural":"Natural EOS","fixed":"Fixed 8K","early":"Early activation","context":"Long input"}[mode])
            if metric=="tail_tps":
                ax.axhline(300,color="0.3",ls="--",lw=1)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
    fig.savefig(HERE/(prefix+"paired-prompts.png"),dpi=160)


if __name__ == "__main__":
    main()
