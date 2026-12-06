"""Score paired traces without pooling requests or treating short outputs as 8K runs."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def measure(trace):
    ids = [token for _, _, group in trace["chunks"] for token in group]
    if len(ids) != trace["output_tokens"] or not ids:
        raise ValueError("Incomplete token trace")
    times = np.array([t for t, _, group in trace["chunks"] for _ in group])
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
                     calls=trace.get("verification_steps",0),
                     verified_tokens=trace.get("verified_output_tokens",0))


def main():
    prompts = json.loads((HERE/"prompts.json").read_text())
    rows = []
    for mode in ("natural","fixed"):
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
                a, base = measure(control)
                b, test = measure(candidate)
                diff = next((i for i,(x,y) in enumerate(zip(a,b),1) if x!=y),None)
                if diff is None and len(a)!=len(b):
                    diff = min(len(a),len(b))+1
                exact = a==b and control["text"]==candidate["text"] and base["finish"]==test["finish"]
                if mode=="fixed" and (len(a)!=8192 or len(b)!=8192):
                    raise ValueError("Incomplete fixed-length trial")
                joint = (test["calls"]>0 and exact and test["tail_tps"] is not None
                         and test["tail_tps"]>300 and test["ttft_ms"]<=base["ttft_ms"]
                         and test["p99_ms"]<=base["p99_ms"])
                row=dict(mode=mode,block=block,prompt=name,exact=exact,first_different_id=diff,
                         verified_joint_pass=joint)
                for arm, metrics in [("control",base),("suffix",test)]:
                    row.update({f"{arm}_{k}":v for k,v in metrics.items()})
                rows.append(row)
    with (HERE/"pairs.csv").open("w", newline="") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
