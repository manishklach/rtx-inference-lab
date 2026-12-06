"""Summarize actual client arrivals. A final partial segment is never extrapolated."""
import ast
import csv
import json
from pathlib import Path
import re
from statistics import median
import xml.etree.ElementTree as ET

import numpy as np
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
MODELS=("qwen","inkling")
KINDS=("svg","prose","code")

def analyze(d):
    chunks=d["chunks"]
    raw_n=sum(len(c[2]) for c in chunks)
    if raw_n != d["output_tokens"] or raw_n > d["cap"]:
        raise ValueError("Invalid raw token count")
    # Inkling's native endpoint includes end_message and end_sampling in its
    # ID stream. Keep raw traces intact and score through the last answer ID.
    events=[(c[0], i, token) for i,c in enumerate(chunks) for token in c[2]]
    if d["model"]=="inkling":
        while events and events[-1][2] in (200006, 200010):
            events.pop()
    times=np.array([t for t, _, _ in events])
    delivery_times=[c[0] for c in chunks[:events[-1][1]+1]] if events else []
    n=len(times)
    if not 1<n<=d["cap"] or np.any(np.diff(times)<0):
        raise ValueError("Invalid token trace")
    token_gap=float(np.percentile(np.diff(times)*1000,99))
    delivery_gap=float(np.percentile(np.diff(delivery_times)*1000,99))
    metrics=dict(tokens=n,raw_ids=raw_n,finish=d["finish"],ttft_ms=times[0]*1000,gap_p99_ms=token_gap,
                 delivery_gap_p99_ms=delivery_gap,decode_tps=(n-1)/(times[-1]-times[0]),
                 end_to_end_tps=n/times[-1],elapsed_s=times[-1],deliveries=len(delivery_times))
    segments=[]
    for i in range(0,n,1000):
        end=min(i+1000,n)
        begin=max(0,i-1)
        dt=times[end-1]-times[begin]
        segments.append(dict(start_token=i+1,end_token=end,transitions=end-1-begin,
                             seconds=dt,tok_s=(end-1-begin)/dt if dt else None))
    return metrics,segments

def quality(kind,text):
    if kind=="prose":
        return f"{len(text.split())} whitespace-delimited words"
    stripped=re.sub(r"^\s*```(?:python|xml|svg)?\s*\n|\n```\s*$","",text.strip())
    try:
        if kind=="svg":
            root=ET.fromstring(stripped)
            return "SVG XML parses" if root.tag.split("}")[-1]=="svg" else "Different XML root"
        ast.parse(stripped)
        return "Python syntax parses"
    except (SyntaxError, ET.ParseError) as error:
        return f"Parse failed: {error}"

def main():
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.2),sharey=True,layout="constrained")
    fig2,lat=plt.subplots(1,2,figsize=(10,4.1),layout="constrained")
    allrows,allsegments=[],[]
    cols={"qwen":"#385e9c","inkling":"#ad5b28"}
    prompts=json.loads((HERE/"prompts.json").read_text())
    import hashlib
    for i,kind in enumerate(KINDS):
        for m,model in enumerate(MODELS):
            paths=sorted((HERE/"results"/model).glob(kind+"-*.json"))
            if len(paths)!=2:
                raise ValueError(f"Expected two {model} {kind} traces")
            for rep,p in enumerate(paths):
                d=json.loads(p.read_text())
                assert d["prompt_sha256"]==hashlib.sha256(prompts[kind].encode()).hexdigest()
                row,segs=analyze(d)
                key=dict(model=model,prompt=kind,repeat=d["repeat"])
                allrows.append(dict(**key,**row,output_check=quality(kind,d["text"])))
                allsegments.extend(dict(**key,**s) for s in segs)
                xx=[s["end_token"] for s in segs]; yy=[s["tok_s"] for s in segs]
                ax=axes[i]
                ax.plot(xx,yy,ls="-" if rep==0 else "--",alpha=.8,color=cols[model],
                        label=f"{model} run {rep+1}" if i==0 else None)
                for s in segs:
                    ax.plot(s["end_token"],s["tok_s"],marker="o" if s["end_token"]%1000==0 else "^",
                            color=cols[model],ms=5)
                for l,metric in enumerate(("ttft_ms","gap_p99_ms")):
                    lat[l].scatter(i+(m-.5)*.20+(rep-.5)*.045,row[metric],color=cols[model],
                                   label=model if i==0 and rep==0 else None)
        axes[i].set(title=kind.upper(),xlabel="Delivered output tokens",xlim=(0,8300))
    axes[0].set_ylabel("Client decode tok/s in segment")
    axes[0].legend(fontsize=8)
    fig.suptitle("One RTX 3090, one stream  |  circles: full 1,000 tokens; triangles: final partial")
    for a,t in zip(lat,("Time to first token (ms)","p99 inter-token delivery gap (ms)")):
        a.set(xticks=range(3),xticklabels=KINDS,title=t,xlim=(-.45,2.45),ylim=(0,None))
        a.legend(fontsize=8)
    for a in [*axes,*lat]:
        a.spines[["right","top"]].set_visible(False)
    fig.savefig(HERE/"decode-by-segment.png",dpi=160)
    fig2.savefig(HERE/"client-latency.png",dpi=160)
    for name,records in (("summary",allrows),("segments",allsegments)):
        with (HERE/(name+".csv")).open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    for model in MODELS:
        for kind in KINDS:
            rows=[r for r in allrows if r["model"]==model and r["prompt"]==kind]
            print(model,kind,[r["tokens"] for r in rows],
                  *(round(median(r[k] for r in rows),2) for k in
                    ("decode_tps","end_to_end_tps","ttft_ms","gap_p99_ms")),
                  rows[0]["output_check"])
if __name__=="__main__":
    main()
