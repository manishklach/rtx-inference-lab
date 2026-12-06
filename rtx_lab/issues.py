"""Benchmark actual public issue descriptions, with an independent Transformers reference."""

import argparse
import gzip
import hashlib
import http.client
import io
import json
from pathlib import Path
import time
from urllib.parse import urlsplit
from urllib.request import urlopen

from .benchmark import metrics, request
from .gpu import MODEL, REV

DATASET_REV = "6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2"
URL = f"https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite/resolve/{DATASET_REV}/data/test-00000-of-00001.parquet"
REPOS = {"matplotlib/matplotlib", "sympy/sympy", "scikit-learn/scikit-learn"}


def prepare(target):
    import pyarrow.parquet as pq

    with urlopen(URL, timeout=120) as src:
        rows = pq.read_table(
            io.BytesIO(src.read()), columns=["repo", "instance_id", "problem_statement"]
        ).to_pylist()
    pool = [
        r for r in rows if r["repo"] in REPOS and len(r["problem_statement"]) <= 4000
    ]
    pool.sort(key=lambda r: hashlib.sha256(r["instance_id"].encode()).digest())
    prompts = {
        r["instance_id"]: (
            "Read this public software issue. Suggest a diagnosis and one focused regression test.\n\n"
            + r["problem_statement"]
        )
        for r in pool[:32]
    }
    if len(prompts) != 32:
        raise ValueError("Expected 32 issues")
    target.write_text(json.dumps(prompts, ensure_ascii=True), encoding="utf8")


def reference(prompts, target):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .cuda()
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    expected = {}
    with torch.inference_mode():
        for name, msg in prompts.items():
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": msg}],
                tokenize=True,
                return_tensors="pt",
                add_generation_prompt=True,
                enable_thinking=False,
            ).cuda()
            seq = model.generate(
                input_ids=prompt,
                attention_mask=torch.ones_like(prompt),
                do_sample=False,
                max_new_tokens=256,
                pad_token_id=tok.pad_token_id,
            )
            ids = seq[0, prompt.shape[1] :].tolist()
            stop = ids[-1] in model.generation_config.eos_token_id
            if stop:
                ids.pop()
            expected[name] = dict(
                ids=ids,
                text=tok.decode(
                    ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                ),
                finish="stop" if stop else "length",
                prompt_sha256=hashlib.sha256(msg.encode()).hexdigest(),
            )
    with gzip.open(target, "wt", encoding="utf8") as f:
        json.dump(expected, f, separators=(",", ":"))


def bench(prompts, folder, url, rate):
    folder.mkdir(parents=True, exist_ok=False)
    u = urlsplit(url)
    conn = (
        http.client.HTTPSConnection
        if u.scheme == "https"
        else http.client.HTTPConnection
    )(u.hostname, u.port, timeout=240)
    start = time.perf_counter()
    try:
        for i, (name, prompt) in enumerate(prompts.items(), 1):
            t = request(
                conn,
                u.path.rstrip("/") + "/v1/chat/completions",
                MODEL,
                prompt,
                limit=256,
            )
            with gzip.open(
                folder / f"{i:03}-{name}-control.json.gz", "wt", encoding="utf8"
            ) as f:
                json.dump(t, f, separators=(",", ":"))
    finally:
        conn.close()
    (folder / "campaign.json").write_text(
        json.dumps(
            dict(
                workload="public-issues",
                instances=list(prompts),
                elapsed_seconds=time.perf_counter() - start,
                hourly_rate=rate,
                dataset_revision=DATASET_REV,
            ),
            indent=2,
        )
    )


def analyze(folder, reference_path):
    from statistics import median

    manifest = json.loads((folder / "campaign.json").read_text())
    with gzip.open(reference_path, "rt") as f:
        refs = json.load(f)
    rows = []
    for i, name in enumerate(manifest["instances"], 1):
        with gzip.open(folder / f"{i:03}-{name}-control.json.gz", "rt") as f:
            t = json.load(f)
        ref = refs[name]
        if ref["prompt_sha256"] != t["prompt_sha256"]:
            raise ValueError(f"Wrong prompt for {name}")
        exact = (t["ids"], t["text"], t["finish"]) == (
            ref["ids"],
            ref["text"],
            ref["finish"],
        )
        first = next(
            (n for n, (a, b) in enumerate(zip(t["ids"], ref["ids"]), 1) if a != b), None
        )
        if first is None and len(t["ids"]) != len(ref["ids"]):
            first = 1 + min(len(t["ids"]), len(ref["ids"]))
        m = metrics(t)
        rows.append(
            dict(
                instance=name,
                exact=exact,
                first_different_id=first,
                tokens=len(t["ids"]),
                qualified=exact
                and m["ttft_ms"] <= 635
                and m["gap_p99_ms"] is not None
                and m["gap_p99_ms"] < 54,
                elapsed=t["elapsed"],
                **m,
            )
        )
    usd = (
        manifest["elapsed_seconds"] * manifest["hourly_rate"] / 3600
        if manifest["hourly_rate"]
        else None
    )
    good = sum(r["qualified"] for r in rows)
    result = dict(
        requests=len(rows),
        exact=sum(r["exact"] for r in rows),
        qualified=good,
        timed_campaign_usd=usd,
        qualified_per_campaign_dollar=good / usd if usd else None,
        **{
            k: median(r[k] for r in rows)
            for k in ["ttft_ms", "gap_p99_ms", "end_to_end_tps"]
        },
    )
    (folder / "requests.json").write_text(json.dumps(rows, indent=2))
    (folder / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("reference")
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("bench")
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--hourly-rate", type=float)
    p = sub.add_parser("analyze")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    a = parser.parse_args()
    if a.command == "prepare":
        prepare(a.output)
    elif a.command == "reference":
        reference(json.loads(a.prompts.read_text()), a.output)
    elif a.command == "bench":
        bench(json.loads(a.prompts.read_text()), a.output, a.url, a.hourly_rate)
    else:
        analyze(a.results, a.reference)


if __name__ == "__main__":
    main()
