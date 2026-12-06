"""Remote HTTP client. Save raw deliveries before comparing policies."""

import gzip
import hashlib
import http.client
import json
from pathlib import Path
from statistics import median
import struct
import time
from urllib.parse import urlsplit

import numpy as np

from .gpu import MODEL, SUFFIX
from .replay import ROOT, summarize


def request(conn, route, model, prompt, limit=8192):
    body = json.dumps(
        dict(
            model=model,
            messages=[dict(role="user", content=prompt)],
            max_tokens=limit,
            temperature=0,
            stream=True,
            stream_options=dict(include_usage=True, token_ids=True),
        )
    )
    start = time.perf_counter()
    conn.request("POST", route, body=body, headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {response.read(1024)!r}")
    times, ids, pieces = [], [], []
    reason = window = usage = None
    done = False
    for line in response:
        now = time.perf_counter() - start
        if not line.startswith(b"data:"):
            continue
        value = line[5:].strip()
        if value == b"[DONE]":
            done = True
            continue
        event = json.loads(value)
        if "error" in event:
            raise RuntimeError(str(event["error"]))
        if not event["choices"]:
            usage = event["usage"]
            window = event.get("lab_worker_window")
            continue
        choice = event["choices"][0]
        delta = choice["delta"]
        pieces.append(delta.get("content", ""))
        if "token_id" in delta:
            ids.append(delta["token_id"])
            times.append(now)
        if choice["finish_reason"]:
            reason = choice["finish_reason"]
    if not done or not usage or not reason or not ids:
        raise ValueError("Incomplete HTTP token trace")
    if usage["completion_tokens"] != len(ids) + (reason == "stop"):
        raise ValueError("Usage disagrees with token stream")
    return dict(
        model=model,
        ids=ids,
        text="".join(pieces),
        times=times,
        finish=reason,
        usage=usage,
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        worker_window=window,
        elapsed=time.perf_counter() - start,
    )


def metrics(trace):
    times = trace["times"]
    return dict(
        last_1000_tps=1000 / (times[-1] - times[-1001]) if len(times) > 1000 else None,
        ttft_ms=1000 * times[0],
        gap_p99_ms=(
            float(np.percentile(np.diff(times) * 1000, 99)) if len(times) > 1 else None
        ),
        end_to_end_tps=len(times) / times[-1],
    )


def signature(ids, text, reason):
    packed = struct.pack(f"<{len(ids)}I", *ids)
    return {
        "ids_sha256": hashlib.sha256(packed).hexdigest(),
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "finish": reason,
    }


def workload(name):
    if name == "v011":
        prompts = {
            "code": json.loads((ROOT / "long_answers/prompts.json").read_text())["code"]
        }
        ref = json.loads((ROOT / "long_answers/results/qwen/code-1.json").read_text())
        ids = [t for _, _, group in ref["chunks"] for t in group]
        references = {"code": signature(ids, ref["text"], "length")}
    else:
        prompts = json.loads(
            Path(__file__).with_name("prompts.json").read_text(encoding="utf-8-sig")
        )
        references = json.loads(Path(__file__).with_name("references.json").read_text())
    return prompts, references


def analyze(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "campaign.json").read_text())
    name = manifest["workload"]
    count = manifest["pairs"]
    rate = manifest["hourly_rate"]
    prompts, references = workload(name)
    pairs, requests = [], []
    for i in range(count):
        prompt = list(prompts)[i % len(prompts)]
        pair = {"exact": True}
        for arm in ("control", "candidate"):
            with gzip.open(folder / f"{i+1:03}-{prompt}-{arm}.json.gz", "rt") as f:
                t = json.load(f)
            if (
                t["prompt_sha256"]
                != hashlib.sha256(prompts[prompt].encode()).hexdigest()
                or t["model"] != (MODEL if arm == "control" else SUFFIX)
                or len(t["ids"]) != len(t["times"])
                or not t["ids"]
                or not np.all(np.isfinite(t["times"]))
                or np.any(np.diff(t["times"]) < 0)
            ):
                raise ValueError(f"Invalid trace in pair {i+1} for {arm}")
            m = metrics(t)
            exact = all(
                references[prompt][k] == v
                for k, v in signature(t["ids"], t["text"], t["finish"]).items()
            )
            pair[arm] = m
            pair["exact"] &= exact
            qualified = (
                exact
                and m["ttft_ms"] <= 635
                and m["gap_p99_ms"] is not None
                and m["gap_p99_ms"] < 54
            )
            requests.append(
                dict(
                    pair=i + 1,
                    prompt=prompt,
                    arm=arm,
                    exact=exact,
                    qualified=qualified,
                    elapsed=t["elapsed"],
                    tokens=len(t["ids"]),
                    **m,
                )
            )
        pairs.append(pair)
    result = (
        summarize(pairs)
        if name == "v011"
        else {"pairs": count, "exact_pairs": sum(p["exact"] for p in pairs)}
    )
    result.update(
        manifest,
        campaign_compute_usd=(
            manifest["elapsed_seconds"] * rate / 3600 if rate else None
        ),
    )
    result["http"] = {}
    for arm in ("control", "candidate"):
        rows = [r for r in requests if r["arm"] == arm]
        good = sum(r["qualified"] for r in rows)
        cost = sum(r["elapsed"] for r in rows) * (rate or 0) / 3600
        stats = {}
        for key in ("ttft_ms", "gap_p99_ms", "end_to_end_tps"):
            values = [r[key] for r in rows if r[key] is not None]
            stats[key] = median(values) if values else None
        result["http"][arm] = dict(
            qualified=good,
            requests=len(rows),
            exact=sum(r["exact"] for r in rows),
            qualified_per_timed_compute_dollar=good / cost if cost else None,
            **stats,
        )
    (folder / "requests.json").write_text(json.dumps(requests, indent=2))
    (folder / "report.json").write_text(json.dumps(result, indent=2))
    return result


def run(args):
    prompts, _ = workload(args.workload)
    count = (
        args.pairs if args.pairs is not None else (4 if args.workload == "v011" else 32)
    )
    if count < 1 or (args.hourly_rate is not None and args.hourly_rate <= 0):
        raise ValueError("Pair count and hourly rate must be positive")
    target = urlsplit(args.url)
    if target.scheme not in ("http", "https") or not target.hostname:
        raise ValueError("Expected an HTTP endpoint URL")
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=False)
    conn = (
        http.client.HTTPConnection
        if target.scheme == "http"
        else http.client.HTTPSConnection
    )(target.hostname, target.port, timeout=240)
    route = target.path.rstrip("/") + "/v1/chat/completions"
    campaign = time.perf_counter()
    try:
        for i in range(count):
            name = list(prompts)[i % len(prompts)]
            order = ["control", "candidate"]
            if (i // len(prompts)) % 2:
                order.reverse()
            for arm in order:
                trace = request(
                    conn, route, MODEL if arm == "control" else SUFFIX, prompts[name]
                )
                path = folder / f"{i+1:03}-{name}-{arm}.json.gz"
                with gzip.open(path, "wt", encoding="utf8") as f:
                    json.dump(trace, f, separators=(",", ":"))
            print(f"{i+1}/{count} {name}", flush=True)
    finally:
        conn.close()
    manifest = dict(
        workload=args.workload,
        pairs=count,
        hourly_rate=args.hourly_rate,
        elapsed_seconds=time.perf_counter() - campaign,
    )
    (folder / "campaign.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(analyze(folder)["http"], indent=2))
