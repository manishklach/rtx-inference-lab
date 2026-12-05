"""Persistent SSH benchmark. Binary frames carry all prompts and every generated token."""

import argparse
import array
import json
import queue
import random
import socket
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

HEADER = struct.Struct("<I")
ROW = struct.Struct("<HHH")
EVENT = struct.Struct("<HIB")


def send(stream, data):
    stream.write(HEADER.pack(len(data)) + data)
    stream.flush()


def read(stream):
    header = stream.read(HEADER.size)
    if not header:
        return None
    if len(header) != HEADER.size:
        raise EOFError("Truncated frame header")
    size = HEADER.unpack(header)[0]
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Truncated frame body")
    return data


def pack_rows(rows):
    ids = array.array("I", (t for r in rows for t in r.prompt_ids))
    if sys.byteorder != "little":
        ids.byteswap()
    meta = b"".join(ROW.pack(r.req_id, r.max_tokens, len(r.prompt_ids)) for r in rows)
    return bytes([len(rows)]) + meta + zlib.compress(ids.tobytes(), 1)


def unpack_rows(data):
    from bench.types import Request

    if data[0] & 128:
        from burst_policy import unpack18
        return unpack18(data, Request)
    n = data[0]
    offset = 1 + n * ROW.size
    ids = array.array("I")
    ids.frombytes(zlib.decompress(data[offset:]))
    if sys.byteorder != "little":
        ids.byteswap()
    rows = []
    pos = 0
    for i, limit, length in ROW.iter_unpack(data[1:offset]):
        rows.append(Request(i, ids[pos : pos + length].tolist(), limit))
        pos += length
    if pos != len(ids):
        raise ValueError("Prompt token count disagrees with frame")
    return rows


def serve(capacity, budget, lanes, bucket_step, policies=(), profile_steps=False):
    sys.path.insert(0, "/tmp/final")
    from qwen_compact import CompactQwen
    from bench.datasets import random_dataset

    engine = CompactQwen(
        capacity=capacity, prefill_budget=budget, fused=True, bucket_step=bucket_step
    )
    for r in random_dataset(1, 512, 128, 0.8, 77):
        engine.add_request(r)
    while engine.has_unfinished():
        engine.step()
    inbox = queue.Queue()
    forward_stream = None

    def reader(stream):
        while (packet := read(stream)) is not None:
            received = time.perf_counter()
            inbox.put((received, unpack_rows(packet)))
        inbox.put(None)

    if lanes == 1:
        print("READY", flush=True)
        threading.Thread(target=reader, args=(sys.stdin.buffer,), daemon=True).start()
    else:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(lanes)
            print("READY", listener.getsockname()[1], flush=True)
            for lane in range(lanes):
                conn, _ = listener.accept()
                if lane == 0 and policies:
                    conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                    forward_stream = conn.makefile("wb")
                stream = conn.makefile("rb")
                conn.sendall(b"R")
                threading.Thread(target=reader, args=(stream,), daemon=True).start()
    steps = []
    finished = 0
    start = None
    trial = 0
    if policies:
        from burst_policy import POLICIES, encode_events
        engine.budget = POLICIES[policies[0]].budget
        engine.mixed = POLICIES[policies[0]].mixed
        engine.single_upload = POLICIES[policies[0]].single_upload
    while True:
        if not engine.has_unfinished() or not inbox.empty():
            item = inbox.get()
            if item is None:
                return
            received, rows = item
            if start is None:
                start = received
            for r in rows:
                engine.add_request(r)
            continue
        if profile_steps:
            admitting = bool(engine.waiting and engine.free and (
                engine.mixed or not engine.live or not engine.just_prefilled))
            kind = ("mixed" if engine.mixed and engine.live else "prefill") if admitting else "decode"
            before = time.perf_counter()
        events = engine.step()
        if profile_steps:
            computed = time.perf_counter()
        forwarded = policies and POLICIES[policies[trial]].forwarded_return
        output = forward_stream if forwarded else sys.stdout.buffer
        packet = (encode_events(events) if forwarded else
                  b"E" + b"".join(EVENT.pack(e.req_id, e.token_id, e.finished) for e in events))
        send(output,packet)
        if profile_steps:
            steps.append((kind, len(events), computed - before, time.perf_counter() - computed))
        finished += sum(e.finished for e in events)
        if finished == 100:
            send(
                output,
                b"T"
                + struct.pack("<dd", received - start, time.perf_counter() - start)
                + (json.dumps(steps).encode() if profile_steps else b""),
            )
            finished, start = 0, None
            steps.clear()
            trial += 1
            if trial < len(policies):
                engine.budget = POLICIES[policies[trial]].budget
                engine.mixed = POLICIES[policies[trial]].mixed
                engine.single_upload = POLICIES[policies[trial]].single_upload


def client(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "huang-reference"))
    from bench.datasets import random_dataset
    from bench.driver import arrival_times
    from bench.types import RequestRecord
    from bench.metrics import summarize

    clock = time.perf_counter
    rows = random_dataset(100, 512, 128, 0.8, 0)
    ssh = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "UserKnownHostsFile=" + args.known_hosts,
        "-i",
        args.key,
        "-p",
        args.port,
    ]
    cmd = [
        *ssh,
        args.host,
        f"cd /tmp/final && .venv/bin/python -u /tmp/wire.py --serve --capacity {args.capacity} "
        f"--budget {args.budget} --lanes {args.lanes} --bucket-step {args.bucket_step}"
        + (" --profile-steps" if args.profile_steps else "")
        + (" --policies " + ",".join(args.policies) if args.policies else ""),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    args.out.mkdir(parents=True, exist_ok=True)
    links = []
    success = False
    try:
        for line in proc.stdout:
            if line.split()[:1] == [b"READY"]:
                break
        else:
            raise RuntimeError("Server exited before warmup completed")
        streams = [proc.stdin]
        if args.lanes > 1:
            port = int(line.split()[1])
            for _ in range(args.lanes):
                link = subprocess.Popen(
                    [*ssh, "-W", f"127.0.0.1:{port}", args.host],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
                links.append(link)
                if link.stdout.read(1) != b"R":
                    raise RuntimeError("SSH forwarding unavailable")
            streams = [link.stdin for link in links]
        for trial in range(args.repeats):
            policy = None
            if args.policies:
                from burst_policy import POLICIES, decode_events, pack18
                policy = POLICIES[args.policies[trial]]
            times = arrival_times(
                100, 1.8 if args.paced else float("inf"), 1, random.Random(0)
            )
            records = [
                RequestRecord(r.req_id, len(r.prompt_ids), t, [])
                for r, t in zip(rows, times)
            ]
            tokens = [[] for _ in rows]
            start = clock()
            upload_rows = (sorted(rows,key=lambda r: len(r.prompt_ids))
                           if policy and policy.short_first else rows)

            def upload(lane, stream):
                size = 1 if args.paced else args.group
                for i in range(lane * size, len(rows), size * len(streams)):
                    if args.paced:
                        time.sleep(max(0, start + times[i] - clock()))
                    group = upload_rows[i : i + size]
                    send(stream, pack18(group) if policy and policy.narrow_ids else pack_rows(group))

            senders = [
                threading.Thread(target=upload, args=(i, s))
                for i, s in enumerate(streams)
            ]
            for sender in senders:
                sender.start()
            done = set()
            output = links[0].stdout if policy and policy.forwarded_return else proc.stdout
            while len(done) < len(rows):
                packet = read(output)
                elapsed = clock() - start
                if not packet or packet[:1] not in (b"E",b"B"):
                    raise RuntimeError("Expected token events")
                events = decode_events(packet[1:]) if packet[:1] == b"B" else EVENT.iter_unpack(packet[1:])
                for i, t, end in events:
                    tokens[i].append(t)
                    records[i].token_times.append(elapsed)
                    if end:
                        done.add(i)
            timing = read(output)
            if timing[:1] != b"T":
                raise RuntimeError("Missing worker timing")
            arrival_span, worker_span = struct.unpack("<dd", timing[1:17])
            for sender in senders:
                sender.join()
            summary = summarize(records, elapsed, [50, 99])
            result = dict(
                summary=summary,
                capacity=args.capacity,
                budget=args.budget,
                group=1 if args.paced else args.group,
                trial=trial + 1,
                lanes=args.lanes,
                bucket_step=args.bucket_step,
                worker_arrival_span_s=arrival_span,
                worker_span_s=worker_span,
                tokens=tokens,
                records=[vars(r) for r in records],
            )
            if args.profile_steps:
                result["step_profile"] = json.loads(timing[17:])
            mode = "paced" if args.paced else "burst"
            if policy:
                result.update(policy=args.policies[trial], budget=policy.budget)
            (args.out / f"binary-{mode}-{trial + 1}.json").write_text(
                json.dumps(result)
            )
            print(
                mode,
                trial + 1,
                summary["output_throughput"],
                summary["ttft_ms"]["p50"],
                summary["itl_ms"]["p99"],
                worker_span,
                flush=True,
            )
        success = True
    finally:
        if not success:
            proc.terminate()
            for link in links:
                link.terminate()
        for link in links:
            link.stdin.close()
        proc.stdin.close()
        proc.wait()
        for link in links:
            link.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--profile-steps", action="store_true")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--capacity", type=int, default=100)
    p.add_argument("--budget", type=int, default=8192)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--group", type=int, default=8, choices=range(1, 101))
    p.add_argument("--lanes", type=int, default=1, choices=range(1, 9))
    p.add_argument("--bucket-step", type=int, default=0)
    p.add_argument("--paced", action="store_true")
    p.add_argument("--policies", default="", help="Comma-separated burst policies, one per trial")
    p.add_argument("--out", type=Path, default=Path("experiments/v02/results"))
    for name in ("host", "port", "key", "known-hosts"):
        p.add_argument("--" + name)
    args = p.parse_args()
    args.policies = args.policies.split(",") if args.policies else []
    if args.policies:
        if not args.serve:
            sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"experiments/v03"))
        from burst_policy import POLICIES
        if (args.paced or any(name not in POLICIES for name in args.policies)
            or (args.lanes == 1 and any(POLICIES[n].forwarded_return for n in args.policies))):
            p.error("Select known policies for a simultaneous burst")
        args.repeats = len(args.policies)
    if args.serve:
        serve(args.capacity, args.budget, args.lanes, args.bucket_step, args.policies, args.profile_steps)
    else:
        client(args)
