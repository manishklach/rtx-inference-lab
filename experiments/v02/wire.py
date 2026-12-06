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
    from rtx_benchmark import Request

    if data[0] == 127:
        from burst_policy import unpack_shared_group
        return unpack_shared_group(data, Request)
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


def serve(capacity, budget, lanes, bucket_step, policies=(), profile_steps=False, socket_transport=False, comparison_warmup=False, prefix_trial=None, concurrency=None, tls_return=False, return_copies=1, compact_burst=False, window_return=False, striped=False, mirror=False, connection_bursts=1, upload_probe=False, redundant_upload=False, indexed_prefill=False, previous_frame=False):
    sys.path.insert(0, "/tmp/final")
    from qwen_compact import CompactQwen
    from rtx_benchmark import random_dataset

    if policies:
        from burst_policy import POLICIES, encode_events
    engine = CompactQwen(
        capacity=capacity, prefill_budget=budget, fused=True, bucket_step=bucket_step,
        fine_buckets=any(POLICIES[name].fine_buckets for name in policies),
        capture_fused_decode=any(POLICIES[name].decode_fusion for name in policies),
    )
    engine.indexed_prefill = indexed_prefill
    prior_packet = None
    steps = []
    emission_steps = []
    first_token_times = {}
    finished = 0
    start = None
    trial = 0

    def configure(index):
        policy = POLICIES[policies[index]]
        if any(POLICIES[name].cublaslt for name in policies):
            import torch
            torch.backends.cuda.preferred_blas_library('cublaslt' if policy.cublaslt else 'cublas')
        engine.budget = policy.budget
        for attr in ("mixed", "single_upload", "tail_projection", "fast_store", "fuse_updates", "decode_fusion", "early_budget", "fine_buckets"):
            setattr(engine, attr, getattr(policy, attr))
        return policy

    policy = configure(0) if comparison_warmup and policies else None
    if comparison_warmup:
        warm = random_dataset(100, 512, 128, 0.8, 77)
        if policy.short_first:
            warm.sort(key=lambda req: len(req.prompt_ids), reverse=policy.long_first)
        for req in warm:
            engine.add_request(req)
        engine.budget = policy.first_wave or policy.budget
        engine.step()
        engine.budget = policy.budget
        while engine.has_unfinished():
            engine.step()
    else:
        for r in random_dataset(1, 512, 128, 0.8, 77):
            engine.add_request(r)
        while engine.has_unfinished():
            engine.step()
    if policies and not comparison_warmup:
        policy = configure(0)
    if prefix_trial:
        import torch
        from prefix_cache import PrefixCache
        from rtx_benchmark import shared_prefix_dataset
        from rtx_benchmark import Request
        if prefix_trial.endswith("-on"):
            engine.prefix_cache = PrefixCache()
        if prefix_trial.startswith("warm"):
            prefix = shared_prefix_dataset(1, 384, 128, 128, 0.8, 0)[0].prompt_ids[:384]
            engine.add_request(Request(0, prefix + [42, 43], 1))
            while engine.has_unfinished():
                engine.step()
        if engine.prefix_cache is not None:
            engine.prefix_cache.reset_counts()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        from peak_vram import PeakVRAM
        device_memory = PeakVRAM()
    if connection_bursts > 1:
        initial_slots = engine.free.copy()
        initial_prefill = engine.just_prefilled
    inbox = queue.Queue()
    forward_stream = None

    if redundant_upload:
        from upload_groups import FirstCopy, HEADER as group_header
        first_copy = FirstCopy()
        group_lock = threading.Lock()

    def reader(stream):
        if any(POLICIES[name].prefix_wire for name in policies):
            from burst_policy import PrefixWire
            from rtx_benchmark import Request
            decoder = PrefixWire()
        else:
            decoder = None
        while (packet := read(stream)) is not None:
            received = time.perf_counter()
            if redundant_upload:
                sequence, group = group_header.unpack_from(packet)
                with group_lock:
                    if first_copy.accept(sequence, group):
                        rows = unpack_rows(packet[group_header.size:])
                        inbox.put((received, rows))
                continue
            packed = packet[0] == 0 or packet[0] & 128
            rows = decoder.unpack(packet, Request) if decoder and packed else unpack_rows(packet)
            inbox.put((received, rows))
        inbox.put(None)

    if lanes == 1:
        print("READY", flush=True)
        threading.Thread(target=reader, args=(sys.stdin.buffer,), daemon=True).start()
    else:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(lanes)
            if tls_return:
                import tls_return as channel
                context, ca, secret = channel.credentials()
                print("READY", listener.getsockname()[1], ca, secret, flush=True)
            else:
                print("READY", listener.getsockname()[1], flush=True)
            for lane in range(lanes):
                conn, _ = listener.accept()
                if lane == 0 and (policies or socket_transport):
                    conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                    forward_stream = conn.makefile("wb")
                stream = conn.makefile("rb")
                conn.sendall(b"R")
                threading.Thread(target=reader, args=(stream,), daemon=True).start()
    if tls_return:
        tls_channels = channel.accept(context, secret, return_copies)
        if window_return:
            writer = channel.WindowWriter(tls_channels[0][0])
    if upload_probe:
        for _ in range(4):
            if sys.stdin.buffer.readline() != b"CLOCK\n":
                raise RuntimeError("Missing clock probe")
            print(time.perf_counter(), flush=True)
    stripe_count = return_copies // (2 if mirror else 1) if striped else 1
    frame_number = 0
    tcp_samples = []
    request_arrivals = {}
    def admit(rows, received):
        for req in rows:
            if concurrency:
                request_arrivals[req.req_id] = received - start
            engine.add_request(req)

    first_step = True
    while True:
        if not engine.has_unfinished() or not inbox.empty():
            item = inbox.get()
            if item is None:
                return
            received, rows = item
            if start is None:
                start = received
            admit(rows, received)
            continue
        if first_step and policy and policy.first_wave:
            # Bound coalescing from first worker arrival, including unpack time.
            queued = sum(len(r.prompt_ids) for r in engine.waiting)
            while queued < policy.first_wave and len(engine.waiting) < capacity:
                remaining = start + 0.100 - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    item = inbox.get(timeout=remaining)
                except queue.Empty:
                    break
                if item is None:
                    return
                received, rows = item
                admit(rows, received)
                queued += sum(len(r.prompt_ids) for r in rows)
            engine.budget = policy.first_wave
        if profile_steps:
            admitting = bool(engine.waiting and engine.free and (
                engine.mixed or not engine.live or not engine.just_prefilled))
            kind = ("mixed" if engine.mixed and engine.live else "prefill") if admitting else "decode"
            before = time.perf_counter()
        pad_event = policy and policy.pad_admission and bool(engine.waiting and engine.free)
        events = engine.step()
        if profile_steps:
            computed = time.perf_counter()
            for event in events:
                first_token_times.setdefault(event.req_id, computed - start)
        if first_step and policy:
            engine.budget = policy.budget
        first_step = False
        forwarded = policy and policy.forwarded_return
        output = forward_stream if forwarded or socket_transport else sys.stdout.buffer
        if tls_return:
            lane = frame_number % stripe_count
            output = tls_channels[lane][1]
        packet = (encode_events(events) if forwarded or compact_burst or window_return or striped else
                  b"E" + b"".join(EVENT.pack(e.req_id, e.token_id, e.finished) for e in events))
        if pad_event or (policy and policy.stream_frame_bytes):
            packet = (b'P' + bytes([len(events)]) + packet[1:]).ljust(policy.stream_frame_bytes or 3072, b'\0')
        if previous_frame:
            current = packet
            if prior_packet is not None:
                packet = b"R" + HEADER.pack(len(prior_packet)) + prior_packet + current
            prior_packet = current
        if tls_return:
            info = tls_channels[lane][0].getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 104)
            tcp_samples.append(tuple(struct.unpack_from("=I", info, off)[0] for off in (24,68,80,100)))
        if concurrency:
            emission_steps.append((time.perf_counter() - start, [e.req_id for e in events]))
        if window_return:
            writer.send(packet, tcp_samples[-1], force=finished + sum(e.finished for e in events) == 100)
        else:
            send(output,packet)
        frame_number += 1
        if previous_frame and frame_number == 1:
            for index, (_, stream) in enumerate(tls_channels):
                if index % stripe_count != 0:
                    send(stream, b"F" + packet)
        if tls_return:
            for _, stream in tls_channels[lane+stripe_count::stripe_count]:
                send(stream, packet)
        if profile_steps:
            if prefix_trial:
                emission_steps.append((computed - start, [e.req_id for e in events]))
            steps.append((kind, len(events), computed - before, time.perf_counter() - computed))
        finished += sum(e.finished for e in events)
        if finished == 100:
            extra = b""
            if prefix_trial:
                stats = engine.prefix_cache.stats() if engine.prefix_cache is not None else {}
                stats.update(peak_device_bytes=device_memory.finish(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                             gpu=torch.cuda.get_device_name(), torch_version=torch.__version__)
                if profile_steps:
                    stats['emission_steps'] = emission_steps
                    stats['step_profile'] = steps
                if concurrency:
                    stats["emission_steps"] = emission_steps
                    stats["request_arrivals"] = request_arrivals
                    if upload_probe:
                        stats["worker_clock_origin"] = start
                if tls_return:
                    stats["tcp_unacked_rtt_us_cwnd_retrans"] = tcp_samples
                if window_return:
                    stats["return_flushes"] = [(ts-start,n) for ts,n in writer.flushes]
                extra = json.dumps(stats).encode()
            trailer = (
                b"T"
                + struct.pack("<dd", received - start, time.perf_counter() - start)
                + (json.dumps([steps, first_token_times]).encode() if profile_steps and not prefix_trial else extra)
            )
            if tls_return:
                for _, stream in tls_channels:
                    send(stream, trailer)
            else:
                send(output, trailer)
            finished, start = 0, None
            steps.clear()
            first_token_times.clear()
            trial += 1
            first_step = True
            if trial < connection_bursts:
                # Only the primed 384-token entry survives. Restore the initial idle
                # decoder slot order and isolate telemetry for each logical burst.
                if engine.has_unfinished() or set(engine.free) != set(initial_slots):
                    raise RuntimeError("Worker still owns live requests")
                engine.free[:] = initial_slots
                engine.just_prefilled = initial_prefill
                engine.prefix_cache.reset_counts()
                torch.cuda.reset_peak_memory_stats()
                device_memory = PeakVRAM()
                emission_steps.clear()
                request_arrivals.clear()
                tcp_samples.clear()
                frame_number = 0
                prior_packet = None
                print("NEXT", flush=True)
            if trial < len(policies):
                policy = configure(trial)


def client(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from rtx_benchmark import random_dataset
    from rtx_benchmark import arrival_times
    from rtx_benchmark import RequestRecord
    from rtx_benchmark import summarize

    clock = time.perf_counter
    rows = random_dataset(100, 512, 128, 0.8, 0)
    if args.prefix_trial:
        from rtx_benchmark import shared_prefix_dataset
        rows = shared_prefix_dataset(100, 384, 128, 128, 0.8, 0)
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
    if args.prefix_trial:
        ssh.extend(['-o', 'ConnectionAttempts=3'])
    command_ssh = list(ssh)
    if args.interactive_return:
        command_ssh[command_ssh.index('-T')] = '-tt'
        command_ssh.extend(['-e', 'none'])
    cmd = [
        *command_ssh,
        args.host,
        ("stty raw -echo && " if args.interactive_return else "")
        + f"cd /tmp/final && .venv/bin/python -u /tmp/wire.py --serve --capacity {args.capacity} "
        f"--budget {args.budget} --lanes {args.lanes} --bucket-step {args.bucket_step}"
        + (" --socket-transport" if args.socket_transport else "")
        + (" --prefix-trial " + args.prefix_trial if args.prefix_trial else "")
        + (" --comparison-warmup" if args.comparison_warmup else "")
        + (f" --concurrency {args.concurrency}" if args.concurrency else "")
        + (f" --tls-return --return-copies {args.return_copies}" if args.tls_port else "")
        + (" --window-return" if args.window_return else "")
        + (f" --connection-bursts {args.connection_bursts}" if args.connection_bursts > 1 else "")
        + (" --indexed-prefill" if args.indexed_prefill else "")
        + (" --previous-frame" if args.previous_frame else "")
        + (" --upload-probe" if args.upload_probe else "")
        + (" --redundant-upload" if args.redundant_upload else "")
        + (" --mirror" if args.mirror else "")
        + (" --striped" if args.striped else "")
        + (" --compact-burst" if args.compact_burst else "")
        + (" --profile-steps" if args.profile_steps else "")
        + (" --policies " + ",".join(args.policies) if args.policies else "")
        + (" 2>/tmp/wire-pty.log" if args.interactive_return else ""),
    ]
    if args.external_engine:
        name = args.external_engine
        cmd[-1] = f"cd /tmp/final && /tmp/{name}-venv/bin/python -u /tmp/comparison_worker.py {name}"
        if args.transport_profile:
            cmd[-1] += " --transport-profile " + args.transport_profile
        if args.interactive_return:
            cmd[-1] = "stty raw -echo && " + cmd[-1] + " 2>/tmp/wire-pty.log"
        if args.prefix_trial:
            cmd[-1] += " --prefix-trial " + args.prefix_trial
    if args.prefix_trial:
        cmd[-1] = "export HF_HUB_OFFLINE=1; " + cmd[-1]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    args.out.mkdir(parents=True, exist_ok=True)
    links = []
    success = False
    tunnel = None
    sockets = []
    tls_channels = []
    race = None
    try:
        for line in proc.stdout:
            if line.split()[:1] == [b"READY"]:
                break
        else:
            raise RuntimeError("Server exited before warmup completed")
        streams = [proc.stdin]
        if args.lanes > 1:
            port = int(line.split()[1])
            if args.socket_transport:
                # Bind the SSH listener to loopback. Only the existing authenticated
                # SSH port is exposed on the remote machine.
                with socket.socket() as reserve:
                    reserve.bind(("127.0.0.1", 0))
                    local_port = reserve.getsockname()[1]
                tunnel = subprocess.Popen([*ssh, "-N", "-o", "ExitOnForwardFailure=yes",
                    "-L", f"127.0.0.1:{local_port}:127.0.0.1:{port}", args.host])
                deadline = clock() + 30
                streams = []
                for lane in range(args.lanes):
                    while True:
                        try:
                            sock = socket.create_connection(("127.0.0.1", local_port), timeout=1)
                            break
                        except OSError:
                            if clock() >= deadline or tunnel.poll() is not None:
                                raise
                            time.sleep(.05)
                    sock.settimeout(None)
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    sockets.append(sock)
                    if sock.recv(1) != b"R":
                        raise RuntimeError("SSH socket forwarding unavailable")
                    streams.append(sock.makefile("wb"))
                return_stream = sockets[0].makefile("rb")
            for _ in range(0 if args.socket_transport else args.lanes):
                link = subprocess.Popen(
                    [*ssh, "-W", f"127.0.0.1:{port}", args.host],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
                links.append(link)
                if link.stdout.read(1) != b"R":
                    raise RuntimeError("SSH forwarding unavailable")
            if not args.socket_transport:
                streams = [link.stdin for link in links]
        if args.tls_port:
            sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v08"))
            import tls_return as channel
            ca, secret = line.split()[2:]
            for _ in range(args.return_copies):
                tls_channels.append(channel.connect(args.host.rsplit("@",1)[-1], args.tls_port, ca, secret))
        if args.upload_probe:
            offsets = []
            for _ in range(4):
                before = clock()
                proc.stdin.write(b"CLOCK\n")
                proc.stdin.flush()
                worker_time = float(proc.stdout.readline())
                after = clock()
                offsets.append((worker_time-after, worker_time-before))
            offset_low = max(pair[0] for pair in offsets)
            offset_high = min(pair[1] for pair in offsets)
            if offset_low > offset_high:
                raise ValueError("Worker clock offsets disagree")
        previous_last = None
        for trial in range(args.repeats):
            if trial and args.connection_bursts > 1:
                if proc.stdout.readline().strip() != b"NEXT":
                    raise RuntimeError("Worker did not reset between bursts")
            if len(tls_channels) > 1:
                race = channel.first_frames([s for _, s in tls_channels], read,
                    len(tls_channels)//(2 if args.mirror else 1) if args.striped else 1)
            policy = None
            if args.policies:
                from burst_policy import POLICIES, decode_events, pack18
                policy = POLICIES[args.policies[0 if args.connection_bursts > 1 else trial]]
            times = arrival_times(
                100, 1.8 if args.paced else float("inf"), 1, random.Random(0)
            )
            records = [
                RequestRecord(r.req_id, len(r.prompt_ids), t, [])
                for r, t in zip(rows, times)
            ]
            tokens = [[] for _ in rows]
            start = clock()
            upload_rows = (sorted(rows, key=lambda r: len(r.prompt_ids), reverse=policy.long_first)
                           if policy and policy.short_first else rows)

            limited = args.concurrency is not None and args.concurrency < len(rows)
            if limited:
                queues = [queue.Queue() for _ in streams]
                next_row = next_lane = 0

                def schedule(count, offered):
                    nonlocal next_row, next_lane
                    stop = min(len(rows), next_row + count)
                    while next_row < stop:
                        group = upload_rows[next_row:min(next_row + args.group, stop)]
                        for req in group:
                            records[req.req_id].arrival_time = offered
                        queues[next_lane].put(group)
                        next_row += len(group)
                        next_lane = (next_lane + 1) % len(streams)
                    if next_row == len(rows):
                        for q in queues:
                            q.put(None)

                schedule(args.concurrency, 0.0)

            if args.redundant_upload:
                from burst_policy import pack_shared_group
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "upload"))
                from upload_groups import packets
                groups = packets(upload_rows, trial, pack_shared_group)

            def upload(lane, stream):
                if args.redundant_upload:
                    send(stream, groups[lane])
                    send(stream, groups[(lane+1) % 4])
                    return
                if args.sharded_upload:
                    from burst_policy import pack_shared_group
                    size = (len(rows)+len(streams)-1)//len(streams)
                    group = upload_rows[lane*size:(lane+1)*size]
                    if group:
                        send(stream, pack_shared_group(group))
                    return
                if args.compact_burst:
                    if lane == 0:
                        send(stream, pack_rows(upload_rows))
                    return
                if (policy and policy.prefix_wire) or args.transport_profile == "prefix":
                    from burst_policy import PrefixWire
                    encode = PrefixWire().pack
                else:
                    encode = pack18 if policy and policy.narrow_ids else pack_rows
                if limited:
                    while (group := queues[lane].get()) is not None:
                        send(stream, encode(group))
                    return
                size = 1 if args.paced else args.group
                for i in range(lane * size, len(rows), size * len(streams)):
                    if args.paced:
                        time.sleep(max(0, start + times[i] - clock()))
                    group = upload_rows[i : i + size]
                    send(stream, encode(group))

            senders = [
                threading.Thread(target=upload, args=(i, s))
                for i, s in enumerate(streams)
            ]
            for sender in senders:
                sender.start()
            done = set()
            output = links[0].stdout if policy and policy.forwarded_return and links else proc.stdout
            if args.socket_transport:
                output = return_stream
            if tls_channels:
                output = tls_channels[0][1]
            while len(done) < len(rows):
                packet = next(race) if race else read(output)
                elapsed = clock() - start
                if packet and packet[:1] == b"P":
                    count = packet[1]
                    if not count or 2 + EVENT.size * count > len(packet):
                        raise ValueError("Invalid padded event count")
                    packet = b"E" + packet[2:2 + EVENT.size * count]
                if not packet or packet[:1] not in (b"E",b"B"):
                    raise RuntimeError("Expected token events")
                events = decode_events(packet[1:]) if packet[:1] == b"B" else EVENT.iter_unpack(packet[1:])
                previously_done = len(done)
                for i, t, end in events:
                    tokens[i].append(t)
                    records[i].token_times.append(elapsed)
                    if end:
                        done.add(i)
                if limited and next_row < len(rows) and len(done) > previously_done:
                    schedule(len(done) - previously_done, elapsed)
            timing = next(race) if race else read(output)
            if timing[:1] != b"T":
                raise RuntimeError("Missing worker timing")
            if args.connection_bursts > 1 and race:
                # Consume the terminal yield and drain every copy before reuse.
                if next(race, None) is not None:
                    raise RuntimeError("Unexpected frame following trailer")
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
            if args.prefix_trial:
                result["prefix_trial"] = args.prefix_trial
                result["cache_stats"] = json.loads(timing[17:])
            if args.external_engine:
                result["external"] = json.loads(timing[17:])
                if args.prefix_trial:
                    result["cache_stats"] = result["external"].pop("cache_stats")
                for key in ("capacity", "budget", "bucket_step"):
                    result.pop(key)
            if args.concurrency:
                result["concurrency"] = args.concurrency
            if args.connection_bursts > 1:
                result["connection_burst"] = trial + 1
                result["idle_since_last_token_s"] = None if previous_last is None else start - previous_last
                previous_last = start + elapsed
            if args.indexed_prefill or args.previous_frame:
                result.update(indexed_prefill=args.indexed_prefill, previous_frame=args.previous_frame)
            if args.upload_probe:
                stats = result["cache_stats"]
                arrivals = list(stats["request_arrivals"].values())
                last_worker = stats["worker_clock_origin"] + max(arrivals)
                result["worker_upload_spread_ms"] = 1000*(max(arrivals)-min(arrivals))
                result["submit_to_last_upload_ms_bounds"] = [
                    max(result["worker_upload_spread_ms"], 1000*(last_worker-offset_high-start)),
                    1000*(last_worker-offset_low-start)]
                result["redundant_upload"] = args.redundant_upload
                result["clock_probe_offsets_s"] = offsets
            if args.compact_burst:
                result["compact_burst"] = True
            if args.tls_port:
                result["tls_return"] = True
                result["return_copies"] = args.return_copies
                result["window_return"] = args.window_return
                result["striped"] = args.striped
                result["mirror"] = args.mirror
            if args.sharded_upload:
                result["sharded_upload"] = True
            if args.socket_transport:
                result['socket_transport'] = True
            if args.interactive_return:
                result["interactive_return"] = True
            if args.profile_steps and not args.prefix_trial:
                result["step_profile"], result["worker_first_token_s"] = json.loads(timing[17:])
            mode = "paced" if args.paced else "burst"
            if policy and not args.external_engine:
                result.update(policy=args.policies[0 if args.connection_bursts > 1 else trial], budget=policy.budget)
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
        for tls_socket, tls_stream in tls_channels:
            tls_stream.close()
            tls_socket.close()
        if tunnel is not None:
            tunnel.terminate()
            tunnel.wait()
            for sock in sockets:
                sock.close()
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
    p.add_argument("--comparison-warmup", action="store_true")
    p.add_argument("--prefix-trial", choices=["cold-off","cold-on","warm-off","warm-on"])
    p.add_argument("--external-engine", choices=["vllm", "sglang"])
    p.add_argument("--transport-profile", choices=["literal", "prefix"])
    p.add_argument("--socket-transport", action="store_true", help="Use loopback sockets over a single encrypted SSH tunnel")
    p.add_argument("--interactive-return", action="store_true", help="Raw PTY for the output SSH channel")
    p.add_argument("--profile-steps", action="store_true")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--concurrency", type=int, choices=range(1,101), metavar="1..100")
    p.add_argument("--connection-bursts", type=int, default=1)
    p.add_argument("--indexed-prefill", action="store_true")
    p.add_argument("--previous-frame", action="store_true")
    p.add_argument("--upload-probe", action="store_true")
    p.add_argument("--redundant-upload", action="store_true")
    p.add_argument("--mirror", action="store_true", help="Duplicate each stripe on a second connection")
    p.add_argument("--striped", action="store_true")
    p.add_argument("--sharded-upload", action="store_true")
    p.add_argument("--window-return", action="store_true")
    p.add_argument("--compact-burst", action="store_true", help="Single compressed upload and packed token frames for C=100")
    p.add_argument("--return-copies", type=int, choices=range(1,13), default=1)
    p.add_argument("--tls-port", type=int, help="Mapped port for the authenticated TLS return path")
    p.add_argument("--tls-return", action="store_true", help=argparse.SUPPRESS)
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
        args.repeats = max(args.connection_bursts, len(args.policies))
    if (args.interactive_return or args.socket_transport) and args.lanes < 2:
        p.error("Interactive return requires separate upload lanes")
    if args.prefix_trial and len(args.policies) != 1:
        p.error("Prefix comparison requires a single custom policy in a fresh worker")
    if args.comparison_warmup and not args.policies:
        p.error("Comparison warmup requires a named policy")
    if args.connection_bursts < 1 or (args.connection_bursts > 1 and
            (args.concurrency != 100 or not (args.tls_port or args.tls_return) or
             not args.mirror or not args.striped or args.policies != ["wave-prefix"])):
        p.error("Connection reuse requires the striped mirrored C=100 wave-prefix trial")
    if (args.upload_probe and args.connection_bursts < 2) or (args.redundant_upload and
            (not args.upload_probe or not (args.sharded_upload or args.serve))):
        p.error("Upload probes require warm bursts; redundant upload requires sharded prompts")
    if args.previous_frame and not args.striped:
        p.error("Previous-frame copies require striped delivery")
    if args.mirror and (not args.striped or args.return_copies % 2):
        p.error("Mirroring requires even striped channel count")
    if args.striped and (args.return_copies < 2 or not (args.tls_port or args.tls_return)):
        p.error("Striping requires multiple TLS channels")
    if args.sharded_upload and (args.concurrency != 100 or args.compact_burst):
        p.error("Sharded upload requires a C=100 burst")
    if args.window_return and (not (args.tls_port or args.tls_return) or args.return_copies != 1):
        p.error("Window-based batching requires a single TLS return channel")
    if args.compact_burst and args.concurrency != 100:
        p.error("Compact burst requires 100 simultaneous requests")
    if (args.tls_port or args.tls_return) and (args.concurrency != 100 or args.interactive_return
            or args.socket_transport or args.external_engine or args.lanes != 4):
        p.error("TLS trials require the four-lane concurrency-100 variant")
    if args.concurrency and (args.policies != ["wave-prefix"] or args.prefix_trial != "warm-on"
                             or args.profile_steps or args.external_engine):
        p.error("Concurrency sweep requires the primed wave-prefix policy")
    if args.transport_profile and (args.external_engine != "vllm" or args.prefix_trial != "warm-on"):
        p.error("Transport profiling requires primed vLLM")
    if args.external_engine and (args.policies != ["wire"] or args.lanes != 4
            or args.group != 4 or args.profile_steps or args.serve or (args.interactive_return and not args.transport_profile)
            or args.socket_transport):
        p.error("External comparison requires --policies wire --lanes 4 --group 4 and standard transport")
    if args.serve:
        serve(args.capacity, args.budget, args.lanes, args.bucket_step, args.policies, args.profile_steps, args.socket_transport, args.comparison_warmup, args.prefix_trial, args.concurrency, args.tls_return, args.return_copies, args.compact_burst, args.window_return, args.striped, args.mirror, args.connection_bursts, args.upload_probe, args.redundant_upload, args.indexed_prefill, args.previous_frame)
    else:
        client(args)
