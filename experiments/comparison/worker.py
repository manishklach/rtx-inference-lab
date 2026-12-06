"""Single-burst GPU worker for the existing RTX binary streaming client."""
import argparse
import asyncio
import json
import os
import struct
import sys
import time
from importlib.metadata import version

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
EOS = {151643, 151645}


def adapter(name, cache=False, cached=None):
    model = MODEL
    if cached is not None:
        from huggingface_hub import snapshot_download
        model = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    if name == "vllm":
        from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
        from vllm.sampling_params import RequestOutputKind
        engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
            model=model, revision=REVISION, dtype="bfloat16", max_model_len=1280,
            max_num_seqs=100, enable_prefix_caching=cache, tensor_parallel_size=1))

        async def generate(req):
            params = SamplingParams(temperature=0, max_tokens=req.max_tokens,
                stop_token_ids=sorted(EOS), detokenize=False, output_kind=RequestOutputKind.DELTA)
            async for step in engine.generate({"prompt_token_ids": req.prompt_ids}, params, str(req.req_id)):
                if cached is not None and step.num_cached_tokens is not None:
                    cached[req.req_id] = step.num_cached_tokens
                yield list(step.outputs[0].token_ids)
    else:
        import sglang as sgl
        engine = sgl.Engine(model_path=model, revision=REVISION, dtype="bfloat16",
            context_length=1280, max_running_requests=100, tp_size=1,
            disable_radix_cache=not cache, stream_interval=1, stream_output=True,
            skip_tokenizer_init=True, attention_backend="triton")

        async def generate(req):
            stream = await engine.async_generate(input_ids=req.prompt_ids, stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=req.max_tokens,
                                     stop_token_ids=sorted(EOS), no_stop_trim=True))
            count = 0
            async for step in stream:
                if cached is not None:
                    cached[req.req_id] = step["meta_info"]["cached_tokens"]
                ids = list(step["output_ids"])
                count += len(ids)
                if step["meta_info"]["completion_tokens"] != count:
                    raise ValueError("SGLang stream lost or repeated token IDs")
                yield ids
    return generate, engine


async def serve(generate, output, metadata, lanes=4, count=100, finalize=None, transport=None):
    from wire import EVENT, HEADER, send, unpack_rows
    clients = asyncio.Queue()
    def connect(reader, writer):
        writer.write(b"R")
        clients.put_nowait((reader, writer))

    pending = bytearray()
    chunks = []
    frame_ids = []
    emissions = []
    def flush():
        if pending:
            if transport:
                emissions.append((time.perf_counter(), frame_ids.copy()))
                frame_ids.clear()
            send(output, b"E" + pending)
            pending.clear()

    async def generate_one(req):
        emitted = 0
        ended = False
        async for ids in generate(req):
            if ids:
                chunks.append(len(ids))
            for token in ids:
                if ended or not 0 <= token < 151936:
                    raise ValueError("Invalid generated token or token after completion")
                emitted += 1
                ended = emitted == req.max_tokens or token in EOS
                if not pending:
                    asyncio.get_running_loop().call_soon(flush)
                if transport:
                    frame_ids.append(req.req_id)
                pending.extend(EVENT.pack(req.req_id, token, ended))
        if not ended:
            raise ValueError(f"Engine ended request {req.req_id} early after {emitted} IDs")

    seen = set()
    arrivals = []
    inbox = asyncio.Queue()
    async def receive(reader):
        if transport == "prefix":
            from burst_policy import PrefixWire
            from rtx_benchmark import Request
            decoder = PrefixWire()
        else:
            decoder = None
        while True:
            size, = HEADER.unpack(await reader.readexactly(HEADER.size))
            packet = await reader.readexactly(size)
            arrival = time.perf_counter()
            rows = decoder.unpack(packet, Request) if decoder else unpack_rows(packet)
            inbox.put_nowait((arrival, rows))

    server = await asyncio.start_server(connect, "127.0.0.1", 0)
    output.write(f"READY {server.sockets[0].getsockname()[1]}\n".encode())
    output.flush()
    async with server:
        links = [await clients.get() for _ in range(lanes)]
        try:
            async with asyncio.TaskGroup() as group:
                readers = [group.create_task(receive(r)) for r, _ in links]
                while len(seen) < count:
                    arrival, rows = await inbox.get()
                    arrivals.append(arrival)
                    for req in rows:
                        if req.req_id in seen or not 0 <= req.req_id < count:
                            raise ValueError("Invalid burst request ID")
                        seen.add(req.req_id)
                        group.create_task(generate_one(req))
                for task in readers:
                    task.cancel()
            flush()
            if transport:
                metadata["upload"] = transport
                metadata["emission_frames"] = [(t-min(arrivals), ids) for t, ids in emissions]
            if finalize:
                metadata["cache_stats"] = finalize()
            send(output, b"T" + struct.pack("<dd", max(arrivals)-min(arrivals),
                time.perf_counter()-min(arrivals)) + json.dumps(
                dict(metadata, stream_chunk_sizes=chunks)).encode())
        finally:
            for _, writer in links:
                writer.close()


async def main(name, output, trial=None, transport=None):
    import torch
    from rtx_benchmark import random_dataset
    cache = bool(trial and trial.endswith('-on'))
    cached = {} if trial else None
    generate, engine = adapter(name, cache, cached)
    async def warm_one(req):
        async for _ in generate(req):
            pass
    await asyncio.gather(*(warm_one(req) for req in random_dataset(100, 512, 128, 0.8, 77)))
    finalize = None
    if trial:
        from peak_vram import PeakVRAM
        from rtx_benchmark import Request, shared_prefix_dataset
        rows = shared_prefix_dataset(100,384,128,128,0.8,0)
        if cache:
            if name == "vllm":
                await engine.reset_prefix_cache()
            else:
                if not (await engine.tokenizer_manager.flush_cache()).success:
                    raise RuntimeError('SGLang prefix cache flush failed')
        if trial.startswith("warm"):
            await warm_one(Request(0, rows[0].prompt_ids[:384] + [42,43], 1))
        cached.clear()
        meter = None if torch.version.hip else PeakVRAM()
        def finalize():
            if set(cached) != set(range(100)):
                raise ValueError("Missing per-request cached-token telemetry")
            stats = dict(hit_requests=sum(n > 0 for n in cached.values()),
                        reused_tokens=sum(cached.values()), requests=len(rows),
                        prompt_tokens=sum(len(r.prompt_ids) for r in rows),
                        cached_tokens_by_request=cached)
            if meter:
                stats['peak_device_bytes'] = meter.finish()
            return stats
    await serve(generate, output, dict(engine=name, version=version(name),
        model=MODEL, revision=REVISION, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), arch=getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
        device_bytes=torch.cuda.get_device_properties(0).total_memory, hip=torch.version.hip, prefix_cache=cache), finalize=finalize, transport=transport)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=["vllm", "sglang"])
    p.add_argument('--prefix-trial', choices=['cold-off','cold-on','warm-off','warm-on'])
    p.add_argument('--transport-profile', choices=['literal','prefix'])
    args = p.parse_args()
    sys.path.insert(0, "/tmp/final")
    # Libraries and child processes may log to stdout. Reserve the wire descriptor.
    with os.fdopen(os.dup(1), "wb") as output:
        os.dup2(2, 1)
        asyncio.run(main(args.engine, output, args.prefix_trial, args.transport_profile))
