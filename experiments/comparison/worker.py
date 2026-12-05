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


def adapter(name):
    if name == "vllm":
        from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
        from vllm.sampling_params import RequestOutputKind
        engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
            model=MODEL, revision=REVISION, dtype="bfloat16", max_model_len=1280,
            max_num_seqs=100, enable_prefix_caching=False, tensor_parallel_size=1))

        async def generate(req):
            params = SamplingParams(temperature=0, max_tokens=req.max_tokens,
                stop_token_ids=sorted(EOS), detokenize=False, output_kind=RequestOutputKind.DELTA)
            async for step in engine.generate({"prompt_token_ids": req.prompt_ids}, params, str(req.req_id)):
                yield list(step.outputs[0].token_ids)
    else:
        import sglang as sgl
        engine = sgl.Engine(model_path=MODEL, revision=REVISION, dtype="bfloat16",
            context_length=1280, max_running_requests=100, tp_size=1,
            disable_radix_cache=True, stream_interval=1, stream_output=True,
            skip_tokenizer_init=True, attention_backend="triton")

        async def generate(req):
            stream = await engine.async_generate(input_ids=req.prompt_ids, stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=req.max_tokens,
                                     stop_token_ids=sorted(EOS), no_stop_trim=True))
            count = 0
            async for step in stream:
                ids = list(step["output_ids"])
                count += len(ids)
                if step["meta_info"]["completion_tokens"] != count:
                    raise ValueError("SGLang stream lost or repeated token IDs")
                yield ids
    return generate, engine


async def serve(generate, output, metadata, lanes=4, count=100):
    from wire import EVENT, HEADER, send, unpack_rows
    clients = asyncio.Queue()
    def connect(reader, writer):
        writer.write(b"R")
        clients.put_nowait((reader, writer))

    pending = bytearray()
    chunks = []
    def flush():
        if pending:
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
                pending.extend(EVENT.pack(req.req_id, token, ended))
        if not ended:
            raise ValueError(f"Engine ended request {req.req_id} early after {emitted} IDs")

    seen = set()
    arrivals = []
    inbox = asyncio.Queue()
    async def receive(reader):
        while True:
            size, = HEADER.unpack(await reader.readexactly(HEADER.size))
            packet = await reader.readexactly(size)
            inbox.put_nowait((time.perf_counter(), unpack_rows(packet)))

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
            send(output, b"T" + struct.pack("<dd", max(arrivals)-min(arrivals),
                time.perf_counter()-min(arrivals)) + json.dumps(
                dict(metadata, stream_chunk_sizes=chunks)).encode())
        finally:
            for _, writer in links:
                writer.close()


async def main(name, output):
    import torch
    from bench.datasets import random_dataset
    generate, engine = adapter(name)
    async def warm_one(req):
        async for _ in generate(req):
            pass
    await asyncio.gather(*(warm_one(req) for req in random_dataset(100, 512, 128, 0.8, 77)))
    await serve(generate, output, dict(engine=name, version=version(name),
        model=MODEL, revision=REVISION, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), prefix_cache=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=["vllm", "sglang"])
    args = p.parse_args()
    sys.path.insert(0, "/tmp/final")
    # Libraries and child processes may log to stdout. Reserve the wire descriptor.
    with os.fdopen(os.dup(1), "wb") as output:
        os.dup2(2, 1)
        asyncio.run(main(args.engine, output))
