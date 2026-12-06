"""CPU protocol integration and archived-metric regression checks. No GPU packages."""
import asyncio
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/"experiments/v02"), str(ROOT/"experiments/v03")]
from compare import metrics, random_dataset
from rtx_benchmark import shared_prefix_dataset
from burst_policy import PrefixWire, pack18
from wire import EVENT, HEADER, read
from worker import serve


async def check(transport=None):
    rows = random_dataset(100,512,128,0.8,0)
    if transport:
        rows = shared_prefix_dataset(100,384,128,128,.8,0)
    async def fake(req):
        assert req == rows[req.req_id]
        yield [req.req_id, 55]
        await asyncio.sleep(0)
        yield [151645]

    output = io.BytesIO()
    task = asyncio.create_task(serve(fake, output, {"engine":"test"}, transport=transport))
    while not output.getvalue():
        await asyncio.sleep(0)
    port = int(output.getvalue().split()[1])
    lanes = []
    for _ in range(4):
        reader, writer = await asyncio.open_connection("127.0.0.1",port)
        assert await reader.readexactly(1) == b"R"
        lanes.append(writer)
    encoders = [PrefixWire() for _ in lanes]
    for i in range(0,100,4):
        writer = lanes[i//4%4]
        encode = encoders[i//4%4].pack if transport == 'prefix' else pack18
        packet = encode(rows[i:i+4])
        writer.write(HEADER.pack(len(packet))+packet)
        await writer.drain()
    await task
    for writer in lanes:
        writer.close()
        await writer.wait_closed()
    output.seek(0)
    output.readline()
    result = [[] for _ in rows]
    while (frame := read(output))[:1] == b"E":
        for i,t,end in EVENT.iter_unpack(frame[1:]):
            result[i].append((t,end))
    assert frame[:1] == b"T" and read(output) is None
    assert sorted(json.loads(frame[17:])["stream_chunk_sizes"]) == [1]*100+[2]*100
    if transport:
        frames = json.loads(frame[17:])["emission_frames"]
        assert sum(len(ids) for _,ids in frames) == 300
        times = [t for t,_ in frames]
        assert min(times) >= 0 and times == sorted(times)
    for i, ids in enumerate(result):
        assert ids == [(i,0),(55,0),(151645,1)]
    if transport: return
    traces = ROOT/"experiments/v04/results/wave-confirmation"
    for path in traces.glob("*.json"):
        trace = json.loads(path.read_text())
        values = metrics(trace,rows)
        s = trace["summary"]
        expected = (s["output_throughput"],s["ttft_ms"]["p50"],s["ttft_ms"]["p99"],
                    s["itl_ms"]["p99"],s["output_tokens"])
        assert all(abs(a-b)<1e-6 for a,b in zip(values,expected))


if __name__ == "__main__":
    for transport in (None, 'literal', 'prefix'):
        asyncio.run(asyncio.wait_for(check(transport), timeout=30))
    print("Passed four-lane burst, chunk/EOS handling, and archived metrics.")
