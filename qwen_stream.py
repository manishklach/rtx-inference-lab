"""Pod side of a token streaming benchmark over SSH stdio."""
import json
import array
import base64
import zlib
import queue
import sys
import threading
import time
import os

sys.path.insert(0, os.getcwd())
from rtx_benchmark import Request
from rtx_benchmark import random_dataset


def main():
    if sys.argv[1] == "ours":
        from qwen_dense import DenseQwen
        engine = DenseQwen()
    elif sys.argv[1] in ("compact", "fused"):
        from qwen_compact import CompactQwen
        engine = CompactQwen(capacity=int(sys.argv[2]), prefill_budget=int(sys.argv[3]),
                             fused=sys.argv[1] == "fused")
    else:
        from bench.engine import make
        engine = make()
    def emit(message):
        print("EVENT " + json.dumps(message, separators=(",", ":")), flush=True)
    for request in random_dataset(1, 512, 128, 0.8, 77):
        engine.add_request(request)
    while engine.has_unfinished():
        engine.step()
    emit("ready")
    incoming = queue.Queue()
    def read():
        for line in sys.stdin:
            payload = json.loads(line)
            if isinstance(payload, dict):
                ids = array.array("I")
                ids.frombytes(zlib.decompress(base64.b64decode(payload["packed"])))
                if sys.byteorder != "little":
                    ids.byteswap()
                start = 0
                rows = []
                for i, limit, length in payload["rows"]:
                    rows.append(dict(req_id=i, max_tokens=limit,
                                     prompt_ids=ids[start:start + length].tolist()))
                    start += length
                assert start == len(ids)
                payload = rows
            incoming.put(payload)
        incoming.put(None)
    threading.Thread(target=read, daemon=True).start()
    while True:
        if not engine.has_unfinished() or not incoming.empty():
            payload = incoming.get()
            if payload is None:
                return
            for row in payload:
                engine.add_request(Request(**row))
            continue
        events = engine.step()
        emit([[e.req_id, e.token_id, e.finished] for e in events])


if __name__ == "__main__":
    main()
