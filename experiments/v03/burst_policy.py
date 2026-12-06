"""Selectable policies for simultaneous arrivals. IDs and output limits stay attached."""
import array
import struct
from dataclasses import dataclass, replace
from itertools import chain

import numpy as np

ROW = struct.Struct("<HHH")


@dataclass(frozen=True)
class Policy:
    budget: int
    narrow_ids: bool = False
    short_first: bool = False
    mixed: bool = False
    forwarded_return: bool = False
    single_upload: bool = False
    long_first: bool = False
    tail_projection: bool = False
    fast_store: bool = False
    fuse_updates: bool = False
    first_wave: int = 0
    decode_fusion: bool = False
    early_budget: int = 0
    cublaslt: bool = False
    pad_admission: bool = False
    fine_buckets: bool = False
    stream_frame_bytes: int = 0
    prefix_wire: bool = False


POLICIES = {
    "baseline": Policy(8192),
    "wire": Policy(8192, True),
    "fifo4096": Policy(4096, True),
    "short8192": Policy(8192, True, True),
    "short4096": Policy(4096, True, True),
    "short3072": Policy(3072, True, True),
    "short2048": Policy(2048, True, True),
    "mix8192": Policy(8192, True, True, True),
    "mix4096": Policy(4096, True, True, True),
    "mix4096-upload": Policy(4096, True, True, True, single_upload=True),
    "tail4096": Policy(4096, True, True, True, single_upload=True, tail_projection=True),
    "long4096": Policy(4096, True, True, True, single_upload=True, long_first=True),
    "long4096-tail": Policy(4096, True, True, True, single_upload=True,
                            long_first=True, tail_projection=True),
    "fifo4096-tail": Policy(4096, True, False, True, single_upload=True, tail_projection=True),
    "long4096-store": Policy(4096, True, True, True, single_upload=True,
                             long_first=True, tail_projection=True, fast_store=True),
    "short4096-store": Policy(4096, True, True, True, single_upload=True,
                              tail_projection=True, fast_store=True),
    "short4096-fused": Policy(4096, True, True, True, single_upload=True,
                              tail_projection=True, fast_store=True, fuse_updates=True),
    "short3584-fused": Policy(3584, True, True, True, single_upload=True,
                              tail_projection=True, fast_store=True, fuse_updates=True),
    "fifo4096-fused": Policy(4096, True, False, True, single_upload=True,
                             tail_projection=True, fast_store=True, fuse_updates=True),
    "wave16k": Policy(4096, True, True, True, single_upload=True, tail_projection=True,
                      fast_store=True, fuse_updates=True, first_wave=16384),
    "wave32k": Policy(4096, True, True, True, single_upload=True, tail_projection=True,
                      fast_store=True, fuse_updates=True, first_wave=32768),
    "wave48k": Policy(3072, True, True, True, single_upload=True, tail_projection=True,
                      fast_store=True, fuse_updates=True, first_wave=49152),
    **{f"graph{budget}": Policy(budget, True, True, True, single_upload=True,
                              tail_projection=True, fast_store=True, fuse_updates=True,
                              decode_fusion=True) for budget in (2048, 2560, 3072, 3584)},
    **{f"early{budget}": Policy(budget, True, True, True, single_upload=True,
                              tail_projection=True, fast_store=True, fuse_updates=True,
                              decode_fusion=True, early_budget=12288) for budget in (2048, 2560, 3072)},
    **{f"lt{budget}": Policy(budget, True, True, True, single_upload=True,
                           tail_projection=True, fast_store=True, fuse_updates=True,
                           cublaslt=True) for budget in (2560, 3072, 3584, 4096)},
    "wave-full": Policy(3072, True, True, True, single_upload=True, tail_projection=True,
                        fast_store=True, fuse_updates=True, first_wave=65536),
    **{f"front{budget}": Policy(budget, True, True, True, single_upload=True,
                              tail_projection=True, fast_store=True, fuse_updates=True,
                              early_budget=24576) for budget in (2048, 2560, 3072)},
    **{f"frame{budget}": Policy(budget, True, True, True, single_upload=True,
                              tail_projection=True, fast_store=True, fuse_updates=True,
                              pad_admission=True) for budget in (3072, 3584, 4096)},
    "wave-fine": Policy(3072, True, True, True, single_upload=True, tail_projection=True,
                        fast_store=True, fuse_updates=True, first_wave=65536, fine_buckets=True),
    "wave-fifo": Policy(3072, True, False, True, single_upload=True, tail_projection=True,
                        fast_store=True, fuse_updates=True, first_wave=65536, fine_buckets=True),
    "mix3072": Policy(3072, True, True, True),
    "mix2048": Policy(2048, True, True, True),
    "mix5120": Policy(5120, True, True, True),
    "return4096": Policy(4096, True, True, True, True),
    "return5120": Policy(5120, True, True, True, True),
    "return6144": Policy(6144, True, True, True, True),
}

POLICIES["wave-forward"] = replace(POLICIES["wave-fifo"], forwarded_return=True)
POLICIES["wave-frame4k"] = replace(POLICIES["wave-fifo"], stream_frame_bytes=4096)
POLICIES["wave-z4k"] = replace(POLICIES["wave-frame4k"], narrow_ids=False)
POLICIES["wave-prefix4k"] = replace(POLICIES["wave-frame4k"], prefix_wire=True)
POLICIES["wave-prefix"] = replace(POLICIES["wave-fifo"], prefix_wire=True)
POLICIES["wave-prefix1k"] = replace(POLICIES["wave-prefix"], stream_frame_bytes=1024)
POLICIES["wave-prefix2k"] = replace(POLICIES["wave-prefix"], stream_frame_bytes=2048)


def encode_events(events):
    words = array.array("I", ((e.req_id << 19) | (int(e.finished) << 18) | e.token_id
                               for e in events))
    if words.itemsize != 4:
        raise ValueError("32-bit event words required")
    return b"B" + words_to_le(words)


def words_to_le(words):
    import sys
    if sys.byteorder != "little":
        words.byteswap()
    return words.tobytes()


def decode_events(data):
    for (word,) in struct.iter_unpack("<I",data):
        yield word >> 19, word & 0x3ffff, bool(word & 0x40000)


def pack18(rows):
    ids = np.asarray(array.array("I", chain.from_iterable(r.prompt_ids for r in rows)))
    if not 1 <= len(rows) <= 100 or ids.size == 0 or ids.max() >= 1 << 18:
        raise ValueError("18-bit prompt frame outside supported range")
    high = np.zeros((ids.size + 3) // 4 * 4, dtype=np.uint8)
    high[:ids.size] = ids >> 16
    a,b,c,d = high.reshape(-1,4).T
    header = bytes([128 | len(rows)]) + b"".join(
        ROW.pack(r.req_id, r.max_tokens, len(r.prompt_ids)) for r in rows)
    return header + ids.astype("<u2").tobytes() + (a | b << 2 | c << 4 | d << 6).tobytes()


def unpack18(packet, request_type):
    n = packet[0] & 127
    if not 1 <= n <= 100:
        raise ValueError("Invalid request count")
    start = 1+n*ROW.size
    rows = list(ROW.iter_unpack(packet[1:start]))
    count = sum(length for _,_,length in rows)
    if len(rows) != n or len(packet) != start+2*count+(count+3)//4:
        raise ValueError("Invalid packed prompt length")
    ids = np.frombuffer(packet, dtype="<u2", count=count, offset=start).astype(np.uint32)
    high = np.frombuffer(packet,dtype=np.uint8,offset=start+2*count)
    for lane in range(4):
        part = ids[lane::4]
        part |= ((high[:part.size] >> (2*lane)) & 3).astype(np.uint32) << 16
    requests = []
    pos = 0
    for i,limit,length in rows:
        requests.append(request_type(i,ids[pos:pos+length].tolist(),limit))
        pos += length
    return requests


class PrefixWire:
    """A connection-local dictionary, seeded only by an actual transmitted row."""
    def __init__(self):
        self.prefix = None

    def pack(self, rows):
        if self.prefix is not None and all(r.prompt_ids[:384] == self.prefix for r in rows):
            if all(len(r.prompt_ids) > 384 for r in rows):
                return b"\0" + pack18([replace(r, prompt_ids=r.prompt_ids[384:]) for r in rows])
        packet = pack18(rows)
        self.prefix = rows[0].prompt_ids[:384] if len(rows[0].prompt_ids) >= 384 else None
        return packet

    def unpack(self, packet, request_type):
        if packet[:1] == b"\0":
            if self.prefix is None:
                raise ValueError("Prefix reference before first literal")
            return [replace(r, prompt_ids=self.prefix + r.prompt_ids)
                    for r in unpack18(packet[1:], request_type)]
        rows = unpack18(packet, request_type)
        self.prefix = rows[0].prompt_ids[:384] if len(rows[0].prompt_ids) >= 384 else None
        return rows


def pack_shared_group(rows):
    """Send the first literal and encode subsequent matching prompts as suffixes."""
    prefix = rows[0].prompt_ids[:384]
    if len(prefix) != 384 or any(r.prompt_ids[:384] != prefix for r in rows):
        return pack18(rows)
    return b"\x7f" + pack18([rows[0]] + [replace(r, prompt_ids=r.prompt_ids[384:]) for r in rows[1:]])


def unpack_shared_group(data, request_type):
    rows = unpack18(data[1:], request_type)
    prefix = rows[0].prompt_ids[:384]
    if len(prefix) != 384:
        raise ValueError("Invalid literal prefix")
    return [rows[0]] + [replace(r, prompt_ids=prefix+r.prompt_ids) for r in rows[1:]]
