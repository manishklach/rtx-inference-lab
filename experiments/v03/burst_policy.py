"""Selectable policies for simultaneous arrivals. IDs and output limits stay attached."""
import array
import struct
from dataclasses import dataclass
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
    "mix3072": Policy(3072, True, True, True),
    "mix2048": Policy(2048, True, True, True),
    "mix5120": Policy(5120, True, True, True),
    "return4096": Policy(4096, True, True, True, True),
    "return5120": Policy(5120, True, True, True, True),
    "return6144": Policy(6144, True, True, True, True),
}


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
