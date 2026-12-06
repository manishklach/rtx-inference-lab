"""One authenticated TLS data channel bootstrapped over the existing SSH session."""
import base64
import hmac
from itertools import count
import secrets
import socket
import ssl
import struct
import queue
import threading
import subprocess
import tempfile
from pathlib import Path

NAME = "return.worker.internal"
PORT = 8123


def credentials():
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    with tempfile.TemporaryDirectory() as tmp:
        key, cert = (Path(tmp) / name for name in ("key.pem", "cert.pem"))
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt",
                        "ec_paramgen_curve:P-256", "-nodes", "-days", "1", "-subj", "/CN="+NAME,
                        "-addext", "subjectAltName=DNS:"+NAME, "-addext", "basicConstraints=critical,CA:TRUE",
                        "-addext", "keyUsage=critical,digitalSignature,keyCertSign",
                        "-keyout", str(key), "-out", str(cert)], check=True, stderr=subprocess.DEVNULL)
        context.load_cert_chain(cert, key)
        ca = base64.b64encode(cert.read_bytes()).decode()
    return context, ca, secrets.token_hex(32)


def accept(context, token, count):
    channels = []
    with socket.create_server(("", PORT)) as listener:
        listener.settimeout(60)
        for _ in range(count):
            sock, _ = listener.accept()
            with sock:
                sock.settimeout(15)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                tls = context.wrap_socket(sock,server_side=True)
            stream = tls.makefile("rwb")
            if not hmac.compare_digest(stream.read(64), token.encode()):
                stream.close()
                tls.close()
                raise ValueError("Return-channel authentication failed")
            tls.sendall(b"R")
            tls.settimeout(60)
            channels.append((tls,stream))
    return channels


def first_frames(streams, read_frame, stripe_count=1):
    """Deliver the earliest complete copy in order. Client times are taken after release."""
    inbox = queue.Queue()
    def pump(lane, stream):
        try:
            for seq in count():
                frame = read_frame(stream)
                while frame and frame[:1] == b"F":
                    # A copy of the first token frame; stripe numbering is unchanged.
                    if seq or frame[1:2] not in (b"B", b"E", b"P"):
                        raise ValueError("Invalid first-frame copy")
                    inbox.put((0, frame[1:]))
                    frame = read_frame(stream)
                if not frame:
                    raise EOFError("Truncated return stream")
                number = lane % stripe_count + seq * stripe_count
                if frame[:1] == b"R":
                    size, = struct.unpack_from("<I", frame, 1)
                    if not number or not 0 < size < len(frame)-5:
                        raise ValueError("Invalid previous-frame copy")
                    inbox.put((number-1, frame[5:5+size]))
                    frame = frame[5+size:]
                inbox.put((number, frame))
                if frame[:1] == b"T":
                    return
        except Exception as error:
            inbox.put((-(lane % stripe_count + 1), error))

    readers = [threading.Thread(target=pump, args=(lane, stream), daemon=True)
               for lane, stream in enumerate(streams)]
    for reader in readers:
        reader.start()
    pending = {}
    expected = 0
    remaining = [len(streams[i::stripe_count]) for i in range(stripe_count)]
    while True:
        seq, frame = inbox.get(timeout=60)
        if seq < 0:
            stripe = -seq - 1
            remaining[stripe] -= 1
            if remaining[stripe] == 0:
                raise frame
            continue
        if seq >= expected:
            pending.setdefault(seq, frame)
        while expected in pending:
            frame = pending.pop(expected)
            expected += 1
            yield frame
            if frame[:1] == b"T":
                for reader in readers:
                    reader.join(timeout=60)
                    if reader.is_alive():
                        raise TimeoutError("Return lane did not drain")
                return


def connect(host, port, ca, token):
    import time
    ctx = ssl.create_default_context(cadata=base64.b64decode(ca).decode())
    deadline = time.monotonic()+30
    while True:
        try:
            sock = socket.create_connection((host, port), timeout=10)
            break
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(.1)
    with sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        tls = ctx.wrap_socket(sock, server_hostname=NAME)
    try:
        tls.sendall(token)
        if tls.recv(1) != b"R":
            raise ValueError("Return-channel setup failed")
        tls.settimeout(60)
        return tls, tls.makefile("rb")
    except BaseException:
        tls.close()
        raise


class WindowWriter:
    """Group completed wire frames into one TLS write according to TCP flight capacity."""
    def __init__(self, tls):
        import time
        self.clock = time.perf_counter
        self.tls = tls
        self.last = None
        self.pending = bytearray()
        self.flushes = []

    def send(self, packet, tcp_sample, force=False):
        import struct
        now = self.clock()
        _, rtt_us, cwnd, _ = tcp_sample
        spacing = min(.036, rtt_us / 1e6 / max(1, cwnd-1))
        self.pending.extend(struct.pack("<I",len(packet)))
        self.pending.extend(packet)
        if force or self.last is None or now-self.last >= spacing:
            self.tls.sendall(self.pending)
            self.flushes.append((now,len(self.pending)))
            self.pending.clear()
            self.last = now
