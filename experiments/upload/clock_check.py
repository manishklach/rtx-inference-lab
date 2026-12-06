"""Bound UTC minus the monotonic clock using public NTP transmit/receive times."""
import json
import socket
import struct
import time

def calibrate(host):
    address = socket.gethostbyname(host)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(1)
        sock.connect((address, 123))
        request = bytearray(48)
        request[0] = 0x23
        stamp = time.time() + 2208988800
        struct.pack_into("!II", request, 40, int(stamp), int((stamp % 1)*2**32))
        before = time.perf_counter()
        sock.send(request)
        response = sock.recv(512)
        after = time.perf_counter()
    if (len(response) < 48 or response[24:32] != request[40:48]
            or response[0] & 7 != 4 or response[0] >> 6 == 3 or not 0 < response[1] < 16):
        raise ValueError("Invalid NTP response")
    def utc(index):
        sec, frac = struct.unpack_from("!II", response, index)
        return sec + frac / 2**32 - 2208988800
    # Account conservatively for the upstream clock's advertised uncertainty.
    delay, dispersion = struct.unpack_from("!iI", response, 4)
    uncertainty = (max(0,delay)/2 + dispersion)/65536
    return dict(host=host, mono=(before+after)/2, low=utc(40)-after-uncertainty,
                high=utc(32)-before+uncertainty, rtt=after-before)

if __name__ == "__main__":
    measurements = []
    for host in ("time.cloudflare.com", "time.aws.com", "time.google.com"):
        for _ in range(2):
            try:
                measurements.append(calibrate(host))
            except (ValueError, OSError):
                continue
    print(json.dumps(measurements))
