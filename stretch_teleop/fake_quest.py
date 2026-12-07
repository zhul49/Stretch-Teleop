"""Scripted stand-in for the Quest page: plays a Stretch teleop session into quest_server.py (wss) or straight into
the teleop's UDP port (--udp, no TLS), for tests without a headset.

    python fake_quest.py [--url wss://127.0.0.1:8443/ws | --udp 127.0.0.1:5920] [--rate 72]

Script: A (start pose) -> X (record) -> deadman + drive forward, turn, lift up, arm out, wrist yaw (right grip),
gripper close (trigger), look left with the headset (B toggles follow) -> Y (save) -> A -> X (record) -> Y held 1.3 s (discard).
"""

import argparse
import base64
import hashlib
import json
import math
import os
import socket
import ssl
import struct
import sys
import time
from urllib.parse import urlparse


def connect(url):
    u = urlparse(url)
    raw = socket.create_connection((u.hostname, u.port or 443))
    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    s = ctx.wrap_socket(raw, server_hostname=u.hostname)
    key = base64.b64encode(os.urandom(16)).decode()
    s.sendall((f"GET {u.path} HTTP/1.1\r\nHost: {u.netloc}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
               f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
    head = b""
    while b"\r\n\r\n" not in head:
        head += s.recv(1024)
    if b" 101 " not in head.split(b"\r\n")[0]:
        sys.exit(f"handshake failed: {head[:80]!r}")
    expected = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest())
    if b"Sec-WebSocket-Accept: " + expected not in head:
        sys.exit(f"handshake: wrong Sec-WebSocket-Accept in {head!r}")
    return s


def ws_send(s, text):
    data, mask = text.encode(), os.urandom(4)
    n = len(data)
    head = bytes([0x81]) + (bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack(">H", n))
    s.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))


def head_pose(yaw=0.0):
    """Headset at 1.6 m looking along -z, turned `yaw` rad to the left (rotation about +y)."""
    return [0.0, 1.6, 0.0, 0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)]


def hand(buttons=(), stick=(0.0, 0.0), trigger=0.0, grip=0.0, pos=(0.2, 1.0, -0.3), quat=(0.0, 0.0, 0.0, 1.0)):
    names = ("trigger", "grip", "touchpad", "stick", "XA", "YB")
    flags = [1 if n in buttons else 0 for n in names]
    flags[0], flags[1] = int(trigger > 0.5 or flags[0]), int(grip > 0.5 or flags[1])
    return {"pose": [*pos, *quat], "axes": [stick[0], -stick[1]], "trigger": trigger, "grip": grip, "buttons": flags}


def script():
    """(duration s, left kwargs, right kwargs, head yaw) segments; kwargs may be a function of the segment's progress."""
    idle = {}
    dm = {"grip": 1.0}
    yield 1.0, idle, idle, 0.0
    yield 0.15, idle, {"buttons": ("XA",)}, 0.0            # A: start pose
    yield 2.0, idle, idle, 0.0
    yield 0.15, {"buttons": ("XA",)}, idle, 0.0            # X tap: record
    yield 0.5, idle, idle, 0.0
    yield 2.0, {**dm, "stick": (0.0, 1.0)}, idle, 0.0      # forward
    yield 1.5, {**dm, "stick": (-1.0, 0.0)}, idle, 0.0     # turn left
    yield 1.5, dm, {"stick": (0.0, 1.0)}, 0.0              # lift up
    yield 1.5, dm, {"stick": (1.0, 0.0)}, 0.0              # arm out
    yield 1.5, dm, {"grip": 1.0, "stick": (1.0, 0.0)}, 0.0  # wrist yaw (right grip modifier)
    yield 0.3, dm, {"trigger": 1.0}, 0.0                   # gripper close
    yield 0.5, dm, idle, 0.0
    yield 0.15, dm, {"buttons": ("YB",)}, 0.0              # B: head follow on
    yield 1.5, dm, idle, lambda s: 0.6 * s                 # look left 0.6 rad
    yield 1.0, dm, idle, 0.6
    yield 0.15, {"buttons": ("YB",)}, idle, 0.6            # Y tap: save
    yield 1.0, idle, idle, 0.6
    yield 0.15, idle, {"buttons": ("XA",)}, 0.6            # A: back to the start pose (recording starts only there)
    yield 2.0, idle, idle, 0.6
    yield 0.15, {"buttons": ("XA",)}, idle, 0.6            # X tap: record again
    yield 1.0, {**dm, "stick": (0.0, -0.5)}, idle, 0.6     # back
    yield 1.3, {"buttons": ("YB",)}, idle, 0.6             # Y held: discard
    yield 1.0, idle, idle, 0.6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="wss://127.0.0.1:8443/ws")
    ap.add_argument("--udp", default=None, help="host:port: send the frames straight to the teleop (no server, no TLS)")
    ap.add_argument("--rate", type=float, default=72.0)
    args = ap.parse_args()
    if args.udp:
        host, port = args.udp.rsplit(":", 1)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        send = lambda text: sock.sendto(text.encode(), (host, int(port)))  # noqa: E731
    else:
        s = connect(args.url)
        send = lambda text: ws_send(s, text)  # noqa: E731
    seq, period = 0, 1.0 / args.rate
    for duration, left, right, yaw in script():
        print(f"[fake quest] {duration:.2f} s  left={left if not callable(left) else 'f(s)'}  right={right if not callable(right) else 'f(s)'}", flush=True)
        t0 = time.monotonic()
        while (t := time.monotonic() - t0) < duration:
            s_ = t / duration
            lk = left(s_) if callable(left) else left
            rk = right(s_) if callable(right) else right
            y = yaw(s_) if callable(yaw) else yaw
            msg = {"type": "state", "seq": seq, "t": time.monotonic() * 1e3, "rtt": 5.0, "mode": "fake",
                   "head": head_pose(y), "left": hand(**lk), "right": hand(**rk)}
            send(json.dumps(msg))
            seq += 1
            time.sleep(period)


if __name__ == "__main__":
    main()
