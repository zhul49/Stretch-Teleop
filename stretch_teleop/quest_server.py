"""Quest teleop server : serves the WebXR page over HTTPS and forwards every controller frame as one UDP datagram.

    python quest_server.py [--port 8443] [--udp 127.0.0.1:5920 --udp 127.0.0.1:5921]

The Quest browser opens ``https://<laptop ip>:8443`` (accept the self-signed certificate once: Advanced -> Proceed),
presses "Enter XR" and then streams one JSON state per XR frame (~72 Hz) over a WebSocket on the same port.  Each state
is forwarded unchanged to every ``--udp`` destination (default: the base operator on 5920 and the arm teleop on 5921 of the Go2 setup; the Stretch teleop listens on 5920 only,
see quest_link.py); any datagram sent to ``--status-port`` (robot state, recording events) goes to the page, which buzzes
the controllers on every change.  Every 5 s it prints the stream rate, the largest gap between frames and the page's WebSocket
round trip, which is the latency that matters for teleop (ICMP ping to an idle Quest overstates it: the radio sleeps).

Standard library only (asyncio + ssl + a minimal RFC 6455 server), so it runs in any Python >= 3.8.  The certificate is
generated with openssl on first use, for every IPv4 address of this machine, under ``--cert-dir``.
"""

import argparse
import asyncio
import base64
import hashlib
import json
import socket
import ssl
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
DEFAULT_CERT_DIR = Path.home() / "stretch_teleop/quest_certs"


def local_ipv4() -> list:
    out = subprocess.run(["hostname", "-I"], capture_output=True, text=True).stdout.split()
    return [a for a in out if a.count(".") == 3]


def ensure_cert(cert_dir: Path) -> tuple:
    cert, key = cert_dir / "cert.pem", cert_dir / "key.pem"
    ips = sorted(set(local_ipv4() + ["127.0.0.1"]))
    stamp = cert_dir / "ips.txt"
    if cert.exists() and key.exists() and stamp.exists() and stamp.read_text().split() == ips:
        return cert, key
    cert_dir.mkdir(parents=True, exist_ok=True)
    san = ",".join(f"IP:{a}" for a in ips)
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(cert),
                    "-days", "3650", "-subj", "/CN=stretch-quest-teleop", "-addext", f"subjectAltName={san}"],
                   check=True, capture_output=True)
    stamp.write_text(" ".join(ips))
    print(f"[quest] new self-signed certificate for {', '.join(ips)} in {cert_dir} (the Quest asks to accept it again)", flush=True)
    return cert, key


class Stats:
    def __init__(self):
        self.reset(time.monotonic())
        self.last_rx = None

    def reset(self, now):
        self.t0, self.n, self.max_gap, self.gaps_100, self.rtts = now, 0, 0.0, 0, []

    def frame(self, now, rtt):
        if self.last_rx is not None:
            gap = now - self.last_rx
            self.max_gap = max(self.max_gap, gap)
            self.gaps_100 += gap > 0.1
        self.last_rx = now
        self.n += 1
        if rtt is not None and rtt >= 0:
            self.rtts.append(rtt)

    def report(self, now, clients):
        dt = now - self.t0
        if self.n == 0:
            print(f"[quest] {clients} client(s), no XR frames in the last {dt:.0f} s", flush=True)
        else:
            r = sorted(self.rtts)
            rtt = f"rtt median {r[len(r) // 2]:.0f} / max {r[-1]:.0f} ms" if r else "rtt -"
            print(f"[quest] {self.n / dt:5.1f} Hz, max gap {self.max_gap * 1e3:4.0f} ms, gaps>100ms {self.gaps_100}, {rtt}", flush=True)
        self.reset(now)


VIEW_PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>Stretch cameras</title>
<style>body{margin:0;background:#111;color:#ccc;font:14px system-ui}img{height:92vh;margin:4px;background:#222}</style></head>
<body><img id="h" alt="head"><img id="w" alt="wrist"><div id="t"></div>
<script>
for (const [id, name] of [["h","head.jpg"],["w","wrist.jpg"]]) {
  const el = document.getElementById(id);
  const tick = async () => { try { const r = await fetch("/" + name + "?" + Date.now(), {cache: "no-store"});
    if (r.ok) { const b = await r.blob(); const u = URL.createObjectURL(b); el.onload = () => URL.revokeObjectURL(u); el.src = u; } } catch (e) {}
    setTimeout(tick, 100); };
  tick();
}
setInterval(() => { document.getElementById("t").textContent = new Date().toLocaleTimeString(); }, 1000);
</script></body></html>"""


class Server:
    def __init__(self, destinations, page: Path, view_dir: Path = None):
        self.destinations, self.page, self.view_dir = destinations, page, view_dir
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.stats = Stats()
        self.clients = 0
        self.writers = set()                       # open WebSocket clients, for the robot status going back to the page

    def status(self, data: bytes):
        """A controller state datagram from quest_deploy.py -> every page (they buzz the controllers on a change)."""
        for w in list(self.writers):
            try:
                w.write(frame(0x1, data))
            except Exception:  # noqa: BLE001
                self.writers.discard(w)

    async def handle(self, reader, writer):
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError, ssl.SSLError):
            writer.close()
            return
        lines = head.decode("latin1").split("\r\n")
        try:
            method, path, _ = lines[0].split(" ", 2)
        except ValueError:
            writer.close()
            return
        headers = {k.strip().lower(): v.strip() for k, v in (ln.split(":", 1) for ln in lines[1:] if ":" in ln)}
        if headers.get("upgrade", "").lower() == "websocket" and path.startswith("/ws"):
            await self.websocket(reader, writer, headers, path)
        elif method == "POST" and path == "/log":
            body = await reader.readexactly(int(headers.get("content-length", "0")))
            peer = writer.get_extra_info("peername")
            print(f"[quest page {peer[0]}] {body.decode('utf-8', 'replace')[:500]}", flush=True)
            writer.write(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n")
            await writer.drain()
            writer.close()
        elif method == "GET" and path.split("?")[0] in ("/head.jpg", "/wrist.jpg"):
            body = None
            if self.view_dir is not None:
                try:
                    body = (self.view_dir / path.split("?")[0][1:]).read_bytes()
                except OSError:
                    body = None
            if body:
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\nCache-Control: no-store\r\n"
                             b"Content-Length: %d\r\nConnection: close\r\n\r\n" % len(body) + body)
            else:
                writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            writer.close()
        elif method == "GET" and path.split("?")[0] == "/view":
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\n"
                         b"Content-Length: %d\r\nConnection: close\r\n\r\n" % len(VIEW_PAGE) + VIEW_PAGE)
            await writer.drain()
            writer.close()
        elif method == "GET" and path.split("?")[0] in ("/", "/index.html"):
            body = self.page.read_bytes()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\n"
                         b"Content-Length: %d\r\nConnection: close\r\n\r\n" % len(body) + body)
            await writer.drain()
            writer.close()
        else:
            writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            writer.close()

    PAGE_VERSION = "5"      # index.html connects to /ws?v=<PAGE_VERSION>; an older page is told to reload itself

    async def websocket(self, reader, writer, headers, path="/ws"):
        accept = base64.b64encode(hashlib.sha1((headers["sec-websocket-key"] + WS_GUID).encode()).digest()).decode()
        writer.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Accept: {accept}\r\n\r\n").encode())
        await writer.drain()
        sock = writer.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        peer = writer.get_extra_info("peername")
        self.clients += 1
        self.writers.add(writer)
        print(f"[quest] client {peer[0]} connected ({headers.get('user-agent', '?')[:60]}; ext={headers.get('sec-websocket-extensions', '-')})", flush=True)
        if f"v={self.PAGE_VERSION}" not in path.split("?", 1)[-1] and "fake" not in headers.get("user-agent", "fake"):
            print(f"[quest] client {peer[0]} runs an old page ({path}): asking it to reload", flush=True)
            writer.write(frame(0x1, json.dumps({"type": "reload"}).encode()))
            await writer.drain()
        try:
            while True:
                op, data = await read_frame(reader)
                if op == 0x8:                      # close
                    writer.write(frame(0x8, b""))
                    break
                if op == 0x9:                      # ping
                    writer.write(frame(0xA, data))
                    continue
                if op != 0x1:
                    continue
                msg = json.loads(data)
                if msg.get("type") == "ping":
                    writer.write(frame(0x1, json.dumps({"type": "pong", "t": msg["t"]}).encode()))
                    await writer.drain()
                elif msg.get("type") == "state":
                    self.stats.frame(time.monotonic(), msg.get("rtt"))
                    for dest in self.destinations:
                        self.udp.sendto(data, dest)
            reason = "close frame " + (str(struct.unpack(">H", data[:2])[0]) if len(data) >= 2 else "")
        except asyncio.IncompleteReadError:
            reason = "connection closed without a close frame"
        except Exception as e:  # noqa: BLE001
            reason = f"{type(e).__name__}: {e}"
        finally:
            self.clients -= 1
            self.writers.discard(writer)
        print(f"[quest] client {peer[0]} disconnected ({reason})", flush=True)
        writer.close()

    async def report(self):
        while True:
            await asyncio.sleep(5.0)
            self.stats.report(time.monotonic(), self.clients)

    async def push_views(self, period=1.0 / 60):
        """Each new head.jpg / wrist.jpg in view_dir -> one binary frame (camera index byte + JPEG) to every page."""
        names = ("head.jpg", "wrist.jpg")
        seen = {n: None for n in names}
        while True:
            await asyncio.sleep(period)
            if self.view_dir is None or not self.writers:
                continue
            for i, name in enumerate(names):
                path = self.view_dir / name
                try:
                    stamp = path.stat().st_mtime_ns
                    if stamp == seen[name]:
                        continue
                    data = path.read_bytes()
                except OSError:
                    continue
                seen[name] = stamp
                msg = frame(0x2, bytes([i]) + data)
                for w in list(self.writers):
                    try:
                        if w.transport.get_write_buffer_size() < 262144:   # a stalled page drops frames instead of lagging
                            w.write(msg)
                    except Exception:  # noqa: BLE001
                        self.writers.discard(w)


async def read_frame(reader):
    """One (possibly fragmented) client message -> (opcode, payload bytes).  Client frames are always masked."""
    payload, opcode = b"", None
    while True:
        b0, b1 = await reader.readexactly(2)
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", await reader.readexactly(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", await reader.readexactly(8))[0]
        if n > 1 << 20:
            raise ConnectionError("frame too large")
        mask = await reader.readexactly(4) if b1 & 0x80 else b"\0\0\0\0"
        data = await reader.readexactly(n)
        if n:
            m = int.from_bytes((mask * (n // 4 + 1))[:n], "big")
            data = (int.from_bytes(data, "big") ^ m).to_bytes(n, "big")
        op = b0 & 0x0F
        if op >= 0x8:                              # control frames are never fragmented
            return op, data
        opcode = op if opcode is None else opcode
        payload += data
        if b0 & 0x80:
            return opcode, payload


def frame(opcode: int, data: bytes) -> bytes:
    n = len(data)
    head = bytes([0x80 | opcode]) + (bytes([n]) if n < 126 else bytes([126]) + struct.pack(">H", n) if n < 1 << 16
                                     else bytes([127]) + struct.pack(">Q", n))
    return head + data


class StatusProtocol(asyncio.DatagramProtocol):
    def __init__(self, server):
        self.server = server

    def datagram_received(self, data, addr):
        self.server.status(data)


def parse_dest(text: str):
    host, port = text.rsplit(":", 1)
    return host, int(port)


async def amain(args):
    cert, key = ensure_cert(args.cert_dir)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    dests = [parse_dest(d) for d in (args.udp or ["127.0.0.1:5920", "127.0.0.1:5921"])]
    server = Server(dests, HERE / "index.html", args.view_dir)
    srv = await asyncio.start_server(server.handle, args.host, args.port, ssl=ctx)
    for ip in local_ipv4():
        print(f"[quest] open https://{ip}:{args.port} in the Quest browser", flush=True)
    print(f"[quest] forwarding XR frames to {', '.join(f'{h}:{p}' for h, p in dests)}; camera view at /view from {args.view_dir}", flush=True)
    asyncio.ensure_future(server.report())
    asyncio.ensure_future(server.push_views())
    await asyncio.get_running_loop().create_datagram_endpoint(lambda: StatusProtocol(server), local_addr=("0.0.0.0", args.status_port))   # also the recorder on the Orin
    async with srv:
        await srv.serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--udp", action="append", help="host:port to forward each XR frame to (repeatable)")
    ap.add_argument("--cert-dir", type=Path, default=DEFAULT_CERT_DIR)
    ap.add_argument("--status-port", type=int, default=5919, help="UDP port for the robot state from quest_deploy.py")
    ap.add_argument("--view-dir", type=Path, default=Path("/dev/shm/stretch_teleop"),
                    help="directory with head.jpg / wrist.jpg written by the teleop (served at /head.jpg, /wrist.jpg, page /view)")
    args = ap.parse_args()
    try:
        asyncio.run(amain(args))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
