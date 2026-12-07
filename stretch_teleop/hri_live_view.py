"""Live view of what the policy server sees, in any browser.

Enable on the server with ``STRETCH_VIEW_HTTP=<port>`` (e.g. 8780). The server
then publishes every request's head and wrist frame (with the person boxes
when the detector is on) and serves:

    /            a page showing the stream with a status line
    /stream      multipart MJPEG, one part per policy request (~3 per second)
    /latest.jpg  the newest composite frame
    /status.json call number, boxes, timestamp

Open http://localhost:<port> through VS Code port forwarding, or
http://<server ip>:<port> from the campus network. Standard library + numpy +
OpenCV only; no effect on the policy path beyond ~2 ms per request.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Stretch policy view</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px system-ui}
#s{padding:6px 10px;background:#222}img{display:block;max-width:100vw}</style></head>
<body><div id="s">connecting</div><img src="/stream">
<script>setInterval(async()=>{try{const r=await fetch('/status.json');const j=await r.json();
document.getElementById('s').textContent=`call ${j.call}  people head ${j.head_boxes} wrist ${j.wrist_boxes}  `+
`${j.age_s.toFixed(1)} s ago  ${j.detector?'detector on':'detector off'}`}catch(e){}},500)</script></body></html>"""


class LiveView:
    """Holds the newest composite JPEG and serves it over HTTP from a daemon thread."""

    def __init__(self, port, *, height=480, quality=80, detector=False):
        self.height = int(height)
        self.quality = int(quality)
        self.detector = bool(detector)
        self.lock = threading.Condition()
        self.frame = None
        self.call = -1
        self.info = {}
        self.time = 0.0
        view = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep the server log clean
                pass

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    body = PAGE.encode()
                    self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                elif self.path == "/latest.jpg":
                    frame = view.frame
                    if frame is None:
                        self.send_response(503); self.end_headers(); return
                    self.send_response(200); self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(frame))); self.send_header("Cache-Control", "no-store")
                    self.end_headers(); self.wfile.write(frame)
                elif self.path == "/status.json":
                    body = json.dumps(view.status()).encode()
                    self.send_response(200); self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store"); self.end_headers()
                    seen = -1
                    try:
                        while True:
                            with view.lock:
                                if view.call == seen:
                                    view.lock.wait(timeout=2.0)
                                frame, seen = view.frame, view.call
                            if frame is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        return
                else:
                    self.send_response(404); self.end_headers()

        self.server = ThreadingHTTPServer(("0.0.0.0", int(port)), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True, name="live-view").start()

    def status(self):
        return {"call": self.call, "age_s": round(time.time() - self.time, 2) if self.time else None,
                "detector": self.detector, **self.info}

    def compose(self, head_rgb, wrist_rgb):
        import cv2

        tiles = []
        for image in (head_rgb, wrist_rgb):
            if image is None:
                continue
            image = np.asarray(image)
            width = max(1, int(round(image.shape[1] * self.height / image.shape[0])))
            tiles.append(cv2.resize(image[..., ::-1], (width, self.height)))  # BGR for the encoder
        if not tiles:
            return None
        ok, buf = cv2.imencode(".jpg", np.concatenate(tiles, axis=1), [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        return buf.tobytes() if ok else None

    def publish(self, head_rgb, wrist_rgb, call, info=None):
        frame = self.compose(head_rgb, wrist_rgb)
        if frame is None:
            return
        with self.lock:
            self.frame, self.call, self.time = frame, int(call), time.time()
            self.info = dict(info or {})
            self.lock.notify_all()

    def close(self):
        self.server.shutdown()
