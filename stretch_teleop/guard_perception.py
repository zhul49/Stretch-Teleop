"""The depth guard's eyes in their own process: cameras, YOLO person mask, guard.observe.

stretch_body runs several busy Python threads. With the cameras and YOLO in a
thread of the same process, the guard's view took 160 ms (median) to 650 ms
per update on the robot instead of 64 ms without stretch_body, and went stale
with a person in view (2026-10-21). A child process has its own interpreter
lock, so the control loop's process only does stretch_body and guard.limit().

    eyes = PerceptionProcess(calibration_path, config_kwargs, persons=..., record=..., view_port=...)
    eyes.send(joints, lines)          # every control tick: the joints the view is computed for, text for the video
    guard.limit(...)                  # guard = eyes.guard, fed by a receiver thread with each new observation
    eyes.close()

The child also draws what it saw (head and wrist cameras, person mask in red
with a green box per person, the status lines from the parent) into the
--record video and the live browser view (hri_live_view.py).

With ``frames={"head": SharedFrame, "wrist": SharedFrame}`` (the Quest teleop,
scripts/teleop/teleop_guard.py) the child is also the only process that opens
the RealSense devices for everything else: it writes every new colour frame,
rectified like the simulator's cameras, into the shared-memory slots, and the
parent reads the newest one for recording and the headset view. A RealSense
device cannot be opened by two processes, so the teleop gives its cameras up
to the child when the guard is on. Each observation also carries the person
boxes in rectified-frame pixels (``obs["boxes"]``) for the headset view.
"""

import multiprocessing as mp
import os
import sys
import threading
import time
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "inference")]


class SharedFrame:
    """One camera's newest frame in shared memory: a header [seq, slot, capture time] and two image slots.

    The writer fills the slot the reader is not on and then publishes the sequence number; the reader copies
    the published slot and re-checks the sequence number, so a torn copy is never returned. ``create=True`` in
    the parent (which also unlinks it), ``create=False`` in the child, which attaches without registering the
    segment with its resource tracker so that it is not unlinked when the child exits.
    """

    HEADER = 3 * 8

    def __init__(self, name, shape, create):
        self.shape = tuple(int(x) for x in shape)
        size = self.HEADER + 2 * int(np.prod(self.shape))
        if create:
            self.shm = SharedMemory(name=name, create=True, size=size)
        else:
            # Attach without telling the resource tracker (Python < 3.13 has no track=False): the creator owns the
            # segment, and a registered attach would make the tracker unlink it when this process exits.
            register = resource_tracker.register
            resource_tracker.register = lambda *a, **k: None
            try:
                self.shm = SharedMemory(name=name)
            finally:
                resource_tracker.register = register
        self.name = self.shm.name
        self.header = np.ndarray((3,), np.float64, self.shm.buf)
        self.slots = np.ndarray((2, *self.shape), np.uint8, self.shm.buf, offset=self.HEADER)
        self.created = bool(create)
        if create:
            self.header[:] = 0.0

    def write(self, image, t):
        seq = int(self.header[0]) + 1
        slot = seq % 2
        self.slots[slot][...] = image
        self.header[2] = float(t)
        self.header[1] = float(slot)
        self.header[0] = float(seq)      # published last

    def read(self):
        """(image copy, capture time, seq) of the newest published frame, or None before the first one."""
        for _ in range(4):
            seq = int(self.header[0])
            if seq == 0:
                return None
            slot, t = int(self.header[1]), float(self.header[2])
            image = self.slots[slot].copy()
            if int(self.header[0]) == seq:
                return image, t, seq
        return image, t, seq

    def close(self):
        self.header = self.slots = None
        self.shm.close()
        if self.created:
            try:
                self.shm.unlink()
            except FileNotFoundError:
                pass


def person_boxes(mask, rectify):
    """Boxes [x0, y0, x1, y1] of each person blob of a raw-frame mask, in the rectified frame (same filter as overlay())."""
    import cv2

    if mask is None or not np.any(mask):
        return []
    rect = rectify(np.ascontiguousarray(mask).view(np.uint8) * 255) > 127
    small = rect.view(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(small)
    return [[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h, area in stats[1:] if area >= 0.002 * small.size]


def _publish_frames(cam, shared: SharedFrame, stop, max_hz=20.0):
    """Child thread: every new colour frame of `cam`, rectified, into the shared slot (the parent's camera).

    Capped at max_hz: the recorder takes 10 Hz and the headset view 20 is plenty, and every rectified 1280x720
    frame costs this process (YOLO, depth alignment) a few ms of its interpreter lock."""
    last, next_t = 0, 0.0
    while not stop.is_set():
        seq = cam.seq()
        now = time.monotonic()
        if seq == last or now < next_t:
            time.sleep(0.002)
            continue
        next_t = now + 1.0 / max_hz
        got = cam.peek()
        if got is None:
            continue
        rgb, t = got
        if rgb.shape != shared.shape:
            raise RuntimeError(f"camera frame {rgb.shape} does not fit the shared slot {shared.shape}")
        shared.write(rgb, t)
        last = seq


def overlay(rgb, mask, size):
    """RGB frame resized to `size` (w, h), person mask shaded red, a green box around each person blob."""
    import cv2

    # Shrink first, then blend with whole-array ops (blending at full resolution cost tens of ms per frame).
    img = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)
    if mask is None:
        return img
    small = cv2.resize(np.ascontiguousarray(mask).view(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    if not small.any():
        return img
    red = np.empty_like(img)
    red[:] = (255, 0, 0)
    img = np.where(small[..., None] > 0, cv2.addWeighted(img, 0.55, red, 0.45, 0), img)
    _, _, stats, _ = cv2.connectedComponentsWithStats(small)
    for x, y, w, h, area in stats[1:]:
        if area >= 0.002 * small.size:
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
    return img


def compose(view, lines, height=480):
    """Head (upright) | wrist, with status lines on a bar underneath; RGB uint8, fixed size."""
    import cv2

    head_w = int(round(720 * height / 1280))  # upright head tile width
    wrist_w = int(round(640 * height / 480))
    tiles = []
    for name in ("head", "wrist"):
        if name not in view:  # not seen yet: a black tile keeps the video size fixed
            tiles.append(np.zeros((height, head_w if name == "head" else wrist_w, 3), np.uint8))
            continue
        rgb, mask = view[name]
        if name == "head":  # mounted sideways: draw on the landscape frame, then turn it upright as the policy sees it
            tiles.append(np.ascontiguousarray(np.rot90(overlay(rgb, mask, (height, head_w)), k=-1)))
        else:
            tiles.append(overlay(rgb, mask, (wrist_w, height)))
    frame = np.concatenate(tiles, axis=1)
    bar = np.zeros((30 * max(len(lines), 2) + 10, frame.shape[1], 3), np.uint8)
    for i, (text, color) in enumerate(lines):
        cv2.putText(bar, text, (10, 30 * i + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
    return np.concatenate([frame, bar], axis=0)


def _child(conn, calibration_path, config, hands, persons, person_conf, wrist_fps, record, view_port, frames=None,
           torch_threads=4):
    import json

    from depth_guard import DepthGuard, DepthGuardConfig
    from stretch_policy_client import RectifiedCamera, SafetyMonitor

    shared, stop_frames = {}, threading.Event()
    try:
        if persons and torch_threads:
            # yolov8n-seg at 320 px takes the same 15-17 ms per frame on the robot with 2, 4 or 16 threads
            # (2026-11-05), but torch's OpenMP pool spin-waits between frames: with the default 8-12 threads the
            # child burned 13 of the 16 cores (1300 % CPU). The env vars must be set before torch is imported;
            # ultralytics resets torch's thread count to its own NUM_THREADS at the first predict, so that is
            # patched too and the count set again after a warm-up prediction.
            os.environ.setdefault("OMP_NUM_THREADS", str(int(torch_threads)))
            os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
            import torch

            torch.set_num_threads(int(torch_threads))
            try:
                import ultralytics.utils.torch_utils as _tu

                _tu.NUM_THREADS = int(torch_threads)
            except Exception:  # noqa: BLE001
                pass
        calibration = json.load(open(calibration_path))
        head = RectifiedCamera(calibration, "head_d435i", "color_1280x720", 90, depth=(848, 480))
        wrist = RectifiedCamera(calibration, "wrist_d405", "color_640x480", 0, depth=(640, 480), fps=wrist_fps)
        guard = DepthGuard(DepthGuardConfig(**config))
        monitor = SafetyMonitor(guard, head, wrist, hands=hands, persons=persons, person_conf=person_conf)
        if monitor.segmenter is not None:
            monitor.segmenter.mask(np.zeros((480, 640, 3), np.uint8))   # warm up here (2 s), not on the first real frame
            if torch_threads:
                torch.set_num_threads(int(torch_threads))
        live_view, writer, frame_no = None, None, 0
        if view_port:
            from hri_live_view import LiveView

            live_view = LiveView(view_port, detector=bool(persons))
        if frames:
            for name, cam in (("head", head), ("wrist", wrist)):
                shared[name] = SharedFrame(frames[name]["name"], frames[name]["shape"], create=False)
                threading.Thread(target=_publish_frames, args=(cam, shared[name], stop_frames), daemon=True,
                                 name=f"frames-{name}").start()
    except Exception as exc:  # noqa: BLE001 - the parent raises with the reason instead of a bare timeout
        conn.send(("failed", repr(exc)))
        return
    cams = {"head": head, "wrist": wrist}
    conn.send(("ready", None))
    lines, sent_obs, next_draw = [], None, 0.0
    try:
        while True:
            while conn.poll():
                kind, joints, new_lines = conn.recv()
                if kind == "stop":
                    return
                monitor.joints = joints
                if new_lines is not None:
                    lines = new_lines
            obs = guard._obs
            if obs is not None and obs is not sent_obs:
                boxes = {name: person_boxes(monitor.view.get(name, (None, None))[1], cams[name]._rectify)
                         for name in ("head", "wrist")} if frames else None
                conn.send(("obs", dict(obs, monitor_ms=round(monitor.cost_s * 1000), boxes=boxes)))
                sent_obs = obs
            now = time.monotonic()
            if (record or live_view) and now >= next_draw:
                next_draw = now + 0.1
                image = compose(monitor.view, lines)
                if record:
                    import cv2

                    if writer is None:
                        os.makedirs(os.path.dirname(record) or ".", exist_ok=True)
                        writer = cv2.VideoWriter(record, cv2.VideoWriter_fourcc(*"mp4v"), 10,
                                                 (image.shape[1], image.shape[0]))
                    writer.write(image[..., ::-1])
                if live_view:
                    live_view.publish(image, None, frame_no, {"head_boxes": "-", "wrist_boxes": "-"})
                frame_no += 1
            time.sleep(0.01)
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        stop_frames.set()
        monitor.close()
        if writer is not None:
            writer.release()
        if live_view is not None:
            live_view.close()
        head.stop()
        wrist.stop()
        for sf in shared.values():
            sf.close()


class PerceptionProcess:
    # Rectified frame shapes (H, W, 3) the simulator's cameras have: head rotated upright, wrist landscape.
    FRAME_SHAPES = {"head": (1280, 720, 3), "wrist": (480, 640, 3)}

    def __init__(self, calibration_path, config, *, hands=False, persons=None, person_conf=0.6, wrist_fps=15,
                 record=None, view_port=None, ready_timeout=60.0, share_frames=False, torch_threads=4):
        from depth_guard import DepthGuard, DepthGuardConfig

        self.guard = DepthGuard(DepthGuardConfig(**config))  # limit() only; observations come from the child
        self.monitor_ms = None
        self.boxes = {"head": [], "wrist": []}                # person boxes in rectified-frame pixels (newest observation)
        self.frames = {}
        frames = None
        if share_frames:
            frames = {}
            for name, shape in self.FRAME_SHAPES.items():
                self.frames[name] = SharedFrame(f"stretch_guard_{name}_{os.getpid()}", shape, create=True)
                frames[name] = {"name": self.frames[name].name, "shape": shape}
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_child, args=(child, str(calibration_path), dict(config), hands, persons,
                                                     person_conf, wrist_fps, record, view_port, frames, torch_threads), daemon=True)
        # The child's numpy / scipy / torch BLAS pools must be told before they load (the spawned child inherits
        # this environment): on the robot the guard's point-cloud products made OpenBLAS spin on 15 of the 16 cores
        # (child at 1500 % CPU, view 134 ms old); with one BLAS thread it runs at 126 % and 69 ms (2026-11-05).
        saved = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "OMP_WAIT_POLICY")}
        os.environ.update({"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                           "OMP_NUM_THREADS": str(int(torch_threads or 2)), "OMP_WAIT_POLICY": "PASSIVE"})
        try:
            self.proc.start()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        if not self.conn.poll(ready_timeout):
            self.proc.terminate()
            raise RuntimeError("perception process did not start (cameras or YOLO)")
        kind, err = self.conn.recv()
        if kind != "ready":
            self.proc.terminate()
            raise RuntimeError(f"perception process failed to start: {err}")
        self._lock = threading.Lock()
        self._stop = False
        threading.Thread(target=self._receive, daemon=True).start()

    def _receive(self):
        while not self._stop:
            try:
                kind, obs = self.conn.recv()
            except (EOFError, OSError):
                return
            if kind == "obs":
                self.monitor_ms = obs.pop("monitor_ms", None)
                boxes = obs.pop("boxes", None)
                if boxes is not None:
                    self.boxes = boxes
                self.guard.set_observation(obs)

    def send(self, joints, lines=None):
        with self._lock:
            self.conn.send(("joints", joints, lines))

    def close(self):
        self._stop = True
        try:
            with self._lock:
                self.conn.send(("stop", None, None))
        except (BrokenPipeError, OSError):
            pass
        self.proc.join(timeout=10)
        if self.proc.is_alive():
            self.proc.terminate()
        for sf in self.frames.values():
            sf.close()
