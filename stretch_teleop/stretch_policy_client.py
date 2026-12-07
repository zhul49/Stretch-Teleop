#!/usr/bin/env python3
"""Drive a real Stretch 3 from the simulator-trained pi0.5 policy server.

Runs ON THE ROBOT (stretch_body, pyrealsense2, numpy, opencv, msgpack,
websockets). The policy server runs on the GPU machine; reach it through an
ssh tunnel so the robot talks to localhost:

    ssh -N -L 8766:127.0.0.1:8766 <user>@<gpu server>     # on the robot
    python3 stretch_policy_client.py --calibration realsense_calibration.json   # dry run
    python3 stretch_policy_client.py --calibration ... --live                     # moves the robot

Every control cycle (default 0.3 s, as in the simulator):
  1. grab the head D435i (1280x720) and wrist D405 (640x480) colour frames,
     rectify them onto the same ideal pinhole the simulator rendered (mean focal,
     principal point kept), rotate the head frame 90 deg clockwise -> 720x1280;
  2. build the 11-coordinate state in the simulator's conventions;
  3. send {state, head image, wrist image, prompt} to the server, receive a
     10 x 8 chunk in physical units, clip it like the bounded decoder;
  4. apply base/lift/arm velocities, head-pan / wrist-yaw / wrist-pitch targets
     and the binary gripper command, one chunk step every --chunk-step seconds.

The request runs in a background thread (PolicyLink): while the server thinks
(~0.15-0.2 s through the tunnel) the robot keeps stepping through the current
chunk instead of coasting on its last command, and the new chunk takes over the
moment it arrives, indexed from the time its observation was taken. --no-overlap
restores the old wait-for-every-reply loop.

Safety: contract speed caps (0.22 m/s, 0.45 rad/s), a watchdog that zeroes the
base, lift and arm if no reply arrives within --watchdog seconds, a deadman
(off by default; --deadman makes the space bar required again), and dry-run by default.
Deadbands zero tiny base velocities and gripper hysteresis stops open/close
flicker (see CommandFilter; --deadband-* and --gripper-* flags).
Keep a hand on the runstop button for the first live runs.

--safety monitor|on adds the depth guard (scripts/safety/depth_guard.py; copy it
next to this file on the robot): both cameras also stream depth, a background
thread turns the newest frames into the gap ahead of the base and the gap from
the gripper to any person (YOLO segmentation mask: hands, arms, bodies; plus
MediaPipe hand keypoints for a lone hand), and every executed command is limited
by them (forward, lift and arm extension only; reversing and retracting always
pass). "monitor" logs what the guard would do and moves exactly as without it.
"""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

# depth_guard.py: next to this file on the robot, or scripts/safety/ in the repo.
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "safety")]

CONTRACT = "magicsim_stretch_policy_v2"
PROMPT_DEFAULT = "Pick up the apple on the desk and hold it after retracting."
STATE_NAMES = ("lift_m", "total_extension_m", "head_pan_rad", "head_tilt_rad", "wrist_yaw_rad",
               "wrist_pitch_rad", "wrist_roll_rad", "left_finger_rad", "right_finger_rad",
               "forward_m_s", "yaw_rad_s")
ACTION_NAMES = ("forward_m_s", "yaw_rad_s", "lift_m_s", "total_extension_m_s", "wrist_yaw_target_rad",
                "head_pan_target_rad", "gripper_close", "wrist_pitch_target_rad")
HEAD_TILT_RAD = -0.6      # fixed in every demonstration
WRIST_ROLL_RAD = 0.0      # fixed in every demonstration
FINGER_OPEN_RAD = 0.32    # the campaigns' open target; closed = 0.0


# ---------------------------------------------------------------- msgpack codec
# Same encoding as openpi_client.msgpack_numpy (vendored to avoid the package).
import msgpack  # noqa: E402


def _pack(obj):
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def packb(o):
    return msgpack.packb(o, default=_pack)


def unpackb(b):
    return msgpack.unpackb(b, object_hook=_unpack)


# ---------------------------------------------------------------- cameras
# Copied verbatim from magicsim.HRI.policy.policy_execution (kept identical by a test).
class TemporalEnsemble:
    """Blend every predicted chunk that covers the current moment (ACT-style).

    Each 10-step chunk overlaps the previous ones, so for a moment ``t`` up to
    ~4 chunks hold an action. They are averaged with weight exp(-decay * k),
    k = how many steps into its chunk that action is, so the newest chunk
    (smallest k) counts most and an older chunk's far-future guess least.
    The binary gripper is never averaged: it follows the newest chunk.
    The same class is copied into scripts/inference/stretch_policy_client.py
    (the robot cannot import magicsim); a test keeps the two identical.
    """

    GRIPPER = 6

    def __init__(self, decay, step=0.1):
        if not decay > 0:
            raise ValueError("temporal ensemble decay must be > 0")
        self.decay, self.step = float(decay), float(step)
        self.chunks = []  # (actions [n x d], observation time), oldest first

    def add(self, actions, t0):
        self.chunks.append((np.asarray(actions, dtype=float).copy(), float(t0)))

    def action(self, t):
        rows, weights, keep = [], [], []
        for actions, t0 in self.chunks:
            k = int(round((t - t0) / self.step))
            if k < len(actions):
                keep.append((actions, t0))
            if 0 <= k < len(actions):
                rows.append(actions[k])
                weights.append(np.exp(-self.decay * k))
        newest, t0 = self.chunks[-1]
        self.chunks = keep or [(newest, t0)]
        if not rows:  # every chunk exhausted: hold the newest chunk's last action
            return newest[-1].copy()
        weights = np.asarray(weights) / np.sum(weights)
        out = np.sum(np.asarray(rows) * weights[:, None], axis=0)
        k = min(max(int(round((t - t0) / self.step)), 0), len(newest) - 1)
        out[self.GRIPPER] = newest[k][self.GRIPPER]
        return out


class RectifiedCamera:
    """RealSense colour stream rectified exactly like the simulator's virtual camera.

    With ``depth=(w, h)`` the camera also streams depth, aligned to the raw
    colour image, and a background thread keeps the newest pair: read() then
    returns the newest colour frame it has not returned before, and latest()
    the newest (raw colour, depth in metres, capture time) for the depth guard.
    ``background=True`` (the 10 Hz recorder) runs the same reader thread without
    depth, so peek() can copy the newest frame without taking it from read().
    """

    def __init__(self, calibration, device, profile, rotation_cw_deg, depth=None, fps=30, background=False):
        import cv2
        import pyrealsense2 as rs

        cam = calibration["cameras"][device]
        prof = cam["profiles"][profile]
        self.serial = cam["serial_number"]
        self.width, self.height = prof["resolution"]
        k = prof["intrinsics"]
        self.k_src = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]], dtype=np.float64)
        f = (k["fx"] + k["fy"]) / 2.0
        self.k_rect = np.array([[f, 0, k["cx"]], [0, f, k["cy"]], [0, 0, 1]], dtype=np.float64)
        self.dist = np.array(prof["distortion"]["coefficients"], dtype=np.float64)
        self.rotation = rotation_cw_deg
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.k_src, self.dist, None, self.k_rect, (self.width, self.height), cv2.CV_16SC2)
        self.cv2 = cv2
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, fps)
        self.with_depth = depth is not None
        if self.with_depth:
            cfg.enable_stream(rs.stream.depth, depth[0], depth[1], rs.format.z16, fps)
        started = self.pipe.start(cfg)
        if self.with_depth:
            self.depth_scale = started.get_device().first_depth_sensor().get_depth_scale()
            intr = started.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self.k_color = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float64)
            self.align = rs.align(rs.stream.color)
        self.threaded = self.with_depth or bool(background)
        if self.threaded:
            self._cv = threading.Condition()
            self._latest = None   # (seq, frameset, t): aligned only when the guard asks (latest())
            self._returned = 0
            self._stop = False
            threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        # Only keeps the newest frameset. Aligning every frame here (2 cameras x
        # 30 fps) starved the guard's YOLO thread on the robot: its view went
        # stale (0.25-2.4 s per update) and the demo stood still, 2026-10-21.
        seq = 0
        while not self._stop:
            try:
                frames = self.pipe.wait_for_frames(timeout_ms=2000)
            except RuntimeError:
                continue
            t = time.monotonic()
            frames.keep()
            seq += 1
            with self._cv:
                self._latest = (seq, frames, t)
                self._cv.notify_all()

    def latest(self):
        """(raw RGB, depth m aligned to it, capture time) or None before the first frame."""
        with self._cv:
            if self._latest is None:
                return None
            _, frames, t = self._latest
        aligned = self.align.process(frames)
        color = np.array(aligned.get_color_frame().get_data())
        depth = np.asanyarray(aligned.get_depth_frame().get_data()).astype(np.float32) * self.depth_scale
        return color, depth, t

    def _rectify(self, color):
        rect = self.cv2.remap(color, self.map1, self.map2, self.cv2.INTER_LINEAR)
        if self.rotation == 90:
            rect = np.ascontiguousarray(np.rot90(rect, k=-1))  # clockwise: (H, W) -> (W, H)
        return rect

    def seq(self):
        """Sequence number of the newest frame (0 before the first): peek() only when it changed."""
        if not self.threaded:
            raise RuntimeError("seq() needs the background reader (background=True or depth)")
        with self._cv:
            return 0 if self._latest is None else self._latest[0]

    def peek(self):
        """(rectified RGB, capture time) of the newest frame, without consuming it; None before the first frame."""
        if not self.threaded:
            raise RuntimeError("peek() needs the background reader (background=True or depth)")
        with self._cv:
            if self._latest is None:
                return None
            _, frames, t = self._latest
        return self._rectify(np.array(frames.get_color_frame().get_data())), t

    def read(self):
        if self.threaded:
            with self._cv:
                if not self._cv.wait_for(lambda: self._latest is not None and self._latest[0] > self._returned, 2.0):
                    raise RuntimeError(f"camera {self.serial}: no frame for 2 s")
                self._returned, frames = self._latest[0], self._latest[1]
            color = np.array(frames.get_color_frame().get_data())
        else:
            frames = self.pipe.wait_for_frames(timeout_ms=2000)
            color = np.asanyarray(frames.get_color_frame().get_data())  # H x W x 3, RGB
        return self._rectify(color)

    def stop(self):
        if self.threaded:
            self._stop = True
        self.pipe.stop()


# ---------------------------------------------------------------- 10 Hz recording
class StreamRecorder:
    """--record-dir at --record-hz (default 10): head + wrist JPEGs and the newest state/action, every tick.

    The per-request files (00000_head.jpg ...) only exist once per inference request (~2.7 per second), so a
    video made from them stutters although the robot moves at 10 Hz. This thread writes <record-dir>/stream/
    NNNNN_head.jpg, NNNNN_wrist.jpg and NNNNN.json ({"t", "state", "action"}) at a fixed rate from the cameras'
    newest frames (peek(): nothing is taken from the policy's read()). render_stream.py makes the video.
    """

    def __init__(self, record_dir, head, wrist, hz=10.0, t_start=None, quality=85):
        import cv2

        self.cv2, self.head, self.wrist = cv2, head, wrist
        self.dir = Path(record_dir) / "stream"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.period = 1.0 / float(hz)
        self.t_start = time.monotonic() if t_start is None else t_start
        self.enc = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
        self.state = self.action = None   # set by the control loop
        self.count = self.late = 0
        self._stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        next_t = time.monotonic()
        while not self._stop:
            h, w = self.head.peek(), self.wrist.peek()
            if h is not None and w is not None:
                n = self.count
                self.cv2.imwrite(str(self.dir / f"{n:05d}_head.jpg"), h[0][..., ::-1], self.enc)
                self.cv2.imwrite(str(self.dir / f"{n:05d}_wrist.jpg"), w[0][..., ::-1], self.enc)
                row = {"t": round(time.monotonic() - self.t_start, 3),
                       "head_age_s": round(time.monotonic() - h[1], 3), "wrist_age_s": round(time.monotonic() - w[1], 3),
                       "state": None if self.state is None else [round(float(x), 5) for x in self.state],
                       "action": None if self.action is None else [round(float(x), 5) for x in self.action]}
                (self.dir / f"{n:05d}.json").write_text(json.dumps(row))
                self.count += 1
            next_t += self.period
            rest = next_t - time.monotonic()
            if rest > 0:
                time.sleep(rest)
            else:
                self.late += 1
                next_t = time.monotonic()   # fell behind (slow disk / CPU): skip ahead, never burst

    def close(self):
        self._stop = True
        self.thread.join(timeout=2.0)
        print(f"recorded {self.count} frames at {1 / self.period:.0f} Hz to {self.dir} ({self.late} late ticks)", flush=True)


# ---------------------------------------------------------------- depth guard
class HandDetector:
    """MediaPipe Hands keypoints (21 per hand) as pixel (u, v) of a raw RGB frame."""

    def __init__(self):
        import mediapipe as mp

        self.hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=4, model_complexity=0,
                                              min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def pixels(self, rgb):
        res = self.hands.process(rgb)
        if not res.multi_hand_landmarks:
            return np.zeros((0, 2))
        h, w = rgb.shape[:2]
        return np.array([(lm.x * w, lm.y * h) for hand in res.multi_hand_landmarks for lm in hand.landmark])


class PersonSegmenter:
    """Ultralytics YOLO segmentation, person class only: an H x W bool mask of every person pixel."""

    # Small blobs are background clutter YOLO calls a person; real hands near the
    # gripper are large in the image. Fraction of the image area.
    MIN_AREA = 0.004

    def __init__(self, weights, conf=0.6, imgsz=320):
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(4)  # leave cores for the camera and control threads
        self.model, self.conf, self.imgsz = YOLO(weights), conf, imgsz

    def mask(self, rgb):
        import cv2

        res = self.model.predict(rgb[..., ::-1], classes=[0], conf=self.conf, imgsz=self.imgsz, verbose=False,
                                 retina_masks=False)[0]
        out = np.zeros(rgb.shape[:2], dtype=bool)
        if res.masks is None:
            return out
        for m in res.masks.data.cpu().numpy():
            m = cv2.resize(m.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            if m.mean() >= self.MIN_AREA:
                out |= m
        return out


class SafetyMonitor:
    """Feeds the depth guard from the cameras' newest frames in a background thread.

    The control loop sets ``joints`` every step; this thread pairs them with
    the newest head and wrist depth, finds people and hands, and calls guard.observe().
    The guard's limit() then sees gaps at most one frame plus this loop old.
    """

    def __init__(self, guard, head, wrist, hands, persons=None, period=0.1, person_conf=0.6):
        from depth_guard import CameraFrame

        self.guard, self.head, self.wrist, self.period = guard, head, wrist, period
        self.frame = CameraFrame
        self.detectors = {"head": HandDetector(), "wrist": HandDetector()} if hands else None
        self.segmenter = PersonSegmenter(persons, conf=person_conf) if persons else None
        self.joints = None
        self.view = {}  # camera -> (raw RGB, person mask or None): what the guard last looked at, for display
        self.cost_s = 0.0
        self.error = None
        self._stop = False
        threading.Thread(target=self._loop, daemon=True).start()

    def _frame(self, cam, name):
        got = cam.latest()
        if got is None:
            return None
        rgb, depth, t = got
        hands = self.detectors[name].pixels(rgb) if self.detectors else None
        mask = self.segmenter.mask(rgb) if self.segmenter else None
        self.view[name] = (rgb, mask)
        return self.frame(depth, cam.k_color, hands, t, person_mask=mask)

    def _loop(self):
        while not self._stop:
            t0 = time.monotonic()
            joints = self.joints
            if joints is not None:
                try:
                    head, wrist = self._frame(self.head, "head"), self._frame(self.wrist, "wrist")
                    if head is not None:
                        self.guard.observe(joints, head=head, wrist=wrist)
                except Exception as exc:  # noqa: BLE001 - the guard then goes stale and stops the robot
                    if self.error is None:
                        print(f"safety monitor error: {exc!r}", file=sys.stderr, flush=True)
                    self.error = repr(exc)
            self.cost_s = time.monotonic() - t0
            time.sleep(max(0.0, self.period - self.cost_s))

    def close(self):
        self._stop = True


# ---------------------------------------------------------------- motor finger reading
class MotorFingerClock:
    """finger_state "motor" (2026-10-30): the finger reading the model was trained on, from the gripper commands only.

    Wall-clock twin of magicsim.HRI.policy.policy_contract.MotorFinger: open 0.32 rad, a linear 1 s ramp to 0 after
    a close command and back after an open command, whatever the compliant fingers actually do. The simulator
    and the training data use the same reading, so holding or missing comes from the wrist camera in both.
    """

    OPEN_RAD = 0.32
    RAMP_S = 1.0

    def __init__(self, now=None):
        self.value = self.OPEN_RAD
        self.closed = False
        self.t = time.monotonic() if now is None else now

    def _advance(self, now):
        step = self.OPEN_RAD * max(0.0, now - self.t) / self.RAMP_S
        target = 0.0 if self.closed else self.OPEN_RAD
        self.value = float(np.clip(target, self.value - step, self.value + step))
        self.t = now

    def command(self, closed, now=None):
        self._advance(time.monotonic() if now is None else now)
        self.closed = bool(closed)

    def read(self, now=None):
        self._advance(time.monotonic() if now is None else now)
        return self.value


# ---------------------------------------------------------------- robot
class StretchBody:
    def __init__(self, gripper_closed_pct, gripper_open_pct, lock_base=False):
        import stretch_body.robot

        self.robot = stretch_body.robot.Robot()
        if not self.robot.startup():
            raise RuntimeError("stretch_body startup failed (is another process using the robot?)")
        self.gripper_closed_pct = gripper_closed_pct
        self.gripper_open_pct = gripper_open_pct
        self.last_gripper = None
        self._grip_peak = 0.0      # largest |gripper effort| since the last close command
        self._releasing = False    # opened after a hold: the floor stays until the fingers pass it
        # Lift/arm position hold: the simulator's arm resists external load
        # (--arm-hold in the campaigns), but stretch_body velocity 0 lets the
        # lift sag 2-7 cm over a run. Below HOLD_SPEED the joint is held at the
        # position latched when it stopped, instead of commanded to speed 0.
        self.hold = {"lift": None, "arm": None}
        # --lock-base: the wheels always get zero; lift, arm, wrist, head and
        # gripper still follow the policy (the logged action keeps the model's
        # base command so it can be inspected).
        self.lock_base = bool(lock_base)
        # Set by main() when the server's model was trained with finger_state "motor".
        self.motor_finger = None

    HOLD_SPEED = 0.005  # m/s; smaller commanded speeds count as "stay here"
    # Holding detector. The compliant fingers wrap an object and the motor closes to ~the same position with or
    # without it (apple 4 pct, empty 2 pct; 0.01 rad either way), while a simulator gripper stops on the object
    # (apple ~0.15 rad) and the policy reads that. The motor's effort while closing tells them apart (probe
    # 2026-10-29: empty peaks 24.8 %, apple 54.8-59.5 %); once it settles both read 6-7 %, so the peak since the close
    # command is kept until the gripper opens. Held = the finger reading is at least HELD_FINGER_RAD (None = off).
    HELD_EFFORT_PCT = 38.0
    HELD_FINGER_RAD = 0.15

    def _held_finger(self, finger, g):
        if self.HELD_FINGER_RAD is None:
            return finger, False
        if self.last_gripper:
            self._grip_peak = max(self._grip_peak, abs(float(g.get("effort", 0.0))))
            held = self._grip_peak > self.HELD_EFFORT_PCT
            self._releasing = held
        else:
            held = self._releasing and finger < self.HELD_FINGER_RAD
            self._releasing = held
        return (max(finger, self.HELD_FINGER_RAD) if held else finger), held

    def _velocity_or_hold(self, name, speed):
        joint = getattr(self.robot, name)
        if abs(speed) >= self.HOLD_SPEED:
            self.hold[name] = None
            joint.set_velocity(speed)
            return
        if self.hold[name] is None:
            self.hold[name] = float(joint.status["pos"])
        joint.move_to(self.hold[name])

    def _joint(self, group, name):
        return getattr(self.robot, group).get_joint(name)

    def state(self):
        r = self.robot
        st = r.get_status()
        lift = st["lift"]["pos"]
        ext = st["arm"]["pos"]
        head_pan = st["head"]["head_pan"]["pos"]
        head_tilt = st["head"]["head_tilt"]["pos"]
        eoa = st["end_of_arm"]
        wrist_yaw = eoa["wrist_yaw"]["pos"]
        wrist_pitch = eoa["wrist_pitch"]["pos"]
        wrist_roll = eoa["wrist_roll"]["pos"]
        g = eoa["stretch_gripper"]
        pct = g.get("pos_pct", g.get("pos"))
        frac = (pct - self.gripper_closed_pct) / (self.gripper_open_pct - self.gripper_closed_pct)
        finger = float(np.clip(frac, 0.0, 1.0)) * FINGER_OPEN_RAD
        finger_raw = finger
        finger, held = self._held_finger(finger, g)
        if self.motor_finger is not None:
            finger, held = self.motor_finger.read(), None
        base = st["base"]
        s = np.array([lift, ext, head_pan, head_tilt, wrist_yaw, wrist_pitch, wrist_roll,
                      finger, finger, base["x_vel"], base["theta_vel"]], dtype=np.float32)
        return s, {"gripper_raw": g, "finger_raw": finger_raw, "held": held, "grip_peak_effort": self._grip_peak}

    def apply(self, a, live):
        """a: 8 physical-unit commands (already clipped)."""
        r = self.robot
        if self.motor_finger is not None:
            self.motor_finger.command(a[6] >= 0.5)
        if not live:
            return
        if self.lock_base:
            r.base.set_velocity(0.0, 0.0)
        else:
            r.base.set_velocity(float(a[0]), float(a[1]))
        self._velocity_or_hold("lift", float(a[2]))
        self._velocity_or_hold("arm", float(a[3]))
        r.end_of_arm.move_to("wrist_yaw", float(a[4]))
        r.head.move_to("head_pan", float(a[5]))
        r.head.move_to("head_tilt", HEAD_TILT_RAD)
        r.end_of_arm.move_to("wrist_pitch", float(a[7]))
        r.end_of_arm.move_to("wrist_roll", WRIST_ROLL_RAD)
        closed = bool(a[6] >= 0.5)
        if closed != self.last_gripper:
            r.end_of_arm.move_to("stretch_gripper", self.gripper_closed_pct if closed else self.gripper_open_pct)
            self.last_gripper = closed
            self._grip_peak = 0.0
        r.push_command()

    def start_pose(self, lift=0.72, extension=0.12, finger_rad=0.25):
        """The training start configuration; slow, blocking, lift first so the arm clears.

        Defaults are the medians of the 300 training pickups' first frame:
        lift 0.72 m (range 0.50-0.95), arm out 0.12 m (0.09-0.15), head
        forward / tilt -0.6, wrist 0 / -0.11 / 0, fingers 0.25 rad.
        """
        r = self.robot
        r.lift.move_to(lift)
        r.push_command()
        r.lift.wait_until_at_setpoint(timeout=15.0)
        r.arm.move_to(extension)
        r.head.move_to("head_pan", 0.0)
        r.head.move_to("head_tilt", HEAD_TILT_RAD)
        r.end_of_arm.move_to("wrist_yaw", 0.0)
        r.end_of_arm.move_to("wrist_pitch", -0.11)
        r.end_of_arm.move_to("wrist_roll", WRIST_ROLL_RAD)
        pct = self.gripper_closed_pct + (finger_rad / FINGER_OPEN_RAD) * (self.gripper_open_pct - self.gripper_closed_pct)
        r.end_of_arm.move_to("stretch_gripper", pct)
        r.push_command()
        r.arm.wait_until_at_setpoint(timeout=15.0)
        time.sleep(2.0)
        self.last_gripper = None  # the first open command widens to the campaigns' 0.32 rad, as in training
        self._grip_peak, self._releasing = 0.0, False
        self.hold = {"lift": None, "arm": None}

    def stop_motion(self):
        r = self.robot
        try:
            r.base.set_velocity(0.0, 0.0)
            self._velocity_or_hold("lift", 0.0)  # hold, do not sag, while stopped
            self._velocity_or_hold("arm", 0.0)
            r.push_command()
        except Exception as exc:  # noqa: BLE001
            print("stop_motion failed:", exc, file=sys.stderr)

    def close(self):
        self.stop_motion()
        self.robot.stop()


# ---------------------------------------------------------------- deadman
class CommandFilter:
    """Deadbands and gripper hysteresis, applied to every executed command.

    The policy never outputs an exact zero: on 2026-10-19 the base crept at
    about +0.005 m/s for whole runs, and after a grasp the gripper flickered
    between open and closed (run 16:04 dropped the apple that way). Base,
    lift and arm velocities whose magnitude is below their deadband become 0.
    The gripper closes only when the model's close probability is at least
    0.5 + hysteresis, opens only when it is at most 0.5 - hysteresis, and
    never changes more often than once per `hold` seconds. The logged action
    carries the filtered values; `last_p` keeps the raw close probability.
    """

    def __init__(self, forward=0.01, yaw=0.03, lift=0.0, arm=0.0, hysteresis=0.15, hold=1.0):
        self.bands = ((0, float(forward)), (1, float(yaw)), (2, float(lift)), (3, float(arm)))
        self.hysteresis = float(hysteresis)
        self.hold = float(hold)
        self.closed = False          # the start pose opens the gripper
        self.last_change = None
        self.last_p = None

    def apply(self, a, now):
        a = np.array(a, dtype=float)
        for i, band in self.bands:
            if abs(a[i]) < band:
                a[i] = 0.0
        p = float(a[6])
        self.last_p = p
        want = self.closed
        if p >= 0.5 + self.hysteresis:
            want = True
        elif p <= 0.5 - self.hysteresis:
            want = False
        if want != self.closed and (self.last_change is None or now - self.last_change >= self.hold):
            self.closed = want
            self.last_change = now
        a[6] = 1.0 if self.closed else 0.0
        return a


class Deadman:
    """Space bar held in the terminal = allowed to move. Any lapse > hold_s stops."""

    def __init__(self, enabled, hold_s=0.5):
        self.enabled = enabled
        self.hold_s = hold_s
        self.last_press = 0.0
        if enabled:
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while True:
                ch = sys.stdin.read(1)
                if ch == " ":
                    self.last_press = time.monotonic()
                elif ch in ("q", "\x03"):
                    self.last_press = -1e9
                    break
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    def ok(self):
        return (not self.enabled) or (time.monotonic() - self.last_press) < self.hold_s


# ---------------------------------------------------------------- policy link
class PolicyLink:
    """Owns the websocket from a background thread so the control loop never
    blocks on the server. submit() hands over one request (never two in
    flight); poll() returns (t_req, reply, latency_s) once, or None while the
    request is still out; poll(wait=True) blocks for it. A server error or a
    timeout is raised from poll() in the calling thread."""

    def __init__(self, send, recv, reply_timeout):
        self._send, self._recv, self.timeout = send, recv, reply_timeout
        self._cv = threading.Condition()
        self._pending = None   # (req, t_req) waiting to be sent
        self._result = None    # (t_req, reply-or-exception, latency_s)
        self.in_flight = False
        self._stop = False
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, req, t_req):
        with self._cv:
            if self.in_flight:
                raise RuntimeError("PolicyLink: a request is already in flight")
            self._pending = (req, t_req)
            self.in_flight = True
            self._cv.notify_all()

    def _loop(self):
        while True:
            with self._cv:
                while self._pending is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                req, t_req = self._pending
                self._pending = None
            try:
                self._send(packb(req))
                raw = self._recv(timeout=self.timeout)
                if isinstance(raw, str):
                    raise RuntimeError(f"policy server error: {raw}")
                out = unpackb(raw)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the main thread by poll()
                out = exc
            with self._cv:
                self._result = (t_req, out, time.monotonic() - t_req)
                self.in_flight = False
                self._cv.notify_all()

    def poll(self, wait=False):
        with self._cv:
            if wait:
                while self._result is None and self.in_flight:
                    self._cv.wait()
            got, self._result = self._result, None
        if got is not None and isinstance(got[1], BaseException):
            raise got[1]
        return got

    def close(self):
        with self._cv:
            self._stop = True
            self._cv.notify_all()


# ---------------------------------------------------------------- main loop
def show_view(reply, record_dir, state):
    """Show the server's boxed head|wrist frames (if it sent them); save them next to the recording."""
    import cv2
    blobs = {k: reply.get(f"view/{k}_jpeg") for k in ("image", "wrist_image")}
    if blobs["image"] is None and blobs["wrist_image"] is None:
        if state is not False:
            print("note: --view asked but the server sent no annotated frames (start it with STRETCH_PERSON_BOXES)", flush=True)
        return False
    frames = {k: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for k, b in blobs.items() if b is not None}
    if record_dir:
        import os
        n = len([f for f in os.listdir(record_dir) if f.endswith("_head_boxed.jpg")])
        for k, name in (("image", "head"), ("wrist_image", "wrist")):
            if k in frames:
                cv2.imwrite(f"{record_dir}/{n:05d}_{name}_boxed.jpg", frames[k])
    if state == "no_display":
        return state
    import os
    if not os.environ.get("DISPLAY"):
        # cv2.imshow aborts the whole process (Qt xcb) when there is no X display,
        # e.g. in an ssh session: skip the window, keep saving the frames.
        print("note: no DISPLAY, so no --view window; boxed frames are saved to --record-dir "
              "(or watch the server's browser view, STRETCH_VIEW_HTTP)", flush=True)
        return "no_display"
    try:
        tiles = []
        for k in ("image", "wrist_image"):
            if k in frames:
                f = frames[k]; h = 480
                tiles.append(cv2.resize(f, (int(f.shape[1] * h / f.shape[0]), h)))
        cv2.imshow("policy view (person boxes)", np.concatenate(tiles, axis=1))
        cv2.waitKey(1)
        return True
    except Exception as exc:  # no X display on the robot shell
        print(f"note: cannot open a window for --view ({exc}); frames are still saved", flush=True)
        return "no_display"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="ws://127.0.0.1:8766")
    p.add_argument("--calibration", required=True, help="realsense_calibration.json")
    p.add_argument("--prompt", default=PROMPT_DEFAULT)
    p.add_argument("--cycle", type=float, default=0.3, help="seconds between policy requests (simulator: 0.3)")
    p.add_argument("--chunk-step", type=float, default=0.1, help="seconds per chunk action (training: 0.1)")
    p.add_argument("--watchdog", type=float, default=1.0, help="zero all velocities if the last reply is older than this")
    p.add_argument("--reply-timeout", type=float, default=10.0, help="give up on a request after this many seconds")
    p.add_argument("--live", action="store_true", help="actually move the robot (default: dry run, print only)")
    p.add_argument("--deadman", action="store_true", help="live only: require the space bar to be held (release = stop); off by default since 2026-10-19")
    p.add_argument("--no-deadman", action="store_true", help=argparse.SUPPRESS)  # kept so old commands still parse; it is the default
    p.add_argument("--duration", type=float, default=90.0, help="episode length in seconds")
    p.add_argument("--gripper-closed-pct", type=float, default=0.0, help="stretch_gripper pos_pct with fingertips touching")
    p.add_argument("--gripper-open-pct", type=float, default=190.0, help="stretch_gripper pos_pct fully open (measured 190.9 on this robot)")
    p.add_argument("--held-finger-rad", type=float, default=0.15,
                   help="finger reading while the gripper effort says it holds something (simulator apple 0.15); 0 = raw reading")
    p.add_argument("--start-pose", action="store_true", help="live only: first move to the training start pose (lift 0.72, arm out 0.12, head forward/tilt -0.6, wrist 0/-0.11/0, fingers 0.25 rad)")
    p.add_argument("--start-lift", type=float, default=0.72, help="start pose lift height in m (training 0.50-0.95, median 0.72)")
    p.add_argument("--start-extension", type=float, default=0.12, help="start pose arm extension in m (training 0.09-0.15, median 0.12)")
    p.add_argument("--log", default=f"logs/policy_client_{int(time.time())}.jsonl",
                   help="per-tick command log (default: logs/ next to where you run the client)")
    p.add_argument("--save-frames", default=None, help="directory to save the first 5 request image pairs as PNG")
    p.add_argument("--record-dir", default=None, help="save every request's head/wrist JPEG and state here, plus a steady --record-hz stream in <dir>/stream/ (render_stream.py makes the video)")
    p.add_argument("--record-hz", type=float, default=10.0, help="rate of the <record-dir>/stream/ recording (0 = only the per-request frames)")
    p.add_argument("--raw-images", action="store_true", help="send raw uint8 arrays instead of JPEG (15x more bytes)")
    p.add_argument("--jpeg-quality", type=int, default=92)
    p.add_argument("--lock-base", action="store_true",
                   help="never drive the wheels: the base stays put, only lift/arm/wrist/head/gripper follow the policy")
    p.add_argument("--rtc", action="store_true",
                   help="real-time chunking: tell an RTC server (STRETCH_RTC) the timing so each new chunk continues the previous one")
    p.add_argument("--deadband-forward", type=float, default=0.01, help="base forward speeds below this (m/s) become 0; 0 disables")
    p.add_argument("--deadband-yaw", type=float, default=0.03, help="base turn rates below this (rad/s) become 0; 0 disables")
    p.add_argument("--deadband-lift", type=float, default=0.0, help="lift speeds below this (m/s) become 0 (default off)")
    p.add_argument("--deadband-arm", type=float, default=0.0, help="arm extension speeds below this (m/s) become 0 (default off)")
    p.add_argument("--hold-speed", type=float, default=0.005, help="lift/arm speeds below this (m/s) hold the joint in place (default 0.005)")
    p.add_argument("--gripper-hysteresis", type=float, default=0.15,
                   help="close only when the model's close probability >= 0.5+h, open only when <= 0.5-h (0 = plain 0.5 threshold)")
    p.add_argument("--gripper-hold", type=float, default=1.0, help="minimum seconds between gripper open/close changes")
    p.add_argument("--view", action="store_true", help="ask the server for its annotated camera frames (person boxes), show them in a window, save them to --record-dir")
    p.add_argument("--ensemble", type=float, default=None, metavar="DECAY",
                   help="blend overlapping chunks instead of jumping to each new one (temporal ensembling); e.g. 0.3")
    p.add_argument("--no-overlap", action="store_true",
                   help="wait for every reply instead of stepping through the current chunk while the next one is computed")
    p.add_argument("--safety", choices=("off", "monitor", "on"), default="off",
                   help="depth guard: 'monitor' logs what it would limit, 'on' also limits forward/lift/extension")
    p.add_argument("--safety-hands", choices=("mediapipe", "off"), default="mediapipe",
                   help="hand keypoints for the arm/lift gate (catches a lone hand the person mask misses)")
    p.add_argument("--safety-persons", default="yolov8n-seg.pt", metavar="WEIGHTS",
                   help="YOLO segmentation weights for the person mask (hands, arms, bodies) of the arm/lift gate; 'off' disables")
    p.add_argument("--safety-base-stop", type=float, default=0.35, help="m from the front bumper: forward speed 0 here")
    p.add_argument("--safety-base-slow", type=float, default=0.90, help="m from the front bumper: full speed beyond this")
    p.add_argument("--safety-person-stop", type=float, default=0.12, help="m from the gripper: no motion toward a person here")
    p.add_argument("--safety-person-slow", type=float, default=0.35, help="m from the gripper: full speed beyond this")
    p.add_argument("--safety-retreat", action="store_true",
                   help="let the guard lower/raise the lift or retract the arm away from a person inside the stop distance")
    p.add_argument("--safety-front-x", type=float, default=0.06, help="m from base_link to the front bumper (URDF collision mesh: 0.058)")
    args = p.parse_args()

    import websockets.sync.client

    calibration = json.load(open(args.calibration))
    print("connecting to", args.server, flush=True)
    ws = websockets.sync.client.connect(args.server, compression=None, max_size=None, open_timeout=30)
    meta = unpackb(ws.recv())
    if meta.get("stretch_contract") != CONTRACT:
        raise SystemExit(f"policy server contract mismatch: {meta.get('stretch_contract')}")
    low = np.array(meta["action_low"], dtype=np.float64) if "action_low" in meta else None
    high = np.array(meta["action_high"], dtype=np.float64) if "action_high" in meta else None
    if low is None:
        raise SystemExit("server does not declare action limits; start it with hri_pi05_bounded.py serve")
    print("server:", {k: meta[k] for k in ("checkpoint", "recipe", "blanked_state", "finger_state", "command_decoding") if k in meta}, flush=True)

    guard = None
    if args.safety != "off":
        from depth_guard import DepthGuard, DepthGuardConfig

        guard = DepthGuard(DepthGuardConfig(
            base_front_x_m=args.safety_front_x, base_stop_m=args.safety_base_stop, base_slow_m=args.safety_base_slow,
            person_stop_m=args.safety_person_stop, person_slow_m=args.safety_person_slow, retreat=args.safety_retreat,
            base_locked=args.lock_base))
    stream = bool(args.record_dir and args.record_hz > 0)
    bg = {"background": True} if stream else {}   # the 10 Hz recorder peeks at the newest frames
    head = RectifiedCamera(calibration, "head_d435i", "color_1280x720", 90, depth=(848, 480) if guard else None, **bg)
    # Wrist D405 (USB 2) with depth at 30 fps stops sending frames once stretch_body
    # starts; 15 fps keeps streaming (measured on the robot 2026-10-21).
    wrist = RectifiedCamera(calibration, "wrist_d405", "color_640x480", 0, depth=(640, 480) if guard else None,
                            fps=15 if guard else 30, **bg)
    body = StretchBody(args.gripper_closed_pct, args.gripper_open_pct, lock_base=args.lock_base)
    body.HELD_FINGER_RAD = args.held_finger_rad or None
    finger_state = meta.get("finger_state", "measured")
    if finger_state == "motor":
        body.HELD_FINGER_RAD = None
        body.motor_finger = MotorFingerClock()
        print("finger state: motor (the model reads 0.32 open -> 0 closed over 1 s from the gripper commands)")
    elif finger_state == "measured":
        print(f"held finger: {body.HELD_FINGER_RAD} rad while the gripper effort says it holds something")
    else:
        raise SystemExit(f"unknown server finger_state {finger_state!r}")
    body.HOLD_SPEED = args.hold_speed
    print(f"hold speed: {body.HOLD_SPEED} m/s")
    monitor = None
    if guard:
        monitor = SafetyMonitor(guard, head, wrist, hands=args.safety_hands == "mediapipe",
                                persons=None if args.safety_persons == "off" else args.safety_persons)
        print(f"DEPTH GUARD {args.safety.upper()}: base stop/slow {args.safety_base_stop}/{args.safety_base_slow} m, "
              f"person stop/slow {args.safety_person_stop}/{args.safety_person_slow} m, "
              f"hands {args.safety_hands}, person mask {args.safety_persons}"
              + ("" if args.safety == "on" else " (logging only, commands are not changed)"), flush=True)
    if args.lock_base:
        print("BASE LOCKED: the wheels will not move; the model's base commands are logged only.", flush=True)
    if args.live:
        if body.robot.pimu.status.get("runstop_event"):
            raise SystemExit("Runstop is engaged: release the runstop button and rerun.")
        if args.start_pose:
            input(f"Moving to the training start pose (lift {args.start_lift} m, arm OUT {args.start_extension} m, head forward). "
                  "Clear the space in front of the arm and press Enter...")
            body.start_pose(args.start_lift, args.start_extension)
            print("start pose reached", flush=True)
        if args.deadman and not args.no_deadman:
            print("LIVE MODE. Hold the SPACE BAR to allow motion; release or press q to stop.", flush=True)
        else:
            print("LIVE MODE, no deadman: Ctrl-C or the run-stop button stops the robot.", flush=True)
    else:
        print("DRY RUN: commands are printed, nothing moves.", flush=True)
    # The deadman takes over the keyboard, so it starts only after the prompts.
    deadman = Deadman(enabled=args.live and args.deadman and not args.no_deadman)

    import os
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    log = open(args.log, "a")
    chunk, chunk_t0, idx = None, None, 0
    ensemble = TemporalEnsemble(args.ensemble, args.chunk_step) if args.ensemble else None
    cmd_filter = CommandFilter(args.deadband_forward, args.deadband_yaw, args.deadband_lift, args.deadband_arm,
                               args.gripper_hysteresis, args.gripper_hold)
    print(f"deadbands: forward {args.deadband_forward} m/s, yaw {args.deadband_yaw} rad/s, lift {args.deadband_lift}, arm {args.deadband_arm}; "
          f"gripper hysteresis {args.gripper_hysteresis}, hold {args.gripper_hold} s", flush=True)
    if args.rtc and ensemble:
        raise SystemExit("choose --rtc or --ensemble, not both")
    if args.rtc and not meta.get("real_time_chunking"):
        raise SystemExit("--rtc needs a server started with STRETCH_RTC (this one reports no real_time_chunking)")
    rtc_prev_t, rtc_delay = None, 2
    if args.rtc:
        print(f"real-time chunking on, server beta {meta['real_time_chunking']['beta']}", flush=True)
    if ensemble:
        print(f"temporal ensembling on, decay {args.ensemble}", flush=True)
    link = PolicyLink(ws.send, ws.recv, args.reply_timeout)
    overlap = not args.no_overlap
    print("inference overlap " + ("on: the next chunk is requested while this one runs" if overlap
                                  else "off: wait for every reply"), flush=True)
    last_reply = time.monotonic()
    t_start = time.monotonic()
    recorder = StreamRecorder(args.record_dir, head, wrist, args.record_hz, t_start) if stream else None
    if recorder is not None:
        print(f"recording {args.record_hz:.0f} Hz head + wrist to {recorder.dir}", flush=True)
    t_last_req = None
    latency = 0.0
    saved = 0
    view_ok = None
    try:
        while time.monotonic() - t_start < args.duration:
            tick = time.monotonic()
            # 1. observation + request, every --cycle seconds, never two in flight
            if not link.in_flight and (t_last_req is None or tick - t_last_req >= args.cycle - 0.5 * args.chunk_step):
                h = head.read()
                w = wrist.read()
                state, extra = body.state()
                if recorder is not None:
                    recorder.state = state
                assert h.shape == (1280, 720, 3) and w.shape == (480, 640, 3), (h.shape, w.shape)
                if args.raw_images:
                    req = {"observation/state": state, "observation/image": h, "observation/wrist_image": w, "prompt": args.prompt}
                else:
                    import cv2
                    enc = [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]
                    req = {"observation/state": state, "prompt": args.prompt,
                           "observation/image_jpeg": cv2.imencode(".jpg", h[..., ::-1], enc)[1].tobytes(),
                           "observation/wrist_image_jpeg": cv2.imencode(".jpg", w[..., ::-1], enc)[1].tobytes()}
                if args.save_frames and saved < 5:
                    import cv2, os  # noqa: E401
                    os.makedirs(args.save_frames, exist_ok=True)
                    cv2.imwrite(f"{args.save_frames}/head_{saved}.png", h[..., ::-1])
                    cv2.imwrite(f"{args.save_frames}/wrist_{saved}.png", w[..., ::-1])
                    json.dump({"state": state.tolist(), "gripper_raw": extra["gripper_raw"]}, open(f"{args.save_frames}/state_{saved}.json", "w"))
                    saved += 1
                if args.record_dir:
                    import cv2, os  # noqa: E401
                    os.makedirs(args.record_dir, exist_ok=True)
                    n_rec = len([f for f in os.listdir(args.record_dir) if f.endswith("_head.jpg")])
                    if "observation/image_jpeg" in req:
                        open(f"{args.record_dir}/{n_rec:05d}_head.jpg", "wb").write(req["observation/image_jpeg"])
                        open(f"{args.record_dir}/{n_rec:05d}_wrist.jpg", "wb").write(req["observation/wrist_image_jpeg"])
                    else:
                        cv2.imwrite(f"{args.record_dir}/{n_rec:05d}_head.jpg", h[..., ::-1]); cv2.imwrite(f"{args.record_dir}/{n_rec:05d}_wrist.jpg", w[..., ::-1])
                    json.dump({"t": round(time.monotonic() - t_start, 3), "state": state.tolist()}, open(f"{args.record_dir}/{n_rec:05d}.json", "w"))
                t_req = time.monotonic()
                if args.rtc:
                    if rtc_prev_t is not None:
                        req["rtc/steps_since_previous"] = int(round((t_req - rtc_prev_t) / args.chunk_step))
                        req["rtc/delay"] = int(rtc_delay)
                    rtc_prev_t = t_req
                if args.view:
                    req["view"] = True
                link.submit(req, t_req)
                t_last_req = t_req
            # 2. a reply, if one has arrived (without overlap: wait for it, as the old loop did)
            got = link.poll(wait=not overlap)
            if got is not None:
                t_req, reply, latency = got
                actions = np.asarray(reply["actions"], dtype=np.float64)
                if args.view:
                    view_ok = show_view(reply, args.record_dir, view_ok)
                rtc_delay = max(1, int(round(latency / args.chunk_step)))
                if latency > args.cycle:
                    print(f"note: round trip {latency:.2f}s exceeds the {args.cycle}s cycle; the link paces the requests", flush=True)
                if actions.shape != (10, 8) or not np.isfinite(actions).all():
                    raise RuntimeError(f"bad action chunk {actions.shape}")
                chunk = np.clip(actions, low, high)
                chunk[:, 6] = np.clip(actions[:, 6], 0.0, 1.0)  # raw close probability; CommandFilter decides open/closed
                chunk_t0 = t_req  # indexed from when its observation was taken, so a late reply skips the stale steps
                if ensemble:
                    ensemble.add(chunk, chunk_t0)
                last_reply = time.monotonic()
            # 3. one chunk step (nothing until the first chunk is here)
            now = time.monotonic()
            joints = None
            if guard:
                from depth_guard import joints_from_state

                live_state = body.state()[0]  # every step: the request-time state is up to a cycle old
                joints = dict(joints_from_state(live_state), forward_m_s=float(live_state[9]))
                monitor.joints = joints
            if chunk is not None:
                k = int(round((now - chunk_t0) / args.chunk_step))
                a = ensemble.action(now) if ensemble else chunk[min(max(k, 0), 9)]
                a = cmd_filter.apply(a, now)
                safety = None
                if guard:
                    a_safe, safety = guard.limit(a, now, joints)
                    if args.safety == "on":
                        a = a_safe
                    safety = dict(safety, safe_action=[round(float(x), 4) for x in a_safe[[0, 2, 3]]],
                                  monitor_ms=round(monitor.cost_s * 1000))
                allowed = deadman.ok() and (now - last_reply) < args.watchdog
                if allowed:
                    body.apply(a, args.live)
                    if recorder is not None:
                        recorder.action = np.array(a, dtype=np.float64)
                else:
                    body.stop_motion()
                row = {"t": round(now - t_start, 3), "k": k, "latency_s": round(latency, 3), "allowed": allowed,
                       "in_flight": link.in_flight, "state": [round(float(x), 4) for x in state],
                       "action": [round(float(x), 4) for x in a], "raw0": [round(float(x), 4) for x in actions[0]],
                       "grip_p": round(cmd_filter.last_p, 3), "base_locked": args.lock_base}
                if safety is not None:
                    row["safety"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in safety.items()}
                log.write(json.dumps(row) + "\n")
                print(f"t={row['t']:6.1f}s lat={latency*1000:4.0f}ms k={k}{'*' if link.in_flight else ' '} "
                      + " ".join(f"{n[:6]}={v:6.2f}" for n, v in zip(ACTION_NAMES, a))
                      + ("" if allowed else "  [STOPPED: deadman/watchdog]")
                      + ("" if safety is None or safety["mode"] == "pass" else
                         f"  [GUARD {safety['mode']}{'' if args.safety == 'on' else ' (monitor)'}: "
                         + ",".join(safety["reasons"]) + "]"), flush=True)
            # 4. pace the loop at the chunk step
            rest = args.chunk_step - (time.monotonic() - tick)
            if rest > 0:
                time.sleep(rest)
    except KeyboardInterrupt:
        print("interrupted", flush=True)
    finally:
        if monitor:
            monitor.close()
        if recorder is not None:
            recorder.close()
        body.close()
        head.stop()
        wrist.stop()
        log.close()
        link.close()
        ws.close()
        print("stopped; log:", args.log, flush=True)


if __name__ == "__main__":
    main()
