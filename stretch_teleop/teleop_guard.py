"""The depth safety guard inside the Quest teleop: it overrides the operator when someone gets close.

stretch_quest_teleop.py --guard on puts scripts/safety/depth_guard.py (the coupled CBF-QP over forward, yaw, lift
and extension) between the operator's commands and the robot, exactly where the policy client puts it
(stretch_policy_client.py --safety on). What the operator asks for is the "wanted" command; what the robot gets,
and what the episode records as the action, is the guard's answer:

    person / solid in the corridor ahead      the base slows and stops (0.35 m), it never drives into anyone
    person at the base, inside 0.12 m        the base backs away (<= 5 cm/s) and turns away (<= 0.3 rad/s)
    hand / arm / body at the gripper or tube  extension and lift are slowed, stopped and, inside 0.12 m, retracted or
                                              lifted away (retreat), whatever the sticks say
    no depth, head camera covered             nothing moves toward the front or the gripper

Everything else (yaw with no one near, wrist, head, gripper) passes untouched, so the operator keeps steering around
the person while the guard holds the line. The guard's view (YOLO person mask on the head and wrist depth) comes
from scripts/safety/guard_perception.py, a child process that also owns the two RealSense cameras and shares their
rectified colour frames with the teleop (a device cannot be opened twice).

Recorded per tick (guard.npz next to actions.npy): the wanted command, the guard's command, the mode (pass / slow /
stop / retreat), the override flag, the person and corridor gaps and the reasons, so the exported training data
shows the policy stopping for a crosser and retracting from a blocking hand with the operator's recovery after it.

``--guard monitor`` logs all of this but applies the operator's command unchanged (for a first robot test).
"""

from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "safety"), str(HERE.parent / "inference")]

MODES = ("pass", "slow", "stop", "retreat")
MODE_CODE = {m: i for i, m in enumerate(MODES)}
REASON_TEXT = {
    "obstacle_near_base": "obstacle ahead",
    "person_near_base": "person at the base",
    "person_near_tube": "person at the arm",
    "person_near_gripper": "person at the gripper",
    "stale_depth": "no fresh depth",
    "head_camera_covered": "head camera covered",
    "corridor_not_in_view": "corridor out of view",
    "no_safe_motion": "no safe motion: holding",
    "speed_limit": "speed limit",
}


def guard_config(args) -> dict:
    """DepthGuardConfig keyword arguments from the teleop's --guard-* flags."""
    return dict(base_stop_m=args.guard_base_stop, base_slow_m=args.guard_base_slow,
                person_stop_m=args.guard_person_stop, person_slow_m=args.guard_person_slow,
                retreat=not args.guard_no_retreat, base_locked=args.guard_lock_base,
                people_only=not args.guard_base_obstacles)


def describe(info: dict) -> str:
    """Short operator-facing text for a guard decision: 'SAFETY STOP: person at the gripper 0.09 m'."""
    mode = info.get("mode", "pass")
    if mode == "pass":
        return "guard pass"
    words = [REASON_TEXT.get(r, r.replace("_", " ")) for r in info.get("reasons", [])]
    gaps = []
    if info.get("person_d") is not None:
        gaps.append(f"person {info['person_d']:.2f} m")
    if info.get("base_d") is not None and any(r in ("obstacle_near_base", "person_near_base") for r in info.get("reasons", [])):
        gaps.append(f"ahead {info['base_d']:.2f} m")
    return f"SAFETY {mode.upper()}: " + ", ".join(words or ["-"]) + (f" ({'; '.join(gaps)})" if gaps else "")


class TeleopGuard:
    """guard.limit() around the operator's command, with override events and the start-pose check.

    ``eyes`` is a PerceptionProcess (robot) or FakePerception (--sim): its ``guard`` holds the newest observation,
    ``send(joints, lines)`` tells it the joints to compute the next view for.
    """

    def __init__(self, eyes, mode: str, hold_s: float = 0.0):
        if mode not in ("monitor", "on"):
            raise ValueError(f"guard mode {mode!r}: 'monitor' or 'on'")
        from depth_guard import joints_from_state

        self.eyes, self.mode = eyes, mode
        self.guard = eyes.guard
        self.cfg = self.guard.config
        self._joints_from_state = joints_from_state
        self.active = False            # the guard's last decision was not "pass"
        self.active_since = None
        self.ticks = {"total": 0, "override": 0, "stop": 0, "retreat": 0, "slow": 0}
        self.min_person_d = math.inf
        self.last_info: dict = {"mode": "pass", "reasons": []}

    def limit(self, action, now: float, state, lines=None):
        """(command for the robot, guard info, events). info['safe'] is the guard's command, 'override' says it was applied."""
        joints = dict(self._joints_from_state(state), forward_m_s=float(state[9]))
        self.eyes.send(joints, lines)
        safe, info = self.guard.limit(np.asarray(action, dtype=float), now, joints)
        info = dict(info)
        mode = info.get("mode", "pass")
        applied = np.array(safe if self.mode == "on" else action, dtype=float)
        info["safe"] = [float(x) for x in safe]
        info["override"] = bool(self.mode == "on" and mode != "pass")
        info["text"] = describe(info)
        events = []
        active = mode != "pass"
        if active and not self.active:
            events.append("guard_on")
            self.active_since = now
        elif not active and self.active:
            events.append("guard_off")
            self.active_since = None
        self.active = active
        self.ticks["total"] += 1
        if active:
            self.ticks[mode] = self.ticks.get(mode, 0) + 1
            if info["override"]:
                self.ticks["override"] += 1
        if info.get("person_d") is not None:
            self.min_person_d = min(self.min_person_d, float(info["person_d"]))
        self.last_info = info
        return applied, info, events

    def blocks_start_pose(self, now: float) -> Optional[str]:
        """Why the blind start-pose move (a position move the guard cannot filter) must wait, or None."""
        obs = getattr(self.guard, "_obs", None)
        if obs is None or now - obs["t"] > self.cfg.stale_s:
            return "no fresh depth view"
        if obs.get("person_d") is not None and obs["person_d"] < self.cfg.person_slow_m:
            return f"person {obs['person_d']:.2f} m from the arm (< {self.cfg.person_slow_m} m)"
        people = obs.get("person_points")
        if people is not None and len(people):
            from depth_guard import _footprint
            d = float(np.min(_footprint(people, self.cfg.base_front_x_m)[0]))
            if d < self.cfg.base_stop_m:
                return f"person {d:.2f} m from the base (< {self.cfg.base_stop_m} m)"
        if obs.get("base_d") is not None and obs["base_d"] < self.cfg.base_stop_m:
            return f"obstacle {obs['base_d']:.2f} m ahead (< {self.cfg.base_stop_m} m)"
        return None

    def meta(self, persons=None, person_conf=None) -> dict:
        """episode.json 'guard' entry: how the guard was set up for this session."""
        return {"mode": self.mode, "config": asdict(self.cfg), "persons": persons, "person_conf": person_conf,
                "applies_to": "forward, yaw, lift, extension (wrist, head and gripper pass)",
                "recorded": "guard.npz: wanted (operator) and safe (guard) commands per tick; actions.npy = what the robot got"}

    def summary(self) -> dict:
        t = self.ticks
        return {"ticks": t["total"], "override_ticks": t["override"], "stop_ticks": t.get("stop", 0),
                "retreat_ticks": t.get("retreat", 0), "slow_ticks": t.get("slow", 0),
                "override_fraction": (t["override"] / t["total"]) if t["total"] else 0.0,
                "min_person_d_m": None if math.isinf(self.min_person_d) else round(self.min_person_d, 3)}


# ---------------------------------------------------------------- recorder side
def guard_row(info: dict, wanted) -> dict:
    """What the recorder keeps per tick."""
    return {"wanted": np.asarray(wanted, dtype=np.float32).copy(), "safe": np.asarray(info["safe"], dtype=np.float32),
            "mode": info.get("mode", "pass"), "override": bool(info.get("override")),
            "person_d": info.get("person_d"), "base_d": info.get("base_d"), "reasons": ",".join(info.get("reasons", []))}


def pack_guard(rows) -> dict:
    """guard.npz arrays (T ticks)."""
    nan = float("nan")
    return {"wanted": np.stack([r["wanted"] for r in rows]) if rows else np.zeros((0, 8), np.float32),
            "safe": np.stack([r["safe"] for r in rows]) if rows else np.zeros((0, 8), np.float32),
            "mode_code": np.array([MODE_CODE.get(r["mode"], 0) for r in rows], dtype=np.int8),
            "override": np.array([r["override"] for r in rows], dtype=bool),
            "person_d": np.array([nan if r["person_d"] is None else r["person_d"] for r in rows], dtype=np.float32),
            "base_d": np.array([nan if r["base_d"] is None else r["base_d"] for r in rows], dtype=np.float32),
            "reasons": np.array([r["reasons"] for r in rows], dtype=str),
            "modes": np.array(MODES, dtype=str)}


def episode_guard_summary(rows) -> dict:
    n = len(rows)
    modes = [r["mode"] for r in rows]
    d = [r["person_d"] for r in rows if r["person_d"] is not None]
    return {"ticks": n, "override_ticks": int(sum(r["override"] for r in rows)),
            "stop_ticks": modes.count("stop"), "retreat_ticks": modes.count("retreat"), "slow_ticks": modes.count("slow"),
            "override_fraction": (sum(r["override"] for r in rows) / n) if n else 0.0,
            "min_person_d_m": (round(min(d), 3) if d else None)}


# ---------------------------------------------------------------- cameras from the perception process
class SharedCameraReader:
    """The teleop's camera when the guard's child process owns the device: latest() like CameraThread."""

    def __init__(self, shared, name):
        self.shared, self.name = shared, name
        self.error = None
        self._cached = (0, None)       # (seq, (frame, t)): the parent polls faster than frames arrive; copy 2.7 MB only when new

    def latest(self):
        seq = int(self.shared.header[0])
        if seq == 0:
            return None
        if seq != self._cached[0]:
            got = self.shared.read()
            self._cached = (got[2], (got[0], got[1]))
        return self._cached[1]

    def stop(self):
        pass


def open_guarded_cameras(args, config: dict):
    """PerceptionProcess that owns the cameras + the two readers (head, wrist) the teleop records from."""
    from guard_perception import PerceptionProcess

    eyes = PerceptionProcess(args.calibration, config, hands=False,
                             persons=None if args.guard_persons == "off" else args.guard_persons,
                             person_conf=args.guard_person_conf, wrist_fps=15, record=args.guard_record,
                             view_port=args.guard_view_port, share_frames=True)
    return eyes, SharedCameraReader(eyes.frames["head"], "head_cam"), SharedCameraReader(eyes.frames["wrist"], "wrist_cam")


# ---------------------------------------------------------------- --sim: scripted people
class FakePerception:
    """--sim stand-in for the perception process: people appear on a schedule, no cameras.

    ``schedule`` = [(t0, t1, where)] in seconds since start, where = "hand" (a hand 6 cm past the grasp centre, in
    the way of the extension) or "front" (a person 0.25 m ahead of the bumper). The observation is built straight in
    base_link from the joints the teleop sends, so guard.limit() runs the real QP.
    """

    def __init__(self, config: dict, schedule, hz: float = 10.0):
        from depth_guard import DepthGuard, DepthGuardConfig

        self.guard = DepthGuard(DepthGuardConfig(**config))
        self.schedule = list(schedule)
        self.monitor_ms = 0
        self.boxes = {"head": [], "wrist": []}
        self.frames = {}
        self.joints = None
        self.t0 = time.monotonic()
        self.period = 1.0 / hz
        self._stop = False
        threading.Thread(target=self._loop, daemon=True, name="fake-eyes").start()

    def send(self, joints, lines=None):
        self.joints = joints

    def where(self, now):
        t = now - self.t0
        return [w for (a, b, w) in self.schedule if a <= t < b]

    def observation(self, joints, now):
        from depth_guard import GRIPPER_RADIUS_M, _nearest, arm_segments, extension_direction, gripper_segment

        cfg = self.guard.config
        obs = {"t": now, "base_d": None, "base_seen": 1.0, "head_holes": 0.0, "person_points": np.zeros((0, 3)),
               "person_cameras": [], "base_points": np.zeros((0, 3)), "person_d": None,
               "base_closing": 0.0, "person_closing": 0.0}
        people = []
        for w in self.where(now):
            if w == "hand":
                _, grasp = gripper_segment(joints)
                p = grasp + extension_direction(joints) * (GRIPPER_RADIUS_M + 0.06)
                people += [p, p + (0, 0, 0.01), p + (0, 0, -0.01)]
                obs["person_cameras"].append("wrist")
            elif w == "front":
                p = np.array([cfg.base_front_x_m + 0.25, 0.0, 0.6])
                people += [p, p + (0, 0.02, 0), p + (0, -0.02, 0)]
                if not cfg.people_only:
                    obs["base_points"] = np.array(people[-3:])
                    obs["base_d"] = 0.25
                obs["person_cameras"].append("head")
        if people:
            pts = np.array(people)
            dist = np.sort(_nearest(pts, arm_segments(joints))[0])
            obs["person_points"] = pts
            obs["person_d"] = float(dist[min(cfg.person_rank, len(dist)) - 1])
        self.boxes = {"head": [[200, 300, 500, 900]] if "front" in self.where(now) else [],
                      "wrist": [[200, 100, 450, 400]] if "hand" in self.where(now) else []}
        return obs

    def _loop(self):
        while not self._stop:
            if self.joints is not None:
                now = time.monotonic()
                self.guard.set_observation(self.observation(self.joints, now))
            time.sleep(self.period)

    def close(self):
        self._stop = True


def parse_schedule(text: str):
    """'1:3:hand,5:7:front' -> [(1.0, 3.0, 'hand'), (5.0, 7.0, 'front')]."""
    out = []
    for item in (text or "").split(","):
        item = item.strip()
        if not item:
            continue
        a, b, where = item.split(":")
        if where not in ("hand", "front"):
            raise ValueError(f"--sim-person: {where!r} is not 'hand' or 'front'")
        out.append((float(a), float(b), where))
    return out
