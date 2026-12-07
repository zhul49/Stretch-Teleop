#!/usr/bin/env python3
"""Meta Quest teleop of a real Stretch 3, recording pi0.5-style demonstrations.

Runs ON THE ROBOT (stretch_body, pyrealsense2, opencv, numpy). The Quest browser streams the
controllers and the headset pose to quest_server.py (same machine, WebXR page index.html), which
forwards every XR frame to this script over UDP 5920 (quest_link.py). Nothing is installed on
the Quest; see README.md / run_quest_teleop.sh.

    python3 stretch_quest_teleop.py --task "Pick up the apple on the desk and hold it after retracting." \
        --calibration realsense_calibration.json --live

Mapping (velocity contract magicsim_stretch_policy_v2, the same 8 commands the policy outputs):

    left grip or trigger (hold)   deadman: released = every velocity 0, servo targets hold
    left stick                    base: up/down = forward/back (<= 0.22 m/s), left/right = turn (<= 0.45 rad/s)
    right stick                   up/down = lift (<= 0.16 m/s), right/left = arm out/in (<= 0.18 m/s)
    right grip + right stick      wrist: left/right = yaw rate, up/down = pitch rate (works without the left grip; lift/arm stop)
    --arm clutch                  the right grip is a CLUTCH instead: the gripper follows your hand from where it was when you
                                  squeezed, in the direction you faced. FACE THE DESK (the direction the arm reaches):
                                  forward/back = arm out/in, up/down = lift (both position following), left/right = the base
                                  slides along its wheels (hand left = robot forward, since the arm points to the robot's right;
                                  left grip held too; 5 cm dead zone, 15 cm = full speed; a pushed left stick switches this off until the
                                  hand is back in the dead zone), turning the controller = wrist yaw,
                                  tilting = wrist pitch (rolling = roll with --wrist-roll). Same 8 recorded commands.
    right trigger (hold)          gripper closed while held, opens when released (--gripper toggle: a tap toggles instead);
                                  the right controller untracked or the Quest silent keeps the gripper as it was
    A                             go to the start pose (not while recording); the head ends straight along the base's forward and
                                  then follows your head from where you look at that moment
    B                             head pan follows the headset yaw: on from the start, B toggles (reference = where you looked when it came on)
    X tap                         start recording an episode (from the start pose)
    Y tap / Y held 1 s            stop and save the episode / discard it (quest_server.py buzzes the controllers)
    left stick click              head pan target back to 0 (recentres the follow reference too)
    head lock (on; --no-head-lock) turning the base turns the head back by the same angle (wheel odometry), so the head
                                  camera keeps looking at the same spot in the room; the pan range still limits it

The control loop runs at the contract's 10 Hz: every tick reads the newest camera frames and the measured
state (observation j), maps the newest Quest frame to the 8 commands (action j), applies them, and while
recording appends both. Stopping appends one final observation, so an episode has T+1 observations and
T actions like the simulator's (obs[j] precedes action[j]).

Episode directory (format "stretch_teleop_episode_v1", converted by tools/hri_teleop_export.py):

    <out>/<task slug>/<YYYYmmdd_HHMMSS>_epNNN/
        episode.json                  task, contract, times, start pose, calibration sha256, counts, gripper mapping
        state.npy        (T+1, 11)    float32, the contract's STATE_NAMES (head tilt / wrist roll are measured)
        actions.npy      (T, 8)       float32, the contract's ACTION_NAMES in physical units, gripper binary
        time_s.npy       (T+1,)       float64, seconds since the first observation (monotonic clock)
        head_cam/NNNNNN.jpg           720x1280 rectified + rotated like the simulator's head camera (T+1 frames)
        wrist_cam/NNNNNN.jpg          640x480 rectified wrist camera (T+1 frames)
        quest.npz                     the raw Quest frame used at every tick (poses, sticks, buttons), for audits
        recording.json                present only while the episode is open (a crash leaves it behind)

Safety: contract speed caps, a watchdog (no Quest frame for --quest-timeout s = all velocities 0, lift/arm
held), the runstop button (engaged = nothing is applied), dry run by default (--live moves the robot),
--sim runs the whole thing with a fake robot and fake cameras (for tests on a workstation, with fake_quest.py).

--guard on (teleop_guard.py, scripts/safety/depth_guard.py): the depth safety guard overrides the operator, for
PEOPLE only (YOLO person mask; walls and furniture are the operator's business unless --guard-base-obstacles). A
person ahead stops the base at 0.35 m and, inside, makes it back and turn away slowly; a hand, arm or body at the
gripper or the arm tube slows, stops and then retracts / lifts the arm away, whatever the sticks say; no fresh depth
stops forward, lift and extension. --guard monitor only logs the decision and NEVER changes the command. The guard's child process owns both
cameras (YOLO person mask on the depth) and shares the rectified frames with this script. The headset shows
SAFETY STOP / RETREAT with a double buzz; episodes record the wanted and the guarded command per tick
(guard.npz) and actions.npy holds what the robot got, so the data teaches the policy to stop and retreat too.
--guard monitor logs the same and changes nothing. A is refused while someone is within the guard's slow range.
--sim --guard on --sim-person 1:3:hand,5:7:front scripts people for a workstation run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import re
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(Path.home() / "stretch_policy"), str(HERE.parent / "inference")]
from quest_link import BASE_PORT, STATUS_PORT, QuestLink, QuestState, quat_to_mat  # noqa: E402

EPISODE_FORMAT = "stretch_teleop_episode_v1"
CONTRACT = "magicsim_stretch_policy_v2"
STATE_NAMES = ("lift_m", "total_extension_m", "head_pan_rad", "head_tilt_rad", "wrist_yaw_rad",
               "wrist_pitch_rad", "wrist_roll_rad", "left_finger_rad", "right_finger_rad",
               "forward_m_s", "yaw_rad_s")
ACTION_NAMES = ("forward_m_s", "yaw_rad_s", "lift_m_s", "total_extension_m_s", "wrist_yaw_target_rad",
                "head_pan_target_rad", "gripper_close", "wrist_pitch_target_rad")
MAX_SPEED = (0.22, 0.45, 0.16, 0.18)          # magicsim.HRI.expert.motion.Limits().max_speed: forward, yaw, lift, extension
WRIST_YAW_RANGE = (-1.57, 1.571)              # policy_contract ACTION_LOW/HIGH
HEAD_PAN_RANGE = (-1.571, 1.5)
WRIST_PITCH_RANGE = (-1.57, 0.56)
WRIST_ROLL_RANGE = (-1.57, 1.57)               # Stretch 3 URDF; outside the policy contract (roll is fixed at 0 there)
HEAD_TILT_RAD = -0.6                          # fixed in every demonstration (stretch_policy_client.py)
WRIST_ROLL_RAD = 0.0
FINGER_OPEN_RAD = 0.32                        # the campaigns' open target; closed = 0.0
START_FINGER_RAD = 0.25                       # finger opening at the start pose (--start-finger; FINGER_OPEN_RAD = fully open)
CONTROL_HZ = 10
START_POSE = {"lift": 0.72, "extension": 0.12, "head_pan": 0.0, "wrist_yaw": 0.0, "wrist_pitch": -0.11}
START_TOLERANCE = {"lift": 0.05, "extension": 0.05, "head_pan": 0.15, "wrist_yaw": 0.15, "wrist_pitch": 0.15}
LOW = np.array([-m for m in MAX_SPEED] + [WRIST_YAW_RANGE[0], HEAD_PAN_RANGE[0], 0.0, WRIST_PITCH_RANGE[0]])
HIGH = np.array([*MAX_SPEED, WRIST_YAW_RANGE[1], HEAD_PAN_RANGE[1], 1.0, WRIST_PITCH_RANGE[1]])


# ---------------------------------------------------------------- mapping
def stick_curve(x: float, deadzone: float = 0.12) -> float:
    """Thumbstick axis -> [-1, 1]: a dead zone, then quadratic so small deflections give fine speeds."""
    a = abs(float(x))
    if a < deadzone:
        return 0.0
    u = min(1.0, (a - deadzone) / (1.0 - deadzone))
    return math.copysign(u * u, x)


def head_yaw(pose7) -> Optional[float]:
    """Headset yaw in rad (left = +) from a WebXR pose [x, y, z, qx, qy, qz, qw]: x right, y up, z back."""
    if pose7 is None:
        return None
    x, y, z, w = (float(v) for v in pose7[3:7])
    # forward = R @ (0, 0, -1); yaw = atan2(-fx, -fz) = atan2(2(xz + yw), 1 - 2(x^2 + y^2))
    return math.atan2(2.0 * (x * z + y * w), 1.0 - 2.0 * (x * x + y * y))


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def rot_y(angle: float) -> np.ndarray:
    """Rotation about the WebXR up axis (+y); rot_y(a) @ (0, 0, -1) turns the forward vector left by a."""
    c, s_ = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])


def creep(displacement: float, dead: float, full: float, cap: float) -> float:
    """Hand displacement along an axis -> base velocity: nothing inside +-dead, the cap at +-full, linear between."""
    a = abs(displacement)
    if a <= dead:
        return 0.0
    return math.copysign(min(1.0, (a - dead) / (full - dead)) * cap, displacement)


@dataclass
class Mapped:
    action: np.ndarray                 # 8 contract commands, inside LOW..HIGH
    roll: Optional[float] = None       # wrist roll servo target when --wrist-roll is on (not part of the contract)
    events: tuple = ()                 # "record_start", "record_stop", "discard", "start_pose", "head_follow_on/off", "head_centre", "gripper_closed/open", "clutch_on/off"
    connected: bool = True
    deadman: bool = False
    note: str = ""


@dataclass
class Mapper:
    """Newest Quest frame + measured state -> the 8 contract commands. Pure, so it is unit-tested."""

    speed_scale: float = 1.0
    timeout_s: float = 0.3
    arm_mode: str = "sticks"           # "sticks": right grip + stick = wrist rates; "clutch": right grip = the gripper follows the hand
    k_pos: float = 4.0                 # clutch: lift / extension velocity per metre of position error (capped by the contract)
    pos_dead: float = 0.005            # clutch: m of error that counts as "there"
    # clutch: the joints' own acceleration limits (stretch_body "default" motion profile, measured on recordings of
    # 2026-11-22..26: arm 0.14 m/s2, lift 0.20 m/s2). The follow speed is kept to what the joint can brake from in the
    # distance left, counted from where it would stop if it braked now. Without this a fast pull of the hand drove the
    # arm at the cap until 4.5 cm from the target, the arm needed 12 cm to stop, overshot, and bounced (2026-11-27).
    joint_accel: tuple = (0.20, 0.14)  # lift, extension, m/s2
    brake_margin: float = 0.8          # use this share of the acceleration when planning the stop
    _prev_arm: Optional[tuple] = None  # (lift, extension) of the previous tick, for the joints' measured speed
    base_dead: float = 0.05            # clutch: hand forward / back inside this = no base motion
    base_full: float = 0.15            # clutch: hand this far = base at the cap
    clutch: Optional[dict] = None      # the frame and joint values captured when the right grip closed
    discard_hold_s: float = 1.0
    wrist_yaw_rate: float = 0.8        # rad/s at full stick with the right grip held
    wrist_pitch_rate: float = 0.6
    wrist_roll_rate: float = 0.8
    roll_enabled: bool = False         # right grip + LEFT stick left/right = roll (the base stops meanwhile)
    head_gain: float = 1.0
    grip_on: float = 0.5
    gripper_mode: str = "hold"         # "hold": closed while the right trigger is held; "toggle": a trigger tap toggles
    trigger_off: float = 0.3           # hold mode: the trigger must fall below this to open (0.5 to close; no chatter)
    targets: dict = field(default_factory=lambda: {"wrist_yaw": 0.0, "head_pan": 0.0, "wrist_pitch": 0.0, "wrist_roll": 0.0})
    closed: bool = False
    head_follow: bool = True           # on from the start: the reference is the first tracked head pose (B toggles, X recentres)
    _head_ref: Optional[tuple] = None  # (headset yaw, head pan target) when follow was switched on
    _head_delta: float = 0.0           # unwrapped yaw offset from the reference (never flips at +-180 deg; clipped to the pan range)
    head_lock: bool = True             # the head pan undoes base turns (odometry), so the camera stays on the same room direction
    _pan_free: float = 0.0             # head pan wanted in the robot frame before the base compensation (unclipped)
    _base_comp: float = 0.0            # -(base yaw turned since the pan was last set outright), unwrapped
    _base_last: Optional[float] = None
    _last: dict = field(default_factory=lambda: {"left": frozenset(), "right": frozenset()})
    _y_down: Optional[float] = None    # time Y was pressed, None when released or consumed
    _y_last: float = -1e9              # time of the last Y release that counted (debounce)
    _x_last: float = -1e9              # time of the last X press that counted (debounce)
    debounce_s: float = 0.5            # a second X / Y tap within this time is a bounce / double tap and is ignored
    _trigger_was: bool = False
    _was_connected: bool = False

    def sync(self, state) -> None:
        """Servo targets = measured servo positions (at start and after the start pose), so nothing jumps."""
        self.targets = {"wrist_yaw": float(np.clip(state[4], *WRIST_YAW_RANGE)),
                        "head_pan": float(np.clip(state[2], *HEAD_PAN_RANGE)),
                        "wrist_pitch": float(np.clip(state[5], *WRIST_PITCH_RANGE)),
                        "wrist_roll": float(np.clip(state[6], *WRIST_ROLL_RANGE))}
        self.closed = bool(state[7] < 0.5 * FINGER_OPEN_RAD)
        if self.head_follow and self._head_ref is not None:
            self._head_ref = (self._head_ref[0], self.targets["head_pan"])
        self._anchor_pan()

    def _anchor_pan(self) -> None:
        """The head pan target was set outright: the base compensation starts again from here."""
        self._pan_free = self.targets["head_pan"]
        self._base_comp = 0.0

    def _track_base(self, base_yaw: Optional[float]) -> None:
        """Head lock: a base turn of d rad adds -d to the head pan (theta from odometry wraps at 2 pi, so differences are wrapped)."""
        if base_yaw is None:
            return
        if self._base_last is not None and self.head_lock:
            self._base_comp -= wrap(base_yaw - self._base_last)
        self._base_last = float(base_yaw)
        self.targets["head_pan"] = float(np.clip(self._pan_free + self._base_comp, *HEAD_PAN_RANGE))

    def centre_head(self, st: Optional[QuestState]) -> None:
        """Robot head to 0 and, with follow on, 'straight ahead' = where the headset looks now (used at record start)."""
        self.targets["head_pan"] = 0.0
        self._head_delta = 0.0
        self._anchor_pan()
        if self.head_follow:
            self._head_ref = ((head_yaw(st.head) if st is not None else None) or 0.0, 0.0)

    def _hold(self) -> np.ndarray:
        t = self.targets
        return np.array([0.0, 0.0, 0.0, 0.0, t["wrist_yaw"], t["head_pan"], 1.0 if self.closed else 0.0, t["wrist_pitch"]])

    def update(self, st: Optional[QuestState], now: float, dt: float = 1.0 / CONTROL_HZ, state=None, base_yaw=None) -> Mapped:
        self._track_base(base_yaw)
        if st is None or now - st.rx_time > self.timeout_s:
            if self._was_connected:
                self._was_connected = False
            self._last = {"left": frozenset(), "right": frozenset()}
            self._y_down = None
            self.clutch = None
            return Mapped(self._hold(), roll=self._roll(), connected=False, note="quest silent")
        self._was_connected = True
        left, right = st.left, st.right
        events = []
        # A controller that is asleep or out of view is None: its buttons do nothing and, for the left one, the
        # deadman counts as released; the other controller keeps working (its presses must not be dropped).
        if left is not None:
            edges_l = left.pressed - self._last["left"]
            self._last["left"] = left.pressed
        else:
            edges_l = frozenset()
            self._last["left"] = frozenset()
            self._y_down = None
        if right is not None:
            edges_r = right.pressed - self._last["right"]
            self._last["right"] = right.pressed
        else:
            edges_r = frozenset()
            self._last["right"] = frozenset()

        # X tap = start recording; Y tap = stop and save, Y held >= discard_hold_s = discard (the release after a hold does nothing)
        left_pressed = left.pressed if left is not None else frozenset()
        if "X" in edges_l and now - self._x_last > self.debounce_s:
            events.append("record_start")
            self._x_last = now
        if "Y" in edges_l and now - self._y_last > self.debounce_s:
            self._y_down = now
        if "Y" in left_pressed and self._y_down is not None and now - self._y_down >= self.discard_hold_s:
            events.append("discard")
            self._y_down = None
        if "Y" not in left_pressed and self._y_down is not None:
            events.append("record_stop")
            self._y_down = None
            self._y_last = now
        if "stick" in edges_l:
            events.append("head_centre")
            self.targets["head_pan"] = 0.0
            self._head_delta = 0.0
            self._anchor_pan()
            if self.head_follow:
                self._head_ref = (head_yaw(st.head) or 0.0, 0.0)
        if right is not None:
            if "A" in edges_r:
                events.append("start_pose")
            if "B" in edges_r:
                self.head_follow = not self.head_follow
                self._head_ref = (head_yaw(st.head) or 0.0, self.targets["head_pan"]) if self.head_follow else None
                self._head_delta = 0.0
                self._anchor_pan()
                events.append("head_follow_on" if self.head_follow else "head_follow_off")
            trigger = right.trigger > 0.5 or "trigger" in right.pressed
            if self.gripper_mode == "hold":
                want = trigger or (self.closed and right.trigger > self.trigger_off)
                if want != self.closed:
                    self.closed = want
                    events.append("gripper_closed" if self.closed else "gripper_open")
            elif trigger and not self._trigger_was:
                self.closed = not self.closed
                events.append("gripper_closed" if self.closed else "gripper_open")
            self._trigger_was = trigger

        # head pan follows the headset yaw relative to where you looked when follow was switched on (or the first frame)
        if self.head_follow:
            yaw = head_yaw(st.head)
            if yaw is not None and self._head_ref is None:
                self._head_ref = (yaw, self.targets["head_pan"])
                self._head_delta = 0.0
                self._anchor_pan()
            if yaw is not None:
                ref_yaw, ref_pan = self._head_ref
                # continuous unwrapping: turning past 180 deg keeps growing (and stays clipped) instead of flipping sign
                self._head_delta += wrap(wrap(yaw - ref_yaw) - self._head_delta)
                self._pan_free = ref_pan + self.head_gain * self._head_delta
                self.targets["head_pan"] = float(np.clip(self._pan_free + self._base_comp, *HEAD_PAN_RANGE))

        # analog value or pressed flag: some browser builds report grip/trigger presses with value 0
        # The right grip is its own deadman for the wrist: held, the right stick steers wrist yaw / pitch (and the left
        # stick the roll with --wrist-roll) whether or not the left grip is held; lift / arm (and the base while rolling) stop.
        # In clutch mode the right grip is the clutch instead (see _clutch): the hand's motion drives lift, arm, base and wrist.
        grip_r = right is not None and (right.grip > self.grip_on or "grip" in right.pressed)
        wrist = grip_r and self.arm_mode != "clutch"
        clutch_v = None
        if self.arm_mode == "clutch":
            clutch_v = self._clutch(st, right, grip_r, state, events)
        if wrist:
            rx, ry = right.stick
            self.targets["wrist_yaw"] = float(np.clip(self.targets["wrist_yaw"] - stick_curve(rx) * self.wrist_yaw_rate * dt, *WRIST_YAW_RANGE))
            self.targets["wrist_pitch"] = float(np.clip(self.targets["wrist_pitch"] + stick_curve(ry) * self.wrist_pitch_rate * dt, *WRIST_PITCH_RANGE))
            if self.roll_enabled and left is not None:
                self.targets["wrist_roll"] = float(np.clip(self.targets["wrist_roll"] + stick_curve(left.stick[0]) * self.wrist_roll_rate * dt, *WRIST_ROLL_RANGE))
        held = left is not None and (max(left.grip, left.trigger) > self.grip_on or {"grip", "trigger"} & left.pressed)
        if not held and clutch_v is not None:                                  # clutch without the left grip: no wheels
            a = self._hold()
            a[2:4] = clutch_v[1:3]
            return Mapped(np.clip(a, LOW, HIGH), self._roll(), tuple(events), deadman=True, note="clutch")
        if not held:
            return Mapped(self._hold(), self._roll(), tuple(events), deadman=False, note="deadman released" if left is not None else "left controller not tracked")
        lx, ly = left.stick
        forward = stick_curve(ly) * MAX_SPEED[0] * self.speed_scale
        yaw_rate = -stick_curve(lx) * MAX_SPEED[1] * self.speed_scale      # stick left = turn left = positive yaw
        lift = ext = 0.0
        if clutch_v is not None:                                               # the hand drives lift / arm and creeps the base
            # The stick wins (2026-11-22): a pushed left stick switches the hand's base creep off, and it stays off until the
            # hand is back inside the creep dead zone (or the clutch is re-squeezed). Before, the two were added: a hand
            # drifted 15 cm cancelled a full stick push and reversed the base when the stick was let go.
            if forward != 0.0 or yaw_rate != 0.0:
                self.clutch["creep_off"] = True
            elif clutch_v[0] == 0.0:
                self.clutch["creep_off"] = False
            if not self.clutch.get("creep_off"):
                forward = float(np.clip(forward + clutch_v[0], -MAX_SPEED[0] * self.speed_scale, MAX_SPEED[0] * self.speed_scale))
            lift, ext = clutch_v[1], clutch_v[2]
        elif wrist:
            if self.roll_enabled:                                              # the left stick is the roll: the base stops
                forward = yaw_rate = 0.0
        elif right is not None:
            rx, ry = right.stick
            lift = stick_curve(ry) * MAX_SPEED[2] * self.speed_scale
            ext = stick_curve(rx) * MAX_SPEED[3] * self.speed_scale
        a = self._hold()
        a[:4] = (forward, yaw_rate, lift, ext)
        return Mapped(np.clip(a, LOW, HIGH), self._roll(), tuple(events), deadman=True)

    def _clutch(self, st, right, grip_r, state, events):
        """Clutch mode: returns (base creep, lift velocity, extension velocity) while clutched, else None.

        On the grip edge the controller pose, the headset yaw (the frame you face: x right, y up, z back) and the measured
        lift / extension and the wrist targets are captured. You face the desk, i.e. along the arm: the hand's displacement
        since the clutch, in that frame, is the desired extension (forward) and lift (up) offset, followed with a P controller
        under the contract caps; the sideways displacement creeps the base along its wheels (the robot's forward is on your
        left when the arm points to its right; dead zone, then linear to the cap). The controller's rotation since the
        clutch, in the same frame, offsets the wrist yaw (turn about up), pitch (tilt about your right) and roll (about forward)."""
        active = grip_r and right.pose is not None and state is not None
        if active and self.clutch is None:
            yaw0 = head_yaw(st.head) or 0.0
            self.clutch = {"p0": right.pose[:3].copy(), "R0": quat_to_mat(right.pose[3:7]), "Ry": rot_y(-yaw0),
                           "lift0": float(state[0]), "ext0": float(state[1]),
                           "wyaw0": self.targets["wrist_yaw"], "wpitch0": self.targets["wrist_pitch"], "wroll0": self.targets["wrist_roll"]}
            events.append("clutch_on")
        elif not active and self.clutch is not None:
            self.clutch = None
            self._prev_arm = None
            events.append("clutch_off")
        if self.clutch is None:
            return None
        c = self.clutch
        d = c["Ry"] @ (right.pose[:3] - c["p0"])                               # facing frame: x right, y up, z back
        cap = np.array(MAX_SPEED) * self.speed_scale
        err_lift = c["lift0"] + d[1] - float(state[0])
        err_ext = c["ext0"] + (-d[2]) - float(state[1])                       # hand forward (-z) = reach out
        now = (float(state[0]), float(state[1]))
        prev = self._prev_arm if self._prev_arm is not None else now
        self._prev_arm = now
        lift_v = self._follow(err_lift, (now[0] - prev[0]) * CONTROL_HZ, cap[2], self.joint_accel[0])
        ext_v = self._follow(err_ext, (now[1] - prev[1]) * CONTROL_HZ, cap[3], self.joint_accel[1])
        fwd = creep(-d[0], self.base_dead, self.base_full, cap[0])             # hand left = robot forward (arm on the robot's right)
        r_rel = c["Ry"] @ quat_to_mat(right.pose[3:7]) @ c["R0"].T @ c["Ry"].T
        yaw = math.atan2(r_rel[0, 2], r_rel[2, 2])                             # about up: turning left = +
        pitch = math.atan2(-r_rel[1, 2], r_rel[2, 2])                          # about right: nose up = +
        roll = -math.atan2(r_rel[1, 0], r_rel[0, 0])                           # about forward; sign flipped 2026-12-01 (the wrist rolled opposite to the hand on the robot)
        self.targets["wrist_yaw"] = float(np.clip(c["wyaw0"] + yaw, *WRIST_YAW_RANGE))
        self.targets["wrist_pitch"] = float(np.clip(c["wpitch0"] + pitch, *WRIST_PITCH_RANGE))
        if self.roll_enabled:
            self.targets["wrist_roll"] = float(np.clip(c["wroll0"] + roll, *WRIST_ROLL_RANGE))
        return (fwd, lift_v, ext_v)

    def _follow(self, error, speed_now, cap, accel):
        """Velocity command toward a position ``error`` away for a joint that changes speed at most by ``accel``.

        The joint already moves at ``speed_now`` and needs speed_now^2 / (2 accel) to stop, so the error that counts is
        the one left after that stop; the command is the P term on it, limited to the speed the joint can still brake
        from in that distance and to the contract cap."""
        a = max(1e-6, self.brake_margin * accel)
        left = error - speed_now * abs(speed_now) / (2.0 * a)
        if abs(error) < self.pos_dead and abs(speed_now) < 0.02:
            return 0.0
        limit = min(cap, math.sqrt(2.0 * a * abs(left)))
        return float(np.clip(self.k_pos * left, -limit, limit))

    def _roll(self):
        return self.targets["wrist_roll"] if self.roll_enabled else None


# ---------------------------------------------------------------- robot / cameras (real and fake)
class FakeBody:
    """--sim: integrates the commands so the recorder and the mapping run without a robot."""

    def __init__(self):
        self.q = {"lift": 0.6, "ext": 0.05, "head_pan": 0.0, "wrist_yaw": 0.0, "wrist_pitch": 0.0, "wrist_roll": 0.0, "finger": FINGER_OPEN_RAD}
        self.vel = (0.0, 0.0)
        self.theta = 0.0
        self.runstop = False

    def base_yaw(self):
        return self.theta

    def state(self):
        q = self.q
        return np.array([q["lift"], q["ext"], q["head_pan"], HEAD_TILT_RAD, q["wrist_yaw"], q["wrist_pitch"], q["wrist_roll"],
                         q["finger"], q["finger"], self.vel[0], self.vel[1]], dtype=np.float32)

    def runstop_engaged(self):
        return self.runstop

    def apply(self, a, dt=1.0 / CONTROL_HZ, roll=None):
        q = self.q
        self.vel = (float(a[0]), float(a[1]))
        self.theta = (self.theta + float(a[1]) * dt) % (2.0 * math.pi)
        if roll is not None:
            q["wrist_roll"] += float(np.clip(roll - q["wrist_roll"], -1.0 * dt, 1.0 * dt))
        q["lift"] = float(np.clip(q["lift"] + a[2] * dt, 0.15, 1.1))
        q["ext"] = float(np.clip(q["ext"] + a[3] * dt, 0.0, 0.52))
        for key, target, rate in (("wrist_yaw", a[4], 1.5), ("head_pan", a[5], 2.0), ("wrist_pitch", a[7], 1.0)):
            q[key] += float(np.clip(target - q[key], -rate * dt, rate * dt))
        want = 0.0 if a[6] >= 0.5 else FINGER_OPEN_RAD
        q["finger"] += float(np.clip(want - q["finger"], -0.5 * dt, 0.5 * dt))

    def start_pose(self, lift, extension, finger_rad=START_FINGER_RAD):
        self.q.update({"lift": lift, "ext": extension, "head_pan": 0.0, "wrist_yaw": 0.0, "wrist_pitch": START_POSE["wrist_pitch"], "finger": finger_rad})
        self.vel = (0.0, 0.0)
        time.sleep(0.5)

    def stop_motion(self):
        self.vel = (0.0, 0.0)

    def close(self):
        pass


class RealBody:
    """stretch_body through the policy client's StretchBody (same state vector, gripper mapping and position hold)."""

    def __init__(self, gripper_closed_pct, gripper_open_pct, live):
        from stretch_policy_client import StretchBody

        self.body = StretchBody(gripper_closed_pct, gripper_open_pct)
        self.live = bool(live)

    def state(self):
        return self.body.state()[0]

    def base_yaw(self):
        """Wheel-odometry heading in rad (stretch_body keeps it in [0, 2 pi))."""
        try:
            return float(self.body.robot.base.status["theta"])
        except Exception:  # noqa: BLE001
            return None

    def runstop_engaged(self):
        try:
            return bool(self.body.robot.pimu.status.get("runstop_event"))
        except Exception:  # noqa: BLE001
            return False

    def apply(self, a, dt=None, roll=None):
        self.body.apply(a, self.live)
        if roll is not None and self.live:                # after apply (which re-asserts roll 0): the teleoperated roll wins
            self.body.robot.end_of_arm.move_to("wrist_roll", float(roll))
            self.body.robot.push_command()

    def start_pose(self, lift, extension, finger_rad=START_FINGER_RAD):
        if self.live:
            self.body.start_pose(lift=lift, extension=extension, finger_rad=finger_rad)

    def stop_motion(self):
        if self.live:
            self.body.stop_motion()

    def close(self):
        self.body.close()


class CameraThread:
    """Keeps the newest rectified frame of one camera (read() blocks per frame, so each camera gets a thread)."""

    def __init__(self, cam, name):
        self.cam, self.name = cam, name
        self._lock = threading.Lock()
        self._latest = None
        self._stop = False
        self.error = None
        threading.Thread(target=self._loop, daemon=True, name=f"cam-{name}").start()

    def _loop(self):
        while not self._stop:
            try:
                frame = self.cam.read()
            except Exception as exc:  # noqa: BLE001
                self.error = exc
                time.sleep(0.1)
                continue
            with self._lock:
                self._latest = (frame, time.monotonic())

    def latest(self):
        with self._lock:
            return self._latest

    def stop(self):
        self._stop = True
        try:
            self.cam.stop()
        except Exception:  # noqa: BLE001
            pass


class FakeCamera:
    def __init__(self, shape, fps=30):
        self.shape, self.fps, self.n = shape, fps, 0

    def read(self):
        time.sleep(1.0 / self.fps)
        h, w, _ = self.shape
        self.n += 1
        img = np.zeros(self.shape, dtype=np.uint8)
        img[..., 0] = (np.arange(w)[None, :] * 255 // max(w - 1, 1)).astype(np.uint8)
        img[..., 1] = (np.arange(h)[:, None] * 255 // max(h - 1, 1)).astype(np.uint8)
        img[..., 2] = self.n % 256
        return img

    def stop(self):
        pass


def open_cameras(args):
    if args.sim:
        head, wrist = FakeCamera((1280, 720, 3)), FakeCamera((480, 640, 3))
    else:
        from stretch_policy_client import RectifiedCamera

        calibration = json.load(open(args.calibration))
        head = RectifiedCamera(calibration, "head_d435i", "color_1280x720", 90)
        wrist = RectifiedCamera(calibration, "wrist_d405", "color_640x480", 0)
    return CameraThread(head, "head_cam"), CameraThread(wrist, "wrist_cam")


# ---------------------------------------------------------------- recorder
def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:60] or "task"


class JpegWriter:
    def __init__(self, quality=95):
        import cv2

        self.cv2, self.quality = cv2, int(quality)
        self.q: "queue.Queue" = queue.Queue()
        self.failed = None
        threading.Thread(target=self._loop, daemon=True, name="jpeg").start()

    def _loop(self):
        while True:
            path, rgb = self.q.get()
            try:
                ok = self.cv2.imwrite(path, rgb[..., ::-1], [self.cv2.IMWRITE_JPEG_QUALITY, self.quality])
                if not ok:
                    raise OSError(f"imwrite failed: {path}")
            except Exception as exc:  # noqa: BLE001
                self.failed = exc
            finally:
                self.q.task_done()

    def put(self, path, rgb):
        self.q.put((path, np.ascontiguousarray(rgb)))

    def drain(self):
        self.q.join()


class ViewPublisher:
    """Newest head / wrist frames as small JPEGs in a tmpfs directory (atomic replace), ~10 Hz, for quest_server.py's
    /head.jpg, /wrist.jpg and its WebSocket push to the XR page (drawn in the headset; /view shows them in any browser)."""

    def __init__(self, view_dir, head, wrist, scale=0.5, quality=70, hz=30.0, boxes_fn=None):
        import cv2

        self.cv2, self.dir, self.head, self.wrist = cv2, Path(view_dir), head, wrist
        self.scale, self.quality, self.period = float(scale), int(quality), 1.0 / hz
        self.boxes_fn = boxes_fn            # () -> {"head": [[x0, y0, x1, y1], ...], "wrist": [...]} in rectified pixels (guard view)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._stop = False
        self.seen = {"head.jpg": None, "wrist.jpg": None}
        threading.Thread(target=self._loop, daemon=True, name="view").start()

    def _loop(self):
        while not self._stop:
            t0 = time.monotonic()
            for name, cam in (("head.jpg", self.head), ("wrist.jpg", self.wrist)):
                latest = cam.latest()
                if latest is None or latest[1] == self.seen[name]:
                    continue
                self.seen[name] = latest[1]
                rgb = latest[0]
                if self.scale != 1.0:
                    rgb = self.cv2.resize(rgb, None, fx=self.scale, fy=self.scale, interpolation=self.cv2.INTER_AREA)
                boxes = self.boxes_fn().get(name.split(".")[0], []) if self.boxes_fn else []
                if boxes:                                   # the guard's people, on the headset view only (recorded frames stay clean)
                    rgb = np.ascontiguousarray(rgb)
                    for x0, y0, x1, y1 in boxes:
                        self.cv2.rectangle(rgb, (int(x0 * self.scale), int(y0 * self.scale)), (int(x1 * self.scale), int(y1 * self.scale)), (0, 255, 0), 2)
                ok, buf = self.cv2.imencode(".jpg", rgb[..., ::-1], [self.cv2.IMWRITE_JPEG_QUALITY, self.quality])
                if not ok:
                    continue
                tmp = self.dir / (name + ".tmp")
                try:
                    tmp.write_bytes(buf.tobytes())
                    os.replace(tmp, self.dir / name)
                except OSError:
                    pass
            time.sleep(max(0.0, self.period - (time.monotonic() - t0)))

    def stop(self):
        self._stop = True


class EpisodeRecorder:
    """One episode at a time: start() -> tick(obs, action)* -> stop(save, final obs)."""

    def __init__(self, out_root: Path, task: str, meta: dict, writer: JpegWriter):
        self.root = Path(out_root).expanduser() / slug(task)
        self.task, self.meta, self.writer = task, meta, writer
        self.dir: Optional[Path] = None
        self.reset()

    def reset(self):
        self.state, self.actions, self.time_s, self.quest, self.rolls, self.guard = [], [], [], [], [], []
        self.t0 = None

    @property
    def active(self):
        return self.dir is not None

    def start(self, now_wall: float) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        n = len([p for p in self.root.iterdir() if p.is_dir() and "_ep" in p.name]) + 1
        self.dir = self.root / f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(now_wall))}_ep{n:03d}"
        self.dir.mkdir()
        for cam in ("head_cam", "wrist_cam"):
            (self.dir / cam).mkdir()
        self.reset()
        (self.dir / "recording.json").write_text(json.dumps({"task": self.task, "started_wall": now_wall, "format": EPISODE_FORMAT}) + "\n")
        return self.dir

    def _obs(self, state, frames, t, quest_raw):
        j = len(self.state)
        if self.t0 is None:
            self.t0 = t
        self.state.append(np.asarray(state, dtype=np.float32).copy())
        self.time_s.append(t - self.t0)
        self.quest.append(quest_raw)
        for name, frame in frames.items():
            self.writer.put(str(self.dir / name / f"{j:06d}.jpg"), frame)

    def tick(self, state, frames, t, action, quest_raw, roll=None, guard=None):
        self._obs(state, frames, t, quest_raw)
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        self.rolls.append(np.nan if roll is None else float(roll))
        if guard is not None:                             # teleop_guard.guard_row: wanted vs guarded command, mode, gaps
            self.guard.append(guard)

    def stop(self, save: bool, state=None, frames=None, t=None, quest_raw=None, extra=None) -> Optional[Path]:
        d = self.dir
        if d is None:
            return None
        if save and state is not None:
            self._obs(state, frames, t, quest_raw)
        self.writer.drain()
        self.dir = None
        if not save or len(self.actions) == 0:
            import shutil

            shutil.rmtree(d, ignore_errors=True)
            return None
        if self.writer.failed is not None:
            raise RuntimeError(f"a JPEG failed to write: {self.writer.failed}")
        state_arr = np.stack(self.state)
        actions_arr = np.stack(self.actions)
        if state_arr.shape != (len(actions_arr) + 1, len(STATE_NAMES)) or actions_arr.shape[1] != len(ACTION_NAMES):
            raise RuntimeError(f"episode shapes off: state {state_arr.shape}, actions {actions_arr.shape}")
        np.save(d / "state.npy", state_arr)
        np.save(d / "actions.npy", actions_arr)
        np.save(d / "time_s.npy", np.asarray(self.time_s, dtype=np.float64))
        np.savez_compressed(d / "quest.npz", **pack_quest(self.quest))
        rolls = np.asarray(self.rolls, dtype=np.float32)
        if np.isfinite(rolls).any():                      # --wrist-roll: the roll servo targets, outside the 8-command contract
            np.save(d / "wrist_roll_target.npy", rolls)
        guard_info = {}
        if self.guard:
            from teleop_guard import episode_guard_summary, pack_guard

            if len(self.guard) != len(actions_arr):
                raise RuntimeError(f"guard rows {len(self.guard)} != actions {len(actions_arr)}")
            np.savez_compressed(d / "guard.npz", **pack_guard(self.guard))
            guard_info = {"guard_episode": episode_guard_summary(self.guard)}
        info = {
            "format": EPISODE_FORMAT,
            "contract": CONTRACT,
            "control_hz": CONTROL_HZ,
            "task": self.task,
            "steps": int(len(actions_arr)),
            "observations": int(len(state_arr)),
            "duration_s": float(self.time_s[-1]),
            "started_wall": time.time() - (time.monotonic() - (self.t0 or time.monotonic())),
            "saved_wall": time.time(),
            "state_names": list(STATE_NAMES),
            "action_names": list(ACTION_NAMES),
            "cameras": {"head_cam": {"shape_hwc": [1280, 720, 3], "frames": int(len(state_arr))},
                        "wrist_cam": {"shape_hwc": [480, 640, 3], "frames": int(len(state_arr))}},
            "alignment": "T+1 observations, T actions; obs[j] precedes action[j]; obs[T] is the final observation",
            "fixed_targets_rad": {"head_tilt": HEAD_TILT_RAD, "wrist_roll": WRIST_ROLL_RAD},
            "wrist_roll": "teleoperated (wrist_roll_target.npy; NOT in the contract, the policy cannot command it)"
                          if np.isfinite(rolls).any() else "fixed at 0 (contract)",
            "finger_targets_rad": {"open": FINGER_OPEN_RAD, "closed": 0.0},
            **self.meta,
            **guard_info,
            **(extra or {}),
        }
        (d / "episode.json").write_text(json.dumps(info, indent=2) + "\n")
        (d / "recording.json").unlink(missing_ok=True)
        return d


def quest_row(st: Optional[QuestState]) -> np.ndarray:
    """One flat float row per tick: seq, rx_time, head[7], left[pose 7, stick 2, trigger, grip, buttons 6], right[same]; NaN = absent."""
    row = np.full(2 + 7 + 2 * 17, np.nan)
    if st is None:
        return row
    row[0], row[1] = st.seq, st.rx_time
    if st.head is not None:
        row[2:9] = st.head
    for k, hand in enumerate((st.left, st.right)):
        if hand is None:
            continue
        o = 9 + 17 * k
        if hand.pose is not None:
            row[o:o + 7] = hand.pose
        row[o + 7:o + 9] = hand.stick
        row[o + 9], row[o + 10] = hand.trigger, hand.grip
        names = ("trigger", "grip", "touchpad", "stick", "X", "Y") if k == 0 else ("trigger", "grip", "touchpad", "stick", "A", "B")
        row[o + 11:o + 17] = [1.0 if n in hand.pressed else 0.0 for n in names]
    return row


def pack_quest(rows) -> dict:
    return {"rows": np.stack(rows) if rows else np.zeros((0, 43)),
            "columns": np.array(["seq", "rx_time", *[f"head_{c}" for c in "xyz"] + [f"head_q{c}" for c in "xyzw"],
                                 *[f"{side}_{c}" for side in ("left", "right") for c in
                                   [*(f"p{c}" for c in "xyz"), *(f"q{c}" for c in "xyzw"), "stick_x", "stick_y", "trigger", "grip",
                                    "b_trigger", "b_grip", "b_touchpad", "b_stick", "b_XA", "b_YB"]]])}


# ---------------------------------------------------------------- teleop
class PageStatus:
    """Status datagrams to quest_server.py (--status-port), which relays them to the page for the haptics."""

    def __init__(self, dest):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.dest = dest
        self.fsm, self.t = None, 0.0
        self.episode = "-"

    def send(self, msg: dict):
        try:
            self.sock.sendto(json.dumps(msg).encode(), self.dest)
        except OSError:
            pass

    def state(self, fsm: str, now: float, force=False):
        if force or fsm != self.fsm or now - self.t > 1.0:
            self.fsm, self.t = fsm, now
            self.send({"type": "status", "fsm": fsm, "episode": self.episode})

    def transient(self, text: str):
        """A one-off state the page announces (then the regular state resumes on the next tick)."""
        self.send({"type": "status", "fsm": text, "episode": self.episode})
        self.fsm = text

    def record(self, state: str, text: str):
        self.send({"type": "record", "state": state, "text": text})

    def guard(self, mode: str, text: str, applied: bool, now: float):
        """The safety guard's decision for the banner: sent when the mode changes and once a second while it is not
        'pass' (a page that reconnects catches up); 'pass' is sent once to clear it. applied=False = monitor only."""
        last_mode, last_t = getattr(self, "_guard", (None, -1e9))
        if mode == last_mode and (mode == "pass" or now - last_t < 1.0):
            return
        self._guard = (mode, now)
        self.send({"type": "guard", "mode": mode, "text": text, "applied": applied})


def raw_hands(st: Optional[QuestState]):
    """Compact per-tick view of what the Quest sent (for the jsonl log): stick, trigger, grip, pressed names per hand."""
    if st is None:
        return None
    out = {}
    for side, hand in (("L", st.left), ("R", st.right)):
        out[side] = None if hand is None else [round(hand.stick[0], 2), round(hand.stick[1], 2), round(hand.trigger, 2), round(hand.grip, 2), sorted(hand.pressed)]
    return out


def at_start_pose(state, lift, extension) -> Optional[str]:
    # head pan is not checked: it follows the headset, and record start centres it on the operator's gaze
    want = {"lift": lift, "extension": extension, "wrist_yaw": 0.0, "wrist_pitch": START_POSE["wrist_pitch"]}
    got = {"lift": state[0], "extension": state[1], "wrist_yaw": state[4], "wrist_pitch": state[5]}
    for key, value in want.items():
        if abs(got[key] - value) > START_TOLERANCE[key]:
            return f"{key} {got[key]:.3f} (start pose {value:.3f} +- {START_TOLERANCE[key]})"
    if state[7] < 0.5 * FINGER_OPEN_RAD:
        return "gripper closed (the start pose has it open)"
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, help="the instruction recorded with every episode of this session")
    p.add_argument("--calibration", default=str(HERE / "realsense_calibration.json"),
                   help="realsense_calibration.json (camera intrinsics, next to this script)")
    p.add_argument("--out", default="~/stretch_teleop_data", help="episode root (one folder per task slug)")
    p.add_argument("--live", action="store_true", help="move the robot (default: dry run, the robot is read but never commanded)")
    p.add_argument("--sim", action="store_true", help="no robot, no cameras: fake body + fake frames (workstation tests with fake_quest.py)")
    p.add_argument("--quest-port", type=int, default=BASE_PORT)
    p.add_argument("--status-to", default=f"127.0.0.1:{STATUS_PORT}", help="quest_server.py --status-port (page haptics)")
    p.add_argument("--quest-timeout", type=float, default=0.3, help="s without a Quest frame before every velocity is zeroed")
    p.add_argument("--speed-scale", type=float, default=1.0, help="fraction of the contract speed caps at full stick")
    p.add_argument("--start-lift", type=float, default=START_POSE["lift"], help="start pose lift (training 0.50-0.95, median 0.72)")
    p.add_argument("--start-finger", type=float, default=START_FINGER_RAD,
                   help=f"start pose finger opening in rad, {0.5 * FINGER_OPEN_RAD:.2f}..{FINGER_OPEN_RAD} (= --gripper-open-pct, fully open); "
                        f"default {START_FINGER_RAD} as in every earlier episode. Releasing the trigger always opens fully")
    p.add_argument("--start-extension", type=float, default=START_POSE["extension"], help="start pose arm extension (training 0.09-0.15)")
    p.add_argument("--record-anywhere", action="store_true", help="let an episode start away from the start pose")
    p.add_argument("--gripper-closed-pct", type=float, default=0.0, help="stretch_gripper pos_pct with fingertips touching")
    p.add_argument("--gripper-open-pct", type=float, default=190.0, help="stretch_gripper pos_pct fully open (measured 190.9 on this robot)")
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--min-steps", type=int, default=10, help="an episode stopped before this many ticks is discarded, not saved")
    p.add_argument("--view-dir", default="/dev/shm/stretch_teleop", help="where the live camera JPEGs for the page go ('' = off)")
    p.add_argument("--arm", choices=("sticks", "clutch"), default="sticks",
                   help="right grip: 'sticks' = wrist rates on the right stick; 'clutch' = the gripper follows your hand (see the docstring)")
    p.add_argument("--gripper", choices=("hold", "toggle"), default="hold",
                   help="right trigger: 'hold' = closed while held, released = open; 'toggle' = a tap toggles closed/open")
    p.add_argument("--no-head-lock", dest="head_lock", action="store_false",
                   help="the head pan no longer undoes base turns (by default the head camera keeps facing the same room direction)")
    p.add_argument("--wrist-roll", action="store_true",
                   help="right grip + LEFT stick left/right rolls the wrist. OUTSIDE the policy contract (roll is fixed at 0 in every "
                        "simulator demo and has no action column): episodes record the roll target separately, the policy cannot reproduce it")
    p.add_argument("--guard", choices=("off", "monitor", "on"), default="off",
                   help="depth safety guard (teleop_guard.py): 'on' overrides the operator near people (stop, retreat, back away), "
                        "'monitor' only logs what it would do; the guard's process owns the cameras either way")
    p.add_argument("--guard-persons", default="yolov8n-seg.pt", metavar="WEIGHTS",
                   help="YOLO segmentation weights for the person mask (next to this script; the robot has ultralytics 8.2); 'off' = depth only")
    p.add_argument("--guard-person-conf", type=float, default=0.6, help="YOLO confidence a person needs")
    p.add_argument("--guard-base-obstacles", action="store_true",
                   help="also stop the base for anything solid in the depth corridor ahead (walls, furniture); default: people only")
    p.add_argument("--guard-base-stop", type=float, default=0.35, help="m from the front bumper where forward speed is 0 (--guard-base-obstacles)")
    p.add_argument("--guard-base-slow", type=float, default=0.90, help="m from the front bumper beyond which the base is not slowed (--guard-base-obstacles)")
    p.add_argument("--guard-person-stop", type=float, default=0.12, help="m from the gripper / arm: no motion toward a person inside, retreat")
    p.add_argument("--guard-person-slow", type=float, default=0.35, help="m from the gripper / arm beyond which the arm is not slowed")
    p.add_argument("--guard-no-retreat", action="store_true", help="only stop near a person, never retract / lift / back away")
    p.add_argument("--guard-lock-base", action="store_true", help="the guard never moves the wheels itself (still stops them)")
    p.add_argument("--guard-record", default=None, metavar="MP4", help="save the guard's view (cameras, person mask, decision) to this video")
    p.add_argument("--guard-view-port", type=int, default=None, help="serve the guard's view live to a browser on this port")
    p.add_argument("--sim-person", default="", metavar="T0:T1:WHERE,...",
                   help="--sim --guard: scripted people, WHERE = hand (at the gripper) or front (ahead of the base), seconds since start")
    p.add_argument("--log-dir", default="~/stretch_teleop/logs", help="per-tick jsonl log of every session")
    p.add_argument("--duration", type=float, default=None, help="exit after this many seconds (tests)")
    args = p.parse_args(argv)
    if args.live and args.sim:
        raise SystemExit("--live and --sim exclude each other")
    if not 0.5 * FINGER_OPEN_RAD <= args.start_finger <= FINGER_OPEN_RAD:   # below half open counts as "closed" at record start
        raise SystemExit(f"--start-finger {args.start_finger}: must be {0.5 * FINGER_OPEN_RAD:.2f}..{FINGER_OPEN_RAD} rad")

    host, port = args.status_to.rsplit(":", 1)
    page = PageStatus((host, int(port)))
    link = QuestLink(args.quest_port)
    guard, eyes = None, None
    if args.guard != "off":
        # Cameras + YOLO + depth guard in their own process (stretch_body's threads starve YOLO in this one). It
        # must come up before stretch_body: the first YOLO call takes seconds and the cameras are its business now.
        from teleop_guard import FakePerception, TeleopGuard, guard_config, guard_row, open_guarded_cameras, parse_schedule

        config = guard_config(args)
        if args.sim:
            eyes = FakePerception(config, parse_schedule(args.sim_person))
            head, wrist = open_cameras(args)
        else:
            print("[guard] starting the perception process (cameras, YOLO) ...", flush=True)
            eyes, head, wrist = open_guarded_cameras(args, config)
        guard = TeleopGuard(eyes, args.guard)
        print(f"[guard] {args.guard.upper()}: base stop/slow {args.guard_base_stop}/{args.guard_base_slow} m, person stop/slow "
              f"{args.guard_person_stop}/{args.guard_person_slow} m, retreat {'off' if args.guard_no_retreat else 'on'}, "
              f"base {'locked' if args.guard_lock_base else 'may back away'}, persons {args.guard_persons}"
              + ("" if args.guard == "on" else " (monitor: logging only, the operator's commands are not changed)"), flush=True)
    else:
        head, wrist = open_cameras(args)
    body = FakeBody() if args.sim else RealBody(args.gripper_closed_pct, args.gripper_open_pct, args.live)
    writer = JpegWriter(args.jpeg_quality)
    calib_sha = None if args.sim else hashlib.sha256(Path(args.calibration).read_bytes()).hexdigest()
    meta = {
        "robot": "sim" if args.sim else os.uname().nodename,
        "live": bool(args.live),
        "calibration_sha256": calib_sha,
        "start_pose": {**START_POSE, "lift": args.start_lift, "extension": args.start_extension, "head_tilt": HEAD_TILT_RAD, "wrist_roll": WRIST_ROLL_RAD, "finger_rad": args.start_finger},
        "gripper_pct": {"closed": args.gripper_closed_pct, "open": args.gripper_open_pct},
        "speed_scale": args.speed_scale,
        "max_speed": list(MAX_SPEED),
        "mapping": ("left stick base, right stick lift/extension, right trigger gripper " + ("hold" if args.gripper == "hold" else "toggle") + ", head pan follows headset yaw (B toggles), "
                    + ("right grip = clutch (face the desk): hand forward/up/left = extension/lift/base forward, controller rotation = wrist yaw/pitch"
                       if args.arm == "clutch" else "right grip + stick = wrist yaw/pitch rates")),
        "arm_mode": args.arm,
        "gripper_mode": args.gripper,
        "head_lock": args.head_lock,
        # the state's finger reading is already the simulator's held value when the gripper effort detected an object
        "held_finger_detector": None if args.sim else getattr(body.body, "HELD_FINGER_RAD", None),
        "quest_columns": "see quest.npz['columns']",
        "guard": guard.meta(args.guard_persons, args.guard_person_conf) if guard else {"mode": "off"},
    }
    recorder = EpisodeRecorder(args.out, args.task, meta, writer)
    mapper = Mapper(speed_scale=args.speed_scale, timeout_s=args.quest_timeout, roll_enabled=args.wrist_roll, arm_mode=args.arm,
                    gripper_mode=args.gripper, head_lock=args.head_lock)
    log_dir = Path(args.log_dir).expanduser()
    log_dir.mkdir(parents=True, exist_ok=True)
    log = open(log_dir / f"teleop_{time.strftime('%Y%m%d_%H%M%S')}.jsonl", "w")
    print(f"[teleop] task: {args.task!r}", flush=True)
    print(f"[teleop] {'LIVE: the robot moves' if args.live else 'SIM' if args.sim else 'DRY RUN: nothing moves (--live to move)'}; "
          f"episodes -> {recorder.root}", flush=True)

    # wait for the first frames so the first observation is real
    t_wait = time.monotonic()
    while head.latest() is None or wrist.latest() is None:
        if time.monotonic() - t_wait > 10:
            raise SystemExit(f"no camera frames after 10 s (head {head.error}, wrist {wrist.error})")
        time.sleep(0.05)
    mapper.sync(body.state())
    view = ViewPublisher(args.view_dir, head, wrist, boxes_fn=(lambda: eyes.boxes) if eyes is not None else None) if args.view_dir else None

    import signal

    def _term(signum, frame):            # kill / launcher exit = the same clean stop as Ctrl-C (episode saved, robot halted)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGHUP, _term)
    period = 1.0 / CONTROL_HZ
    t_start = time.monotonic()
    next_tick = t_start
    connected = None
    hands_seen = None
    try:
        while True:
            now = time.monotonic()
            if args.duration is not None and now - t_start > args.duration:
                break
            st = link.latest()
            state = body.state()
            frames = {"head_cam": head.latest()[0], "wrist_cam": wrist.latest()[0]}
            m = mapper.update(st, now, state=state, base_yaw=body.base_yaw())
            if m.connected != connected:
                print(f"[teleop] quest {'frames arriving' if m.connected else 'silent: velocities zeroed'}", flush=True)
                connected = m.connected
            hands = (st is not None and m.connected and st.left is not None, st is not None and m.connected and st.right is not None)
            if hands != hands_seen:
                print(f"[teleop] controllers tracked: left {'yes' if hands[0] else 'NO'}, right {'yes' if hands[1] else 'NO'}", flush=True)
                hands_seen = hands
            runstop = body.runstop_engaged()
            wanted = m.action.copy()
            if runstop or not m.connected:
                wanted[:4] = 0.0
            action, ginfo, guard_row_ = wanted, None, None
            if guard is not None:
                # The guard answers last: a stop or a retreat also happens with the deadman released or the Quest silent
                # (a person leaning on the arm still gets it moved away); the runstop makes stretch_body ignore it anyway.
                fsm_line = "recording" if recorder.active else "driving" if m.deadman else "idle"
                t_guard = time.monotonic()
                action, ginfo, gevents = guard.limit(wanted, now, state, lines=[(f"t {now - t_start:6.1f} s  {fsm_line}", (255, 255, 255)),
                                                                                (guard.last_info.get("text", ""), (255, 200, 0))])
                for ev in gevents:
                    if ev == "guard_on":
                        print(f"[guard] {ginfo['text']}{'' if ginfo['override'] else ' (monitor: not applied)'}"
                              f"  wanted {np.round(wanted[:4], 3).tolist()} -> {np.round(action[:4], 3).tolist()}", flush=True)
                    elif ev == "guard_off":
                        print("[guard] clear: the operator's commands pass again", flush=True)
                page.guard(ginfo["mode"], ginfo["text"], ginfo["override"], now)
                ginfo["limit_ms"] = round((time.monotonic() - t_guard) * 1000, 1)
                guard_row_ = guard_row(ginfo, wanted)

            for ev in m.events:
                if ev == "start_pose":
                    blocked = guard.blocks_start_pose(now) if guard is not None else None
                    if recorder.active:
                        page.transient("refused")
                        print("[teleop] A ignored: recording (stop with Y first)", flush=True)
                    elif blocked and args.guard == "on":
                        page.transient("refused")
                        print(f"[teleop] A refused by the guard: {blocked} (the start pose is a blind position move)", flush=True)
                    else:
                        print("[teleop] start pose ...", flush=True)
                        page.transient("start pose")
                        body.stop_motion()
                        body.start_pose(args.start_lift, args.start_extension, args.start_finger)
                        mapper.sync(body.state())
                        mapper.centre_head(link.latest() or st)   # head straight along the base forward = where you look now
                        print("[teleop] start pose reached (head straight ahead, follows your head from here)", flush=True)
                        next_tick = time.monotonic()
                elif ev == "record_start":
                    if recorder.active:
                        page.record("refused", "already recording (Y stops)")
                        print("[rec] X ignored: already recording (Y stops)", flush=True)
                    else:
                        why = None if args.record_anywhere else at_start_pose(state, args.start_lift, args.start_extension)
                        if not args.live and not args.sim:
                            why = "dry run (no --live): nothing to record"
                        if why:
                            page.record("refused", f"refused: {why}")
                            print(f"[rec] refused: {why}", flush=True)
                        else:
                            mapper.centre_head(st)                 # the robot's head is straight ahead where you look now
                            action[5] = mapper.targets["head_pan"]
                            d = recorder.start(time.time())
                            page.episode = d.name
                            page.record("recording", f"recording {d.name}")
                            print(f"[rec] recording {d} (head centred on your gaze)", flush=True)
                elif ev == "record_stop":
                    if recorder.active:
                        if len(recorder.actions) < args.min_steps:
                            recorder.stop(False)
                            page.episode = "-"
                            page.record("discarded", f"discarded: shorter than {args.min_steps} steps")
                            print(f"[rec] discarded: {len(recorder.actions)} steps < --min-steps {args.min_steps}", flush=True)
                        else:
                            d = recorder.stop(True, state, frames, now, quest_row(st))
                            page.episode = "-"
                            page.record("saved", f"saved {d.name} ({len(recorder.actions)} steps)")
                            print(f"[rec] saved {d} ({len(recorder.actions)} steps, {recorder.time_s[-1]:.1f} s)", flush=True)
                elif ev == "discard":
                    if recorder.active:
                        recorder.stop(False)
                        page.episode = "-"
                        page.record("discarded", "discarded")
                        print("[rec] discarded", flush=True)
                elif ev in ("gripper_closed", "gripper_open", "head_follow_on", "head_follow_off", "clutch_on", "clutch_off"):
                    page.transient(ev.replace("_", " "))
                    print(f"[teleop] {ev.replace('_', ' ')}", flush=True)
                elif ev == "head_centre":
                    print("[teleop] head pan centred", flush=True)

            body.apply(action, roll=m.roll)
            if recorder.active:
                recorder.tick(state, frames, now, action, quest_row(st), roll=m.roll, guard=guard_row_)
            fsm = "runstop" if runstop else "quest silent" if not m.connected else \
                ("recording" if recorder.active else "driving") if m.deadman else "deadman released"
            page.state(fsm, now)
            row = {"t": round(now - t_start, 3), "fsm": fsm, "hands": list(hands), "raw": raw_hands(st), "state": np.round(state, 4).tolist(),
                   "action": np.round(action, 4).tolist(), "events": list(m.events), "rec": recorder.active}
            if ginfo is not None:
                row["guard"] = {"mode": ginfo["mode"], "override": ginfo["override"], "reasons": ginfo.get("reasons", []),
                                "person_d": ginfo.get("person_d"), "base_d": ginfo.get("base_d"), "age_s": ginfo.get("age_s"),
                                "wanted": np.round(wanted[:4], 4).tolist(), "monitor_ms": eyes.monitor_ms, "limit_ms": ginfo["limit_ms"]}
            log.write(json.dumps(row) + "\n")

            next_tick += period
            lag = time.monotonic() - next_tick
            if lag > 0:
                if lag > 0.5:
                    print(f"[teleop] loop {lag:.2f} s behind, resynchronising", flush=True)
                next_tick = time.monotonic()
            else:
                time.sleep(-lag)
    except KeyboardInterrupt:
        pass
    finally:
        if recorder.active:
            d = recorder.stop(True, body.state(), {"head_cam": head.latest()[0], "wrist_cam": wrist.latest()[0]}, time.monotonic(), quest_row(link.latest()),
                              extra={"note": "saved at exit while recording"})
            print(f"[rec] saved {d} at exit", flush=True)
        body.stop_motion()
        page.state("stopped", time.monotonic(), force=True)
        if view is not None:
            view.stop()
        head.stop()
        wrist.stop()
        body.close()
        if guard is not None:
            print(f"[guard] session: {json.dumps(guard.summary())}", flush=True)
            eyes.close()
        link.close()
        log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
