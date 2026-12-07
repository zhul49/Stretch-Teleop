"""Receiving side of quest_server.py: the newest Quest controller frame from a UDP port, parsed into numpy.

Frame layout (one JSON object per XR frame, written by index.html):

    head, left.pose, right.pose   [x, y, z, qx, qy, qz, qw] in the WebXR 'local' space (x right, y up, z back, metres)
    left / right.axes             thumbstick [x, y] (x right +, y down +)  ->  Hand.stick = (x, up +)
    left / right.trigger, .grip   analog 0..1
    left / right.buttons          xr-standard pressed flags: 0 trigger, 1 grip, 3 stick click, 4 X / A, 5 Y / B

A missing controller (asleep, out of view) is ``None``.  Standard library + numpy only (also runs on the Orin, Python 3.8).
"""

from __future__ import annotations

import json
import socket
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

BASE_PORT, ARM_PORT, STATUS_PORT = 5920, 5921, 5919     # status: controller state back to quest_server.py
BUTTONS = {"left": ("trigger", "grip", "touchpad", "stick", "X", "Y"), "right": ("trigger", "grip", "touchpad", "stick", "A", "B")}


@dataclass
class Hand:
    pose: Optional[np.ndarray]     # [x, y, z, qx, qy, qz, qw] or None when not tracked
    stick: tuple                   # (x right +, y up +)
    trigger: float
    grip: float
    pressed: frozenset             # names from BUTTONS

    @classmethod
    def parse(cls, side: str, d: Optional[dict]) -> Optional["Hand"]:
        if d is None:
            return None
        names = BUTTONS[side]
        pressed = frozenset(names[i] for i, b in enumerate(d.get("buttons", ())[:len(names)]) if b)
        ax = d.get("axes") or (0.0, 0.0)
        pose = d.get("pose")
        return cls(pose=None if pose is None else np.asarray(pose, dtype=np.float64), stick=(float(ax[0]), -float(ax[1])),
                   trigger=float(d.get("trigger", 0.0)), grip=float(d.get("grip", 0.0)), pressed=pressed)


@dataclass
class QuestState:
    seq: int
    rx_time: float                 # time.monotonic() at reception
    head: Optional[np.ndarray]
    left: Optional[Hand]
    right: Optional[Hand]

    @classmethod
    def parse(cls, data: bytes, rx_time: float) -> "QuestState":
        m = json.loads(data)
        head = m.get("head")
        return cls(seq=int(m.get("seq", 0)), rx_time=rx_time, head=None if head is None else np.asarray(head, dtype=np.float64),
                   left=Hand.parse("left", m.get("left")), right=Hand.parse("right", m.get("right")))


class QuestLink:
    """Non-blocking: ``latest()`` drains the socket and returns the newest controller frame (or None before the first one).

    The same port may also carry quest_deploy.py's robot reports (``{"type": "status", "fsm": ...}``): they never count as
    a controller frame; the newest is in ``robot`` as (state, time.monotonic() at reception)."""

    def __init__(self, port: int, host: str = "0.0.0.0"):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.state: Optional[QuestState] = None
        self.robot: Optional[tuple] = None

    def latest(self) -> Optional[QuestState]:
        while True:
            try:
                data = self.sock.recv(65536)
            except (BlockingIOError, InterruptedError):
                return self.state
            now = time.monotonic()
            try:
                if b'"status"' in data[:40]:
                    self.robot = (str(json.loads(data)["fsm"]), now)
                else:
                    self.state = QuestState.parse(data, now)
            except (ValueError, KeyError, TypeError):
                pass

    def close(self) -> None:
        self.sock.close()


def quat_to_mat(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
