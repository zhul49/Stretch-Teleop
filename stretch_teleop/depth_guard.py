"""Depth-camera safety guard for the real Stretch 3, outside the policy.

The guard sits between any velocity policy (pi0.5 here) and the robot. It
reads the head D435i and wrist D405 depth images and limits the three motions
that can run into someone:

    forward speed       anything solid in a corridor in front of the base
    arm extension       any part of a person on the gripper's side of travel
    lift                any part of a person above or below the gripper

Each limit is a one-dimensional control barrier function on the gap ``d``::

    v_allowed = k * (d - d_stop)        k = v_max / (d_slow - d_stop)

so the command passes untouched beyond ``d_slow``, is slowed in between, and
is zero at ``d_stop``. Motion away (reversing, retracting) always passes, and
yaw, wrist, head and gripper are never touched.

The base uses geometry only: any point in the corridor counts, person, wall or
chair. The arm and lift use person points only, because the apple the policy
is reaching for is supposed to get close to the gripper; a plain depth gate
there would block every grasp. Person pixels come from detectors, their depth
from the aligned depth image: a person mask (YOLO segmentation in the robot
client, the simulator's labels in sim) covers hands, arms and bodies, and hand
keypoints (MediaPipe Hands) add a lone hand the mask may miss.

The rule from ``speed_separation.py`` is kept: a hand or person that is closing
in gets more room, their fastest recent closing speed times ``reaction_s`` is
added to ``d_stop``.

Blind spots count as danger, never as free space:
  * depth older than ``stale_s`` stops forward, extension and lift;
  * a head image that is mostly holes (something closer than the D435i's
    ~0.3 m minimum range) blocks forward;
  * a corridor that the head camera does not see (head panned away) caps the
    forward speed at ``blind_forward_m_s``.

Pure numpy, no robot or simulator imports: the client imports it on the
robot, the tests feed it synthetic depth.

Frames: ``base_link`` of the Stretch 3 URDF (x forward, y left, z up). The
camera and gripper poses come from the joint chains in
``Assets/Robots/URDF/hello_robot/stretch3_source.urdf``.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np

# State indices of the policy's 11-coordinate state (STATE_NAMES in the client).
LIFT, EXTENSION, HEAD_PAN, HEAD_TILT, WRIST_YAW, WRIST_PITCH, WRIST_ROLL = range(7)
FORWARD_VEL = 9
# Action indices (ACTION_NAMES in the client).
A_FORWARD, A_LIFT, A_EXTENSION = 0, 2, 3


# ---------------------------------------------------------------- kinematics
def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _axis_angle(axis, q):
    k = np.asarray(axis, dtype=float)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(q) * kx + (1 - np.cos(q)) * kx @ kx


# One URDF joint: (origin xyz, origin rpy, kind, axis, joint value key).
# kind None = fixed, "rev" = revolute, "pri" = prismatic. The value of a
# prismatic arm segment is a quarter of the total extension (four segments).
_MAST = [((-0.067, 0.135, 0.0284), (1.5708, 0, 0), None, None, None)]
_HEAD = [
    ((0, 1.33, 0), (np.pi / 2, -np.pi / 2, np.pi), None, None, None),
    ((0.135, 0.0731, -0.0032), (0, 0, np.pi / 2), "rev", (0, 0, 1), "head_pan"),
    ((-0.0013, 0.02776, -0.05331), (np.pi / 2, 0, 0), "rev", (0, 0, 1), "head_tilt"),
    ((0.03, -0.0122, 0.0182), (0, 0, 0), None, None, None),
    ((0.0106, 0.0175, 0.0125), (0, 0, 0), None, None, None),
    ((0, 0.015, 0), (0, 0, 0), None, None, None),
    ((0, 0, 0), (-np.pi / 2, 0, -np.pi / 2), None, None, None),  # camera_color_optical_frame
]
_ARM = [
    ((-0.037385, 0.1666, 0), (-1.5708, 1.5708, 0), "pri", (0, 0, 1), "lift"),
    ((-0.2547, 0, 0), (1.5708, 0, -1.5708), None, None, None),
    ((0, 0, 0.013), (0, 0, 0), "pri", (0, 0, 1), "arm_segment"),
    ((0, 0, 0.013), (0, 0, 0), "pri", (0, 0, 1), "arm_segment"),
    ((0, 0, 0.013), (0, 0, 0), "pri", (0, 0, 1), "arm_segment"),
    ((0, 0, -0.01375), (0, 0, 0), "pri", (0, 0, 1), "arm_segment"),  # link_arm_l0
]
_WRIST = [
    ((0.083, -0.03075, 0), (-np.pi / 2, 0, np.pi), "rev", (0, 0, -1), "wrist_yaw"),
    ((0, 0, 0), (-np.pi, 0, -np.pi / 2), None, None, None),
    ((0, -0.019455, -0.0305), (1.5708, 0, 3.1416), "rev", (0, 0, -1), "wrist_pitch"),
    ((-0.018859, -0.024, 0.01955), (3.1416, 1.5708, 0), "rev", (0, 0, 1), "wrist_roll"),
    ((0, 0, 0.021), (0, 0, -np.pi), None, None, None),  # link_gripper_s3_body
]
_GRASP = [((0, 0, 0.23), (-np.pi / 2, -np.pi / 2, 0), None, None, None)]  # link_grasp_center
_WRIST_CAMERA = [
    ((0, 0.044142, 0.042067), (0, -1.3963, -1.5708), None, None, None),
    ((0.01085, 0.009, 0.021), (0, 0, 0), None, None, None),
    ((0, 0, 0), (-np.pi / 2, 0, -np.pi / 2), None, None, None),  # gripper_camera_color_optical_frame
]


def joints_from_state(state):
    s = np.asarray(state, dtype=float)
    return {"lift": s[LIFT], "extension": s[EXTENSION], "head_pan": s[HEAD_PAN], "head_tilt": s[HEAD_TILT],
            "wrist_yaw": s[WRIST_YAW], "wrist_pitch": s[WRIST_PITCH], "wrist_roll": s[WRIST_ROLL]}


def _chain(links, joints):
    t = np.eye(4)
    for xyz, rpy, kind, axis, key in links:
        step = np.eye(4)
        step[:3, :3] = _rpy(*rpy)
        step[:3, 3] = xyz
        if kind is not None:
            q = joints["extension"] / 4.0 if key == "arm_segment" else joints[key]
            move = np.eye(4)
            if kind == "rev":
                move[:3, :3] = _axis_angle(axis, q)
            else:
                move[:3, 3] = np.asarray(axis, dtype=float) * q
            step = step @ move
        t = t @ step
    return t


def head_camera_pose(joints):
    """base_link <- head D435i colour optical frame (4x4)."""
    return _chain(_MAST + _HEAD, joints)


def wrist_camera_pose(joints):
    """base_link <- wrist D405 colour optical frame (4x4)."""
    return _chain(_MAST + _ARM + _WRIST + _WRIST_CAMERA, joints)


def gripper_segment(joints):
    """(wrist, grasp centre) in base_link: the stretch of robot a hand can hit first."""
    wrist = _chain(_MAST + _ARM + _WRIST, joints)[:3, 3]
    grasp = _chain(_MAST + _ARM + _WRIST + _GRASP, joints)[:3, 3]
    return wrist, grasp


def arm_segments(joints):
    """Parts a person can touch around the arm, as (start, end, radius): the telescoping
    tube and the wrist-to-grasp gripper. Gaps are measured to the surface, so the
    radius (half the part's thickness, rounded up) comes off the centre-line distance.
    In sim a guard measuring to the centre line let a hand reach the tube while it
    still read 9 cm (depth_guard_sim/arm_retreat)."""
    tube_start = _chain(_MAST + _ARM[:2], joints)[:3, 3]   # where the arm leaves the lift carriage
    tube_end = _chain(_MAST + _ARM, joints)[:3, 3]         # link_arm_l0, the wrist mount
    return [(tube_start, tube_end, ARM_TUBE_RADIUS_M), (*gripper_segment(joints), GRIPPER_RADIUS_M)]


def extension_direction(joints):
    """Unit vector the gripper moves along when the arm extends (base_link)."""
    a = _chain(_MAST + _ARM, joints)[:3, 3]
    b = _chain(_MAST + _ARM, dict(joints, extension=joints["extension"] + 0.01))[:3, 3]
    return (b - a) / np.linalg.norm(b - a)


# ---------------------------------------------------------------- depth
def deproject(depth_m, k, stride=1, mask=None):
    """Optical-frame points (N x 3) of the valid pixels of a depth image.

    ``mask`` (H x W bool) keeps only those pixels; ``stride`` subsamples.
    """
    depth = np.asarray(depth_m, dtype=float)[::stride, ::stride]
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]] * stride
    keep = depth > 0
    if mask is not None:
        keep &= np.asarray(mask, dtype=bool)[::stride, ::stride]
    z = depth[keep]
    x = (u[keep] - k[0][2]) * z / k[0][0]
    y = (v[keep] - k[1][2]) * z / k[1][1]
    return np.stack([x, y, z], axis=1)


def pixel_points(depth_m, k, pixels, window=3, percentile=20.0):
    """Optical-frame points of a few pixels (e.g. hand landmarks, N x 2 as u, v).

    Each pixel takes a low percentile of the valid depth in a small window: a
    thin finger may miss its exact pixel, and the low end picks the hand rather
    than the wall behind it. Pixels with no valid depth nearby are dropped.
    """
    depth = np.asarray(depth_m, dtype=float)
    h, w = depth.shape
    out = []
    for u, v in np.asarray(pixels, dtype=float).reshape(-1, 2):
        ui, vi = int(round(u)), int(round(v))
        patch = depth[max(vi - window, 0):min(vi + window + 1, h), max(ui - window, 0):min(ui + window + 1, w)]
        valid = patch[patch > 0]
        if valid.size == 0:
            continue
        z = float(np.percentile(valid, percentile))
        out.append(((u - k[0][2]) * z / k[0][0], (v - k[1][2]) * z / k[1][1], z))
    return np.asarray(out, dtype=float).reshape(-1, 3)


def to_base(pose, points):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    return points @ pose[:3, :3].T + pose[:3, 3]


def _segment_distance(points, a, b):
    ab = b - a
    s = np.clip(((points - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    closest = a + s[:, None] * ab
    return np.linalg.norm(points - closest, axis=1), points - closest


def _nearest(points, segments):
    """Distance from each point to the nearest segment, and the offset vector from that segment."""
    best_d, best_rel = None, None
    for a, b, radius in segments:
        d, rel = _segment_distance(points, a, b)
        d = d - radius
        if best_d is None:
            best_d, best_rel = d, rel
        else:
            closer = d < best_d
            best_d = np.where(closer, d, best_d)
            best_rel = np.where(closer[:, None], rel, best_rel)
    return best_d, best_rel


# A point is "ahead" of a lift or extension motion when its offset from the arm
# lies within 60 deg of the motion direction (a hand resting beside the tube is
# not approached by extending it). A touching point (within 2 cm of the
# centre line, so its direction is unreliable) blocks extending and the lift
# direction on its side, never retracting: counting it both ways squeezed the
# arm to a hold with a hand at the fingertips instead of retreating (robot
# run1, 2026-10-21, t 28.5-31.3 s).
AHEAD_COS = 0.5
# base_link_collision.STL footprint: x -0.286..0.058, y +-0.181.
BASE_REAR_X_M = -0.286
BASE_HALF_WIDTH_M = 0.181
BASE_SECTORS = 16           # obstacle points kept per direction around the base
BASE_POINTS_PER_SECTOR = 3
QP_POINTS_PER_PART = 12     # nearest person points per robot part in the QP
PERSON_KEEP_M = 1.0  # person points further than this from the arm cannot affect a limit
ARM_TUBE_RADIUS_M = 0.04
GRIPPER_RADIUS_M = 0.06
TOUCH_M = 0.02
# Joint ranges the retreat may use (lift m, total extension m).
LIFT_RANGE = (0.02, 1.08)
EXTENSION_RANGE = (0.0, 0.50)


def _footprint(points, front_x):
    """Horizontal distance from points to the base footprint, and the closest footprint points (z = the point's).

    The footprint is treated as a column of any height: the head camera sees a
    wall or a person close in front only from about 0.8 m up, and whatever it
    sees there reaches down to the floor (sim: a 17 cm base box let the base
    creep toward a wall it saw only the top of).
    """
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    closest = p.copy()
    closest[:, 0] = np.clip(p[:, 0], BASE_REAR_X_M, front_x)
    closest[:, 1] = np.clip(p[:, 1], -BASE_HALF_WIDTH_M, BASE_HALF_WIDTH_M)
    return np.linalg.norm((p - closest)[:, :2], axis=1), closest


def _point_rows(robot_points, normals, extension_dir=None, extension_frac=None, lift=False):
    """d(gap)/du for robot points moving with u = (forward, yaw, lift, extension); rows of n . r_dot."""
    r, n = robot_points, normals
    rows = np.zeros((len(r), 4))
    rows[:, 0] = n[:, 0]                                  # forward: r_dot = (v, 0, 0)
    rows[:, 1] = -n[:, 0] * r[:, 1] + n[:, 1] * r[:, 0]   # yaw: r_dot = w z x r
    if lift:
        rows[:, 2] = n[:, 2]
    if extension_dir is not None:
        rows[:, 3] = (n @ extension_dir) * extension_frac
    return rows


@dataclass
class CameraFrame:
    """One depth image aligned to its colour image, plus detected person pixels."""
    depth_m: np.ndarray            # H x W metres, 0 = no reading
    k: np.ndarray                  # 3 x 3 colour intrinsics (the depth is aligned to colour)
    hand_pixels: np.ndarray = None  # N x 2 (u, v) of detected hand keypoints, or None
    t: float = 0.0                 # capture time, time.monotonic()
    person_mask: np.ndarray = None  # H x W bool, pixels of any person (hands, arms, bodies), or None


# ---------------------------------------------------------------- guard
@dataclass(frozen=True)
class DepthGuardConfig:
    # Base corridor, measured from base_link. base_link_collision.STL spans
    # x -0.286..0.058 and y +-0.181, so the bumper is 6 cm ahead of base_link.
    base_front_x_m: float = 0.06
    # Half the 0.36 m base is 0.18; 0.30 is the circle the base sweeps when it
    # turns. In sim at 0.23 a person beside the front corner stayed outside the
    # corridor while the base crept up to 11 cm of them (depth_guard_sim/fwd_on).
    base_half_width_m: float = 0.30
    corridor_length_m: float = 2.0
    floor_clear_m: float = 0.05          # ignore the floor (and depth noise on it)
    max_height_m: float = 1.9
    base_stop_m: float = 0.35
    base_slow_m: float = 0.90
    base_max_m_s: float = 0.22           # contract cap; full speed allowed at base_slow_m
    blind_forward_m_s: float = 0.05      # forward cap while the corridor is out of the head camera's view
    min_seen_fraction: float = 0.5       # of the corridor's near half that must project into the head image
    head_holes_blocked: float = 0.5      # head depth more than this invalid = something right at the lens
    # People (any part) around the gripper.
    person_stop_m: float = 0.12
    person_slow_m: float = 0.35
    arm_max_m_s: float = 0.18
    lift_max_m_s: float = 0.16
    # Points this close to the robot's own gripper are not obstacles for the base.
    self_filter_m: float = 0.12
    # Sensing and actuation delay: the gap shrinks by speed x latency before a stop takes hold.
    latency_s: float = 0.2
    # From speed_separation.py: the stop gap grows by closing speed x reaction_s,
    # using the fastest closing over the last speed_window observations.
    reaction_s: float = 0.25
    speed_window: int = 5
    corridor_min_points: int = 15        # fewer corridor points = depth noise, not an obstacle
    # Back away from a person inside the stop distance (lower/raise the lift,
    # retract the arm) instead of only holding still. This is the full CBF:
    # v_toward <= k*(d - d_stop) goes negative inside d_stop. Off by default
    # on the robot, since it moves the arm without a policy command.
    retreat: bool = False
    # Coupled CBF-QP over (forward, yaw, lift, extension) instead of one clamp
    # per motion: the guard may also turn or back the base and trade one joint
    # for another to keep every gap (see limit()).
    coupled: bool = True
    base_locked: bool = False            # the client's --lock-base: the QP must not use the wheels
    # Only people (the person mask) limit the robot: no depth corridor ahead of
    # the base, no obstacle_near_base rows, no head-covered / corridor-out-of-view
    # caps. Furniture and walls are the operator's / policy's business; a stale
    # view still stops motion, since a dead camera cannot see people either.
    people_only: bool = False
    # Nothing on the robot looks behind it or along its sides: moves the policy
    # did not ask for (backing up, turning away) stay this slow.
    base_reverse_m_s: float = 0.05
    base_turn_rad_s: float = 0.3
    person_stride: int = 3               # subsampling of person-mask pixels
    person_rank: int = 3                 # gap = 3rd-closest person point, so one stray mask pixel cannot stop the arm
    corridor_percentile: float = 2.0
    # Depth older than this stops motion outright. Younger views still count
    # their age as extra latency in every barrier. On the robot the guard's
    # view is 0.14 s old (median); occasional YOLO cycles reach 0.4-0.5 s.
    stale_s: float = 0.6
    head_stride: int = 6

    def __post_init__(self):
        if not 0 < self.base_stop_m < self.base_slow_m:
            raise ValueError("need 0 < base_stop_m < base_slow_m")
        if not 0 < self.person_stop_m < self.person_slow_m:
            raise ValueError("need 0 < person_stop_m < person_slow_m")


def _barrier(v, d, stop, slow, v_max, latency):
    """Largest speed toward an obstacle at gap d: k*(d - stop), k = v_max/(slow - stop)."""
    k = v_max / (slow - stop)
    d_eff = d - abs(v) * latency
    return max(0.0, k * (d_eff - stop))


class _Closing:
    """Fastest recent closing speed of one gap, from successive observations."""

    def __init__(self, window):
        self.history = deque(maxlen=window)
        self.last = None

    def update(self, d, t, own_speed=0.0):
        speed = 0.0
        if self.last is not None and d is not None and self.last[0] is not None and t > self.last[1]:
            speed = max(0.0, (self.last[0] - d) / (t - self.last[1]) - own_speed)
        self.history.append(speed)
        self.last = (d, t)

    def speed(self):
        return max(self.history) if self.history else 0.0


class DepthGuard:
    """Observe depth with ``observe`` (any thread), filter every command with ``limit``."""

    def __init__(self, config: DepthGuardConfig = DepthGuardConfig()):
        self.config = config
        self._lock = threading.Lock()
        self._obs = None
        self._closing = {"base": _Closing(config.speed_window), "person": _Closing(config.speed_window)}

    # -------------------------------------------------------- observation
    def corridor_clearance(self, points_base, joints):
        """Gap (m) from the front bumper to the nearest solid point ahead, or None."""
        cfg = self.config
        p = np.asarray(points_base, dtype=float).reshape(-1, 3)
        ahead = p[:, 0] - cfg.base_front_x_m
        keep = ((ahead > 0) & (ahead < cfg.corridor_length_m) & (np.abs(p[:, 1]) < cfg.base_half_width_m)
                & (p[:, 2] > cfg.floor_clear_m) & (p[:, 2] < cfg.max_height_m))
        p, ahead = p[keep], ahead[keep]
        if len(p) and joints is not None:  # the robot's own gripper (and what it holds) is not in the way
            dist, _ = _segment_distance(p, *gripper_segment(joints))
            p, ahead = p[dist > cfg.self_filter_m], ahead[dist > cfg.self_filter_m]
        if len(ahead) < cfg.corridor_min_points:
            return None
        return float(np.percentile(ahead, cfg.corridor_percentile))

    def base_obstacles(self, points_base, joints):
        """Solid points around the base for the QP: the nearest few per direction, the robot itself left out."""
        cfg = self.config
        p = np.asarray(points_base, dtype=float).reshape(-1, 3)
        p = p[(p[:, 2] > cfg.floor_clear_m) & (p[:, 2] < cfg.max_height_m)]
        if not len(p):
            return p
        d, _ = _footprint(p, cfg.base_front_x_m)
        keep = (d > 0.02) & (d < cfg.base_slow_m + 0.3)  # inside the footprint column is the mast / the base itself
        p, d = p[keep], d[keep]
        if len(p) and joints is not None:  # the arm, gripper and what they hold
            arm_d, _ = _nearest(p, arm_segments(joints))
            p, d = p[arm_d > cfg.self_filter_m - ARM_TUBE_RADIUS_M], d[arm_d > cfg.self_filter_m - ARM_TUBE_RADIUS_M]
        if not len(p):
            return p
        sector = ((np.arctan2(p[:, 1], p[:, 0]) + np.pi) / (2 * np.pi) * BASE_SECTORS).astype(int) % BASE_SECTORS
        out = []
        for k in range(BASE_SECTORS):
            idx = np.nonzero(sector == k)[0]
            if len(idx) >= 3:  # a lone point is depth noise
                out.append(p[idx[np.argsort(d[idx])[:BASE_POINTS_PER_SECTOR]]])
        return np.vstack(out) if out else np.zeros((0, 3))

    def corridor_seen(self, pose, k, shape):
        """Fraction of the corridor's near half that lies inside the head camera's view."""
        cfg = self.config
        xs = cfg.base_front_x_m + np.linspace(0.05, cfg.base_slow_m, 6)
        ys = np.linspace(-cfg.base_half_width_m, cfg.base_half_width_m, 5)
        zs = (0.3, 1.0)
        grid = np.array([(x, y, z) for x in xs for y in ys for z in zs])
        cam = (grid - pose[:3, 3]) @ pose[:3, :3]  # base -> optical
        front = cam[:, 2] > 0.05
        u = k[0][0] * cam[:, 0] / np.where(front, cam[:, 2], 1) + k[0][2]
        v = k[1][1] * cam[:, 1] / np.where(front, cam[:, 2], 1) + k[1][2]
        inside = front & (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
        return float(inside.mean())

    def observe(self, joints, head: CameraFrame = None, wrist: CameraFrame = None, t=None):
        """Turn the newest camera frames into gaps. ``joints`` as from joints_from_state."""
        cfg = self.config
        times = [f.t for f in (head, wrist) if f is not None]
        if t is None:
            t = min(times) if times else 0.0
        obs = {"t": t, "base_d": None, "base_seen": 0.0, "head_holes": 0.0, "person_points": np.zeros((0, 3)),
               "person_cameras": [], "base_points": np.zeros((0, 3))}
        for name, frame in (("head", head), ("wrist", wrist)):
            if frame is None:
                continue
            pose = head_camera_pose(joints) if name == "head" else wrist_camera_pose(joints)
            depth = np.asarray(frame.depth_m, dtype=float)
            if name == "head" and cfg.people_only:
                obs["base_seen"] = 1.0           # corridor checks off: the base answers to people only
            elif name == "head":
                obs["head_holes"] = float(np.mean(depth[::cfg.head_stride, ::cfg.head_stride] <= 0))
                obs["base_seen"] = self.corridor_seen(pose, frame.k, depth.shape)
                cloud = to_base(pose, deproject(depth, frame.k, cfg.head_stride))
                obs["base_d"] = self.corridor_clearance(cloud, joints)
                obs["base_points"] = self.base_obstacles(cloud, joints)
            found = []
            if frame.person_mask is not None and np.any(frame.person_mask):
                found.append(deproject(depth, frame.k, cfg.person_stride, mask=frame.person_mask))
            if frame.hand_pixels is not None and len(frame.hand_pixels):
                found.append(pixel_points(depth, frame.k, frame.hand_pixels))
            found = [f for f in found if len(f)]
            if found:
                obs["person_points"] = np.vstack([obs["person_points"], to_base(pose, np.vstack(found))])
                obs["person_cameras"].append(name)
        person_d = None
        if len(obs["person_points"]):
            dist = _nearest(obs["person_points"], arm_segments(joints))[0]
            # Only points that can matter to limit() are kept (the observation may be sent between processes).
            obs["person_points"] = obs["person_points"][dist < PERSON_KEEP_M]
            dist = np.sort(dist)
            person_d = float(dist[min(cfg.person_rank, len(dist)) - 1])
        obs["person_d"] = person_d
        with self._lock:
            # Closing speed of the base gap is the person's own motion: take out the robot's forward speed.
            forward = float(joints.get("forward_m_s", 0.0))
            self._closing["base"].update(obs["base_d"], t, own_speed=max(forward, 0.0))
            self._closing["person"].update(person_d, t)
            obs["base_closing"] = self._closing["base"].speed()
            obs["person_closing"] = self._closing["person"].speed()
            self._obs = obs
        return obs

    def _limit_qp(self, a, action, obs, joints, latency, info):
        """Coupled CBF-QP over u = (forward, yaw, lift, extension).

        For every kept obstacle point p and the nearest point r of a robot part
        (base footprint, arm tube, gripper), the gap h = |r - p| - radius - d_stop
        must obey  dh/dt = n . r_dot(u) >= -alpha * h,  n = (r - p)/|r - p|.
        alpha = v_max / (d_slow - d_stop), as in the one-motion rule. People may
        push h below zero and then force a retreat (cfg.retreat); other solids
        only forbid approaching (h is floored at 0). The command closest to the
        policy's, weighted so the guard prefers moving the arm over the wheels,
        is solved for with SLSQP; if no command satisfies every gap the robot
        holds still.
        """
        from scipy.optimize import minimize

        cfg = self.config
        u0 = np.array([a[A_FORWARD], a[1], a[A_LIFT], a[A_EXTENSION]], dtype=float)
        rows, rhs, tags = [], [], []

        def add(row_block, h, alpha, nominal_rate, tag, retreat, retreat_cap=None):
            h = h - np.maximum(0.0, -nominal_rate) * latency   # the gap shrinks while the command takes hold
            floor = h if retreat else np.maximum(h, 0.0)
            if retreat_cap is not None:  # ask for no faster a retreat than the part can make: else nothing is feasible
                floor = np.maximum(floor, -retreat_cap / alpha)
            rows.append(row_block)
            rhs.append(-alpha * floor)
            tags.extend([tag] * len(h))

        # Solids around the base: approach limits only.
        base_stop = cfg.base_stop_m + obs.get("base_closing", 0.0) * cfg.reaction_s
        base_alpha = cfg.base_max_m_s / (cfg.base_slow_m - cfg.base_stop_m)
        pts = np.zeros((0, 3)) if cfg.people_only else obs.get("base_points", np.zeros((0, 3)))
        if len(pts):
            d, r = _footprint(pts, cfg.base_front_x_m)
            ok = d > 0.02
            if ok.any():
                n = (r[ok] - pts[ok]) / d[ok][:, None]
                n[:, 2] = 0.0
                block = _point_rows(r[ok], n)
                add(block, d[ok] - base_stop, base_alpha, block @ u0, "obstacle_near_base", False)

        # People around every part: may force a retreat.
        people = obs.get("person_points", np.zeros((0, 3)))
        if len(people):
            stop = cfg.person_stop_m + obs.get("person_closing", 0.0) * cfg.reaction_s
            alpha = cfg.arm_max_m_s / (cfg.person_slow_m - cfg.person_stop_m)
            ext_dir = extension_direction(joints)
            (t0, t1, t_rad), (g0, g1, g_rad) = arm_segments(joints)
            tube_len = max(float(np.linalg.norm(t1 - t0)), 1e-6)
            parts = {}
            d, r = _footprint(people, cfg.base_front_x_m)
            diff = r - people
            diff[:, 2] = 0.0
            # Over the footprint the direction is unknown and the point is the arm's business anyway.
            parts["base"] = (np.where(d > 0.02, d, np.inf), r, diff, None, False, base_stop, base_alpha)
            for part, (a_, b_, radius) in (("tube", (t0, t1, t_rad)), ("gripper", (g0, g1, g_rad))):
                dist, rel = _segment_distance(people, a_, b_)
                r = people - rel                   # the robot's nearest point
                # Telescoping: a point on the tube moves with the extension in proportion to how far out it is.
                frac = (np.clip((r - t0) @ ext_dir / tube_len, 0.0, 1.0) if part == "tube" else np.ones(len(r)))
                parts[part] = (dist - radius, r, -rel, frac, True, stop, alpha)
            # Each person point constrains only the part it is nearest to: a hand above the arm
            # should move the arm, not send the base away from it.
            nearest = np.argmin(np.vstack([parts[k][0] for k in ("base", "tube", "gripper")]), axis=0)
            for i, part in enumerate(("base", "tube", "gripper")):
                d, r, diff, frac, lift, p_stop, p_alpha = parts[part]
                cap = cfg.base_reverse_m_s if part == "base" else 0.8 * min(cfg.lift_max_m_s, cfg.arm_max_m_s)
                d = np.where(nearest == i, d, np.inf)
                keep = np.argsort(d)[:QP_POINTS_PER_PART]
                keep = keep[d[keep] < p_stop + (cfg.person_slow_m - cfg.person_stop_m) + 0.3]
                if not len(keep):
                    continue
                keep = keep[np.isfinite(d[keep])]
                if not len(keep):
                    continue
                norm = np.linalg.norm(diff[keep], axis=1)
                n = diff[keep] / np.maximum(norm, 1e-6)[:, None]
                # On the centre line the direction is undefined: away is retracting for the gripper,
                # off the side the point is on (or retracting) for the tube.
                touching = norm < TOUCH_M
                if touching.any():
                    if part == "gripper":
                        n[touching] = -ext_dir
                    else:
                        side = np.sign(-diff[keep][touching][:, 2])
                        n[touching] = np.where(side[:, None] != 0, -side[:, None] * np.array([0.0, 0.0, 1.0]), -ext_dir)
                block = _point_rows(r[keep], n, ext_dir if frac is not None else None,
                                    None if frac is None else frac[keep], lift)
                add(block, d[keep] - p_stop, p_alpha, block @ u0, f"person_near_{part}", cfg.retreat, cap)

        # Speed limits: the policy's own command is always within reach; moves it did not ask for stay slow.
        fwd_cap = cfg.base_max_m_s
        if cfg.people_only:
            pass                                   # no corridor: the head camera's view of the floor is not required
        elif obs["head_holes"] > cfg.head_holes_blocked:
            fwd_cap = 0.0
            info["reasons"].append("head_camera_covered")
        elif obs["base_seen"] < cfg.min_seen_fraction:
            fwd_cap = cfg.blind_forward_m_s
            if u0[0] > fwd_cap:
                info["reasons"].append("corridor_not_in_view")
        if cfg.base_locked:
            bounds = [(0.0, 0.0), (0.0, 0.0)]
        else:
            bounds = [(min(u0[0], -cfg.base_reverse_m_s), min(max(u0[0], 0.0), fwd_cap)),
                      (min(u0[1], -cfg.base_turn_rad_s), max(u0[1], cfg.base_turn_rad_s))]
        lift_lo = 0.0 if joints["lift"] <= LIFT_RANGE[0] else -cfg.lift_max_m_s
        lift_hi = 0.0 if joints["lift"] >= LIFT_RANGE[1] else cfg.lift_max_m_s
        ext_lo = 0.0 if joints["extension"] <= EXTENSION_RANGE[0] else -cfg.arm_max_m_s
        ext_hi = 0.0 if joints["extension"] >= EXTENSION_RANGE[1] else cfg.arm_max_m_s
        bounds += [(min(lift_lo, max(u0[2], -cfg.lift_max_m_s)), max(lift_hi, min(u0[2], cfg.lift_max_m_s)) if lift_hi else 0.0),
                   (min(ext_lo, max(u0[3], -cfg.arm_max_m_s)), max(ext_hi, min(u0[3], cfg.arm_max_m_s)) if ext_hi else 0.0)]
        bounds = [(lo, max(lo, hi)) for lo, hi in bounds]
        start = np.array([np.clip(u0[i], *bounds[i]) for i in range(4)])
        weight = np.array([3.0, 1.0, 1.0, 1.0])  # prefer moving the arm over the wheels

        if rows:
            A = np.vstack(rows)
            b = np.concatenate(rhs)
            if np.all(A @ start >= b - 1e-9):
                u = start
            else:
                res = minimize(lambda x: 0.5 * np.sum(weight * (x - u0) ** 2), start,
                               jac=lambda x: weight * (x - u0), method="SLSQP", bounds=bounds,
                               constraints=[{"type": "ineq", "fun": lambda x: A @ x - b, "jac": lambda x: A}],
                               options={"maxiter": 100, "ftol": 1e-9})
                u = res.x
                if not res.success or np.any(A @ u < b - 1e-4):
                    u = np.array([np.clip(0.0, *bd) for bd in bounds])
                    info["reasons"].append("no_safe_motion")
                active = np.nonzero(A @ u <= b + 1e-4)[0]
                for tag in sorted({tags[i] for i in active}):
                    info["reasons"].append(tag)
        else:
            u = start
        u = np.where(np.abs(u - u0) < 5e-3, u0, u)       # solver noise is not a correction
        u = np.where((np.abs(u) < 5e-3) & (np.abs(u0) >= 5e-3), 0.0, u)
        a[A_FORWARD], a[1], a[A_LIFT], a[A_EXTENSION] = u
        if not np.allclose(u, u0, atol=1e-6) and not info["reasons"]:
            info["reasons"].append("speed_limit")
        moved_away = any(abs(u[i]) > 1e-4 and (abs(u0[i]) < 1e-9 or np.sign(u[i]) != np.sign(u0[i])) for i in range(4))
        if np.allclose(u, u0, atol=1e-6):
            info["mode"] = "pass"
        elif moved_away and cfg.retreat:
            info["mode"] = "retreat"
        elif np.all(np.abs(u[np.abs(u0) > 1e-9]) < 1e-6):
            info["mode"] = "stop"
        else:
            info["mode"] = "slow"
        info.update(base_d=obs["base_d"], person_d=obs["person_d"], base_seen=round(obs["base_seen"], 2),
                    head_holes=round(obs["head_holes"], 2), age_s=round(latency - cfg.latency_s, 3),
                    person_cameras=obs["person_cameras"], u_nominal=[round(float(x), 4) for x in u0],
                    u_safe=[round(float(x), 4) for x in u])
        return a, info

    def set_observation(self, obs):
        """Use an observation made elsewhere (by observe() in another process)."""
        with self._lock:
            self._obs = obs

    # -------------------------------------------------------- filter
    def limit(self, action, now, joints):
        """``(safe action, info)``. Only forward, lift and extension can change."""
        cfg = self.config
        a = np.array(action, dtype=float)
        with self._lock:
            obs = self._obs
        info = {"mode": "pass", "reasons": []}
        if obs is None or now - obs["t"] > cfg.stale_s:
            # No fresh depth: nothing toward the front or the gripper moves.
            a[A_FORWARD] = min(a[A_FORWARD], 0.0)
            a[A_EXTENSION] = min(a[A_EXTENSION], 0.0)
            a[A_LIFT] = 0.0
            info.update(mode="stop", reasons=["stale_depth"], age_s=None if obs is None else round(now - obs["t"], 3))
            return a, info

        # The view is `age` old: the gap may have shrunk by speed x age since.
        latency = cfg.latency_s + max(0.0, now - obs["t"])
        if cfg.coupled:
            return self._limit_qp(a, action, obs, joints, latency, info)

        # Base: geometry only.
        v = a[A_FORWARD]
        if v > 0 and not cfg.people_only:          # people_only: this one-motion path leaves the base alone
            cap = cfg.base_max_m_s
            if obs["head_holes"] > cfg.head_holes_blocked:
                cap = 0.0
                info["reasons"].append("head_camera_covered")
            elif obs["base_seen"] < cfg.min_seen_fraction:
                cap = min(cap, cfg.blind_forward_m_s)
                info["reasons"].append("corridor_not_in_view")
            if obs["base_d"] is not None:
                stop = cfg.base_stop_m + obs["base_closing"] * cfg.reaction_s
                cap = min(cap, _barrier(v, obs["base_d"], stop, stop + cfg.base_slow_m - cfg.base_stop_m,
                                        cfg.base_max_m_s, latency))
                if cap < v:
                    info["reasons"].append("obstacle_ahead")
            a[A_FORWARD] = min(v, cap)

        # Arm and lift: people only. Each motion gets an allowed range [lo, hi]
        # from the people on either side of the arm along that motion.
        if obs["person_d"] is not None:
            stop = cfg.person_stop_m + obs["person_closing"] * cfg.reaction_s
            slow = stop + cfg.person_slow_m - cfg.person_stop_m
            dist, rel = _nearest(obs["person_points"], arm_segments(joints))
            norm = np.linalg.norm(rel, axis=1)
            for idx, axis, v_max, name, now_pos, rng in (
                    (A_EXTENSION, extension_direction(joints), cfg.arm_max_m_s, "extension", joints["extension"],
                     EXTENSION_RANGE),
                    (A_LIFT, np.array([0.0, 0.0, 1.0]), cfg.lift_max_m_s, "lift", joints["lift"], LIFT_RANGE)):
                v = a[idx]
                lo, hi = -np.inf, np.inf
                for sign in (1.0, -1.0):
                    touching = norm < TOUCH_M
                    if name == "extension":
                        touching &= sign > 0
                    else:
                        touching &= rel[:, 2] * sign > 0
                    ahead = (rel @ (sign * axis) > AHEAD_COS * norm) | touching
                    if not ahead.any():
                        continue
                    near = np.sort(dist[ahead])
                    gap = float(near[min(cfg.person_rank, len(near)) - 1])
                    moving = abs(v) if np.sign(v) == sign else 0.0
                    k = v_max / (slow - stop)
                    bound = k * (gap - moving * latency - stop)
                    bound = min(bound, v_max) if cfg.retreat else max(bound, 0.0)
                    bound = max(bound, -v_max)
                    if sign > 0:
                        hi = min(hi, bound)
                    else:
                        lo = max(lo, -bound)
                if lo > hi:  # squeezed from both sides: hold
                    lo = hi = 0.0
                new = float(np.clip(v, lo, hi))
                # A retreat never drives the joint past its range.
                if np.sign(new) != np.sign(v) and new != 0.0:
                    if (new < 0 and now_pos <= rng[0]) or (new > 0 and now_pos >= rng[1]):
                        new = 0.0
                if new != v:
                    a[idx] = new
                    retreating = new != 0.0 and np.sign(new) != np.sign(v)
                    info["reasons"].append(f"{'retreat' if retreating else 'person_near'}_{name}")

        changed = not np.allclose(a, action)
        if changed:
            info["mode"] = ("retreat" if any(r.startswith("retreat") for r in info["reasons"]) else
                            "stop" if all(abs(a[i]) < 1e-9 for i in (A_FORWARD, A_LIFT, A_EXTENSION)
                                          if abs(action[i]) > 1e-9) else "slow")
        info.update(base_d=obs["base_d"], person_d=obs["person_d"], base_seen=round(obs["base_seen"], 2),
                    head_holes=round(obs["head_holes"], 2), age_s=round(now - obs["t"], 3),
                    person_cameras=obs["person_cameras"])
        return a, info
