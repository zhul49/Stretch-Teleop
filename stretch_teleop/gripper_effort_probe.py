#!/usr/bin/env python3
"""ON THE ROBOT: does the gripper motor tell "closed on an object" from "closed on nothing"?

Only the gripper moves. Closes it empty, then on whatever you hold between the fingers (the apple), then on the
apple again and asks you to pull it out while closed (a slip). Logs the servo's position (pos_pct), effort (% load),
stall flags and, from the wrist camera, the pixel distance between the two fingertip ArUco markers (ids 200 / 201)
at ~20 Hz. Prints a summary, writes ~/stretch_teleop/logs/gripper_probe_<time>.json and a wrist image per case
(open + closed) next to it.

    zsh: python3 ~/stretch_teleop/gripper_effort_probe.py [--closed-pct 0] [--open-pct 190] [--trials 1] [--no-camera]

--objects apple,can,pen instead: closes empty once, then once on each named object (no slip step), and prints the
fingertip marker gap per object, the points of the gap -> finger reading scale.

Nothing else may be using stretch_body (stop the teleop / policy client first).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FINGER_MARKERS = (200, 201)        # the ArUco tags on the Stretch fingertips (DICT_6X6_250)


class MarkerGap:
    """Wrist camera (rectified like the recordings) -> pixel distance between the two fingertip markers, or None."""

    def __init__(self, calibration):
        import cv2
        from stretch_policy_client import RectifiedCamera

        self.cv2 = cv2
        self.cam = RectifiedCamera(json.load(open(calibration)), "wrist_d405", "color_640x480", 0)
        self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250))
        self.last = None

    def read(self):
        rgb = self.cam.read()
        self.last = rgb
        corners, ids, _ = self.det.detectMarkers(self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2GRAY))
        if ids is None:
            return None, []
        centres = {int(i): c[0].mean(axis=0) for i, c in zip(ids.ravel(), corners)}
        seen = sorted(centres)
        if not all(m in centres for m in FINGER_MARKERS):
            return None, seen
        a, b = (centres[m] for m in FINGER_MARKERS)
        return float(np.hypot(*(a - b))), seen

    def save(self, path):
        if self.last is not None:
            self.cv2.imwrite(str(path), self.last[..., ::-1])

    def stop(self):
        try:
            self.cam.stop()
        except Exception:  # noqa: BLE001
            pass


def sample(g, seconds, cam=None, hz=20.0):
    rows, t0 = [], time.time()
    while time.time() - t0 < seconds:
        s = g.status
        row = {"t": round(time.time() - t0, 3), "pos_pct": float(s.get("pos_pct", np.nan)), "effort": float(s.get("effort", np.nan)),
               "vel": float(s.get("vel", np.nan)), "stalled": bool(s.get("stalled", False)),
               "stall_overload": bool(s.get("stall_overload", False))}
        if cam is not None:
            row["marker_gap_px"], row["markers_seen"] = cam.read()      # blocks for the next frame (30 fps)
        else:
            time.sleep(1.0 / hz)
        rows.append(row)
    return rows


def summary(rows):
    tail = [r for r in rows if r["t"] >= rows[-1]["t"] - 1.0]          # the last second: settled
    eff = [abs(r["effort"]) for r in tail]
    out = {"final_pos_pct": round(rows[-1]["pos_pct"], 2), "settled_effort_abs_median": round(float(np.median(eff)), 2),
           "settled_effort_abs_max": round(float(np.max(eff)), 2), "peak_effort_abs": round(max(abs(r["effort"]) for r in rows), 2),
           "any_stall_overload": any(r["stall_overload"] for r in rows)}
    if "marker_gap_px" in rows[0]:
        gaps = [r["marker_gap_px"] for r in tail if r["marker_gap_px"] is not None]
        out["settled_marker_gap_px"] = round(float(np.median(gaps)), 1) if gaps else None
        out["marker_seen_frac"] = round(sum(r["marker_gap_px"] is not None for r in rows) / len(rows), 2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--closed-pct", type=float, default=0.0)
    p.add_argument("--open-pct", type=float, default=190.0)
    p.add_argument("--trials", type=int, default=1, help="closes per case (empty, object, slip)")
    p.add_argument("--hold-s", type=float, default=6.0, help="seconds logged after each close command")
    p.add_argument("--no-camera", dest="camera", action="store_false", help="effort only (no wrist camera / markers)")
    p.add_argument("--calibration", default=str(HERE / "realsense_calibration.json"))
    p.add_argument("--objects", default=None, help="comma list, e.g. apple,can,pen: empty + one close per object (no slip)")
    args = p.parse_args()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    logs = Path("~/stretch_teleop/logs").expanduser()
    logs.mkdir(parents=True, exist_ok=True)
    cam = MarkerGap(args.calibration) if args.camera else None

    import stretch_body.robot

    r = stretch_body.robot.Robot()
    if not r.startup():
        raise SystemExit("stretch_body startup failed (is the teleop or the policy client still running?)")
    g = r.end_of_arm.get_joint("stretch_gripper")
    out = {"closed_pct": args.closed_pct, "open_pct": args.open_pct, "trials": []}

    def move(pct, wait):
        r.end_of_arm.move_to("stretch_gripper", pct)
        r.push_command()
        time.sleep(wait)

    try:
        cases = [("empty", "EMPTY: nothing between the fingers. Enter = close"),
                 ("object", "OBJECT: hold the apple between the open fingers (where a grasp would hold it). Enter = close"),
                 ("slip", "SLIP: the apple between the open fingers again. Enter = close, then you pull it out")]
        if args.objects:
            cases = cases[:1] + [(name.strip(), f"{name.strip().upper()}: hold it between the open fingers, where a grasp "
                                  f"would hold it (keep your hand off the finger markers). Enter = close")
                                 for name in args.objects.split(",") if name.strip()]
        for case, prompt in cases:
            for k in range(args.trials):
                move(args.open_pct, 2.0)
                input(f"[{case} {k + 1}/{args.trials}] {prompt} ")
                open_rows = sample(g, 0.5, cam)
                if cam is not None:
                    cam.save(logs / f"gripper_probe_{stamp}_{case}{k}_open.jpg")
                move(args.closed_pct, 0.0)
                rows = sample(g, args.hold_s, cam)
                if cam is not None:
                    cam.save(logs / f"gripper_probe_{stamp}_{case}{k}_closed.jpg")
                s = summary(rows)
                gap_open = open_rows[-1].get("marker_gap_px")
                print(f"    {case}: open {open_rows[-1]['pos_pct']:.1f} pct, marker gap open {gap_open} px -> {s}", flush=True)
                trial = {"case": case, "trial": k, "summary": s, "open_rows": open_rows, "rows": rows}
                if case == "slip":
                    input("    PULL the apple out of the closed fingers now (slowly), then press Enter ")
                    after = sample(g, 3.0, cam)
                    if cam is not None:
                        cam.save(logs / f"gripper_probe_{stamp}_{case}{k}_after_pull.jpg")
                    trial["after_pull"] = after
                    trial["after_pull_summary"] = summary(after)
                    print(f"    after the pull: {trial['after_pull_summary']}", flush=True)
                out["trials"].append(trial)
                if case != "empty":
                    input("    take the object out of the fingers when it opens. Enter = open ")
        move(args.open_pct, 2.0)
    finally:
        r.stop()
        if cam is not None:
            cam.stop()

    print("\nsummary (|effort| in % load, settled = the last second, marker gap in wrist pixels):")
    for case in dict.fromkeys(t["case"] for t in out["trials"]):
        ss = [t["summary"] for t in out["trials"] if t["case"] == case]
        print(f"  {case:6s} final pos_pct {[s['final_pos_pct'] for s in ss]}  settled |effort| {[s['settled_effort_abs_median'] for s in ss]}  "
              f"peak {[s['peak_effort_abs'] for s in ss]}  marker gap {[s.get('settled_marker_gap_px') for s in ss]}")
    for t in out["trials"]:
        if "after_pull_summary" in t:
            print(f"  slip   after the pull: marker gap {t['after_pull_summary'].get('settled_marker_gap_px')}  "
                  f"|effort| {t['after_pull_summary']['settled_effort_abs_median']}")
    log = logs / f"gripper_probe_{stamp}.json"
    log.write_text(json.dumps(out) + "\n")
    print(f"wrote {log}")


if __name__ == "__main__":
    main()
