#!/usr/bin/env python3
"""Render a stretch_teleop_episode_v1 directory into an mp4: head camera (left) + wrist camera (right) with the
recorded commands overlaid, 10 fps = real time.

    python render_episode.py <episode dir> [...] --out media/videos/teleop_2026-10-27 [--stills 5]

Needs opencv + an ffmpeg binary (PATH, or imageio-ffmpeg's).
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ACTION_NAMES = ("forward_m_s", "yaw_rad_s", "lift_m_s", "total_extension_m_s", "wrist_yaw_target_rad",
                "head_pan_target_rad", "gripper_close", "wrist_pitch_target_rad")


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def compose(cv2, head, wrist, state, action, t, step, steps):
    h = cv2.resize(head, (360, 640), interpolation=cv2.INTER_AREA)               # 720x1280 -> 360x640
    canvas = np.zeros((640, 1000, 3), dtype=np.uint8)
    canvas[:, :360] = h
    canvas[:480, 360:] = wrist                                                   # 640x480
    y = 500
    lines = [
        f"t {t:6.1f} s   step {step}/{steps}",
        f"base  fwd {action[0]:+.2f} m/s  yaw {action[1]:+.2f} rad/s",
        f"lift  {action[2]:+.2f} m/s ({state[0]:.2f} m)   arm {action[3]:+.2f} m/s ({state[1]:.2f} m)",
        f"wrist yaw {action[4]:+.2f}  pitch {action[7]:+.2f}   head pan {action[5]:+.2f} ({state[2]:+.2f})",
        f"gripper {'CLOSED' if action[6] >= 0.5 else 'open'}   fingers {state[7]:.2f} rad",
    ]
    for i, text in enumerate(lines):
        cv2.putText(canvas, text, (372, y + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, "head cam", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 120), 2, cv2.LINE_AA)
    cv2.putText(canvas, "wrist cam", (368, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 120), 2, cv2.LINE_AA)
    return canvas


def render(d: Path, out_dir: Path, stills: int):
    import cv2

    info = json.loads((d / "episode.json").read_text())
    state = np.load(d / "state.npy")
    actions = np.load(d / "actions.npy")
    time_s = np.load(d / "time_s.npy")
    T = len(actions)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{d.parent.name[:30]}__{d.name}"
    mp4 = out_dir / f"{name}.mp4"
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1000x640", "-r", "10",
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    still_at = set(np.linspace(0, T - 1, stills).astype(int).tolist()) if stills else set()
    for j in range(T):
        head = cv2.imread(str(d / "head_cam" / f"{j:06d}.jpg"))
        wrist = cv2.imread(str(d / "wrist_cam" / f"{j:06d}.jpg"))
        frame = compose(cv2, head, wrist, state[j], actions[j], time_s[j], j, T)
        proc.stdin.write(frame.tobytes())
        if j in still_at:
            cv2.imwrite(str(out_dir / f"{name}_t{time_s[j]:05.1f}s.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    proc.stdin.close()
    proc.wait()
    print(f"{mp4}  ({T} steps, {time_s[-1]:.1f} s, task {info['task']!r})", flush=True)
    return mp4


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("episodes", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--stills", type=int, default=0, help="also save this many evenly spaced JPEG frames")
    p.add_argument("--min-steps", type=int, default=10)
    args = p.parse_args()
    for e in args.episodes:
        d = Path(e)
        if not (d / "episode.json").exists():
            print(f"skip {d}: no episode.json", file=sys.stderr)
            continue
        if len(np.load(d / "actions.npy")) < args.min_steps:
            print(f"skip {d.name}: shorter than {args.min_steps} steps", file=sys.stderr)
            continue
        render(d, Path(args.out), args.stills)


if __name__ == "__main__":
    main()
