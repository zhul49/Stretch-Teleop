#!/usr/bin/env python3
"""Real-robot Quest teleop episodes (stretch_teleop_episode_v1) -> the LeRobot v2.1 export the pi0.5 pipeline trains on.

    env -u PYTHONPATH .venv/bin/python scripts/teleop/hri_teleop_export.py \
        ./teleop_episodes --output ./teleop_export_v1

Every argument is an episode directory (holds episode.json) or a root that is searched for them. Each episode is
checked against the policy contract (11 states, 8 actions inside ACTION_LOW..HIGH, binary gripper, T+1 frames per
camera at the simulator's 720x1280 / 480x640), then written with the same LeRobot writer and the same feature layout
as the simulator export (./scripts/hri export-policy / magicsim.HRI.policy.policy_data.export_plan): action,
action_is_hold, observation.state, next.truncated, sim_step_idx, observation.images.head_cam / wrist_cam, the
instruction as the task. The result merges with a simulator export through hri_merge_exports.py.

Two real-vs-simulator fixes are applied (both listed per episode in the receipts):
  * the instruction: a short "pick up the <noun>" becomes the simulator sentence "Pick up the <noun> on the desk and
    hold it after retracting." (--task overrides every episode's instruction);
  * the finger reading while holding: the real Stretch's compliant fingers wrap the object and its motor closes to
    ~0.01 rad, while a simulator gripper stops on the object (apple ~0.15 rad). After the first close command, every
    finger reading is raised to at least the simulator's held value for the noun (HELD_FINGER_RAD, measured on the v5
    export; --held-finger-rad overrides, 0 turns it off). Export only demos that really held the object. Episodes
    recorded after 2026-10-29 carry episode.json "held_finger_detector": the robot client already raised the reading
    only while the gripper effort showed an object, so they are left as recorded.

Unfinished episodes (recording.json still present) and episodes shorter than --min-steps are skipped and listed in
teleop_export_receipts.json. Every frame of one episode is held in RAM while it is encoded (about 2.8 MB per
10 Hz tick), so a 3 min episode needs about 5 GB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from magicsim.Collect.Record.bundle import ActionLevels, EpisodeBundle  # noqa: E402
from magicsim.Collect.Record.schema import EmbodimentSchema, Segment  # noqa: E402
from magicsim.HRI.policy.policy_contract import (  # noqa: E402
    ACTION_DIM,
    ACTION_NAMES,
    CAMERA_SHAPES,
    CONTRACT,
    STATE_NAMES,
    normalize_instruction,
    validate_actions,
)

EPISODE_FORMAT = "stretch_teleop_episode_v1"
CONTROL_HZ = 10
# median finger reading (rad) of simulator demos holding each object at the end (pickup_nav_detour_ahead_export_v5)
HELD_FINGER_RAD = {"apple": 0.15, "bottle": 0.11, "can": 0.13, "ball": 0.12, "medicine bottle": 0.08}
SIM_PICKUP = re.compile(r"^Pick up the (?P<noun>.+) on the desk and hold it after retracting\.$")
SHORT_PICKUP = re.compile(r"^pick up (?:the |a |an )?(?P<noun>[a-z][a-z ]*?)\.?$", re.IGNORECASE)
SIM_CALIBRATION_SHA256 = "4ef7c6cfeaf117fd14360f61c9bf4c3db2f4a0f50d9da3327ea66fa6164ddeba"   # the simulator cameras' source


def find_episodes(paths):
    found = []
    for p in paths:
        p = Path(p).expanduser().resolve()
        if (p / "episode.json").exists():
            found.append(p)
        elif p.is_dir():
            found.extend(sorted(q.parent for q in p.rglob("episode.json")))
        else:
            raise SystemExit(f"{p}: not an episode directory or a root")
    seen, unique = set(), []
    for d in found:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    return unique


def sim_instruction(task: str, override=None) -> str:
    """The simulator's sentence for a recorded instruction ("pick up the apple" -> the full pick-up sentence)."""
    if override:
        return override.strip()
    task = normalize_instruction(task.strip())
    m = SHORT_PICKUP.match(task)
    if m and not SIM_PICKUP.match(task):
        return f"Pick up the {m.group('noun').strip().lower()} on the desk and hold it after retracting."
    return task


def held_finger_floor(task: str, override=None):
    """Finger reading (rad) a simulator gripper shows holding this task's object; None = no fix (unknown noun or 0)."""
    if override is not None:
        return float(override) or None
    m = SIM_PICKUP.match(task)
    return HELD_FINGER_RAD.get(m.group("noun")) if m else None


def raise_held_fingers(state, actions, floor):
    """state[j] follows action[j - 1]: from the first close command on, both finger readings are at least `floor`.
    Returns the new state and how many ticks were raised."""
    if not floor:
        return state, 0
    closed = np.concatenate([[False], actions[:, 6] >= 0.5])
    out = state.copy()
    raised, holding = 0, False
    for j in range(len(out)):
        # holding from a close command until the fingers, opened again, pass the floor on their own (no dip at release)
        holding = closed[j] or (holding and out[j, 7:9].min() < floor)
        if holding and out[j, 7:9].min() < floor:
            out[j, 7:9] = np.maximum(out[j, 7:9], floor)
            raised += 1
    return out, raised


def load_frames(cam_dir: Path, count: int, shape):
    import cv2

    frames = []
    for j in range(count):
        path = cam_dir / f"{j:06d}.jpg"
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"missing or unreadable frame {path}")
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        if rgb.shape != tuple(shape):
            raise ValueError(f"{path}: shape {rgb.shape}, contract {tuple(shape)}")
        frames.append(rgb)
    return frames


def load_episode(d: Path, task_override=None, held_finger_rad=None):
    info = json.loads((d / "episode.json").read_text())
    if info.get("format") != EPISODE_FORMAT or info.get("contract") != CONTRACT:
        raise ValueError(f"format {info.get('format')!r} / contract {info.get('contract')!r} not supported")
    if int(info.get("control_hz", 0)) != CONTROL_HZ:
        raise ValueError(f"control_hz {info.get('control_hz')} != {CONTROL_HZ}")
    if list(info["state_names"]) != list(STATE_NAMES) or list(info["action_names"]) != list(ACTION_NAMES):
        raise ValueError("state/action names differ from the contract")
    state = np.load(d / "state.npy").astype(np.float32)
    actions = np.load(d / "actions.npy").astype(np.float32)
    time_s = np.load(d / "time_s.npy")
    T = len(actions)
    if state.shape != (T + 1, len(STATE_NAMES)) or actions.shape != (T, ACTION_DIM) or time_s.shape != (T + 1,):
        raise ValueError(f"shapes: state {state.shape}, actions {actions.shape}, time {time_s.shape}")
    if not np.isfinite(state).all():
        raise ValueError("nonfinite state")
    actions = validate_actions(actions)                      # contract limits + binary gripper
    dt = np.diff(time_s)
    # HRI_TELEOP_MAX_TICK_S: longest tick accepted (default 0.25 s). Episodes recorded with the safety guard's perception
    # running show one to five ticks of 0.26-0.38 s in ~45 s (2026-11-26 cube demos); raise it for those, knowingly.
    import os
    max_tick = float(os.environ.get("HRI_TELEOP_MAX_TICK_S", "0.25"))
    if T and (dt.max() > max_tick or dt.min() < 0.04):
        raise ValueError(f"tick spacing {dt.min():.3f}..{dt.max():.3f} s (10 Hz expected; the loop fell behind)")
    cams = {name: load_frames(d / name, T + 1, shape) for name, shape in CAMERA_SHAPES.items()}
    task = sim_instruction(str(info["task"]), task_override)
    if not task:
        raise ValueError("empty task")
    if info.get("held_finger_detector") and held_finger_rad is None:
        floor = None                                         # recorded with the robot's effort detector: already corrected
    else:
        floor = held_finger_floor(task, held_finger_rad)
    if floor is None and held_finger_rad is None and not info.get("held_finger_detector") and (actions[:, 6] >= 0.5).any():
        raise ValueError(f"no simulator held-finger value for {task!r} (pass --held-finger-rad, 0 = leave the fingers as recorded)")
    state, raised = raise_held_fingers(state, actions, floor)
    info = {**info, "_fixes": {"task_recorded": info["task"], "held_finger_rad": floor, "finger_ticks_raised": raised}}
    return info, state, actions, time_s, cams, task


def teleop_schema():
    return EmbodimentSchema(
        robots=[{"name": "Stretch", "type": "mobilemanip", "joint_names": []}],
        action_layout=[Segment("Stretch.policy_action", 0, ACTION_DIM, list(ACTION_NAMES), CONTRACT, "policy_contract")],
        action_dim=ACTION_DIM,
        state_layout=[Segment("Stretch.policy_state", 0, len(STATE_NAMES), list(STATE_NAMES), CONTRACT, "policy_contract")],
        state_dim=len(STATE_NAMES),
        joint_vel_layout=[],
        joint_vel_dim=0,
        fps=float(CONTROL_HZ),
        fps_int=CONTROL_HZ,
        sim_dt=1.0 / CONTROL_HZ,
        decimation=1,
        cameras={name: {"resolution": [shape[1], shape[0]], "annotators": ["rgb"]} for name, shape in CAMERA_SHAPES.items()},
    )


def bundle_for(index: int, d: Path, state, actions, cams, task):
    T = len(actions)
    return EpisodeBundle(
        trajectory_id=index,
        env_id=0,
        run_id=d.name,
        task_type="stretch_teleop",
        robot_names=["Stretch"],
        fps=float(CONTROL_HZ),
        fps_int=CONTROL_HZ,
        sim_dt=1.0 / CONTROL_HZ,
        decimation=1,
        success=True,
        language={"task": {"instruction": task}, "scene": None, "narration_log": []},
        frames_obs=[{} for _ in range(T + 1)],
        frames_action=[{} for _ in range(T)],
        frames_collect=[{} for _ in range(T)],
        robot_state={"Stretch": {"policy_state": state}},
        privilege={},
        cameras={name: {"rgb": frames} for name, frames in cams.items()},
        actions=ActionLevels(robot_action=actions),
        terminated=np.zeros(T + 1, dtype=bool),
        truncated=np.zeros(T + 1, dtype=bool),
        collect_tick=np.arange(T + 1, dtype=np.int64),
        sim_info=None,
    )


def export(episodes, output: Path, split: str, scene_family: str, min_steps: int, codec=None, task=None, held_finger_rad=None):
    from magicsim.Collect.Record.recorders.lerobot_v21 import LerobotV21Recorder

    output.mkdir(parents=True, exist_ok=False)
    schema = teleop_schema()
    lerobot_cfg = {"extra_action_columns": False, "extra_info_columns": False, "narration_column": False, "next_done": False}
    if codec:
        lerobot_cfg["video_codec_pref"] = [codec]
    writer = LerobotV21Recorder(str(output / split), {"lerobot": lerobot_cfg}, lambda: schema, logging.getLogger("teleop_export"))
    writer.open()
    receipts, skipped, fingerprints = [], [], set()
    try:
        for d in episodes:
            if (d / "recording.json").exists():
                skipped.append({"episode": str(d), "reason": "unfinished (recording.json present)"})
                continue
            try:
                info, state, actions, time_s, cams, instruction = load_episode(d, task, held_finger_rad)
            except Exception as exc:  # noqa: BLE001
                skipped.append({"episode": str(d), "reason": f"{type(exc).__name__}: {exc}"})
                print(f"[teleop export] SKIP {d.name}: {exc}", flush=True)
                continue
            if len(actions) < min_steps:
                skipped.append({"episode": str(d), "reason": f"{len(actions)} steps < --min-steps {min_steps}"})
                continue
            digest = hashlib.sha256(state.tobytes() + actions.tobytes()).hexdigest()
            if digest in fingerprints:
                skipped.append({"episode": str(d), "reason": "duplicate state/action trajectory"})
                continue
            fingerprints.add(digest)
            index = len(receipts)
            bundle = bundle_for(index, d, state, actions, cams, instruction)
            schema.validate_against_bundle(bundle)
            writer.write_episode(bundle)
            receipts.append({
                "episode": str(d), "episode_index": index, "split": split, "scene_family": scene_family, "steps": int(len(actions)),
                "duration_s": float(time_s[-1]), "task": instruction, **info["_fixes"], "robot": info.get("robot"), "live": info.get("live"),
                "calibration_sha256": info.get("calibration_sha256"),
                "calibration_matches_simulator": info.get("calibration_sha256") == SIM_CALIBRATION_SHA256,
                "state_action_sha256": digest, "speed_scale": info.get("speed_scale"),
                # --guard sessions: the guard's overrides are part of the recorded action (guard.npz holds the operator's wanted command)
                "guard_mode": (info.get("guard") or {}).get("mode", "off"),
                "guard_override_ticks": (info.get("guard_episode") or {}).get("override_ticks"),
                "guard_retreat_ticks": (info.get("guard_episode") or {}).get("retreat_ticks"),
                "guard_min_person_d_m": (info.get("guard_episode") or {}).get("min_person_d_m"),
            })
            ge = info.get("guard_episode") or {}
            print(f"[teleop export] {index:4d} {d.name}: {len(actions)} steps, {time_s[-1]:.1f} s, {instruction!r}, "
                  f"fingers raised to {info['_fixes']['held_finger_rad']} on {info['_fixes']['finger_ticks_raised']} ticks"
                  + (f", guard override on {ge['override_ticks']} ticks ({ge['retreat_ticks']} retreat)" if ge else ""), flush=True)
    finally:
        writer.close()
    summary = {"format": EPISODE_FORMAT, "contract": CONTRACT, "output": str(output), "split": split,
               "episodes": receipts, "skipped": skipped, "total_steps": int(sum(r["steps"] for r in receipts))}
    (output / "teleop_export_receipts.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", help="episode directories or roots to search")
    p.add_argument("--output", required=True, help="new export directory (<output>/<split>/ holds the LeRobot dataset)")
    p.add_argument("--split", default="train", choices=("train", "validation", "test"))
    p.add_argument("--scene-family", default="real_teleop", help="recorded in the receipts (the merge keeps families inside one split)")
    p.add_argument("--min-steps", type=int, default=10)
    p.add_argument("--task", default=None, help="instruction for every episode (default: the recorded one, short pick-ups expanded)")
    p.add_argument("--held-finger-rad", type=float, default=None,
                   help="finger reading floor while holding (default: HELD_FINGER_RAD for the noun; 0 = leave as recorded)")
    p.add_argument("--codec", default=None, help="video codec override (e.g. libx264); default = the writer's preference")
    args = p.parse_args(argv)
    episodes = find_episodes(args.paths)
    if not episodes:
        raise SystemExit("no episode.json found")
    print(f"[teleop export] {len(episodes)} episode(s) -> {args.output}/{args.split}", flush=True)
    summary = export(episodes, Path(args.output).expanduser().resolve(), args.split, args.scene_family, args.min_steps, args.codec,
                     args.task, args.held_finger_rad)
    print(f"[teleop export] wrote {len(summary['episodes'])} episodes, {summary['total_steps']} steps; skipped {len(summary['skipped'])}", flush=True)
    for s in summary["skipped"]:
        print(f"    skipped {s['episode']}: {s['reason']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
