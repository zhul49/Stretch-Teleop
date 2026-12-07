"""Quest teleop of the real Stretch (scripts/teleop): the stick mapping, the episode recorder and
the offline converter into the LeRobot export the pi0.5 pipeline trains on."""

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TELEOP = ROOT / "stretch_teleop/stretch_quest_teleop.py"
EXPORT = ROOT / "tools/hri_teleop_export.py"


def load(path, name):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def teleop():
    return load(TELEOP, "stretch_quest_teleop")


def quest(teleop, now, left=None, right=None, head_yaw=0.0):
    """A QuestState like quest_link parses it: kwargs per hand = stick (x right, y up), trigger, grip, pressed, pos, quat."""
    import math

    from quest_link import Hand, QuestState

    def hand(spec):
        if spec is None:
            return None
        pose = np.array([*spec.get("pos", (0.2, 1.0, -0.3)), *spec.get("quat", (0, 0, 0, 1.0))], dtype=float)
        return Hand(pose=pose, stick=tuple(spec.get("stick", (0.0, 0.0))),
                    trigger=spec.get("trigger", 0.0), grip=spec.get("grip", 0.0), pressed=frozenset(spec.get("pressed", ())))

    head = np.array([0, 1.6, 0, 0, math.sin(head_yaw / 2), 0, math.cos(head_yaw / 2)])
    return QuestState(seq=0, rx_time=now, head=head, left=hand(left), right=hand(right))


def test_contract_limits_match_the_policy_contract(teleop):
    pytest.importorskip("magicsim", reason="needs the MagicSim package (policy contract)")
    from magicsim.HRI.policy.policy_contract import ACTION_HIGH, ACTION_LOW, ACTION_NAMES, STATE_NAMES

    assert tuple(teleop.ACTION_NAMES) == tuple(ACTION_NAMES) and tuple(teleop.STATE_NAMES) == tuple(STATE_NAMES)
    assert np.allclose(teleop.LOW, ACTION_LOW) and np.allclose(teleop.HIGH, ACTION_HIGH)


def test_deadman_released_holds_everything(teleop):
    m = teleop.Mapper()
    m.sync(np.array([0.7, 0.1, 0.3, -0.6, -0.2, -0.11, 0, 0.32, 0.32, 0, 0]))
    out = m.update(quest(teleop, 10.0, left={"stick": (1.0, 1.0)}, right={"stick": (1.0, 1.0)}), 10.0)
    assert not out.deadman and np.all(out.action[:4] == 0)
    assert out.action[4] == pytest.approx(-0.2) and out.action[5] == pytest.approx(0.3) and out.action[7] == pytest.approx(-0.11)
    assert out.action[6] == 0.0  # fingers open -> gripper open


def test_sticks_are_contract_velocities(teleop):
    m = teleop.Mapper()
    m.sync(np.zeros(11))
    out = m.update(quest(teleop, 1.0, left={"grip": 1.0, "stick": (-1.0, 1.0)}, right={"stick": (1.0, 1.0)}), 1.0)
    assert out.deadman
    assert out.action[0] == pytest.approx(0.22) and out.action[1] == pytest.approx(0.45)     # forward, stick left = +yaw
    assert out.action[2] == pytest.approx(0.16) and out.action[3] == pytest.approx(0.18)     # lift up, arm out
    half = m.update(quest(teleop, 1.1, left={"trigger": 1.0, "stick": (0.0, 0.5)}), 1.1)      # trigger works as the deadman too
    assert 0 < half.action[0] < 0.11                                                          # quadratic curve: fine control
    assert np.all(half.action[1:4] == 0)
    assert np.all(out.action >= teleop.LOW) and np.all(out.action <= teleop.HIGH)


def test_right_grip_moves_the_wrist_targets_only(teleop):
    m = teleop.Mapper()
    m.sync(np.zeros(11))
    for k in range(10):
        out = m.update(quest(teleop, k * 0.1, left={"grip": 1.0}, right={"grip": 1.0, "stick": (1.0, 1.0)}), k * 0.1)
        assert out.action[2] == 0 and out.action[3] == 0
    assert out.action[4] == pytest.approx(-0.8, abs=1e-6)        # stick right -> yaw negative, 0.8 rad/s * 1 s
    assert out.action[7] == pytest.approx(0.56)                  # pitch clipped at the contract's upper limit
    for k in range(100):
        out = m.update(quest(teleop, 2 + k * 0.1, left={"grip": 1.0}, right={"grip": 1.0, "stick": (1.0, 0.0)}), 2 + k * 0.1)
    assert out.action[4] == pytest.approx(teleop.WRIST_YAW_RANGE[0])


def test_trigger_toggles_the_gripper(teleop):
    m = teleop.Mapper(gripper_mode="toggle")
    m.sync(np.array([0, 0, 0, -0.6, 0, 0, 0, 0.32, 0.32, 0, 0]))
    a = m.update(quest(teleop, 1.0, left={}, right={"trigger": 1.0}), 1.0)
    assert a.action[6] == 1.0 and "gripper_closed" in a.events
    b = m.update(quest(teleop, 1.1, left={}, right={"trigger": 1.0}), 1.1)      # still held: no second toggle
    assert b.action[6] == 1.0 and not b.events
    c = m.update(quest(teleop, 1.2, left={}, right={"trigger": 0.0}), 1.2)
    d = m.update(quest(teleop, 1.3, left={}, right={"trigger": 1.0}), 1.3)
    assert c.action[6] == 1.0 and d.action[6] == 0.0 and "gripper_open" in d.events


def test_gripper_closed_only_while_the_trigger_is_held(teleop):
    m = teleop.Mapper()
    m.sync(np.array([0, 0, 0, -0.6, 0, 0, 0, 0.32, 0.32, 0, 0]))
    a = m.update(quest(teleop, 1.0, left={}, right={"trigger": 1.0}), 1.0)
    assert a.action[6] == 1.0 and a.events == ("gripper_closed",)
    b = m.update(quest(teleop, 1.1, left={}, right={"trigger": 0.4}), 1.1)      # eased off a little: still closed
    assert b.action[6] == 1.0 and not b.events
    c = m.update(quest(teleop, 1.2, left={}, right=None), 1.2)                  # right controller lost: keeps it
    assert c.action[6] == 1.0
    assert m.update(None, 2.0).action[6] == 1.0                                 # Quest silent: keeps it
    d = m.update(quest(teleop, 2.1, left={}, right={"trigger": 0.0}), 2.1)      # let go: opens
    assert d.action[6] == 0.0 and d.events == ("gripper_open",)


def test_x_starts_y_stops_and_y_hold_discards(teleop):
    m = teleop.Mapper(gripper_mode="toggle")       # zeros = fingers closed: hold mode would add a "gripper_open"
    m.sync(np.zeros(11))
    assert m.update(quest(teleop, 0.0, left={"pressed": ("X",)}), 0.0).events == ("record_start",)
    assert m.update(quest(teleop, 0.1, left={"pressed": ("X",)}), 0.1).events == ()          # held: once
    assert m.update(quest(teleop, 0.3, left={}), 0.3).events == ()
    assert m.update(quest(teleop, 1.0, left={"pressed": ("Y",)}), 1.0).events == ()
    assert m.update(quest(teleop, 1.2, left={}), 1.2).events == ("record_stop",)
    assert m.update(quest(teleop, 2.0, left={"pressed": ("Y",)}), 2.0).events == ()
    assert m.update(quest(teleop, 2.5, left={"pressed": ("Y",)}), 2.5).events == ()
    assert m.update(quest(teleop, 3.05, left={"pressed": ("Y",)}), 3.05).events == ("discard",)
    assert m.update(quest(teleop, 3.3, left={}), 3.3).events == ()                           # the release after a hold does nothing
    assert m.update(quest(teleop, 4.0, left={}, right={"pressed": ("A",)}), 4.0).events == ("start_pose",)
    assert m.update(quest(teleop, 5.0, left={"pressed": ("stick",)}), 5.0).events == ("head_centre",)


def test_start_pose_points_the_head_ahead_then_it_follows(teleop):
    m = teleop.Mapper()
    m.update(quest(teleop, 0.0, left={}, head_yaw=0.0), 0.0)
    assert m.update(quest(teleop, 0.1, left={}, head_yaw=0.8), 0.1).action[5] == pytest.approx(0.8)    # looking left
    m.sync(np.array([0, 0, 0.0, -0.6, 0, 0, 0, 0.32, 0.32, 0, 0]))           # A: the start pose put the head at 0
    m.centre_head(quest(teleop, 0.2, left={}, head_yaw=0.8))
    assert m.update(quest(teleop, 0.3, left={}, head_yaw=0.8), 0.3).action[5] == pytest.approx(0.0)    # ahead, no jump back
    assert m.update(quest(teleop, 0.4, left={}, head_yaw=1.0), 0.4).action[5] == pytest.approx(0.2)    # then follows the head


def test_head_lock_undoes_base_turns(teleop):
    m = teleop.Mapper()
    m.sync(np.array([0, 0, 0.3, -0.6, 0, 0, 0, 0.32, 0.32, 0, 0]))
    assert m.update(quest(teleop, 0.0, left={}), 0.0, base_yaw=6.2).action[5] == pytest.approx(0.3)
    turned = m.update(quest(teleop, 0.1, left={}), 0.1, base_yaw=0.2)               # base 0.28 rad left (odometry wraps at 2 pi)
    assert turned.action[5] == pytest.approx(0.3 - (0.2 + 2 * np.pi - 6.2))
    look = m.update(quest(teleop, 0.2, left={}, head_yaw=0.1), 0.2, base_yaw=0.2)   # the headset still adds on top
    assert look.action[5] == pytest.approx(turned.action[5] + 0.1)
    assert m.update(None, 5.0, base_yaw=0.7).action[5] == pytest.approx(look.action[5] - 0.5)   # Quest silent: still locked
    m.update(quest(teleop, 5.1, left={"pressed": ("stick",)}, head_yaw=0.1), 5.1, base_yaw=0.7)  # recentre: straight ahead again
    assert m.update(quest(teleop, 5.2, left={}, head_yaw=0.1), 5.2, base_yaw=0.7).action[5] == pytest.approx(0.0)
    off = teleop.Mapper(head_lock=False)
    off.sync(np.zeros(11))
    off.update(quest(teleop, 0.0, left={}), 0.0, base_yaw=0.0)
    assert off.update(quest(teleop, 0.1, left={}), 0.1, base_yaw=1.0).action[5] == pytest.approx(0.0)


def test_head_pan_follows_the_headset_from_where_follow_started(teleop):
    m = teleop.Mapper(head_follow=False)
    m.sync(np.array([0, 0, 0.2, -0.6, 0, 0, 0, 0.32, 0.32, 0, 0]))
    out = m.update(quest(teleop, 0.0, left={}, right={}, head_yaw=1.0), 0.0)
    assert out.action[5] == pytest.approx(0.2)                                     # off: headset ignored
    on = m.update(quest(teleop, 0.1, left={}, right={"pressed": ("B",)}, head_yaw=1.0), 0.1)
    assert "head_follow_on" in on.events and on.action[5] == pytest.approx(0.2)    # no jump when switched on
    left = m.update(quest(teleop, 0.2, left={}, right={}, head_yaw=1.5), 0.2)
    assert left.action[5] == pytest.approx(0.7)                                    # looked 0.5 rad further left
    far = m.update(quest(teleop, 0.3, left={}, right={}, head_yaw=-1.5), 0.3)
    assert far.action[5] == pytest.approx(teleop.HEAD_PAN_RANGE[0])                # clipped to the contract range
    centred = m.update(quest(teleop, 0.4, left={"pressed": ("stick",)}, right={}, head_yaw=-1.5), 0.4)
    assert centred.action[5] == 0.0 and "head_centre" in centred.events
    off = m.update(quest(teleop, 0.5, left={}, right={"pressed": ("B",)}, head_yaw=0.0), 0.5)
    assert "head_follow_off" in off.events and off.action[5] == 0.0


def test_silent_quest_zeroes_velocities_and_resets_edges(teleop):
    m = teleop.Mapper(timeout_s=0.3)
    m.sync(np.zeros(11))
    m.update(quest(teleop, 0.0, left={"grip": 1.0, "stick": (0, 1.0), "pressed": ("Y",)}), 0.0)
    out = m.update(quest(teleop, 0.0, left={"grip": 1.0, "stick": (0, 1.0), "pressed": ("Y",)}), 0.5)
    assert not out.connected and np.all(out.action[:4] == 0) and out.events == ()
    assert m.update(None, 1.0).connected is False
    back = m.update(quest(teleop, 1.5, left={}), 1.5)
    assert back.connected and back.events == ()                                    # the stale Y press was dropped


def test_head_yaw_convention(teleop):
    import math

    assert teleop.head_yaw([0, 0, 0, 0, 0, 0, 1]) == pytest.approx(0.0)
    left90 = [0, 0, 0, 0, math.sin(math.pi / 4), 0, math.cos(math.pi / 4)]
    assert teleop.head_yaw(left90) == pytest.approx(math.pi / 2)


def test_start_pose_check(teleop):
    ok = np.array([0.72, 0.12, 0.0, -0.6, 0.0, -0.11, 0, 0.25, 0.25, 0, 0])
    assert teleop.at_start_pose(ok, 0.72, 0.12) is None
    low = ok.copy(); low[0] = 0.6
    assert "lift" in teleop.at_start_pose(low, 0.72, 0.12)
    turned = ok.copy(); turned[2] = -1.3                                   # head pan is not gated (it follows the headset)
    assert teleop.at_start_pose(turned, 0.72, 0.12) is None
    closed = ok.copy(); closed[7:9] = 0.0
    assert "gripper" in teleop.at_start_pose(closed, 0.72, 0.12)


def write_episode(teleop, tmp_path, task, steps):
    cv2 = pytest.importorskip("cv2")  # noqa: F841
    writer = teleop.JpegWriter(90)
    rec = teleop.EpisodeRecorder(tmp_path / "data", task, {"robot": "test", "live": True, "calibration_sha256": "x", "speed_scale": 1.0}, writer)
    body = teleop.FakeBody()
    head, wrist = teleop.FakeCamera((1280, 720, 3), fps=1000), teleop.FakeCamera((480, 640, 3), fps=1000)
    rec.start(time.time())
    t = 100.0
    for k in range(steps):
        a = np.array([0.1, 0.0, 0.05, 0.0, 0.0, 0.0, float(k >= steps // 2), -0.11])
        rec.tick(body.state(), {"head_cam": head.read(), "wrist_cam": wrist.read()}, t + 0.1 * k, a, teleop.quest_row(None))
        body.apply(a)
    return rec.stop(True, body.state(), {"head_cam": head.read(), "wrist_cam": wrist.read()}, t + 0.1 * steps, teleop.quest_row(None))


def test_recorder_writes_the_episode_layout(teleop, tmp_path):
    d = write_episode(teleop, tmp_path, "Pick up the apple on the desk and hold it after retracting.", 6)
    assert d.parent.name == "pick_up_the_apple_on_the_desk_and_hold_it_after_retracting" and d.name.endswith("_ep001")
    info = json.loads((d / "episode.json").read_text())
    assert info["format"] == "stretch_teleop_episode_v1" and info["steps"] == 6 and info["observations"] == 7
    assert np.load(d / "state.npy").shape == (7, 11) and np.load(d / "actions.npy").shape == (6, 8)
    assert np.load(d / "time_s.npy").shape == (7,) and np.load(d / "time_s.npy")[0] == 0.0
    assert len(list((d / "head_cam").glob("*.jpg"))) == 7 and len(list((d / "wrist_cam").glob("*.jpg"))) == 7
    assert not (d / "recording.json").exists()
    q = np.load(d / "quest.npz")
    assert q["rows"].shape == (7, 43) and len(q["columns"]) == 43
    # a second episode of the same task gets the next number; a discarded one leaves nothing behind
    writer = teleop.JpegWriter(90)
    rec = teleop.EpisodeRecorder(tmp_path / "data", "Pick up the apple on the desk and hold it after retracting.", {}, writer)
    d2 = rec.start(time.time())
    assert d2.name.endswith("_ep002") and (d2 / "recording.json").exists()
    assert rec.stop(False) is None and not d2.exists()


def test_export_matches_the_simulator_feature_layout(teleop, tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("magicsim", reason="the LeRobot exporter needs the MagicSim package")
    export = load(EXPORT, "hri_teleop_export")
    d = write_episode(teleop, tmp_path, "Pick up the apple on the desk and hold it after retracting.", 8)
    out = tmp_path / "export"
    summary = export.export([d], out, "train", "real_teleop", min_steps=5)
    assert len(summary["episodes"]) == 1 and summary["episodes"][0]["steps"] == 8 and summary["skipped"] == []
    info = json.loads((out / "train/meta/info.json").read_text())
    feats = info["features"]
    assert info["fps"] == 10 and info["robot_type"] == "Stretch" and info["total_episodes"] == 1 and info["total_frames"] == 8
    assert feats["action"]["shape"] == [8] and feats["action"]["names"] == list(teleop.ACTION_NAMES)
    assert feats["observation.state"]["shape"] == [11] and feats["observation.state"]["names"] == list(teleop.STATE_NAMES)
    assert feats["observation.images.head_cam"]["shape"] == [1280, 720, 3] and feats["observation.images.wrist_cam"]["shape"] == [480, 640, 3]
    for key in ("action_is_hold", "next.truncated", "sim_step_idx", "timestamp", "frame_index", "episode_index", "index", "task_index"):
        assert key in feats, key
    assert "action.command" not in feats and "narration" not in feats and "next.done" not in feats
    tasks = [json.loads(line) for line in (out / "train/meta/tasks.jsonl").read_text().splitlines()]
    assert tasks == [{"task_index": 0, "task": "Pick up the apple on the desk and hold it after retracting."}]
    assert (out / "train/videos/chunk-000/observation.images.head_cam/episode_000000.mp4").exists()
    import pyarrow.parquet as pq

    table = pq.read_table(out / "train/data/chunk-000/episode_000000.parquet")
    assert table.num_rows == 8
    actions = np.stack(table["action"].to_numpy(zero_copy_only=False))
    assert actions.shape == (8, 8) and actions[0, 6] == 0.0 and actions[-1, 6] == 1.0
    receipts = json.loads((out / "teleop_export_receipts.json").read_text())
    assert receipts["episodes"][0]["calibration_matches_simulator"] is False


def test_export_uses_the_simulator_sentence_and_held_finger_reading():
    pytest.importorskip("magicsim", reason="the LeRobot exporter needs the MagicSim package")
    export = load(EXPORT, "hri_teleop_export")
    full = "Pick up the apple on the desk and hold it after retracting."
    assert export.sim_instruction("pick up the apple") == full and export.sim_instruction(full) == full
    assert export.sim_instruction("Pick up the medicine bottle.") == "Pick up the medicine bottle on the desk and hold it after retracting."
    assert export.sim_instruction("pick up the apple", "Drive to the red marker and park.") == "Drive to the red marker and park."
    assert export.held_finger_floor(full) == 0.15 and export.held_finger_floor(full, 0.0) is None
    assert export.held_finger_floor("Drive to the red marker and park.") is None
    # real fingers close to ~0.01 around the apple: raised to 0.15 while closed, untouched before, no dip after release
    fingers = np.array([0.32, 0.32, 0.20, 0.05, 0.01, 0.01, 0.05, 0.20, 0.32])
    state = np.zeros((9, 11), np.float32)
    state[:, 7] = state[:, 8] = fingers
    actions = np.zeros((8, 8), np.float32)
    actions[1:5, 6] = 1.0                                          # close at action 1, open again at action 5
    out, raised = export.raise_held_fingers(state, actions, 0.15)
    assert np.allclose(out[:, 7], [0.32, 0.32, 0.20, 0.15, 0.15, 0.15, 0.15, 0.20, 0.32]) and np.array_equal(out[:, 7], out[:, 8])
    assert raised == 4 and np.array_equal(export.raise_held_fingers(state, actions, None)[0], state)


def test_export_leaves_detector_episodes_as_recorded(teleop, tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("magicsim", reason="the LeRobot exporter needs the MagicSim package")
    export = load(EXPORT, "hri_teleop_export")
    d = write_episode(teleop, tmp_path, "pick up the apple", 8)               # FakeBody fingers close to ~0: a miss
    info = json.loads((d / "episode.json").read_text())
    (d / "episode.json").write_text(json.dumps({**info, "held_finger_detector": 0.15}))
    _, state, _, _, _, task = export.load_episode(d)
    assert task == "Pick up the apple on the desk and hold it after retracting."
    assert np.array_equal(state, np.load(d / "state.npy"))                    # not floored: the robot already decided
    _, forced, _, _, _, _ = export.load_episode(d, held_finger_rad=0.15)      # an explicit value still applies
    assert forced[-1, 7] == pytest.approx(0.15)


def test_export_skips_unfinished_and_short_episodes(teleop, tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("magicsim", reason="the LeRobot exporter needs the MagicSim package")
    export = load(EXPORT, "hri_teleop_export")
    good = write_episode(teleop, tmp_path, "Pick up the apple on the desk and hold it after retracting.", 12)
    short = write_episode(teleop, tmp_path, "Pick up the apple on the desk and hold it after retracting.", 3)
    open_ep = tmp_path / "data" / "x" / "20260101_000000_ep001"
    open_ep.mkdir(parents=True)
    (open_ep / "episode.json").write_text("{}")
    (open_ep / "recording.json").write_text("{}")
    found = export.find_episodes([tmp_path / "data"])
    assert set(found) == {good, short, open_ep}
    summary = export.export(found, tmp_path / "export2", "train", "real_teleop", min_steps=5)
    assert [e["episode"] for e in summary["episodes"]] == [str(good)]
    reasons = {s["episode"]: s["reason"] for s in summary["skipped"]}
    assert "unfinished" in reasons[str(open_ep)] and "min-steps" in reasons[str(short)]


def test_right_controller_works_while_the_left_is_asleep(teleop):
    m = teleop.Mapper()
    m.sync(np.array([0, 0, 0, -0.6, 0, 0, 0, 0.32, 0.32, 0, 0]))
    out = m.update(quest(teleop, 1.0, left=None, right={"pressed": ("A",), "stick": (1.0, 1.0)}), 1.0)
    assert out.connected and not out.deadman and out.events == ("start_pose",)
    assert np.all(out.action[:4] == 0) and "not tracked" in out.note
    assert m.update(quest(teleop, 1.1, left=None, right={"trigger": 1.0}), 1.1).events == ("gripper_closed",)
    back = m.update(quest(teleop, 1.2, left={"grip": 1.0, "stick": (0.0, 1.0)}, right={"trigger": 1.0}), 1.2)
    assert back.deadman and back.action[0] == pytest.approx(0.22) and back.events == ()


def test_y_bounce_within_half_a_second_is_one_tap(teleop):
    m = teleop.Mapper()
    m.sync(np.zeros(11))
    m.update(quest(teleop, 0.0, left={"pressed": ("Y",)}), 0.0)
    assert m.update(quest(teleop, 0.3, left={}), 0.3).events == ("record_stop",)
    m.update(quest(teleop, 0.4, left={"pressed": ("Y",)}), 0.4)             # bounce / double tap 0.1 s later
    assert m.update(quest(teleop, 0.5, left={}), 0.5).events == ()
    m.update(quest(teleop, 2.0, left={"pressed": ("Y",)}), 2.0)             # a real second tap later counts
    assert m.update(quest(teleop, 2.3, left={}), 2.3).events == ("record_stop",)
    assert m.update(quest(teleop, 3.0, left={"pressed": ("X",)}), 3.0).events == ("record_start",)
    assert m.update(quest(teleop, 3.1, left={}), 3.1).events == ()
    assert m.update(quest(teleop, 3.2, left={"pressed": ("X",)}), 3.2).events == ()        # X bounce ignored too


def test_wrist_roll_only_with_the_flag(teleop):
    m = teleop.Mapper()
    m.sync(np.zeros(11))
    out = m.update(quest(teleop, 0.0, left={"grip": 1.0, "stick": (1.0, 0.0)}, right={"grip": 1.0}), 0.0)
    assert out.roll is None and out.action[1] == pytest.approx(-0.45)          # contract: left stick still turns the base
    m = teleop.Mapper(roll_enabled=True)
    m.sync(np.array([0, 0, 0, -0.6, 0, 0, 0.2, 0.32, 0.32, 0, 0]))
    assert m.update(quest(teleop, 0.0, left={"grip": 1.0}), 0.0).roll == pytest.approx(0.2)   # synced from the measured roll
    for k in range(10):
        out = m.update(quest(teleop, 0.1 * k, left={"grip": 1.0, "stick": (1.0, 0.0)}, right={"grip": 1.0}), 0.1 * k)
        assert out.action[0] == 0 and out.action[1] == 0                      # base stops while rolling
    assert out.roll == pytest.approx(0.2 + 0.8, abs=1e-6)


def test_right_grip_alone_steers_the_wrist(teleop):
    m = teleop.Mapper()
    m.sync(np.zeros(11))
    for k in range(10):
        out = m.update(quest(teleop, 0.1 * k, left={}, right={"grip": 1.0, "stick": (-1.0, 0.0)}), 0.1 * k)
    assert not out.deadman and np.all(out.action[:4] == 0) and out.action[4] == pytest.approx(0.8, abs=1e-6)
    both = m.update(quest(teleop, 2.0, left={"grip": 1.0, "stick": (0.0, 1.0)}, right={"grip": 1.0, "stick": (0.0, 1.0)}), 2.0)
    assert both.deadman and both.action[0] == pytest.approx(0.22) and both.action[2] == 0   # base drives, lift stays (stick is the wrist)


def test_head_follow_is_on_from_the_first_frame(teleop):
    m = teleop.Mapper()
    m.sync(np.array([0, 0, -1.47, -0.6, 0, 0, 0, 0.32, 0.32, 0, 0]))
    first = m.update(quest(teleop, 0.0, left={}, right={}, head_yaw=0.3), 0.0)
    assert first.action[5] == pytest.approx(-1.47)                     # the first pose is the reference: no jump
    assert m.update(quest(teleop, 0.1, left={}, right={}, head_yaw=0.8), 0.1).action[5] == pytest.approx(-0.97)
    centred = m.update(quest(teleop, 0.2, left={"pressed": ("stick",)}, right={}, head_yaw=0.8), 0.2)
    assert centred.action[5] == 0.0
    assert m.update(quest(teleop, 0.3, left={}, right={}, head_yaw=1.0), 0.3).action[5] == pytest.approx(0.2)


def test_head_follow_never_flips_when_turning_around(teleop):
    import math

    m = teleop.Mapper()
    m.sync(np.zeros(11))
    m.update(quest(teleop, 0.0, left={}, right={}, head_yaw=0.0), 0.0)
    pans = []
    for k, yaw in enumerate(np.linspace(0.0, 2 * math.pi, 73)):                # a full turn to the left, 5 deg per tick
        pans.append(m.update(quest(teleop, 0.1 * (k + 1), left={}, right={}, head_yaw=float(yaw)), 0.1 * (k + 1)).action[5])
    pans = np.array(pans)
    assert np.all(np.abs(np.diff(pans)) < 0.2)                                 # no jump anywhere, including past 180 deg
    assert pans[36] == pytest.approx(teleop.HEAD_PAN_RANGE[1]) and pans[-1] == pytest.approx(teleop.HEAD_PAN_RANGE[1])
    back = m.update(quest(teleop, 10.0, left={}, right={}, head_yaw=0.3), 10.0).action[5]   # unwinding: 2*pi+0.3 stays clipped
    assert back == pytest.approx(teleop.HEAD_PAN_RANGE[1])
    m.update(quest(teleop, 10.1, left={"pressed": ("stick",)}, right={}, head_yaw=0.3), 10.1)  # stick click: reference here, pan 0
    assert m.update(quest(teleop, 10.2, left={}, right={}, head_yaw=0.6), 10.2).action[5] == pytest.approx(0.3)


def test_record_start_centres_the_head_on_the_gaze(teleop):
    m = teleop.Mapper()
    m.sync(np.zeros(11))
    m.update(quest(teleop, 0.0, left={}, right={}, head_yaw=0.0), 0.0)
    assert m.update(quest(teleop, 0.1, left={}, right={}, head_yaw=-1.0), 0.1).action[5] == pytest.approx(-1.0)
    st = quest(teleop, 0.2, left={}, right={}, head_yaw=-1.0)
    m.centre_head(st)
    assert m.update(st, 0.2).action[5] == pytest.approx(0.0)              # looking the same way = robot head straight
    assert m.update(quest(teleop, 0.3, left={}, right={}, head_yaw=-0.5), 0.3).action[5] == pytest.approx(0.5)


def quat_y(a):
    import math
    return (0.0, math.sin(a / 2), 0.0, math.cos(a / 2))


def quat_x(a):
    import math
    return (math.sin(a / 2), 0.0, 0.0, math.cos(a / 2))


def test_clutch_follows_the_hand_in_the_facing_frame(teleop):
    import math

    m = teleop.Mapper(arm_mode="clutch")
    state = np.array([0.7, 0.1, 0, -0.6, 0, -0.1, 0, 0.32, 0.32, 0, 0])
    m.sync(state)
    p0 = (0.2, 1.0, -0.3)
    # facing the desk, turned left by 90 deg: my forward is the world -x direction, my right is the world -z direction
    yaw = math.pi / 2
    first = m.update(quest(teleop, 0.0, left={}, right={"grip": 1.0, "pos": p0}, head_yaw=yaw), 0.0, state=state)
    assert "clutch_on" in first.events and np.all(first.action[:4] == 0) and first.deadman
    up = m.update(quest(teleop, 0.1, left={}, right={"grip": 1.0, "pos": (0.2, 1.1, -0.3)}, head_yaw=yaw), 0.1, state=state)
    assert up.action[2] == pytest.approx(0.16) and up.action[3] == 0            # 10 cm up -> lift at the cap
    near = m.update(quest(teleop, 0.2, left={}, right={"grip": 1.0, "pos": (0.2, 1.02, -0.3)}, head_yaw=yaw), 0.2, state=state)
    assert near.action[2] == pytest.approx(0.08)                                # 2 cm -> k_pos * 0.02
    fwd = m.update(quest(teleop, 0.3, left={}, right={"grip": 1.0, "pos": (0.05, 1.0, -0.3)}, head_yaw=yaw), 0.3, state=state)
    assert fwd.action[3] == pytest.approx(0.18) and fwd.action[2] == 0         # 15 cm forward (world -x) -> arm out at the cap
    back = m.update(quest(teleop, 0.35, left={}, right={"grip": 1.0, "pos": (0.22, 1.0, -0.3)}, head_yaw=yaw), 0.35, state=state)
    # 2 cm back -> retract, at the speed the arm (0.14 m/s2) can still brake from in 2 cm (2026-11-27; was k_pos * 0.02 = 0.08)
    assert back.action[3] == pytest.approx(-(2 * 0.8 * 0.14 * 0.02) ** 0.5)
    left_nogrip = m.update(quest(teleop, 0.4, left={}, right={"grip": 1.0, "pos": (0.2, 1.0, -0.15)}, head_yaw=yaw), 0.4, state=state)
    assert left_nogrip.action[0] == 0                                           # base motion needs the left grip
    left = m.update(quest(teleop, 0.5, left={"grip": 1.0}, right={"grip": 1.0, "pos": (0.2, 1.0, -0.15)}, head_yaw=yaw), 0.5, state=state)
    assert left.action[0] == pytest.approx(0.22)                                # 15 cm to my left (world +z) -> robot forward at the cap
    right = m.update(quest(teleop, 0.6, left={"grip": 1.0}, right={"grip": 1.0, "pos": (0.2, 1.0, -0.4)}, head_yaw=yaw), 0.6, state=state)
    assert right.action[0] == pytest.approx(-0.11)                              # 10 cm to my right -> robot back, half way
    off = m.update(quest(teleop, 0.7, left={}, right={"grip": 0.0, "pos": (0.1, 1.2, -0.3)}, head_yaw=yaw), 0.7, state=state)
    assert "clutch_off" in off.events and np.all(off.action[:4] == 0)


def test_clutch_stick_wins_over_the_hand_creep(teleop):
    import math

    m = teleop.Mapper(arm_mode="clutch")
    state = np.array([0.7, 0.1, 0, -0.6, 0, -0.1, 0, 0.32, 0.32, 0, 0])
    m.sync(state)
    yaw = math.pi / 2
    far_right, home = (0.2, 1.0, -0.5), (0.2, 1.0, -0.3)                         # 20 cm to my right = full reverse creep
    m.update(quest(teleop, 0.0, left={}, right={"grip": 1.0, "pos": home}, head_yaw=yaw), 0.0, state=state)
    creep = m.update(quest(teleop, 0.1, left={"grip": 1.0}, right={"grip": 1.0, "pos": far_right}, head_yaw=yaw), 0.1, state=state)
    assert creep.action[0] == pytest.approx(-0.22)                              # no stick: the hand creeps the base
    push = m.update(quest(teleop, 0.2, left={"grip": 1.0, "stick": (0.0, 1.0)}, right={"grip": 1.0, "pos": far_right}, head_yaw=yaw), 0.2, state=state)
    assert push.action[0] == pytest.approx(0.22)                                # stick forward wins (it used to cancel to 0)
    let_go = m.update(quest(teleop, 0.3, left={"grip": 1.0}, right={"grip": 1.0, "pos": far_right}, head_yaw=yaw), 0.3, state=state)
    assert let_go.action[0] == 0                                                # ... and letting go does not reverse
    turn = m.update(quest(teleop, 0.4, left={"grip": 1.0, "stick": (1.0, 0.0)}, right={"grip": 1.0, "pos": far_right}, head_yaw=yaw), 0.4, state=state)
    assert turn.action[0] == 0 and turn.action[1] == pytest.approx(-0.45)       # a turn is not pushed along by the hand
    m.update(quest(teleop, 0.5, left={"grip": 1.0}, right={"grip": 1.0, "pos": home}, head_yaw=yaw), 0.5, state=state)
    again = m.update(quest(teleop, 0.6, left={"grip": 1.0}, right={"grip": 1.0, "pos": far_right}, head_yaw=yaw), 0.6, state=state)
    assert again.action[0] == pytest.approx(-0.22)                              # back through the dead zone: the creep is on again


def test_clutch_rotation_offsets_the_wrist(teleop):
    import math

    m = teleop.Mapper(arm_mode="clutch")
    state = np.array([0.7, 0.1, 0, -0.6, 0.2, -0.1, 0, 0.32, 0.32, 0, 0])
    m.sync(state)
    m.update(quest(teleop, 0.0, left={}, right={"grip": 1.0}), 0.0, state=state)
    turned = m.update(quest(teleop, 0.1, left={}, right={"grip": 1.0, "quat": quat_y(0.3)}), 0.1, state=state)
    assert turned.action[4] == pytest.approx(0.5, abs=1e-6) and turned.action[7] == pytest.approx(-0.1, abs=1e-6)
    tilted = m.update(quest(teleop, 0.2, left={}, right={"grip": 1.0, "quat": quat_x(0.25)}), 0.2, state=state)
    assert tilted.action[7] == pytest.approx(0.15, abs=1e-6) and tilted.action[4] == pytest.approx(0.2, abs=1e-6)
    m.update(quest(teleop, 0.3, left={}, right={"grip": 0.0}), 0.3, state=state)
    held = m.update(quest(teleop, 0.4, left={}, right={"grip": 0.0, "quat": quat_y(1.0)}), 0.4, state=state)
    assert held.action[4] == pytest.approx(0.2, abs=1e-6) and held.action[7] == pytest.approx(0.15, abs=1e-6)   # released: targets hold
    # the stick still works for lift / arm when not clutched
    stick = m.update(quest(teleop, 0.5, left={"grip": 1.0}, right={"stick": (0.0, 1.0)}), 0.5, state=state)
    assert stick.action[2] == pytest.approx(0.16)


# ---------------------------------------------------------------- depth safety guard inside the teleop (--guard)
GUARD = ROOT / "stretch_teleop/teleop_guard.py"


@pytest.fixture(scope="module")
def tguard():
    return load(GUARD, "teleop_guard")


def guard_config():
    return dict(base_stop_m=0.35, base_slow_m=0.9, person_stop_m=0.12, person_slow_m=0.35, retreat=True, base_locked=False,
                people_only=True)


def start_state(teleop):
    s = np.zeros(11, dtype=np.float32)
    s[0], s[1], s[3], s[5], s[7], s[8] = 0.72, 0.12, getattr(teleop, "HEAD_TILT_RAD", -0.6), -0.11, 0.32, 0.32
    return s


def wait_for_observation(eyes, timeout=2.0):
    t0 = time.monotonic()
    while eyes.guard._obs is None and time.monotonic() - t0 < timeout:
        time.sleep(0.02)
    assert eyes.guard._obs is not None


def test_guard_retracts_the_arm_from_a_hand_and_records_the_override(teleop, tguard):
    eyes = tguard.FakePerception(guard_config(), [(0.0, 100.0, "hand")])
    g = tguard.TeleopGuard(eyes, "on")
    state = start_state(teleop)
    eyes.send(dict(tguard.sys.modules["depth_guard"].joints_from_state(state), forward_m_s=0.0))
    wait_for_observation(eyes)
    wanted = np.array([0.0, 0.0, 0.0, 0.18, 0.0, 0.0, 0.0, -0.11])   # the operator pushes the arm out
    applied, info, events = g.limit(wanted, time.monotonic(), state)
    assert events == ["guard_on"] and info["mode"] == "retreat" and info["override"]
    assert applied[3] < 0.0 and "person_near_gripper" in info["reasons"]      # retracts instead of extending
    assert np.allclose(applied[4:], wanted[4:])                                 # wrist, head, gripper untouched
    assert info["text"].startswith("SAFETY RETREAT: person at the gripper")
    row = tguard.guard_row(info, wanted)
    assert row["override"] and np.allclose(row["safe"], applied) and np.allclose(row["wanted"], wanted)
    # a second tick in the same state is not a new event; a person this close blocks the blind start-pose move
    _, _, events = g.limit(wanted, time.monotonic(), state)
    assert events == [] and g.active
    assert "person" in g.blocks_start_pose(time.monotonic())
    assert g.summary()["override_ticks"] == 2 and g.summary()["retreat_ticks"] == 2 and g.summary()["min_person_d_m"] < 0.12
    eyes.close()


def test_guard_stops_the_base_for_a_person_ahead_and_clears_again(teleop, tguard):
    eyes = tguard.FakePerception(guard_config(), [(0.0, 0.6, "front")])
    g = tguard.TeleopGuard(eyes, "on")
    state = start_state(teleop)
    eyes.send(dict(tguard.sys.modules["depth_guard"].joints_from_state(state), forward_m_s=0.0))
    wait_for_observation(eyes)
    wanted = np.array([0.22, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.11])   # full speed ahead into the person
    applied, info, events = g.limit(wanted, time.monotonic(), state)
    assert events == ["guard_on"] and info["mode"] in ("stop", "retreat") and applied[0] <= 0.0
    assert "person at the base" in info["text"] and info["base_d"] is None     # people only: no depth corridor
    assert "from the base" in g.blocks_start_pose(time.monotonic())
    time.sleep(0.9)                                                     # the person has left the schedule
    applied, info, events = g.limit(wanted, time.monotonic(), state)
    assert events == ["guard_off"] and info["mode"] == "pass" and applied[0] == 0.22 and not g.active
    eyes.close()


def test_guard_people_only_ignores_a_wall_ahead_but_not_a_person(tguard):
    import depth_guard as dg                      # on sys.path since tguard was loaded
    joints = dict(dg.joints_from_state(start_state(tguard)), forward_m_s=0.0)
    wall = np.array([[0.2, y, z] for y in np.linspace(-0.3, 0.3, 7) for z in np.linspace(0.1, 1.2, 6)])  # 14 cm ahead
    cmd = np.array([0.22, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.6])
    for people_only, expected in ((True, "pass"), (False, "stop")):
        guard = dg.DepthGuard(dg.DepthGuardConfig(retreat=True, people_only=people_only))
        guard.set_observation({"t": 1.0, "base_d": 0.14, "base_seen": 1.0, "head_holes": 0.0, "person_points": np.zeros((0, 3)),
                               "person_cameras": [], "base_points": wall, "person_d": None, "base_closing": 0.0,
                               "person_closing": 0.0})
        safe, info = guard.limit(cmd, 1.0, joints)
        assert info["mode"] == expected, (people_only, info)
    # The same points as a person still stop the people-only guard (and send the base back).
    guard = dg.DepthGuard(dg.DepthGuardConfig(retreat=True, people_only=True))
    guard.set_observation({"t": 1.0, "base_d": None, "base_seen": 1.0, "head_holes": 0.0, "person_points": wall,
                           "person_cameras": ["head"], "base_points": np.zeros((0, 3)), "person_d": 0.5, "base_closing": 0.0,
                           "person_closing": 0.0})
    safe, info = guard.limit(cmd, 1.0, joints)
    assert info["mode"] in ("stop", "retreat") and safe[0] <= 0.0 and "person_near_base" in info["reasons"]


def test_guard_monitor_logs_but_never_changes_the_command(teleop, tguard):
    eyes = tguard.FakePerception(guard_config(), [(0.0, 100.0, "hand")])
    g = tguard.TeleopGuard(eyes, "monitor")
    state = start_state(teleop)
    eyes.send(dict(tguard.sys.modules["depth_guard"].joints_from_state(state), forward_m_s=0.0))
    wait_for_observation(eyes)
    wanted = np.array([0.0, 0.0, 0.0, 0.18, 0.0, 0.0, 0.0, -0.11])
    applied, info, events = g.limit(wanted, time.monotonic(), state)
    assert np.allclose(applied, wanted) and info["mode"] == "retreat" and not info["override"] and info["safe"][3] < 0
    assert g.summary()["override_ticks"] == 0 and g.summary()["retreat_ticks"] == 1
    assert g.meta("yolov8n-seg.pt", 0.6)["mode"] == "monitor" and g.meta()["config"]["retreat"] is True
    eyes.close()


def test_guard_stale_view_stops_forward_lift_and_extension(teleop, tguard):
    eyes = tguard.FakePerception(guard_config(), [])
    g = tguard.TeleopGuard(eyes, "on")
    state = start_state(teleop)
    wanted = np.array([0.1, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0, -0.11])
    applied, info, events = g.limit(wanted, time.monotonic(), state)      # no observation yet
    assert info["mode"] == "stop" and "stale_depth" in info["reasons"] and applied[0] == 0 and applied[2] == 0 and applied[3] == 0
    assert applied[1] == 0.2 and g.blocks_start_pose(time.monotonic()) == "no fresh depth view"
    eyes.close()


def test_recorder_saves_the_guard_arrays_and_summary(teleop, tguard, tmp_path):
    writer = teleop.JpegWriter(90)
    rec = teleop.EpisodeRecorder(tmp_path / "data", "pick up the apple", {"guard": {"mode": "on"}}, writer)
    rec.start(time.time())
    frames = {"head_cam": np.zeros((1280, 720, 3), np.uint8), "wrist_cam": np.zeros((480, 640, 3), np.uint8)}
    state = start_state(teleop)
    t0 = time.monotonic()
    for j in range(5):
        wanted = np.array([0.1, 0.0, 0.0, 0.18, 0.0, 0.0, 0.0, -0.11])
        info = {"mode": "retreat" if j in (2, 3) else "pass", "reasons": ["person_near_gripper"] if j in (2, 3) else [],
                "safe": [0.1, 0.0, 0.0, -0.05 if j in (2, 3) else 0.18, 0.0, 0.0, 0.0, -0.11], "override": j in (2, 3),
                "person_d": 0.08 if j in (2, 3) else None, "base_d": 1.2}
        applied = np.array(info["safe"]) if info["override"] else wanted
        rec.tick(state, frames, t0 + 0.1 * j, applied, teleop.quest_row(None), guard=tguard.guard_row(info, wanted))
    d = rec.stop(True, state, frames, t0 + 0.5, teleop.quest_row(None))
    g = np.load(d / "guard.npz")
    assert g["wanted"].shape == (5, 8) and g["safe"].shape == (5, 8) and g["override"].tolist() == [False, False, True, True, False]
    assert g["modes"][g["mode_code"]].tolist() == ["pass", "pass", "retreat", "retreat", "pass"]
    assert g["reasons"][2] == "person_near_gripper" and g["reasons"][0] == "" and np.isnan(g["person_d"][0]) and g["person_d"][2] == np.float32(0.08)
    actions = np.load(d / "actions.npy")
    assert actions[2, 3] == np.float32(-0.05) and actions[0, 3] == np.float32(0.18)   # the robot got the guard's command
    info = json.loads((d / "episode.json").read_text())
    assert info["guard_episode"] == {"ticks": 5, "override_ticks": 2, "stop_ticks": 0, "retreat_ticks": 2, "slow_ticks": 0,
                                     "override_fraction": 0.4, "min_person_d_m": 0.08}
    # an episode recorded without the guard has neither the file nor the summary
    d0 = write_episode(teleop, tmp_path / "plain", "pick up the apple", 3)
    assert not (d0 / "guard.npz").exists() and "guard_episode" not in json.loads((d0 / "episode.json").read_text())


def test_export_receipts_carry_the_guard_counts(teleop, tguard, tmp_path):
    import shutil

    d = write_episode(teleop, tmp_path / "src", "pick up the apple", 12)
    info = json.loads((d / "episode.json").read_text())
    info["guard"] = {"mode": "on"}
    info["guard_episode"] = {"ticks": 12, "override_ticks": 4, "stop_ticks": 1, "retreat_ticks": 3, "slow_ticks": 0,
                             "override_fraction": 1 / 3, "min_person_d_m": 0.07}
    (d / "episode.json").write_text(json.dumps(info))
    pytest.importorskip("magicsim", reason="the LeRobot exporter needs the MagicSim package")
    export = load(EXPORT, "hri_teleop_export")
    summary = export.export([d], tmp_path / "out", "train", "real_teleop", 10, codec="libx264", held_finger_rad=0)
    r = summary["episodes"][0]
    assert r["guard_mode"] == "on" and r["guard_override_ticks"] == 4 and r["guard_retreat_ticks"] == 3 and r["guard_min_person_d_m"] == 0.07
    shutil.rmtree(tmp_path / "out", ignore_errors=True)


def test_shared_frame_round_trip_and_person_boxes():
    sys.path.insert(0, str(ROOT / "stretch_teleop"))
    import guard_perception as gp

    w = gp.SharedFrame("test_stretch_shared_frame", (6, 8, 3), create=True)
    r = gp.SharedFrame(w.name, (6, 8, 3), create=False)
    assert r.read() is None
    img = (np.arange(6 * 8 * 3) % 251).astype(np.uint8).reshape(6, 8, 3)
    w.write(img, 12.5)
    out, t, seq = r.read()
    assert (out == img).all() and t == 12.5 and seq == 1
    w.write(img[::-1], 13.0)
    out, t, seq = r.read()
    assert (out == img[::-1]).all() and seq == 2
    r.close()
    w.close()
    mask = np.zeros((20, 30), bool)
    mask[5:15, 10:25] = True
    assert gp.person_boxes(mask, lambda m: m) == [[10, 5, 25, 15]] and gp.person_boxes(None, lambda m: m) == []


def test_sim_person_schedule_and_describe(tguard):
    assert tguard.parse_schedule("1:3:hand, 5:7.5:front") == [(1.0, 3.0, "hand"), (5.0, 7.5, "front")]
    assert tguard.parse_schedule("") == []
    with pytest.raises(ValueError):
        tguard.parse_schedule("1:2:elbow")
    assert tguard.describe({"mode": "pass"}) == "guard pass"
    assert tguard.describe({"mode": "stop", "reasons": ["obstacle_near_base"], "base_d": 0.3}) == "SAFETY STOP: obstacle ahead (ahead 0.30 m)"
    assert tguard.describe({"mode": "retreat", "reasons": ["person_near_tube", "speed_limit"], "person_d": 0.1}) == \
        "SAFETY RETREAT: person at the arm, speed limit (person 0.10 m)"


def test_clutch_follow_does_not_overshoot_a_joint_with_limited_acceleration(teleop):
    """2026-11-27: a fast pull of the hand made the arm bounce (P gain 4 on a joint that changes speed by 0.14 m/s2).

    The follow law must bring an acceleration-limited, delayed joint to a 25 cm step without overshoot or reversals."""
    import numpy as np

    mapper = teleop.Mapper(arm_mode="clutch")
    accel, cap = 0.14, 0.18
    x, v, prev, queue, xs, cs = 0.30, 0.0, 0.30, [0.0, 0.0], [], []
    for _ in range(100):
        command = mapper._follow(0.05 - x, (x - prev) * teleop.CONTROL_HZ, cap, accel)
        prev = x
        queue.append(command)
        sent = queue.pop(0)
        for _ in range(10):
            v += float(np.clip(sent - v, -accel * 0.01, accel * 0.01))
            x += v * 0.01
        xs.append(x)
        cs.append(command)
    assert min(xs) > 0.05 - 0.01                       # no overshoot beyond 1 cm
    assert abs(xs[-1] - 0.05) < 0.01                   # arrives
    moving = [c for c in cs if abs(c) > 0.02]
    assert all(c < 0 for c in moving)                  # never reverses
    assert max(abs(c) for c in cs) <= cap + 1e-9
