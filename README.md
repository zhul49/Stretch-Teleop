# Stretch-Teleop

VR teleoperation and demonstration recording for the **Hello Robot Stretch 3** with a **Meta Quest 3**.

The operator puts on the headset, opens a web page, and drives the robot while watching its head and wrist cameras inside
the headset. The robot's gripper follows the operator's hand. Every demonstration is recorded at 10 Hz (both camera
images, the robot's joint state, and the exact commands that were sent), in a format that converts directly into a
LeRobot dataset for training vision-language-action policies such as π0.5.

An optional **depth safety guard** (YOLO person segmentation and a control-barrier-function QP) sits between the operator
and the robot, so demonstrations can be collected with people walking in front of the robot or reaching into its
workspace.

Nothing is installed on the headset. Everything runs on the robot's onboard computer in plain Python.

```
Quest browser (index.html, WebXR)  --wss :8443-->  quest_server.py  --UDP 5920-->  stretch_quest_teleop.py   (stretch_body, cameras, recorder)
                                                   (on the robot)   <--UDP 5919--  robot / recording status  (haptics on the controllers)
                                   <-- camera JPEGs over the same WebSocket (head + wrist views in the headset)
```

---

## Contents

| Path | What it is |
|---|---|
| `stretch_teleop/quest_server.py` | HTTPS + WebSocket server (standard library only). Serves the WebXR page, forwards controller frames over UDP, pushes camera frames back. Generates a self-signed certificate on first use |
| `stretch_teleop/index.html` | The WebXR page that runs in the Quest browser: controller and head poses out, camera panels and status in |
| `stretch_teleop/quest_link.py` | UDP receiver and parser for the Quest frames (`QuestState`) |
| `stretch_teleop/stretch_quest_teleop.py` | The teleop itself: input mapping, 10 Hz control loop, recorder, camera publisher |
| `stretch_teleop/stretch_policy_client.py` | Robot and camera helpers used by the teleop (`StretchBody`, `RectifiedCamera`). Also a standalone client for running a remote policy server on the robot |
| `stretch_teleop/teleop_guard.py`, `depth_guard.py`, `guard_perception.py` | The depth safety guard (`--guard`): YOLO person mask, depth, CBF-QP |
| `stretch_teleop/hri_live_view.py` | Browser live view of the guard's perception |
| `stretch_teleop/run_quest_teleop.sh`, `stop_quest_teleop.sh` | Start / clean stop on the robot |
| `stretch_teleop/fake_quest.py`, `page_cmd.py` | A fake headset for testing without a Quest, and a remote page command (reload) |
| `stretch_teleop/gripper_effort_probe.py` | Utility to measure gripper open/close positions on your robot |
| `stretch_teleop/realsense_calibration.example.json` | Example camera calibration (replace with your own cameras, see below) |
| `tools/deploy_to_robot.sh` | Copy `stretch_teleop/` to the robot |
| `tools/pull_episodes.sh` | Copy recorded episodes from the robot to your workstation |
| `tools/render_episode.py` | Render an episode to an mp4 (head + wrist) and still frames |
| `tools/hri_teleop_export.py` | Convert episodes to a LeRobot v2.1 dataset (see "Exporting") |
| `tests/test_quest_teleop.py` | Tests for the mapping, clutch, recorder, guard and exporter |

---

## Requirements

**Hardware**
- Hello Robot Stretch 3 with its head camera (Intel RealSense D435i) and wrist camera (Intel RealSense D405)
- Meta Quest 3 (the Quest browser with WebXR; nothing to install)
- The headset and the robot on the same network (the headset must be able to reach the robot's IP address)

**On the robot**
- Python 3.10, `stretch_body` (tested with 0.7.31), `numpy`, `opencv-python`, `pyrealsense2`
- `openssl` on the PATH (to generate the page's self-signed certificate)
- For the safety guard only: `scipy`, `ultralytics` (8.2 tested) and YOLOv8 segmentation weights `yolov8n-seg.pt` placed in `~/stretch_teleop/`

**On a workstation** (optional, for tools and tests): Python 3.10+, `numpy`, `pytest`; `ffmpeg` or `imageio-ffmpeg` for rendering.

---

## Setup

1. **Camera calibration.** The teleop rectifies both cameras to ideal pinhole images (the head camera rotated to
   portrait 720×1280, the wrist camera 640×480), so recorded frames match between robots and between real and
   simulated data. Copy `stretch_teleop/realsense_calibration.example.json` to `stretch_teleop/realsense_calibration.json`
   and replace the serial numbers and intrinsics with your own cameras' values. `rs-enumerate-devices -c` on the
   robot prints them. The cameras are opened by serial number, so the serials must match.
2. **Deploy** to the robot:
   ```
   tools/deploy_to_robot.sh <user>@<robot ip>
   ```
   This copies `stretch_teleop/` to `~/stretch_teleop/` on the robot.
3. **Robot ready.** Home the robot after power-on (`stretch_robot_home.py`), release the run-stop, and make sure nothing
   else is using `stretch_body` (ROS drivers, other clients).

---

## Running

On the robot, from its own terminal (the Hello Robot environment is set in the login shell):
```
~/stretch_teleop/run_quest_teleop.sh "pick up the apple" --live --arm clutch
```
Over ssh, keep the login shell so `HELLO_FLEET_PATH` is set:
```
ssh -t <user>@<robot ip> 'zsh -ic "~/stretch_teleop/run_quest_teleop.sh \"pick up the apple\" --live --arm clutch"'
```

The first argument is the **task sentence** recorded with every episode of the session (episodes are grouped by it).

Then on the Quest:
1. Open `https://<robot ip>:8443` in the browser (the launcher prints the address). The first time, accept the
   certificate warning (Advanced, then Proceed).
2. Press **Enter XR**. Passthrough stays on, so you see the robot and the room. The head camera appears in front of you
   and the wrist camera beside it.
3. Press **A** to move the robot to the start pose, then **X** to start recording.

Stop with Ctrl-C (an open episode is saved first), or `~/stretch_teleop/stop_quest_teleop.sh` from another terminal.

**Useful options** (`python3 stretch_quest_teleop.py --help` lists all)

| Option | Meaning |
|---|---|
| `--live` | Move the robot. Without it the teleop is a dry run: the robot is read, the mapping and cameras run, nothing moves, recording is refused |
| `--arm clutch` | Hand-following arm (recommended). Default `sticks` drives lift and arm with the right stick |
| `--speed-scale 0.5` | Halve every velocity cap |
| `--gripper toggle` | Trigger tap toggles the gripper (default `hold`: trigger held = closed) |
| `--start-lift`, `--start-extension`, `--start-finger` | Start pose |
| `--record-anywhere` | Allow starting an episode away from the start pose |
| `--guard monitor` / `--guard on` | Safety guard: log only / active (see below) |
| `--sim` | No robot and no cameras (fakes), for workstation tests with `fake_quest.py` |
| `--out` | Episode root (default `~/stretch_teleop_data`) |

---

## Controls

The teleop sends the same 8 commands a policy would output, 10 times a second: base forward speed, base turn rate, lift
speed, arm extension speed, wrist yaw target, head pan target, gripper open/close, wrist pitch target. Head tilt stays
at −0.6 rad and wrist roll at 0.

| Input | Action |
|---|---|
| Left grip **or** trigger (hold) | Deadman. Released means every velocity is 0 (lift and arm held in place) |
| Left stick | Base: up/down = forward/back (≤ 0.22 m/s), left/right = turn (≤ 0.45 rad/s) |
| Right stick | Up/down = lift (≤ 0.16 m/s), right/left = arm out/in (≤ 0.18 m/s) |
| Right grip + right stick | Wrist: left/right = yaw, up/down = pitch |
| Right grip with `--arm clutch` | Face the direction the arm reaches. The gripper follows your hand from where it was when you squeezed. Forward/back = arm out/in, up/down = lift, left/right = slow base slide along the wheels (left grip held too), turning the controller = wrist yaw, tilting = wrist pitch. Releasing the grip freezes the arm |
| Right trigger | Gripper (held = closed with `--gripper hold`, tap = toggle with `--gripper toggle`) |
| A | Move to the start pose (not while recording) |
| B | Head pan follows the headset yaw (on by default, B toggles) |
| X tap | Start an episode (3 short buzzes). Only accepted at the start pose |
| Y tap | Stop and save the episode (1 long buzz) |
| Y held 1 s | Discard the episode (2 long buzzes) |
| Left stick click | Re-centre the robot's head and the follow reference |
| Right stick click | Camera panels follow your head (default) or stay pinned in the room |
| 4 short buzzes | Refused (not at the start pose, recording in a dry run, A while recording) |
| Long buzz | Stream lost, run-stop pressed, or the teleop exited |

Small stick deflections give fine speeds (quadratic curve, 12 % dead zone). If no headset frame arrives for 0.3 s, every
velocity goes to 0 until frames return.

---

## Safety guard

`--guard on` puts a depth-based safety layer between the operator and the robot, so demonstrations can include people.
It answers last, every tick, whatever the operator commands.

| The guard sees | What happens (base and arm only; wrist, head and gripper pass through) |
|---|---|
| A person ahead of the base | The base slows from 0.9 m and stops at 0.35 m from the bumper. Closer than that it backs away and turns away slowly |
| A hand, arm or body near the gripper or the arm | Extension and lift slow from 0.35 m and stop at 0.12 m. Closer than that the arm retracts or lifts away |
| No fresh depth for 0.6 s | Nothing moves toward the front or the gripper |
| Walls, desks, boxes | Ignored by default (people only). `--guard-base-obstacles` adds a depth corridor ahead of the base |

How it works. A child process (`guard_perception.py`) owns both RealSense cameras, runs YOLOv8 person segmentation, and
measures the distance from the person's depth points to the robot's base, arm and gripper. A control-barrier-function QP
(`depth_guard.py`) then finds the command closest to the operator's that keeps those distances safe. The headset shows
a SAFETY STOP or RETREAT banner and buzzes twice when the guard takes over, once softly when it clears. The recorded
action is the guarded one, so a policy trained on the data learns to stop and retreat too.

Start with `--guard monitor` (the guard logs what it would do but never changes the command, so the arm **will** reach a
person in this mode), then switch to `--guard on`. Other options: `--guard-no-retreat`, `--guard-lock-base`,
`--guard-person-stop/slow`, `--guard-base-stop/slow`, `--guard-record out.mp4`, `--guard-view-port 8781`.

Limitations. Neither camera sees directly under the arm, so a hand coming from below the gripper is detected late. The
guard adds load on the onboard computer, and the 10 Hz loop can stutter (single ticks up to ~0.4 s were observed).

Test without a robot: `--sim --guard on --sim-person 4:6:front,9:11:hand` (seconds since start) together with
`fake_quest.py --udp 127.0.0.1:5920`.

---

## Recorded episodes

On the robot: `~/stretch_teleop_data/<task slug>/<YYYYmmdd_HHMMSS>_epNNN/` (format `stretch_teleop_episode_v1`, about
30 MB per 10 s):

| File | Contents |
|---|---|
| `episode.json` | Task sentence, step count, duration, state and action names, camera shapes, start pose, mapping and options used, calibration hash |
| `state.npy` | (T+1, 11) float: lift (m), total arm extension (m), head pan, head tilt, wrist yaw, wrist pitch, wrist roll, left / right finger (rad), measured base forward speed (m/s), base turn rate (rad/s) |
| `actions.npy` | (T, 8) float: forward (m/s), turn (rad/s), lift (m/s), extension (m/s), wrist yaw target (rad), head pan target (rad), gripper close (0/1), wrist pitch target (rad) |
| `time_s.npy` | (T+1,) seconds since the episode started |
| `head_cam/*.jpg`, `wrist_cam/*.jpg` | One rectified frame per observation: head 720×1280 (portrait), wrist 640×480 |
| `quest.npz` | The raw headset frame per tick (poses, sticks, buttons) |
| `guard.npz` | With `--guard`: the operator's wanted command, the guard's command, mode, distances and reasons per tick |

Alignment: T+1 observations and T actions, observation `j` precedes action `j`. An episode still open (or lost in a
crash) keeps `recording.json` instead of `episode.json`. Episodes under 10 steps are discarded. A per-tick log of every
session is written to `~/stretch_teleop/logs/`.

Pull episodes to a workstation and render one:
```
tools/pull_episodes.sh <user>@<robot ip> ./teleop_episodes
python tools/render_episode.py ./teleop_episodes/<task slug>/<episode> --out ./videos/<name> --stills 4
```

---

## Exporting to LeRobot

`tools/hri_teleop_export.py` converts episodes into a LeRobot v2.1 dataset (parquet + mp4) with the features
`action` [8], `observation.state` [11], `observation.images.head_cam`, `observation.images.wrist_cam` and the task
sentence, at 10 Hz:
```
python tools/hri_teleop_export.py ./teleop_episodes --output ./teleop_export --codec libx264
```
It rejects episodes whose control loop fell behind (a tick longer than 0.25 s by default, `HRI_TELEOP_MAX_TICK_S`
changes it) and writes a receipts file with what was exported and why anything was skipped.

Note: the exporter currently imports the dataset writer and the policy contract from the MagicSim simulation framework
it was developed in. To use it on its own, replace those imports with your own LeRobot writer; the episode format above
is everything it reads.

---

## Tests

```
python -m pytest tests/test_quest_teleop.py
```
Tests that need the MagicSim package (contract check and exporter) are skipped without it.

The whole chain without a headset or a robot, in three terminals:
```
python stretch_teleop/quest_server.py --port 8453 --udp 127.0.0.1:5930 --status-port 5929 --cert-dir /tmp/certs
python stretch_teleop/stretch_quest_teleop.py --task "x" --sim --out /tmp/data --quest-port 5930 --status-to 127.0.0.1:5929
python stretch_teleop/fake_quest.py --url wss://127.0.0.1:8453/ws
```

---

## Notes and known issues

- **Network.** The Quest stream runs at about 90 Hz with ~10 ms round trip on a good network; occasional 100–300 ms gaps
  happen on shared Wi-Fi. The camera push to the headset runs at 25–30 Hz. Copying large files over the same Wi-Fi while
  teleoperating can break the headset link.
- **Head camera.** The head pan follows the headset by default. Keep looking at the object while grasping, otherwise the
  head camera loses it (a policy that only uses the head view needs the object in it).
- **Clutch base slide** is rate control without odometry; drive longer distances with the left stick.
- **Wrist roll** (`--wrist-roll`) can be teleoperated but is recorded separately (`wrist_roll_target.npy`) and is not
  part of the 8 recorded commands.
- **Headset browser** pauses when the headset is taken off: the connection stays open but nothing arrives, so the robot
  stops. `python3 ~/stretch_teleop/page_cmd.py reload` reloads the page remotely.
- **Ending an immersive session** on the Quest: Meta button, then the bar at the bottom, then the browser window's X.
