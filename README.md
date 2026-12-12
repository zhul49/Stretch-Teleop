# Stretch-Teleop

I needed a few hundred demonstrations on a Hello Robot Stretch 3 to fine-tune a vision-language-action policy (π0.5),
and I wanted to collect them the way I'd actually do the task: by reaching out and doing it. This is the teleop I
built for that. You put on a Meta Quest 3, open a web page, and drive the robot while looking through its cameras.
Squeeze the grip and the gripper follows your hand.

Nothing gets installed on the headset. It only loads a page served by the robot, and everything else is plain Python
running on the robot's own computer.

I've recorded 210 demonstrations with it so far: picking things up, putting things in a box, stacking cups, with and
without a person getting in the way.

```
Quest browser (index.html, WebXR)  --wss :8443-->  quest_server.py  --UDP 5920-->  stretch_quest_teleop.py
                                                   (on the robot)   <--UDP 5919--  robot + recording status (controller buzzes)
                                   <-- head and wrist camera images, shown as panels in the headset
```

## What you need

- A Stretch 3 with its stock cameras (RealSense D435i on the head, D405 on the wrist)
- A Meta Quest 3. The built-in browser is enough
- Both on the same network, so the headset can reach the robot's IP

On the robot: Python 3.10, `stretch_body` (I used 0.7.31), `numpy`, `opencv-python`, `pyrealsense2`, and `openssl` on
the PATH. The safety guard additionally needs `scipy`, `ultralytics` (8.2) and `yolov8n-seg.pt` in `~/stretch_teleop/`.

On your own machine you only need Python, `numpy` and `pytest` if you want to run the tools and tests, plus `ffmpeg`
for rendering.

## Getting it running

**1. Calibrate the cameras.** The recorder undistorts both cameras so that frames look the same from robot to robot
(head camera turned upright at 720×1280, wrist at 640×480). Copy
`stretch_teleop/realsense_calibration.example.json` to `stretch_teleop/realsense_calibration.json` and put in your own
serial numbers and intrinsics. `rs-enumerate-devices -c` on the robot prints them. The cameras are opened by serial, so
those have to match.

**2. Copy it to the robot.**
```
tools/deploy_to_robot.sh <user>@<robot ip>
```

**3. Get the robot ready.** Home it after power-on (`stretch_robot_home.py`), release the run-stop, and make sure
nothing else is talking to `stretch_body`.

**4. Start it.** On the robot:
```
~/stretch_teleop/run_quest_teleop.sh "pick up the apple" --live --arm clutch
```
or over ssh, which needs the login shell so the Hello Robot environment is loaded:
```
ssh -t <user>@<robot ip> 'zsh -ic "~/stretch_teleop/run_quest_teleop.sh \"pick up the apple\" --live --arm clutch"'
```
The sentence in quotes is the task. It's saved with every episode you record in that session.

**5. Put the headset on.** Open `https://<robot ip>:8443` in the Quest browser. The first time you'll get a certificate
warning, because the robot signs its own; choose Advanced, then Proceed. Press **Enter XR**. Passthrough stays on, so
you still see the room, with the head camera floating in front of you and the wrist camera next to it. Press **A** to
send the robot to its start pose, then **X** to start recording.

Ctrl-C stops it and saves any episode that's still open. `~/stretch_teleop/stop_quest_teleop.sh` does the same from
another terminal.

Leave off `--live` the first time. Without it nothing moves, but the cameras, the mapping and the headset all run, so
you can check everything before the robot does anything.

## Driving it

| Input | What it does |
|---|---|
| Left grip or trigger, held | Deadman. Let go and everything stops |
| Left stick | Drive the base: forward/back and turn |
| Right grip, held (`--arm clutch`) | The gripper follows your hand from wherever it was when you squeezed. Push forward to extend, raise to lift, twist for wrist yaw, tilt for pitch. Let go and the arm freezes where it is |
| Right stick | Lift and extend the old-fashioned way, when you're not using the clutch |
| Right trigger | Close the gripper |
| A | Go to the start pose |
| B | Toggle the robot's head following yours |
| X | Start an episode (three short buzzes) |
| Y | Save the episode (one long buzz). Hold it for a second to throw the episode away instead |
| Left stick click | Re-centre the head |
| Right stick click | Pin the camera panels in the room, or have them follow you |

Four short buzzes mean the robot refused something, usually because you tried to record away from the start pose. A
long buzz means the connection dropped or the run-stop was pressed.

The clutch is the part I'd point people to. Stand facing the same way the arm reaches, squeeze, and move your hand. It
feels a lot more natural than steering an arm with a thumbstick, and the demonstrations come out smoother for it.

Speeds are capped (0.22 m/s for the base, 0.16 for the lift, 0.18 for the arm), small stick movements give fine
control, and if the headset goes quiet for 0.3 seconds the robot stops by itself.

A few options worth knowing (`--help` lists the rest):

| Option | |
|---|---|
| `--live` | Actually move the robot |
| `--arm clutch` | Hand-following arm. The default is `sticks` |
| `--speed-scale 0.5` | Halve all the speed caps |
| `--gripper toggle` | Tap to open/close, instead of hold to close |
| `--record-anywhere` | Allow recording from any pose, not only the start pose |
| `--guard monitor` / `--guard on` | The safety guard, described below |
| `--sim` | Fake robot and cameras, for testing on a laptop |

## Recording with people around

I wanted demonstrations where someone reaches into the workspace, and I didn't want to trust my own reflexes for that.
`--guard on` puts a safety layer between my hands and the robot. It gets the last word on every command, 10 times a
second.

- If a person is in front of the base, the base slows down from 0.9 m and stops at 0.35 m.
- If a hand or body gets near the arm or gripper, the arm slows from 0.35 m, stops at 0.12 m, and backs away if they
  come closer still.
- If the depth image goes stale, nothing moves toward the front or the gripper.
- Tables and walls are ignored unless you add `--guard-base-obstacles`.

Underneath, a separate process finds people in both cameras with YOLOv8, uses depth to work out how far they are from
the robot, and a small optimisation (a control-barrier-function QP) picks the command closest to mine that keeps that
distance safe. The headset shows a banner and buzzes twice when it takes over. What gets recorded is the corrected
command, so a policy trained on the data picks up the stopping and backing off as well.

Run `--guard monitor` first. It logs what the guard would do without changing anything, which also means the arm
**will** reach a person in that mode, so treat it as a dry run and nothing more.

Two things to be honest about. Neither camera can see directly under the arm, so a hand coming up from below is caught
late. And the guard is heavy for the onboard computer: the 10 Hz loop sometimes hiccups, and I've seen single ticks
take 0.4 seconds.

The standalone version of the guard, with the earlier and simpler safety layers, lives in
[HRI-Safety](https://github.com/zhul49/HRI-Safety).

## What gets saved

Each episode is a folder on the robot under `~/stretch_teleop_data/<task>/<date_time>_epNNN/`, roughly 30 MB per 10
seconds:

| File | Contents |
|---|---|
| `episode.json` | The task sentence, length, names of the state and action channels, and the settings used |
| `state.npy` | 11 numbers per step: lift, arm extension, head pan and tilt, wrist yaw, pitch and roll, both fingers, and the base's measured forward and turning speed |
| `actions.npy` | The 8 commands sent each step: base forward and turn, lift and extension speed, wrist yaw target, head pan target, gripper open/close, wrist pitch target |
| `time_s.npy` | Time since the episode started |
| `head_cam/`, `wrist_cam/` | One JPEG per step from each camera |
| `quest.npz` | The raw controller and headset data |
| `guard.npz` | With the guard on: what I asked for, what the guard allowed, and why |

Everything is sampled 10 times a second. There is one more observation than there are actions, and observation `j`
comes just before action `j`. An episode that was interrupted keeps a `recording.json` in place of `episode.json`, and
anything shorter than a second is dropped.

To get episodes off the robot and look at one:
```
tools/pull_episodes.sh <user>@<robot ip> ./teleop_episodes
python tools/render_episode.py ./teleop_episodes/<task>/<episode> --out ./videos/<name> --stills 4
```

## Turning episodes into a training set

```
python tools/hri_teleop_export.py ./teleop_episodes --output ./teleop_export --codec libx264
```
This writes a LeRobot v2.1 dataset: `action`, `observation.state`, the two camera videos and the task sentence. It
skips episodes where the control loop fell behind (any step longer than 0.25 s) and writes down what it skipped and
why.

One caveat: the exporter still imports its dataset writer from MagicSim, the simulation framework this project grew up
in, so it won't run on its own yet. If you only want the data, the folder layout above is all it reads, and swapping in
your own writer is a small job.

## Trying it without a robot or a headset

```
python -m pytest tests/test_quest_teleop.py
```
The tests that need MagicSim are skipped if it isn't installed.

You can also run the whole chain with a fake headset, in three terminals:
```
python stretch_teleop/quest_server.py --port 8453 --udp 127.0.0.1:5930 --status-port 5929 --cert-dir /tmp/certs
python stretch_teleop/stretch_quest_teleop.py --task "x" --sim --out /tmp/data --quest-port 5930 --status-to 127.0.0.1:5929
python stretch_teleop/fake_quest.py --url wss://127.0.0.1:8453/ws
```

## Things I learned the hard way

- Don't copy big files over the same Wi-Fi while teleoperating. The headset link drops.
- Keep looking at the object while you grasp it. The robot's head follows yours, and if you look away the head camera
  loses the object, which hurts any policy that depends on that view.
- The sideways slide in clutch mode has no odometry behind it. It's fine for small corrections; use the left stick to
  actually drive somewhere.
- The Quest browser pauses when you take the headset off. The connection stays open but nothing arrives, so the robot
  just stops. `python3 ~/stretch_teleop/page_cmd.py reload` reloads the page from the robot's side.
- To leave the immersive view: Meta button, the bar at the bottom, then the X on the browser window.

## What's in the repo

- `stretch_teleop/` is everything that runs on the robot: the web page (`index.html`), the server behind it
  (`quest_server.py`), the teleop and recorder (`stretch_quest_teleop.py`), the camera and robot helpers
  (`stretch_policy_client.py`), the guard (`teleop_guard.py`, `depth_guard.py`, `guard_perception.py`), the start and
  stop scripts, and a fake headset for testing.
- `tools/` has the scripts you run from your own machine: deploy, pull episodes, render, export.
- `tests/` has the test suite.
