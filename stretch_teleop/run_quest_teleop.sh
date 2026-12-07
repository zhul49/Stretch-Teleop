#!/bin/bash
# Quest teleop of the real Stretch, ON THE ROBOT: quest_server.py (WebXR page + UDP fan-out) + stretch_quest_teleop.py.
# Usage: run_quest_teleop.sh "<task instruction>" [--live] [extra stretch_quest_teleop.py args]
#   Without --live nothing moves (dry run: the robot is read, the mapping and the cameras run, recording is refused).
#   Robot homed (stretch_robot_home.py), runstop released, nothing else using stretch_body (the policy client, ROS drivers).
# Then on the Quest (same Wi-Fi as the robot) open https://<robot ip>:8443 in the browser, accept the certificate once,
# press Enter XR. Ctrl-C stops everything (an open episode is saved first).
HERE=$(cd "$(dirname "$0")" && pwd)
TASK=${1:?usage: run_quest_teleop.sh "<task instruction>" [--live] [args]}; shift
if [ -z "$HELLO_FLEET_PATH" ]; then
  echo "HELLO_FLEET_PATH is not set: run this from the robot's zsh login shell, or 'zsh -ic \"$0 ...\"' over ssh" >&2
  exit 1
fi
LOGS="$HOME/stretch_teleop/logs"; mkdir -p "$LOGS"
STAMP=$(date +%Y%m%d_%H%M%S)
cleanup() { kill "$SERVER" "$TAIL" 2>/dev/null; wait "$SERVER" "$TAIL" 2>/dev/null; }
trap cleanup EXIT
trap 'exit 130' INT TERM
python3 -u "$HERE/quest_server.py" --udp 127.0.0.1:5920 --status-port 5919 > "$LOGS/server_$STAMP.log" 2>&1 &
SERVER=$!
sleep 1.5
if ! kill -0 "$SERVER" 2>/dev/null; then echo "quest_server.py did not start:"; cat "$LOGS/server_$STAMP.log"; exit 1; fi
grep "open https" "$LOGS/server_$STAMP.log" | grep -v "172.17\.\|127.0.0.1"
tail -n 0 -f "$LOGS/server_$STAMP.log" | grep --line-buffered "^\[quest\] client\|^\[quest page\|Hz, max gap" &
TAIL=$!
python3 -u "$HERE/stretch_quest_teleop.py" --task "$TASK" --calibration "$HERE/realsense_calibration.json" "$@"
