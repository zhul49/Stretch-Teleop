#!/bin/bash
# Copy the teleop package (stretch_teleop/) to the robot's ~/stretch_teleop/ and print how to start it.
# Usage: tools/deploy_to_robot.sh <user>@<robot ip>
# The camera calibration must exist as stretch_teleop/realsense_calibration.json (see the README).
set -e
HERE=$(cd "$(dirname "$0")" && pwd); PKG=$(cd "$HERE/../stretch_teleop" && pwd)
ROBOT=${1:?usage: deploy_to_robot.sh <user>@<robot ip>}
[ -f "$PKG/realsense_calibration.json" ] || { echo "missing $PKG/realsense_calibration.json: copy realsense_calibration.example.json and put your cameras' serials and intrinsics in it" >&2; exit 1; }
ssh -o ConnectTimeout=8 "$ROBOT" 'mkdir -p ~/stretch_teleop/logs'
scp -q "$PKG"/*.py "$PKG"/*.sh "$PKG"/*.html "$PKG"/realsense_calibration.json "$ROBOT:stretch_teleop/"
ssh "$ROBOT" 'chmod +x ~/stretch_teleop/*.sh; [ -f ~/stretch_teleop/yolov8n-seg.pt ] || echo "note: no yolov8n-seg.pt in ~/stretch_teleop (only needed for --guard)"'
cat <<MSG
deployed to $ROBOT:~/stretch_teleop/

on the robot (its own terminal):
    ~/stretch_teleop/run_quest_teleop.sh "pick up the apple" --live --arm clutch
over ssh (the Hello Robot environment lives in the robot's zsh login shell):
    ssh -t $ROBOT 'zsh -ic "~/stretch_teleop/run_quest_teleop.sh \"pick up the apple\" --live --arm clutch"'
then on the Quest browser: https://<robot ip>:8443  ->  accept the certificate  ->  Enter XR
MSG
