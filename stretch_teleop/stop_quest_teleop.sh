#!/bin/bash
# Stop the Quest teleop on the robot cleanly: SIGINT to the teleop (saves an open episode, halts the robot, releases
# stretch_body), then the server. Run on the robot, or over ssh:  ssh <user>@<robot ip> ~/stretch_teleop/stop_quest_teleop.sh
P=$(pgrep -f "stretch_quest_teleop[.]py" | head -1)
if [ -n "$P" ]; then
  kill -INT "$P"
  for _ in $(seq 1 12); do sleep 1; pgrep -f "stretch_quest_teleop[.]py" >/dev/null || break; done
  for p in $(pgrep -f "stretch_quest_teleop[.]py"); do kill -9 "$p"; done   # the stretch_body child, if it lingers
fi
S=$(pgrep -f "quest_server[.]py")
[ -n "$S" ] && kill $S
sleep 1
echo "teleop processes: $(pgrep -fc "stretch_quest_teleop[.]py"), server processes: $(pgrep -fc "quest_server[.]py")"
LOG=$(ls -t ~/stretch_teleop/logs/live*.log 2>/dev/null | head -1)
[ -n "$LOG" ] && grep "^\[rec\] saved\|at exit" "$LOG" | tail -1
