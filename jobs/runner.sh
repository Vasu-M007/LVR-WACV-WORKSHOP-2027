#!/usr/bin/env bash
# GPU job runner: executes jobs/queue/NN_name.sh one at a time, in numbered order (one model on the GPU at a time).
# Each job's output goes to logs/NN_name.log; finished jobs move to jobs/done/. Jobs can be added while it runs.
# Stops only when the file jobs/STOP exists and no job is pending.   Start: tmux new -d -s runner "bash jobs/runner.sh >> logs/runner.log 2>&1"
cd /home/vasu/Desktop/lvr
mkdir -p logs jobs/done
# hand-over from the pre-refactor runner: wait for any job it started to finish
while pgrep -f "^bash logs/jobs/done/" > /dev/null; do sleep 20; done
while true; do
  next=$(ls jobs/queue/[0-9]*.sh 2>/dev/null | sort | head -1)
  if [ -z "$next" ]; then [ -f jobs/STOP ] && break; sleep 30; continue; fi
  name=$(basename "$next" .sh)
  echo "$(date -u '+%F %T') START $name"
  mv "$next" "jobs/done/$name.sh"
  bash "jobs/done/$name.sh" > "logs/$name.log" 2>&1
  echo "$(date -u '+%F %T') END $name (exit $?) | disk free $(df -h / | awk 'NR==2{print $4}')"
done
echo "$(date -u '+%F %T') RUNNER STOPPED"
