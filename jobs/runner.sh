#!/usr/bin/env bash
# GPU job runner: executes jobs/queue/NN_name.sh one at a time, in numbered order (one model on the GPU at a time).
# A job sits in jobs/running/ while it runs, then moves to jobs/done/ if it exited 0 or to jobs/failed/ otherwise; its
# output goes to logs/NN_name.log and the END line in the runner log carries its real exit status. Jobs run with
# pipefail, so a failing step piped through a filter counts as a failure. Jobs can be added while it runs.
# Stops only when the file jobs/STOP exists and no job is pending.   Start: tmux new -d -s runner "bash jobs/runner.sh >> logs/runner.log 2>&1"
# Before 7 Oct 2026 the runner moved a job to jobs/done/ before running it and its END lines always said "exit 0"
# (the status was read after a command substitution had reset it): for those jobs neither the done/ entry nor the END
# line shows success; the logs and the study validators (analysis/p1[4-6]_validate.py) do.
cd /home/vasu/Desktop/lvr
mkdir -p logs jobs/done jobs/running jobs/failed
# hand-over from the pre-refactor runner: wait for any job it started to finish
while pgrep -f "^bash logs/jobs/done/" > /dev/null; do sleep 20; done
while true; do
  next=$(ls jobs/queue/[0-9]*.sh 2>/dev/null | sort | head -1)
  if [ -z "$next" ]; then [ -f jobs/STOP ] && break; sleep 30; continue; fi
  name=$(basename "$next" .sh)
  echo "$(date -u '+%F %T') START $name"
  mv "$next" "jobs/running/$name.sh"
  bash -o pipefail "jobs/running/$name.sh" > "logs/$name.log" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ]; then dest=done; else dest=failed; fi
  mv "jobs/running/$name.sh" "jobs/$dest/$name.sh"
  echo "$(date -u '+%F %T') END $name (exit $rc; moved to jobs/$dest) | disk free $(df -h / | awk 'NR==2{print $4}')"
done
echo "$(date -u '+%F %T') RUNNER STOPPED"
