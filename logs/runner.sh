# Job runner: after the P1 queue ends, run logs/jobs/NN_name.sh in numbered order, one at a time (one model on the GPU).
# Jobs can be added while it runs. Stops only when logs/jobs/STOP exists and no job is pending.
cd /home/vasu/Desktop/lvr
while tmux has-session -t p1 2>/dev/null; do sleep 20; done
while true; do
  next=$(ls logs/jobs/[0-9]*.sh 2>/dev/null | sort | head -1)
  if [ -z "$next" ]; then [ -f logs/jobs/STOP ] && break; sleep 30; continue; fi
  name=$(basename "$next" .sh)
  echo "$(date -u '+%F %T') START $name"
  mv "$next" "logs/jobs/done/$name.sh"
  bash "logs/jobs/done/$name.sh" > "logs/$name.log" 2>&1
  echo "$(date -u '+%F %T') END $name (exit $?) | disk free $(df -h / | awk 'NR==2{print $4}')"
done
echo "$(date -u '+%F %T') RUNNER STOPPED"
