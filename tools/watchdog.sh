#!/bin/bash
# Hardware guard: stops the experiment processes when the machine runs hot or out of memory/disk,
# and reaps simulation processes whose planner has died. Start with: setsid nohup tools/watchdog.sh &
# The CPU sensor line assumes an AMD CPU (k10temp); adapt cpu_file for other machines.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/runs/watchdog"; mkdir -p "$DIR"
LOG="$DIR/watchdog.log"
CPU_MAX=92; GPU_MAX=86; hot=0
cpu_file=$(grep -l k10temp /sys/class/hwmon/hwmon*/name | head -1 | xargs dirname)/temp1_input
stop() {
  echo "$(date) STOP: $1" >> $LOG; touch "$DIR/TRIPPED"
  ps -eo pid,args | grep -E "stitch|mpc_pen.py|train_track|eval_track|run.sh continuous" | grep -v grep | grep -v watchdog | awk '{print $1}' | xargs -r kill -9
}
n=0
while true; do
  cpu=$(( $(cat $cpu_file) / 1000 )); gpu=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | head -1)
  mem=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); disk=$(df --output=avail -BG "$DIR" | tail -1 | tr -dc 0-9)
  if [ "$cpu" -ge $CPU_MAX ] || [ "$gpu" -ge $GPU_MAX ]; then hot=$((hot+1)); else hot=0; fi
  [ $hot -ge 3 ] && { stop "cpu ${cpu}C gpu ${gpu}C for 30 s"; hot=0; }
  [ "$mem" -lt 2 ] && stop "memory available ${mem} GB"
  [ "$disk" -lt 20 ] && stop "disk free ${disk} GB"
  # Reap simulation actors whose planner has died (they spin at 100% CPU forever).
  for out in $(ps -eo args | grep "mpc_pen.py --role actor" | grep -v grep | grep -o "\-\-out [^ ]*" | awk '{print $2}'); do
    if ! ps -eo args | grep "mpc_pen.py --role planner" | grep -v grep | grep -q -- "--out $out "; then
      sleep 5
      if ! ps -eo args | grep "mpc_pen.py --role planner" | grep -v grep | grep -q -- "--out $out "; then
        ps -eo pid,args | grep "mpc_pen.py --role actor" | grep -- "--out $out " | grep -v grep | awk '{print $1}' | xargs -r kill -9
        echo "$(date) reaped orphan actor $out" >> $LOG
      fi
    fi
  done
  n=$((n+1)); [ $((n % 30)) -eq 0 ] && echo "$(date) cpu ${cpu}C gpu ${gpu}C mem ${mem}G disk ${disk}G" >> $LOG
  sleep 10
done
