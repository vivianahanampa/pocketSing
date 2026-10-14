#!/bin/bash
# Job queue for the flip-off rerun (copy of run_queue_p132.sh; runs named fo_*, GPUs in $SKIP never used -- GPU 0 holds Uni-Sign). Each line of the jobs file is: <name> <gpu-or-auto> <command with GPU placeholder {GPU}>
# A GPU is eligible if it has no process of user va0831 (Cristian) on it, or it is GPU 0. Limits: MAXG0 concurrent jobs on GPU 0,
# MAXGX on any other eligible GPU. Progress in Results/fo_logs/queue.log; per-run logs Results/fo_logs/<name>.log.
JOBS=${1:-/home/va0906/SignBer/Pocket-sign/scripts/jobs_flipoff.txt}; SKIP=${SKIP:-0}; MAXG0=${MAXG0:-3}; MAXGX=${MAXGX:-3}; LOG=Results/fo_logs/queue.log
declare -A PIDS GPUOF
eligible() { # a GPU is eligible if it holds no foreign process (< 3000 MiB used); GPU 0 always
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | while IFS=, read g m; do
    g=$(echo $g|tr -d ' '); m=$(echo $m|tr -d ' '); case " $SKIP " in *" $g "*) continue;; esac; if [ "$g" = "0" ] || [ "$m" -lt 3000 ]; then echo $g; fi; done
}
running_on() { # counts every main train.py process of ours with --experiment_name=fo_ on GPU $1
  local g=$1 n=0 pid pp
  for pid in $(pgrep -u $(id -u) -f "python train.py --experiment_name=fo_"); do
    pp=$(ps -o ppid= -p $pid | tr -d ' '); ps -o args= -p $pp 2>/dev/null | grep -q "python train.py" && continue
    tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -qx "CUDA_VISIBLE_DEVICES=$g" && n=$((n+1))
  done; echo $n; }
reap() { for p in "${!PIDS[@]}"; do if ! kill -0 $p 2>/dev/null; then echo "[$(date '+%F %T')] DONE ${PIDS[$p]} (gpu ${GPUOF[$p]})" >> $LOG; unset PIDS[$p] GPUOF[$p]; fi; done; }
mapfile -t LINES < <(grep -v '^\s*#' "$JOBS" | grep -v '^\s*$')
i=0
while [ $i -lt ${#LINES[@]} ]; do
  reap; placed=0
  for g in $(eligible); do
    lim=$MAXGX; [ $g -eq 0 ] && lim=$MAXG0
    if [ $(running_on $g) -lt $lim ]; then
      line="${LINES[$i]}"; name=$(echo "$line" | awk '{print $1}'); cmd=$(echo "$line" | cut -d' ' -f3-); cmd=${cmd//\{GPU\}/$g}
      if ls Results/checkpoints/$name/*/*/final_metrics.json >/dev/null 2>&1; then echo "[$(date '+%F %T')] SKIP $name (done)" >> $LOG; i=$((i+1)); placed=1; break; fi
      echo "[$(date '+%F %T')] START $name on gpu $g" >> $LOG
      ( eval "$cmd" ) > Results/fo_logs/$name.log 2>&1 & PIDS[$!]=$name; GPUOF[$!]=$g; i=$((i+1)); placed=1; break
    fi
  done
  [ $placed -eq 0 ] && sleep 20
done
while [ ${#PIDS[@]} -gt 0 ]; do reap; sleep 60; done; echo "[$(date '+%F %T')] QUEUE DONE" >> $LOG
