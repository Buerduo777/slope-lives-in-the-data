#!/usr/bin/env bash
# Run the nine training runs of the reweighting experiment (PREREGISTRATION_9.md), interleaved by seed so that
# partial results stay balanced across recipes. Runs whose result file is complete are skipped.
# Usage: run_all.sh <prep_dir> <stream_dir> <runs_dir> <python>
set -u
prep=$1; streams=$2; runs=$3; PY=$4
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$runs"
for seed in 0 1 2; do
  for T in natural flat conc; do
    out="$runs/run_${T}_s${seed}.json"
    if [ -f "$out" ] && "$PY" -c "import json,sys; r=json.load(open('$out')); sys.exit(0 if 'minutes_total' in r else 1)"; then
      echo "skip $T seed=$seed"; continue
    fi
    echo "start $T seed=$seed $(date +%H:%M)"
    "$PY" -I "$here/train.py" "$prep" "$streams/stream_${T}_s${seed}.u16" "$out" --seed "$seed" > "$runs/run_${T}_s${seed}.log" 2>&1
    echo "end $T seed=$seed exit $? $(date +%H:%M)"
  done
done
echo "ALL DONE $(date +%H:%M)"
