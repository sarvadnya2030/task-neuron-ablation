#!/bin/bash
# loss controls, then accuracy at 0.5/1 %. Resumable. Pauses while hot. Stop: pkill -f "[g]m.py"
cd "$(dirname "$0")"; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# guard: pause the run when above 87 C for 3 minutes, resume at 80 C or below. The pattern must not match this script.
( hot=0; while sleep 60; do
    t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)
    [ "$t" -gt 87 ] && hot=$((hot+1)) || hot=0
    [ $hot -ge 3 ] && { pkill -STOP -f "[g]m[.]py"; echo "$(date '+%F %T') paused at $t C"; while sleep 30; [ "$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)" -gt 80 ]; do :; done; pkill -CONT -f "[g]m[.]py"; echo "$(date '+%F %T') resumed"; hot=0; }
  done ) & guard=$!
for s in loss generate; do /usr/bin/python3 -u gm.py $s && /usr/bin/python3 gm.py report $s || break; done
kill $guard
