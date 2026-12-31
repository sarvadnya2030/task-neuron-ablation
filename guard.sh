#!/bin/bash
# While the laptop run is alive: stop it if hotter than 87 C for 5 minutes; copy each finished size to the ZBook.
cd "$(dirname "$0")"; hot=0; sent=""
while :; do
  t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader)
  [ "$t" -gt 87 ] && hot=$((hot+1)) || hot=0
  for l in 0.25 0.1; do
    f=(results/ablation_generate/*@$l.json)
    if [ ${#f[@]} -eq 12 ] && [[ $sent != *" $l "* ]]; then
      scp -q -o BatchMode=yes "${f[@]}" "${ZBOOK:?set ZBOOK to user@host}":task-neuron-ablation/results/ablation_generate/ && sent+=" $l " && echo "$(date '+%F %T') copied size $l"
    fi
  done
  if [ $hot -ge 5 ]; then pkill -f "[a]blate.py generate"; echo "$(date '+%F %T') STOPPED: above 87 C for 5 min"; break; fi
  pgrep -f "[a]blate.py generate" >/dev/null || { echo "$(date '+%F %T') run ended"; break; }
  sleep 60
done
