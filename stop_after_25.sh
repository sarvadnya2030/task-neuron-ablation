#!/bin/bash
# Stop the laptop run once the 25% size is complete and copied; the ZBook does 10%.
cd "$(dirname "$0")"
until grep -q "copied size 0.25" results/guard.log; do pgrep -f "[a]blate.py generate" >/dev/null || exit; sleep 60; done
pkill -f "[a]blate.py generate"; pkill -f "[n]vidia-smi --query-gpu=timestamp,temperature.gpu"
echo "$(date '+%F %T') laptop stopped after size 0.25" >> results/guard.log
