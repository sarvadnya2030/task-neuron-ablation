#!/bin/bash
# Laptop share of the accuracy run: unmodified model, then 25%, then 10%. Resumable. Stop: pkill -f "[a]blate.py generate"
cd "$(dirname "$0")"
pgrep -f "[a]blate.py generate" >/dev/null && { echo "already running"; exit 1; }
pgrep -x ollama >/dev/null && { echo "Ollama is running and would take GPU memory"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/usr/bin/python3 manifest.py ablate.py >/dev/null
setsid nohup systemd-inhibit --what=sleep:idle --who=ncl --why=run /usr/bin/python3 -u ablate.py generate --levels 0.25 0.10 --laptop-batch > results/generate_laptop.log 2>&1 < /dev/null &
pgrep -f "[n]vidia-smi --query-gpu=timestamp" >/dev/null || setsid nohup nvidia-smi --query-gpu=timestamp,temperature.gpu,utilization.gpu,memory.used,power.draw,clocks.sm --format=csv -l 60 > results/gpu_generate_laptop.csv 2>/dev/null < /dev/null &
echo started
