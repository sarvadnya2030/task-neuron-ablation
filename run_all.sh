#!/bin/bash
# Runs every stage in order; each resumes or skips finished work; stops at the first failure.
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
step() { echo "== $(date '+%F %T') $*"; /usr/bin/python3 manifest.py "$1"; /usr/bin/python3 -u "$@" || { echo "FAILED: $*"; exit 1; }; }
step evaluate.py
[ -e results/activations/style_math_short.npz ] || { step collect.py --limit 3; step collect.py; }
step analyze.py
step ablate.py loss
step ablate.py generate
