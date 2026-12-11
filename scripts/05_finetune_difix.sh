#!/bin/bash
# Stage 5 (one GPU job, ~45 min): fine-tune the released Difix U-Net on our training pairs (Difix-FT).
source "$(dirname "$0")/lib/env.sh"; cd "$REPO"
$GJ $PY src/fixers/difix_ft/finetune.py --pairs $DATA/pairs --scenes scene_20,scene_21,scene_22,scene_23,scene_24 \
    --val_scenes scene_19 --out $DATA/difix_ft --total_steps 4000 --minutes 42 --val_every 1000 > logs/difix_ft.log 2>&1
mkdir -p results/training; cp $DATA/difix_ft/ft_log.json results/training/difix_ft.json
