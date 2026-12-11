#!/bin/bash
# Stage 23: regenerate every summary, table, figure and headline number from the per-image results (CPU, about 30 minutes).
source "$(dirname "$0")/lib/env.sh"; cd "$REPO"
export CUDA_VISIBLE_DEVICES=
set -e
ROADS=scene_3,scene_4,scene_10,scene_11,scene_14,scene_15,scene_16,scene_17
t() { echo "$(date "+%H:%M") $*" >&2; "$@"; }
t $PY src/eval/more_scenes_summary.py > /dev/null
t $PY src/hugsim/summarize_closed_loop.py --out results/hugsim > /dev/null
t $PY src/hugsim/route_deviation.py --out results/hugsim > /dev/null
t bash scripts/15_heading_height.sh summary
t scripts/lib/ff_py.sh -m progressive.faithfusion.halluc_auroc --scenes $ROADS \
    --methods difix,difix_ref,nv_fixer,difix_ft,difix_reimpl_ref --out results/faithfusion > logs/ff_auroc.log
t $PY src/progressive/faithfusion/summary.py > /dev/null
t $PY src/eval/final_report.py > /dev/null
t $PY src/eval/midterm_checks.py > /dev/null
t $PY src/eval/key_numbers.py > /dev/null
echo "$(date '+%H:%M') done: results/final/key_numbers.json"
