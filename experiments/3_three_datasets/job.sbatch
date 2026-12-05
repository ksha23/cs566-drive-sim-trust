#!/bin/bash
#SBATCH -p interactive
#SBATCH --gres=gpu:1
#SBATCH --exclude=euler[01-10],euler16
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH -o logs/%x_%j.log
# usage: sbatch -J <name> -t <time> job.sbatch <task> <seed> [train|plapply|smoke]
# Idempotent: a requeued job skips finished steps (ft_log.json marks a finished training; apply skips existing images).
set -u
source $HOME/cs566/D/y/env_y.sh
T=$1; SEED=$2; MODE=${3:-train}; R=$Y/roots/$T; O=$Y/runs/${T}_s$SEED
[ -f $Y/skip_${T}_s$SEED ] && { echo "skipped (sbel has it)"; exit 0; }
echo "task $T seed $SEED mode $MODE host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) job ${SLURM_JOB_ID:-} start $(date)"
case $T in
  A_*) ST=6000; FT="$Y/y_ft.py $SEED"; TAG=mix;;
  B_*) ST=4000; FT="$Y/y_ft.py $SEED"; TAG=newcity;;
  C1_*) ST=2000; FT="$Y/code/scratch_reftest/seeded_ft_v.py $SEED all"; TAG=ft_local_s$SEED;;
esac
SC=$($PY -c "import json;print(\",\".join(json.load(open(\"$R/args.json\"))[\"scenes\"]))")
VA=$($PY -c "import json;print(\",\".join(json.load(open(\"$R/args.json\"))[\"val\"]))")
if [ "$MODE" = smoke ]; then O=$Y/runs/smoke_${T}; ST=20; fi
if [ "$MODE" != plapply ] && [ ! -f $O/ft_log.json ]; then
  $PY $FT --pairs $R --scenes $SC --val_scenes $VA --out $O --total_steps $ST --minutes 150 --val_every $([ $MODE = smoke ] && echo 10 || echo 1000) || exit 1
fi
F=$Y/fixed/${T}_s$SEED; [ "$MODE" = smoke ] && F=$Y/fixed/smoke_$T
if [ "$MODE" != plapply ]; then
  for d in us:euvs in:mv2; do t=$R/test_${d%%:*}.json; [ -f $t ] || continue
    if [ $MODE = smoke ]; then $PY -c "import json;json.dump(json.load(open(\"$t\"))[:4],open(\"$O/t4.json\",\"w\"))"; t=$O/t4.json; fi
    $PY $REPO/src/fixers/apply.py $Y/data/${d#*:}/out x $F/${d#*:} --meta $t --methods difix_ft --ckpt $O/best_unet.pt --tag $TAG --skip_existing || exit 1
  done
else
  $PY $Y/code/scratch_reftest/apply_arm.py $Y/data/pairs $F/paralane difix_ft $O/best_unet.pt $TAG || exit 1
fi
echo "finished $(date)"
