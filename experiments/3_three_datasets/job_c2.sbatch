#!/bin/bash
#SBATCH -p interactive
#SBATCH --gres=gpu:1
#SBATCH --exclude=euler[01-10],euler16
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH -o logs/%x_%j.log
# PLAN_3 C2 on Euler: X1 two-road subset, given seed, same arguments as chainX.sh; then the eight test roads.
# usage: sbatch -J y_C2_<sub>_s<seed> job_c2.sbatch <sub e.g. r20_21> <roads e.g. scene_20,scene_21> <seed>
set -u; source $HOME/cs566/D/y/env_y.sh
S=$1; R=$2; SEED=$3; n=${S}_s$SEED; O=$Y/runs/C2_$n
echo "task C2 $n host $(hostname) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) job ${SLURM_JOB_ID:-} start $(date)"
[ -f $O/ft_log.json ] || $PY $Y/code/scratch_reftest/seeded_ft_v.py $SEED all --pairs $Y/data/pairs --scenes $R --out $O --val_scenes scene_19 --total_steps 4000 --minutes 42 --val_every 1000 || exit 1
$PY $Y/code/scratch_reftest/apply_arm.py $Y/data/pairs $Y/fixed/C2_$n difix_ft $O/best_unet.pt x_$n || exit 1
echo "finished $(date)"
