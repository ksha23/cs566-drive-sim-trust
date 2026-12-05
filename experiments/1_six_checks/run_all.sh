# One sequential queue (replaces chain1-4). Each GPU step takes the shared lock by itself; the time limit covers the step, not the wait.
T=~/cs566/scratch_reftest; cd ~/cs566/proj/D; source scripts/lib/env.sh; mkdir -p $T/scores; export REPO NVF=$REPO/src/fixers/nv_fixer
log() { echo "$1 exit $2 $(date +%H:%M)" >> $T/master.status; }
run() { name=$1; limit=$2; shift 2; $GJ timeout $limit "$@" > $T/$name.log 2>&1; log $name $?; }
VENV="env HF_HOME=$SMOKE/hf TORCH_HOME=$SMOKE/cache/torch XDG_CACHE_HOME=$SMOKE/cache PYTHONPATH=$REPO/src $DATA/difix_reimpl/venv/bin/python"
R=src/fixers/nv_fixer/run.sh; RO="bash src/fixers/difix_reimpl/run_ours.sh"
E1=""; for f in difix_ref difix_reimpl; do for c in A A2 B C D; do E1="$E1 ${f}_$c=$T/out/$f/$c"; done; done; E1="$E1 stored_difix=$DATA/fixed/difix"
while pgrep -f "score_arms.py .*parity.json" > /dev/null; do sleep 30; done
run e1_difixref 9000 bash $T/e1_difixref.sh
run s1_score 5400 $PY $T/score_arms.py $T/scores/e1.json sub4 $E1
run s1_lanes 5400 bash $T/lanes_arms.sh $T/scores/lanes_e1 $E1
run e3_apply 7200 $VENV $T/apply_arm.py $DATA/pairs $T/arms reimpl_noref $T/reimpl_noref/best.pt reimpl_noref
run e6_smoke 1800 $R $T/e6_harm.py $T/harm_smoke 8
run e4_train 5400 $R $T/e4_fixer_ft.py --out $T/fixer_ft --steps 4000 --minutes 58
run e4_apply 3600 $R $T/apply_fixer_ft.py $T/fixer_ft/best.pt $T/arms/fixer_ft
for s in 1 2; do
  run e5_reimpl_s$s 5400 $RO $T/reimpl_s$s 1801 --seed $s --val_every 300 --minutes 57
  run e5_reimpl_apply_s$s 7200 $VENV $T/apply_arm.py $DATA/pairs $T/arms reimpl $T/reimpl_s$s/best.pt reimpl_s$s
  run e5_ft_s$s 5400 $PY $T/seeded_ft.py $s --pairs $DATA/pairs --scenes scene_20,scene_21,scene_22,scene_23,scene_24 --val_scenes scene_19 --out $T/ft_s$s --total_steps 4000 --minutes 42 --val_every 1000
  run e5_ft_apply_s$s 7200 $PY $T/apply_arm.py $DATA/pairs $T/arms difix_ft $T/ft_s$s/best_unet.pt ft_s$s
done
A=""; for n in reimpl_noref reimpl_s1 reimpl_s2 ft_s1 ft_s2 fixer_ft; do [ -d $T/arms/$n ] && A="$A $n=$T/arms/$n"; done
run s2_score 10800 $PY $T/score_arms.py $T/scores/e345.json all $A
run s2_lanes 5400 bash $T/lanes_arms.sh $T/scores/lanes_e345 $A
echo "ALL DONE" >> $T/master.status
