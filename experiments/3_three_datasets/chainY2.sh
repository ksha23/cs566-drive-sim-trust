# PLAN_3 on sbel, reordered 12:45 (Euler full): B first, then A folds 1-4, C2, C1. A task is skipped if y/skip_<task> exists (taken by Euler).
T=~/cs566/scratch_reftest; Y=$T/y; cd ~/cs566/proj/D; source scripts/lib/env.sh; export REPO
log() { echo "$1 exit $2 $(date +%H:%M)" >> $T/y.status; }
run() { name=$1; limit=$2; shift 2; $GJ timeout $limit "$@" > $T/y_$name.log 2>&1; log $name $?; }
a() { python3 -c "import json;a=json.load(open(\"$Y/roots/$1/args.json\"));print(\",\".join(a[\"$2\"]))"; }
skip() { [ -f $Y/skip_$1 ] && { echo "$1 skipped (Euler) $(date +%H:%M)" >> $T/y.status; return 0; }; return 1; }
tr() { t=$1; seed=$2; steps=$3; tag=$4; skip $t && return; O=$Y/runs/${t}_s$seed
  case $t in C1_*) FT="$T/seeded_ft_v.py $seed all";; *) FT="$Y/y_ft.py $seed";; esac
  [ -f $O/ft_log.json ] || run ${t}_s$seed 9000 $PY $FT --pairs $Y/roots/$t --scenes $(a $t scenes) --val_scenes $(a $t val) --out $O --total_steps $steps --minutes 150 --val_every 1000
  [ -f $Y/roots/$t/test_us.json ] && run ${t}_s${seed}_apply_us 1800 $PY src/fixers/apply.py $DATA/euvs/out x $Y/fixed/${t}_s$seed/euvs --meta $Y/roots/$t/test_us.json --methods difix_ft --ckpt $O/best_unet.pt --tag $tag --skip_existing
  [ -f $Y/roots/$t/test_in.json ] && run ${t}_s${seed}_apply_in 1800 $PY src/fixers/apply.py $DATA/mv2/out x $Y/fixed/${t}_s$seed/mv2 --meta $Y/roots/$t/test_in.json --methods difix_ft --ckpt $O/best_unet.pt --tag $tag --skip_existing
}
tr B_pl 0 4000 newcity
run B_pl_apply_pl 7200 $PY $T/apply_arm.py $DATA/pairs $T/arms difix_ft $Y/runs/B_pl_s0/best_unet.pt y_newcity
run A_f0_apply_in 1800 $PY src/fixers/apply.py $DATA/mv2/out x $Y/fixed/A_f0_s0/mv2 --meta $Y/roots/A_f0/test_in.json --methods difix_ft --ckpt $Y/runs/A_f0_s0/best_unet.pt --tag mix --skip_existing
run A_f0_apply_pl 7200 $PY $T/apply_arm.py $DATA/pairs $T/arms difix_ft $Y/runs/A_f0_s0/best_unet.pt y_mix
tr B_us 0 4000 newcity; tr B_in 0 4000 newcity
for k in 1 2 3 4; do tr A_f$k 0 6000 mix; done
VV="--val_scenes scene_19 --total_steps 4000 --minutes 42 --val_every 1000"
for s in 1 2; do for sub in r20_21:scene_20,scene_21 r23_24:scene_23,scene_24; do n=${sub%%:*}_s$s
  skip x_$n && continue
  run x_$n 5400 $PY $T/seeded_ft_v.py $s all --pairs $DATA/pairs --scenes ${sub#*:} --out $T/x12/$n $VV
  run x_${n}_apply 7200 $PY $T/apply_arm.py $DATA/pairs $T/arms difix_ft $T/x12/$n/best_unet.pt x_$n
done; done
for s in 1 2; do for k in 0 1 2; do tr C1_euvs_f$k $s 2000 ft_local_s$s; done; for k in 0 1 2 3 4; do tr C1_mv2_f$k $s 2000 ft_local_s$s; done; done
echo "SBEL Y DONE" >> $T/y.status
