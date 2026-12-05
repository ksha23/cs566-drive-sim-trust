# PLAN_3 C1 seed 2, the six folds Euler could not run (queued until Dec 11). Runs after chainY2.sh ends.
T=~/cs566/scratch_reftest; Y=$T/y; cd ~/cs566/proj/D; source scripts/lib/env.sh; export REPO
while kill -0 2310292 2>/dev/null; do sleep 60; done
log() { echo "$1 exit $2 $(date +%H:%M)" >> $T/y.status; }
run() { name=$1; limit=$2; shift 2; $GJ timeout $limit "$@" > $T/y_$name.log 2>&1; log $name $?; }
a() { python3 -c "import json;a=json.load(open(\"$Y/roots/$1/args.json\"));print(\",\".join(a[\"$2\"]))"; }
tr2() { t=$1; seed=$2; steps=$3; tag=$4; O=$Y/runs/${t}_s$seed; FT="$T/seeded_ft_v.py $seed all"
  [ -f $O/ft_log.json ] || run ${t}_s$seed 9000 $PY $FT --pairs $Y/roots/$t --scenes $(a $t scenes) --val_scenes $(a $t val) --out $O --total_steps $steps --minutes 150 --val_every 1000
  [ -f $Y/roots/$t/test_us.json ] && run ${t}_s${seed}_apply_us 1800 $PY src/fixers/apply.py $DATA/euvs/out x $Y/fixed/${t}_s$seed/euvs --meta $Y/roots/$t/test_us.json --methods difix_ft --ckpt $O/best_unet.pt --tag $tag --skip_existing
  [ -f $Y/roots/$t/test_in.json ] && run ${t}_s${seed}_apply_in 1800 $PY src/fixers/apply.py $DATA/mv2/out x $Y/fixed/${t}_s$seed/mv2 --meta $Y/roots/$t/test_in.json --methods difix_ft --ckpt $O/best_unet.pt --tag $tag --skip_existing
}
tr2 C1_euvs_f2 2 2000 ft_local_s2
for k in 0 1 2 3 4; do tr2 C1_mv2_f$k 2 2000 ft_local_s2; done
echo "SBEL C1S2 DONE" >> $T/y.status
