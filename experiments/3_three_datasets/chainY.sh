# PLAN_3 on sbel (RTX 3090), through the shared GPU lock: smoke, A fold 0 (train, US/India test, Para-Lane 8 roads), then C2.
T=~/cs566/scratch_reftest; Y=$T/y; cd ~/cs566/proj/D; source scripts/lib/env.sh; export REPO
log() { echo "$1 exit $2 $(date +%H:%M)" >> $T/y.status; }
run() { name=$1; limit=$2; shift 2; $GJ timeout $limit "$@" > $T/y_$name.log 2>&1; log $name $?; }
a() { R=$Y/roots/$1; python3 -c "import json;a=json.load(open(\"$R/args.json\"));print(\",\".join(a[\"$2\"]))"; }
# smoke: 20 steps of the mixed recipe
run smoke 1200 $PY $Y/y_ft.py 0 --pairs $Y/roots/A_f0 --scenes $(a A_f0 scenes) --val_scenes $(a A_f0 val) --out $Y/runs/smoke_A_f0 --total_steps 20 --minutes 10 --val_every 10
[ -f $Y/runs/smoke_A_f0/ft_log.json ] || { echo "SMOKE FAILED" >> $T/y.status; exit 1; }
# A fold 0
run A_f0 7200 $PY $Y/y_ft.py 0 --pairs $Y/roots/A_f0 --scenes $(a A_f0 scenes) --val_scenes $(a A_f0 val) --out $Y/runs/A_f0_s0 --total_steps 6000 --minutes 150 --val_every 1000
run A_f0_apply_us 1800 $PY src/fixers/apply.py $DATA/euvs/out x $Y/fixed/A_f0_s0/euvs --meta $Y/roots/A_f0/test_us.json --methods difix_ft --ckpt $Y/runs/A_f0_s0/best_unet.pt --tag mix --skip_existing
run A_f0_apply_in 1800 $PY src/fixers/apply.py $DATA/mv2/out x $Y/fixed/A_f0_s0/mv2 --meta $Y/roots/A_f0/test_in.json --methods difix_ft --ckpt $Y/runs/A_f0_s0/best_unet.pt --tag mix --skip_existing
run A_f0_apply_pl 7200 $PY $T/apply_arm.py $DATA/pairs $T/arms difix_ft $Y/runs/A_f0_s0/best_unet.pt y_mix
# C2: X1 two-road subsets, seeds 1 and 2 (same arguments as chainX.sh)
VV="--val_scenes scene_19 --total_steps 4000 --minutes 42 --val_every 1000"
for s in 1 2; do for sub in r20_21:scene_20,scene_21 r23_24:scene_23,scene_24; do n=${sub%%:*}_s$s
  run x_$n 5400 $PY $T/seeded_ft_v.py $s all --pairs $DATA/pairs --scenes ${sub#*:} --out $T/x12/$n $VV
  run x_${n}_apply 7200 $PY $T/apply_arm.py $DATA/pairs $T/arms difix_ft $T/x12/$n/best_unet.pt x_$n
done; done
echo "SBEL Y DONE" >> $T/y.status
