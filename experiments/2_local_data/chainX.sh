# Experiments X1-X3 (PLAN_2.txt), one GPU step at a time through the shared lock. X3 first.
T=~/cs566/scratch_reftest; cd ~/cs566/proj/D; source scripts/lib/env.sh; export REPO; mkdir -p $T/scores
log() { echo "$1 exit $2 $(date +%H:%M)" >> $T/x.status; }
run() { name=$1; limit=$2; shift 2; $GJ timeout $limit "$@" > $T/$name.log 2>&1; log $name $?; }
FT="$PY $T/seeded_ft_v.py"; E=$DATA/euvs; V=$DATA/mv2; X=$T/x3
# --- smoke: 20 steps on one fold, then apply to 4 items
run x3_smoke 900 $FT 0 all --pairs $X/euvs_f0 --scenes tr1,tr2 --val_scenes tr1 --out $X/smoke --total_steps 20 --minutes 10 --val_every 10
python3 - <<'PY'
import json, os
X = os.path.expanduser("~/cs566/scratch_reftest/x3"); m = json.load(open(f"{X}/euvs_f0/test_meta.json"))[:4]; json.dump(m, open(f"{X}/smoke_meta.json", "w"))
PY
run x3_smoke_apply 900 $PY src/fixers/apply.py $E/out x $X/fixed_smoke --meta $X/smoke_meta.json --methods difix_ft --ckpt $X/smoke/best_unet.pt --tag ft_local
if [ ! -f $X/smoke/best_unet.pt ] || [ $(find $X/fixed_smoke -name "*.png" | wc -l) -lt 4 ]; then echo "X3 SMOKE FAILED" >> $T/x.status; else
for k in 0 1 2; do
  tr=$(python3 -c "print(','.join(f'tr{j}' for j in range(3) if j != $k))"); run x3_euvs_f$k 3000 $FT 0 all --pairs $X/euvs_f$k --scenes $tr --val_scenes ${tr%%,*} --out $X/euvs_f$k/ft --total_steps 2000 --minutes 40 --val_every 1000
  run x3_euvs_apply_f$k 1800 $PY src/fixers/apply.py $E/out x $X/fixed_euvs --meta $X/euvs_f$k/test_meta.json --methods difix_ft --ckpt $X/euvs_f$k/ft/best_unet.pt --tag ft_local
done
for k in 0 1 2 3 4; do
  tr=$(python3 -c "print(','.join(f'tr{j}' for j in range(5) if j != $k))"); run x3_mv2_f$k 3000 $FT 0 all --pairs $X/mv2_f$k --scenes $tr --val_scenes ${tr%%,*} --out $X/mv2_f$k/ft --total_steps 2000 --minutes 40 --val_every 1000
  run x3_mv2_apply_f$k 1800 $PY src/fixers/apply.py $V/out x $X/fixed_mv2 --meta $X/mv2_f$k/test_meta.json --methods difix_ft --ckpt $X/mv2_f$k/ft/best_unet.pt --tag ft_local
done; fi
python3 - <<'PY'
import json, os
D = os.path.expanduser("~/cs566/data/D"); X = os.path.expanduser("~/cs566/scratch_reftest/x3"); L = []
for m in json.load(open(f"{D}/euvs/out/L3/meta_all.json")): L.append(f"{D}/euvs/out/{m['path']}\t{X}/fixed_euvs/harmonizer/{m['path']}")
for d in ("car2scooty", "scooty2car"):
    for m in json.load(open(f"{D}/mv2/out/{d}/meta_all.json")):
        if m["kind"] == "cross": L.append(f"{D}/mv2/out/{m['path']}\t{X}/fixed_mv2/harmonizer/{m['path']}")
open(f"{X}/harm_list.txt", "w").write("\n".join(L) + "\n")
PY
run x3_harm 5400 src/fixers/nv_fixer/run.sh $T/harm_list.py $X/harm_list.txt
A="ft_local=$X/fixed_euvs/ft_local harmonizer=$X/fixed_euvs/harmonizer"; B="ft_local=$X/fixed_mv2/ft_local harmonizer=$X/fixed_mv2/harmonizer"
for m in difix difix_ref nv_fixer difix_ft difix_reimpl_ref; do A="$A $m=$E/fixed/$m"; B="$B $m=$V/fixed/$m"; done
run x3_score_euvs 3600 $PY $T/x3_score.py $T/scores/x3_euvs.json euvs $A
run x3_score_mv2 3600 $PY $T/x3_score.py $T/scores/x3_mv2.json mv2 $B
echo "X3 DONE" >> $T/x.status
# --- X2: pair types (five roads)
S5=scene_20,scene_21,scene_22,scene_23,scene_24; VV="--val_scenes scene_19 --total_steps 4000 --minutes 42 --val_every 1000"
x() { n=$1; seed=$2; var=$3; sc=$4; run x_$n 5400 $FT $seed $var --pairs $DATA/pairs --scenes $sc --out $T/x12/$n $VV; run x_${n}_apply 7200 $PY $T/apply_arm.py $DATA/pairs $T/arms difix_ft $T/x12/$n/best_unet.pt x_$n; }
mkdir -p $T/x12
x nolane_s0 0 underfit,cycle,identity $S5; x nolane_s1 1 underfit,cycle,identity $S5; x lane_s0 0 full $S5
# --- X1: how many roads
x r20 0 all scene_20; x r22 0 all scene_22; x r24 0 all scene_24; x r20_21 0 all scene_20,scene_21; x r23_24 0 all scene_23,scene_24; x r20_21_22 0 all scene_20,scene_21,scene_22; x r22_23_24 0 all scene_22,scene_23,scene_24
L=""; for n in nolane_s0 nolane_s1 lane_s0 r20 r22 r24 r20_21 r23_24 r20_21_22 r22_23_24; do [ -d $T/arms/x_$n ] && L="$L x_$n=$T/arms/x_$n"; done
run x12_score 14400 $PY $T/score_arms.py $T/scores/x12.json all $L
run x12_lanes 7200 bash $T/lanes_arms.sh $T/scores/lanes_x12 $L
echo "ALL DONE" >> $T/x.status
