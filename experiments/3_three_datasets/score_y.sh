# PLAN_3 scoring on sbel (published scorers, through the GPU lock). usage: score_y.sh <stage name> <paralane arms...>
# US/India: all finished Y outputs (sbel and copied Euler runs) merged per method as symlinks, scored with x3_score.py.
# Para-Lane: the given arms (dirs in $T/arms) -> scores/y12_<stage>.json and lanes; then scores/y12.json and
# scores/lanes_y12/ are rebuilt from all stages (rows of different arms do not overlap).
T=~/cs566/scratch_reftest; Y=$T/y; cd ~/cs566/proj/D; source scripts/lib/env.sh; export REPO; ST=$1; shift
log() { echo "$1 exit $2 $(date +%H:%M)" >> $T/y.status; }
for ds in euvs mv2; do A=""
  for tag in mix newcity ft_local_s1 ft_local_s2; do dst=$Y/merged/$ds/$tag; rm -rf $dst; mkdir -p $dst
    for src in $Y/fixed/*/$ds/$tag $Y/euler/fixed/*/$ds/$tag; do [ -d $src ] && cp -rsn $src/. $dst/; done
    [ -n "$(find $dst -name "*.png" | head -1)" ] && A="$A $tag=$dst"; done
  [ -n "$A" ] && { $GJ $PY $T/x3_score.py $T/scores/y_$ds.json $ds $A > $T/y_score_$ds.log 2>&1; log score_$ds $?; }
done
if [ $# -gt 0 ]; then L=""; for a in "$@"; do L="$L $a=$T/arms/$a"; done
  $GJ $PY $T/score_arms.py $T/scores/y12_$ST.json all $L > $T/y_score_pl_$ST.log 2>&1; log score_pl_$ST $?
  $GJ bash $T/lanes_arms.sh $T/scores/lanes_y12_$ST $L > $T/y_lanes_$ST.log 2>&1; log lanes_$ST $?
fi
python3 - <<"PY"
import json, glob, os, shutil
T = os.path.expanduser("~/cs566/scratch_reftest/scores"); rows = []
for f in sorted(glob.glob(f"{T}/y12_*.json")): rows += [r for r in json.load(open(f)) if r["method"] != "raw"]
json.dump(rows, open(f"{T}/y12.json", "w")); os.makedirs(f"{T}/lanes_y12", exist_ok=True)
for d in sorted(glob.glob(f"{T}/lanes_y12_*")):
    for f in glob.glob(f"{d}/ntl_*.json"): shutil.copy(f, f"{T}/lanes_y12/" + os.path.basename(f)[:-5] + "_" + d.rsplit("_", 1)[1] + ".json")
print("y12 rows", len(rows))
PY
echo "score stage $ST done $(date +%H:%M)" >> $T/y.status
