# usage: lanes_arms.sh <outdir> name=root ...   CLRNet lanes + lane F1 for existing outputs only (own output folder; cached real detections are read)
set -e; T=~/cs566/scratch_reftest; cd ~/cs566/proj/D; source scripts/lib/env.sh; O=$1; shift; mkdir -p $O
export XDG_CACHE_HOME=$SMOKE/cache TORCH_HOME=$SMOKE/cache/torch; LP=$DATA/lanes/env/bin/python
for s in scene_3 scene_4 scene_10 scene_11 scene_14 scene_15 scene_16 scene_17; do
  ARGS=""
  for a in "$@"; do n=${a%%=*}; r=${a#*=}
    (cd $r && find $s -name "*.png" 2>/dev/null | sort) | sed "s|^|$r/|" > $O/list_${s}_$n.txt
    [ -s $O/list_${s}_$n.txt ] || continue
    $LP src/eval/lanes/clrnet_infer.py --list $O/list_${s}_$n.txt --root $r --out $O/${s}_$n.json
    ARGS="$ARGS --method $n=$O/${s}_$n.json"
  done
  [ -n "$ARGS" ] && $PY src/eval/lanes/ntl_iou.py --pairs $DATA/pairs --scene $s --real $DATA/lanes/out/$s/real.json $ARGS --out $O/ntl_$s.json
done; echo lanes-done
