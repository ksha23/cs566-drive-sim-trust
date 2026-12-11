#!/bin/bash
# Our trainer vs the official one on the same data, one GPU job each (the official one without the reference view, which OOMs on 24 GB).
H=$(cd $(dirname $0); pwd); DX=${CS566D_DATA:-$HOME/cs566/data/D}/difix_reimpl; GJ=${CS566D_GPUJOB:-$HOME/cs566/gpujob.sh}; [ -n "${CS566D_GPUJOB:-}" ] || [ -x "$GJ" ] || GJ=env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case $1 in
  ours)     $GJ bash $H/run_ours.sh $DX/ours_matched 1801 --minutes 57 --val_every 300 >> $DX/ours_matched.log 2>&1 ;;
  official) $GJ timeout 3500 bash $H/run_official.sh $DX/official_matched 1801 --checkpointing_steps 600 --data_height 448 --data_width 768 --no_mv --dataset_path=$DX/driving_pairs_noref.json >> $DX/official_matched.log 2>&1 ;;
  ours448)  $GJ bash $H/run_ours.sh $DX/ours_matched448 1801 --minutes 57 --val_every 300 --size 448x768 --no_ref >> $DX/ours_matched448.log 2>&1 ;;
esac
