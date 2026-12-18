#!/bin/bash
set -u
PY=/home/hyuneun/disk_b/miniconda3/bin/python
R=/home/hyuneun/disk_b/🟡facial-prodrome/results/bench
cd /home/hyuneun/disk_b/🟡facial-prodrome/code
export CUDA_VISIBLE_DEVICES=1
for spec in mud3:depdetector mud3:blstm mud3_aligned:depdetector mud3_aligned:blstm dvlog:depdetector dvlog:blstm; do
  c=${spec%%:*}; h=${spec##*:}
  echo "########## $c / $h"
  $PY -m bench.repeat_cv --corpus $c --repeats 3 --models "$h,$h+full" --out $R/recv_${c}_$h.csv
done
echo '########## RECV REST ALLDONE'
