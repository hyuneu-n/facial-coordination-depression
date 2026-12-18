#!/bin/bash
set -u
PY=/home/hyuneun/disk_b/miniconda3/bin/python
cd /home/hyuneun/disk_b/🟡facial-prodrome/code
export CUDA_VISIBLE_DEVICES=$1
shift
for pair in "$@"; do
  c=${pair%%:*}; h=${pair##*:}
  $PY -m bench.prior_probe --corpus $c --host $h 2>&1 | grep PRIOR
done
echo '########## PRIOR ALLDONE'
