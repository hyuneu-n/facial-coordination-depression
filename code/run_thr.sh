#!/bin/bash
# 임계값을 검증셋에서 고르면 AUC 이득이 F1 이득으로 이어지는가?
set -u
PY=/home/hyuneun/disk_b/miniconda3/bin/python
R=/home/hyuneun/disk_b/🟡facial-prodrome/results/bench
cd /home/hyuneun/disk_b/🟡facial-prodrome/code
export CUDA_VISIBLE_DEVICES=$1
C=$2; shift 2
for h in "$@"; do
  echo "########## $C / host=$h (임계값 비교)"
  $PY -m bench.repeat_cv --corpus $C --repeats 3 --models "$h,$h+full" --out $R/thr_${C}_$h.csv
done
echo "########## THR $C ALLDONE ($*)"
