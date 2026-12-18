#!/bin/bash
# 보고 기준을 일치시켜 전 조건 재측정.
# [A] 반복별 평균 차이  [B] 합친 예측의 차이 + 신뢰구간 을 모두 출력한다.
set -u
PY=/home/hyuneun/disk_b/miniconda3/bin/python
R=/home/hyuneun/disk_b/🟡facial-prodrome/results/bench
cd /home/hyuneun/disk_b/🟡facial-prodrome/code
export CUDA_VISIBLE_DEVICES=$1
C=$2; shift 2
for h in "$@"; do
  echo "########## $C / $h"
  $PY -m bench.repeat_cv --corpus $C --repeats 3 --models "$h,$h+full" --out $R/recv_${C}_$h.csv
done
echo "########## RECV $C ALLDONE"
