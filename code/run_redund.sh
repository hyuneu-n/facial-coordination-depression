#!/bin/bash
# 가설: 모듈 이득은 host 표현과의 **중복도에 반비례**한다.
# 중복도를 실제 이득과 대조해 '붙이기 전 예측 가능성'을 확인한다.
set -u
PY=/home/hyuneun/disk_b/miniconda3/bin/python
cd /home/hyuneun/disk_b/🟡facial-prodrome/code
export CUDA_VISIBLE_DEVICES=$1
shift
for pair in "$@"; do
  c=${pair%%:*}; h=${pair##*:}
  $PY -m bench.redundancy --corpus $c --host $h 2>&1 | grep RESULT
done
echo '########## REDUND ALLDONE'
