#!/bin/bash
# coordination 자체가 기여의 원천인지 확정한다.
#   +full  : 윈도우 공분산 -> SPD -> GRU
#   +nocov : 공분산 대신 윈도우별 특징 평균 -> GRU  (동일 용량, 관계정보만 제거)
# full > nocov 여야 공분산 구조가 핵심이라고 말할 수 있다.
# 같은 fold 를 공유하도록 한 번의 실행에 세 모델을 함께 넣는다.
set -u
PY=/home/hyuneun/disk_b/miniconda3/bin/python
R=/home/hyuneun/disk_b/🟡facial-prodrome/results/bench
cd /home/hyuneun/disk_b/🟡facial-prodrome/code
export CUDA_VISIBLE_DEVICES=$1
C=$2; shift 2
for h in "$@"; do
  echo "########## $C / host=$h  (base vs full vs nocov)"
  $PY -m bench.repeat_cv --corpus $C --repeats 3 \
    --models "$h+nocov,$h,$h+full" \
    --out $R/nocov_${C}_$h.csv
done
echo "########## NOCOV $C ALLDONE ($*)"
