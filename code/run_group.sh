#!/bin/bash
# LMVD 중복 그룹 분할에서 제안 모듈을 재측정한다.
#   목적 1: 기존 주 결과가 누수 없는 분할에서도 유지되는지 (빈칸 D)
#   목적 2: diag(비대각 제거, 파라미터 동일)로 관계 정보의 기여를 용량과 분리 (빈칸 C·G)
set -u
PY=/home/hyuneun/disk_b/miniconda3/bin/python
R=/home/hyuneun/disk_b/🟡facial-prodrome/results/bench
cd /home/hyuneun/disk_b/🟡facial-prodrome/code
export CUDA_VISIBLE_DEVICES=$1
shift
for h in "$@"; do
  echo "########## lmvd / $h"
  $PY -m bench.repeat_cv --corpus lmvd --group --repeats 3 \
      --models "$h,$h+full,$h+diag,$h+nocov" \
      --out $R/grp_lmvd_$h.csv
done
echo "########## GROUP $* ALLDONE"
