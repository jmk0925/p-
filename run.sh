#!/usr/bin/env bash
# 공통 실험 실행 스크립트 (macOS / Linux)
#   ./run.sh configs/stage1.yaml            실험 실행 + 리포트
#   ./run.sh configs/stage1.yaml --resume   중단된 실험 이어서 실행
# 로그: results/logs/<config>_<시각>.log
set -euo pipefail
cd "$(dirname "$0")"
CONFIG=${1:?usage: ./run.sh <config.yaml> [--resume] [--fail-fast]}
shift
# 계획서 9.2: CPU 스레드 수 통제 (BLAS/OpenMP 멀티스레드 비활성화)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PY=${PYTHON:-python3}
mkdir -p results/logs
LOG="results/logs/$(basename "${CONFIG%.*}")_$(date +%Y%m%d_%H%M%S).log"
echo "config=$CONFIG log=$LOG"
"$PY" -m aspt_bench run "$CONFIG" --report "$@" 2>&1 | tee "$LOG"
