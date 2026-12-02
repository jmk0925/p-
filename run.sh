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
# 공용 서버 계정: 누가 돌렸는지 남긴다 (export ASPT_USER=이름)
WHO=${ASPT_USER:-unknown}
[ "$WHO" = unknown ] && echo "주의: ASPT_USER 가 비어 있습니다. export ASPT_USER=이름 을 먼저 실행하세요."
mkdir -p results/logs
LOG="results/logs/$(basename "${CONFIG%.*}")_${WHO}_$(date +%Y%m%d_%H%M%S).log"
echo "config=$CONFIG user=$WHO log=$LOG"
[ -f results/runs.tsv ] || printf 'started\tuser\tconfig\tcode_commit\tstatus\tlog\n' > results/runs.tsv
START=$(date '+%Y-%m-%d %H:%M:%S')
COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo none)
set +e
"$PY" -m aspt_bench run "$CONFIG" --report "$@" 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
set -e
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$START" "$WHO" "$CONFIG" "$COMMIT" "$([ $RC -eq 0 ] && echo done || echo "failed($RC)")" "$LOG" >> results/runs.tsv
exit $RC
