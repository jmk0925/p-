#!/usr/bin/env bash
# 실험 여러 개를 순서대로 돌린다. 앞 실험이 끝나야 다음 실험이 시작된다(시간 측정이 서로 섞이지 않게).
#
#   nohup scripts/run_queue.sh configs/a.yaml configs/b.yaml > /dev/null 2>&1 &
#   nohup scripts/run_queue.sh configs/exp3_robustness.yaml:resume > /dev/null 2>&1 &   이어서 실행(--resume)
#   WAIT_FOR=exp_final nohup scripts/run_queue.sh configs/a.yaml > /dev/null 2>&1 &     지금 도는 exp_final 이 끝난 뒤 시작
#   PUBLISH=1 ...                                                                        각 실험이 끝나면 결과도 올림
#
# 진행 기록: results/logs/queue_<시각>.log, results/runs.tsv
set -uo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { echo "usage: scripts/run_queue.sh <config.yaml>[:resume] ..."; exit 1; }
mkdir -p results/logs
QLOG="results/logs/queue_$(date +%Y%m%d_%H%M%S).log"
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$QLOG"; }

if [ -n "${WAIT_FOR:-}" ]; then
  say "기다림: '${WAIT_FOR}' 실행이 끝날 때까지"
  while pgrep -f "configs/${WAIT_FOR}" > /dev/null; do sleep 60; done
fi

for item in "$@"; do
  cfg=${item%%:*}
  extra=()
  [ "$item" != "$cfg" ] && [ "${item##*:}" = resume ] && extra=(--resume)
  [ -f "$cfg" ] || { say "없음: $cfg (건너뜀)"; continue; }
  say "시작: $cfg ${extra[*]+${extra[*]}}"
  ./run.sh "$cfg" ${extra[@]+"${extra[@]}"} > /dev/null 2>&1
  rc=$?
  say "끝: $cfg (exit $rc)"
  if [ "$rc" -eq 0 ] && [ "${PUBLISH:-0}" = 1 ]; then
    name=$(python3 -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['experiment']['name'])" "$cfg")
    PYTHONPATH=src ${PYTHON:-python3} -m aspt_bench report "results/${name}.sqlite" > /dev/null 2>&1
    WITH_DB=1 scripts/publish_results.sh "$name" "자동 실행(run_queue)" >> "$QLOG" 2>&1 && say "올림: $name"
  fi
done
say "대기열 완료"
