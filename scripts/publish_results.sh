#!/usr/bin/env bash
# 실험 결과 요약을 GitHub 의 results 브랜치에 올린다 (코드가 있는 main 은 건드리지 않음).
#
#   scripts/publish_results.sh exp5_missing          results/exp5_missing_report 를 올림
#   scripts/publish_results.sh exp5_missing "메모"   커밋 메시지에 메모 추가
#   WITH_DB=1 scripts/publish_results.sh exp1_all    SQLite 원본(노드 로그 포함)도 gzip 으로 함께 올림
#
# 올리는 것 : report.md, 요약 CSV, (결손 실험이면) 대시보드용 robust.csv·scenarios.csv, meta.txt
# 올리지 않는 것 : SQLite 원본(기본값, 용량이 커서 git 기록이 불어남), 로그, 원본 데이터
#   팀원이 노드 로그 등 원본이 필요하면 WITH_DB=1 로 <실험이름>.sqlite.gz 를 함께 올린다 (GitHub 한도 100MB).
# 보는 곳 : https://github.com/jmk0925/p-/tree/results/reports
#
# 서버(공용 계정)에서는 ~/.ssh/p_deploy_key (이 저장소 전용 배포 키)로 푸시한다.
# 키가 없으면 origin 의 기존 인증(개인 Mac 의 gh 로그인 등)을 쓴다.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${1:?usage: scripts/publish_results.sh <실험이름> [메모]}
NOTE=${2:-}
WHO=${ASPT_USER:-unknown}
REPORT="results/${NAME}_report"
DB="results/${NAME}.sqlite"
BRANCH=results
WT=.results_branch
KEY=${PUBLISH_SSH_KEY:-$HOME/.ssh/p_deploy_key}
SSH_URL=git@github.com:jmk0925/p-.git

[ -d "$REPORT" ] || { echo "없음: $REPORT  (./run.sh 로 실험을 먼저 돌리세요)"; exit 1; }
if [ "$WHO" = unknown ]; then
  echo "주의: ASPT_USER 가 비어 있습니다. 누가 올렸는지 남기려면 export ASPT_USER=이름 후 다시 실행하세요."
fi

if [ -f "$KEY" ]; then
  export GIT_SSH_COMMAND="ssh -i $KEY -o IdentitiesOnly=yes"
  REMOTE=$SSH_URL
else
  REMOTE=origin
fi

# results 브랜치 작업 폴더 준비 (프로젝트 안의 숨김 폴더, .gitignore 대상)
if [ ! -d "$WT" ]; then
  git fetch -q "$REMOTE" "$BRANCH:refs/remotes/origin/$BRANCH" 2>/dev/null || true
  git show-ref -q "refs/remotes/origin/$BRANCH" || { echo "GitHub 에 $BRANCH 브랜치가 없거나 접근할 수 없습니다."; exit 1; }
  git worktree add -q -B "$BRANCH" "$WT" "origin/$BRANCH"
fi
git -C "$WT" fetch -q "$REMOTE" "$BRANCH:refs/remotes/origin/$BRANCH" 2>/dev/null || true
if git -C "$WT" show-ref -q "refs/remotes/origin/$BRANCH"; then
  git -C "$WT" reset -q --hard "origin/$BRANCH"
fi

OUT="$WT/reports/$NAME"
rm -rf "$OUT" && mkdir -p "$OUT"
cp "$REPORT"/*.md "$REPORT"/*.csv "$OUT"/ 2>/dev/null || true
if [ -f "$DB" ] && [ -f "$REPORT/robustness.csv" ]; then
  PY=${PYTHON:-python3}
  "$PY" scripts/export_dashboard.py "$DB" "$OUT/dashboard" >/dev/null && echo "대시보드용 CSV 생성: $OUT/dashboard"
fi
if [ "${WITH_DB:-0}" = 1 ] && [ -f "$DB" ]; then
  # 컴퓨터 이름(host)은 공개 저장소에 올리지 않는다: 사본에서 지운 뒤 압축
  TMPDB=$(mktemp)
  "${PYTHON:-python3}" - "$DB" "$TMPDB" <<'PY'
import shutil, sqlite3, sys
shutil.copy(sys.argv[1], sys.argv[2])
con = sqlite3.connect(sys.argv[2]); con.execute("UPDATE experiments SET host=NULL"); con.commit(); con.close()
PY
  gzip -9 -c "$TMPDB" > "$OUT/$NAME.sqlite.gz"; rm -f "$TMPDB"
  SZ=$(wc -c < "$OUT/$NAME.sqlite.gz")
  if [ "$SZ" -gt 95000000 ]; then
    rm "$OUT/$NAME.sqlite.gz"; echo "SQLite 압축본이 95MB를 넘어 올리지 않습니다 ($SZ bytes)."
  else
    echo "SQLite 원본 포함: $OUT/$NAME.sqlite.gz ($((SZ / 1024)) KB)"
  fi
fi
COMMIT=$(git rev-parse --short HEAD)
{
  echo "experiment: $NAME"
  echo "published_by: $WHO"
  echo "published_at: $(date '+%Y-%m-%d %H:%M:%S %z')"
  echo "code_commit: $COMMIT  (main 브랜치의 이 커밋 코드로 실행)"
  [ -n "$NOTE" ] && echo "note: $NOTE"
} > "$OUT/meta.txt"

# 목록 페이지
{
  echo "# 실험 결과"
  echo
  echo "서버에서 \`scripts/publish_results.sh <실험이름>\` 으로 올린 결과입니다. 각 폴더의 report.md 를 여세요."
  echo
  echo "| 실험 | 올린 사람 | 올린 시각 | 코드 커밋 | 메모 |"
  echo "|---|---|---|---|---|"
  for m in "$WT"/reports/*/meta.txt; do
    d=$(basename "$(dirname "$m")")
    g() { grep "^$1:" "$m" | head -1 | cut -d' ' -f2- ; }
    echo "| [$d]($d/report.md) | $(g published_by) | $(g published_at) | $(g code_commit | cut -d' ' -f1) | $(g note) |"
  done
} > "$WT/reports/README.md"
[ -f "$WT/README.md" ] || printf '# results 브랜치\n\n실험 결과 요약만 담는 브랜치입니다. 코드는 main 브랜치에 있습니다. [reports/](reports/README.md)\n' > "$WT/README.md"

git -C "$WT" add -A
if git -C "$WT" diff --cached --quiet; then
  echo "바뀐 결과가 없어 올리지 않았습니다."
  exit 0
fi
git -C "$WT" -c user.name="${GIT_AUTHOR_NAME:-$(git config user.name || echo aspt-server)}" \
  -c user.email="${GIT_AUTHOR_EMAIL:-$(git config user.email || echo aspt-server@localhost)}" \
  commit -q -m "results: $NAME by $WHO${NOTE:+ — $NOTE}"
git -C "$WT" push -q "$REMOTE" "$BRANCH:$BRANCH"
echo "올림: https://github.com/jmk0925/p-/tree/$BRANCH/reports/$NAME"
