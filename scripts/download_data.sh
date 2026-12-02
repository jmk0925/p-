#!/usr/bin/env bash
# UCI ML Repository 에서 데이터셋 10종을 data/raw/<이름>/ 에 받는다. 이미 있는 폴더는 건너뛴다.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW=data/raw
mkdir -p "$RAW"
while read -r name url; do
  [ -z "$name" ] && continue
  if [ -d "$RAW/$name" ] && [ -n "$(ls -A "$RAW/$name")" ]; then echo "skip $name"; continue; fi
  mkdir -p "$RAW/$name"
  echo "download $name"
  curl -fsSL -o "$RAW/$name/download.zip" "$url"
  (cd "$RAW/$name" && unzip -oq download.zip && rm download.zip)
  # 압축 안의 압축 처리
  find "$RAW/$name" -name '*.zip' | while read -r z; do (cd "$(dirname "$z")" && unzip -oq "$(basename "$z")" && rm "$(basename "$z")"); done
done <<'LIST'
secom https://archive.ics.uci.edu/static/public/179/secom.zip
wine_quality https://archive.ics.uci.edu/static/public/186/wine+quality.zip
steel_plates_faults https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip
seismic_bumps https://archive.ics.uci.edu/static/public/266/seismic+bumps.zip
hydraulic_systems https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip
breast_cancer_wdbc https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip
ionosphere https://archive.ics.uci.edu/static/public/52/ionosphere.zip
sonar https://archive.ics.uci.edu/static/public/151/connectionist+bench+sonar+mines+vs+rocks.zip
qsar_biodeg https://archive.ics.uci.edu/static/public/254/qsar+biodegradation.zip
diabetic_retinopathy https://archive.ics.uci.edu/static/public/329/diabetic+retinopathy+debrecen.zip
LIST
echo "verify checksums"
(cd "$RAW" && shasum -a 256 -c ../SHA256SUMS.txt --quiet) && echo "checksums OK"
