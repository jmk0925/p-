# Adaptive SPS — 공통 데이터 전처리·평가 환경

계획서 9장(공통 실험 조건)·10장(실험 자동화)에 따른 공통 실행 환경. 모든 모델은 **같은 fold, 같은 전처리, 같은 결손 마스크, 같은 지표**로 평가된다.

## 빠른 시작

```bash
cd ~/adaptive_sps
pip install -r requirements.txt                # 또는 pip install -e ".[dev]"
python3 -m pytest -q                           # PYTHONPATH 설정은 pyproject 가 처리
./run.sh configs/smoke.yaml                    # 1분 내외 동작 확인 → results/smoke_report/report.md
```

`run.sh` 를 쓰지 않을 때: `PYTHONPATH=src python3 -m aspt_bench <command>`

| 명령 | 용도 |
|---|---|
| `data [이름...] [--all]` | 데이터셋 로드·요약 확인 |
| `build-cache` | Hydraulic 특성 추출 캐시, fold 인덱스(`data/splits/`) 생성 |
| `check-model aspt.spt:SPT --params '{"p":0.2}'` | 팀원 모델 인터페이스 점검 |
| `run configs/x.yaml [--resume] [--report]` | 실험 실행 → SQLite |
| `report results/x.sqlite` | CSV·Markdown 요약 |

## 구조

```
data/raw/         UCI 원본 (git 제외, data/SHA256SUMS.txt 로 무결성 확인)
data/processed/   Hydraulic 사이클 특성 캐시
data/splits/      fold 인덱스 (.npz) — 팀원 간 동일 분할 보장
src/aspt_bench/   공통 환경
  datasets.py     로더 10종 + Hydraulic 변형 + 합성 데이터
  preprocess.py   학습 fold 에서만 fit 하는 결측 대체·상수 열 제거
  splits.py       stratified / official / ordered 분할, 내부 검증 분할, 학습 불균형 조절
  missing.py      시험 데이터 결손 주입 (cell / column / group)
  metrics.py      Macro-F1, Balanced Acc, Recall, FNR, FPR, PR-AUC, ROC-AUC, 혼동행렬
  models.py       모델 인터페이스, 참고 모델(majority, sk_cart, sk_rf), 규약 점검
  storage.py      SQLite 스키마
  runner.py       YAML 실행기 (HP 탐색, 시간·CPU·메모리 측정, 노드 로그, 오류 기록, resume)
  report.py       데이터셋별 mean±std, Train-Test Gap, 순위, Friedman
src/aspt/         ★ 팀 알고리즘 구현 위치 (_template.py 참고)
configs/          smoke / stage1 / exp4_synthetic / exp5_quality
```

## 데이터셋

| 이름 | 과제 | 양성(=class 1) | 비고 |
|---|---|---|---|
| `secom` | 이진 | fail (104) | 결측 4.5%, 타임스탬프 있음(`ordered` 분할 가능) |
| `wine_quality` | 이진 | low(<=5) (1,988 / 5,320) | red/white 통합 + `is_red`, 완전 중복 1,177행 제거. 변형 `wine_quality_high`(quality>=7 양성) |
| `steel` | 7클래스 | — | 결함 유형 분류 |
| `seismic_bumps` | 이진 | hazardous (170) | 범주 a~d → 0~3, shift W=1/N=0. 시간 순서·센서 그룹 3개(geophone/assessment/bumps) |
| `hydraulic` | 이진 | valve_fault (1,080) | 센서 17종 × 통계 8개 = 136 특성. `feature_groups` 로 센서 결손 실험 가능 |
| `hydraulic_{cooler,valve,pump,accumulator}` | 다중 | — | 부품별 상태 분류 |
| `breast_cancer`, `ionosphere`, `sonar`, `qsar_biodeg` | 이진 | 소수 클래스 | |
| `diabetic_retinopathy` | 이진 | DR (611, 53.1%) | 질환 클래스를 양성으로 둠(근소한 다수) |
| `ai4i`, `aps`, `spambase`, `banknote` | 이진 | | 이전 계획 데이터셋. 보조로 남겨 둠 |
| `synth_{linear,xor,mixed,imbalanced_xor,noisy}` | 이진 | — | Experiment 4 기본 생성기 (팀원 1 설계로 교체 예정) |

## 공정성 규칙 (계획서 9.2 반영)

- **fold**: `(데이터셋, strategy, k, seed)` 로 결정되고 `data/splits/` 에 캐시된다. 모델과 무관하다.
- **전처리**: 결측률 기준 열 제거, 중앙값 대체, 상수 열 제거를 모두 **학습 fold 통계로만** 한다.
- **하이퍼파라미터**: `param_grid` 는 학습 fold 내부 검증 분할(기본 20%)에서만 고른다. 시험 fold 는 선택에 쓰지 않는다. DB 에서는 `metrics.split` 이 `val` 과 `test` 로 구분된다.
- **모델 seed**: `(seed, fold)` 에서 유도해 `random_state` 로 넘긴다. 같은 설정이면 결과가 같다.
- **결손 마스크**: `(seed, fold, 시나리오)` 로 결정되므로 모든 모델이 같은 셀을 잃는다. 원본 결측은 유지하고 관측값에서만 추가로 지운다. 이후 학습 fold 중앙값으로 대체한다.
- **불균형**: 학습 fold 의 양성만 줄이고, 시험 fold 는 그대로 둔다.
- **자원 측정**: `run.sh` 가 BLAS 스레드를 1로 고정한다. 학습시간 측정과 메모리 측정(tracemalloc)은 별도 학습으로 분리해, 측정 오버헤드가 시간에 섞이지 않는다.

## 팀원 모델 연결 방법

1. `src/aspt/_template.py` 를 복사해 `src/aspt/spt.py` 등에 구현한다. 필수 메서드는 `fit`, `predict`, `predict_proba`, 선택 메서드는 `complexity`, `node_logs` 이다.
2. `python3 -m aspt_bench check-model aspt.spt:SPT` 로 규약을 점검한다. shape, 확률 합, 같은 seed 재현성을 확인한다.
3. `configs/stage1.yaml` 의 주석을 해제하고 `./run.sh configs/stage1.yaml` 을 실행한다.

`node_logs()` 가 반환한 노드 기록은 `node_logs` 테이블(Experiment 3)에 저장된다. `split_eval_count`·`random_split_count` 는 `resources` 테이블(Experiment 2·6)에 저장된다.

## SQL 예시

```sql
-- SECOM 에서 검증 Macro-F1 기준 선택된 파라미터와 시험 FNR
SELECT r.model, r.seed, r.fold, r.params, m.value AS test_fnr
FROM model_runs r JOIN metrics m USING(run_id)
WHERE r.dataset='secom' AND m.split='test' AND m.scenario='clean' AND m.metric='fnr';

-- 모델별 평균 학습시간
SELECT r.dataset, r.model, AVG(s.fit_wall_s), AVG(s.peak_mem_fit_mb)
FROM model_runs r JOIN resources s USING(run_id) GROUP BY 1, 2;
```

## 팀 공통 실험 기준

Gini 통일, Wine 중복 제거, SECOM 전진 시간 분할·결측률 50% 기준 등 결정과 근거: [docs/DECISIONS.md](docs/DECISIONS.md)

## 학과 서버 · 결과 공유

- 서버 사용 규칙(공용 계정): [docs/TEAM_SERVER.md](docs/TEAM_SERVER.md)
- 실험 결과: [results 브랜치의 reports/](https://github.com/jmk0925/p-/tree/results/reports) (서버에서 `scripts/publish_results.sh <실험이름>`으로 올림)

## 노트북 (저장소 기존 파일)

- `01_SPT_Baseline.ipynb`: SPT 기준 실험 (Colab)
- `노드_분석.ipynb`: 노드 분석 (Colab)

## 실행 환경 확인

```bash
python scripts/check_env.py      # 데이터 10종 해시와 라이브러리 버전을 공식 환경(학과 서버)과 비교
```

- 논문 수치는 학과 서버에서 얻은 결과만 쓴다. Colab·개인 PC 결과는 개발·예비 실험용이다.
- Hydraulic 특성은 환경마다 마지막 자리가 달라지므로(기울기 계산, 최대 3.6×10⁻¹²) 서버에서 만든 `data/reference/hydraulic_features_v1.parquet` 를 모두 같이 쓴다.
