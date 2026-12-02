# 팀 공통 실험 기준과 선정 근거

Adaptive SPS와 Selective SPS의 초기 구현을 마친 뒤, 공통 평가 환경에서 모델을 공정하게 비교하려고 데이터 전처리와 실험 조건을 다시 검토했다(2026-12-02). 기준을 고른 근거는 네 가지다.

- **비교의 공정성**: 모델 간 성능 차이가 분할 정책의 차이에서만 나오도록 실험 조건을 통일한다.
- **데이터 누수 방지**: 학습 과정에서 시험 데이터의 정보를 쓰지 않는다.
- **제조 환경의 현실성**: 실제 품질관리와 불량 탐지 환경에 맞는 실험 조건을 쓴다.
- **연구의 재현성**: 같은 데이터와 설정에서 결과를 다시 얻을 수 있도록 기준을 명시한다.

여기의 기준 대부분은 이론적으로 타당하다고 판단한 연구상 선택이다. 실험으로 효과가 입증된 것은 아니며, 그런 항목은 따로 표시했다.

| # | 결정 항목 | 최종 기준 | 핵심 근거 | 코드 반영 위치 |
|---|---|---|---|---|
| ① | 분할 평가 기준 | 모든 주 비교 모델 **Gini** | 비교의 공정성 | `aspt/spt.py`(팀 구현), `models.py` SklearnCART·SklearnRF 기본값 |
| ② | Wine Quality 구성 | Red + White 통합, `is_red` 포함 | 표본 확보, 기존 구조 유지 | `datasets.py` `_wine` |
| ③ | Wine Quality 목표 | quality ≤ 5 → 양성(1) | 저품질 탐지 목적 | `datasets.py` `_wine` |
| ④ | Wine Quality 중복 | 이진화·분할 전에 완전 중복 행 제거 (6,497 → 5,320) | 시험 성능 과대평가 방지 | `datasets.py` `_wine` |
| ⑤ | 시간 구간 장애 결손 | 시간 순서 정보가 없는 데이터셋은 제외 | 시간 정보 부재 | `missing.py` `expand_scenarios` |
| ⑥ | SECOM 결측률 기준 | 학습 fold 결측률 50% 초과 변수 제거 | 과도한 결측값 대체 제한 | 설정 `preprocessing.max_missing_rate: 0.5` |
| ⑦ | 결측값 대체 | 학습 fold 중앙값 | 이상치 영향 완화, 누수 방지 | `preprocess.py` (기존과 같음) |
| ⑧ | SECOM 분할 | 전진(forward) 시간 분할 | 실제 제조 환경 반영 | `splits.py` `forward`, 설정 `overrides.secom` |
| ⑨ | SECOM 결측률 민감도 | None / 0.3 / 0.5 / 0.7 비교 | 전처리 기준 타당성 검증 | `configs/secom_mmr_sensitivity.yaml` |
| ⑩ | 초기 실험 파라미터 | 공통 개발 기준 고정값 유지 | 조건 통제, 재현성 | `configs/stage1.yaml` |

## 항목별 근거

**① Gini.** 기존 공통 평가 환경의 sklearn CART는 Entropy를 썼지만, 팀 구현 4종(CART, SPT, Adaptive SPT, Selective SPT)은 모두 Gini를 쓴다.
- 분할 기준이 다르면 성능 차이가 기준 차이에서 왔는지 분할 정책 차이에서 왔는지 구분할 수 없다.
- 노드 특성 분석과 제안 알고리즘이 모두 Gini Gain을 바탕으로 만들어졌다. scikit-learn의 기본값도 Gini다.
- Gini가 Entropy보다 낫다고 판단한 것이 아니다. 분할 정책의 효과를 보기 위한 통제 조건이다.
- 참고 모델인 sklearn CART와 RF의 분할 기준도 Gini로 맞췄다.

**②③ Wine Quality.** Red와 White를 합쳐 쓰고, 둘의 차이는 `is_red` 변수로 구분한다. 그래야 표본이 많아 다양한 분할 조건에서 검증할 수 있다.
- 품질 점수 5 이하를 저품질 탐지 대상(양성)으로 정의했다. 그래야 Recall과 FNR을 품질관리 관점에서 해석할 수 있다.
- UCI는 이 기준을 공식 불량 기준으로 제공하지 않는다. 논문에는 연구 목적상 정의한 기준이라고 밝힌다.

**④ 중복 제거.** 입력 변수, `is_red`, quality가 모두 같은 완전 중복 행이 1,177개 있었다.
- 제거 결과: 6,497행이 5,320행이 됐다. Red 1,359행, White 3,961행이고, 양성은 1,988행(37.4%)이다.
- 같은 입력에 quality만 다른 행은 없었다.
- 같은 표본이 학습 fold와 시험 fold에 동시에 들어가면 일반화 성능이 과대평가된다.
- 실제 관측: 중복을 제거하자 stage1에서 RF의 Macro-F1이 0.815에서 0.748로 떨어졌다. 단일 트리는 약 0.01 줄었다.
- 같은 측정값이 실제로는 서로 다른 제품에서 나왔을 수도 있다. 그래서 중복 제거는 평가의 독립성을 위한 연구상 선택으로 명시한다.

**⑤ 시간 구간 장애 결손.** Wine Quality에는 측정 시간이나 생산 시간 정보가 없다. 연속된 행을 지워도 시간 구간 장애라고 해석할 근거가 없다.
- 같은 이유로 Steel Plates도 이 시나리오에서 빠진다.
- 적용 대상은 시간 순서가 있는 SECOM(타임스탬프), Hydraulic(사이클 순서), Seismic Bumps(교대 순서)다.
- 무작위 셀 결손과 변수 단위 결손은 그대로 유지한다.

**⑥⑦ SECOM 결측.** 결측률이 높은 변수까지 모두 대체하면 실제 관측값보다 대체값이 더 많아진다.
- 학습 fold에서 결측률이 50%를 넘는 변수를 제거한다. 시험 fold는 같은 변수 목록을 따른다.
- 남은 결측은 학습 fold 중앙값으로 채운다. 중앙값은 평균보다 이상치의 영향을 덜 받는다.
- 하이퍼파라미터 내부 검증에서도 검증 표본을 뺀 학습 부분으로만 계산한다.
- 50%는 최적이라고 입증된 값이 아니라 초기 기준이다. 검증은 ⑨에서 한다.
- 원본 결측은 SECOM에만 있으므로, 이 설정은 다른 데이터셋에 영향이 없다.

**⑧ SECOM 전진 시간 분할.** SECOM은 표본마다 측정 시각을 제공한다. 실제 제조 환경에서는 과거 데이터로 이후 제품의 불량을 예측한다.
- 타임스탬프 순으로 6구간으로 나눈다. fold k는 앞의 k개 구간으로 학습하고, 바로 다음 구간으로 시험한다(TimeSeriesSplit, 5 fold).
- 기존 `ordered`(연속 구간 K-Fold)는 미래 구간도 학습에 들어가서 이 목적에 맞지 않는다.

| fold | 학습 n (불량) | 시험 n (불량) |
|---|---|---|
| 1 | 262 (39) | 261 (22) |
| 2 | 523 (61) | 261 (6) |
| 3 | 784 (67) | 261 (10) |
| 4 | 1,045 (77) | 261 (13) |
| 5 | 1,306 (90) | 261 (14) |

- fold 2의 시험 불량이 6개뿐이라, 이 fold의 Recall과 FNR은 변동이 크다. 결과를 해석할 때 함께 밝힌다.
- 이 분할로 바꾸자 stage1에서 모든 모델의 SECOM Macro-F1이 약 0.53에서 0.48~0.51로 낮아졌다.

**⑨ 민감도 분석.** `max_missing_rate`를 None, 0.3, 0.5, 0.7로 바꿔 성능과 모델 순위가 얼마나 달라지는지 본다. 결과가 특정 전처리 조건에만 기대는지 확인하려는 것이다. 본실험에서 수행한다.

**⑩ 초기 실험 파라미터.** 초기 실험은 하이퍼파라미터 탐색 없이 공통 개발 기준값으로 돌린다. 여러 설정을 처음부터 바꾸면 성능 차이의 원인을 구분하기 어렵기 때문이다.
- 설정값: max_depth 5, min_samples_leaf 2, min_samples_split 2, p 0.2, p_max 0.3, α 0.8, ε 10⁻⁶, seed 42
- 최적값이라는 뜻은 아니다.
- 본실험(`exp1_all.yaml`)은 계획서 9.1의 범위에서 학습 fold 내부 검증으로 하이퍼파라미터를 고르고, seed 42·123·2026을 쓴다.

## 참고 자료

- UCI Wine Quality (데이터 구성, 입력 변수, 품질 점수): https://archive.ics.uci.edu/dataset/186/wine+quality
- UCI SECOM (결측값, 시간 정보): https://archive.ics.uci.edu/dataset/179/secom
- scikit-learn Decision Trees (Gini, 트리 파라미터): https://scikit-learn.org/stable/modules/tree.html
- scikit-learn Common pitfalls (전처리와 데이터 누수): https://scikit-learn.org/stable/common_pitfalls.html
- AWS Prescriptive Guidance, Splits and data leakage (중복 표본과 분할): https://docs.aws.amazon.com/prescriptive-guidance/latest/ml-operations-planning/splits-leakage.html
