# 분석 계획 (실험 2, 최종 비교)

작성 2026-12-07, **실험 실행 전에 고정**. 결과를 본 뒤에는 이 문서를 고치지 않는다. 바꿔야 할 일이 생기면 아래 "변경 기록"에 날짜와 이유를 남기고, 원래 계획의 결과도 함께 보고한다.

## 공통
- 단위: 데이터셋. 데이터셋별로 15회 실행(5-fold × seed 3개)의 평균을 하나의 관측치로 쓴다. fold를 독립 관측으로 취급하지 않는다.
- 주 지표: 시험 Macro-F1. 안정성 지표는 seed별 평균의 표준편차(std_seed).
- 검정: 데이터셋 10종에 대한 양측 Wilcoxon 부호 순위 검정. 유의수준 0.05.
  - 보정 전 p값과, 아래에 미리 정한 비교 묶음 안에서 Holm 보정한 p값을 **둘 다** 보고한다.
- 다섯 모델 이상 비교에는 Friedman 검정을 쓴다. Random Forest는 참고 모델이라 순위와 검정에서 뺀다.
- 효과 크기: 평균 차이와, 더 나은 데이터셋 수(예: 7/10)를 함께 보고한다.
- 단측 검정, 데이터셋 제외, 지표 변경은 하지 않는다.

## 실험 2 (`configs/exp2_matched.yaml`)
질문: Adaptive SPT가 SPT보다 안정적이었던 것은 노드별 배분 덕분인가, 탐색량이 줄어서인가?

- 주 비교 (2개, Holm 묶음): Adaptive SPT vs Matched SPT의 (1) Macro-F1, (2) std_seed
- 해석 규칙
  - Adaptive가 Matched보다 std_seed가 유의하게 작다 → 노드별 배분 효과가 있다.
  - 유의한 차이가 없다 → 실험 1의 안정성 차이는 탐색량 감소로 설명된다. 노드별 배분 효과는 확인되지 않았다고 쓴다.
- 보조: Matched SPT vs SPT(p=0.2)의 std_seed. 탐색량만 줄여도 안정성이 바뀌는지 확인한다.
- 하이퍼파라미터는 고정값(깊이 5, 최소 잎 2, p_max 0.3)이다. 결과는 이 조건에 한정된다고 밝힌다.

## 최종 비교 (`configs/exp_final.yaml`)
질문: 제안 요소(Adaptive, Selective, 결합, Look-ahead)가 CART보다 나은가? 각 요소는 무엇을 더하는가?

- 전체: 단일 트리 8종(표 3-1의 7종 + sklearn CART)의 Friedman 검정
- CART 대비 비교 (5개, Holm 묶음): Adaptive, Selective, ASPT, LLDT, ASPT_LLDT 각각의 Macro-F1
- 요소별 기여 (4개, Holm 묶음)
  - ASPT vs Adaptive (Selective 후보 제한을 더한 효과)
  - ASPT vs Selective (Adaptive 확률을 더한 효과)
  - ASPT_LLDT vs ASPT (Look-ahead를 더한 효과)
  - ASPT_LLDT vs LLDT (확률적 분할을 더한 효과)
- 계산 비용 (RQ4): CART 대비 학습 시간, 분할 평가 횟수 비율의 데이터셋별 중앙값. 검정 없이 기술 통계로 보고한다.
- 설계 데이터 중복
  - LLDT 설정(K=3, α=1.0)은 10종 전체에서, ASPT와 결합 모델은 Breast Cancer에서 예비 실험을 보고 정했다.
  - 그래서 Breast Cancer를 뺀 9종 결과를 보조로 함께 보고한다.
  - LLDT의 설계 중복은 한계로 적는다.

## τ 진단 실험 (`configs/tau_select.yaml` → `configs/tau_diagnostic.yaml`) — 2026-12-08 추가, 실행 전 고정
질문: 실험 2에서 노드별 배분 효과가 없었던 것이 확률식의 민감도 문제(가능성 1)인가, m 신호 자체의 한계(가능성 2)인가?
새 제안 모델이 아니라 진단 실험이다.

- 모델: StepAdaptiveSPT. m < τ 이면 p_max, m ≥ τ 이면 0 (`src/aspt/diagnostic.py`).
- **1단계: τ 선정**
  - 대상: 설계용 3종(Wine Quality, Breast Cancer, SECOM)의 **내부 검증 Macro-F1만** 쓴다. 시험 데이터는 보지 않는다.
  - 후보: τ ∈ {0.05, 0.1, 0.2, 0.3}. 나머지는 고정(깊이 5, 최소 잎 2, p_max 0.3).
  - 규칙: 데이터셋별 평균을 구한 뒤 3종을 같은 가중으로 평균해, 가장 높은 τ 하나를 고른다. 동점이면 작은 τ를 고른다.
  - 선정 스크립트: `scripts/select_tau.py`
- **2단계: 10종 평가** (τ 고정, 실험 2와 같은 조건)
  - 주 비교(예산을 맞춘 비교, 2개, Holm 묶음): StepAdaptive vs 같은 평균 확률의 Matched SPT의 Macro-F1과 std_seed
  - 보조 비교: StepAdaptive vs 기존 Adaptive (같은 p_max)
  - 보고: 10종 전체 + 설계에 안 쓴 7종
- **해석 규칙**
  - 주 비교에서 StepAdaptive가 Matched SPT보다 유의하게 나으면(Holm 보정 p < 0.05) → 확률식 민감도 문제(가능성 1). 같은 m으로도 배분 효과를 낼 수 있다.
  - 아니면 → m 신호 자체의 한계(가능성 2)를 지지한다. 고운 노드 분석(Relative Gap AUC)과 함께 보고한다.

## LLDT v2 채택 여부 (`configs/exp_final.yaml` 에 lldt_v2 추가, :resume) — 2026-12-09 추가, 실행 전 고정
질문: 고정 조건(깊이 5)에서 보인 v2의 개선(평균 +1.1%p, Steel +10.4%p)이 하이퍼파라미터를 탐색하는 공통 조건에서도 유지되는가?

- 조건: 최종 비교와 같다(깊이 {3,5,8} × 최소 잎 {2,5,10}을 학습 fold 내부 검증으로 선택). v2 내부 설정은 고운이 동결한 값.
- 주 비교 (2개, Holm 묶음): Macro-F1 기준 LLDT v2 vs LLDT v1(같은 엔진, `lldt_v1_nb`), LLDT v2 vs CART
- 재현 확인: 고정 조건(`configs/lldt_v2_check.yaml`)에서 v1 0.720522, v2 0.731351로 고운 보고서와 10종 모두 일치
- 보조 보고: Steel을 뺀 9종, 설계에 쓰지 않은 7종(Wine·BC·SECOM 제외), 계산 비용(CART·v1 대비)
- 판단 규칙
  - v2가 v1보다 유의하게 높으면(Holm p < 0.05) → v2 채택
  - 유의하지 않고 평균도 v1 이하이거나, 개선이 Steel 하나에서만 나오면 → v1 유지, v2는 "깊이 제약 아래의 개선"으로 보고
  - 그 사이(유의하지 않지만 Steel 외에서도 평균 개선) → 비용 증가 대비 이득을 보고 팀이 결정

## v2 최종 비교 (`configs/exp_v2_final.yaml`) — 2026-12-10 추가, 실행 전 고정
질문: 고운 보고서(STEP 33, 하이퍼파라미터 고정)에서 본 ASPT v2의 개선이 최종 비교와 같은 조건(내부 검증으로 하이퍼파라미터 선택)에서도 유지되는가?

- 모델과 코드 (고운 STEP 30~33, 파일은 수정 없이 가져옴)
  - Adaptive SPS v2 = `adaptive_v2:AdaptiveSPTv2(method="cv_clip", top_ratio=0.3)`. m = 상위 30%(최소 2개) 변수별 최고 이득의 변동계수를 [0,1]로 자른 값. 확률식 p = p_max(1 − m)은 그대로.
  - ASPT v2 = `adaptive_v3:QualityAdaptiveSPT(quality_mode="threshold", quality_alpha=0.7)`. CV-Clip 확률 + 무작위 분할 때 이득이 0.7·G_best 이상인 후보만 선택. 후보 선택 규칙은 기존 Selective·ASPT와 같고, 다른 점은 m 신호와 α(0.8 → 0.7)이다.
  - SHA256: adaptive_v2.py 7ff1e426…, adaptive_v3.py 4cf7be05…, matched_v3.py 5891752b…
  - 재현 확인: Mac에서 고운의 고정 조건(Ionosphere, Sonar 각 15회)을 다시 돌려 시험 Macro-F1이 모두 같았다.
- 조건: 최종 비교와 같다(분할, 전처리, 깊이 {3,5,8} × 최소 잎 {2,5,10} × p_max {0.1,0.2,0.3}). CART와 SPT를 같은 DB에서 다시 돌려 exp_final과 값이 같은지 확인한다.
- 평가 범위: 주 평가는 v2 설계에 쓰지 않은 7종(Wine Quality, Breast Cancer, SECOM 제외). 10종 전체는 함께 보고한다.
- 주 비교 (2개, Holm 묶음, 데이터셋 평균 Macro-F1의 양측 Wilcoxon): ASPT v2 vs CART, ASPT v2 vs SPT
- 보조 비교 (보정 없이 보고)
  - Adaptive SPS v2 vs CART, SPT
  - v2 vs v1: Adaptive v2 vs Adaptive SPT, ASPT v2 vs ASPT (v1 값은 exp_final 인용. 같은 분할·seed라 짝 비교 가능)
  - 요소 분리 (ASPT v2 = CV-Clip 신호 + 품질 제한 α 0.7)
    - 품질 제한의 효과: ASPT v2 vs Adaptive v2 (같은 신호, 품질 제한 유무)
    - 신호의 효과: ASPT v2 vs Selective SPT α 0.7 (같은 품질 제한, CV-Clip 확률 vs 고정 확률). Selective α 0.7은 `alpha_sensitivity` 결과를 인용한다(같은 분할·seed·탐색 예산이라 새로 돌리지 않는다).
  - std_seed: 기술 통계만. 성능이 개선되지 않으면 안정성을 주된 결과로 내세우지 않는다(12/9 미팅).
  - 계산 비용: CART 대비 학습 시간, 분할 평가 횟수 비율의 데이터셋별 중앙값
- 판단 규칙
  - ASPT v2가 CART보다 유의하게 높으면(Holm p < 0.05) → 제안 방법의 성능 개선으로 보고
  - CART와 유의한 차이가 없고 SPT보다 유의하게 높으면 → "확률적 분할의 성능 저하를 줄였지만 CART를 넘지는 못함"으로 보고
  - 둘 다 아니면 → 고정 조건의 개선은 하이퍼파라미터를 고정한 조건에서만 나타난 것으로 보고한다. 고정 조건 결과는 진단 결과로 남긴다.
- 한계로 적을 것: 주 평가 7종은 v2 후보 선정에 쓰지 않았지만, 기존 모델의 결과는 설계 전에 알려져 있었다.

## 정규화 이득 (`configs/reg_select.yaml` → 2단계 config) — 2026-12-11 추가, 실행 전 고정
질문: XGBoost·LightGBM식 정규화를 분할 점수에 넣으면 단일 트리의 일반화 성능이 나아지는가? SPS가 무작위성으로 하려던 정규화를 명시적 정규화로 대신할 수 있는가? (12/2, 12/9 미팅 권고, 해결 방안 B)

- 모델: `src/aspt/regularized.py`. 클래스별 잔차(루트 클래스 비율 기준, 헤시안 1)로 XGBoost 분할 점수를 계산한다.
  - λ (L2): 작은 자식 노드의 이득을 줄인다. α (L1): 작은 잔차를 무시한다. γ: 총 이득이 γ 이하인 분할을 막는다(사전 가지치기).
  - λ = α = γ = 0이면 기존 모델과 결과가 완전히 같다(CART, SPT, ASPT v2에서 확인). 잎 예측값은 기존과 같이 클래스 비율이다.
- **1단계: 변형 선정** (`configs/reg_select.yaml`)
  - 대상: 설계용 3종(Wine Quality, Breast Cancer, SECOM)의 **내부 검증 Macro-F1만** 쓴다. 시험 데이터는 보지 않는다.
  - 후보: λ {0, 1, 5}, γ {0, 0.5, 2}, α {0, 1, 3}(λ = 1 고정). 모두 깊이 3 × 최소 잎 3 × 정규화 3 = 27개 조합.
  - 규칙: 데이터셋별 평균을 3종 같은 가중으로 평균해 가장 높은 변형 하나를 고른다. 차이가 0.001 이하이면 λ → γ → α 순으로 고른다(단순한 쪽).
  - 1단계는 자체 구현 모델만 써서 실행 환경과 관계없이 결과가 같다(실험 1에서 확인).
- **2단계: 10종 평가** (선정한 변형과 값 범위 고정, 최종 비교와 같은 조건)
  - 주 비교 (1개): 정규화 CART vs CART, 평가 7종(설계 3종 제외)의 데이터셋 평균 Macro-F1, 양측 Wilcoxon
  - 보조 비교 (보정 없이 보고): 10종 전체, 정규화 SPT vs SPT, 정규화 ASPT v2 vs ASPT v2, 정규화 CART vs SPT(명시적 정규화 vs 무작위 정규화)
  - 탐색 예산: 정규화 모델은 27개, CART는 9개다. 정규화 값 0을 포함하므로 정규화 CART는 CART를 포함한다. 예산 차이는 한계로 보고한다.
- 판단 규칙
  - 주 비교가 유의하면(p < 0.05) → 정규화 이득을 제안 요소로 채택하고, 확률적 모델과의 결합 결과를 함께 보고한다.
  - 유의하지 않으면 → "정규화 항은 깊이·최소 잎 탐색과 역할이 겹쳐 추가 효과가 없었다"로 보고한다. 평균 차이와 승패를 함께 적는다.

## 팀원 축소 이득 (`configs/exp_shrink_final.yaml`) — 2026-12-11 추가, 실행 전 고정
질문: 팀원 Selective v2 보고서(깊이 5 고정)에서 CART보다 +0.61%p였던 Regularized CART와, v1보다 +0.31%p였던 Selective v2 B가 공통 조건에서도 유지되는가?

- 모델: `regularized:ShrinkCART`, `regularized:ShrinkSelectiveSPT`. 이득 G × R, R = (n_R/n)·n_L/(n_L+γ) + (n_L/n)·n_R/(n_R+γ) (보고서 식). γ = 0이면 기존과 같다(확인함). 노트북 원본이 저장소에 없어 보고서 식으로 구현했다 → 팀원에게 노트북을 받아 수치를 대조한다.
- 조건: 최종 비교와 같다. γ ∈ {0, 1, 5}(팀원 값 5 포함)를 깊이·최소 잎(·p)과 함께 내부 검증으로 고른다. ShrinkCART 27개, ShrinkSelective 81개 조합.
- 주 비교 (1개): ShrinkCART vs CART, 평가 7종 데이터셋 평균 Macro-F1, 양측 Wilcoxon
- 보조 비교 (보정 없이 보고): 10종 전체, ShrinkSelective vs Selective SPT(exp_final 인용), ShrinkCART vs 정규화 CART(XGBoost식, exp_reg_final)
- 판단 규칙: 정규화 이득 절과 같다(유의하면 채택, 아니면 "깊이·최소 잎 탐색과 역할이 겹친다"로 보고).

## Hydraulic 임계값 수정 확인 (`configs/hydraulic_fix_check.yaml`) — 2026-12-11
- 발견: 인접 값의 중간값이 반올림으로 왼쪽 값과 같아지면 X < t 분할이 계산과 달라진다(팀원 Selective v2 보고서). Hydraulic에만 319곳, 나머지 9종은 0곳.
- 수정: 그 경우에만 오른쪽 값을 임계값으로 쓴다(`spt.py`, `regularized.py`). 나머지 9종은 결과가 바뀌지 않는다.
- 확인: 최종 비교·v2 최종 비교의 단일 트리 9종을 Hydraulic에서 다시 돌려 수정 전 결과와 run 단위로 비교한다.
- 판단: 모든 모델의 Hydraulic 평균 Macro-F1 변화가 0.001 이하이고 순위가 같으면 → 기존 결과를 유지하고 논문에 "수정했고 결론에 영향 없음"으로 적는다. 그보다 크면 → 수정한 코드로 나온 Hydraulic 결과로 표를 바꾸고 통계를 다시 계산한다.

## VTE: 검증 기반 상위 탐색 (`configs/vte_select.yaml` → 2단계 config) — 2026-12-11 추가, 실행 전 고정
질문: 위쪽에서만 무작위 탐색을 하고, 끝까지 키운 트리를 검증 데이터로 확인해 좋은 경우만 받아들이면 CART보다 나아지는가? (근거: docs/analysis/tree_compare, 설계: docs/design/validated_top_exploration.md)

- 모델: `src/aspt/vte.py`. 후보 0 = CART, 후보 1~K = 깊이 < d_top에서만 확률 0.5로 Selective(α 0.8) 무작위 분할. 학습 fold 안에서 다시 80/20으로 나눠 검증 Macro-F1이 CART보다 높은 후보만 받아들임(δ = 0). CART를 고르면 결과가 CART와 같음(확인함).
- **1단계: 변형 선정**
  - 대상: 설계용 3종의 **내부 검증 Macro-F1만**. 시험 데이터는 보지 않음.
  - 후보: d_top {1, 2} × K {5, 10} = 4개. 모두 깊이 3 × 최소 잎 3 = 9개 조합(CART와 같은 예산).
  - 규칙: 3종 같은 가중 평균이 가장 높은 변형. 차이가 0.001 이하이면 비용이 작은 쪽(d_top 1 → 2, K 5 → 10 순).
- **1단계 추가 (2026-12-11, 결과 보기 전): Top-k 변형** (`configs/vte_topk_select.yaml`, `vte:TopKVTE`)
  - 위쪽(깊이 < d_top) 노드마다 이득 상위 k개 변수의 분할 조합을 모두 후보로 둠(Blanc et al., NeurIPS 2023의 Top-k를 위쪽에만 적용). 선택 규칙은 VTE와 같음. k = 1이면 CART와 같음(확인함).
  - 후보: (d_top, k) ∈ {(1, 3), (1, 5), (2, 3)}. 규칙은 무작위 VTE와 같음(비용이 작은 순서: (1, 3) → (1, 5) → (2, 3)).
- **2단계: 10종 평가** (각각 선정한 무작위 VTE와 Top-k VTE를 고정, 최종 비교와 같은 조건)
  - 주 비교 (2개, Holm 묶음): 무작위 VTE vs CART, Top-k VTE vs CART. 평가 7종 데이터셋 평균 Macro-F1, 양측 Wilcoxon
  - 보조: 무작위 VTE vs Top-k VTE (탐색을 무작위로 할지 체계적으로 할지)
  - 보조 비교 (보정 없이 보고): 10종 전체, VTE vs SPT, VTE vs 축소 이득 CART(표 14-1), 탐색 후보가 선택된 비율, 탐색 후보를 골랐을 때 검증 이득과 시험 이득(같은 fold CART 대비)의 관계
  - 계산 비용: 후보 학습을 포함한 분할 평가 횟수와 학습 시간의 CART 대비 비율
- 판단 규칙: 주 비교가 유의하면(p < 0.05) 제안 모델로 채택. 아니면 평균 차이와 승패, 진단(검증 선택이 시험에서도 유지되는지)을 함께 보고.

## 깊이를 맞춘 정규화 비교 (`scripts/depth_matched.py`) — 2026-12-11 추가, 실행 전 고정
질문: 정규화 CART·축소 CART의 개선(표 14, 14-1) 중 정규화 항 자체의 효과는 얼마인가? (트리 비교에서 일부 차이가 내부 검증이 다른 깊이를 고른 데서 온 것으로 보임)

- 방법: fold마다 최종 비교의 CART가 고른 깊이·최소 잎을 그대로 쓰고 정규화 값만 바꿈. 정규화 값은 러너와 같은 내부 검증 분할로 고름(γ, λ ∈ {0, 1, 5}). 보조로 값을 5로 고정한 경우도 봄.
- 주 비교 (1개): 깊이를 맞춘 축소 CART(γ 선택) vs CART, 평가 7종 데이터셋 평균 Macro-F1, 양측 Wilcoxon
- 보조: 정규화 CART(λ 선택), 고정값 두 가지, 10종 전체, run 단위로 바뀐 비율·좋아진 비율
- 해석: 깊이를 맞춘 차이가 표 14-1의 차이(+0.34%p)와 비슷하면 정규화 항 자체의 효과, 크게 줄면 깊이 선택이 바뀐 효과로 봄.

## RBC-CART (`configs/exp_rbc_final.yaml`, 깊이 맞춤 `scripts/depth_matched.py`) — 2026-12-11 추가, 실행 전 고정
질문: 팀원의 RBC-CART(축소 이득 × R_γ − 편향 보정 B, 보고서는 깊이 5 고정 조건)가 공통 조건에서도 CART·축소 CART보다 나은가?

- 모델: `src/aspt/rbc.py` (팀원 노트북 셀 7·9·10을 `scripts/build_rbc.py`로 원문 그대로 조립). 공통 조건용 `RBCCARTTunable`은 기본값에서 팀원 `RBCCART`와 같고, γ = η = 0이면 CART와 같음(확인함).
- 재현 확인: 고정 조건(`configs/rbc_reproduce.yaml`)에서 팀원 보고서 STEP 5-4의 데이터셋별 CART·RBC_G5 값과 비교.
- **설계 중복**: RBC는 10종 전체를 보고 설계됨(팀원 보고서 STEP 5-3~5-4). 따라서 이 10종 결과는 독립 평가가 아니며 보조 근거로만 씀. 독립 근거는 팀원의 OpenML 26종 평가.
- 조건: 최종 비교와 같음. 깊이 {3,5,8} × 최소 잎 {2,5,10} × γ {0, 1, 5} = 27개 조합. η = 1, β = 0 고정(팀원 최종 설정).
- 비교 (10종, 보정 없이 보고): RBC vs CART, RBC vs 축소 CART(exp_shrink_final 인용). 승패, 평균 차이, 양측 Wilcoxon p.
- 깊이 맞춤: `scripts/depth_matched.py`에 RBC(γ 선택, η = 1) 추가. CART가 고른 깊이·최소 잎에서 RBC vs CART.
- 해석: 탐색 조건과 깊이 맞춤에서 축소 CART보다 일관되게 높으면, 편향 보정이 축소 이득에 더하는 효과가 있다고 보고 26종 독립 평가의 주 모델로 추천.

## RBC 재선정 (`configs/rbc_select.yaml` → 평가 7종) — 2026-12-11 추가, 실행 전 고정
문제: 팀원은 RBC를 10종 전체의 시험 성능으로 골랐음(STEP 5-4, 18개 모델 중 최고). 다른 모델은 설계 3종 내부 검증으로 골랐으므로 같은 조건이 아님.
목적: RBC 후보군을 다른 모델과 같은 규칙으로 다시 골라, 평가 7종에서 공정하게 비교할 수 있게 함.

- 후보: 팀원 STEP 5-4의 결합 모델 6개 그대로. (γ, η, β) = (2, 1, 0), (5, 1, 0), (5, 0.5, 0), (2, 1, 0.5), (5, 1, 0.5), (5, 0.5, 0.5). 모두 깊이 3 × 최소 잎 3 = 9개 조합.
- 대상: 설계용 3종(Wine Quality, Breast Cancer, SECOM)의 **내부 검증 Macro-F1만**. 시험 데이터는 보지 않음.
- 규칙: 3종 같은 가중 평균이 가장 높은 후보. 차이가 0.001 이하이면 단순한 쪽(β = 0 → η = 1 → γ 작은 순).
- 2단계: 선정한 후보 하나를 고정하고 γ만 그 값으로 둔 채 최종 비교와 같은 조건(깊이·최소 잎 탐색)으로 10종에서 돌려, **평가 7종**에서 CART·축소 CART와 비교(양측 Wilcoxon, 보정 없이 보고). `configs/exp_rbc_final.yaml`의 γ 탐색 실행은 보조 자료로만 씀.
- 한계로 적을 것: 후보군 자체는 팀원이 10종 시험 결과를 보며 만들었으므로, 재선정으로도 설계 중복이 완전히 없어지지는 않음. 최종 판정은 26종 독립 평가에서 함.

## 독립 평가 (`configs/exp_independent.yaml`, 보조 `configs/exp_independent_fixed.yaml`) — 2026-12-11 팀 합의로 확정, 실행 전 고정
질문: 분할 점수의 정규화(축소 이득, RBC-CART)가 설계에 쓰지 않은 데이터셋에서도 CART보다 나은가?

- 데이터: 팀원 Selective v2.5 STEP 6-1~6-2B의 OpenML-CC18 26종. 성능을 보지 않고 선정했고 기존 10종과 겹치지 않음. 모든 모델이 처음 보는 데이터.
  - 로더: `aspt_bench.datasets` 의 `oml_<id>`(sklearn `fetch_openml`, 수치형만, 결측 유지, 클래스는 원래 레이블의 문자열 정렬 순서). 데이터 지문은 `docs/analysis/independent/dataset_manifest.json`(팀원 노트북과 같은 계산식) → 팀원 manifest와 대조.
  - 분할: `group_auto`. 특성 벡터가 같은 행을 묶은 StratifiedGroupKFold(5, shuffle, seed), 중복이 없으면 StratifiedKFold(팀원과 같은 규칙). 그룹 분할 16종, 학습·시험 간 중복 0(확인함). 내부 검증도 그룹 단위.
- 모델 (하이퍼파라미터는 최종 비교와 같은 탐색 조건): CART, SPT, 축소 이득 CART(γ 선택), RBC-CART(RBC_G5: γ 5, η 1 고정, 재선정 결과)
- 주 비교 (2개, Holm 묶음, α = 0.05): RBC-CART vs CART, 축소 이득 CART vs CART. 26종 데이터셋 평균 Macro-F1(같은 가중), 양측 Wilcoxon.
- 보조: RBC vs 축소 CART(편향 보정의 추가 효과), 각 모델 vs SPT, 효과 크기(rank-biserial), 데이터셋 bootstrap 95% CI, 한 데이터셋씩 빼기(LODO), NASA 계열 6종(kc1, kc2, pc1, pc3, pc4, jm1) 제외 민감도, 학습 시간 비율.
- 판단: 주 비교가 Holm 보정 후 유의하면 "정규화된 분할 점수가 CART보다 낫다"를 주장. 아니면 효과 크기와 CI로 "작은 경향"으로 보고.
- 팀원 동결 계획에서 바꾼 점(2026-12-11 팀 합의): (1) 탐색 조건을 주 조건으로, 깊이 5 고정 조건은 보조(`exp_independent_fixed`), (2) 주 비교 3개 → 2개, (3) 비교 모델에 축소 CART 추가·Validation 계열 제외, (4) 실행은 공통 서버.
- 데이터 확인: 26종 데이터 지문이 팀원 캐시와 모두 일치(`docs/analysis/independent/dataset_manifest.json`). 그룹 분할 16종, 학습·시험 간 중복 0.
- 결과가 나온 뒤에는 모델, 데이터 선정, 주 비교를 바꾸지 않음.

## 변경 기록
- 2026-12-09: LLDT v2는 개발 단계의 변형으로 채택하지 않기로 팀이 결정. 깊이를 탐색하는 공통 조건에서 v1과 차이가 없었다(v2 vs v1 p = 0.922). 논문 비교 모델에서 제외하고, 위 'LLDT v2 채택 여부' 절은 기록으로만 남긴다.
- 2026-12-11: 정규화 1단계 결과(설계 3종 내부 검증 평균) λ 0.7449, α 0.7450, γ 0.7362, CART 0.7357. λ와 α의 차이가 0.001 이하라 규칙대로 λ를 선정. γ는 대부분 0이 선택됨. 2단계는 `configs/exp_reg_final.yaml` (보조 비교의 확률적 모델은 확률 3 × λ 3 = 81개 조합으로 예산이 커짐을 한계로 보고).
- 2026-12-11: VTE 1단계 결과(설계 3종 내부 검증 평균). 무작위 VTE: d2_k10 0.7513, d2_k5 0.7506, d1_k10 0.7424, d1_k5 0.7402, CART 0.7357 → d2_k10과 d2_k5의 차이가 0.001 이하라 규칙대로 비용이 작은 d2_k5 선정. Top-k VTE: d2_k3 0.7574, d1_k5 0.7423, d1_k3 0.7421 → d2_k3 선정. 2단계: `configs/exp_vte_final.yaml`.
- 2026-12-11: RBC 재선정 1단계 결과(설계 3종 내부 검증 평균). RUP_G5_HALF_B05 0.735245, RBC_G5 0.734877(차이 0.0004 ≤ 0.001 → 규칙상 β = 0인 RBC_G5 선정), RBC_G5_HALF 0.734182, RUP_G5_B05 0.733508, RBC_G2 0.731367, RUP_G2_B05 0.730339, 참고 CART 0.735720. 2단계는 `configs/exp_rbc_final.yaml`의 `rbc_g5`(γ 5 고정, 깊이·최소 잎 탐색).
