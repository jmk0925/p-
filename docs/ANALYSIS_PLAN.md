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

## 변경 기록
(없음)
