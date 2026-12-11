# 최근 트리 연구 검토: 우리 연구에 쓸 아이디어

12/11 미팅에서 교수님이 요청하신 "최근 5~6년 트리 연구 5~6편에서 결합할 아이디어 찾기" 정리. 2026-12-11 작성.

- [born-again-tree-review.md](born-again-tree-review.md): 팀원 조사 원문 (Born-Again Tree Ensembles와 최근 최적 트리 연구 6편)
- 이 문서: 원문 검토와 추가 조사

## 1. 팀원 조사 검토

### 전제 차이
- 원문은 "우리 방법 = 앙상블(RF, XGBoost)을 같은 성능의 단일 트리로 바꾸는 방법"으로 가정함.
- 우리 연구는 확률적 분할로 단일 트리를 처음부터 학습함. 앙상블에서 출발하지 않음.
- 그래서 DP 엔진 가속(MurTree, ConTree), 앙상블 오분류 하한 같은 부분은 바로 쓰기 어려움. 아래 세 가지는 우리 연구에 직접 연결됨.

### 우리 연구에 쓸 수 있는 아이디어
| 논문 | 우리에게 주는 의미 |
|---|---|
| **SPLIT** (Babbar et al. 2025, 논문 참고문헌 [12]) | "루트 근처의 탐욕적 분할은 성능을 깎지만, 잎 근처의 탐욕적 분할은 최적에 가까움." 우리 트리 비교 결과(무작위 분할은 위쪽에서만 영향이 있음, [docs/analysis/tree_compare](../analysis/tree_compare/README.md))와 같은 관찰. VTE의 "위쪽만 탐색" 설계의 근거 |
| **TreeFARMS / Rashomon 집합** (Xin et al. 2022, Semenova et al. 2022) | 거의 최적인 트리가 여러 개 존재한다는 관점. VTE의 후보 K개는 이 집합에서 표본을 뽑는 것으로 볼 수 있고, 그중 검증으로 고르는 이유를 설명해 줌 |
| **앙상블 임계값 추정** (McTavish et al. 2022) | RF·XGBoost가 실제로 쓰는 분할만 후보로 남김. 우리의 무작위 후보를 RF가 자주 쓰는 분할에서 뽑으면 α 대신 쓰는 새로운 품질 제한이 될 수 있음 |

### 지금 일정에 맞지 않는 것
- GradTree(경사하강 기반), ConTree·MurTree·Quant-BnB(정확해 DP): 패러다임이 다르거나 구현 부담이 큼.

## 2. 추가 조사

| 논문 | 내용 | 우리 연구와의 연결 |
|---|---|---|
| **Top-k** (Blanc, Lange, Pabbaraju, Sullivan, Tan, Tiwari, NeurIPS 2023) [논문](https://papers.NeurIPS.cc/paper_files/paper/2023/hash/fddad60891bdf85aac8041f80ed022df-Abstract-Conference.html), [arXiv](https://www.arxiv.org/abs/2310.01551) | 노드마다 1위 분할만 보지 않고 상위 k개 변수를 모두 후보로 탐색함. 탐욕 트리(ID3, C4.5, CART)와 최적 트리 알고리즘을 모두 이겼고 확장성도 좋다고 보고함. k를 하나 늘리는 것만으로 정확도가 크게 달라지는 데이터 분포가 있음을 증명함 | 우리와 가장 가까운 연구. 우리는 상위 후보 중 하나를 무작위로 고르고, Top-k는 체계적으로 모두 봄. → **Top-k VTE로 구현함** (위쪽에서 상위 k개 분할 조합을 모두 시도하고 검증으로 선택) |
| **TAO** (Carreira-Perpiñán & Tavallali, NeurIPS 2018) [논문](https://papers.neurips.cc/paper_files/paper/2018/file/185c29dc24325934ee377cfda20e414c-Paper.pdf) | 이미 만든 트리의 구조는 고정하고, 노드의 분할 변수·임계값을 번갈아 다시 최적화함. 학습 오차가 늘지 않음을 보장함. 후속 비교 연구에서 거의 모든 데이터셋에서 정확도가 높았음 ([Zharmagambetov et al.](https://arxiv.org/pdf/1911.03054)) | 우리 트리를 만든 뒤 후처리로 다듬는 단계로 붙일 수 있음. 2018년이라 5~6년 범위를 조금 넘음 |
| **UnbiasedGBM** (2023) [arXiv](https://ar5iv.labs.arxiv.org/html/2305.10696) | 같은 데이터로 분할 이득을 재고 최고 분할을 고르면 편향이 생긴다고 지적함. 따로 떼어 둔 데이터로 분할이 일반화되는지 평가함 | VTE·해결 방안 A처럼 "검증 데이터로 받아들일지 정하는" 방식의 이론적 근거로 인용 가능 |

## 3. 진행 상황
| 아이디어 | 상태 |
|---|---|
| VTE (위쪽만 무작위 탐색 + 검증 수락, SPLIT과 같은 관찰에 근거) | 구현 완료, 1단계 실행 중 |
| Top-k VTE (위쪽에서 상위 k개 조합을 모두 시도 + 검증 수락) | 구현 완료, 1단계 준비 |
| 앙상블 기반 무작위 후보 (McTavish) | 후보 |
| TAO 후처리 | 후보 |
