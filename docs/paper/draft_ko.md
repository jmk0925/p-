# 노드별 분할 특성을 고려한 적응형 확률 분할 기반 단일 의사결정나무

**Node-Adaptive Probabilistic Splitting for Improved Single Decision Trees**

> 초안 v0.2 (2026-12-03). 형식은 Choi et al., IEEE Access 2026 [1]을 따른다.
> 작성 범위: I~III장, IV-A~F 실험 설계, IV-G 실험 1 결과, IV-K 계산 효율성. 나머지 결과 절과 V. 결론은 해당 실험 후 작성한다.
> 표시 규칙: 【확인 필요】 서지 정보를 최종 확인해야 하는 참고문헌, 【결과 후 작성】 실험 결과가 필요한 부분.

---

## 초록 (ABSTRACT) 【결과 후 작성】

의사결정나무는 각 노드에서 불순도 감소가 가장 큰 분할을 고르는 탐욕적 방식으로 학습되므로, 국소적으로 최적인 분할이 전체 트리 구조에서는 최적이 아닐 수 있다. Sparse Probabilistic Split(SPS)은 고정된 확률 p로 무작위 분할을 수행하여 이 한계를 완화하지만, 모든 노드에 같은 확률을 적용하므로 노드마다 다른 분할 후보의 품질 차이를 반영하지 못한다. 본 연구는 상위 두 변수의 분할 이득 차이로 노드별 무작위 분할 확률을 정하는 Adaptive SPS와, 일정 수준 이상의 이득을 가진 후보에서만 무작위 분할을 수행하는 Selective SPS를 제안한다. (결과 요약 2~3문장) 이 결과는 …을 시사한다.

**INDEX TERMS** 의사결정나무, 확률적 분할, 적응형 탐색, 단일 트리, 제조 품질관리, 불량 탐지

---

## I. 서론 (INTRODUCTION)

정형(tabular) 데이터는 금융, 의료, 제조 등 실제 산업 현장에서 가장 흔한 데이터 형태이다. 딥러닝이 이미지와 텍스트 같은 비정형 데이터에서 큰 성과를 거두었지만, 정형 데이터에서는 여전히 트리 기반 모델이 딥러닝 모델과 대등하거나 더 나은 성능을 보인다 [7], [8]. 정형 데이터에는 예측과 무관한 변수, 이질적인 변수 척도, 클래스 불균형, 결측값이 흔한데, 트리 기반 모델은 변수별 분할점을 찾는 방식으로 이러한 특성을 비교적 잘 다루기 때문이다.

트리 기반 모델 가운데 단일 의사결정나무는 예측 근거를 분할 규칙의 경로로 그대로 보여 준다는 장점이 있다 [2], [3]. 제조 품질관리에서는 이 해석 가능성이 특히 중요하다. 불량 판정의 근거를 공정 엔지니어가 확인하고 공정 조건과 연결해야 하기 때문이다. 단일 트리는 모델 크기와 추론 비용이 작아 실시간 품질검사 시스템에 배포하기도 쉽다. 그러나 단일 트리는 과적합에 취약하여, 실무에서는 주로 Random Forest [4]나 Gradient Boosting 같은 앙상블의 기본 학습기로 쓰이고 단독으로는 잘 쓰이지 않는다 [1].

단일 트리의 한계는 학습 방식에서 비롯된다. CART [3]와 ID3 [2]는 각 노드에서 불순도를 가장 많이 줄이는 분할을 고르는 탐욕적(greedy) 알고리즘이다. 최적 이진 의사결정나무를 구성하는 문제는 NP-완전이므로 [14] 탐욕적 탐색은 현실적인 선택이지만, 현재 노드에서 가장 좋은 분할이 전체 트리 구조에서도 가장 좋다는 보장은 없다. 변수 간 상호작용이 강한 데이터에서는 초기 분할 선택에 따라 최종 트리의 구조와 성능이 크게 달라진다. 대표적인 예가 XOR 구조이다. 각 변수를 단독으로 보면 정보이득이 0에 가까워, 탐욕적 분할로는 올바른 경계를 찾기 어렵다 [1].

Choi et al. [1]은 이 문제를 완화하기 위해 Sparse Probabilistic Split(SPS)을 제안하였다. SPS는 각 노드에서 확률 p로 무작위 분할을 선택하고, 확률 1−p로 정보이득이 가장 큰 분할을 선택한다. 이를 단일 트리에 적용한 Sparse Probabilistic Tree(SPT)는 XOR 데이터에서 기존 결정나무보다 높은 정확도를 보였고, 앙상블로 확장한 SPET는 고차원·불균형 제조 데이터에서 경쟁력 있는 성능을 보였다 [1]. 그러나 같은 연구의 Ablation 결과에서 SPT는 단일 트리 설정에서 CART 대비 일관된 개선을 보이지 않았다. 세 데이터셋 중 한 곳에서만 개선되었고, SPS의 효과는 앙상블과 결합될 때 가장 크게 나타났다 [1].

본 연구는 이 결과의 원인 중 하나가 **모든 노드에 같은 무작위 분할 확률을 적용하는 방식**에 있다고 본다. 노드마다 분할 후보의 사정은 다르다. 어떤 노드에서는 하나의 변수가 다른 변수보다 압도적으로 좋은 분할을 제공한다. 이런 노드에서 무작위 분할은 좋은 구조를 해칠 가능성이 크다. 반대로 상위 후보들의 이득이 비슷한 노드에서는 어떤 분할을 고르든 현재 단계의 차이가 작으므로, 다른 후보를 탐색해 볼 가치가 상대적으로 크다. 또한 SPS의 무작위 분할은 모든 후보 중에서 균일하게 선택하므로, 이득이 거의 없는 후보가 선택되어 성능을 떨어뜨릴 수 있다.

이에 본 연구는 다음 두 가지 분할 정책을 제안한다.

- **Adaptive SPS**: 노드에서 상위 두 변수의 최고 분할 이득 차이를 정규화하여, 차이가 작을수록 무작위 분할 확률을 높이고 차이가 클수록 낮춘다.
- **Selective SPS**: 무작위 분할을 수행할 때, 최고 이득의 일정 비율(α) 이상을 가진 후보 중에서만 선택한다.

두 정책은 모두 SPS와 같은 구조를 유지하면서 분할 선택 단계만 바꾼다. 따라서 같은 구현체 안에서 분할 정책만 달리하여 CART, SPT, Adaptive SPT, Selective SPT를 공정하게 비교할 수 있다.

본 연구는 다음 연구질문(RQ)을 다룬다.

- **Main RQ**: 노드별 분할 특성에 따라 무작위 분할 확률을 조절하면, 고정 확률 SPT보다 일반화 성능과 학습 안정성을 개선할 수 있는가?
- **RQ2**: 어떤 노드 특성(이득 차이, 최고 이득, 표본 수, 깊이, 불순도, 클래스 불균형)이 무작위 탐색의 효과와 관련이 있는가?
- **RQ3**: 클래스 불균형과 데이터 결손이 존재하는 제조 데이터에서도 제안 방법이 유효한가?
- **RQ4**: 제안한 분할 정책은 기존 단일 트리 대비 계산 비용(학습·추론 시간, 분할 평가 횟수, 메모리)을 얼마나 늘리는가?

본 연구의 주요 기여는 다음과 같다.

- SPS의 고정 확률을 노드별 분할 후보의 이득 차이에 따라 정하는 **Adaptive SPS**와, 무작위 후보를 이득 기준으로 제한하는 **Selective SPS**를 제안하고, 단일 트리에서 그 효과를 체계적으로 비교한다.
- 노드 단위 로그(이득 차이, 탐색 확률, 분할 유형 등)를 기록하여, **어떤 노드에서 확률적 탐색이 유효한지** 분석하는 근거를 마련한다.
- 제조·산업 데이터 5종과 일반 분류 데이터 5종에서, 불량 미탐지율(FNR), 클래스 불균형, 시험 데이터 결손 조건을 포함해 **제조 품질관리 관점의 적용 가능성**을 평가한다.
- 데이터 분할, 전처리, 결손 마스크, 난수 seed를 모든 모델에 동일하게 적용하고 시험 데이터 정보의 유입을 차단한 **재현 가능한 공통 평가 환경**을 구축한다. 이 환경에서 학습·추론 시간, 분할 평가 횟수, 메모리 사용량 등 계산 비용도 함께 측정한다.

본 논문의 구성은 다음과 같다. II장에서는 의사결정나무, 무작위성을 활용한 트리 정규화, SPS, Look-ahead 탐색에 관한 선행연구를 검토한다. III장에서는 Adaptive SPS와 Selective SPS의 정의와 알고리즘을 설명한다. IV장에서는 실험 설계와 결과를 제시하고, V장에서 결론과 한계를 정리한다.

---

## II. 관련 연구 (RELATED WORK)

### A. 의사결정나무와 탐욕적 분할

의사결정나무는 입력 공간을 축에 평행한 분할로 재귀적으로 나누어 각 영역에 클래스를 할당하는 모델이다 [2], [3]. 각 내부 노드는 하나의 변수와 분할점으로 표현되고, 잎 노드는 해당 영역의 클래스 분포를 저장한다. 분할은 불순도를 가장 많이 줄이는 변수와 분할점으로 정한다. 노드 데이터 $S$에서 클래스 $k$의 비율을 $p_k$라 할 때, CART [3]가 사용하는 Gini 불순도는 식 (1)과 같다.

$$\mathrm{Gini}(S) = 1 - \sum_{k=1}^{K} p_k^2 \tag{1}$$

변수 $j$와 분할점 $s$로 $S$를 $S_L = \{x \in S : x_j < s\}$와 $S_R = S \setminus S_L$로 나눌 때, 분할 이득은 식 (2)로 정의한다.

$$\Delta(j, s) = \mathrm{Gini}(S) - \frac{|S_L|}{|S|}\mathrm{Gini}(S_L) - \frac{|S_R|}{|S|}\mathrm{Gini}(S_R) \tag{2}$$

ID3 [2] 계열은 Gini 대신 엔트로피를 사용한다. 최적 의사결정나무를 찾는 문제는 NP-완전이므로 [14], 실무에서는 노드마다 식 (2)를 최대화하는 탐욕적 방식이 표준으로 쓰인다. 탐욕적 방식은 계산이 효율적이지만, 각 노드의 선택이 이후 분할에 미치는 영향을 고려하지 않는다. 그래서 변수 간 상호작용이 강한 데이터에서는 불필요하게 깊거나 일반화 성능이 낮은 트리를 만들 수 있다 [1].

### B. 무작위성을 활용한 트리 정규화

무작위성은 트리 기반 모델의 과적합을 줄이는 대표적인 수단이다.
- Bagging [5]: 부트스트랩 표본으로 여러 트리를 학습해 분산을 줄인다.
- Random Forest [4]: 각 분할에서 변수의 부분집합만 후보로 사용해 트리 간 상관을 낮춘다.
- Extra Trees [6]: 변수와 분할점을 모두 무작위로 정해 무작위성을 더 강하게 준다.

이들 방법은 무작위성으로 얻은 다양성을 앙상블로 결합해 성능을 높인다. 다만 개별 트리 자체의 일반화 성능을 높이는 것은 아니다. Extra Trees처럼 모든 분할을 무작위로 정하면, 불순도에 기반한 정보가 희석되어 단일 트리로는 성능이 떨어질 수 있다 [1].

### C. Sparse Probabilistic Split (SPS)

Choi et al. [1]은 강화학습의 탐색–활용(exploration–exploitation) 균형 [9]에서 착안해, 분할 선택 단계에 통제된 무작위성을 주는 SPS를 제안하였다. SPS의 분할 규칙은 식 (3)과 같다.

$$\text{Split} = \begin{cases} \text{Random Split}, & \text{확률 } p \\ \arg\max_{j,s} \Delta(j,s), & \text{확률 } 1-p \end{cases} \tag{3}$$

무작위 분할을 할 때는 변수를 균일하게 고르고, 그 변수의 정렬된 값에서 인접한 두 값의 중점 중 하나를 균일하게 골라 분할점으로 쓴다 [1]. 일부 노드만 무작위 분할을 따르므로 "sparse"라는 이름이 붙었다. SPS는 가지치기나 사후 벌점과 달리 트리 성장 과정에서 직접 구조에 영향을 준다.

선행 실험에서 p는 0.2~0.3 범위에서 가장 좋은 성능을 보였다. p가 너무 작으면 결정적 트리와 비슷해져 지배적인 변수에 과적합하고, 너무 크면 정보가 있는 분할 구조가 무너졌다 [1]. 그러나 단일 트리인 SPT의 Ablation 결과는 혼재되어 있었다. SPT는 세 데이터셋 중 Horse Colic에서만 CART보다 나았고, SPS의 일관된 개선은 앙상블(SPET)에서 나타났다 [1].

SPS에서 p는 트리 전체에 하나로 고정된다. 그래서 상위 후보 간 차이가 뚜렷한 노드와 모호한 노드가 같은 확률로 무작위 분할된다. 본 연구는 이 지점을 개선 대상으로 삼는다.

### D. Look-ahead와 비탐욕적 탐색

탐욕적 분할의 근시안성을 보완하는 또 다른 방향은 Look-ahead이다. 이는 현재 분할이 다음 단계에서 얼마나 좋은 분할을 가능하게 하는지까지 평가한다. Murthy와 Salzberg [10]는 한 단계 Look-ahead가 항상 더 좋은 트리를 만들지는 않으며, 오히려 일반화 성능이 떨어지는 경우도 있음을 보였다. Esmeir와 Markovitch [11]는 주어진 계산 시간에 따라 탐색 범위를 조절하는 anytime 학습 방식을 제안하였다. 최근에는 최적 탐색과 탐욕적 탐색을 결합해 계산 효율과 트리 품질을 함께 개선하려는 연구도 있다 [12]【확인 필요】.

이러한 연구는 추가 탐색이 모든 노드에서 유익하지는 않으며, 탐색 비용을 어디에 쓸지가 중요하다는 점을 보여 준다. 본 연구의 Adaptive SPS는 Look-ahead처럼 미래 이득을 직접 계산하지 않는다. 대신 현재 노드의 후보 이득 분포만으로 탐색 강도를 정한다. 따라서 추가 계산 비용이 거의 없다. 정보이득을 고려해 무작위 분할 후보를 고르는 확률적 분할 연구 [13]【확인 필요】도 있으므로, 본 연구는 Selective SPS의 효과를 단독으로, 그리고 Adaptive SPS와의 결합으로 나누어 검증한다.

### E. 제조 품질관리 데이터의 특성

제조 데이터는 고차원, 심한 클래스 불균형, 센서 결측, 시간 의존성이라는 특성을 함께 가진다.
- **고차원·불균형**: 반도체 공정 데이터 SECOM [20]은 590개 센서 변수 중 상당수에 결측이 있고, 불량 비율이 6.6%에 불과하다.
- **평가 지표**: 이런 데이터에서는 정확도가 높아도 불량의 대부분을 놓칠 수 있다. 그래서 불량 미탐지율(FNR), Recall, PR-AUC를 따로 보아야 한다.
- **시간 의존성**: 공정 데이터는 시간에 따라 분포가 바뀔 수 있다. 시간 순서를 무시하고 무작위로 분할하면 미래 정보가 학습에 들어가 성능이 과대평가된다 [18], [31].
- **결측 메커니즘**: 실제 운영 중에는 통신 오류, 센서 정지, 측정 범위 초과로 입력값이 빠진다. 결측이 무작위인지(MCAR) 값에 의존하는지(MNAR)에 따라 모델에 미치는 영향이 다르다 [30].

본 연구는 이러한 특성을 반영해 시간 순서 분할과 모의 결손 환경을 평가에 포함한다.

---

## III. 방법론 (METHODOLOGY)

### A. 표기와 공통 트리 구조

학습 데이터 $\{(x_i, y_i)\}_{i=1}^{n}$, $x_i \in \mathbb{R}^d$, $y_i \in \{0, \dots, K-1\}$를 가정한다. 본 연구의 모든 모델(CART, SPT, Adaptive SPT, Selective SPT)은 하나의 구현체를 공유하며, 분할 선택 규칙만 다르다. 공통 구조는 다음과 같다.

**분할 후보.** 노드 데이터 $S$에서 변수 $j$의 값을 정렬하고, 서로 다른 인접 값의 중점을 분할점 후보로 둔다. 이 중 양쪽 자식 노드가 모두 최소 잎 표본 수(`min_samples_leaf`) 이상인 분할점만 유효 후보로 삼는다. 변수 $j$의 유효 후보 집합을 $T_j$, 유효 후보가 하나 이상인 변수 집합을 $J = \{j : |T_j| > 0\}$라 한다. 각 후보의 이득 $\Delta(j,s)$는 식 (2)로 계산하고, 음수가 되지 않도록 0으로 하한을 둔다. 이득 계산은 정렬된 값의 누적 클래스 빈도로 한 번에 수행한다.

**변수별 최고 이득.** 변수 $j$의 최고 이득을 $G_j = \max_{s \in T_j} \Delta(j,s)$라 하고, $G_j$를 내림차순으로 정렬한다(동점은 변수 번호가 작은 순). 1순위 값을 $G_1$, 2순위 값을 $G_2$라 한다.

**탐욕적 분할.** 탐욕적 분할은 $G_1$을 주는 변수와 분할점을 선택한다. 이득이 0이어도 분할을 허용한다. 이는 XOR처럼 단일 변수의 이득이 0에 가까운 구조에서 트리 성장이 멈추지 않도록 하기 위함이다.

**종료 조건.** 다음 중 하나를 만족하면 잎 노드가 된다.
- 깊이가 `max_depth`에 도달
- 표본 수가 `min_samples_split` 미만이거나 `2 × min_samples_leaf` 미만
- 노드가 단일 클래스
- 유효 후보가 없음

잎 노드는 클래스 빈도를 확률로 저장하고, 예측은 확률이 가장 큰 클래스로 한다.

### B. 기존 SPS (SPT)

SPT는 각 노드에서 확률 $p$로 무작위 분할을, 확률 $1-p$로 탐욕적 분할을 수행한다. 무작위 분할은 $J$에서 변수를 균일하게 고르고, 그 변수의 유효 후보 $T_j$에서 분할점을 균일하게 고른다. 원 논문 [1]은 인접 값 쌍 전체에서 분할점을 고른 뒤 최소 잎 조건을 만족하지 않으면 잎으로 처리하였다. 본 구현은 처음부터 유효 후보 안에서만 고른다. 그래서 무작위 분할 때문에 트리 성장이 중단되는 일이 없다.

### C. Adaptive SPS

Adaptive SPS는 노드마다 무작위 분할 확률 $p_{\text{node}}$를 다르게 정한다. 먼저 상위 두 변수의 최고 이득 차이를 식 (4)로 정규화한다.

$$m = \mathrm{clip}\!\left(\frac{G_1 - G_2}{G_1 + \varepsilon},\ 0,\ 1\right) \tag{4}$$

여기서 $\varepsilon$은 0으로 나누는 것을 막는 작은 값이다($10^{-6}$). $m$이 1에 가까우면 1순위 변수가 2순위보다 압도적으로 좋은 분할을 제공하는 노드이고, 0에 가까우면 상위 후보 간 우열이 모호한 노드이다. 노드별 탐색 확률은 식 (5)로 정한다.

$$p_{\text{node}} = p_{\min} + (p_{\max} - p_{\min})(1 - m) \tag{5}$$

$p_{\max}$는 최대 무작위 분할 확률, $p_{\min}$은 최소 확률이다. 본 연구의 실험은 $p_{\min} = 0$인 경우, 즉 $p_{\text{node}} = p_{\max}(1-m)$을 사용한다. 따라서 후보 간 차이가 뚜렷할수록 무작위 분할이 거의 일어나지 않고, 차이가 작을수록 $p_{\max}$에 가까운 확률로 탐색한다. 두 노드로 예를 들면 다음과 같다($p_{\max} = 0.3$).
- $G_1 = 0.45$, $G_2 = 0.12$인 노드: $m \approx 0.733$, $p_{\text{node}} \approx 0.080$
- $G_1 = 0.45$, $G_2 = 0.43$인 노드: $m \approx 0.044$, $p_{\text{node}} \approx 0.287$

같은 변수 안에서는 인접 분할점들의 이득이 거의 같다. 그래서 같은 변수의 후보끼리 비교하면 모든 노드가 모호해 보인다. 본 연구는 이 과대평가를 피하려고 **서로 다른 변수의 최고 이득**을 비교한다.

**예외 처리.** 두 가지 경우는 별도로 정의한다.
- **유효 후보를 가진 변수가 하나뿐인 노드($|J| < 2$)**: 비교 대상이 없으므로 $p_{\text{node}} = 0$으로 두어 탐욕적 분할을 한다.
- **모든 후보의 이득이 0인 노드($G_1 = 0$)**: 식 (4)에서 $m = 0$이 되어 $p_{\text{node}} = p_{\max}$가 된다. XOR 형태처럼 현재 단계의 이득만으로는 분할을 구분할 수 없는 노드에서 탐색을 최대로 하는 동작이며, 의도한 설계이다.

무작위 분할을 할 때 후보를 고르는 방식은 SPT와 같다.

### D. Selective SPS

Selective SPS는 무작위 분할이 이득이 거의 없는 후보를 고르는 문제를 줄이려고 후보 범위를 제한한다. 노드의 최고 이득을 $G_{\max}$라 할 때, 선택 가능한 후보 집합은 식 (6)과 같다.

$$C_\alpha = \{(j, s) : s \in T_j,\ \Delta(j, s) \ge \alpha\, G_{\max}\} \tag{6}$$

$\alpha \in [0, 1]$은 후보 품질의 하한이다. 무작위 분할은 고정 확률 $p$로 일어나고, 그때는 $C_\alpha$에 후보가 있는 변수 중 하나를 균일하게 고른 뒤 그 변수의 허용 후보에서 분할점을 균일하게 고른다. $\alpha = 0$이면 SPT와 같고, $\alpha = 1$이면 최고 이득 후보만 남아 CART에 가까워진다. 예를 들어 $\alpha = 0.8$, $G_{\max} = 0.45$이면 이득이 0.36 이상인 후보만 무작위 선택 대상이 된다.

### E. Adaptive + Selective SPS (결합 모델)

두 정책을 결합하면, 노드별 확률 $p_{\text{node}}$(식 (5))로 무작위 분할 여부를 정하고 무작위 분할은 $C_\alpha$(식 (6)) 안에서 수행한다. 이를 가칭 ASPT(Adaptive Sparse Probabilistic Tree)라 한다. 결합 모델의 구현과 실험은 개별 정책의 효과를 확인한 뒤 진행한다.【결과 후 작성: 결합 모델 포함 여부】

### F. 알고리즘

**Algorithm 1** Adaptive / Selective SPS 트리 학습

```
입력: 노드 데이터 (X, y), 깊이 d, max_depth, min_samples_split, min_samples_leaf,
      정책 π ∈ {CART, SPT(p), Adaptive(p_max, ε), Selective(p, α)}
 1: if d ≥ max_depth or |y| < min_samples_split or |y| < 2·min_samples_leaf or |unique(y)| = 1 then
 2:     return Leaf(클래스 빈도)
 3: 모든 변수 j에 대해 유효 후보 T_j와 이득 Δ(j, s)를 계산
 4: if 유효 후보가 없음 then return Leaf(클래스 빈도)
 5: 변수별 최고 이득 G_j를 내림차순 정렬하여 G_1, G_2를 구함
 6: p_node ← { 0                        if π = CART
              p                        if π = SPT 또는 Selective
              p_max(1 − m), m=식 (4)   if π = Adaptive  (|J|<2 이면 0) }
 7: if u ~ Uniform(0,1) < p_node then
 8:     후보 범위 C ← { 모든 유효 후보           if π ≠ Selective
                       C_α (식 (6))            if π = Selective }
 9:     C에 후보가 있는 변수 중 하나를 균일하게 선택하고, 그 변수의 후보 중 분할점을 균일하게 선택
10: else
11:     (j, s) ← G_1을 주는 변수와 분할점 (탐욕적 분할)
12: 노드 로그 기록: 깊이, 표본 수, 불순도, G_1, G_2, m, p_node, 분할 유형, 평가한 후보 수
13: X_L ← {x : x_j < s},  X_R ← {x : x_j ≥ s}
14: return Node(j, s, 학습(X_L, d+1), 학습(X_R, d+1))
```

### G. 계산 복잡도

모든 정책은 노드마다 같은 후보 평가(정렬과 누적 빈도 계산)를 수행한다. 노드 하나의 비용은 $O(d\, n \log n)$으로 CART와 같다.
- **Adaptive SPS**: 정렬된 변수별 최고 이득에서 $G_1$과 $G_2$만 추가로 읽는다.
- **Selective SPS**: 허용 후보를 고르는 $O(\sum_j |T_j|)$ 비교가 추가된다.

따라서 제안 정책은 점근적 학습 복잡도를 바꾸지 않는다. 다만 무작위 분할이 트리 모양을 바꾸면 전체 노드 수와 평가 후보 수가 달라질 수 있다. 그래서 학습 시간과 분할 평가 횟수(split evaluation count)를 실험으로 측정한다(IV-E).

---

## IV. 실험 및 결과 (EXPERIMENTS AND RESULTS)

### A. 데이터셋

제조·산업 데이터 5종과 일반 분류 데이터 5종을 사용한다(표 1). 데이터셋을 하나로 합치지 않고, 각 데이터셋에서 독립적으로 학습하고 평가한다. 이진 분류에서는 불량·고장·위험 클래스를 양성(1)으로 둔다. 일반 분류 데이터에서는 소수 클래스를 양성으로 둔다.

**표 1. 실험 데이터셋 요약 (전처리 후)**

| 구분 | 데이터셋 | 표본 수 | 변수 수 | 클래스 | 양성 (비율) | 비고 |
|---|---|---|---|---|---|---|
| 제조·산업 | SECOM [20] | 1,567 | 590 | 2 | 불량 104 (6.6%) | 원본 결측 4.5%, 측정 시각 |
| | Wine Quality [21] | 5,320 | 12 | 2 | quality ≤ 5: 1,988 (37.4%) | red·white 통합, 중복 제거 |
| | Steel Plates Faults [22] | 1,941 | 27 | 7 | — (다중 분류) | 결함 유형 7종 |
| | Seismic Bumps [23] | 2,584 | 18 | 2 | 위험 170 (6.6%) | 교대 순서, 센서 그룹 3개 |
| | Hydraulic Systems [24] | 2,205 | 136 | 2 | 밸브 이상 1,080 (49.0%) | 사이클 순서, 센서 17종 |
| 일반 | Breast Cancer (WDBC) [25] | 569 | 30 | 2 | 악성 212 (37.3%) | 소표본 |
| | Ionosphere [26] | 351 | 34 | 2 | bad 126 (35.9%) | 소표본·다변수 |
| | Sonar [27] | 208 | 60 | 2 | rock 97 (46.6%) | 소표본·고차원 |
| | QSAR Biodegradation [28] | 1,055 | 41 | 2 | RB 356 (33.7%) | 분자 기술자 |
| | Diabetic Retinopathy [29] | 1,151 | 19 | 2 | DR 611 (53.1%) | 질환 클래스를 양성으로 둠 |

데이터셋별 처리는 다음과 같다.

- **Wine Quality**: red(1,599)와 white(4,898)를 합치고, 종류를 나타내는 `is_red` 변수를 추가하였다. 품질 점수 5 이하를 저품질(양성)로 정의하였다. 이 기준은 공식 산업 불량 기준이 아니라 본 연구의 조작적 정의이다. 이진화와 분할 전에 입력 변수, `is_red`, 품질 점수가 모두 같은 완전 중복 행 1,177개를 제거하여 5,320개를 사용하였다. 같은 표본이 학습과 시험에 동시에 포함되면 일반화 성능이 과대평가되기 때문이다 [18]. 같은 입력에 다른 품질 점수가 붙은 행은 없었다.
- **Hydraulic Systems**: 사이클(60초)마다 센서 17종의 시계열에서 평균, 표준편차, 최솟값, 최댓값, 중앙값, 1·3사분위수, 기울기 8개 통계를 추출하여 136개 변수를 만들었다. 각 통계는 한 사이클 안에서만 계산하므로 표본 간 정보가 섞이지 않는다. 예측 대상은 밸브 상태가 100% 미만인지 여부이다.
- **Seismic Bumps**: 위험 평가 등급(a~d)을 0~3으로, 교대 구분을 0/1로 순서형 인코딩하였다.
- **Steel Plates Faults**: 정상 클래스 없이 결함 유형 7종을 분류하는 다중 분류 문제이다.
- **Diabetic Retinopathy**: 질환 클래스가 근소한 다수(53.1%)이지만, 진단 목적에 맞게 질환을 양성으로 두었다.

### B. 전처리와 데이터 누수 방지

모든 전처리 통계는 **학습 fold에서만** 계산하고, 검증·시험 데이터에는 같은 값을 적용한다 [18], [19]. 하이퍼파라미터 탐색에서도 내부 검증 표본을 뺀 학습 부분으로만 계산한다.

1. **결측률 기준 변수 제거**: 학습 fold에서 결측률이 50%를 넘는 변수를 제거한다. 원본 결측은 SECOM에만 있다. 50%는 최적이라고 입증된 값이 아니라 초기 기준이다. 그래서 None, 0.3, 0.5, 0.7로 민감도 분석을 수행한다(IV-H 【결과 후 작성】).
2. **상수 변수 제거**: 학습 fold에서 값이 하나뿐인 변수를 제거한다.
3. **결측값 대체**: 남은 결측을 학습 fold의 변수별 중앙값으로 채운다. 중앙값은 평균보다 이상치의 영향을 덜 받는다.

변수 척도 변환은 하지 않는다. 트리 분할은 단조 변환에 불변이기 때문이다. 오버샘플링(SMOTE 등)도 적용하지 않는다. 데이터 분포를 바꾸지 않은 상태에서 분할 정책의 차이만 비교하기 위해서이다.

### C. 평가 프로토콜

**분할 방식.**
- **일반 데이터셋**: 층화 5-fold 교차검증을 seed 42, 123, 2026으로 세 번 반복한다. 데이터셋·모델당 15회 실행이다.
- **SECOM**: 시간 순서를 지키는 전진(expanding-window) 분할을 사용한다 [31]. 측정 시각 순으로 6구간으로 나누고, fold $k$는 앞의 $k$개 구간으로 학습한 뒤 바로 다음 구간으로 시험한다(표 2). 실제 제조 환경에서는 과거 생산 데이터로 이후 제품의 불량을 예측하기 때문이다. 무작위 분할을 쓰면 미래 시점의 정보가 학습에 포함된다.
- **공통**: 모든 fold 인덱스는 데이터셋·분할 방식·seed로만 정해지고 디스크에 저장된다. 따라서 모든 모델이 같은 학습·시험 데이터를 사용한다.

**표 2. SECOM 전진 분할의 구간별 표본 수**

| fold | 학습 표본 (불량) | 시험 표본 (불량) |
|---|---|---|
| 1 | 262 (39) | 261 (22) |
| 2 | 523 (61) | 261 (6) |
| 3 | 784 (67) | 261 (10) |
| 4 | 1,045 (77) | 261 (13) |
| 5 | 1,306 (90) | 261 (14) |

fold 2의 시험 구간에는 불량이 6개뿐이어서, 이 fold의 Recall과 FNR은 변동이 크다.

**하이퍼파라미터 선택.** 하이퍼파라미터는 시험 fold를 사용하지 않고 고른다.
- 학습 fold의 20%를 내부 검증 데이터로 떼어 후보 조합을 비교한다. 일반 데이터셋은 층화 무작위로 떼고, SECOM은 학습 fold 안에서도 시간 순서를 지켜 가장 늦은 20%를 검증 데이터로 쓴다.
- 내부 검증 Macro-F1이 가장 높은 조합으로 학습 fold 전체에서 다시 학습한다.
- 탐색 범위는 표 3과 같다.
- 초기 실험(1단계)은 탐색 없이 공통 개발 기준값을 사용한다: max_depth 5, min_samples_leaf 2, min_samples_split 2, p 0.2, p_max 0.3, α 0.8, ε 10⁻⁶. 여러 설정을 동시에 바꾸면 성능 차이의 원인을 구분하기 어렵기 때문이다.

**표 3. 하이퍼파라미터 탐색 범위 (본실험)**

| 모델 | 파라미터 | 범위 |
|---|---|---|
| 공통 (트리) | max_depth | {3, 5, 8} |
| | min_samples_leaf | {2, 5, 10} |
| SPT, Selective SPT | p | {0.1, 0.2, 0.3} |
| Adaptive SPT | p_max | {0.1, 0.2, 0.3} |
| Selective SPT | α | 0.8 (고정) |
| Random Forest | n_estimators | 100 (고정) |

**난수 통제.** 모델의 난수 seed는 (반복 seed, fold) 쌍에서 결정적으로 생성하여 `random_state`로 전달한다. 같은 설정이면 실행 환경이 달라도 같은 결과가 나온다. 실제로 macOS 노트북과 Ubuntu 서버에서 실행했을 때, 자체 구현 모델의 성능 지표는 완전히 일치하였다. scikit-learn 모델은 두 환경의 라이브러리 버전이 달라 차이가 조금 있었다(SECOM sklearn CART의 Macro-F1 차이 0.002). 따라서 본 논문의 수치는 모두 같은 서버에서 얻은 결과로 보고한다.

### D. 비교 모델

- **자체 구현 단일 트리 4종**: CART($p = 0$), SPT, Adaptive SPT, Selective SPT. 같은 구현체에서 분할 정책만 다르다(III장).
- **참고 모델**:
  - scikit-learn CART [19]: 구현체 차이에 따른 성능과 실행 시간을 확인하는 용도이다.
  - Random Forest [4]: 앙상블 기준선이다.

Random Forest는 단일 트리가 아니므로 성능 상한을 보여 주는 참고 모델로만 보고한다. 순위와 통계 검정은 단일 트리 5종(자체 CART, SPT, Adaptive SPT, Selective SPT, scikit-learn CART)으로 수행한다.

모든 주 비교 모델의 분할 기준은 Gini로 통일하였다. 이는 Gini가 Entropy보다 우수하다는 판단이 아니다. 분할 기준의 차이가 아니라 분할 정책의 차이만 비교하기 위한 통제 조건이다. 자체 CART의 구현 정확성은 같은 조건의 scikit-learn CART와 예측을 비교해 확인하였다(Hydraulic 시험 fold에서 예측 일치율 97% 이상).

### E. 평가 지표

| 영역 | 지표 |
|---|---|
| 분류 성능 | Macro-F1(핵심), Accuracy, Balanced Accuracy, ROC-AUC |
| 소수·불량 클래스 | Recall, PR-AUC(Average Precision) |
| 품질관리 | FNR = FN/(TP+FN), FPR = FP/(FP+TN) |
| 일반화 | Train–Test Gap = 학습 Macro-F1 − 시험 Macro-F1 |
| 학습 안정성 | seed별 평균의 표준편차(std_seed), 전체 실행의 표준편차(std_runs) |
| 모델 복잡도 | 트리 깊이, 잎 수, 노드 수 |
| 계산 효율 | 학습 시간(wall·CPU), 샘플당 추론 시간, 분할 평가 횟수, 최대 메모리, 모델 크기 |
| 탐색 행동 | 실제 무작위 분할 횟수, 노드별 $m$·$p_{\text{node}}$ |

다중 분류(Steel)에서 Recall과 PR-AUC는 클래스별 값의 매크로 평균이고, FNR과 FPR은 정의하지 않는다. Train–Test Gap은 원 논문 [1]의 AUC 차이 대신 Macro-F1 차이로 정의한다.

결과는 데이터셋마다 독립적으로 집계한다. 규모가 큰 데이터셋이 전체 결론을 좌우하지 않도록, 모델 간 종합 비교는 데이터셋별 순위와 Friedman 검정 [16], [15]으로 한다. 같은 데이터셋의 fold들은 서로 독립인 관측치로 취급하지 않는다. 쌍별 비교에는 Wilcoxon 부호 순위 검정 [17]을 데이터셋 단위로 적용한다.

### F. 모의 결손 환경과 실행 환경

**모의 결손 환경 (RQ3).** 학습된 모델에 결손이 생긴 시험 데이터를 넣어 성능 변화를 측정한다. 결손은 모델 밖의 공통 환경이 주입한다. 마스크는 (반복 seed, fold, 시나리오)와 학습 fold 통계로만 결정되므로, 모든 모델이 정확히 같은 셀을 잃는다. 원본 결측은 그대로 두고 관측된 값에서만 추가로 지운다. 결손 유형은 6종이다.

| 유형 | 정의 | 모사하는 상황 |
|---|---|---|
| 무작위 셀 누락 (MCAR) | 관측 셀마다 확률 r로 삭제 | 통신 오류 |
| 변수 단절 | 변수의 r 비율을 시험 데이터 전체에서 삭제 | 센서 정지 |
| 시간 구간 장애 | 시간순 연속 구간(시험 표본의 r)에서 변수 30% 삭제 | 일정 기간 장비 장애 |
| 센서 포화 (MNAR) | 학습 fold 상위 r 분위수를 넘는 값 삭제 | 측정 범위 초과 |
| 중요 변수 고장 | 학습 fold 상호정보량 상위 변수부터 r 비율 삭제 | 핵심 센서 고장 |
| 센서 그룹 고장 | 물리 센서 단위로 변수 묶음 삭제 | 센서 모듈 고장 |

- **시간 구간 장애**: 시간 순서 정보가 있는 데이터셋(SECOM, Hydraulic, Seismic Bumps)에만 적용한다. Wine Quality와 Steel은 측정 시간이 없어서, 연속된 행을 지워도 시간 구간 장애로 해석할 근거가 없기 때문이다.
- **센서 그룹 고장**: 센서 그룹이 정의된 Hydraulic(17종)과 Seismic Bumps(3종)에만 적용한다.
- **마스크 동일성 검증**: 각 마스크의 해시를 기록하여 모든 모델이 같은 마스크를 받았는지 검증한다.
- **결측 처리 방식**: 모델별로 다르게 설정할 수 있다(학습 fold 중앙값 대체, 또는 결측을 직접 처리).

**실행 환경.** 모든 본실험은 같은 Linux 서버에서 실행한다.
- 하드웨어·운영체제: AMD Ryzen 9 9950X, 메모리 29 GB, Ubuntu 26.04
- 소프트웨어: Python 3.14.4, scikit-learn 1.9.1, NumPy 2.5.5
- 스레드 통제: 수치 연산 라이브러리의 스레드 수를 1로 고정하고, Random Forest도 단일 프로세스(`n_jobs=1`)로 학습한다. 이렇게 해서 학습 시간을 같은 조건에서 비교한다.
- 메모리 측정: 시간 측정과 분리된 별도 학습에서 측정해, 측정 오버헤드가 학습 시간에 섞이지 않게 한다.
- 기록: 실행 설정, 코드 버전, fold·seed, 성능·자원 지표, 노드 로그, 오류는 SQLite 데이터베이스에 자동으로 저장한다.

### G. 실험 1: 기존 모델과 제안 모델의 성능 비교

표 4는 데이터셋 10종에서 단일 트리 5종의 시험 Macro-F1을 보여 준다. 값은 15회 실행(5-fold × seed 3개)의 평균이고, ± 뒤의 값은 seed별 평균의 표준편차(std_seed)이다.

**표 4. 데이터셋별 시험 Macro-F1 (mean ± std_seed). 굵은 글씨는 단일 트리 중 최고값**

| 데이터셋 | CART | SPT | Adaptive SPT | Selective SPT | sklearn CART |
|---|---|---|---|---|---|
| SECOM | **0.5031 ± 0.0000** | 0.4848 ± 0.0088 | 0.4825 ± 0.0075 | 0.4956 ± 0.0132 | 0.4894 ± 0.0032 |
| Wine Quality | 0.7015 ± 0.0020 | **0.7102 ± 0.0036** | 0.7099 ± 0.0044 | 0.7012 ± 0.0033 | 0.7020 ± 0.0030 |
| Steel Plates | 0.7293 ± 0.0113 | 0.7156 ± 0.0135 | 0.7149 ± 0.0118 | **0.7342 ± 0.0057** | 0.7249 ± 0.0140 |
| Seismic Bumps | 0.5496 ± 0.0075 | **0.5508 ± 0.0205** | 0.5396 ± 0.0027 | 0.5427 ± 0.0147 | 0.5478 ± 0.0074 |
| Hydraulic | 0.9673 ± 0.0016 | 0.9672 ± 0.0036 | **0.9728 ± 0.0030** | 0.9669 ± 0.0018 | 0.9639 ± 0.0032 |
| Breast Cancer | 0.9173 ± 0.0127 | 0.9145 ± 0.0162 | 0.9123 ± 0.0139 | 0.9220 ± 0.0102 | **0.9242 ± 0.0088** |
| Ionosphere | **0.8947 ± 0.0037** | 0.8751 ± 0.0197 | 0.8896 ± 0.0073 | 0.8944 ± 0.0110 | 0.8791 ± 0.0105 |
| Sonar | 0.7201 ± 0.0237 | 0.7277 ± 0.0174 | 0.7223 ± 0.0182 | 0.7115 ± 0.0219 | **0.7314 ± 0.0086** |
| QSAR Biodeg. | **0.8019 ± 0.0140** | 0.7861 ± 0.0215 | 0.7966 ± 0.0072 | 0.7935 ± 0.0130 | 0.8007 ± 0.0203 |
| Diabetic Ret. | 0.6180 ± 0.0060 | 0.6174 ± 0.0052 | **0.6280 ± 0.0119** | 0.6179 ± 0.0027 | 0.6162 ± 0.0080 |
| **평균 순위** | **2.2** | 3.3 | 3.3 | 3.2 | 3.0 |

SECOM의 CART std_seed가 0인 이유가 있다. SECOM은 전진 분할이라 seed와 관계없이 fold가 같고, CART는 무작위성이 없기 때문이다.

**성능 비교 (Main RQ, H1).** 단일 트리 5종의 차이는 통계적으로 유의하지 않았다(Friedman χ² = 3.44, p = 0.487).
- 데이터셋마다 최고 모델이 달랐다. 자체 CART가 3개, SPT·Adaptive SPT·sklearn CART가 각 2개, Selective SPT가 1개 데이터셋에서 가장 높았다.
- Adaptive SPT는 Hydraulic(0.9728)과 Diabetic Retinopathy(0.6280)에서 단일 트리 중 가장 높았다.
- Adaptive SPT와 고정 확률 SPT를 비교하면(표 5), Adaptive가 더 높은 데이터셋은 10개 중 4개였다. 평균 차이는 +0.0019(p = 0.770)였다. 따라서 **H1(Adaptive SPS가 고정 확률 SPS보다 평균 Macro-F1이 높다)은 뒷받침되지 않았다.**

**학습 안정성 (H2, H3).**
- 고정 확률 SPT는 CART보다 seed 간 성능 편차가 컸다. 10개 중 8개 데이터셋에서 std_seed가 더 컸다(p = 0.037).
- 이는 무작위 분할이 트리 구조를 다양하게 만드는 동시에 실행 간 성능 변동을 키운다는 것을 보여 준다. 선행연구 [1]에서 SPS의 효과가 단일 트리보다 앙상블에서 뚜렷했던 것과 일관된 결과이다.
- 이 변동을 제안 방법이 줄이는지 보면:
  - Adaptive SPT는 SPT보다 std_seed가 작은 데이터셋이 10개 중 7개였다(p = 0.131).
  - Selective SPT는 10개 중 8개였다(p = 0.064).
  - 두 방법 모두 무작위 분할에서 오는 불안정성을 줄이는 방향이었지만, 유의수준 0.05에서 유의하지는 않았다. 따라서 **H2와 H3는 경향으로만 관찰되었다.**

**표 5. 단일 트리 쌍별 비교 (데이터셋 10종, Wilcoxon 부호 순위 검정)**

| 비교 | Macro-F1이 더 높은 데이터셋 | 평균 차이 | p | std_seed가 더 작은 데이터셋 | p |
|---|---|---|---|---|---|
| Adaptive SPT vs SPT | 4/10 | +0.0019 | 0.770 | 7/10 | 0.131 |
| Selective SPT vs SPT | 6/10 | +0.0031 | 0.492 | 8/10 | 0.064 |
| Adaptive SPT vs CART | 4/10 | −0.0034 | 0.432 | 3/10 | 0.625 |
| Selective SPT vs CART | 2/10 | −0.0023 | 0.105 | 5/10 | 0.770 |
| SPT vs CART | 3/10 | −0.0054 | 0.193 | 2/10 | 0.037 |
| CART vs sklearn CART | 7/10 | +0.0025 | 0.275 | 7/10 | 0.375 |

여러 쌍을 비교했으므로 다중 비교 보정을 하면 p값은 더 커진다. 따라서 위 결과는 확정적 결론이 아니라 경향으로 해석해야 한다.

**탐색량에 대한 유의 사항.** Adaptive SPT가 실제로 무작위 분할한 비율은 내부 노드의 10.7~21.1%였다. 고정 확률 SPT는 12.1~28.7%였고, 데이터셋 10개 중 9개에서 Adaptive가 더 낮았다. 그러므로 Adaptive의 성능 편차가 작았던 원인은 두 가지로 해석될 수 있다.
1. 노드별로 탐색 확률을 배분한 효과
2. 전체 탐색량이 줄어든 효과

이 둘을 구분하려면, Adaptive와 평균 탐색 확률을 맞춘 고정 확률 SPT와 비교해야 한다(Experiment 2, 【결과 후 작성】).

**제조 데이터의 불량 탐지 (H5).** 불량 비율이 6.6%인 SECOM과 Seismic Bumps에서는 모든 단일 트리의 FNR이 0.90 이상이었다.
- SECOM의 Macro-F1(0.48~0.50)은 모든 표본을 정상으로 예측하는 기준선(0.483)과 거의 같았다.
- 단일 트리 중 SECOM FNR이 가장 낮은 모델은 Selective SPT(0.951)였다. 그래도 불량의 95%를 놓쳤다.
- 즉 별도의 불균형 처리 없이 예측 임계값 0.5를 쓰는 현재 조건에서는, 분할 정책을 바꾸는 것만으로 심한 불균형 데이터의 불량 탐지 문제를 해결할 수 없었다.
- 반면 Hydraulic(FNR 0.030~0.036)과 Wine Quality(0.38~0.42)처럼 클래스 비율이 덜 치우친 제조 데이터에서는 정책 간 차이가 작았다.

**참고: Random Forest.** Random Forest는 10개 데이터셋 중 8개에서 모든 단일 트리보다 Macro-F1이 높았다. 예를 들어 Wine Quality는 0.746, Sonar는 0.824였다. 그러나 SECOM(0.487)과 Seismic Bumps(0.502)에서는 가장 낮았고, FNR은 각각 1.000과 0.978이었다. 트리 100개의 확률을 평균하면 소수 클래스의 확률이 0.5 아래로 모여, 사실상 모든 표본을 정상으로 예측했기 때문이다. Random Forest의 계산 비용은 IV-K에서 비교한다.

### H. SECOM 결측률 기준 민감도 분석 【결과 후 작성】

### I. 노드 특성과 탐색 효과 분석 (RQ2) 【결과 후 작성】

### J. 모의 결손 조건에서의 강건성 (RQ3) 【결과 후 작성】

### K. 계산 효율성 (RQ4)

표 6은 실험 1에서 측정한 모델별 계산 비용을 데이터셋 10종에 대해 평균한 값이다. 측정 조건은 같은 서버, 단일 스레드이다.

**표 6. 모델별 계산 비용 (데이터셋 10종 평균)**

| 모델 | 학습 시간 (s) | 샘플당 추론 (µs) | 노드 수 | 분할 평가 횟수 | 최대 메모리 (MB) | 모델 크기 (KB) |
|---|---|---|---|---|---|---|
| CART | 0.055 | 1.13 | 63.9 | 211,015 | 4.14 | 7.4 |
| SPT | 0.062 | 1.18 | 69.3 | 222,446 | 4.00 | 7.9 |
| Adaptive SPT | 0.060 | 1.17 | 71.7 | 217,787 | 4.16 | 8.2 |
| Selective SPT | 0.060 | 1.15 | 67.1 | 224,188 | 4.45 | 9.6 |
| sklearn CART | 0.015 | 1.01 | 65.2 | — | 0.39 | 6.7 |
| Random Forest (참고) | 0.187 | 31.04 | 30,086.6 | — | 0.51 | 2,576.2 |

**제안 정책의 추가 비용.** 데이터셋별 CART 대비 비율의 중앙값을 보면, 제안한 분할 정책은 계산 비용을 거의 늘리지 않았다.

| 모델 | 학습 시간 (CART 대비) | 분할 평가 횟수 (CART 대비) |
|---|---|---|
| Adaptive SPT | 1.13배 | 1.07배 |
| SPT | 1.12배 | 1.04배 |
| Selective SPT | 1.08배 | 1.02배 |

III-G의 분석대로, 추가 비용은 정책 자체가 아니라 무작위 분할로 트리 모양(노드 수)이 달라진 데서 생긴다.

**구현체 차이.** 자체 구현은 scikit-learn CART보다 학습이 약 6배 느렸고, 메모리를 약 10배 더 썼다(데이터셋별 중앙값). 자체 구현은 Python과 NumPy로, scikit-learn은 컴파일된 코드로 작성되었기 때문이다. 알고리즘 차이가 아니므로, 제안 정책의 비용은 같은 구현체 안의 비교(CART 대비)로 판단한다.

**앙상블과의 비교.** Random Forest(참고)는 자체 CART 대비 학습 시간이 약 3.4배, 샘플당 추론 시간이 약 19배, 모델 크기가 약 196배였다(데이터셋별 중앙값). 트리 100개로 구성되어 분할 규칙을 경로로 해석할 수도 없다.

**측정 조건.** 모든 지표는 같은 서버에서 측정하였다. SECOM은 내부 검증 방식을 수정한 뒤 같은 서버에서 다시 실행한 결과이다. 자체 구현 모델의 성능 지표는 다른 환경(macOS)에서 재실행한 결과와 완전히 일치하여, 실험이 재현 가능함을 확인하였다.

---

## V. 결론 (CONCLUSION) 【결과 후 작성】

결론은 RQ별로 답하는 형식으로 쓴다. 성능 개선이 확인되지 않은 RQ는 그 범위와 이유(노드 특성, 데이터 구조, 탐색 확률)를 한계로 제시한다.

---

## 참고문헌 (REFERENCES)

서지 정보는 투고 전에 원문으로 최종 확인한다. 【확인 필요】 표시는 저자·서지를 아직 확인하지 못한 항목이다.

[1] J. Choi, Y. Lee, E. Yun, and G. Lee, "Sparse probabilistic splits for tree ensembles: A tunable regularizer for stable generalization on tabular data," *IEEE Access*, vol. 14, pp. 7430–7442, 2026, doi: 10.1109/ACCESS.2026.3651790.
[2] J. R. Quinlan, "Induction of decision trees," *Mach. Learn.*, vol. 1, no. 1, pp. 81–106, 1986.
[3] L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, *Classification and Regression Trees*. Belmont, CA, USA: Wadsworth, 1984.
[4] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001.
[5] L. Breiman, "Bagging predictors," *Mach. Learn.*, vol. 24, no. 2, pp. 123–140, 1996.
[6] P. Geurts, D. Ernst, and L. Wehenkel, "Extremely randomized trees," *Mach. Learn.*, vol. 63, no. 1, pp. 3–42, 2006.
[7] L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?" in *Proc. NeurIPS*, 2022, pp. 507–520.
[8] R. Shwartz-Ziv and A. Armon, "Tabular data: Deep learning is not all you need," *Inf. Fusion*, vol. 81, pp. 84–90, 2022.
[9] R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. Cambridge, MA, USA: MIT Press, 2018.
[10] S. K. Murthy and S. Salzberg, "Lookahead and pathology in decision tree induction," in *Proc. IJCAI*, 1995, pp. 1025–1031. 【확인 필요: 쪽수】
[11] S. Esmeir and S. Markovitch, "Anytime learning of decision trees," *J. Mach. Learn. Res.*, vol. 8, pp. 891–933, 2007.
[12] SPLIT, *Proc. ICML*, 2025. 【확인 필요: 저자·제목】
[13] Stochastic-ID3. 【확인 필요: 저자·제목·출처】
[14] L. Hyafil and R. L. Rivest, "Constructing optimal binary decision trees is NP-complete," *Inf. Process. Lett.*, vol. 5, no. 1, pp. 15–17, 1976.
[15] J. Demšar, "Statistical comparisons of classifiers over multiple data sets," *J. Mach. Learn. Res.*, vol. 7, pp. 1–30, 2006.
[16] M. Friedman, "The use of ranks to avoid the assumption of normality implicit in the analysis of variance," *J. Amer. Statist. Assoc.*, vol. 32, no. 200, pp. 675–701, 1937.
[17] F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics Bull.*, vol. 1, no. 6, pp. 80–83, 1945.
[18] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, "Leakage in data mining: Formulation, detection, and avoidance," *ACM Trans. Knowl. Discov. Data*, vol. 6, no. 4, pp. 1–21, 2012.
[19] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.
[20] M. McCann and A. Johnston, "SECOM," UCI Machine Learning Repository, 2008. 【확인 필요: doi】
[21] P. Cortez, A. Cerdeira, F. Almeida, T. Matos, and J. Reis, "Modeling wine preferences by data mining from physicochemical properties," *Decis. Support Syst.*, vol. 47, no. 4, pp. 547–553, 2009.
[22] M. Buscema, S. Terzi, and W. Tastle, "Steel Plates Faults," UCI Machine Learning Repository, 2010. 【확인 필요: doi】
[23] M. Sikora and Ł. Wróbel, "Application of rule induction algorithms for analysis of data collected by seismic hazard monitoring systems in coal mines," *Arch. Min. Sci.*, vol. 55, no. 1, pp. 91–114, 2010.
[24] N. Helwig, E. Pignanelli, and A. Schütze, "Condition monitoring of a complex hydraulic system using multivariate statistics," in *Proc. IEEE I2MTC*, 2015, pp. 210–215.
[25] W. Wolberg, O. Mangasarian, N. Street, and W. Street, "Breast Cancer Wisconsin (Diagnostic)," UCI Machine Learning Repository, 1993, doi: 10.24432/C5DW2B.
[26] V. G. Sigillito, S. P. Wing, L. V. Hutton, and K. B. Baker, "Classification of radar returns from the ionosphere using neural networks," *Johns Hopkins APL Tech. Dig.*, vol. 10, pp. 262–266, 1989.
[27] R. P. Gorman and T. J. Sejnowski, "Analysis of hidden units in a layered network trained to classify sonar targets," *Neural Netw.*, vol. 1, no. 1, pp. 75–89, 1988.
[28] K. Mansouri, T. Ringsted, D. Ballabio, R. Todeschini, and V. Consonni, "Quantitative structure–activity relationship models for ready biodegradability of chemicals," *J. Chem. Inf. Model.*, vol. 53, no. 4, pp. 867–878, 2013.
[29] B. Antal and A. Hajdu, "An ensemble-based system for automatic screening of diabetic retinopathy," *Knowl.-Based Syst.*, vol. 60, pp. 20–27, 2014.
[30] R. J. A. Little and D. B. Rubin, *Statistical Analysis with Missing Data*, 3rd ed. Hoboken, NJ, USA: Wiley, 2019.
[31] C. Bergmeir and J. M. Benítez, "On the use of cross-validation for time series predictor evaluation," *Inf. Sci.*, vol. 191, pp. 192–213, 2012.
