# 서버 실행 요청 방법

논문 수치는 학과 서버(공식 환경)에서 얻은 결과만 쓴다. 서버 실행은 유진이 맡고, 팀원은 아래 순서로 요청한다.

## 요청 순서
1. **Colab에서 개발·확인한다.** `git pull` 후 `python scripts/check_env.py`로 데이터 10종이 모두 OK인지 본다.
2. **모델 코드를 올린다.** `src/aspt/` 아래에 클래스로 넣는다.
   - 기존 클래스를 고치지 말고 새 클래스를 추가한다. 기존 결과가 바뀌면 안 되기 때문이다.
   - 인터페이스 점검: `PYTHONPATH=src python -m aspt_bench check-model aspt.spt:새클래스`
3. **설정 파일을 만든다.** `configs/<실험이름>.yaml`. 가장 쉬운 방법은 비슷한 설정을 복사해 `experiment.name`, `db`, `models`만 바꾸는 것이다.
   - 실험 1과 같은 조건: `configs/exp_final.yaml`
   - 하이퍼파라미터 고정: `configs/exp2_matched.yaml`
   - 결손·불균형: `configs/exp3_robustness.yaml`
4. **작게 돌려 본다.** 데이터셋 1개, seed 1개로 줄인 사본을 Colab에서 돌려 에러가 없는지 확인한다.
5. **GitHub에 올리고 단톡에 요청한다.** 아래 양식을 쓴다.

```
[서버 실행 요청]
설정: configs/<실험이름>.yaml
목적: (예) LLDT의 K를 5로 바꿨을 때 10종 성능 확인
예상 규모: 데이터셋 n종 × 모델 m개 × 15회 = 약 N건
결과에서 볼 것: (예) Macro-F1, 분할 평가 횟수
분석 계획: docs/ANALYSIS_PLAN.md 에 추가했는지 (본실험이면 필수)
```

## 지켜야 할 것
- **실험 이름은 새로 짓는다.** 같은 이름을 쓰면 기존 결과 DB에 섞인다. 기존 실험에 모델을 추가할 때만 같은 이름을 쓰고, `:resume`으로 이어서 돌린다.
- **결과를 보기 전에 판단 기준을 적는다.** 본실험이면 무엇을 어떤 검정으로 볼지 `docs/ANALYSIS_PLAN.md`에 먼저 적는다.
- **설계에 쓴 데이터를 밝힌다.** 설정값을 정할 때 본 데이터셋을 요청서에 적는다. 논문에서 그 데이터셋을 뺀 결과도 함께 보고하기 위해서다.

## 서버 담당(유진)이 하는 일
```bash
cd ~/adaptive_sps && source .venv/bin/activate && git pull
export ASPT_USER=jmk0925
# 하나만
nohup ./run.sh configs/<실험이름>.yaml > /dev/null 2>&1 &
# 여러 개를 순서대로. 끝나면 결과 자동 업로드. 지금 도는 실험이 있으면 WAIT_FOR 로 기다림
PUBLISH=1 WAIT_FOR=<지금 도는 실험이름> nohup scripts/run_queue.sh configs/A.yaml configs/B.yaml > /dev/null 2>&1 &
```
결과는 GitHub results 브랜치의 `reports/<실험이름>/`에 올라간다. `.sqlite.gz`에는 노드 로그를 포함한 원본이 들어 있다.
