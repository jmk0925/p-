# 학과 서버 사용 규칙 (공용 계정)

서버 주소와 계정은 팀 내부에서만 공유합니다(이 공개 저장소에 적지 않습니다). 교내망에서만 접속되고, 계정 하나를 팀이 같이 씁니다.

## 폴더 규칙

| 폴더 | 용도 | 규칙 |
|---|---|---|
| `~/adaptive_sps` | **공식 실험** | 코드를 직접 고치지 않습니다. `git pull`로 받은 main 코드로만 실행합니다 |
| `~/work/<이름>/adaptive_sps` | 개인 개발·시험 | 각자 clone해서 마음대로 씁니다. 다른 사람 폴더는 건드리지 않습니다 |

개인 폴더 만들기:

```bash
mkdir -p ~/work/<이름> && cd ~/work/<이름>
git clone https://github.com/jmk0925/p-.git adaptive_sps && cd adaptive_sps
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
ln -s ~/adaptive_sps/data/raw data/raw          # 원본 데이터는 공식 폴더 것을 같이 씀
PYTHONPATH=src python -m aspt_bench build-cache
```

## 실험 돌리기

```bash
export ASPT_USER=<이름>                          # 매번 접속할 때 (누가 돌렸는지 기록)
cd ~/adaptive_sps && git pull && source .venv/bin/activate
tmux new -s <이름>-exp5                           # SSH 가 끊겨도 계속 돌게
./run.sh configs/exp5_missing.yaml               # 끊겼으면 --resume 을 붙여 이어서
```

- 실행 기록은 `results/runs.tsv`에 남습니다(시작 시각, 사람, 설정, 코드 커밋, 성공 여부).
- 같은 설정을 두 사람이 동시에 돌리지 않습니다. 시작하기 전에 `tmux ls`와 `tail results/runs.tsv`로 확인하세요.
- `run.sh`는 실험 하나당 CPU 1개만 씁니다. 서버 CPU가 32개라서 서로 다른 실험 여러 개를 동시에 돌려도 됩니다.

## 결과 보기

- 서버에 접속하지 않아도 됩니다. GitHub의 `results` 브랜치를 보세요: https://github.com/jmk0925/p-/tree/results/reports
- 실험이 끝나면 돌린 사람이 결과를 올립니다:

  ```bash
  scripts/publish_results.sh exp5_missing "한 줄 메모"
  ```

- 결손 실험 대시보드는 위 결과로 갱신합니다.

## 하지 말 것

- 홈 폴더(`~`)에 개인 파일을 두지 않습니다. 공용 계정이라 팀원 모두가 볼 수 있습니다.
- 서버에서 `gh auth login`이나 개인 GitHub 로그인을 하지 않습니다. 결과는 이 저장소 전용 배포 키(`~/.ssh/p_deploy_key`)로만 올립니다.
- `rm -rf`에는 항상 전체 경로를 씁니다. `~/adaptive_sps/results`는 공식 결과이니 지우기 전에 팀에 알립니다.
