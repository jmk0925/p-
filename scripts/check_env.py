"""지금 환경이 공식 실행 환경(학과 서버)과 같은지 확인한다.

    python scripts/check_env.py            데이터셋 10종 해시 + 라이브러리 버전 비교
    python scripts/check_env.py --quick    라이브러리 버전만 비교

기준값은 configs/reference_env.json (서버 실험 1 기록).
- 데이터 해시가 다르면 같은 실험이라도 결과가 달라질 수 있다 → 이 환경의 결과를 논문 표에 섞지 않는다.
- 라이브러리 버전이 다르면 자체 구현 모델(numpy만 사용)의 성능은 보통 같지만, scikit-learn 모델(sk_cart, sk_rf)
  결과와 학습 시간은 달라질 수 있다 → 시간 지표와 sklearn 모델 결과는 서버 값만 쓴다.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ref = json.loads((ROOT / "configs" / "reference_env.json").read_text(encoding="utf-8"))
    import numpy
    import pandas
    import scipy
    import sklearn

    now = {"numpy": numpy.__version__, "pandas": pandas.__version__, "sklearn": sklearn.__version__,
           "scipy": scipy.__version__}
    py = sys.version.split()[0]
    n_diff = 0
    print("== 라이브러리 (공식 환경 기준)")
    print(f"  {'python':8s} {py:10s} 기준 {ref['python']:10s} {'OK' if py == ref['python'] else '다름'}")
    for k, v in ref["libraries"].items():
        ok = now.get(k) == v
        print(f"  {k:8s} {now.get(k, '-'):10s} 기준 {v:10s} {'OK' if ok else '다름'}")
    lib_same = py == ref["python"] and all(now.get(k) == v for k, v in ref["libraries"].items())

    if "--quick" not in sys.argv:
        from aspt_bench import load_dataset

        print("== 데이터셋 해시")
        for name, h in ref["dataset_hashes"].items():
            try:
                got = load_dataset(name).data_hash()
            except Exception as e:  # 원본 파일 없음 등
                got = f"오류: {type(e).__name__}"
            ok = got == h
            n_diff += not ok
            print(f"  {name:22s} {got:18s} {'OK' if ok else '다름 (기준 ' + h + ')'}")

    print()
    if n_diff:
        print(f"데이터 {n_diff}종이 공식 환경과 다릅니다. 이 환경의 결과는 논문 표에 섞지 마세요.")
        print("  Hydraulic 이라면: git pull 로 data/reference/ 의 기준 파일을 받은 뒤 다시 확인하세요.")
    elif "--quick" not in sys.argv:
        print("데이터 10종 모두 공식 환경과 같습니다.")
    if not lib_same:
        print("라이브러리 버전이 다릅니다. 자체 구현 모델 성능은 같게 나오는 것을 확인했지만(Mac·서버 비교),")
        print("sklearn 모델 결과와 학습 시간은 서버 값만 논문에 씁니다.")
    return 1 if n_diff else 0


if __name__ == "__main__":
    sys.exit(main())
