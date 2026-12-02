"""명령행 진입점: python -m aspt_bench <command>

  data            데이터셋 10종(+합성) 로드 확인 및 요약
  build-cache     Hydraulic 특성 추출 캐시 + fold 인덱스 생성
  check-model     팀원 모델이 공통 인터페이스를 지키는지 점검  (예: check-model aspt.spt:SPT)
  run             YAML 설정으로 실험 실행                         (예: run configs/smoke.yaml)
  report          SQLite 결과를 CSV·Markdown 으로 요약           (예: report results/smoke.sqlite)
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="aspt_bench", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("data")
    d.add_argument("names", nargs="*")
    d.add_argument("--all", action="store_true", help="합성·hydraulic 변형 포함 전체")

    b = sub.add_parser("build-cache")
    b.add_argument("--folds", type=int, default=5)
    b.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])

    c = sub.add_parser("check-model")
    c.add_argument("cls")
    c.add_argument("--params", default="{}", help='JSON, 예: \'{"p": 0.2}\'')

    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("--db")
    r.add_argument("--resume", action="store_true", help="같은 run_key 로 완료된 실행은 건너뜀")
    r.add_argument("--fail-fast", action="store_true")
    r.add_argument("--report", action="store_true", help="실행 후 리포트 생성")

    rp = sub.add_parser("report")
    rp.add_argument("db")
    rp.add_argument("--out")
    rp.add_argument("--experiment-id", type=int)
    rp.add_argument("--robustness", action="store_true", help="결손 시나리오 집계(robustness.csv, mask_check.csv) 추가")

    a = p.parse_args(argv)

    if a.cmd == "data":
        from .datasets import PLAN_DATASETS, list_datasets, load_dataset

        names = a.names or (list_datasets() if a.all else PLAN_DATASETS)
        ok = True
        for n in names:
            try:
                print(load_dataset(n).summary())
            except Exception as e:
                ok = False
                print(f"{n:22s} FAILED {type(e).__name__}: {e}")
        return 0 if ok else 1

    if a.cmd == "build-cache":
        from .datasets import PLAN_DATASETS, build_hydraulic_features, load_dataset
        from .splits import get_folds

        build_hydraulic_features()
        for n in PLAN_DATASETS:
            ds = load_dataset(n)
            for s in a.seeds:
                get_folds(ds, "stratified", a.folds, s)
            if ds.official_split is not None:
                get_folds(ds, "official", 1, 0)
            if ds.order is not None:
                get_folds(ds, "ordered", a.folds, 0)
            print(f"cached folds: {n}")
        return 0

    if a.cmd == "check-model":
        from .models import check_model_contract

        for m in check_model_contract(a.cls, json.loads(a.params)):
            print("  ✓", m)
        print("contract OK")
        return 0

    if a.cmd == "run":
        from .runner import run_experiment

        db = run_experiment(a.config, a.db, resume=a.resume, fail_fast=a.fail_fast)
        if a.report:
            from .report import write_report

            print("report:", write_report(db))
            from .runner import load_config
            from .report import write_robustness

            if load_config(a.config)[0]["robustness"]:
                write_robustness(db)
        return 0

    if a.cmd == "report":
        from .report import write_report

        print("report:", write_report(a.db, a.out, a.experiment_id))
        if a.robustness:
            from .report import write_robustness

            write_robustness(a.db, a.out, a.experiment_id)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
