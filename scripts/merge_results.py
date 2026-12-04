"""두 실험 DB를 하나로 합친다. 일부 데이터셋만 다시 돌렸을 때, 그 데이터셋 결과를 재실행본으로 바꿔 끼운다.

    python scripts/merge_results.py results/exp1.sqlite results/exp1_all.sqlite results/exp1_all_secom.sqlite --replace secom

- 출력 DB = base 전체 − (--replace 데이터셋의 실행) + override 의 해당 데이터셋 실행
- run_id·experiment_id 는 겹치지 않게 다시 매긴다. 실험 기록(experiments)은 두 개 모두 남는다.
- host(컴퓨터 이름)는 공개 저장소에 올라갈 수 있어 비운다.
"""
from __future__ import annotations

import argparse
import shutil
import sqlite3
from pathlib import Path

RUN_TABLES = ["metrics", "resources", "node_logs", "scenarios"]


def cols(con, table):
    return [r[1] for r in con.execute(f"PRAGMA table_info({table})")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("base")
    ap.add_argument("override")
    ap.add_argument("--replace", nargs="+", required=True, help="override 에서 가져올 데이터셋")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"이미 있음: {out} (지우고 다시 실행)")
    shutil.copy(a.base, out)
    con = sqlite3.connect(out)
    q = ",".join("?" * len(a.replace))

    old = [r[0] for r in con.execute(f"SELECT run_id FROM model_runs WHERE dataset IN ({q})", a.replace)]
    for t in RUN_TABLES:
        con.executemany(f"DELETE FROM {t} WHERE run_id=?", [(r,) for r in old])
    con.execute(f"DELETE FROM error_logs WHERE dataset IN ({q})", a.replace)
    con.execute(f"DELETE FROM model_runs WHERE dataset IN ({q})", a.replace)

    con.execute("ATTACH DATABASE ? AS o", (a.override,))
    exp_off = con.execute("SELECT COALESCE(MAX(experiment_id),0) FROM experiments").fetchone()[0]
    run_off = con.execute("SELECT COALESCE(MAX(run_id),0) FROM model_runs").fetchone()[0]

    ec = [c for c in cols(con, "experiments") if c != "experiment_id"]
    con.execute(f"INSERT INTO experiments (experiment_id,{','.join(ec)}) "
                f"SELECT experiment_id+{exp_off},{','.join(ec)} FROM o.experiments")
    rc = [c for c in cols(con, "model_runs") if c not in ("run_id", "experiment_id")]
    con.execute(f"INSERT INTO model_runs (run_id,experiment_id,{','.join(rc)}) "
                f"SELECT run_id+{run_off},experiment_id+{exp_off},{','.join(rc)} FROM o.model_runs "
                f"WHERE dataset IN ({q})", a.replace)
    keep = f"run_id IN (SELECT run_id FROM o.model_runs WHERE dataset IN ({q}))"
    for t in RUN_TABLES:
        c = [x for x in cols(con, t) if x != "run_id"]
        con.execute(f"INSERT INTO {t} (run_id,{','.join(c)}) SELECT run_id+{run_off},{','.join(c)} "
                    f"FROM o.{t} WHERE {keep}", a.replace)
    ec2 = [c for c in cols(con, "error_logs") if c not in ("error_id", "experiment_id", "run_id")]
    con.execute(f"INSERT INTO error_logs (experiment_id,run_id,{','.join(ec2)}) "
                f"SELECT experiment_id+{exp_off},run_id+{run_off},{','.join(ec2)} FROM o.error_logs "
                f"WHERE dataset IN ({q})", a.replace)
    con.execute("UPDATE experiments SET host=NULL")
    con.commit()
    con.execute("DETACH DATABASE o")
    con.execute("VACUUM")
    for ds, n in con.execute("SELECT dataset, COUNT(*) FROM model_runs WHERE status='done' GROUP BY dataset"):
        print(f"{ds:22s} {n}")
    con.close()
    print(f"합침: {out}  ({', '.join(a.replace)} ← {a.override})")


if __name__ == "__main__":
    main()
