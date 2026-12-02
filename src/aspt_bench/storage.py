"""SQLite 결과 저장소(계획서 10.2).

테이블: datasets, experiments, model_runs, metrics, resources, node_logs, error_logs
metrics.split 은 'train' | 'val' | 'test' 로 구분하며, 모델 선택은 'val' 만 사용한다.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    name TEXT PRIMARY KEY, n_samples INTEGER, n_features INTEGER, n_classes INTEGER, task TEXT,
    domain TEXT, class_names TEXT, class_counts TEXT, missing_rate REAL, data_hash TEXT, description TEXT,
    registered_at TEXT
);
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, config_yaml TEXT, config_hash TEXT,
    code_version TEXT, host TEXT, platform TEXT, python TEXT, n_cpu INTEGER, library_versions TEXT,
    started_at TEXT, finished_at TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS model_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id INTEGER, run_key TEXT,
    dataset TEXT, model TEXT, model_class TEXT, params TEXT, hp_search TEXT,
    seed INTEGER, model_seed INTEGER, fold INTEGER, split_strategy TEXT, imbalance_ratio REAL,
    n_train INTEGER, n_test INTEGER, n_train_pos INTEGER, n_features_used INTEGER,
    val_score REAL, status TEXT, started_at TEXT, finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_key ON model_runs(run_key, status);
CREATE TABLE IF NOT EXISTS metrics (
    run_id INTEGER, scenario TEXT, split TEXT, metric TEXT, value REAL
);
CREATE INDEX IF NOT EXISTS idx_metrics_run ON metrics(run_id);
CREATE TABLE IF NOT EXISTS resources (
    run_id INTEGER PRIMARY KEY, fit_wall_s REAL, fit_cpu_s REAL, predict_wall_s REAL, predict_cpu_s REAL,
    latency_us_per_sample REAL, peak_mem_fit_mb REAL, peak_mem_predict_mb REAL, model_size_bytes INTEGER,
    depth REAL, n_leaves INTEGER, n_nodes INTEGER, split_eval_count INTEGER, random_split_count INTEGER,
    extra TEXT
);
CREATE TABLE IF NOT EXISTS node_logs (
    run_id INTEGER, node_id INTEGER, depth INTEGER, n_samples INTEGER, entropy REAL,
    best_gain REAL, second_gain REAL, p_node REAL, split_type TEXT, lookahead_improvement REAL,
    split_eval_count INTEGER, extra TEXT
);
CREATE INDEX IF NOT EXISTS idx_nodes_run ON node_logs(run_id);
CREATE TABLE IF NOT EXISTS scenarios (
    run_id INTEGER, scenario TEXT, info TEXT
);
CREATE TABLE IF NOT EXISTS error_logs (
    error_id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id INTEGER, run_id INTEGER, dataset TEXT,
    model TEXT, seed INTEGER, fold INTEGER, stage TEXT, error_type TEXT, message TEXT, traceback TEXT,
    created_at TEXT
);
"""

NODE_LOG_COLUMNS = ["node_id", "depth", "n_samples", "entropy", "best_gain", "second_gain", "p_node",
                    "split_type", "lookahead_improvement", "split_eval_count"]
RESOURCE_COLUMNS = ["fit_wall_s", "fit_cpu_s", "predict_wall_s", "predict_cpu_s", "latency_us_per_sample",
                    "peak_mem_fit_mb", "peak_mem_predict_mb", "model_size_bytes", "depth", "n_leaves",
                    "n_nodes", "split_eval_count", "random_split_count"]


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _json(o) -> str:
    return json.dumps(o, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x))


class Storage:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.path)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript(SCHEMA)
        self.con.commit()

    def close(self):
        self.con.close()

    # ------------------------------------------------------------------ experiments / datasets
    def start_experiment(self, **kw) -> int:
        kw = {**kw, "started_at": now(), "status": "running"}
        cols = ", ".join(kw)
        cur = self.con.execute(f"INSERT INTO experiments ({cols}) VALUES ({', '.join('?' * len(kw))})",
                               list(kw.values()))
        self.con.commit()
        return int(cur.lastrowid)

    def finish_experiment(self, experiment_id: int, status: str):
        self.con.execute("UPDATE experiments SET finished_at=?, status=? WHERE experiment_id=?",
                         (now(), status, experiment_id))
        self.con.commit()

    def upsert_dataset(self, ds):
        self.con.execute(
            "INSERT OR REPLACE INTO datasets VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (ds.name, ds.n_samples, ds.n_features, ds.n_classes, ds.task, ds.domain, _json(ds.class_names),
             _json(ds.class_counts()), ds.missing_rate, ds.data_hash(), ds.description, now()),
        )
        self.con.commit()

    # ------------------------------------------------------------------ runs
    def is_done(self, run_key: str) -> bool:
        r = self.con.execute("SELECT 1 FROM model_runs WHERE run_key=? AND status='done' LIMIT 1",
                             (run_key,)).fetchone()
        return r is not None

    def start_run(self, **kw) -> int:
        kw = {**kw, "status": "running", "started_at": now()}
        for k in ("params", "hp_search"):
            if k in kw and not isinstance(kw[k], str):
                kw[k] = _json(kw[k])
        cur = self.con.execute(f"INSERT INTO model_runs ({', '.join(kw)}) VALUES ({', '.join('?' * len(kw))})",
                               list(kw.values()))
        self.con.commit()  # 실패 시 rollback 해도 run 행은 남도록 즉시 커밋
        return int(cur.lastrowid)

    def finish_run(self, run_id: int, status: str, **kw):
        kw = {**kw, "status": status, "finished_at": now()}
        for k in ("params", "hp_search"):
            if k in kw and not isinstance(kw[k], str):
                kw[k] = _json(kw[k])
        sets = ", ".join(f"{k}=?" for k in kw)
        self.con.execute(f"UPDATE model_runs SET {sets} WHERE run_id=?", [*kw.values(), run_id])
        self.con.commit()

    def add_metrics(self, run_id: int, scenario: str, split: str, metrics: dict[str, float]):
        self.con.executemany("INSERT INTO metrics VALUES (?,?,?,?,?)",
                             [(run_id, scenario, split, k, v) for k, v in metrics.items()])

    def add_scenario(self, run_id: int, scenario: str, info: dict):
        self.con.execute("INSERT INTO scenarios VALUES (?,?,?)", (run_id, scenario, _json(info)))

    def add_resources(self, run_id: int, res: dict):
        fixed = {k: res.get(k) for k in RESOURCE_COLUMNS}
        extra = {k: v for k, v in res.items() if k not in RESOURCE_COLUMNS}
        cols = ["run_id", *RESOURCE_COLUMNS, "extra"]
        self.con.execute(f"INSERT OR REPLACE INTO resources ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                         [run_id, *fixed.values(), _json(extra)])

    def add_node_logs(self, run_id: int, logs: list[dict]):
        rows = []
        for r in logs:
            fixed = [r.get(k) for k in NODE_LOG_COLUMNS]
            extra = {k: v for k, v in r.items() if k not in NODE_LOG_COLUMNS}
            rows.append([run_id, *fixed, _json(extra) if extra else None])
        self.con.executemany(f"INSERT INTO node_logs VALUES ({', '.join('?' * (len(NODE_LOG_COLUMNS) + 2))})", rows)

    def log_error(self, **kw):
        kw = {**kw, "created_at": now()}
        self.con.execute(f"INSERT INTO error_logs ({', '.join(kw)}) VALUES ({', '.join('?' * len(kw))})",
                         list(kw.values()))
        self.con.commit()

    def commit(self):
        self.con.commit()
