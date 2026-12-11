"""깊이를 맞춘 정규화 비교: 정규화 효과에서 '내부 검증이 다른 깊이를 고른 효과'를 뺀다.

최종 비교(exp_final)에서 CART가 fold마다 고른 깊이·최소 잎을 그대로 쓰고, 정규화 값만 바꾼다.
  - 축소 CART(γ 선택): γ ∈ {0, 1, 5}를 러너와 같은 내부 검증 분할로 고름
  - 정규화 CART(λ 선택): λ ∈ {0, 1, 5}를 같은 방식으로 고름
  - 축소 CART(γ = 5 고정), 정규화 CART(λ = 5 고정): 선택 없이 정규화를 항상 켬
같은 fold의 CART와 시험 Macro-F1을 비교한다.

    python scripts/depth_matched.py --db results/exp_final.sqlite --out docs/analysis/depth_matched
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aspt_bench.datasets import load_dataset            # noqa: E402
from aspt_bench.metrics import compute_metrics          # noqa: E402
from aspt_bench.models import build_model               # noqa: E402
from aspt_bench.preprocess import Preprocessor          # noqa: E402
from aspt_bench.runner import _select_params, model_seed  # noqa: E402
from aspt_bench.splits import get_folds                 # noqa: E402

DESIGN = ["breast_cancer", "secom", "wine_quality"]
VARIANTS = {
    "shrink_sel": ("aspt.regularized:ShrinkCART", {"shrink_gamma": [0.0, 1.0, 5.0]}),
    "reg_sel": ("aspt.regularized:RegularizedCART", {"reg_lambda": [0.0, 1.0, 5.0]}),
    "shrink_g5": ("aspt.regularized:ShrinkCART", {"shrink_gamma": [5.0]}),
    "reg_l5": ("aspt.regularized:RegularizedCART", {"reg_lambda": [5.0]}),
    "rbc_sel": ("aspt.rbc:RBCCARTTunable", {"gamma": [0.0, 1.0, 5.0]}),
}
LABEL = {"shrink_sel": "축소 CART (γ 선택)", "reg_sel": "정규화 CART (λ 선택)",
         "shrink_g5": "축소 CART (γ = 5 고정)", "reg_l5": "정규화 CART (λ = 5 고정)",
         "rbc_sel": "RBC-CART (γ 선택, η = 1)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default=str(ROOT / "docs/analysis/depth_matched"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(ROOT / "configs/exp_final.yaml"))
    val, pp_cfg = cfg["validation"], cfg["preprocessing"]
    runs = pd.read_sql("""select r.dataset, r.seed, r.fold, r.params, m.value f1 from model_runs r join metrics m
                          using(run_id) where r.model='cart' and r.status='done' and m.scenario='clean'
                          and m.split='test' and m.metric='macro_f1'""", sqlite3.connect(a.db))
    rows = []
    for name in sorted(runs.dataset.unique()):
        ds = load_dataset(name)
        strategy = val.get("overrides", {}).get(name, {}).get("strategy", val["strategy"])
        for seed in val["seeds"]:
            for fold, (tr, te) in enumerate(get_folds(ds, strategy, val["folds"], seed)):
                r = runs[(runs.dataset == name) & (runs.seed == seed) & (runs.fold == fold)].iloc[0]
                base = {k: v for k, v in json.loads(r.params).items()}
                mseed = model_seed(seed, fold)
                X_tr, y_tr, X_te, y_te = ds.X.iloc[tr], ds.y[tr], ds.X.iloc[te], ds.y[te]
                time_rank = None
                if strategy in ("forward", "ordered") and ds.order is not None:
                    rank = np.empty(ds.n_samples, dtype=np.int64)
                    rank[ds.order] = np.arange(ds.n_samples)
                    time_rank = rank[tr]
                pp = Preprocessor.from_config(pp_cfg).fit(X_tr)
                A_tr, A_te = pp.transform(X_tr), pp.transform(X_te)
                rec = {"dataset": name, "seed": seed, "fold": fold, "cart": float(r.f1),
                       "max_depth": base["max_depth"], "min_samples_leaf": base["min_samples_leaf"]}
                for key, (cls, grid) in VARIANTS.items():
                    spec = {"class": cls, "params": dict(base), "param_grid": grid}
                    params, _, _ = _select_params(spec, X_tr, y_tr, ds, pp_cfg, val["selection_metric"],
                                                  val["inner_val_size"], seed, mseed, time_rank)
                    m = build_model(cls, params, mseed).fit(A_tr, y_tr)
                    pred = np.asarray(m.predict(A_te)).astype(np.int64)
                    rec[key] = compute_metrics(y_te, pred, None, ds.n_classes, ds.positive_class)["macro_f1"]
                    rec[key + "_value"] = list(grid.values())[0] if len(list(grid.values())[0]) == 1 else \
                        params[list(grid)[0]]
                rows.append(rec)
        print("done:", name, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_run.csv", index=False)

    D = df.groupby("dataset")[["cart"] + list(VARIANTS)].mean()
    ev = [d for d in D.index if d not in DESIGN]
    res = []
    for key in VARIANTS:
        for idx, scope in [(ev, "평가 7종"), (list(D.index), "10종")]:
            d = D.loc[idx, key] - D.loc[idx, "cart"]
            p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            res.append({"model": key, "scope": scope, "mean": float(D.loc[idx, key].mean()),
                        "diff_pp": float(d.mean() * 100), "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
                        "p": float(p)})
        x = df[key] - df.cart
        res[-1]["run_changed"] = float((x != 0).mean())
        res[-1]["run_better"] = float((x > 0).mean())
        res[-1]["run_worse"] = float((x < 0).mean())
    R = pd.DataFrame(res)
    R.to_csv(out / "summary.csv", index=False)
    D.to_csv(out / "by_dataset.csv")
    sel = {k: df[k + "_value"].value_counts().sort_index().to_dict() for k in ("shrink_sel", "reg_sel", "rbc_sel")}
    json.dump({"cart_mean": {"평가 7종": float(D.loc[ev, "cart"].mean()), "10종": float(D["cart"].mean())},
               "selected_values": {k: {str(a): int(b) for a, b in v.items()} for k, v in sel.items()}},
              open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(R.round(4).to_string())
    print(sel)


if __name__ == "__main__":
    main()
