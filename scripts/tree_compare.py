"""트리 구조 비교: 무작위 분할 모델의 트리가 CART 트리와 얼마나, 어디서 다른가 (12/11 미팅 요청).

최종 비교(exp_final)와 같은 fold·전처리·선택된 하이퍼파라미터·모델 seed로 트리를 다시 학습한다.
다시 학습한 트리의 시험 Macro-F1이 DB 값과 같은지 run마다 확인한 뒤(재현 확인), 같은 fold의 CART 트리와
노드 단위로 비교한다. 노드는 루트에서의 경로(L/R)로 맞춘다.

    python scripts/tree_compare.py --db results/exp_final.sqlite --out docs/analysis/tree_compare

노드 분류 (무작위 모델의 내부 노드)
  same    : 같은 경로의 CART 노드와 변수·임계값이 같은 탐욕적 분할
  differ  : 탐욕적 분할이지만 CART와 다름 (위쪽에서 바뀐 분할 때문에 데이터가 달라진 경우)
  random  : 무작위 분할
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aspt_bench.datasets import load_dataset          # noqa: E402
from aspt_bench.metrics import compute_metrics        # noqa: E402
from aspt_bench.models import build_model             # noqa: E402
from aspt_bench.preprocess import Preprocessor        # noqa: E402
from aspt_bench.runner import model_seed              # noqa: E402
from aspt_bench.splits import get_folds               # noqa: E402

MODELS = ["cart", "spt", "adaptive_spt", "selective_spt", "aspt"]
LABEL = {"cart": "CART", "spt": "SPT", "adaptive_spt": "Adaptive v1",
         "selective_spt": "Selective", "aspt": "ASPT v1", "adaptive_v2": "Adaptive v2", "aspt_v2": "ASPT v2",
         "reg_cart": "정규화 CART", "reg_spt": "정규화 SPT", "reg_aspt_v2": "정규화 ASPT v2",
         "shrink_cart": "축소 CART", "shrink_selective": "축소 Selective",
         "vte": "VTE (무작위)", "topk_vte": "Top-k VTE"}
COLOR = {"same": "#c9c9c9", "differ": "#4c78a8", "random": "#e45756", "leaf": "#ffffff"}
DESIGN = ["breast_cancer", "secom", "wine_quality"]


# ---------------------------------------------------------------- 트리 펼치기
def flatten(model):
    """전위 순회로 node_id를 다시 매겨(학습 때와 같은 순서) 경로별 노드 정보를 만든다."""
    model = getattr(model, "model_", model)      # VTE 처럼 최종 트리를 감싼 모델
    logs = {lg["node_id"]: lg for lg in model.node_logs()}
    nodes, counter = {}, [0]

    def walk(node, path, depth):
        nid = counter[0]
        counter[0] += 1
        if node["is_leaf"]:
            nodes[path] = {"leaf": True, "depth": depth}
            return
        lg = logs.get(nid, {})
        nodes[path] = {"leaf": False, "depth": depth, "feature": int(node["feature"]),
                       "threshold": float(node["threshold"]),
                       "split_type": lg.get("split_type", "greedy"), "n": lg.get("n_samples")}
        walk(node["left"], path + "L", depth + 1)
        walk(node["right"], path + "R", depth + 1)

    walk(model.tree_, "", 0)
    return nodes


def classify(nodes, cart_nodes):
    for path, nd in nodes.items():
        if nd["leaf"]:
            nd["status"] = "leaf"
        elif nd["split_type"] == "random":
            nd["status"] = "random"
        else:
            c = cart_nodes.get(path)
            same = (c is not None and not c["leaf"] and c["feature"] == nd["feature"]
                    and np.isclose(c["threshold"], nd["threshold"]))
            nd["status"] = "same" if same else "differ"
    return nodes


# ---------------------------------------------------------------- 다시 학습
def load_runs(specs):
    """specs: [(db 경로, 모델 이름), ...]. 같은 모델 이름이 여러 DB에 있으면 먼저 나온 DB를 쓴다."""
    frames, seen = [], set()
    for db, m in specs:
        if m in seen:
            continue
        seen.add(m)
        con = sqlite3.connect(db)
        frames.append(pd.read_sql(
            """select r.dataset, r.model, r.model_class, r.seed, r.fold, r.model_seed, r.params, m.value f1
               from model_runs r join metrics m using(run_id)
               where r.status='done' and m.scenario='clean' and m.split='test' and m.metric='macro_f1'
                 and r.model=?""", con, params=(m,)))
    return pd.concat(frames, ignore_index=True)


def refit_all(specs, cfg):
    runs = load_runs(specs)
    val = cfg["validation"]
    rows, trees = [], {}
    for name in sorted(runs.dataset.unique()):
        ds = load_dataset(name)
        strategy = val.get("overrides", {}).get(name, {}).get("strategy", val["strategy"])
        for seed in val["seeds"]:
            for fold, (tr, te) in enumerate(get_folds(ds, strategy, val["folds"], seed)):
                pp = Preprocessor.from_config(cfg["preprocessing"]).fit(ds.X.iloc[tr])
                A_tr, A_te = pp.transform(ds.X.iloc[tr]), pp.transform(ds.X.iloc[te])
                y_tr, y_te = ds.y[tr], ds.y[te]
                sub = runs[(runs.dataset == name) & (runs.seed == seed) & (runs.fold == fold)].set_index("model")
                fitted = {}
                for m in MODELS:
                    r = sub.loc[m]
                    assert int(r.model_seed) == model_seed(seed, fold)
                    model = build_model(r.model_class, json.loads(r.params), int(r.model_seed)).fit(A_tr, y_tr)
                    pred = np.asarray(model.predict(A_te)).astype(np.int64)
                    f1 = compute_metrics(y_te, pred, None, ds.n_classes, ds.positive_class)["macro_f1"]
                    fitted[m] = (model, pred, f1, float(r.f1))
                cart_nodes = flatten(fitted["cart"][0])
                for m in MODELS:
                    model, pred, f1, f1_db = fitted[m]
                    nodes = classify(flatten(model), cart_nodes)
                    trees[(name, seed, fold, m)] = nodes
                    internal = [n for n in nodes.values() if not n["leaf"]]
                    rnd = [n["depth"] for n in internal if n["status"] == "random"]
                    dif = [n["depth"] for n in internal if n["status"] in ("random", "differ")]
                    rows.append({
                        "dataset": name, "seed": seed, "fold": fold, "model": m,
                        "f1": f1, "f1_db": f1_db, "reproduced": bool(np.isclose(f1, f1_db, rtol=0, atol=1e-12)),
                        "f1_diff_vs_cart": f1 - fitted["cart"][2],
                        "pred_agree_cart": float(np.mean(pred == fitted["cart"][1])),
                        "n_internal": len(internal),
                        "share_same": np.mean([n["status"] == "same" for n in internal]) if internal else np.nan,
                        "n_random": len(rnd),
                        "first_random_depth": min(rnd) if rnd else np.nan,
                        "first_diff_depth": min(dif) if dif else np.nan,
                        "max_depth": json.loads(sub.loc[m].params).get("max_depth"),
                        "cart_max_depth": json.loads(sub.loc["cart"].params).get("max_depth"),
                    })
        print("done:", name, flush=True)
    return pd.DataFrame(rows), trees


# ---------------------------------------------------------------- 그림
def setup_plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for f in ["AppleGothic", "Apple SD Gothic Neo", "Nanum Gothic", "NanumGothic", "Malgun Gothic"]:
        if f in names:
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    return plt


def loc_group(d):
    if np.isnan(d):
        return "무작위 분할 없음"
    return {0: "루트", 1: "깊이 1", 2: "깊이 2"}.get(int(d), "깊이 3 이상")


GROUP_ORDER = ["루트", "깊이 1", "깊이 2", "깊이 3 이상", "무작위 분할 없음"]


def fig_depth(df, trees, plt, out):
    RM = set(random_models(df))
    rnd = [(m, n["depth"]) for (ds, s, f, m), nodes in trees.items() if m in RM
           for n in nodes.values() if not n["leaf"] and n["status"] == "random"]
    allint = [(m, n["depth"]) for (ds, s, f, m), nodes in trees.items() if m in RM
              for n in nodes.values() if not n["leaf"]]
    r = pd.DataFrame(rnd, columns=["model", "depth"])
    a = pd.DataFrame(allint, columns=["model", "depth"])
    depths = range(0, int(a.depth.max()) + 1)
    rate = (r.groupby("depth").size() / a.groupby("depth").size()).reindex(depths).fillna(0)
    share = (r.groupby("depth").size() / len(r)).reindex(depths).fillna(0)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].bar(list(depths), share.values * 100, color=COLOR["random"])
    ax[0].set_title(f"무작위 분할이 일어난 깊이 (무작위 모델 {len(RM)}종 합)")
    ax[0].set_xlabel("깊이 (0 = 루트)")
    ax[0].set_ylabel("전체 무작위 분할 중 비율 (%)")
    ax[1].plot(list(depths), rate.values * 100, marker="o", color=COLOR["random"])
    ax[1].set_ylim(0, max(30, rate.max() * 110))
    ax[1].set_title("깊이별로 노드가 무작위로 분할될 비율")
    ax[1].set_xlabel("깊이 (0 = 루트)")
    ax[1].set_ylabel("그 깊이의 분할 노드 중 무작위 (%)")
    fig.tight_layout()
    fig.savefig(out / "fig1_random_depth.png", dpi=160)
    plt.close(fig)
    return share, rate


def random_models(df):
    g = df.groupby("model").n_random.sum()
    return [m for m in g.index if g[m] > 0]


def fig_location(df, plt, out):
    x = df[df.model.isin(random_models(df))].copy()
    x["group"] = x.first_random_depth.map(loc_group)
    g = x.groupby("group").agg(n=("f1_diff_vs_cart", "size"), mean=("f1_diff_vs_cart", "mean"),
                               worse=("f1_diff_vs_cart", lambda s: (s < 0).mean()),
                               agree=("pred_agree_cart", "mean"), same=("share_same", "mean")).reindex(GROUP_ORDER)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    data = [x[x.group == k].f1_diff_vs_cart.values * 100 for k in GROUP_ORDER]
    ax[0].boxplot(data, showfliers=False, widths=0.55, medianprops={"color": "#333"})
    ax[0].plot(range(1, 6), g["mean"].values * 100, "D", color=COLOR["random"], label="평균")
    ax[0].axhline(0, color="#888", lw=0.8, ls="--")
    ax[0].set_xticks(range(1, 6), [f"{k}\n(n={int(n)})" for k, n in zip(GROUP_ORDER, g.n)], fontsize=8)
    ax[0].set_ylabel("같은 fold의 CART 대비 시험 Macro-F1 (%p)")
    ax[0].set_title("가장 얕은 무작위 분할의 위치별 성능 차이")
    ax[0].legend(frameon=False)
    ax[1].bar(range(1, 6), g.agree.values * 100, color="#4c78a8")
    ax[1].set_xticks(range(1, 6), GROUP_ORDER, fontsize=8)
    ax[1].set_ylim(min(80, g.agree.min() * 100 - 2), 100)
    ax[1].set_ylabel("시험 예측이 CART와 같은 비율 (%)")
    ax[1].set_title("CART와 예측 일치율")
    fig.tight_layout()
    fig.savefig(out / "fig2_by_location.png", dpi=160)
    plt.close(fig)
    return g


def fig_dataset(df, plt, out):
    x = df[df.model != "cart"]
    p = x.pivot_table(index="dataset", columns="model", values="share_same", aggfunc="mean")[MODELS[1:]]
    q = x.pivot_table(index="dataset", columns="model", values="pred_agree_cart", aggfunc="mean")[MODELS[1:]]
    order = p.mean(axis=1).sort_values().index
    p, q = p.loc[order], q.loc[order]
    w = max(11, 1.1 * p.shape[1] + 4)
    fig, ax = plt.subplots(1, 2, figsize=(w, 4.8), gridspec_kw={"wspace": 0.08})
    for a, t, title in [(ax[0], p, "CART와 같은 분할 노드 비율"), (ax[1], q, "시험 예측이 CART와 같은 비율")]:
        im = a.imshow(t.values * 100, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        a.set_xticks(range(t.shape[1]), [LABEL.get(m, m) for m in t.columns], fontsize=8,
                     rotation=40 if t.shape[1] > 5 else 0, ha="right" if t.shape[1] > 5 else "center")
        a.set_yticks(range(t.shape[0]), t.index if a is ax[0] else [""] * t.shape[0], fontsize=8)
        for i in range(t.shape[0]):
            for j in range(t.shape[1]):
                v = t.values[i, j] * 100
                a.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 60 else "#222")
        a.set_title(title + " (%)")
        a.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(out / "fig3_by_dataset.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return p, q


def fig_deterministic(df, plt, out):
    det = [m for m in MODELS[1:] if m in set(df.model) and m not in set(random_models(df))]
    if not det:
        return None
    x = df[df.model.isin(det)].copy()
    x["group"] = x.first_diff_depth.map(lambda d: "CART와 같음" if np.isnan(d) else
                                         {0: "루트", 1: "깊이 1", 2: "깊이 2"}.get(int(d), "깊이 3 이상"))
    order = ["루트", "깊이 1", "깊이 2", "깊이 3 이상", "CART와 같음"]
    g = x.groupby(["model", "group"]).agg(n=("f1_diff_vs_cart", "size"), mean=("f1_diff_vs_cart", "mean"),
                                          better=("f1_diff_vs_cart", lambda s: (s > 0).mean()),
                                          agree=("pred_agree_cart", "mean")).reset_index()
    fig, ax = plt.subplots(1, len(det), figsize=(5.5 * len(det), 3.8), squeeze=False)
    for a, m in zip(ax[0], det):
        sub = g[g.model == m].set_index("group").reindex(order)
        a.bar(range(5), sub["mean"].fillna(0).values * 100, color=["#4c78a8"] * 4 + ["#c9c9c9"])
        a.axhline(0, color="#888", lw=0.8, ls="--")
        a.set_xticks(range(5), [f"{k}\n(n={0 if np.isnan(v) else int(v)})" for k, v in zip(order, sub.n)], fontsize=8)
        a.set_title(f"{LABEL.get(m, m)}: 처음 달라진 깊이별 성능 차이")
        a.set_ylabel("같은 fold CART 대비 (%p)")
    fig.tight_layout()
    fig.savefig(out / "fig5_deterministic.png", dpi=160)
    plt.close(fig)
    return g


def fig_gallery(df, trees, plt, out, keys, models, max_depth=4):
    """같은 fold에서 CART와 여러 모델의 실제 트리를 나란히 그린다. keys: [(dataset, seed, fold), ...]"""
    from matplotlib.patches import Patch
    val = yaml.safe_load(open(ROOT / "configs/exp_final.yaml"))["validation"]
    cfg_pp = yaml.safe_load(open(ROOT / "configs/exp_final.yaml"))["preprocessing"]
    paths = []
    for i, (dsn, seed, fold) in enumerate(keys, 1):
        ds = load_dataset(dsn)
        strategy = val.get("overrides", {}).get(dsn, {}).get("strategy", val["strategy"])
        tr, _ = get_folds(ds, strategy, val["folds"], int(seed))[int(fold)]
        names = Preprocessor.from_config(cfg_pp).fit(ds.X.iloc[tr]).feature_names_
        ms = ["cart"] + [m for m in models if (dsn, seed, fold, m) in trees]
        ncol = 3
        nrow = int(np.ceil(len(ms) / ncol))
        fig, ax = plt.subplots(nrow, ncol, figsize=(7.2 * ncol, 4.3 * nrow), squeeze=False)
        for a in ax.ravel():
            a.axis("off")
        for a, m in zip(ax.ravel(), ms):
            r = df[(df.dataset == dsn) & (df.seed == seed) & (df.fold == fold) & (df.model == m)].iloc[0]
            if m == "cart":
                title = f"CART (깊이 {r.max_depth})   Macro-F1 {r.f1:.3f}"
            else:
                title = (f"{LABEL.get(m, m)} (깊이 {r.max_depth})   Macro-F1 {r.f1:.3f} "
                         f"({r.f1_diff_vs_cart * 100:+.1f}%p), 예측 일치 {r.pred_agree_cart * 100:.0f}%")
            draw_tree(a, trees[(dsn, seed, fold, m)], max_depth=max_depth, names=names, title=title)
        fig.suptitle(f"{dsn}, seed {seed}, fold {fold}: 같은 학습 데이터로 만든 트리", fontsize=12)
        fig.legend(handles=[Patch(fc=COLOR["same"], ec="#555", label="CART와 같은 분할"),
                            Patch(fc=COLOR["differ"], ec="#555", label="탐욕적이지만 CART와 다른 분할"),
                            Patch(fc=COLOR["random"], ec="#555", label="무작위 분할")],
                   loc="lower center", ncol=3, frameon=False, fontsize=10)
        fig.tight_layout(rect=(0, 0.04, 1, 0.96))
        path = out / f"fig6_gallery_{i}_{dsn}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path.name)
    return paths


def draw_tree(ax, nodes, max_depth=4, names=None, title=""):
    from matplotlib.patches import FancyBboxPatch
    pos, cnt = {}, [0]

    def layout(path):
        nd = nodes[path]
        if nd["leaf"] or nd["depth"] >= max_depth:
            pos[path] = cnt[0]
            cnt[0] += 1
            return pos[path]
        xl, xr = layout(path + "L"), layout(path + "R")
        pos[path] = (xl + xr) / 2
        return pos[path]

    layout("")
    W = max(cnt[0] - 1, 1)
    for path, x in pos.items():
        nd = nodes[path]
        y = -nd["depth"]
        if path:
            px, py = pos[path[:-1]], -(nd["depth"] - 1)
            ax.plot([px / W, x / W], [py, y], color="#999", lw=0.7, zorder=1)
        if nd["leaf"]:
            ax.plot(x / W, y, "o", ms=3, color="#bbb", zorder=2)
            continue
        cut = nd["depth"] >= max_depth
        fname = names[nd["feature"]] if names is not None else f"x{nd['feature']}"
        fname = str(fname)[:10]
        txt = "…" if cut else f"{fname}\n< {nd['threshold']:.3g}"
        ax.add_patch(FancyBboxPatch((x / W - 0.045, y - 0.28), 0.09, 0.56, boxstyle="round,pad=0.01",
                                    fc=COLOR[nd["status"]] if not cut else "#f2f2f2", ec="#555", lw=0.6, zorder=3))
        ax.text(x / W, y, txt, ha="center", va="center", fontsize=5.5, zorder=4,
                color="white" if nd["status"] in ("random", "differ") and not cut else "#222")
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-max_depth - 0.6, 0.6)
    ax.axis("off")
    ax.set_title(title, fontsize=9)


def fig_examples(df, trees, plt, out):
    from matplotlib.patches import Patch
    x = df[df.model == "spt"].copy()
    ex = []
    a = x[x.first_random_depth == 0].sort_values("f1_diff_vs_cart").head(1)
    b = x[x.first_random_depth.isin([2, 3]) & (x.max_depth == x.cart_max_depth)
          ].sort_values("pred_agree_cart", ascending=False).head(1)
    for r in [a, b]:
        if len(r):
            ex.append(r.iloc[0])
    fig, ax = plt.subplots(len(ex), 2, figsize=(14, 4.2 * len(ex)), squeeze=False)
    for i, r in enumerate(ex):
        key = (r.dataset, r.seed, r.fold)
        ds = load_dataset(r.dataset)
        names = None
        try:
            cfg_pp = {"impute": "median", "max_missing_rate": 0.5, "drop_constant": True, "add_indicator": False}
            val = yaml.safe_load(open(ROOT / "configs/exp_final.yaml"))["validation"]
            strategy = val.get("overrides", {}).get(r.dataset, {}).get("strategy", val["strategy"])
            tr, _ = get_folds(ds, strategy, val["folds"], int(r.seed))[int(r.fold)]
            names = Preprocessor.from_config(cfg_pp).fit(ds.X.iloc[tr]).feature_names_
        except Exception:
            names = None
        c = df[(df.dataset == r.dataset) & (df.seed == r.seed) & (df.fold == r.fold) & (df.model == "cart")].iloc[0]
        draw_tree(ax[i, 0], trees[key + ("cart",)], names=names,
                  title=f"CART  ({r.dataset}, seed {r.seed}, fold {r.fold}, 깊이 {c.max_depth})  Macro-F1 {c.f1:.3f}")
        draw_tree(ax[i, 1], trees[key + ("spt",)], names=names,
                  title=f"SPT  (같은 fold, 깊이 {r.max_depth})  Macro-F1 {r.f1:.3f}, CART와 예측 일치 {r.pred_agree_cart * 100:.0f}%")
    fig.legend(handles=[Patch(fc=COLOR["same"], ec="#555", label="CART와 같은 분할"),
                        Patch(fc=COLOR["differ"], ec="#555", label="탐욕적이지만 CART와 다른 분할"),
                        Patch(fc=COLOR["random"], ec="#555", label="무작위 분할")],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig4_tree_examples.png", dpi=170)
    plt.close(fig)
    return ex


def main():
    global MODELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, help="CART와 기본 모델을 읽을 DB")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="추가 모델: 'DB경로:모델1,모델2' 형식 (예: results/exp_v2_final.sqlite:adaptive_v2,aspt_v2)")
    ap.add_argument("--models", default=",".join(MODELS), help="--db 에서 읽을 모델 (cart 포함)")
    ap.add_argument("--config", default=str(ROOT / "configs/exp_final.yaml"))
    ap.add_argument("--out", default=str(ROOT / "docs/analysis/tree_compare"))
    ap.add_argument("--gallery", nargs="*", default=[], help="실제 트리를 나란히 그릴 fold: 'dataset:seed:fold'")
    ap.add_argument("--gallery-models", default="adaptive_v2,aspt_v2,reg_cart,shrink_cart,shrink_selective")
    ap.add_argument("--use-cache", action="store_true", help="다시 학습하지 않고 지난 결과로 그림만 다시 그림")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(a.config))
    import pickle
    cache = out / ".cache.pkl"
    if a.use_cache and cache.exists():
        df, trees = pickle.load(open(cache, "rb"))
        MODELS = list(dict.fromkeys(["cart"] + list(df.model.unique())))
    else:
        specs = [(a.db, m) for m in a.models.split(",")]
        for e in a.extra:
            db, ms = e.rsplit(":", 1)
            specs += [(db, m) for m in ms.split(",")]
        MODELS = [m for _, m in specs]
        df, trees = refit_all(specs, cfg)
        pickle.dump((df, trees), open(cache, "wb"))
    df.to_csv(out / "per_run.csv", index=False)
    print("재현:", int(df.reproduced.sum()), "/", len(df))
    plt = setup_plot()
    if random_models(df):
        share, rate = fig_depth(df, trees, plt, out)
        g = fig_location(df, plt, out)
    else:
        share, rate, g = pd.Series(dtype=float), pd.Series(dtype=float), pd.DataFrame()
    p, q = fig_dataset(df, plt, out)
    ex = fig_examples(df, trees, plt, out) if "spt" in set(df.model) else []
    gdet = fig_deterministic(df, plt, out)
    if a.gallery:
        keys = [(g.split(":")[0], int(g.split(":")[1]), int(g.split(":")[2])) for g in a.gallery]
        print("gallery:", fig_gallery(df, trees, plt, out, keys, a.gallery_models.split(",")))
    summ = df[df.model != "cart"].groupby("model").agg(
        n_internal=("n_internal", "mean"), n_random=("n_random", "mean"),
        no_random=("n_random", lambda s: (s == 0).mean()), share_same=("share_same", "mean"),
        agree=("pred_agree_cart", "mean"), f1_diff=("f1_diff_vs_cart", "mean"))
    json.dump({
        "reproduced": [int(df.reproduced.sum()), len(df)],
        "random_depth_share": share.round(4).to_dict(), "random_rate_by_depth": rate.round(4).to_dict(),
        "by_location": g.round(4).reset_index().to_dict("records") if len(g) else [],
        "random_models": random_models(df),
        "deterministic_by_first_diff": [] if gdet is None else gdet.round(4).to_dict("records"),
        "loc_by_model": df[df.model.isin(random_models(df))].assign(
            group=lambda d: d.first_random_depth.map(loc_group)).groupby(["model", "group"]).agg(
            n=("f1_diff_vs_cart", "size"), mean=("f1_diff_vs_cart", "mean")).round(4).reset_index().to_dict("records"),
        "by_model": summ.round(4).reset_index().to_dict("records"),
        "examples": [{"dataset": r.dataset, "seed": int(r.seed), "fold": int(r.fold),
                      "f1_diff": round(float(r.f1_diff_vs_cart), 4), "agree": round(float(r.pred_agree_cart), 4)}
                     for r in ex],
    }, open(out / "summary.json", "w"), ensure_ascii=False, indent=1)
    print(summ.round(3))
    print(g.round(3))


if __name__ == "__main__":
    main()
