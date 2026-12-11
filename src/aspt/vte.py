"""검증 기반 상위 탐색 SPS (Validated Top Exploration, VTE). 설계: docs/design/validated_top_exploration.md

1. 학습 데이터를 학습용(1 - val_size)과 검증용(val_size)으로 층화 분할한다.
2. 후보 0 = CART, 후보 1~K = 깊이 < d_top 에서만 확률 p_top 으로 무작위 분할(후보는 C_α)하고
   그 아래는 탐욕적으로 끝까지 키운 트리. 위쪽 구조가 같은 후보는 하나로 합친다.
3. 검증 Macro-F1이 CART보다 delta 넘게 높은 후보가 있으면 가장 높은 후보를, 없으면 CART를 고른다.
4. CART를 고르면 전체 학습 데이터로 CART를 다시 학습한다(결과가 CART와 같다).
   탐색 후보를 고르면 그 후보의 위쪽 분할(깊이 < d_top)을 고정하고, 아래는 전체 데이터로 탐욕적으로 다시 키운다.
"""
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from .spt import CART, SelectiveSPT


class TopSelectiveSPT(SelectiveSPT):
    """깊이 < d_top 노드에서만 확률 p_top 으로 Selective 무작위 분할을 하는 트리."""

    def __init__(self, max_depth=5, min_samples_leaf=2, min_samples_split=2, p_top=0.5, alpha=0.8,
                 d_top=1, random_state=None):
        super().__init__(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                         min_samples_split=min_samples_split, p=p_top, alpha=alpha, random_state=random_state)
        self.d_top = d_top
        self._cur_depth = 0

    def _grow_tree(self, X, y, depth):
        self._cur_depth = depth          # 확률은 자식으로 내려가기 전에 계산되므로 이 값이 현재 노드의 깊이다
        return super()._grow_tree(X, y, depth)

    def _get_split_probability(self, feature_results):
        return self.p if self._cur_depth < self.d_top else 0.0


def top_structure(tree, d_top):
    """깊이 < d_top 인 내부 노드의 (경로, 변수, 임계값)."""
    out = []

    def walk(node, path, depth):
        if node["is_leaf"] or depth >= d_top:
            return
        out.append((path, int(node["feature"]), float(node["threshold"])))
        walk(node["left"], path + "L", depth + 1)
        walk(node["right"], path + "R", depth + 1)

    walk(tree, "", 0)
    return tuple(out)


class FixedTopCART(CART):
    """정해진 위쪽 분할을 쓰고, 그 아래(또는 고정 분할이 최소 잎 조건을 어기는 곳)는 CART로 키운다."""

    def __init__(self, max_depth=5, min_samples_leaf=2, min_samples_split=2, fixed_top=(), random_state=None):
        super().__init__(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                         min_samples_split=min_samples_split, random_state=random_state)
        self.fixed_top = fixed_top

    def fit(self, X, y):
        self._fixed = {path: (f, t) for path, f, t in self.fixed_top}
        self._root_done = False
        self.fixed_used_ = 0
        return super().fit(X, y)

    def _grow_tree(self, X, y, depth, path=None):
        if path is None:
            # 루트 호출(fit)만 고정 분할 경로를 시작한다. 탐욕적 부분 트리 안의 재귀 호출은 path 없이 들어오므로 CART 그대로.
            if depth == 0 and not self._root_done:
                self._root_done = True
                path = ""
            else:
                return super()._grow_tree(X, y, depth)
        fixed = self._fixed.get(path)
        if fixed is not None and depth < self.max_depth and len(y) >= self.min_samples_split \
                and len(np.unique(y)) > 1:
            f, t = fixed
            left = X[:, f] < t
            if left.sum() >= self.min_samples_leaf and (~left).sum() >= self.min_samples_leaf:
                node_id = self.n_nodes_
                self.n_nodes_ += 1
                self.depth_ = max(self.depth_, depth)
                self.fixed_used_ += 1
                self._node_logs.append({"node_id": node_id, "depth": depth, "n_samples": len(y),
                                        "split_type": "explored", "selected_feature": f, "selected_threshold": t})
                return {"is_leaf": False, "feature": f, "threshold": t,
                        "left": self._grow_tree(X[left], y[left], depth + 1, path + "L"),
                        "right": self._grow_tree(X[~left], y[~left], depth + 1, path + "R")}
        # 고정 분할이 없거나 쓸 수 없는 노드: 여기부터는 CART
        return super()._grow_tree(X, y, depth)


class VTE:

    def __init__(self, max_depth=5, min_samples_leaf=2, min_samples_split=2, d_top=1, k=5, p_top=0.5,
                 alpha=0.8, delta=0.0, val_size=0.2, random_state=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.d_top = d_top
        self.k = k
        self.p_top = p_top
        self.alpha = alpha
        self.delta = delta
        self.val_size = val_size
        self.random_state = random_state

    def _tree_kw(self):
        return dict(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                    min_samples_split=self.min_samples_split)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        self.evals_ = 0
        self.chosen_, self.val_gain_, self.n_candidates_ = "cart", 0.0, 0

        split_seed = int(rng.integers(2**31 - 1))
        counts = np.bincount(y)
        stratify = y if counts[counts > 0].min() >= 2 else None
        try:
            fit_idx, val_idx = train_test_split(np.arange(len(y)), test_size=self.val_size,
                                                random_state=split_seed, stratify=stratify)
        except ValueError:
            fit_idx = None
        if fit_idx is not None and len(np.unique(y[fit_idx])) > 1:
            Xf, yf, Xv, yv = X[fit_idx], y[fit_idx], X[val_idx], y[val_idx]
            labels = np.unique(y)

            def score(m):
                return f1_score(yv, m.predict(Xv), labels=labels, average="macro", zero_division=0)

            cart0 = CART(**self._tree_kw()).fit(Xf, yf)
            self.evals_ += cart0.split_eval_count_
            base = score(cart0)
            seen = {top_structure(cart0.tree_, self.d_top)}
            best, best_score = None, -np.inf
            for _ in range(self.k):
                m = TopSelectiveSPT(**self._tree_kw(), p_top=self.p_top, alpha=self.alpha, d_top=self.d_top,
                                    random_state=int(rng.integers(2**31 - 1))).fit(Xf, yf)
                self.evals_ += m.split_eval_count_
                sig = top_structure(m.tree_, self.d_top)
                if sig in seen:
                    continue
                seen.add(sig)
                self.n_candidates_ += 1
                s = score(m)
                if s > best_score:
                    best, best_score = sig, s
            if best is not None and best_score > base + self.delta:
                self.chosen_, self.val_gain_ = "explored", float(best_score - base)
                self.model_ = FixedTopCART(**self._tree_kw(), fixed_top=best).fit(X, y)
                self.evals_ += self.model_.split_eval_count_
                return self
        self.model_ = CART(**self._tree_kw()).fit(X, y)
        self.evals_ += self.model_.split_eval_count_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)

    def node_logs(self):
        return self.model_.node_logs()

    def complexity(self):
        c = dict(self.model_.complexity())
        c["final_split_eval_count"] = c.get("split_eval_count")
        c["split_eval_count"] = self.evals_          # 후보 학습까지 포함한 전체 비용
        c["vte_chosen_explored"] = int(self.chosen_ == "explored")
        c["vte_val_gain"] = self.val_gain_
        c["vte_n_candidates"] = self.n_candidates_
        return c


class TopKVTE(VTE):
    """VTE의 Top-k 변형 (Blanc et al., NeurIPS 2023의 아이디어를 위쪽에만 적용).

    깊이 < d_top 인 노드마다 이득 상위 k개 변수(변수별 최고 임계값)를 모두 후보로 두고, 그 조합(위쪽 구조)을 전부
    만든다(d_top = 1이면 k개, 2이면 최대 k^3개). 각 구조 아래는 탐욕적으로 키우고, 검증 Macro-F1로 고르는 규칙은
    VTE와 같다. 무작위성이 없어서 random_state 는 내부 분할에만 쓴다.
    """

    def _enumerate_tops(self, X, y, depth, path, helper):
        if (depth >= self.d_top or depth >= self.max_depth or len(y) < self.min_samples_split
                or len(y) < 2 * self.min_samples_leaf or len(np.unique(y)) == 1):
            return [()]
        cands = helper._get_candidates(X, y)
        if not cands:
            return [()]
        best = sorted(((float(c["gains"].max()), f, float(c["thresholds"][int(np.argmax(c["gains"]))]))
                       for f, c in cands.items()), key=lambda r: (-r[0], r[1]))[: self.k]
        out = []
        for _, f, t in best:
            left = X[:, f] < t
            for lt in self._enumerate_tops(X[left], y[left], depth + 1, path + "L", helper):
                for rt in self._enumerate_tops(X[~left], y[~left], depth + 1, path + "R", helper):
                    out.append(((path, f, t),) + lt + rt)
        return out

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        self.evals_ = 0
        self.chosen_, self.val_gain_, self.n_candidates_ = "cart", 0.0, 0

        split_seed = int(rng.integers(2**31 - 1))
        counts = np.bincount(y)
        stratify = y if counts[counts > 0].min() >= 2 else None
        try:
            fit_idx, val_idx = train_test_split(np.arange(len(y)), test_size=self.val_size,
                                                random_state=split_seed, stratify=stratify)
        except ValueError:
            fit_idx = None
        if fit_idx is not None and len(np.unique(y[fit_idx])) > 1:
            Xf, yf, Xv, yv = X[fit_idx], y[fit_idx], X[val_idx], y[val_idx]
            labels = np.unique(y)

            def score(m):
                return f1_score(yv, m.predict(Xv), labels=labels, average="macro", zero_division=0)

            cart0 = CART(**self._tree_kw()).fit(Xf, yf)
            self.evals_ += cart0.split_eval_count_
            base = score(cart0)
            helper = CART(**self._tree_kw())
            helper.n_classes_, helper.split_eval_count_ = int(y.max()) + 1, 0
            tops = self._enumerate_tops(Xf, yf, 0, "", helper)
            self.evals_ += helper.split_eval_count_
            seen = {top_structure(cart0.tree_, self.d_top)}
            best, best_score = None, -np.inf
            for top in tops:
                m = FixedTopCART(**self._tree_kw(), fixed_top=top).fit(Xf, yf)
                self.evals_ += m.split_eval_count_
                sig = top_structure(m.tree_, self.d_top)
                if sig in seen:
                    continue
                seen.add(sig)
                self.n_candidates_ += 1
                s = score(m)
                if s > best_score:
                    best, best_score = sig, s
            if best is not None and best_score > base + self.delta:
                self.chosen_, self.val_gain_ = "explored", float(best_score - base)
                self.model_ = FixedTopCART(**self._tree_kw(), fixed_top=best).fit(X, y)
                self.evals_ += self.model_.split_eval_count_
                return self
        self.model_ = CART(**self._tree_kw()).fit(X, y)
        self.evals_ += self.model_.split_eval_count_
        return self
