"""데이터셋 로더.

모든 로더는 같은 형식의 :class:`Dataset` 을 반환한다.

* ``X`` : 수치형 ``pd.DataFrame`` (결측은 NaN 그대로 유지, 대체는 학습 fold 에서만 수행)
* ``y`` : 0..K-1 로 인코딩된 ``np.ndarray[int]``
* 이진 분류는 항상 ``class_names[1]`` 이 양성(불량/고장/소수 클래스)이다.

제조 데이터는 불량·고장 클래스를, 일반 데이터는 소수 클래스를 양성으로 둔다.
예외: diabetic_retinopathy 는 질환(DR) 클래스를 양성으로 두며 53.1% 로 근소한 다수다.

계획 데이터셋(PLAN_DATASETS)은 2026-12 변경본 기준이다. 이전 계획의 ai4i·aps·spambase·banknote 로더는
보조 데이터셋으로 레지스트리에 남겨 두었다(원본이 data/raw 에 있을 때만 로드 가능).
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("ASPT_DATA_ROOT", PROJECT_ROOT / "data"))
RAW = DATA_ROOT / "raw"
PROCESSED = DATA_ROOT / "processed"
REFERENCE = PROJECT_ROOT / "data" / "reference"   # 공식 환경에서 만든 파생 데이터(저장소에 포함)


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    class_names: list[str]
    positive_class: int | None  # 이진 분류의 양성 인덱스(항상 1), 다중 분류는 None
    domain: str  # "manufacturing" | "general" | "synthetic"
    description: str = ""
    feature_groups: dict[str, list[str]] = field(default_factory=dict)  # 센서 그룹 결손 실험용
    official_split: tuple[np.ndarray, np.ndarray] | None = None  # (train_idx, test_idx)
    order: np.ndarray | None = None  # 시간 순서(ordered 분할용)
    groups: np.ndarray | None = None  # 같은 특성 벡터를 가진 행의 그룹(group_auto 분할용)

    @property
    def n_samples(self) -> int:
        return len(self.y)

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def task(self) -> str:
        return "binary" if self.n_classes == 2 else "multiclass"

    @property
    def missing_rate(self) -> float:
        return float(self.X.isna().to_numpy().mean())

    def class_counts(self) -> dict[str, int]:
        counts = np.bincount(self.y, minlength=self.n_classes)
        return {c: int(n) for c, n in zip(self.class_names, counts)}

    def data_hash(self) -> str:
        h = pd.util.hash_pandas_object(self.X, index=False).to_numpy()
        h = np.concatenate([h, self.y.astype(np.uint64)])
        import hashlib

        return hashlib.sha256(h.tobytes()).hexdigest()[:16]

    def summary(self) -> str:
        return (
            f"{self.name:22s} {self.domain:13s} n={self.n_samples:6d} p={self.n_features:4d} "
            f"K={self.n_classes} missing={self.missing_rate:6.2%} {self.class_counts()}"
        )


def _binary(labels: pd.Series | np.ndarray, positive, negative_name: str, positive_name: str):
    labels = np.asarray(labels)
    y = (labels == positive).astype(np.int64)
    return y, [negative_name, positive_name], 1


def _clean_names(cols) -> list[str]:
    out = []
    for c in cols:
        c = str(c).strip().replace(" [", "_").replace("]", "").replace(" ", "_")
        out.append(c)
    return out


# --------------------------------------------------------------------------- 제조·산업
def _load_secom() -> Dataset:
    d = RAW / "secom"
    X = pd.read_csv(d / "secom.data", sep=r"\s+", header=None, na_values="NaN", dtype=np.float64)
    X.columns = [f"s{i:03d}" for i in range(X.shape[1])]
    lab = pd.read_csv(d / "secom_labels.data", sep=" ", header=None, names=["label", "ts"], quotechar='"')
    y, names, pos = _binary(lab["label"], 1, "pass", "fail")
    ts = pd.to_datetime(lab["ts"], format="%d/%m/%Y %H:%M:%S")
    return Dataset(
        "secom", X, y, names, pos, "manufacturing",
        "반도체 공정 센서 590개, 불량(fail) 탐지. 원본 결측 다수.",
        order=np.argsort(ts.to_numpy(), kind="stable"),
    )


def _load_ai4i() -> Dataset:
    df = pd.read_csv(RAW / "ai4i2020" / "ai4i2020.csv", encoding="utf-8-sig")
    y, names, pos = _binary(df["Machine failure"], 1, "normal", "failure")
    # TWF~RNF 는 Machine failure 의 세부 고장 유형이므로 특성에서 제외(레이블 누설 방지)
    X = df.drop(columns=["UDI", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"])
    X["Type"] = X["Type"].map({"L": 0, "M": 1, "H": 2})
    X.columns = _clean_names(X.columns)
    return Dataset(
        "ai4i", X.astype(np.float64), y, names, pos, "manufacturing",
        "합성 설비 고장 데이터. Type 은 L<M<H 순서형으로 인코딩.",
        order=np.arange(len(y)),
    )


def _load_steel() -> Dataset:
    d = RAW / "steel_plates_faults"
    var = [v.strip() for v in (d / "Faults27x7_var").read_text().splitlines() if v.strip()]
    df = pd.read_csv(d / "Faults.NNA", sep=r"\s+", header=None)
    df.columns = var
    feats, classes = var[:27], var[27:]
    onehot = df[classes].to_numpy()
    if not (onehot.sum(axis=1) == 1).all():
        raise ValueError("Steel Plates Faults: 결함 one-hot 열이 행마다 정확히 1이 아님")
    return Dataset(
        "steel", df[feats].astype(np.float64), onehot.argmax(1).astype(np.int64), classes, None,
        "manufacturing", "철강판 결함 7종 다중 분류(정상 클래스 없음).",
    )


def _read_aps(path: Path) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.startswith("class,"):
                break
        else:
            raise ValueError(f"{path}: 'class,' 헤더를 찾지 못함")
    return pd.read_csv(path, skiprows=i, na_values="na")


def _load_aps() -> Dataset:
    d = RAW / "aps_failure"
    tr = _read_aps(d / "aps_failure_training_set.csv")
    te = _read_aps(d / "aps_failure_test_set.csv")
    df = pd.concat([tr, te], ignore_index=True)
    y, names, pos = _binary(df["class"], "pos", "neg", "pos")
    X = df.drop(columns="class").astype(np.float64)
    # 변수명 접두어(aa, ag, ...)가 같은 센서다. ag_000~ag_009 처럼 히스토그램 bin 이 한 센서에 묶인다.
    groups: dict[str, list[str]] = {}
    for c in X.columns:
        groups.setdefault(c.split("_")[0], []).append(c)
    return Dataset(
        "aps", X, y, names, pos, "manufacturing",
        "Scania APS 부품 고장 분류. 공식 train 60,000 / test 16,000 분할 제공.",
        feature_groups=groups,
        official_split=(np.arange(len(tr)), np.arange(len(tr), len(df))),
    )


HYDRAULIC_SENSORS = [
    "PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2",
    "TS1", "TS2", "TS3", "TS4", "VS1", "CE", "CP", "SE",
]
HYDRAULIC_STATS = ["mean", "std", "min", "max", "median", "q25", "q75", "slope"]
_HYD_FEATURE_VERSION = "v1"


def build_hydraulic_features(force: bool = False) -> pd.DataFrame:
    """사이클(60초)마다 센서 17종의 통계 특성 8개를 추출한다(17×8=136개). 결과는 캐시한다.

    평균·표준편차·기울기는 합산 순서가 CPU·numpy 버전에 따라 달라 마지막 자리가 환경마다 다르다.
    그래서 공식 실행 환경(학과 서버)에서 만든 파일을 data/reference/ 에 두고, 있으면 그것을 쓴다.
    이렇게 하면 서버·Mac·Colab 이 비트 단위로 같은 특성을 쓴다(configs/reference_env.json 의 해시로 확인).
    """
    reference = REFERENCE / f"hydraulic_features_{_HYD_FEATURE_VERSION}.parquet"
    if reference.exists() and not force:
        return pd.read_parquet(reference)
    cache = PROCESSED / f"hydraulic_features_{_HYD_FEATURE_VERSION}.parquet"
    if cache.exists() and not force:
        return pd.read_parquet(cache)
    feats: dict[str, np.ndarray] = {}
    for s in HYDRAULIC_SENSORS:
        a = pd.read_csv(RAW / "hydraulic_systems" / f"{s}.txt", sep="\t", header=None, dtype=np.float64).to_numpy()
        t = np.linspace(0.0, 1.0, a.shape[1])
        tc = t - t.mean()
        feats[f"{s}_mean"] = a.mean(1)
        feats[f"{s}_std"] = a.std(1)
        feats[f"{s}_min"] = a.min(1)
        feats[f"{s}_max"] = a.max(1)
        feats[f"{s}_median"] = np.median(a, 1)
        feats[f"{s}_q25"] = np.quantile(a, 0.25, axis=1)
        feats[f"{s}_q75"] = np.quantile(a, 0.75, axis=1)
        feats[f"{s}_slope"] = (a - a.mean(1, keepdims=True)) @ tc / (tc @ tc)
    df = pd.DataFrame(feats)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df


def _hydraulic_profile() -> pd.DataFrame:
    return pd.read_csv(
        RAW / "hydraulic_systems" / "profile.txt", sep="\t", header=None,
        names=["cooler", "valve", "pump", "accumulator", "stable"],
    )


def _hydraulic(target: str) -> Callable[[], Dataset]:
    def load() -> Dataset:
        X = build_hydraulic_features()
        prof = _hydraulic_profile()
        groups = {s: [f"{s}_{st}" for st in HYDRAULIC_STATS] for s in HYDRAULIC_SENSORS}
        common = dict(feature_groups=groups, order=np.arange(len(prof)))
        if target == "valve_fault":
            y, names, pos = _binary(prof["valve"] < 100, True, "valve_ok", "valve_fault")
            return Dataset("hydraulic", X, y, names, pos, "manufacturing",
                           "유압 밸브 이상(valve<100%) 이진 분류. 사이클별 136개 통계 특성.", **common)
        col = prof[target]
        levels = sorted(col.unique())
        y = np.searchsorted(levels, col.to_numpy()).astype(np.int64)
        return Dataset(f"hydraulic_{target}", X, y, [f"{target}={v}" for v in levels], None,
                       "manufacturing", f"유압 {target} 상태 다중 분류.", **common)

    return load


def _read_arff(path: Path) -> pd.DataFrame:
    """단순 ARFF(희소 형식 아님) 읽기. 속성 이름과 @data 이후 행만 사용한다."""
    names, rows, in_data = [], [], False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        t = line.strip()
        if not t or t.startswith("%"):
            continue
        if in_data:
            rows.append([v.strip() for v in t.split(",")])
        elif t.lower().startswith("@attribute"):
            names.append(t.split()[1].strip("'\""))
        elif t.lower().startswith("@data"):
            in_data = True
    df = pd.DataFrame(rows, columns=names)
    if df.empty:
        raise ValueError(f"{path}: @data 행이 없음")
    return df


def _wine(target: str) -> Callable[[], Dataset]:
    """Wine Quality(red 1,599 + white 4,898). 품질 점수(0~10, 실제 3~9)를 이진 목표로 바꾼다.

    target="low"  : quality <= 5 를 저품질(양성)으로 본다(기본). 연구 목적상 정의한 기준이며 공식 불량 기준이 아니다.
    target="high" : quality >= 7 을 양성으로 본다(문헌에서 흔한 '고품질' 이진화).

    완전 중복 행(입력 11개 + is_red + quality 가 모두 같은 행) 1,177개는 이진화·분할 전에 제거한다
    (6,497 → 5,320). 같은 표본이 학습·시험 fold 에 동시에 들어가 일반화 성능이 과대평가되는 것을 막기 위한
    연구상 선택이다(팀 결정 ④, docs/DECISIONS.md). 원본 CSV 는 그대로 둔다.
    """

    def load() -> Dataset:
        d = RAW / "wine_quality"
        red = pd.read_csv(d / "winequality-red.csv", sep=";")
        white = pd.read_csv(d / "winequality-white.csv", sep=";")
        red["is_red"], white["is_red"] = 1.0, 0.0
        df = pd.concat([red, white], ignore_index=True)
        df = df.drop_duplicates(keep="first").reset_index(drop=True)
        q = df.pop("quality")
        X = df.astype(np.float64)
        X.columns = _clean_names(X.columns)
        if target == "low":
            y, names, pos = _binary(q <= 5, True, "ok(>=6)", "low(<=5)")
            name, desc = "wine_quality", "와인 저품질(quality<=5) 이진 분류. red/white 통합, is_red 변수 추가, 완전 중복 제거(5,320행)."
        else:
            y, names, pos = _binary(q >= 7, True, "normal(<=6)", "high(>=7)")
            name, desc = "wine_quality_high", "와인 고품질(quality>=7) 이진 분류. red/white 통합, 완전 중복 제거."
        return Dataset(name, X, y, names, pos, "manufacturing", desc)

    return load


def _load_seismic_bumps() -> Dataset:
    df = _read_arff(RAW / "seismic_bumps" / "seismic-bumps.arff")
    y, names, pos = _binary(df.pop("class").astype(int), 1, "non-hazardous", "hazardous")
    # 등급 a<b<c<d 는 순서형, 교대(shift) W(채굴)=1 / N(준비)=0
    for c in ("seismic", "seismoacoustic", "ghazard"):
        df[c] = df[c].map({"a": 0, "b": 1, "c": 2, "d": 3})
    df["shift"] = df["shift"].map({"N": 0, "W": 1})
    X = df.astype(np.float64)
    if X.isna().any().any():
        raise ValueError("Seismic Bumps: 범주형 인코딩 실패(예상 밖 값)")
    groups = {
        "geophone": ["genergy", "gpuls", "gdenergy", "gdpuls", "ghazard"],  # 최다 활동 지오폰(GMax)
        "assessment": ["seismic", "seismoacoustic"],  # 지진·지진음향 방식 위험 평가
        "bumps": [c for c in X.columns if c.startswith("nbumps")] + ["energy", "maxenergy"],  # 직전 교대 진동 기록
    }
    return Dataset(
        "seismic_bumps", X, y, names, pos, "manufacturing",
        "폴란드 탄광 장벽 다음 교대의 고에너지 진동 위험 예측. 행은 교대(8시간) 시간 순서.",
        feature_groups=groups, order=np.arange(len(y)),
    )


# --------------------------------------------------------------------------- 일반 분류
def _load_breast_cancer() -> Dataset:
    df = pd.read_csv(RAW / "breast_cancer_wdbc" / "wdbc.data", header=None)
    base = ["radius", "texture", "perimeter", "area", "smoothness", "compactness",
            "concavity", "concave_points", "symmetry", "fractal_dimension"]
    cols = [f"{b}_{k}" for k in ("mean", "se", "worst") for b in base]
    X = df.iloc[:, 2:].astype(np.float64)
    X.columns = cols
    y, names, pos = _binary(df[1], "M", "benign", "malignant")
    return Dataset("breast_cancer", X, y, names, pos, "general", "WDBC 진단(악성 M 양성).")


def _simple(name: str, file: str, positive, neg_name: str, pos_name: str, desc: str,
            columns: list[str] | None = None) -> Callable[[], Dataset]:
    def load() -> Dataset:
        df = pd.read_csv(RAW / name_dir[name] / file, header=None)
        X = df.iloc[:, :-1].astype(np.float64)
        X.columns = columns or [f"x{i:02d}" for i in range(X.shape[1])]
        y, names, pos = _binary(df.iloc[:, -1], positive, neg_name, pos_name)
        return Dataset(name, X, y, names, pos, "general", desc)

    return load


def _load_qsar_biodeg() -> Dataset:
    df = pd.read_csv(RAW / "qsar_biodeg" / "biodeg.csv", sep=";", header=None)
    X = df.iloc[:, :-1].astype(np.float64)
    X.columns = [f"d{i:02d}" for i in range(1, X.shape[1] + 1)]  # 분자 기술자 41종(원 논문 번호 순서)
    y, names, pos = _binary(df.iloc[:, -1].str.strip(), "RB", "NRB", "RB")
    return Dataset("qsar_biodeg", X, y, names, pos, "general", "화학물질 생분해성(RB 양성, 소수). 분자 기술자 41개.")


def _load_diabetic_retinopathy() -> Dataset:
    df = _read_arff(RAW / "diabetic_retinopathy" / "messidor_features.arff")
    y, names, pos = _binary(df.pop("Class").astype(int), 1, "no_DR", "DR")
    cols = (["quality", "pre_screening"] + [f"ma_{a}" for a in ("05", "06", "07", "08", "09", "10")]
            + [f"exudate_{i}" for i in range(1, 9)] + ["macula_od_dist", "od_diameter", "am_fm"])
    X = df.astype(np.float64)
    X.columns = cols
    return Dataset("diabetic_retinopathy", X, y, names, pos, "general",
                   "Messidor 안저 영상 특성으로 당뇨망막병증 여부 분류(DR 양성, 53.1%).")


name_dir = {"ionosphere": "ionosphere", "sonar": "sonar", "spambase": "spambase", "banknote": "banknote"}


# --------------------------------------------------------------------------- 합성 데이터 (Experiment 4)
def make_synthetic(kind: str, n: int = 2000, noise: float = 0.0, n_noise_features: int = 0,
                   pos_ratio: float = 0.5, seed: int = 0) -> Dataset:
    """기본 합성 데이터 생성기. 팀원 1이 설계를 확정하면 교체하거나 확장한다.

    kind: linear | xor | mixed | imbalanced_xor | noisy
    noise: 레이블 뒤집힘 비율, n_noise_features: 무관 변수 개수
    """
    rng = np.random.default_rng(seed)
    if kind == "imbalanced_xor" and pos_ratio == 0.5:
        pos_ratio = 0.1
    if kind == "noisy":
        noise = noise or 0.1
        n_noise_features = n_noise_features or 10
    X = rng.uniform(-1, 1, size=(n * 4 if kind == "imbalanced_xor" else n, 3))
    if kind == "linear":
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(np.int64)
    elif kind in ("xor", "imbalanced_xor", "noisy"):
        y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(np.int64)
    elif kind == "mixed":
        # x2<0 영역은 단순 선형 경계, x2>=0 영역은 x0·x1 XOR
        y = np.where(X[:, 2] < 0, X[:, 0] > 0.3, (X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(np.int64)
    else:
        raise ValueError(f"unknown synthetic kind: {kind}")
    if kind == "imbalanced_xor":
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        n_pos = int(round(n * pos_ratio))
        keep = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n - n_pos, replace=False)])
        keep.sort()
        X, y = X[keep], y[keep]
    if noise > 0:
        flip = rng.random(len(y)) < noise
        y = np.where(flip, 1 - y, y)
    if n_noise_features:
        X = np.hstack([X, rng.uniform(-1, 1, size=(len(y), n_noise_features))])
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
    return Dataset(f"synth_{kind}", df, y, ["neg", "pos"], 1, "synthetic",
                   f"합성 {kind} (n={n}, noise={noise}, noise_features={n_noise_features}, seed={seed})")


# --------------------------------------------------------------------------- 레지스트리
_REGISTRY: dict[str, Callable[[], Dataset]] = {
    # 제조·산업 5종
    "secom": _load_secom,
    "wine_quality": _wine("low"),
    "steel": _load_steel,
    "seismic_bumps": _load_seismic_bumps,
    "hydraulic": _hydraulic("valve_fault"),
    "wine_quality_high": _wine("high"),
    "hydraulic_cooler": _hydraulic("cooler"),
    "hydraulic_valve": _hydraulic("valve"),
    "hydraulic_pump": _hydraulic("pump"),
    "hydraulic_accumulator": _hydraulic("accumulator"),
    # 일반 분류 5종
    "breast_cancer": _load_breast_cancer,
    "ionosphere": _simple("ionosphere", "ionosphere.data", "b", "good", "bad", "레이더 반사 신호(bad 양성)."),
    "sonar": _simple("sonar", "sonar.all-data", "R", "mine", "rock", "소나 신호(rock 양성, 소수)."),
    "qsar_biodeg": _load_qsar_biodeg,
    "diabetic_retinopathy": _load_diabetic_retinopathy,
    # 이전 계획 데이터셋(보조)
    "ai4i": _load_ai4i,
    "aps": _load_aps,
    "spambase": _simple("spambase", "spambase.data", 1, "ham", "spam", "스팸 메일(spam 양성)."),
    "banknote": _simple("banknote", "data_banknote_authentication.txt", 1, "class0", "class1",
                        "지폐 진위(class 1 양성, 소수).", ["variance", "skewness", "curtosis", "entropy"]),
}
for _k in ("linear", "xor", "mixed", "imbalanced_xor", "noisy"):
    _REGISTRY[f"synth_{_k}"] = functools.partial(make_synthetic, _k)

# ---------------------------------------------------------------------------
# 독립 평가용 OpenML-CC18 26종 (팀원 Selective v2.5 STEP 6-1~6-2B와 같은 목록·같은 처리)
#  - 성능을 보지 않고 고른 데이터셋. 수치형 특성만, 결측은 그대로 둠(전처리는 학습 fold에서).
#  - 클래스는 원래 레이블을 문자열 정렬한 순서로 0..K-1 (팀원 노트북과 같음).
#  - groups: 특성 벡터가 완전히 같은 행끼리 묶은 그룹(+0/−0, NaN 표현 정규화). 분할 'group_auto'에서 씀.
#  - 이진 분류의 positive_class 는 소수 클래스 인덱스(FNR 등 보조 지표용. Macro-F1에는 영향 없음).
# ---------------------------------------------------------------------------
OPENML_IDS = [11, 14, 28, 32, 37, 44, 54, 182, 458, 1049, 1050, 1053, 1063,
              1067, 1068, 1462, 1464, 1475, 1487, 1489, 1497, 4538, 40499, 40983, 40984, 40994]
OPENML_DATASETS = [f"oml_{i}" for i in OPENML_IDS]


def exact_predictor_groups(X: np.ndarray) -> np.ndarray:
    """특성 벡터가 바이트 단위로 같은 행을 한 그룹으로 묶는다(팀원 노트북 STEP 6-2B와 같은 규칙)."""
    X = np.array(X, dtype=np.float64, order="C", copy=True)
    X[X == 0] = 0.0
    X[np.isnan(X)] = np.nan
    row = X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).reshape(-1)
    _, groups = np.unique(row, return_inverse=True)
    return groups.astype(np.int64)


def _openml(did: int) -> Callable[[], Dataset]:
    def load() -> Dataset:
        from sklearn.datasets import fetch_openml
        # parser="liac-arff": openml 패키지(팀원 노트북)와 숫자 읽기가 같음(pandas parser는 일부 값이 미세하게 다름)
        b = fetch_openml(data_id=did, as_frame=True, parser="liac-arff", data_home=str(RAW / "openml"))
        ignore = [c for c in (b.details.get("ignore_attribute") or []) if c in b.data.columns]
        X = b.data.drop(columns=ignore)  # OpenML 이 무시하라고 지정한 열 제외(팀원: include_ignore_attribute=False)
        if not all(pd.api.types.is_numeric_dtype(X[c]) for c in X.columns):
            raise ValueError(f"oml_{did}: 수치형이 아닌 특성이 있음")
        y_raw = pd.Series(b.target).reset_index(drop=True).astype(object)
        classes = sorted(y_raw.unique().tolist(), key=lambda v: str(v))
        y = y_raw.map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=np.int64)
        Xf = X.to_numpy(dtype=np.float64, na_value=np.nan)
        counts = np.bincount(y)
        pos = int(np.argmin(counts)) if len(classes) == 2 else None
        return Dataset(
            name=f"oml_{did}", X=pd.DataFrame(Xf, columns=_clean_names(X.columns)), y=y,
            class_names=[str(c) for c in classes], positive_class=pos, domain="general",
            description=f"OpenML {did} ({b.details.get('name')}, v{b.details.get('version')})",
            groups=exact_predictor_groups(Xf))
    return load


for _i in OPENML_IDS:
    _REGISTRY[f"oml_{_i}"] = _openml(_i)

PLAN_DATASETS = ["secom", "wine_quality", "steel", "seismic_bumps", "hydraulic",
                 "breast_cancer", "ionosphere", "sonar", "qsar_biodeg", "diabetic_retinopathy"]


def register_dataset(name: str, loader: Callable[[], Dataset]) -> None:
    """외부(팀원) 데이터셋 등록용."""
    _REGISTRY[name] = loader
    load_dataset.cache_clear()


def list_datasets() -> list[str]:
    return list(_REGISTRY)


@functools.lru_cache(maxsize=None)
def load_dataset(name: str) -> Dataset:
    if name not in _REGISTRY:
        raise KeyError(f"unknown dataset '{name}'. available: {', '.join(_REGISTRY)}")
    ds = _REGISTRY[name]()
    if len(ds.X) != len(ds.y):
        raise ValueError(f"{name}: X/y 길이 불일치")
    return ds
