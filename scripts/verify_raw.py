import sys, pandas as pd, numpy as np
R = sys.argv[1]
def rep(name, X, y, expected):
    y = pd.Series(y)
    miss = int(pd.DataFrame(X).isna().sum().sum())
    dist = y.value_counts().to_dict()
    print(f"{name:22s} n={len(y):6d} (계획서 {expected:6d}) feat={X.shape[1]:4d} missing={miss:7d} classes={dist}")

d = pd.read_csv(f"{R}/secom/secom.data", sep=r"\s+", header=None, na_values="NaN")
l = pd.read_csv(f"{R}/secom/secom_labels.data", sep=r"\s+", header=None)
rep("SECOM", d, l[0], 1567)
def arff(path):
    lines = [l.strip() for l in open(path, encoding="utf-8", errors="replace")]
    names = [l.split()[1] for l in lines if l.lower().startswith("@attribute")]
    i = next(k for k, l in enumerate(lines) if l.lower().startswith("@data"))
    rows = [l.split(",") for l in lines[i + 1:] if l and not l.startswith("%")]
    return pd.DataFrame(rows, columns=names)

w = pd.concat([pd.read_csv(f"{R}/wine_quality/winequality-{c}.csv", sep=";") for c in ("red", "white")])
rep("Wine Quality (red+white)", w.drop(columns="quality"), w["quality"], 6497)
d = pd.read_csv(f"{R}/steel_plates_faults/Faults.NNA", sep=r"\s+", header=None)
X, Y = d.iloc[:, :27], d.iloc[:, 27:]
assert (Y.sum(axis=1) == 1).all()
rep("Steel Plates Faults", X, Y.values.argmax(1), 1941)
d = arff(f"{R}/seismic_bumps/seismic-bumps.arff")
rep("Seismic Bumps", d.drop(columns="class"), d["class"], 2584)
p = pd.read_csv(f"{R}/hydraulic_systems/profile.txt", sep="\t", header=None,
                names=["cooler","valve","pump_leak","accumulator","stable"])
ps1 = np.loadtxt(f"{R}/hydraulic_systems/TS1.txt")
rep("Hydraulic (profile)", ps1, p["stable"], 2205)
for c in ["cooler","valve","pump_leak","accumulator"]: print(f"   └ {c}: {p[c].value_counts().sort_index().to_dict()}")
d = pd.read_csv(f"{R}/breast_cancer_wdbc/wdbc.data", header=None)
rep("Breast Cancer WDBC", d.iloc[:, 2:], d[1], 569)
d = pd.read_csv(f"{R}/ionosphere/ionosphere.data", header=None)
rep("Ionosphere", d.iloc[:, :-1], d.iloc[:, -1], 351)
d = pd.read_csv(f"{R}/sonar/sonar.all-data", header=None)
rep("Sonar", d.iloc[:, :-1], d.iloc[:, -1], 208)
d = pd.read_csv(f"{R}/qsar_biodeg/biodeg.csv", sep=";", header=None)
rep("QSAR Biodegradation", d.iloc[:, :-1], d.iloc[:, -1], 1055)
d = arff(f"{R}/diabetic_retinopathy/messidor_features.arff")
rep("Diabetic Retinopathy", d.drop(columns="Class"), d["Class"], 1151)
