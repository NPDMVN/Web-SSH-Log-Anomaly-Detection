from pathlib import Path
from importlib import import_module
import sys
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))
model = import_module("03_train_and_evaluate")
check = import_module("05_kiem_chung")
data = root / "data" / "processed"
web = pd.read_csv(data / "web_windows.csv")
ssh = pd.read_csv(data / "ssh_windows.csv")

key = ["src_ip", "window_start"]
assert not web.duplicated(["scenario", "host"] + key).any()
assert not ssh.duplicated(key).any()
assert len(web) == 50590 and len(ssh) == 21338
assert web.loc[web.split == "train", "label"].sum() == 0
print(pd.crosstab(web.split, web.label))

normal = ssh.loc[ssh.label == 0].sort_values("window_start")
start = normal.iloc[int(0.8 * len(normal))].window_start
test_pos = (ssh.label == 1) & (ssh.window_start >= start)
assert len(normal) == 201 and test_pos.sum() == 736

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def matrix(frame):
    return model.preprocess_matrix(
        frame, model.WEB_FEATURES, model.WEB_LOG_COLS
    )

train = web.loc[web.split == "train"]
val = web.loc[web.split == "val"]
test = web.loc[web.split == "test"]
scaler = StandardScaler().fit(matrix(train))
x_train = scaler.transform(matrix(train))
pca = PCA(n_components=0.80, svd_solver="full").fit(x_train)

def score(frame):
    x = scaler.transform(matrix(frame))
    reconstructed = pca.inverse_transform(pca.transform(x))
    return np.mean((x - reconstructed) ** 2, axis=1)

cut = model.select_threshold_on_val(
    val.label.to_numpy(), score(val), max_fpr=0.015
)
s = score(test)
result = model.compute_metrics(test.label.to_numpy(), s, cut)
assert pca.n_components_ == 7
assert round(cut, 6) == 2.635923
assert [result[k] for k in ("TP", "FP", "FN")] == [163, 3, 9]
print(result)

for threshold in (1.0, 1.5, 2.0, cut, 4.0, 8.0):
    print(model.compute_metrics(test.label.to_numpy(), s, threshold))

for domain in ("web", "ssh"):
    print(domain, check.check_predictions(domain))

comparison = check.compare_web(web)
for name, values in comparison.items():
    print(name, values["Threshold"], values["F1_Score"],
          values["TP"], values["FP"], values["FN"])

for config in ("mixed16", "fox16", "fox18"):
    m = comparison[config]
    assert (m["TP"], m["FP"], m["FN"]) == (163, 3, 9)

base = comparison["count"]
assert base["Threshold"] == 517
assert (base["TP"], base["FP"], base["FN"]) == (161, 0, 11)
rule = test.req_count.to_numpy() >= base["Threshold"]
alert = s >= cut
different = alert != rule
assert different.sum() == 5
print(test.loc[different, "attack_type"].value_counts())

for name, group in test.groupby("attack_type"):
    if name == "normal":
        continue
    g = group.sort_values("window_start")
    p = pd.Series(s, index=test.index).loc[g.index].to_numpy() >= cut
    r = g.req_count.to_numpy() >= base["Threshold"]
    first = lambda x: (np.flatnonzero(x) + 1).tolist()[:1]
    print(name, len(g), first(p), first(r), first(p & ~r),
          g.loc[p & ~r, "req_count"].tolist())

clean = check.normal_only_web(web)
assert (clean["TP"], clean["FP"], clean["FN"]) == (164, 155, 8)
