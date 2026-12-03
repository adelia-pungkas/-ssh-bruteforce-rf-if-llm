"""
Semua kondisi memakai HYPERPARAMETER RF YANG SAMA (hasil grid search S3 terbaru),
kondisi ablation yang sama, dan seed yang sama, supaya beda hasil murni berasal
dari SUMBER data tambahan. S1 juga dijalankan ulang dengan parameter ini.
Jumlah data tambahan SMOTE/ADASYN = 23.759 baris (sama dengan data sintetis LLM).
"""
import os, time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             matthews_corrcoef)
from imblearn.over_sampling import SMOTE, ADASYN

HERE = os.path.dirname(os.path.abspath(__file__))
ENC = os.path.join(HERE, "output", "encoded")
RES = os.path.join(HERE, "output", "results")
os.makedirs(RES, exist_ok=True)

LABEL = "label"
SEEDS = [42, 123, 456, 789, 2024]
N_SYN = 23759
RF_PARAMS = dict(n_estimators=100, max_depth=None, min_samples_split=2,
                 class_weight="balanced", n_jobs=-1)

SRC, DST, STR = "TCP Source Port", "TCP Destination Port", "TCP Stream"
CONDITIONS = {
    "full": [],
    "no_dst": [DST],
    "no_dst_stream": [DST, STR],
    "no_src_dst_stream": [SRC, DST, STR],
}


def oversample(X, y, method, seed, n_min):
    strat = {1: n_min + N_SYN}
    if method == "SMOTE":
        s = SMOTE(sampling_strategy=strat, k_neighbors=5, random_state=seed)
    else:
        s = ADASYN(sampling_strategy=strat, n_neighbors=5, random_state=seed)
    Xr, yr = s.fit_resample(X, y)
    print(f"  [{method} seed={seed}] ditambah {len(Xr) - len(X):,} baris")
    return pd.DataFrame(Xr, columns=X.columns), pd.Series(yr, name=LABEL)


def main():
    train = pd.read_csv(f"{ENC}/train_encoded.csv")
    test = pd.read_csv(f"{ENC}/test_encoded.csv")
    feats = [c for c in train.columns if c != LABEL]
    Xtr, ytr = train[feats], train[LABEL]
    Xte, yte = test[feats], test[LABEL]
    n_min = int((ytr == 1).sum())
    print(f"[LOAD] train {len(train):,} | test {len(test):,} | SSH di train {n_min:,}")
    print(f"[PARAM] {RF_PARAMS}")

    rows = []
    for seed in SEEDS:
        data = {"S1": (Xtr, ytr)}
        for m in ["SMOTE", "ADASYN"]:
            data[m] = oversample(Xtr, ytr, m, seed, n_min)
        for name, (X, y) in data.items():
            for cond, drop in CONDITIONS.items():
                cols = [c for c in feats if c not in drop]
                rf = RandomForestClassifier(random_state=seed, **RF_PARAMS)
                rf.fit(X[cols], y)
                p = rf.predict(Xte[cols])
                r = dict(method=name, ablation=cond, seed=seed,
                         f1=f1_score(yte, p), precision=precision_score(yte, p, zero_division=0),
                         recall=recall_score(yte, p), mcc=matthews_corrcoef(yte, p))
                rows.append(r)
                print(f"  [{name}/{cond}] seed={seed}: F1={r['f1']:.4f} "
                      f"P={r['precision']:.4f} R={r['recall']:.4f}")
        pd.DataFrame(rows).to_csv(f"{RES}/baseline_fair_raw.csv", index=False)

    raw = pd.DataFrame(rows)
    g = raw.groupby(["method", "ablation"])[["f1", "precision", "recall", "mcc"]].agg(["mean", "std"]).round(4)
    g.to_csv(f"{RES}/baseline_fair_summary.csv")
    print("\n" + "=" * 70 + "\nRINGKASAN BASELINE ADIL (mean, std)\n" + "=" * 70)
    print(g.to_string())


if __name__ == "__main__":
    main()