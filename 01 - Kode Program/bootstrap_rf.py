"""
(#25) Paired bootstrap pada data uji untuk selisih F1 (S3 dan S3_portfix terhadap S1).
Menangkap ketidakpastian pengambilan sampel data uji (bukan hanya variasi seed model)
"""
import os, glob
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output"); RES = os.path.join(OUT, "results"); os.makedirs(RES, exist_ok=True)
LABEL = "label"; SEED = 42; B = 1000; DEPTHS = [None, 20, 10]
BASE = dict(n_estimators=100, min_samples_split=2, class_weight="balanced", n_jobs=-1)
SRC, DST, STR = "TCP Source Port", "TCP Destination Port", "TCP Stream"
CONDS = {"full": [], "no_dst": [DST], "no_dst_stream": [DST, STR], "no_src_dst_stream": [SRC, DST, STR]}
FILES = {"S1": "train_encoded.csv", "S3": "train_S3.csv", "S3_portfix": "train_S3_portfix.csv"}


def find(name):
    h = glob.glob(os.path.join(OUT, "**", name), recursive=True)
    if not h: raise FileNotFoundError(name)
    return h[0]


def f1_from(w, y, p):
    tp = (w * (y & p)).sum(); fp = (w * ((1 - y) & p)).sum(); fn = (w * (y & (1 - p))).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1e-12)


def main():
    data = {k: pd.read_csv(find(v)) for k, v in FILES.items()}
    test = pd.read_csv(find("test_encoded.csv"))
    feats = [c for c in data["S1"].columns if c != LABEL]
    y = test[LABEL].values.astype(int); n = len(y)
    rng = np.random.default_rng(SEED)
    W = [rng.multinomial(n, np.full(n, 1.0 / n)) for _ in range(B)]
    rows = []
    for depth in DEPTHS:
        d = "None" if depth is None else str(depth)
        for cond, drop in CONDS.items():
            cols = [c for c in feats if c not in drop]; preds = {}
            for v, df in data.items():
                rf = RandomForestClassifier(max_depth=depth, random_state=SEED, **BASE).fit(df[cols], df[LABEL])
                preds[v] = rf.predict(test[cols]).astype(int)
            f_s1 = np.array([f1_from(w, y, preds["S1"]) for w in W])
            for v in ["S3", "S3_portfix"]:
                if cond == "no_src_dst_stream" and v == "S3_portfix": continue
                diff = np.array([f1_from(w, y, preds[v]) for w in W]) - f_s1
                lo, hi = np.percentile(diff, [2.5, 97.5])
                full = f1_from(np.ones(n), y, preds[v]) - f1_from(np.ones(n), y, preds["S1"])
                rows.append(dict(max_depth=d, kondisi=cond, varian=v, selisih_F1=round(full, 4),
                                 CI95_bawah=round(lo, 4), CI95_atas=round(hi, 4),
                                 mencakup_nol=bool(lo <= 0 <= hi)))
                print(rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(RES, "bootstrap_diff.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
