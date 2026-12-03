"""
Training & Evaluasi Random Forest - S1, S3, (opsional) S3_portfix
+ feature ablation lengkap (5 kondisi), tiap kondisi bisa multi-seed.
"""

import os as _os
import json
import time
import numpy as np
import pandas as pd
import joblib
from itertools import product
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, average_precision_score,
    matthews_corrcoef, confusion_matrix
)

#KONFIGURASI
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
ENCODED_DIR = _os.path.join(_SCRIPT_DIR, "output", "encoded")
AUGMENTED_DIR = _os.path.join(_SCRIPT_DIR, "output", "augmented")
RESULTS_DIR = _os.path.join(_SCRIPT_DIR, "output", "results")

LABEL_COL = "label"
RANDOM_STATE = 42

OBJECTIVE = "f1"

ABLATION_SEEDS = [42, 123, 456, 789, 2024]

PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5, 10],
    "class_weight": [None, "balanced"],
}

SRC, DST, STREAM = "TCP Source Port", "TCP Destination Port", "TCP Stream"
ABLATION_SCENARIOS = {
    "full": [],
    "no_stream": [STREAM],
    "no_dst": [DST],
    "no_dst_stream": [DST, STREAM],
    "no_src_dst_stream": [SRC, DST, STREAM],
}

TRAIN_FILES = {
    "S1": f"{ENCODED_DIR}/train_encoded.csv",
    "S3": f"{AUGMENTED_DIR}/train_S3.csv",
    "S3_portfix": f"{AUGMENTED_DIR}/train_S3_portfix.csv",
}

def robust_to_csv(df, path, max_retries=8, wait_seconds=3, **kwargs):
    for i in range(max_retries):
        try:
            df.to_csv(path, **kwargs)
            return True
        except PermissionError:
            if i < max_retries - 1:
                time.sleep(wait_seconds)
    df.to_csv(path.replace(".csv", f"_FALLBACK_{int(time.time())}.csv"), **kwargs)
    return False


def robust_json_dump(data, path, max_retries=8, wait_seconds=3, **kwargs):
    for i in range(max_retries):
        try:
            with open(path, "w") as f:
                json.dump(data, f, **kwargs)
            return True
        except PermissionError:
            if i < max_retries - 1:
                time.sleep(wait_seconds)
    with open(path.replace(".json", f"_FALLBACK_{int(time.time())}.json"), "w") as f:
        json.dump(data, f, **kwargs)
    return False


def robust_joblib_dump(obj, path, max_retries=8, wait_seconds=3):
    for i in range(max_retries):
        try:
            joblib.dump(obj, path)
            return True
        except PermissionError:
            if i < max_retries - 1:
                time.sleep(wait_seconds)
    joblib.dump(obj, path.replace(".joblib", f"_FALLBACK_{int(time.time())}.joblib"))
    return False


def objective_score(f1, recall):
    return f1 if OBJECTIVE == "f1" else (f1 + recall) / 2


def split_xy(df, feature_cols):
    return df[feature_cols], df[LABEL_COL]


def grid_search_rf(X_train, y_train, X_val, y_val, name):
    names = list(PARAM_GRID.keys())
    combos = list(product(*PARAM_GRID.values()))
    print(f"\n[GRID {name}] {len(combos)} kombinasi, objective={OBJECTIVE}")
    best_score, best_params, rows = -1, None, []
    for i, combo in enumerate(combos, 1):
        params = dict(zip(names, combo))
        params.update(random_state=RANDOM_STATE, n_jobs=-1)
        model = RandomForestClassifier(**params).fit(X_train, y_train)
        pred = model.predict(X_val)
        f1 = f1_score(y_val, pred, zero_division=0)
        rec = recall_score(y_val, pred, zero_division=0)
        sc = objective_score(f1, rec)
        rows.append({**{k: str(v) for k, v in params.items() if k not in ("random_state", "n_jobs")},
                     "val_f1": round(f1, 4), "val_recall": round(rec, 4), "objective": round(sc, 4)})
        print(f"  [{i}/{len(combos)}] {params} -> F1={f1:.4f} Recall={rec:.4f}")
        if sc > best_score:
            best_score, best_params = sc, params
    print(f"[GRID {name}] terbaik: {best_params} (objective={best_score:.4f})")
    return best_params, rows


def metrics_dict(y_true, y_pred, y_proba):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "pr_auc": average_precision_score(y_true, y_proba),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "fpr": fp / (fp + tn) if (fp + tn) else 0,
        "fnr": fn / (fn + tp) if (fn + tp) else 0,
    }


def run_ablation(X_train, y_train, X_test, y_test, best_params, scen_name):
    summary_rows, raw_rows = [], []
    for abl_name, drop in ABLATION_SCENARIOS.items():
        cols_drop = [c for c in drop if c in X_train.columns]
        if len(cols_drop) != len(drop):
            print(f"[ABLATION {scen_name}/{abl_name}] kolom tidak lengkap, dilewati.")
            continue
        Xtr = X_train.drop(columns=cols_drop)
        Xte = X_test.drop(columns=cols_drop)
        runs = []
        for seed in ABLATION_SEEDS:
            params = dict(best_params)
            params["random_state"] = seed
            model = RandomForestClassifier(**params).fit(Xtr, y_train)
            m = metrics_dict(y_test, model.predict(Xte), model.predict_proba(Xte)[:, 1])
            m.update(seed=seed, scenario=scen_name, ablation=abl_name)
            runs.append(m)
            raw_rows.append(m)
            print(f"  [{scen_name}/{abl_name}] seed={seed}: F1={m['f1_score']:.4f} "
                  f"P={m['precision']:.4f} R={m['recall']:.4f}")
        df = pd.DataFrame(runs)
        row = {"scenario": scen_name, "ablation": abl_name, "n_seeds": len(ABLATION_SEEDS),
               "dropped": "+".join(cols_drop) or "-"}
        for c in ["recall", "f1_score", "precision", "mcc", "pr_auc", "fpr", "fnr"]:
            row[f"{c}_mean"] = round(df[c].mean(), 4)
            row[f"{c}_std"] = round(df[c].std(), 4) if len(df) > 1 else 0.0
        summary_rows.append(row)
    return summary_rows, raw_rows


def main():
    _os.makedirs(RESULTS_DIR, exist_ok=True)
    val = pd.read_csv(f"{ENCODED_DIR}/val_encoded.csv")
    test = pd.read_csv(f"{ENCODED_DIR}/test_encoded.csv")
    feature_cols = [c for c in val.columns if c != LABEL_COL]
    X_val, y_val = split_xy(val, feature_cols)
    X_test, y_test = split_xy(test, feature_cols)

    all_main, all_summary, all_raw, all_params = [], [], [], {}

    for scen, path in TRAIN_FILES.items():
        if not _os.path.exists(path):
            print(f"[SKIP] {scen}: file tidak ada ({path})")
            continue
        train = pd.read_csv(path)
        print(f"\n===== {scen}: {len(train):,} baris =====")
        X_train, y_train = split_xy(train, feature_cols)

        best_params, grid_rows = grid_search_rf(X_train, y_train, X_val, y_val, scen)
        all_params[scen] = {k: str(v) for k, v in best_params.items()}
        robust_to_csv(pd.DataFrame(grid_rows), f"{RESULTS_DIR}/rf_gridsearch_{scen}.csv", index=False)

        model = RandomForestClassifier(**best_params).fit(X_train, y_train)
        robust_joblib_dump(model, f"{RESULTS_DIR}/model_{scen}_random_forest.joblib")
        m = metrics_dict(y_test, model.predict(X_test), model.predict_proba(X_test)[:, 1])
        m["scenario"] = scen
        all_main.append(m)
        print(f"[{scen}] seed 42 fitur lengkap: F1={m['f1_score']:.4f} "
              f"P={m['precision']:.4f} R={m['recall']:.4f} FPR={m['fpr']:.4f}")

        summ, raw = run_ablation(X_train, y_train, X_test, y_test, best_params, scen)
        all_summary += summ
        all_raw += raw

    robust_to_csv(pd.DataFrame(all_main), f"{RESULTS_DIR}/rf_evaluation_summary.csv", index=False)
    robust_to_csv(pd.DataFrame(all_summary), f"{RESULTS_DIR}/rf_ablation_summary.csv", index=False)
    robust_to_csv(pd.DataFrame(all_raw), f"{RESULTS_DIR}/rf_ablation_raw.csv", index=False)
    robust_json_dump({"objective": OBJECTIVE, "ablation_seeds": ABLATION_SEEDS,
                      "best_params": all_params}, f"{RESULTS_DIR}/rf_config_used.json", indent=2)

    print("\n" + "=" * 70)
    print("RINGKASAN ABLATION (mean +/- std)")
    print("=" * 70)
    df = pd.DataFrame(all_summary)
    if len(df):
        df["F1"] = df["f1_score_mean"].astype(str) + " +/- " + df["f1_score_std"].astype(str)
        df["Precision"] = df["precision_mean"].astype(str) + " +/- " + df["precision_std"].astype(str)
        df["Recall"] = df["recall_mean"].astype(str) + " +/- " + df["recall_std"].astype(str)
        print(df[["scenario", "ablation", "F1", "Precision", "Recall"]].to_string(index=False))


if __name__ == "__main__":
    main()