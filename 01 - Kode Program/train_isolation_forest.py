"""

S2 = Isolation Forest baseline. Threshold anomali dikalibrasi pakai data VALIDATION asli.
S4 = Isolation Forest dengan MODEL YANG SAMA seperti S2, tetapi threshold dikalibrasi
     ulang pakai benign validation + data SINTETIS SSH brute force (bukan untuk training,
     hanya sebagai bukti kalibrasi threshold).

Objective pemilihan parameter/threshold: satu metrik (F1), satu arah
(serangan jika decision_function < threshold; skor lebih rendah = lebih anomali).
"""

import os as _os
import json
import time
import numpy as np
import pandas as pd
import joblib
from itertools import product
from sklearn.ensemble import IsolationForest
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
STABILITY_SEEDS = [42, 123, 456, 789, 2024]

PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_samples": ["auto", 256],
}
N_THRESHOLD_CANDIDATES = 200

OBJECTIVE = "f1"

#helper simpan file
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


#1. load data
def load_data():
    train = pd.read_csv(f"{ENCODED_DIR}/train_encoded.csv")
    val = pd.read_csv(f"{ENCODED_DIR}/val_encoded.csv")
    test = pd.read_csv(f"{ENCODED_DIR}/test_encoded.csv")
    synthetic = pd.read_csv(f"{AUGMENTED_DIR}/synthetic_for_S4_scaled.csv")
    train_benign = train[train[LABEL_COL] == 0]

    print(f"[LOAD] train (benign only, fit model)   : {len(train_benign):,} baris")
    print(f"[LOAD] validation (kalibrasi S2)        : {len(val):,} baris")
    print(f"[LOAD] test (evaluasi final)            : {len(test):,} baris")
    print(f"[LOAD] data sintetis (kalibrasi S4)     : {len(synthetic):,} baris")
    return train_benign, val, test, synthetic


def split_xy(df, feature_cols):
    return df[feature_cols], df[LABEL_COL]


# 2. threshold calibration
# Satu arah: serangan (1) jika score < threshold. Versi vektor: hasil identik dengan
# loop f1_score/recall_score per kandidat, tetapi jauh lebih cepat.
def find_best_threshold(scores, y_true):
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y_true).astype(int)
    candidates = np.linspace(scores.min(), scores.max(), N_THRESHOLD_CANDIDATES)

    order = np.argsort(scores)
    s_sorted, y_sorted = scores[order], y[order]
    cum = np.concatenate([[0], np.cumsum(y_sorted)])
    k = np.searchsorted(s_sorted, candidates, side="left")  # jumlah skor < threshold
    P = y_sorted.sum()

    tp = cum[k]
    fp = k - tp
    fn = P - tp
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    rec = tp / P if P > 0 else np.zeros_like(f1)
    sc = f1 if OBJECTIVE == "f1" else (f1 + rec) / 2

    i = int(np.argmax(sc))
    return candidates[i], "below", float(sc[i])


def predict_with_threshold(scores, threshold, direction="below"):
    if direction == "below":
        return (scores < threshold).astype(int)
    return (scores > threshold).astype(int)


#3. evaluasi
def evaluate_predictions(y_true, y_pred, scores_for_auc, scenario_name):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    attack_score = -scores_for_auc  # makin besar = makin anomali

    metrics = {
        "scenario": scenario_name,
        "confusion_matrix": {"TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)},
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "mcc": round(matthews_corrcoef(y_true, y_pred), 4),
        "pr_auc": round(average_precision_score(y_true, attack_score), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, attack_score), 4),
        "fpr": round(fp / (fp + tn) if (fp + tn) > 0 else 0, 4),
        "fnr": round(fn / (fn + tp) if (fn + tp) > 0 else 0, 4),
    }

    print(f"\n[EVALUASI - {scenario_name}]")
    print(f"  Confusion Matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    print(f"  Recall={metrics['recall']}, F1={metrics['f1_score']}, "
          f"MCC={metrics['mcc']}, PR-AUC={metrics['pr_auc']}")
    print(f"  Accuracy={metrics['accuracy']}, Precision={metrics['precision']}, "
          f"BalAcc={metrics['balanced_accuracy']}, ROC-AUC={metrics['roc_auc']}")
    print(f"  FPR={metrics['fpr']}, FNR={metrics['fnr']}")
    return metrics


#3b. uji kestabilan
def run_stability_test_if(X_train_benign, X_val, y_val, X_synthetic, X_test, y_test, best_params):
    print(f"\n[STABILITY] {len(STABILITY_SEEDS)} seed: {STABILITY_SEEDS}")
    res_s2, res_s4 = [], []

    benign_val_mask = (y_val == 0)

    for seed in STABILITY_SEEDS:
        params = dict(best_params)
        params["random_state"] = seed
        model = IsolationForest(**params).fit(X_train_benign)

        test_scores = model.decision_function(X_test)

        # S2
        val_scores = model.decision_function(X_val)
        thr_s2, dir_s2, _ = find_best_threshold(val_scores, y_val)
        p2 = predict_with_threshold(test_scores, thr_s2, dir_s2)
        res_s2.append({
            "seed": seed,
            "recall": recall_score(y_test, p2, zero_division=0),
            "f1_score": f1_score(y_test, p2, zero_division=0),
            "mcc": matthews_corrcoef(y_test, p2),
            "precision": precision_score(y_test, p2, zero_division=0),
        })

        # S4 (model sama, kalibrasi benign validation + sintetis)
        syn_scores = model.decision_function(X_synthetic)
        val_benign_scores = val_scores[benign_val_mask.values]
        calib_scores = np.concatenate([val_benign_scores, syn_scores])
        calib_labels = np.concatenate([np.zeros(len(val_benign_scores)),
                                       np.ones(len(syn_scores))])
        thr_s4, dir_s4, _ = find_best_threshold(calib_scores, calib_labels)
        p4 = predict_with_threshold(test_scores, thr_s4, dir_s4)
        res_s4.append({
            "seed": seed,
            "recall": recall_score(y_test, p4, zero_division=0),
            "f1_score": f1_score(y_test, p4, zero_division=0),
            "mcc": matthews_corrcoef(y_test, p4),
            "precision": precision_score(y_test, p4, zero_division=0),
        })

        print(f"  seed={seed}: S2 F1={res_s2[-1]['f1_score']:.4f} | "
              f"S4 F1={res_s4[-1]['f1_score']:.4f}")

    def summarize(rows, name):
        df = pd.DataFrame(rows)
        s = {"scenario": name, "n_seeds": len(STABILITY_SEEDS)}
        for c in ["recall", "f1_score", "mcc", "precision"]:
            s[f"{c}_mean"] = round(df[c].mean(), 4)
            s[f"{c}_std"] = round(df[c].std(), 4)
        return s, df

    sum_s2, df_s2 = summarize(res_s2, "S2_IsolationForest_baseline")
    sum_s4, df_s4 = summarize(res_s4, "S4_IsolationForest_kalibrasi_sintetis")
    print(f"[STABILITY] S2: F1={sum_s2['f1_score_mean']} +/- {sum_s2['f1_score_std']}")
    print(f"[STABILITY] S4: F1={sum_s4['f1_score_mean']} +/- {sum_s4['f1_score_std']}")
    return [sum_s2, sum_s4], {"S2": df_s2, "S4": df_s4}


#main
def main():
    _os.makedirs(RESULTS_DIR, exist_ok=True)

    train_benign, val, test, synthetic = load_data()
    feature_cols = [c for c in train_benign.columns if c != LABEL_COL]

    X_train_benign = train_benign[feature_cols]
    X_val, y_val = split_xy(val, feature_cols)
    X_test, y_test = split_xy(test, feature_cols)
    X_synthetic = synthetic[feature_cols]

    names = list(PARAM_GRID.keys())
    combos = list(product(*PARAM_GRID.values()))
    print(f"\n[GRID SEARCH] {len(combos)} kombinasi, objective={OBJECTIVE}")

    best_score = -1
    best_model = best_params = best_thr_val = best_dir_val = None
    grid_rows = []

    for i, combo in enumerate(combos, 1):
        params = dict(zip(names, combo))
        params["random_state"] = RANDOM_STATE
        params["n_jobs"] = -1

        model = IsolationForest(**params).fit(X_train_benign)
        val_scores = model.decision_function(X_val)
        thr, direction, score = find_best_threshold(val_scores, y_val)

        grid_rows.append({
            **{k: str(v) for k, v in params.items() if k not in ("random_state", "n_jobs")},
            "val_objective": round(score, 4),
            "threshold": round(thr, 6),
            "direction": direction,
        })
        print(f"  [{i}/{len(combos)}] {params} -> arah={direction}, objective={score:.4f}")

        if score > best_score:
            best_score, best_model, best_params = score, model, params
            best_thr_val, best_dir_val = thr, direction

    print(f"\n[GRID SEARCH] terbaik: {best_params} "
          f"(arah={best_dir_val}, objective={best_score:.4f})")
    robust_to_csv(pd.DataFrame(grid_rows), f"{RESULTS_DIR}/if_gridsearch.csv", index=False)
    robust_joblib_dump(best_model, f"{RESULTS_DIR}/model_isolation_forest.joblib")

    #S2 
    print(f"\n[S2] threshold dari validation asli: {best_thr_val:.6f} (arah={best_dir_val})")
    test_scores = best_model.decision_function(X_test)
    y_pred_s2 = predict_with_threshold(test_scores, best_thr_val, best_dir_val)
    metrics_s2 = evaluate_predictions(y_test, y_pred_s2, test_scores,
                                      "S2_IsolationForest_baseline")

    #S4
    syn_scores = best_model.decision_function(X_synthetic)
    val_benign_scores = best_model.decision_function(X_val[(y_val == 0).values])
    calib_scores = np.concatenate([val_benign_scores, syn_scores])
    calib_labels = np.concatenate([np.zeros(len(val_benign_scores)),
                                   np.ones(len(syn_scores))])
    thr_s4, dir_s4, score_s4 = find_best_threshold(calib_scores, calib_labels)
    print(f"\n[S4] threshold dari benign validation + sintetis: {thr_s4:.6f} "
          f"(arah={dir_s4}, objective kalibrasi={score_s4:.4f})")

    y_pred_s4 = predict_with_threshold(test_scores, thr_s4, dir_s4)
    metrics_s4 = evaluate_predictions(y_test, y_pred_s4, test_scores,
                                      "S4_IsolationForest_kalibrasi_sintetis")

    #baseline pembanding: "tandai semua sebagai serangan"
    p_all = np.ones(len(y_test), dtype=int)
    print(f"\n[BASELINE tandai-semua] precision={precision_score(y_test, p_all):.4f}, "
          f"recall=1.0000, F1={f1_score(y_test, p_all):.4f}, "
          f"proporsi serangan test={float(np.mean(y_test)):.4f}")

    #uji kestabilan
    summaries, raw = run_stability_test_if(
        X_train_benign, X_val, y_val, X_synthetic, X_test, y_test, best_params
    )
    stability_df = pd.DataFrame(summaries)
    robust_to_csv(stability_df, f"{RESULTS_DIR}/if_stability_summary.csv", index=False)
    for scen, df_seeds in raw.items():
        robust_to_csv(df_seeds, f"{RESULTS_DIR}/if_stability_raw_{scen}.csv", index=False)

    #simpan hasil
    all_metrics = [metrics_s2, metrics_s4]
    results_df = pd.DataFrame(all_metrics)
    robust_to_csv(results_df, f"{RESULTS_DIR}/if_evaluation_summary.csv", index=False)
    robust_json_dump({
        "objective": OBJECTIVE,
        "best_params": {k: str(v) for k, v in best_params.items()},
        "threshold_S2_dari_validation": float(best_thr_val),
        "direction_S2": best_dir_val,
        "threshold_S4_dari_sintetis": float(thr_s4),
        "direction_S4": dir_s4,
        "metrics": all_metrics,
    }, f"{RESULTS_DIR}/if_evaluation_full.json", indent=2, default=str)

    #ringkasan
    print("\n" + "=" * 70)
    print("RINGKASAN PERBANDINGAN S2 vs S4 (seed 42)")
    print("=" * 70)
    cols = ["scenario", "recall", "f1_score", "mcc", "pr_auc", "precision",
            "accuracy", "fpr", "roc_auc"]
    print(results_df[cols].to_string(index=False))

    print("\n" + "=" * 70)
    print(f"RINGKASAN UJI KESTABILAN ({len(STABILITY_SEEDS)} SEED)")
    print("=" * 70)
    print(stability_df[["scenario", "f1_score_mean", "f1_score_std",
                        "recall_mean", "recall_std",
                        "mcc_mean", "mcc_std"]].to_string(index=False))

    print(f"\n[SAVE] hasil tersimpan di '{RESULTS_DIR}/'")


if __name__ == "__main__":
    main()