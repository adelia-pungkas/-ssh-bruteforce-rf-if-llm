"""
Tujuan: pisahin kontribusi TCP Destination Port vs TCP Stream secara individual
(sebelumnya cuma dites bareng), plus liat ranking feature importance lengkap
dari model full-feature buat lihat gambaran menyeluruh mana fitur yang paling
dominan (indikasi leakage) vs fitur yang benar-benar merepresentasikan pola
perilaku serangan.

Alur:
  1. Load model full-feature yang udah dilatih (S1 & S3) -> print feature importance ranking
  2. Retrain (pakai parameter terbaik yang sama) dengan 3 varian ablation:
     - tanpa TCP Destination Port aja
     - tanpa TCP Stream aja
     - tanpa keduanya (buat dibandingin sama hasil sebelumnya)
  3. Simpan tabel perbandingan lengkap: full vs 3 varian ablation, x2 skenario (S1, S3)

"""

import os as _os
import json
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, average_precision_score,
    matthews_corrcoef, confusion_matrix
)
# KONFIGURASI
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
ENCODED_DIR = _os.path.join(_SCRIPT_DIR, "output", "encoded")
AUGMENTED_DIR = _os.path.join(_SCRIPT_DIR, "output", "augmented")
RESULTS_DIR = _os.path.join(_SCRIPT_DIR, "output", "results")

LABEL_COL = "label"


def robust_to_csv(df, path, max_retries=8, wait_seconds=3, **kwargs):
    for i in range(max_retries):
        try:
            df.to_csv(path, **kwargs)
            return True
        except PermissionError:
            if i < max_retries - 1:
                time.sleep(wait_seconds)
    fallback_path = path.replace(".csv", f"_FALLBACK_{int(time.time())}.csv")
    df.to_csv(fallback_path, **kwargs)
    return False


def evaluate_model(model, X_test, y_test, scenario_name):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics = {
        "scenario": scenario_name,
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "mcc": round(matthews_corrcoef(y_test, y_pred), 4),
        "pr_auc": round(average_precision_score(y_test, y_proba), 4),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "fpr": round(fp / (fp + tn) if (fp + tn) > 0 else 0, 4),
        "fnr": round(fn / (fn + tp) if (fn + tp) > 0 else 0, 4),
    }
    print(f"[EVALUASI - {scenario_name}] Recall={metrics['recall']}, F1={metrics['f1_score']}, "
          f"Precision={metrics['precision']}, MCC={metrics['mcc']}")
    return metrics


def main():
    #LOAD DATA & MODEL YANG UDAH ADA
    train_s1 = pd.read_csv(f"{ENCODED_DIR}/train_encoded.csv")
    train_s3 = pd.read_csv(f"{AUGMENTED_DIR}/train_S3.csv")
    test = pd.read_csv(f"{ENCODED_DIR}/test_encoded.csv")

    with open(f"{RESULTS_DIR}/rf_evaluation_full.json") as f:
        prev_results = json.load(f)
    best_params_s1 = {k: (None if v == "None" else (True if v == "True" else (False if v == "False" else
                      (int(v) if str(v).lstrip('-').isdigit() else v))))
                      for k, v in prev_results["best_params"]["S1"].items()}
    best_params_s3 = {k: (None if v == "None" else (True if v == "True" else (False if v == "False" else
                      (int(v) if str(v).lstrip('-').isdigit() else v))))
                      for k, v in prev_results["best_params"]["S3"].items()}
    best_params_s1["n_jobs"] = -1
    best_params_s3["n_jobs"] = -1

    print(f"[LOAD] Parameter terbaik S1: {best_params_s1}")
    print(f"[LOAD] Parameter terbaik S3: {best_params_s3}")

    feature_cols = [c for c in train_s1.columns if c != LABEL_COL]
    X_test_full = test[feature_cols]
    y_test = test[LABEL_COL]

    #1. FEATURE IMPORTANCE RANKING
    for scenario, model_path in [("S1", f"{RESULTS_DIR}/model_S1_random_forest.joblib"),
                                   ("S3", f"{RESULTS_DIR}/model_S3_random_forest.joblib")]:
        model = joblib.load(model_path)
        importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
        print(f"\n[FEATURE IMPORTANCE - {scenario}] Ranking lengkap:")
        for rank, (col, imp) in enumerate(importances.items(), 1):
            marker = " <-- KANDIDAT LEAKAGE" if col in ("TCP Destination Port", "TCP Stream") else ""
            print(f"    {rank}. {col}: {imp:.4f}{marker}")
        importances.to_frame("importance").to_csv(f"{RESULTS_DIR}/feature_importance_{scenario}.csv")

    #2. ABLATION 3 VARIAN: tiap kolom sendiri-sendiri + keduanya
    ablation_variants = {
        "no_DestPort_only": ["TCP Destination Port"],
        "no_Stream_only": ["TCP Stream"],
        "no_both": ["TCP Destination Port", "TCP Stream"],
    }

    all_results = []
    for scenario, train_df, best_params in [("S1", train_s1, best_params_s1),
                                               ("S3", train_s3, best_params_s3)]:
        X_train_full = train_df[feature_cols]
        y_train = train_df[LABEL_COL]

        for variant_name, cols_to_drop in ablation_variants.items():
            X_train_v = X_train_full.drop(columns=cols_to_drop)
            X_test_v = X_test_full.drop(columns=cols_to_drop)

            model_v = RandomForestClassifier(**best_params)
            model_v.fit(X_train_v, y_train)

            metrics_v = evaluate_model(model_v, X_test_v, y_test, f"{scenario}_{variant_name}")
            all_results.append(metrics_v)

    #SIMPAN HASIL
    results_df = pd.DataFrame(all_results)
    robust_to_csv(results_df, f"{RESULTS_DIR}/ablation_deepdive_summary.csv", index=False)

    print("\n" + "=" * 70)
    print("RINGKASAN: KONTRIBUSI MASING-MASING FITUR TERSANGKA LEAKAGE")
    print("=" * 70)
    print(results_df[["scenario", "recall", "f1_score", "precision", "mcc"]].to_string(index=False))

    print(f"\n[SAVE] Hasil tersimpan di '{RESULTS_DIR}/':")
    print(f"  - feature_importance_S1.csv, feature_importance_S3.csv (ranking lengkap semua fitur)")
    print(f"  - ablation_deepdive_summary.csv (perbandingan: tanpa DestPort aja / tanpa Stream aja / tanpa keduanya)")


if __name__ == "__main__":
    main()
