"""
Koreksi post-hoc kolom TCP Source Port + TCP Destination Port pada data sintetis LLM.
Pasangan (src, dst) diambil dari SATU baris SSH brute force asli di training
(sampling dengan pengembalian), karena prompt awal memaksa dst port selalu 22.
"""

import os
import json
import numpy as np
import pandas as pd
import joblib

# KONFIGURASI
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENCODED_DIR = os.path.join(SCRIPT_DIR, "output", "encoded")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output", "augmented")

LABEL_COL = "label"
SRC_COL = "TCP Source Port"     
DST_COL = "TCP Destination Port"   
RANDOM_STATE = 42


def pct(x):
    return f"{x * 100:.2f}%"


def main():
    train_unscaled = pd.read_csv(f"{ENCODED_DIR}/train_encoded_unscaled.csv")
    train_scaled = pd.read_csv(f"{ENCODED_DIR}/train_encoded.csv")
    scaler = joblib.load(f"{ENCODED_DIR}/scaler.joblib")
    synth = pd.read_csv(f"{OUTPUT_DIR}/synthetic_for_S4_unscaled.csv")

    columns = list(train_unscaled.columns)
    feature_cols = [c for c in columns if c != LABEL_COL]

    #cek nama kolom
    for c in (SRC_COL, DST_COL):
        if c not in columns:
            raise KeyError(f"Kolom '{c}' tidak ada. Kolom yang tersedia:\n{columns}")
    if list(synth.columns) != columns:
        raise ValueError("Urutan/nama kolom data sintetis beda dengan data training.")

    ssh_bf = train_unscaled[train_unscaled[LABEL_COL] == 1].reset_index(drop=True)
    synth = synth.reset_index(drop=True)

    report = {}

    #diagnostik data asli (cek dugaan 63% = paket balasan server)
    real_dst22 = (ssh_bf[DST_COL] == 22).mean()
    real_src22 = (ssh_bf[SRC_COL] == 22).mean()
    real_both = ((ssh_bf[DST_COL] == 22) & (ssh_bf[SRC_COL] == 22)).mean()
    real_neither = ((ssh_bf[DST_COL] != 22) & (ssh_bf[SRC_COL] != 22)).mean()
    print("DATA SERANGAN ASLI (training)")
    print(f"dst port = 22          : {pct(real_dst22)}")
    print(f"src port = 22          : {pct(real_src22)}")
    print(f"dst=22 DAN src=22      : {pct(real_both)}")
    print(f"tidak ada yang 22      : {pct(real_neither)}")
    print("Top 5 pasangan (src, dst) asli:")
    print(ssh_bf.groupby([SRC_COL, DST_COL]).size()
          .sort_values(ascending=False).head(5).to_string())

    #diagnostik data sintetis SEBELUM
    print("\n SINTETIS SEBELUM DIPERBAIKI")
    print(f"dst port = 22          : {pct((synth[DST_COL] == 22).mean())}")
    print(f"src port = 22          : {pct((synth[SRC_COL] == 22).mean())}")

    report["real_dst22"] = round(float(real_dst22), 4)
    report["real_src22"] = round(float(real_src22), 4)
    report["real_both22"] = round(float(real_both), 4)
    report["real_neither22"] = round(float(real_neither), 4)
    report["synth_before_dst22"] = round(float((synth[DST_COL] == 22).mean()), 4)

    #koreksi: ambil pasangan (src, dst) dari SATU baris asli
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.integers(0, len(ssh_bf), size=len(synth))
    pairs = ssh_bf[[SRC_COL, DST_COL]].iloc[idx].reset_index(drop=True)

    fixed = synth.copy()
    fixed[SRC_COL] = pairs[SRC_COL].values
    fixed[DST_COL] = pairs[DST_COL].values

    #bersihkan duplikat baru (terhadap data asli & antar-sintetis)
    n_before = len(fixed)
    dup_real = fixed.merge(train_unscaled, how="left", indicator=True)["_merge"] == "both"
    fixed = fixed[~dup_real.values]
    n_dup_real = n_before - len(fixed)
    n_mid = len(fixed)
    fixed = fixed.drop_duplicates().reset_index(drop=True)
    n_dup_internal = n_mid - len(fixed)

    print("\nSINTETIS SETELAH DIPERBAIKI")
    print(f"dst port = 22          : {pct((fixed[DST_COL] == 22).mean())}")
    print(f"src port = 22          : {pct((fixed[SRC_COL] == 22).mean())}")
    print(f"baris sebelum/sesudah  : {n_before:,} -> {len(fixed):,} "
          f"(dibuang: {n_dup_real} duplikat vs asli, {n_dup_internal} duplikat internal)")

    report["synth_after_dst22"] = round(float((fixed[DST_COL] == 22).mean()), 4)
    report["rows_before"] = int(n_before)
    report["rows_after"] = int(len(fixed))
    report["dropped_dup_vs_real"] = int(n_dup_real)
    report["dropped_dup_internal"] = int(n_dup_internal)
    report["seed"] = RANDOM_STATE

    #scaling pakai scaler yang SAMA (fit di training asli)
    fixed_scaled = fixed.copy()
    fixed_scaled[feature_cols] = scaler.transform(fixed[feature_cols])

    #gabung ke training asli (scaled) -> train_S3_portfix
    train_s3_fix = pd.concat([train_scaled, fixed_scaled], ignore_index=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fixed.to_csv(f"{OUTPUT_DIR}/synthetic_portfix_unscaled.csv", index=False)
    fixed_scaled.to_csv(f"{OUTPUT_DIR}/synthetic_portfix_scaled.csv", index=False)
    train_s3_fix.to_csv(f"{OUTPUT_DIR}/train_S3_portfix.csv", index=False)
    with open(f"{OUTPUT_DIR}/portfix_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n[SAVE] train_S3_portfix.csv: {len(train_scaled):,} asli + "
          f"{len(fixed_scaled):,} sintetis = {len(train_s3_fix):,} baris")
    print("[SAVE] synthetic_portfix_unscaled.csv, synthetic_portfix_scaled.csv, portfix_report.json")
    print("\njalankan ulang S3 (grid search RF), ablation, dan SMOTE/ADASYN")


if __name__ == "__main__":
    main()