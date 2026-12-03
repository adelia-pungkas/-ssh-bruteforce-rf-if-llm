"""
Alur:
  1. Load train.csv, val.csv, test.csv (hasil dari preprocessing_ssh_bruteforce.py)
  2. Encode kolom teks -> numerik, ACUAN diambil dari TRAIN saja:
       - IP Source / IP Destination (dotted-decimal "a.b.c.d") -> integer
       - Kolom hex ("0x02", dst) -> integer
       - Kolom kategorikal sisa (kalau ada) -> label encoding, fit di train,
         kategori baru yang gak ada di train saat transform val/test -> -1
  3. MinMaxScaler: fit HANYA di train, lalu transform ke val & test
     (label TIDAK ikut di-scale)
  4. Simpan hasil ke folder output/encoded/

"""

import pandas as pd
import numpy as np
import json
import os
from sklearn.preprocessing import MinMaxScaler

# KONFIGURASI
import os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
INPUT_DIR = _os.path.join(_SCRIPT_DIR, "output")            # folder hasil preprocessing sebelumnya
OUTPUT_DIR = _os.path.join(_SCRIPT_DIR, "output", "encoded")  # folder hasil normalisasi & encoding
LABEL_COL = "label"


# 1. LOAD
def load_splits():
    train = pd.read_csv(f"{INPUT_DIR}/train.csv", low_memory=False)
    val = pd.read_csv(f"{INPUT_DIR}/val.csv", low_memory=False)
    test = pd.read_csv(f"{INPUT_DIR}/test.csv", low_memory=False)
    print(f"[LOAD] train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")
    return train, val, test


def print_dtype_report(df):
    print("\n[DTYPE REPORT] (cek kolom mana yang masih object/string)")
    for col in df.columns:
        sample = df[col].dropna().astype(str).head(3).tolist()
        print(f"  {col:30s} dtype={str(df[col].dtype):10s} contoh={sample}")

# 2a. IP ADDRESS -> INTEGER
def ip_to_int(value):
    """Konversi 'a.b.c.d' -> integer. Kalau sudah integer/numeric, biarin."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    if "." in s:
        parts = s.split(".")
        if len(parts) == 4 and all(p.isdigit() for p in parts):
            a, b, c, d = (int(p) for p in parts)
            return (a << 24) + (b << 16) + (c << 8) + d
    try:
        return int(s)
    except ValueError:
        return np.nan


def encode_ip_columns(train, val, test, ip_cols):
    for col in ip_cols:
        if col not in train.columns:
            continue
        before_na = train[col].isna().sum()
        for df in (train, val, test):
            df[col] = df[col].apply(ip_to_int)
        after_na = train[col].isna().sum()
        print(f"[IP ENCODE] {col}: converted "
              f"(NaN sebelum={before_na}, sesudah={after_na} -> "
              f"cek manual kalau sesudah > sebelum, berarti ada format aneh)")
    return train, val, test


# 2b. KOLOM HEX -> INTEGER
def is_text_dtype(series):
    """True kalau kolom bertipe teks, kompatibel dengan pandas lama (object)
    maupun pandas baru (StringDtype, tercetak sebagai 'str')."""
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def looks_hex(series, sample_n=200):
    sample = series.dropna().astype(str).head(sample_n)
    if len(sample) == 0:
        return False
    hex_like = sample.str.match(r"^0[xX][0-9a-fA-F]+$")
    return hex_like.mean() > 0.8  # mayoritas baris berformat hex


def hex_to_int(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    try:
        if s.lower().startswith("0x"):
            return int(s, 16)
        return int(s)
    except ValueError:
        return np.nan


def encode_hex_columns(train, val, test, exclude_cols):
    hex_cols = []
    for col in train.columns:
        if col in exclude_cols or col == LABEL_COL:
            continue
        if is_text_dtype(train[col]) and looks_hex(train[col]):
            hex_cols.append(col)

    for col in hex_cols:
        for df in (train, val, test):
            df[col] = df[col].apply(hex_to_int)
        print(f"[HEX ENCODE] {col}: converted from hex string to int")
    return train, val, test, hex_cols


# 2c. SISA KOLOM KATEGORIKAL -> LABEL ENCODING (fit di train saja)
def encode_remaining_categoricals(train, val, test, exclude_cols):
    mapping_log = {}
    remaining_obj_cols = [
        c for c in train.columns
        if c not in exclude_cols and c != LABEL_COL and is_text_dtype(train[c])
    ]

    for col in remaining_obj_cols:
        categories = sorted(train[col].dropna().unique().tolist())
        cat_to_int = {cat: i for i, cat in enumerate(categories)}
        mapping_log[col] = cat_to_int

        for df in (train, val, test):
            df[col] = df[col].map(cat_to_int)
            df[col] = df[col].fillna(-1).astype(int)  # kategori tak dikenal -> -1

        print(f"[LABEL ENCODE] {col}: {len(categories)} kategori unik (fit dari train)")

    return train, val, test, mapping_log


# 3. MINMAX SCALING (fit di train, transform ke val & test)
def scale_features(train, val, test, label_col=LABEL_COL):
    feature_cols = [c for c in train.columns if c != label_col]

    train_unscaled = train.copy()

    scaler = MinMaxScaler()
    train[feature_cols] = scaler.fit_transform(train[feature_cols])
    val[feature_cols] = scaler.transform(val[feature_cols])
    test[feature_cols] = scaler.transform(test[feature_cols])

    print(f"[SCALING] MinMaxScaler fit di train ({len(feature_cols)} kolom fitur), "
          f"diterapkan ke val & test")
    return train, val, test, scaler, train_unscaled


# MAIN
def main():
    train, val, test = load_splits()
    print_dtype_report(train)

    ip_cols = [c for c in ["IP Source", "IP Destination"] if c in train.columns]
    train, val, test = encode_ip_columns(train, val, test, ip_cols)

    train, val, test, hex_cols = encode_hex_columns(train, val, test, exclude_cols=ip_cols)

    exclude_from_label_encode = ip_cols + hex_cols
    train, val, test, cat_mapping = encode_remaining_categoricals(
        train, val, test, exclude_cols=exclude_from_label_encode
    )

    # Pastikan semua kolom fitur numerik sebelum scaling
    non_numeric_left = [c for c in train.columns
                         if c != LABEL_COL and not pd.api.types.is_numeric_dtype(train[c])]
    if non_numeric_left:
        raise ValueError(f"Masih ada kolom non-numerik setelah encoding: {non_numeric_left}. "
                          f"Cek dtype report di atas dan kasih tau formatnya.")

    train, val, test, scaler, train_unscaled = scale_features(train, val, test)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train.to_csv(f"{OUTPUT_DIR}/train_encoded.csv", index=False)
    val.to_csv(f"{OUTPUT_DIR}/val_encoded.csv", index=False)
    test.to_csv(f"{OUTPUT_DIR}/test_encoded.csv", index=False)
    train_unscaled.to_csv(f"{OUTPUT_DIR}/train_encoded_unscaled.csv", index=False)

    import joblib
    joblib.dump(scaler, f"{OUTPUT_DIR}/scaler.joblib")

    with open(f"{OUTPUT_DIR}/categorical_mapping.json", "w") as f:
        json.dump(cat_mapping, f, indent=2)

    print(f"\n[SAVE] hasil encoding & normalisasi disimpan di '{OUTPUT_DIR}/'")
    print(f"[SAVE] versi unscaled (acuan augmentasi LLM): 'train_encoded_unscaled.csv'")
    print(f"[SAVE] scaler object (buat transform data sintetis nanti): 'scaler.joblib'")
    print(f"[SAVE] mapping kategori disimpan di '{OUTPUT_DIR}/categorical_mapping.json'")
    print(f"\n[FINAL CHECK] train_encoded.csv preview:")
    print(train.head(3))


if __name__ == "__main__":
    main()