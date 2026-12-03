"""

Alur:
  1. Load & gabungkan data (benign + SSH brute force), beri label
  2. Filter hanya baris Protocol == TCP
  3. Drop kolom metadata identitas & frame (kecuali 'frame length')
  4. Drop kolom Ethernet address, seluruh kolom HTTP, DNS, UDP, ICMP
  5. Drop missing value pada kolom fitur inti
  6. Drop kolom konstan (nilai tunggal di semua baris)
  7. Drop data duplikat
  8. Cek hasil akhir = 24 kolom fitur + 1 kolom label
  9. Stratified split 70:15:15 (random_state=42)

Cleaning log dicetak di setiap tahap (jumlah baris sebelum/sesudah)
supaya transparan & reproducible sesuai poin (2f) proposal.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


BENIGN_PATH = r"C:\Users\Pungkas\OneDrive - Universitas Pembangunan Jaya\KRIPSII\DATASET\BENIGN.csv"          # ganti sesuai lokasi file kamu
SSH_BF_PATH = r"C:\Users\Pungkas\OneDrive - Universitas Pembangunan Jaya\KRIPSII\DATASET\SSH BRUTEFORCE.csv"          # ganti sesuai lokasi file kamu

import os as _os
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
OUTPUT_DIR = _os.path.join(_SCRIPT_DIR, "output")   # selalu di folder yang sama dengan file .py ini
RANDOM_STATE = 42


# 1. LOAD & LABELING
def load_dataset():
    if SINGLE_FILE_PATH:
        df = pd.read_csv(SINGLE_FILE_PATH)
        assert "label" in df.columns, "File tunggal harus sudah punya kolom 'label'"
        print(f"[LOAD] 1 file dimuat, total baris: {len(df):,}")
        return df

    df_benign = pd.read_csv(BENIGN_PATH)
    df_benign["label"] = 0
    df_ssh = pd.read_csv(SSH_BF_PATH)
    df_ssh["label"] = 1

    print(f"[LOAD] benign traffic     : {len(df_benign):,} baris")
    print(f"[LOAD] SSH brute force    : {len(df_ssh):,} baris")

    df = pd.concat([df_benign, df_ssh], ignore_index=True)
    print(f"[LOAD] total gabungan     : {len(df):,} baris")
    return df


# 2. FILTER PROTOCOL == TCP
def filter_tcp(df):
    before = len(df)
    df = df[df["Protocol"].astype(str).str.upper() == "TCP"].copy()
    after = len(df)
    print(f"[FILTER TCP] {before:,} -> {after:,} baris "
          f"({before - after:,} baris non-TCP dibuang)")
    return df


# 3. DROP KOLOM TIDAK RELEVAN / BERPOTENSI DATA LEAKAGE
# Kategori 1: metadata identitas
COLS_IDENTITY = ["No.", "Time", "Source", "Destination", "Info"]

# Kategori 2: metadata frame (frame length DIPERTAHANKAN, lihat catatan di atas)
COLS_FRAME_META = ["frame number", "Frame Time", "Frame Time (Epoch)", "Frame Protocols"]

# Kategori 3: alamat Ethernet/MAC
COLS_ETHERNET = ["Ethernet Source", "Ethernet Destination"]

# Kategori 4: seluruh atribut HTTP (SSH tidak pakai HTTP)
COLS_HTTP = [
    "HTTP Request Method", "HTTP Request URI", "HTTP Request Version",
    "HTTP Full URI", "HTTP Response Code", "HTTP User-Agent",
    "HTTP Content-Length", "HTTP Content Type", "HTTP Cookie",
    "HTTP Host", "HTTP Referer", "HTTP Location",
    "HTTP Authorization", "HTTP Connection",
]

# Kategori 5: DNS, UDP, ICMP (otomatis kosong setelah filter TCP)
COLS_DNS_UDP_ICMP = [
    "DNS Query Name", "DNS Query Type",
    "UDP Source Port", "UDP Destination Port", "UDP Length", "UDP Checksum",
    "ICMP Type", "ICMP Checksum",
]

COLS_TO_DROP = COLS_IDENTITY + COLS_FRAME_META + COLS_ETHERNET + COLS_HTTP + COLS_DNS_UDP_ICMP


def drop_irrelevant_columns(df):
    existing = [c for c in COLS_TO_DROP if c in df.columns]
    missing = [c for c in COLS_TO_DROP if c not in df.columns]
    if missing:
        print(f"[DROP KOLOM] catatan: {len(missing)} kolom di daftar drop "
              f"tidak ditemukan di file (dilewati): {missing}")
    df = df.drop(columns=existing)
    print(f"[DROP KOLOM] {len(existing)} kolom dibuang, sisa {df.shape[1]} kolom")
    return df

# 4. HAPUS MISSING VALUE PADA KOLOM FITUR INTI
CORE_FEATURE_COLS = [
    "Protocol", "Length", "frame length",
    "IP Source", "IP Destination", "IP Length", "IP TTL", "IP Flags",
    "IP Fragment Offset", "IP Protocol", "IP Version", "IP DSCP Field", "IP Checksum",
    "TCP Source Port", "TCP Destination Port", "TCP Length",
    "TCP Sequence Number", "TCP Acknowledgment Number", "TCP Flags",
    "TCP SYN Flag", "TCP ACK Flag", "TCP FIN Flag", "TCP RST Flag",
    "TCP Window Size", "TCP Checksum", "TCP Stream",
    "label",
]


def drop_missing_values(df):
    cols = [c for c in CORE_FEATURE_COLS if c in df.columns]
    before = len(df)
    df = df.dropna(subset=cols)
    after = len(df)
    print(f"[MISSING VALUE] {before:,} -> {after:,} baris "
          f"({before - after:,} baris dengan missing value dibuang)")
    return df


# 5. HAPUS KOLOM KONSTAN
def drop_constant_columns(df):
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    if constant_cols:
        print(f"[KOLOM KONSTAN] dibuang: {constant_cols}")
    df = df.drop(columns=constant_cols)
    print(f"[KOLOM KONSTAN] sisa {df.shape[1]} kolom")
    return df


# 6. HAPUS DATA DUPLIKAT
def drop_duplicates(df):
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"[DUPLIKAT] {before:,} -> {after:,} baris "
          f"({before - after:,} baris duplikat dibuang)")
    return df


# 7. STRATIFIED SPLIT 70:15:15
def stratified_split(df):
    train, temp = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=RANDOM_STATE
    )
    val, test = train_test_split(
        temp, test_size=0.50, stratify=temp["label"], random_state=RANDOM_STATE
    )
    print(f"[SPLIT] train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")
    for name, part in [("train", train), ("val", val), ("test", test)]:
        dist = part["label"].value_counts(normalize=True).round(4).to_dict()
        print(f"        distribusi label {name}: {dist}")
    return train, val, test


# MAIN
def main():
    df = load_dataset()
    df = filter_tcp(df)
    df = drop_irrelevant_columns(df)
    df = drop_missing_values(df)
    df = drop_constant_columns(df)
    df = drop_duplicates(df)

    print(f"\n[FINAL] jumlah kolom: {df.shape[1]} "
          f"(target: 24 fitur + 1 label = 25)")
    print(f"[FINAL] kolom yang tersisa: {list(df.columns)}")
    print(f"[FINAL] distribusi label:\n{df['label'].value_counts()}")

    train, val, test = stratified_split(df)

    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train.to_csv(f"{OUTPUT_DIR}/train.csv", index=False)
    val.to_csv(f"{OUTPUT_DIR}/val.csv", index=False)
    test.to_csv(f"{OUTPUT_DIR}/test.csv", index=False)
    print(f"\n[SAVE] train/val/test disimpan di folder '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()
