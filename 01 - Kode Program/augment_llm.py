"""
Alur:
  1. Load train_encoded_unscaled.csv (hasil normalize_encode.py)
  2. Ambil sample baris SSH brute force asli sebagai contoh untuk prompt
  3. Panggil Groq API berulang kali sampai jumlah data sintetis tercapai
     (rasio 50% dari jumlah SSH brute force di train, sesuai proposal)
  4. Parse output CSV mentah dari LLM
  5. Validasi 8 aspek sesuai Tabel 3.2.2.1:
       - Kesesuaian skema (jumlah & nama kolom)
       - Tipe data (semua numerik)
       - Rentang nilai (tidak melebihi data asli ±5%)
       - Distribusi fitur (tidak menyimpang >2 std dev)
       - Korelasi antarfitur (Pearson, dibandingkan visual/manual)
       - Duplikasi (tidak ada baris identik dgn data asli)
       - Label (harus semua 1)
       - Separabilitas (classifier akurasi <= 70%)
  6. Simpan:
       - train_S3.csv        -> train asli (scaled) + sintetis tervalidasi (di-transform pakai scaler yg sama)
       - synthetic_for_S4.csv -> data sintetis (unscaled + scaled) khusus buat threshold calibration Isolation Forest

Cara pakai:
  python augment_llm.py
"""

import os as _os
import time
import io
import json
import numpy as np
import pandas as pd
import joblib
from dotenv import load_dotenv
from groq import Groq
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# KONFIGURASI
_SCRIPT_DIR = _os.path.dirname(_os.path.abspath(__file__))
ENCODED_DIR = _os.path.join(_SCRIPT_DIR, "output", "encoded")
OUTPUT_DIR = _os.path.join(_SCRIPT_DIR, "output", "augmented")

LABEL_COL = "label"
AUGMENT_RATIO = 0.5          # 50% dari jumlah SSH BF di train
ROWS_PER_API_CALL = 100      # jumlah baris diminta per panggilan API
MODEL_NAME = "openai/gpt-oss-20b"   
TEMPERATURE = 0.8
MAX_TOKENS = 4096
RANDOM_STATE = 42

# Toleransi validasi (sesuai Tabel 3.2.2.1)
RANGE_TOLERANCE = 0.05       # ±5%
STD_DEV_THRESHOLD = 2        # distribusi tidak boleh menyimpang > 2 std dev
MAX_SEPARABILITY_ACC = 0.70  # classifier pembeda asli-vs-sintetis harus <= 70%

load_dotenv()
API_KEY = _os.getenv("GROQ_API_KEY")


# HELPER: SIMPAN FILE DENGAN RETRY (ANTISIPASI ONEDRIVE LOCK)
def robust_to_csv(df, path, max_retries=8, wait_seconds=3, **kwargs):
    """Simpan CSV dengan retry kalau kena PermissionError (OneDrive lock).
    Kalau semua retry gagal, simpan ke nama file alternatif biar data GAK HILANG."""
    for i in range(max_retries):
        try:
            df.to_csv(path, **kwargs)
            return True
        except PermissionError:
            if i < max_retries - 1:
                print(f"[SAVE] '{path}' kena lock (percobaan {i+1}/{max_retries}), "
                      f"nunggu {wait_seconds} detik...")
                time.sleep(wait_seconds)
    fallback_path = path.replace(".csv", f"_FALLBACK_{int(time.time())}.csv")
    print(f"[SAVE] GAGAL total simpan ke '{path}' setelah {max_retries}x coba. "
          f"Nyimpen ke nama alternatif: '{fallback_path}'")
    df.to_csv(fallback_path, **kwargs)
    return False


def robust_json_dump(data, path, max_retries=8, wait_seconds=3, **kwargs):
    for i in range(max_retries):
        try:
            with open(path, "w") as f:
                json.dump(data, f, **kwargs)
            return True
        except PermissionError:
            if i < max_retries - 1:
                print(f"[SAVE] '{path}' kena lock (percobaan {i+1}/{max_retries}), "
                      f"nunggu {wait_seconds} detik...")
                time.sleep(wait_seconds)
    fallback_path = path.replace(".json", f"_FALLBACK_{int(time.time())}.json")
    print(f"[SAVE] GAGAL total simpan ke '{path}'. Nyimpen ke nama alternatif: '{fallback_path}'")
    with open(fallback_path, "w") as f:
        json.dump(data, f, **kwargs)
    return False

# 1. LOAD DATA ACUAN
def load_reference_data():
    train_unscaled = pd.read_csv(f"{ENCODED_DIR}/train_encoded_unscaled.csv")
    train_scaled = pd.read_csv(f"{ENCODED_DIR}/train_encoded.csv")
    scaler = joblib.load(f"{ENCODED_DIR}/scaler.joblib")

    ssh_bf = train_unscaled[train_unscaled[LABEL_COL] == 1]
    n_target = int(len(ssh_bf) * AUGMENT_RATIO)

    print(f"[LOAD] train unscaled: {len(train_unscaled):,} baris")
    print(f"[LOAD] SSH brute force asli di train: {len(ssh_bf):,} baris")
    print(f"[LOAD] target data sintetis LOLOS VALIDASI (rasio {AUGMENT_RATIO:.0%}): {n_target:,} baris "
          f"(raw yang di-generate bakal lebih banyak dari ini, karena sebagian pasti dibuang pas validasi)")

    return train_unscaled, train_scaled, scaler, ssh_bf, n_target

# 2. BANGUN PROMPT
def build_prompt(columns, example_rows, n_rows):
    example_csv = "\n".join(
        ",".join(str(v) for v in row) for row in example_rows
    )
    col_list = ",".join(columns)

    prompt = f"""You are a cybersecurity data augmentation assistant.
Generate {n_rows} synthetic SSH brute force network traffic rows for a machine learning dataset.
The dataset has already been label-encoded, so every generated value must be numeric.

TASK:
Create synthetic rows that represent SSH brute force attack traffic only.

IMPORTANT OUTPUT RULES:
- Output ONLY raw CSV rows.
- Do NOT include explanations.
- Do NOT include markdown.
- Do NOT include ```csv.
- Do NOT include column headers.
- Do NOT generate benign traffic.
- Keep the exact same column order and number of columns ({len(columns)} columns).
- All values must be numeric.
- The label column must always be 1.

DATA CHARACTERISTIC RULES:
- Maintain similar patterns to the example SSH brute force rows.
- Preserve realistic network traffic characteristics.
- Generate variations within reasonable ranges.
- Do not create extreme values or text strings.
- TCP Destination Port must always be 22 (SSH service port).
- Generated rows must remain consistent with SSH brute force attack patterns.

Columns:
{col_list}

Example SSH brute force rows:
{example_csv}
"""
    return prompt


def call_groq(client, prompt):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        reasoning_effort="medium", 
        reasoning_format="hidden", 
    )
    return response.choices[0].message.content


def compute_sanity_bounds(ssh_bf, feature_cols, margin_ratio=0.5):
    """Rentang 'akal sehat' per kolom dari data asli, dengan margin LEBAR (default 50%)
    - ini BUKAN validasi ketat Tabel 3.2.2.1 (yang ±5%, dicek belakangan), ini cuma
    jaring pengaman biar nilai yang JELAS gila (misal harusnya 0/1 tapi jadi 999999)
    kebuang secepat mungkin, sebelum ngerusak statistik & buang-buang kuota API."""
    bounds = {}
    for col in feature_cols:
        real_min, real_max = ssh_bf[col].min(), ssh_bf[col].max()
        span = real_max - real_min
        if span == 0: 
            margin = max(abs(real_min) * margin_ratio, 1)
        else:
            margin = span * margin_ratio
        bounds[col] = (real_min - margin, real_max + margin)
    return bounds


def parse_csv_output(raw_text, columns, sanity_bounds=None, label_col="label"):
    import re
    raw_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)
    raw_text = re.sub(r"<reasoning>.*?</reasoning>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)

    lines = [l.strip() for l in raw_text.strip().splitlines() if l.strip()]
    lines = [l for l in lines if not l.startswith("```")]

    rows = []
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(columns):
            continue  
        rows.append(parts)

    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(rows, columns=columns)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna()  

    # SANITY CHECK: buang baris yang nilainya JELAS gila (di luar rentang akal sehat lebar),
    # sebelum dihitung sebagai "valid" - ini nyegah baris sampah ngerusak statistik nanti
    if sanity_bounds and len(df) > 0:
        keep = pd.Series(True, index=df.index)
        for col, (lo, hi) in sanity_bounds.items():
            if col in df.columns:
                keep &= df[col].between(lo, hi)
        df = df[keep]

    return df


def quick_estimate_valid_count(df_pool, ssh_bf, train_unscaled, feature_cols):
    """Estimasi cepat berapa baris yang bakal lolos filter ketat (±5% + dedup),
    dipakai buat nentuin kapan generate harus berhenti (targetnya hasil VALID,
    bukan raw mentah)."""
    if len(df_pool) == 0:
        return 0
    keep_mask = pd.Series(True, index=df_pool.index)
    for col in feature_cols:
        real_min, real_max = ssh_bf[col].min(), ssh_bf[col].max()
        margin = (real_max - real_min) * RANGE_TOLERANCE
        lo, hi = real_min - margin, real_max + margin
        keep_mask &= df_pool[col].between(lo, hi)
    df_kept = df_pool[keep_mask]
    dup_mask = df_kept.merge(train_unscaled, how="left", indicator=True)["_merge"] == "both"
    df_kept = df_kept[~dup_mask.values]
    df_kept = df_kept.drop_duplicates()
    return len(df_kept)


def generate_synthetic_data(train_unscaled, ssh_bf, n_target_valid):
    """n_target_valid = target jumlah baris yang HARUS LOLOS validasi ketat di akhir
    (bukan raw). Loop terus generate sampai estimasi valid-nya nyampe target ini,
    otomatis kompensasi rasio yang kebuang pas validasi."""
    if not API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY tidak ditemukan. Pastikan file .env ada di folder ini "
            "dan berisi baris: GROQ_API_KEY=gsk_xxxxx"
        )

    client = Groq(api_key=API_KEY)
    columns = list(train_unscaled.columns)
    feature_cols = [c for c in columns if c != LABEL_COL]
    sanity_bounds = compute_sanity_bounds(ssh_bf, feature_cols, margin_ratio=0.5)
    print(f"[SANITY] rentang akal sehat dihitung dari data asli (margin ±50%), "
          f"dipakai buat filter baris sampah sedini mungkin")

    batch_dir = f"{OUTPUT_DIR}/batches"
    _os.makedirs(batch_dir, exist_ok=True)

    all_synthetic = []
    total_collected_raw = 0

    # resume: scan SEMUA file batch yang udah ada di folder (bukan 1 file checkpoint tunggal)
    existing_batches = sorted(_os.listdir(batch_dir)) if _os.path.exists(batch_dir) else []
    existing_batches = [f for f in existing_batches if f.endswith(".csv")]
    if existing_batches:
        for fname in existing_batches:
            try:
                df_old = pd.read_csv(f"{batch_dir}/{fname}")
                if list(df_old.columns) == columns and len(df_old) > 0:
                    all_synthetic.append(df_old)
                    total_collected_raw += len(df_old)
            except Exception:
                pass  
        print(f"[RESUME] ditemukan {len(existing_batches)} file batch sebelumnya, "
              f"total {total_collected_raw} baris mentah. Melanjutkan dari sini, bukan mulai dari 0.")

    current_pool = pd.concat(all_synthetic, ignore_index=True) if all_synthetic else pd.DataFrame(columns=columns)
    estimated_valid = quick_estimate_valid_count(current_pool, ssh_bf, train_unscaled, feature_cols)
    print(f"[ESTIMASI] Dari {total_collected_raw} baris mentah yang ada, "
          f"perkiraan {estimated_valid} bakal lolos validasi ketat (target: {n_target_valid})")

    attempt = 0
    max_attempts = int(np.ceil(n_target_valid / max(ROWS_PER_API_CALL * 0.3, 1))) * 4 + 1

    while estimated_valid < n_target_valid and attempt < max_attempts:
        attempt += 1
        n_request = ROWS_PER_API_CALL 

        example_sample = ssh_bf.sample(
            n=min(5, len(ssh_bf)), random_state=RANDOM_STATE + attempt
        ).values.tolist()
        prompt = build_prompt(columns, example_sample, n_request)

        try:
            raw_output = call_groq(client, prompt)
        except Exception as e:
            err_str = str(e)
            if "tokens per day" in err_str.lower() or "TPD" in err_str:
                print(f"\n[API] Limit HARIAN tercapai (bukan per-menit). Ini gak akan pulih "
                      f"dalam hitungan menit, jadi proses dihentikan sekarang.")
                print(f"[API] Detail: {err_str}")
                print(f"[API] Progress tersimpan: {total_collected_raw} baris mentah "
                      f"(~{estimated_valid} estimasi lolos), di {len(all_synthetic)} file batch total. "
                      f"Lanjutkan besok (limit reset per hari) atau setelah upgrade tier.")
                break
            print(f"[API] percobaan {attempt} gagal: {e}. Retry dalam 5 detik...")
            time.sleep(5)
            continue

        df_batch = parse_csv_output(raw_output, columns, sanity_bounds=sanity_bounds, label_col=LABEL_COL)
        n_valid_format = len(df_batch)

        if n_valid_format > 0:
            all_synthetic.append(df_batch)
            total_collected_raw += n_valid_format
            batch_fname = f"{batch_dir}/batch_{int(time.time()*1000)}_a{attempt}.csv"
            robust_to_csv(df_batch, batch_fname, index=False)

        if attempt % 5 == 0 or n_valid_format == 0:
            current_pool = pd.concat(all_synthetic, ignore_index=True)
            estimated_valid = quick_estimate_valid_count(current_pool, ssh_bf, train_unscaled, feature_cols)

        print(f"[API] percobaan {attempt}: diminta {n_request}, format valid {n_valid_format}, "
              f"raw total {total_collected_raw}, ~estimasi lolos {estimated_valid}/{n_target_valid}")

        time.sleep(1) 

    if not all_synthetic:
        raise RuntimeError("Tidak ada data sintetis yang berhasil di-generate. Cek API key / koneksi.")

    result = pd.concat(all_synthetic, ignore_index=True)

    print(f"[API] SELESAI: {len(result):,} baris mentah terkumpul "
          f"(~estimasi {estimated_valid:,} lolos, target valid {n_target_valid:,})")
    if estimated_valid < n_target_valid:
        print(f"[API] CATATAN: target belum tercapai. Data yang sudah terkumpul tetap dipakai & divalidasi. "
              f"Semua batch tersimpan terpisah di folder '{batch_dir}/' - run lagi nanti buat nambah lebih banyak.")
    return result

    print(f"[API] SELESAI: {len(result):,} baris sintetis terkumpul (target {n_target:,})")
    if len(result) < n_target:
        print(f"[API] CATATAN: target belum tercapai ({len(result):,}/{n_target:,}). "
              f"Data yang sudah terkumpul tetap dipakai & divalidasi. Semua batch tersimpan "
              f"terpisah di folder '{batch_dir}/' - run lagi nanti buat nambah lebih banyak.")
    return result

# 4. VALIDASI 
def validate_synthetic(df_synth, train_unscaled, ssh_bf):
    report = {}
    columns = list(train_unscaled.columns)

    # (1) Kesesuaian skema
    schema_ok = list(df_synth.columns) == columns
    report["1_kesesuaian_skema"] = schema_ok
    print(f"[VALIDASI 1] Kesesuaian skema: {'LOLOS' if schema_ok else 'GAGAL'}")

    # (2) Tipe data numerik
    dtype_ok = all(pd.api.types.is_numeric_dtype(df_synth[c]) for c in columns)
    report["2_tipe_data"] = dtype_ok
    print(f"[VALIDASI 2] Tipe data numerik: {'LOLOS' if dtype_ok else 'GAGAL'}")

    # (3) Rentang nilai (±5% dari rentang data asli)
    range_violations = []
    feature_cols = [c for c in columns if c != LABEL_COL]
    for col in feature_cols:
        real_min, real_max = ssh_bf[col].min(), ssh_bf[col].max()
        margin = (real_max - real_min) * RANGE_TOLERANCE
        lo, hi = real_min - margin, real_max + margin
        out_of_range = ((df_synth[col] < lo) | (df_synth[col] > hi)).sum()
        if out_of_range > 0:
            range_violations.append((col, out_of_range))
    report["3_rentang_nilai_violations"] = range_violations
    print(f"[VALIDASI 3] Rentang nilai: {len(range_violations)} kolom ada pelanggaran "
          f"{'(LOLOS jika 0)' if range_violations else '- LOLOS'}")
    if range_violations:
        for col, cnt in range_violations:
            print(f"    - {col}: {cnt} baris di luar rentang ±5%")

    # (4) Distribusi fitur (tidak menyimpang > 2 std dev dari mean data asli)
    dist_violations = []
    for col in feature_cols:
        real_mean, real_std = ssh_bf[col].mean(), ssh_bf[col].std()
        if real_std == 0:
            continue
        synth_mean = df_synth[col].mean()
        z = abs(synth_mean - real_mean) / real_std
        if z > STD_DEV_THRESHOLD:
            dist_violations.append((col, round(z, 2)))
    report["4_distribusi_violations"] = dist_violations
    print(f"[VALIDASI 4] Distribusi fitur: {len(dist_violations)} kolom menyimpang > {STD_DEV_THRESHOLD} std dev")
    if dist_violations:
        for col, z in dist_violations:
            print(f"    - {col}: z-score={z}")

    # (5) Korelasi antarfitur (Pearson, dibandingkan matriks korelasi)
    corr_real = ssh_bf[feature_cols].corr(numeric_only=True)
    corr_synth = df_synth[feature_cols].corr(numeric_only=True)
    corr_diff = (corr_real - corr_synth).abs().mean().mean()
    report["5_korelasi_diff_rata2"] = round(corr_diff, 4)
    print(f"[VALIDASI 5] Selisih rata-rata korelasi antarfitur: {corr_diff:.4f} "
          f"(makin kecil makin mirip data asli)")

    # (6) Duplikasi terhadap data training asli
    merged = pd.merge(df_synth, train_unscaled.drop(columns=[]), how="inner")
    n_duplicates = len(merged)
    report["6_duplikasi"] = n_duplicates
    print(f"[VALIDASI 6] Duplikasi dengan data training asli: {n_duplicates} baris "
          f"{'- LOLOS' if n_duplicates == 0 else '(sebaiknya dibuang)'}")

    # (7) Label harus semua 1
    label_ok = (df_synth[LABEL_COL] == 1).all()
    report["7_label"] = bool(label_ok)
    print(f"[VALIDASI 7] Semua label = 1: {'LOLOS' if label_ok else 'GAGAL'}")

    # (8) Separabilitas: classifier sederhana bedain asli vs sintetis
    real_sample = ssh_bf[feature_cols].sample(
        n=min(len(ssh_bf), len(df_synth) * 3), random_state=RANDOM_STATE
    )
    combo_X = pd.concat([real_sample, df_synth[feature_cols]], ignore_index=True)
    combo_y = np.array([0] * len(real_sample) + [1] * len(df_synth))

    X_tr, X_te, y_tr, y_te = train_test_split(
        combo_X, combo_y, test_size=0.3, stratify=combo_y, random_state=RANDOM_STATE
    )
    clf = DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)
    clf.fit(X_tr, y_tr)
    sep_acc = accuracy_score(y_te, clf.predict(X_te))
    report["8_separabilitas_acc"] = round(sep_acc, 4)
    sep_ok = sep_acc <= MAX_SEPARABILITY_ACC
    print(f"[VALIDASI 8] Separabilitas (classifier asli vs sintetis): akurasi={sep_acc:.4f} "
          f"{'- LOLOS (<=0.70)' if sep_ok else '- GAGAL (>0.70, data sintetis terlalu mudah dibedakan)'}")

    # Keputusan akhir: baris yang lolos rentang nilai (kriteria paling ketat & per-baris)
    keep_mask = pd.Series(True, index=df_synth.index)
    for col in feature_cols:
        real_min, real_max = ssh_bf[col].min(), ssh_bf[col].max()
        margin = (real_max - real_min) * RANGE_TOLERANCE
        lo, hi = real_min - margin, real_max + margin
        keep_mask &= df_synth[col].between(lo, hi)

    # buang duplikat exact dengan data asli
    dup_mask = df_synth.merge(
        train_unscaled, how="left", indicator=True
    )["_merge"] == "both"
    keep_mask &= ~dup_mask.values

    df_valid = df_synth[keep_mask].reset_index(drop=True)


    n_before_internal_dedup = len(df_valid)
    df_valid = df_valid.drop_duplicates().reset_index(drop=True)
    n_internal_duplicates = n_before_internal_dedup - len(df_valid)
    report["9_duplikasi_antar_sintetis"] = n_internal_duplicates
    print(f"[VALIDASI 9] Duplikasi antar-baris sintetis sendiri (lintas batch): "
          f"{n_internal_duplicates} baris dibuang")
    print(f"\n[VALIDASI] {len(df_synth)} baris digenerate -> {len(df_valid)} baris LOLOS validasi "
          f"({len(df_synth) - len(df_valid)} dibuang)")

    # RE-CHECK KHUSUS UNTUK DATA YANG BENERAN LOLOS (df_valid)
    # Angka VALIDASI 4, 5, 8 di atas dihitung dari data MENTAH (sebelum difilter).
    # Ini re-hitung ulang metrik yang sama tapi dari df_valid, karena df_valid
    # inilah yang beneran kepake di train_S3.csv 
    if len(df_valid) > 0:
        print(f"\n[RE-CHECK] Menghitung ulang metrik khusus untuk {len(df_valid)} baris final...")

        # distribusi (ulang, dari df_valid)
        dist_violations_final = []
        for col in feature_cols:
            real_mean, real_std = ssh_bf[col].mean(), ssh_bf[col].std()
            if real_std == 0:
                continue
            synth_mean = df_valid[col].mean()
            z = abs(synth_mean - real_mean) / real_std
            if z > STD_DEV_THRESHOLD:
                dist_violations_final.append((col, round(z, 2)))
        report["4b_distribusi_violations_FINAL"] = dist_violations_final
        print(f"[RE-CHECK 4] Distribusi (data final): {len(dist_violations_final)} kolom menyimpang > {STD_DEV_THRESHOLD} std dev")
        if dist_violations_final:
            for col, z in dist_violations_final:
                print(f"    - {col}: z-score={z}")

        # korelasi (ulang, dari df_valid)
        corr_synth_final = df_valid[feature_cols].corr(numeric_only=True)
        corr_diff_final = (corr_real - corr_synth_final).abs().mean().mean()
        report["5b_korelasi_diff_rata2_FINAL"] = round(corr_diff_final, 4)
        print(f"[RE-CHECK 5] Selisih korelasi (data final): {corr_diff_final:.4f}")

        # separabilitas (ulang, dari df_valid)
        real_sample_final = ssh_bf[feature_cols].sample(
            n=min(len(ssh_bf), len(df_valid) * 3), random_state=RANDOM_STATE
        )
        combo_X_final = pd.concat([real_sample_final, df_valid[feature_cols]], ignore_index=True)
        combo_y_final = np.array([0] * len(real_sample_final) + [1] * len(df_valid))

        X_tr_f, X_te_f, y_tr_f, y_te_f = train_test_split(
            combo_X_final, combo_y_final, test_size=0.3, stratify=combo_y_final, random_state=RANDOM_STATE
        )
        clf_final = DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)
        clf_final.fit(X_tr_f, y_tr_f)
        sep_acc_final = accuracy_score(y_te_f, clf_final.predict(X_te_f))
        report["8b_separabilitas_acc_FINAL"] = round(sep_acc_final, 4)
        sep_ok_final = sep_acc_final <= MAX_SEPARABILITY_ACC
        print(f"[RE-CHECK 8] Separabilitas (data final): akurasi={sep_acc_final:.4f} "
              f"{'- LOLOS (<=0.70)' if sep_ok_final else '- GAGAL (>0.70)'}")

        # feature importance: kolom mana yang PALING gampang dipakai classifier
        # buat bedain data asli vs sintetis - ini diagnostik, bukan cuma angka akhir
        importances = pd.Series(clf_final.feature_importances_, index=feature_cols)
        importances = importances.sort_values(ascending=False)
        top_importance = importances.head(8)
        report["8c_top_kolom_pembeda"] = {k: round(v, 4) for k, v in top_importance.items() if v > 0}
        print(f"[RE-CHECK 8b] Kolom yang paling gampang bedain asli vs sintetis (feature importance):")
        for col, imp in top_importance.items():
            if imp > 0:
                real_mean_c, synth_mean_c = ssh_bf[col].mean(), df_valid[col].mean()
                print(f"    - {col}: importance={imp:.4f}  (mean asli={real_mean_c:.2f}, mean sintetis={synth_mean_c:.2f})")

    return df_valid, report

# MAIN
def main():
    train_unscaled, train_scaled, scaler, ssh_bf, n_target = load_reference_data()

    print("\n[GENERATE] Mulai augmentasi via Groq API...")
    df_synth_raw = generate_synthetic_data(train_unscaled, ssh_bf, n_target)

    robust_to_csv(df_synth_raw, f"{OUTPUT_DIR}/_raw_before_validation_backup.csv", index=False)
    print(f"[SAVE] backup data mentah (sebelum validasi) tersimpan: {len(df_synth_raw)} baris")

    print("\n[VALIDATE] Menjalankan validasi Tabel 3.2.2.1...")
    df_synth_valid, report = validate_synthetic(df_synth_raw, train_unscaled, ssh_bf)

    if len(df_synth_valid) == 0:
        raise RuntimeError("Semua data sintetis gagal validasi. Cek report & prompt.")

    feature_cols = [c for c in train_unscaled.columns if c != LABEL_COL]

    # transform data sintetis pakai scaler yang SAMA (fit di train asli, bukan fit ulang)
    df_synth_scaled = df_synth_valid.copy()
    df_synth_scaled[feature_cols] = scaler.transform(df_synth_valid[feature_cols])

    _os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Skenario S3: Random Forest + data sintetis, digabung ke training ---
    train_s3 = pd.concat([train_scaled, df_synth_scaled], ignore_index=True)
    robust_to_csv(train_s3, f"{OUTPUT_DIR}/train_S3.csv", index=False)
    print(f"\n[SAVE] train_S3.csv: {len(train_scaled):,} asli + {len(df_synth_scaled):,} sintetis "
          f"= {len(train_s3):,} baris (dipakai Random Forest skenario S3)")

    # Skenario S4: Isolation Forest, data sintetis TERPISAH untuk threshold calibration ---
    robust_to_csv(df_synth_valid, f"{OUTPUT_DIR}/synthetic_for_S4_unscaled.csv", index=False)
    robust_to_csv(df_synth_scaled, f"{OUTPUT_DIR}/synthetic_for_S4_scaled.csv", index=False)
    print(f"[SAVE] synthetic_for_S4_*.csv: {len(df_synth_scaled):,} baris "
          f"(dipakai untuk threshold calibration Isolation Forest, TIDAK digabung ke training)")

    robust_json_dump(report, f"{OUTPUT_DIR}/validation_report.json", indent=2, default=str)
    print(f"[SAVE] validation_report.json disimpan")
    print(f"[INFO] Semua file batch mentah tetap disimpan di '{OUTPUT_DIR}/batches/'")


if __name__ == "__main__":
    main()