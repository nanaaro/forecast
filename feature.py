import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_percentage_error

# ──────────────────────────────────────────────
# Konfigurasi
# ──────────────────────────────────────────────

DATA_DIR     = Path("data")

TRAIN_RAW    = DATA_DIR / "data training.csv"       
TEST_RAW     = DATA_DIR / "data testing.csv"        
TRAIN_OUT    = DATA_DIR / "Train Features.csv"     
TEST_OUT     = DATA_DIR / "Test Features.csv"     
SCALER_OUT   = DATA_DIR / "scaler_params.csv"     

# Parameter PSR (hasil C-C Method dari psr.py)
TAU   = 19    
M_MAX = 4    

# Parameter SVR baseline untuk forward selection
SVR_BASELINE = dict(kernel="rbf", C=1.0, gamma="scale", epsilon=0.1)

TARGET = "Close"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════

def load_raw_splits() -> tuple:
    for f in [TRAIN_RAW, TEST_RAW]:
        if not f.exists():
            raise FileNotFoundError(
                f"{f} tidak ditemukan. "
                "Jalankan preprocessing.py terlebih dahulu."
            )

    train_raw = pd.read_csv(TRAIN_RAW, index_col="Date", parse_dates=True)
    test_raw  = pd.read_csv(TEST_RAW,  index_col="Date", parse_dates=True)

    train_raw = train_raw[["Open", "High", "Low", "Close"]].dropna()
    test_raw  = test_raw[["Open",  "High", "Low", "Close"]].dropna()

    n_train = len(train_raw)

    print("\n" + "="*55)
    print("  LOAD DATA")
    print("="*55)
    print(f"  Training raw : {n_train} baris "
          f"({train_raw.index.min().date()} → {train_raw.index.max().date()})")
    print(f"  Testing raw  : {len(test_raw)} baris "
          f"({test_raw.index.min().date()} → {test_raw.index.max().date()})")

    log.info(f"Data dimuat: train={n_train}, test={len(test_raw)}")
    return train_raw, test_raw, n_train


# ══════════════════════════════════════════════
# 2. BUAT FITUR LAG
# ══════════════════════════════════════════════

def create_lag_features(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    n_train: int,
) -> tuple:
    # Gabung sementara untuk hitung lag lintas batas
    df_full = pd.concat([train_raw, test_raw])

    df_feat = df_full.copy()

    # Close lag PSR — τ_d=TAU, m=M_MAX
    psr_group = []
    for i in range(1, M_MAX + 1):
        col = f"Close_lag_{i * TAU}"
        df_feat[col] = df_feat["Close"].shift(i * TAU)
        psr_group.append(col)

    # OHLC lag-1
    ohlc_list = ["Open", "High", "Low"]
    df_feat["Open"] = df_feat["Open"].shift(1)
    df_feat["High"] = df_feat["High"].shift(1)
    df_feat["Low"]  = df_feat["Low"].shift(1)

    # Drop NaN (hanya dari baris paling awal train, lag terbesar = M_MAX * TAU)
    df_feat.dropna(inplace=True)
    n_dropped = len(df_full) - len(df_feat)

    # Pisah kembali di titik n_train (dikurangi baris yang di-drop dari train)
    n_train_feat = n_train - n_dropped
    train_df = df_feat.iloc[:n_train_feat].copy()
    test_df  = df_feat.iloc[n_train_feat:].copy()

    print("\n" + "="*55)
    print("  FEATURE ENGINEERING")
    print("="*55)
    print(f"  PSR lag group (τ_d={TAU}, m={M_MAX}):")
    for c in psr_group:
        print(f"    {c}")
    print(f"  OHLC lag-1:")
    for c in ohlc_list:
        print(f"    {c}")
    print(f"\n  Baris di-drop (NaN dari lag terbesar={M_MAX*TAU}): {n_dropped}")
    print(f"  Train setelah lag : {len(train_df)} baris")
    print(f"  Test setelah lag  : {len(test_df)} baris")

    log.info(f"Lag features dibuat. train={len(train_df)}, test={len(test_df)}")
    return train_df, test_df, psr_group, ohlc_list


# ══════════════════════════════════════════════
# 3. FORWARD SELECTION
# ══════════════════════════════════════════════

def _evaluate_svr(
    feature_list: list,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    scaler_y: MinMaxScaler,
    y_train: np.ndarray,
    y_test_actual: np.ndarray,
) -> float:

    scaler_X = MinMaxScaler()
    X_train  = scaler_X.fit_transform(train_df[feature_list])
    X_test   = scaler_X.transform(test_df[feature_list])

    model = SVR(**SVR_BASELINE)
    model.fit(X_train, y_train)

    y_pred = scaler_y.inverse_transform(
        model.predict(X_test).reshape(-1, 1)
    ).ravel()

    return mean_absolute_percentage_error(y_test_actual, y_pred) * 100


def forward_selection(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    psr_group: list,
    ohlc_list: list,
) -> tuple:

    scaler_y      = MinMaxScaler()
    y_train       = scaler_y.fit_transform(train_df[[TARGET]]).ravel()
    y_test_actual = test_df[TARGET].values

    # Kandidat: PSR group sebagai satu unit, OHLC sebagai individual
    candidates       = [psr_group] + [[col] for col in ohlc_list]
    candidate_labels = ["PSR_group"] + ohlc_list

    selected_flat   = []
    selected_labels = []
    remaining_idx   = list(range(len(candidates)))
    best_mape       = np.inf
    history         = []

    print("\n" + "="*55)
    print("  FORWARD SELECTION  (SVR Baseline)")
    print("="*55)
    print(f"  Kandidat:")
    for i, (lbl, cand) in enumerate(zip(candidate_labels, candidates)):
        print(f"    [{i+1}] {lbl}: {cand}")
    print(f"  SVR params: {SVR_BASELINE}")

    step = 1
    while remaining_idx:
        print(f"\n── Step {step} ──────────────────────────────")
        step_results = []

        for idx in remaining_idx:
            trial_features = selected_flat + candidates[idx]
            mape = _evaluate_svr(
                trial_features, train_df, test_df,
                scaler_y, y_train, y_test_actual,
            )
            step_results.append((idx, mape))
            print(f"  Coba '{candidate_labels[idx]}' → MAPE: {mape:.4f}%")

        step_results.sort(key=lambda x: x[1])
        best_idx, best_step_mape = step_results[0]

        if best_step_mape < best_mape:
            best_mape = best_step_mape
            selected_flat   += candidates[best_idx]
            selected_labels.append(candidate_labels[best_idx])
            remaining_idx.remove(best_idx)

            print(f"\n  ✓ Tambah '{candidate_labels[best_idx]}' "
                  f"→ MAPE: {best_mape:.4f}%")
            print(f"  Fitur terpilih: {selected_labels}")

            history.append({
                "step"           : step,
                "ditambahkan"    : candidate_labels[best_idx],
                "fitur_terpilih" : ", ".join(selected_labels),
                "kolom_aktif"    : ", ".join(selected_flat),
                "mape (%)"       : round(best_mape, 6),
            })
        else:
            print(f"\n  ✗ Tidak ada kandidat yang membaik → berhenti.")
            break

        step += 1

    history_df = pd.DataFrame(history)

    print("\n" + "="*55)
    print("  HASIL FORWARD SELECTION")
    print("="*55)
    print(f"  Fitur terpilih : {selected_labels}")
    print(f"  Kolom aktif    : {selected_flat}")
    print(f"  MAPE baseline  : {best_mape:.4f}%")
    print(f"\n  Riwayat seleksi:")
    print(history_df.to_string(index=False))   # tampil di terminal, tidak disimpan

    log.info(f"Forward selection selesai. Fitur: {selected_labels}, "
             f"MAPE: {best_mape:.4f}%")
    return selected_flat, best_mape


# ══════════════════════════════════════════════
# 4. NORMALISASI 
# ══════════════════════════════════════════════

def normalize_and_save(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    selected_features: list,
) -> tuple:

    cols_to_scale = selected_features + [TARGET]

    # Fit hanya pada training — tidak ada informasi dari test yang bocor
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_df[cols_to_scale])

    train_scaled = train_df[cols_to_scale].copy()
    test_scaled  = test_df[cols_to_scale].copy()

    train_scaled[cols_to_scale] = scaler.transform(train_df[cols_to_scale])
    test_scaled[cols_to_scale]  = scaler.transform(test_df[cols_to_scale])

    print("\n" + "="*55)
    print("  NORMALISASI  (MinMax, fit pada training saja)")
    print("="*55)
    print(f"  Kolom: {cols_to_scale}")
    print(f"\n  {'Kolom':<25} {'Min (train)':>14} {'Max (train)':>14}")
    print("  " + "-"*54)
    for i, col in enumerate(cols_to_scale):
        print(f"  {col:<25} {scaler.data_min_[i]:>14,.2f} "
              f"{scaler.data_max_[i]:>14,.2f}")

    # Simpan scaler params (untuk inverse transform di model.py)
    scaler_df = pd.DataFrame({
        "kolom"     : cols_to_scale,
        "min_train" : scaler.data_min_,
        "max_train" : scaler.data_max_,
    })
    scaler_df.to_csv(SCALER_OUT, index=False)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_scaled.to_csv(TRAIN_OUT)
    test_scaled.to_csv(TEST_OUT)

    print(f"\n  Output tersimpan:")
    print(f"    {TRAIN_OUT.name} → {len(train_scaled)} baris")
    print(f"    {TEST_OUT.name}  → {len(test_scaled)} baris")
    print(f"    {SCALER_OUT.name}")

    log.info("Normalisasi selesai. Output tersimpan.")
    return train_scaled, test_scaled


# ══════════════════════════════════════════════
# PIPELINE LENGKAP
# ══════════════════════════════════════════════

def run_feature_engineering() -> tuple:

    # 1. Load hasil preprocessing
    train_raw, test_raw, n_train = load_raw_splits()

    # 2. Buat lag features (concat sementara untuk handle boundary, pisah kembali)
    train_df, test_df, psr_group, ohlc_list = create_lag_features(
        train_raw, test_raw, n_train
    )

    # 3. Forward selection (menentukan fitur terbaik dengan SVR baseline)
    selected_features, best_mape = forward_selection(
        train_df, test_df, psr_group, ohlc_list
    )

    # 4. Normalisasi + simpan (scaler fit pada training saja)
    train_scaled, test_scaled = normalize_and_save(
        train_df, test_df, selected_features
    )

    print("\n" + "="*55)
    print("  FEATURE ENGINEERING SELESAI")
    print("="*55)
    print(f"  Fitur masuk model : {selected_features}")
    print(f"  MAPE baseline     : {best_mape:.4f}%")
    print(f"  Train Features.csv: {len(train_scaled)} baris")
    print(f"  Test Features.csv : {len(test_scaled)} baris")
    print(f"\n  Lanjut: model.py")

    return train_scaled, test_scaled, selected_features


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════

if __name__ == "__main__":
    run_feature_engineering()