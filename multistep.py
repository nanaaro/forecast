import logging
import time
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.svm import SVR
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_percentage_error

# ──────────────────────────────────────────────
# Konfigurasi
# ──────────────────────────────────────────────
DATA_DIR   = Path("data")
FIG_DIR    = Path("figures") 

TRAIN_FILE   = DATA_DIR / "Train Features.csv"
TEST_FILE    = DATA_DIR / "Test Features.csv"
SCALER_FILE  = DATA_DIR / "scaler_params.csv"
TRAIN_RAW    = DATA_DIR / "data training.csv"
TEST_RAW     = DATA_DIR / "data testing.csv"

MODELS_OUT  = DATA_DIR / "svr_models_multistep.pkl"
SCALERS_OUT = DATA_DIR / "scalers_y_multistep.pkl"

FIG_MAPE     = FIG_DIR / "multistep_mape.png"
FIG_FORECAST = FIG_DIR / "multistep_forecast.png"

TARGET   = "Close"
HORIZONS = 5
N_SPLITS = 5

GS_SPACE = {
    "C"      : [0.01, 0.1, 1, 10, 100],
    "epsilon": [0.01, 0.1, 1, 10, 100],
    "gamma"  : [0.01, 0.1, 1, 10, 100],
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════

def load_data() -> tuple:
    for f in [TRAIN_FILE, TEST_FILE, SCALER_FILE, TRAIN_RAW, TEST_RAW]:
        if not f.exists():
            raise FileNotFoundError(f"{f} tidak ditemukan.")

    train_feat   = pd.read_csv(TRAIN_FILE, index_col="Date", parse_dates=True)
    test_feat    = pd.read_csv(TEST_FILE,  index_col="Date", parse_dates=True)
    feature_cols = [c for c in train_feat.columns if c != TARGET]

    X_train = train_feat[feature_cols].values
    X_test  = test_feat[feature_cols].values

    close_train = pd.read_csv(TRAIN_RAW, index_col="Date", parse_dates=True)[TARGET]
    close_test  = pd.read_csv(TEST_RAW,  index_col="Date", parse_dates=True)[TARGET]
    close_all   = pd.concat([close_train, close_test])

    scaler_df = pd.read_csv(SCALER_FILE)

    print("\n" + "="*55)
    print("  LOAD DATA  (Multistep)")
    print("="*55)
    print(f"  Fitur   : {feature_cols}")
    print(f"  Train   : {len(train_feat)} sampel")
    print(f"  Test    : {len(test_feat)} sampel")
    print(f"  Horizon : t+1 s/d t+{HORIZONS}")

    return (X_train, X_test,
            train_feat.index, test_feat.index,
            close_all, scaler_df, feature_cols)


# ══════════════════════════════════════════════
# 2. BUAT TARGET PER HORIZON
# ══════════════════════════════════════════════

def make_targets(
    close_all: pd.Series,
    train_index: pd.DatetimeIndex,
    test_index: pd.DatetimeIndex,
    h: int,
) -> tuple:
    shifted = close_all.shift(-h)
    y_train = shifted.loc[train_index].dropna().values
    y_test  = shifted.loc[test_index].dropna().values
    return y_train, y_test


# ══════════════════════════════════════════════
# 3. GRID SEARCH SATU HORIZON (MAPE-based)
# ══════════════════════════════════════════════

def grid_search_one_horizon(
    X_train: np.ndarray,
    y_train_raw: np.ndarray,
    y_train_norm: np.ndarray,
    scaler_y: MinMaxScaler,
) -> tuple:
    tscv      = TimeSeriesSplit(n_splits=N_SPLITS)
    best_mape = np.inf
    best_params = {}

    for C, eps, gam in product(
            GS_SPACE["C"], GS_SPACE["epsilon"], GS_SPACE["gamma"]):

        fold_mapes = []
        for tr_idx, val_idx in tscv.split(X_train):
            m = SVR(kernel="rbf", C=C, epsilon=eps, gamma=gam)
            m.fit(X_train[tr_idx], y_train_norm[tr_idx])

            # Inverse transform ke skala asli untuk hitung MAPE
            y_val_pred = scaler_y.inverse_transform(
                m.predict(X_train[val_idx]).reshape(-1, 1)
            ).ravel()
            y_val_true = y_train_raw[val_idx]

            fold_mapes.append(
                mean_absolute_percentage_error(y_val_true, y_val_pred)
            )

        avg_mape = np.mean(fold_mapes)
        if avg_mape < best_mape:
            best_mape   = avg_mape
            best_params = {"C": C, "epsilon": eps, "gamma": gam}

    return best_params, best_mape


# ══════════════════════════════════════════════
# 4. TRAIN SEMUA HORIZON
# ══════════════════════════════════════════════

def train_all_horizons(
    X_train: np.ndarray,
    X_test: np.ndarray,
    train_index: pd.DatetimeIndex,
    test_index: pd.DatetimeIndex,
    close_all: pd.Series,
) -> tuple:
    total_combos = (len(GS_SPACE["C"]) *
                    len(GS_SPACE["epsilon"]) *
                    len(GS_SPACE["gamma"]))

    print("\n" + "="*55)
    print("  DIRECT MULTI-STEP FORECASTING")
    print("="*55)
    print(f"  Grid search : {total_combos} kombinasi x {N_SPLITS} fold"
          f" = {total_combos * N_SPLITS} fits per horizon")
    print(f"  Total fits  : {total_combos * N_SPLITS * HORIZONS}\n")
    print(f"  {'h':>3} | {'C':>6} | {'e':>6} | {'g':>6} | "
          f"{'MAPE CV (%)':>12} | {'MAPE Test (%)':>13}")
    print("  " + "-"*60)

    models       = {}
    scalers_y    = {}
    mape_per_h   = {}
    params_per_h = {}
    start = time.time()

    for h in range(1, HORIZONS + 1):
        y_train_raw, y_test_raw = make_targets(
            close_all, train_index, test_index, h
        )

        n_tr = len(y_train_raw)
        n_te = len(y_test_raw)
        X_tr = X_train[:n_tr]
        X_te = X_test[:n_te]

        # Normalisasi target — fit pada training saja
        scaler_y     = MinMaxScaler()
        y_train_norm = scaler_y.fit_transform(
            y_train_raw.reshape(-1, 1)
        ).ravel()

        # Grid search berbasis MAPE
        best_params, best_mape_cv = grid_search_one_horizon(
            X_tr, y_train_raw, y_train_norm, scaler_y
        )

        # Refit model terbaik pada seluruh data training
        model = SVR(kernel="rbf", **best_params)
        model.fit(X_tr, y_train_norm)
        
        # Evaluasi MAPE pada data test (skala IDR)
        y_pred = scaler_y.inverse_transform(
            model.predict(X_te).reshape(-1, 1)
        ).ravel()
        mape_test = mean_absolute_percentage_error(y_test_raw, y_pred) * 100

        models[h]       = model
        scalers_y[h]    = scaler_y
        mape_per_h[h]   = mape_test
        params_per_h[h] = best_params

        print(f"  t+{h} | {best_params['C']:>6} | {best_params['epsilon']:>6} "
              f"| {best_params['gamma']:>6} | {best_mape_cv*100:>12.4f}% "
              f"| {mape_test:>13.4f}%")

    elapsed = time.time() - start
    print(f"\n  Selesai dalam {elapsed:.1f} detik.")
    return models, scalers_y, mape_per_h, params_per_h


# ══════════════════════════════════════════════
# 5. RINGKASAN MAPE
# ══════════════════════════════════════════════

def print_summary(mape_per_h: dict, params_per_h: dict) -> None:
    print("\n" + "="*55)
    print("  RINGKASAN MAPE PER HORIZON")
    print("="*55)
    print(f"  {'Horizon':>8} | {'MAPE Test (%)':>13} | {'Best Params'}")
    print("  " + "-"*55)
    for h in range(1, HORIZONS + 1):
        p = params_per_h[h]
        print(f"  t+{h:>6} | {mape_per_h[h]:>13.4f}% | "
              f"C={p['C']}, e={p['epsilon']}, g={p['gamma']}")
    avg = np.mean(list(mape_per_h.values()))
    print(f"\n  Rata-rata MAPE : {avg:.4f}%")
    log.info(f"Multistep selesai. Rata-rata MAPE: {avg:.4f}%")


# ══════════════════════════════════════════════
# 6. PREDIKSI MASA DEPAN
# ══════════════════════════════════════════════

def predict_future(
    models: dict,
    scalers_y: dict,
    scaler_df: pd.DataFrame,
    close_all: pd.Series,
) -> list:
    all_raw   = pd.read_csv(TEST_RAW, index_col="Date", parse_dates=True)
    last_high = all_raw["High"].iloc[-1]
    last_low  = all_raw["Low"].iloc[-1]
    last_date = all_raw.index[-1]

    def get_scale(col):
        row = scaler_df[scaler_df["kolom"] == col].iloc[0]
        return row["min_train"], row["max_train"]

    h_min, h_max = get_scale("High")
    l_min, l_max = get_scale("Low")

    high_norm = (last_high - h_min) / (h_max - h_min)
    low_norm  = (last_low  - l_min) / (l_max  - l_min)
    X_future  = np.array([[high_norm, low_norm]])

    future_dates = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1), periods=HORIZONS
    )

    print("\n" + "="*55)
    print("  PREDIKSI 5 HARI KE DEPAN")
    print("="*55)
    print(f"  Tanggal referensi : {last_date.date()}")
    print(f"  High (t)          : {last_high:,.2f}")
    print(f"  Low  (t)          : {last_low:,.2f}\n")
    print(f"  {'Horizon':>8} | {'Tanggal':>12} | {'Close Pred (IDR)':>18}")
    print("  " + "-"*44)

    predictions = []
    for h in range(1, HORIZONS + 1):
        y_scaled = models[h].predict(X_future)
        y_pred   = scalers_y[h].inverse_transform(
            y_scaled.reshape(-1, 1)
        ).ravel()[0]
        tgl = future_dates[h - 1].date()
        predictions.append({"horizon": f"t+{h}", "tanggal": tgl,
                             "close_pred": round(y_pred, 2)})
        print(f"  t+{h:>6} | {str(tgl):>12} | {y_pred:>18,.2f}")

    return predictions, future_dates


# ══════════════════════════════════════════════
# 7. VISUALISASI
# ══════════════════════════════════════════════

def plot_mape(mape_per_h: dict, save_path: Path = FIG_MAPE,
              show: bool = True) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    horizons = list(range(1, HORIZONS + 1))
    mapes    = [mape_per_h[h] for h in horizons]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar([f"t+{h}" for h in horizons], mapes,
                  color="#2563eb", edgecolor="white", width=0.6)
    ax.set_title("MAPE per Horizon — Direct Multi-Step SVR",
                 fontweight="bold", fontsize=11)
    ax.set_xlabel("Horizon Prediksi")
    ax.set_ylabel("MAPE (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, v in zip(bars, mapes):
        ax.text(bar.get_x() + bar.get_width() / 2,
                v + 0.005, f"{v:.3f}%", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    log.info(f"Grafik MAPE disimpan ke {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_forecast(
    predictions: list,
    future_dates,
    close_all: pd.Series,
    save_path: Path = FIG_FORECAST,
    show: bool = True,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    hist_30     = close_all.tail(30)
    pred_values = [p["close_pred"] for p in predictions]
    pred_dt     = pd.to_datetime([p["tanggal"] for p in predictions])

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(hist_30.index, hist_30.values,
            color="#1e3a5f", linewidth=1.5, label="Historis (Close)")
    ax.plot(pred_dt, pred_values,
            color="#e74c3c", linewidth=1.5, linestyle="--",
            marker="o", markersize=6, label="Prediksi 5 Hari")
    ax.plot([hist_30.index[-1], pred_dt[0]],
            [hist_30.values[-1], pred_values[0]],
            color="#e74c3c", linewidth=1, linestyle="--")
    ax.axvline(x=hist_30.index[-1], color="gray",
               linestyle=":", alpha=0.7, label="Batas prediksi")
    ax.set_title("Prediksi Kurs USD/IDR — 5 Hari ke Depan (Direct Multi-Step SVR)",
                 fontweight="bold", fontsize=11)
    ax.set_ylabel("Kurs Close (IDR)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{x:,.0f}")
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    log.info(f"Grafik forecast disimpan ke {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ══════════════════════════════════════════════
# PIPELINE LENGKAP
# ══════════════════════════════════════════════

def run_multistep() -> dict:
    (X_train, X_test, train_index, test_index,
     close_all, scaler_df, feature_cols) = load_data()

    models, scalers_y, mape_per_h, params_per_h = train_all_horizons(
        X_train, X_test, train_index, test_index, close_all
    )

    print_summary(mape_per_h, params_per_h)

    predictions, future_dates = predict_future(
        models, scalers_y, scaler_df, close_all
    )

    plot_mape(mape_per_h)
    plot_forecast(predictions, future_dates, close_all)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(models,    MODELS_OUT)
    joblib.dump(scalers_y, SCALERS_OUT)

    print("\n" + "="*55)
    print("  MULTISTEP SELESAI")
    print("="*55)
    print(f"  {MODELS_OUT.name}")
    print(f"  {SCALERS_OUT.name}")
    print(f"  Rata-rata MAPE : "
          f"{np.mean(list(mape_per_h.values())):.4f}%")

    return {"models": models, "scalers_y": scalers_y,
            "mape_per_h": mape_per_h}


if __name__ == "__main__":
    run_multistep()