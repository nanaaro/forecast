import logging
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.svm import SVR
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_percentage_error

# ──────────────────────────────────────────────
# Konfigurasi
# ──────────────────────────────────────────────
DATA_DIR  = Path("data")

FIG_DIR   = Path("figures")

TRAIN_FILE  = DATA_DIR / "Train Features.csv"
TEST_FILE   = DATA_DIR / "Test Features.csv"
SCALER_FILE = DATA_DIR / "scaler_params.csv"  
FIG_FILE    = FIG_DIR  / "svr_baseline_vs_optimized.png"

TARGET   = "Close"
N_SPLITS = 5

SVR_BASELINE = dict(kernel="rbf", C=1.0, gamma="scale", epsilon=0.1)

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
    for f in [TRAIN_FILE, TEST_FILE, SCALER_FILE]:
        if not f.exists():
            raise FileNotFoundError(
                f"{f} tidak ditemukan. "
                "Jalankan feature.py terlebih dahulu."
            )

    train_df  = pd.read_csv(TRAIN_FILE,  index_col="Date", parse_dates=True)
    test_df   = pd.read_csv(TEST_FILE,   index_col="Date", parse_dates=True)
    scaler_df = pd.read_csv(SCALER_FILE)

    feature_cols = [c for c in train_df.columns if c != TARGET]

    X_train = train_df[feature_cols].values
    y_train = train_df[TARGET].values
    X_test  = test_df[feature_cols].values
    y_test  = test_df[TARGET].values

    row          = scaler_df[scaler_df["kolom"] == TARGET].iloc[0]
    scaler_close = {"min": row["min_train"], "max": row["max_train"]}

    print("\n" + "="*55)
    print("  LOAD DATA")
    print("="*55)
    print(f"  Fitur  : {feature_cols}")
    print(f"  Train  : {len(train_df)} sampel")
    print(f"  Test   : {len(test_df)} sampel")
    print(f"  Close  : min={scaler_close['min']:,.2f}, "
          f"max={scaler_close['max']:,.2f} (IDR)")

    log.info(f"Data dimuat — Train: {len(train_df)}, Test: {len(test_df)}")
    return X_train, y_train, X_test, y_test, scaler_close, test_df.index, feature_cols


def inverse_transform(y_scaled: np.ndarray, scaler: dict) -> np.ndarray:
    return y_scaled * (scaler["max"] - scaler["min"]) + scaler["min"]


# ══════════════════════════════════════════════
# 2. SVR BASELINE
# ══════════════════════════════════════════════

def run_baseline(X_train, y_train, X_test, y_test_actual, scaler) -> tuple:
    print("\n" + "="*55)
    print("  SVR BASELINE")
    print("="*55)
    print(f"  Parameter: {SVR_BASELINE}")

    model = SVR(**SVR_BASELINE)
    model.fit(X_train, y_train)
    y_pred = inverse_transform(model.predict(X_test), scaler)

    mape = mean_absolute_percentage_error(y_test_actual, y_pred) * 100
    print(f"\n  MAPE : {mape:.4f}%")
    log.info(f"Baseline MAPE: {mape:.4f}%")
    return mape, y_pred

# ══════════════════════════════════════════════
# 3. GRID SEARCH + TIMESERIESSPLIT
# ══════════════════════════════════════════════

def run_grid_search(X_train, y_train, X_test, y_test_actual, scaler) -> tuple:
    """
    Grid search exhaustif, TimeSeriesSplit CV, loss = MSE.
    Sesuai Omar et al. (2024) Table 1.
    125 kombinasi x 5 fold = 625 fits.
    """
    total = (len(GS_SPACE["C"]) *
             len(GS_SPACE["epsilon"]) *
             len(GS_SPACE["gamma"]))

    print("\n" + "="*55)
    print("  GRID SEARCH  (TimeSeriesSplit CV)")
    print("="*55)
    print(f"  C      : {GS_SPACE['C']}")
    print(f"  epsilon: {GS_SPACE['epsilon']}")
    print(f"  gamma  : {GS_SPACE['gamma']}")
    print(f"  Kombinasi: {total} | Folds: {N_SPLITS} | "
          f"Total fits: {total * N_SPLITS}")
    print(f"\n  {'No':>4} | {'C':>6} | {'e':>6} | {'g':>6} | {'MSE CV':>10}")
    print("  " + "-"*44)

    tscv        = TimeSeriesSplit(n_splits=N_SPLITS)
    results     = []
    best_mse    = np.inf
    best_params = {}

    for i, (C, eps, gam) in enumerate(product(
            GS_SPACE["C"], GS_SPACE["epsilon"], GS_SPACE["gamma"]), 1):

        fold_mses = []
        for tr_idx, val_idx in tscv.split(X_train):
            m = SVR(kernel="rbf", C=C, epsilon=eps, gamma=gam)
            m.fit(X_train[tr_idx], y_train[tr_idx])
            fold_mses.append(
                np.mean((y_train[val_idx] - m.predict(X_train[val_idx])) ** 2)
            )

        avg_mse     = np.mean(fold_mses)
        is_new_best = avg_mse < best_mse          # tandai SEBELUM update

        if is_new_best:
            best_mse    = avg_mse
            best_params = {"C": C, "epsilon": eps, "gamma": gam}

        results.append({"C": C, "epsilon": eps, "gamma": gam,
                        "mse_cv": round(avg_mse, 8)})
        print(f"  {i:>4} | {C:>6} | {eps:>6} | {gam:>6} | {avg_mse:>10.6f}"
              + (" <- best" if is_new_best else ""))

    print(f"\n  Parameter terbaik : {best_params}")
    print(f"  MSE CV terbaik    : {best_mse:.6f}")

    # Top-10 tampil di terminal saja
    gs_df = pd.DataFrame(results).sort_values("mse_cv").reset_index(drop=True)
    print(f"\n  Top-10 Grid Search:")
    print(gs_df.head(10).to_string(index=False))

    print(f"\n  Refit pada full training data ...")
    model_opt = SVR(kernel="rbf", **best_params)
    model_opt.fit(X_train, y_train)
    y_pred = inverse_transform(model_opt.predict(X_test), scaler)

    mape = mean_absolute_percentage_error(y_test_actual, y_pred) * 100
    print(f"\n  MAPE : {mape:.4f}%")
    log.info(f"Grid Search best: {best_params}, MAPE: {mape:.4f}%")
    return best_params, mape, y_pred


# ══════════════════════════════════════════════
# 4. GRAFIK
# ══════════════════════════════════════════════

def plot_results(
    test_index, y_actual, y_baseline, y_optimized,
    mape_base, mape_opt,
    save_path: Path = FIG_FILE,
    show: bool = True,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    for ax, y_pred, label, color, mape in [
        (axes[0], y_baseline,  "SVR Baseline",  "#E53935", mape_base),
        (axes[1], y_optimized, "SVR Optimized", "#1565C0", mape_opt),
    ]:
        ax.plot(test_index, y_actual, color="black",
                linewidth=1.2, label="Actual", zorder=3)
        ax.plot(test_index, y_pred, color=color, linewidth=1.0,
                linestyle="--", label=label, alpha=0.85, zorder=2)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"{x:,.0f}")
        )
        ax.set_ylabel("Kurs Close (IDR)", fontsize=9)
        ax.set_title(f"{label}  |  MAPE: {mape:.4f}%",
                     fontsize=10, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.grid(axis="x", linestyle=":", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Prediksi USD/IDR — SVR Baseline vs Optimized (One-Step)",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    log.info(f"Grafik disimpan ke {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ══════════════════════════════════════════════
# PIPELINE LENGKAP
# ══════════════════════════════════════════════

def run_model() -> dict:
    # 1. Load
    X_train, y_train, X_test, y_test_scaled, scaler, test_index, _ = load_data()
    y_test_actual = inverse_transform(y_test_scaled, scaler)

    # 2. Baseline
    mape_base, y_base = run_baseline(
        X_train, y_train, X_test, y_test_actual, scaler
    )

    # 3. Grid Search + refit
    best_params, mape_opt, y_opt = run_grid_search(
        X_train, y_train, X_test, y_test_actual, scaler
    )

    mape_per_row_base = np.abs((y_test_actual - y_base) / y_test_actual) * 100
    mape_per_row_opt  = np.abs((y_test_actual - y_opt)  / y_test_actual) * 100

    result_df = pd.DataFrame({
        "Tanggal"        : test_index.strftime("%d-%m-%Y"),
        "Actual"         : np.round(y_test_actual, 2),
        "Pred_Baseline"  : np.round(y_base, 2),
        "Pred_Optimized" : np.round(y_opt, 2),
        "MAPE_Baseline"  : np.round(mape_per_row_base, 4),
        "MAPE_Optimized" : np.round(mape_per_row_opt, 4),
    })

    result_path = DATA_DIR / "hasil_prediksi_test.csv"
    result_df.to_csv(result_path, index=False)
    print(f"\n  Tabel hasil prediksi disimpan ke {result_path}")
    log.info(f"Tabel hasil prediksi disimpan: {len(result_df)} baris")

    # 4. Ringkasan terminal
    imp = mape_base - mape_opt
    print("\n" + "="*55)
    print("  PERBANDINGAN HASIL")
    print("="*55)
    print(f"  {'Model':<20} {'MAPE (%)':>10}")
    print("  " + "-"*32)
    print(f"  {'SVR Baseline':<20} {mape_base:>10.4f}%")
    print(f"  {'SVR Optimized':<20} {mape_opt:>10.4f}%")
    print(f"\n  Peningkatan : {imp:.4f}% ({imp / mape_base * 100:.1f}%)")
    print(f"  Best params : C={best_params['C']}, "
          f"e={best_params['epsilon']}, g={best_params['gamma']}")

    # 5. Grafik
    plot_results(test_index, y_test_actual, y_base, y_opt,
                 mape_base, mape_opt)

    print("\n" + "="*55)
    print("  MODELING SELESAI")
    print("="*55)

    return {"best_params": best_params,
            "mape_baseline": mape_base,
            "mape_optimized": mape_opt}


if __name__ == "__main__":
    run_model()