import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ──────────────────────────────────────────────
# Konfigurasi
# ──────────────────────────────────────────────
DATA_DIR    = Path("data")
FIG_DIR     = Path("figures")

TRAIN_FILE  = DATA_DIR / "data training.csv"
FIG_FILE    = FIG_DIR  / "psr_cc_method.png"
SCALER_FILE = DATA_DIR / "scaler_params.csv"
PSR_FILE    = DATA_DIR / "psr_vectors.csv"   

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════
# FUNGSI INTI
# ══════════════════════════════════════════════

def _correlation_integral(subser: np.ndarray, m: int, r: float) -> float:
    N = len(subser)
    M = N - (m - 1)
    if M <= 1:
        return 0.0

    # Bentuk embedded matrix (M x m)
    embedded = np.array([subser[i:i + m] for i in range(M)])

    # Hitung pairwise sup-norm (max absolute difference per dimensi)
    diff     = np.abs(embedded[:, None, :] - embedded[None, :, :])
    sup_norm = diff.max(axis=2)

    # Hitung pasangan (i < j) dengan sup_norm <= r — upper triangle saja
    mask  = np.triu(np.ones((M, M), dtype=bool), k=1)
    count = (sup_norm[mask] <= r).sum()
    total = mask.sum()

    return count / total if total > 0 else 0.0


def cc_method(
    series: np.ndarray,
    max_tau: int = None,
) -> tuple:
    series = np.array(series, dtype=float)
    series = (series - series.mean()) / series.std()   # normalisasi
    sigma  = 1.0   # setelah normalisasi, std = 1

    N = len(series)
    if max_tau is None:
        max_tau = N // 10

    # Parameter sesuai Kim et al. (1999) Section 3.2
    r_values = [0.5 * sigma, 1.0 * sigma, 1.5 * sigma, 2.0 * sigma]
    m_values = [2, 3, 4, 5]

    S_bar_list  = []
    dS_bar_list = []
    S_cor_list  = []

    print(f"\n  Menghitung C-C Method untuk τ = 1 s/d {max_tau} "
          f"(N_train = {N}) ...")
    print(f"  {'τ':>4} | {'S̄(τ)':>10} | {'ΔS̄(τ)':>10} | {'S_cor(τ)':>10}")
    print("  " + "-"*44)

    for t in range(1, max_tau + 1):
        S_bar_sum = 0.0
        dS_m_list = []

        for m in m_values:
            S_r_list = []

            for r in r_values:
                # Hitung S(m, r, t) dari t disjoint subseries
                # sesuai Kim et al. Eq. (13)
                S_sub = []
                for s in range(t):
                    subser = series[s::t]
                    C_m = _correlation_integral(subser, m, r)
                    C_1 = _correlation_integral(subser, 1, r)
                    S_sub.append(C_m - C_1 ** m)
                S_r_list.append(np.mean(S_sub))

            # ΔS(m, t) = max_r S(m,r,t) - min_r S(m,r,t) — Eq. (15)
            dS_m_list.append(max(S_r_list) - min(S_r_list))

            # Kontribusi ke S̄: rata-rata S atas semua r untuk m ini
            S_bar_sum += np.mean(S_r_list)

        # S̄(t) = (1/16) ΣΣ S(m,r,t) — Eq. (17)
        S_bar = S_bar_sum / len(m_values)

        # ΔS̄(t) = (1/4) Σ ΔS(m,t) — Eq. (18)
        dS_bar = np.mean(dS_m_list)

        # S_cor(t) = ΔS̄(t) + |S̄(t)| — Eq. (19)
        S_cor = dS_bar + abs(S_bar)

        S_bar_list.append(S_bar)
        dS_bar_list.append(dS_bar)
        S_cor_list.append(S_cor)

        print(f"  {t:>4} | {S_bar:>10.5f} | {dS_bar:>10.5f} | {S_cor:>10.5f}")

    S_bar_arr  = np.array(S_bar_list)
    dS_bar_arr = np.array(dS_bar_list)
    S_cor_arr  = np.array(S_cor_list)
    tau_range  = np.arange(1, max_tau + 1)

    # ── τ_d: first local minimum of ΔS̄(t) ──
    # Lewati t=1 jika jadi zero-crossing prematur (Kim et al. concluding remarks)
    tau_d = int(tau_range[0])
    for i in range(1, len(dS_bar_arr) - 1):
        if (dS_bar_arr[i] < dS_bar_arr[i - 1] and
                dS_bar_arr[i] < dS_bar_arr[i + 1]):
            tau_d = int(tau_range[i])
            break

    # ── τ_w: global minimum of S_cor(t) ──
    tau_w = int(tau_range[np.argmin(S_cor_arr)])

    # ── m: embedding dimension ──
    m_embed = math.ceil(tau_w / tau_d) if tau_d > 0 else 1

    return tau_d, tau_w, m_embed, tau_range, S_bar_arr, dS_bar_arr, S_cor_arr


# ══════════════════════════════════════════════
# VISUALISASI
# ══════════════════════════════════════════════

def _plot_cc(
    tau_range: np.ndarray,
    S_bar_arr: np.ndarray,
    dS_bar_arr: np.ndarray,
    S_cor_arr: np.ndarray,
    tau_d: int,
    tau_w: int,
    save_path: Path = FIG_FILE,
    show: bool = True,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel 1 — ΔS̄(t)
    axes[0].plot(tau_range, dS_bar_arr, marker="o", markersize=3,
                 color="#2563eb", linewidth=1.2)
    axes[0].axvline(x=tau_d, color="red", linestyle="--", linewidth=1.2,
                    label=f"τ_d = {tau_d}")
    axes[0].set_title("ΔS̄(τ) — Delay Time Selection",
                      fontweight="bold", fontsize=11)
    axes[0].set_xlabel("τ")
    axes[0].set_ylabel("ΔS̄(τ)")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    # Panel 2 — S̄(t)
    axes[1].plot(tau_range, S_bar_arr, marker="o", markersize=3,
                 color="#16a34a", linewidth=1.2)
    axes[1].axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    axes[1].set_title("S̄(τ)", fontweight="bold", fontsize=11)
    axes[1].set_xlabel("τ")
    axes[1].set_ylabel("S̄(τ)")
    axes[1].grid(alpha=0.3)

    # Panel 3 — S_cor(t)
    axes[2].plot(tau_range, S_cor_arr, marker="o", markersize=3,
                 color="#dc2626", linewidth=1.2)
    axes[2].axvline(x=tau_w, color="blue", linestyle="--", linewidth=1.2,
                    label=f"τ_w = {tau_w}")
    axes[2].set_title("S_cor(τ) — Time Window Selection",
                      fontweight="bold", fontsize=11)
    axes[2].set_xlabel("τ")
    axes[2].set_ylabel("S_cor(τ)")
    axes[2].legend(fontsize=9)
    axes[2].grid(alpha=0.3)

    plt.suptitle("Phase Space Reconstruction — C-C Method (Kim et al., 1999)",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    log.info(f"Grafik PSR disimpan ke {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ══════════════════════════════════════════════
# EXPORT TABEL VEKTOR PSR  
# ══════════════════════════════════════════════

def export_psr_table(
    close: np.ndarray,
    dates: pd.DatetimeIndex,
    tau_d: int,
    m_embed: int,
    min_val: float,
    max_val: float,
    save_path: Path = DATA_DIR / "psr_vector_table.csv",
) -> pd.DataFrame:
    def norm(x: float) -> float:
        return (x - min_val) / (max_val - min_val)

    lags = [tau_d * i for i in range(1, m_embed + 1)]  # cth: [19, 38, 57, 76]
    max_lag = max(lags)

    rows = []
    for t0 in range(max_lag, len(close)):  # t0 = index target (0-based)
        vektor_hari = [t0 - lag + 1 for lag in lags]              # 1-based "hari ke-"
        nilai       = [round(float(norm(close[t0 - lag])), 5) for lag in lags]
        hasil       = round(float(norm(close[t0])), 5)

        rows.append({
            "Target (hari ke-)": t0 + 1,
            "Tanggal"          : dates[t0].strftime("%d-%m-%Y"),
            "Vektor Input"     : vektor_hari,
            "Nilai"            : nilai,
            "Hasil"            : hasil,
        })

    df_out = pd.DataFrame(rows)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(save_path, index=False)

    print(f"\n  Tabel vektor PSR disimpan ke {save_path}")
    print(f"  Total baris: {len(df_out)}")
    log.info(f"Tabel vektor PSR disimpan: {len(df_out)} baris")
    return df_out


# ══════════════════════════════════════════════
# FUNGSI UTAMA
# ══════════════════════════════════════════════

def run_psr(
    filepath: Path = TRAIN_FILE,
    scaler_file: Path = SCALER_FILE,
    max_tau: int = None,
    show_plot: bool = True,
) -> tuple:

    # Load data
    if not filepath.exists():
        raise FileNotFoundError(
            f"{filepath} tidak ditemukan. "
            "Jalankan preprocessing.py terlebih dahulu."
        )
    df    = pd.read_csv(filepath, parse_dates=["Date"], index_col="Date")
    close = df["Close"].dropna().values
    dates = df.index
    log.info(f"Data dimuat: {len(close)} titik dari {filepath.name}")

    print("\n" + "="*55)
    print("  PHASE SPACE RECONSTRUCTION  (C-C Method)")
    print("="*55)
    print(f"  Referensi : Kim et al. (1999), Fu et al. (2019)")
    print(f"  Input     : Close — {filepath.name}")
    print(f"  N         : {len(close)} titik")
    print(f"  max_tau   : {max_tau if max_tau else len(close) // 10} "
          f"(= N // 10)")

    # Jalankan C-C Method
    tau_d, tau_w, m_embed, tau_range, S_bar, dS_bar, S_cor = cc_method(
        close, max_tau=max_tau
    )

    # Grafik
    _plot_cc(tau_range, S_bar, dS_bar, S_cor, tau_d, tau_w, show=show_plot)

    # ── BARU: export tabel vektor PSR ──
    if not scaler_file.exists():
        raise FileNotFoundError(
            f"{scaler_file} tidak ditemukan. "
            "Jalankan feature.py terlebih dahulu untuk menghasilkan scaler_params.csv."
        )
    scaler_df = pd.read_csv(scaler_file)
    row = scaler_df[scaler_df["kolom"] == "Close"].iloc[0]
    min_val, max_val = row["min_train"], row["max_train"]
    export_psr_table(close, dates, tau_d, m_embed, min_val, max_val)

    # Ringkasan hasil
    print("\n" + "="*55)
    print("  HASIL PSR")
    print("="*55)
    print(f"  Delay time    (τ_d) : {tau_d}")
    print(f"  Time window   (τ_w) : {tau_w}")
    print(f"  Embedding dim (m)   : {m_embed}")
    print(f"\n  Fitur lag Close yang terbentuk:")
    for i in range(1, m_embed + 1):
        print(f"    Close(t - {i * tau_d})")

    log.info(f"PSR selesai: tau_d={tau_d}, tau_w={tau_w}, m={m_embed}")
    return tau_d, tau_w, m_embed


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════

if __name__ == "__main__":
    tau_d, tau_w, m = run_psr()