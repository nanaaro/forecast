import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import yfinance as yf

# ──────────────────────────────────────────────
# Konfigurasi
# ──────────────────────────────────────────────

TICKER     = "USDIDR=X"
START_DATE = "2020-01-01"
END_DATE   = "2026-01-01"
DATA_DIR   = Path("data")
FIG_DIR    = Path("figures") 

RAW_FILE   = DATA_DIR / "Dataset Awal.csv"
CLEAN_FILE = DATA_DIR / "Dataset clean.csv"
TRAIN_FILE = DATA_DIR / "data training.csv"
TEST_FILE  = DATA_DIR / "data testing.csv"

TRAIN_RATIO = 0.8

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════
# 1. FETCH & SIMPAN
# ══════════════════════════════════════════════

def fetch_and_save(
    ticker: str = TICKER,
    start: str = START_DATE,
    end: str = END_DATE,
    filepath: Path = RAW_FILE,
    force_refresh: bool = False,
) -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if filepath.exists() and not force_refresh:
        log.info(
            f"File sudah ada -> load dari {filepath}. "
            "Gunakan force_refresh=True untuk re-download."
        )
        return load_data(filepath)

    log.info(f"Mengunduh {ticker} dari {start} hingga {end} ...")
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    if raw.empty:
        raise ValueError(f"Tidak ada data yang berhasil diunduh untuk {ticker}.")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index.name = "Date"
    df.reset_index(inplace=True)
    df["Date"] = pd.to_datetime(df["Date"]).dt.date

    df.to_csv(filepath, index=False)
    log.info(f"Data disimpan ke {filepath}  ({len(df)} baris)")
    return load_data(filepath)


# ══════════════════════════════════════════════
# 2. LOAD DATA
# ══════════════════════════════════════════════

def load_data(filepath: Path = RAW_FILE) -> pd.DataFrame:
    """Load CSV dengan index Date bertipe datetime64, urutan ascending."""
    if not filepath.exists():
        raise FileNotFoundError(
            f"{filepath} tidak ditemukan. "
            "Jalankan fetch_and_save() terlebih dahulu."
        )
    df = pd.read_csv(filepath, parse_dates=["Date"])
    df.sort_values("Date", inplace=True)
    df.set_index("Date", inplace=True)
    log.info(
        f"Data dimuat: {len(df)} baris | "
        f"{df.index.min().date()} -> {df.index.max().date()}"
    )
    return df


# ══════════════════════════════════════════════
# 3. VISUALISASI PERGERAKAN HARGA
# ══════════════════════════════════════════════

def plot_price_movement(
    df: pd.DataFrame,
    save_path: Path = None,
    show: bool = True,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if save_path is None:
        save_path = FIG_DIR / "harga_usdidr.png"

    fig, ax = plt.subplots(figsize=(12, 4.5))

    ax.plot(df.index, df["Close"], color="#1565C0", linewidth=1.2, label="Close")
    ax.fill_between(df.index, df["Close"], df["Close"].min(),
                    alpha=0.08, color="#1565C0")

    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    ax.set_title(
        f"Pergerakan Harga USD/IDR  |  "
        f"{df.index.min().date()} - {df.index.max().date()}",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax.set_xlabel("Tanggal", fontsize=10)
    ax.set_ylabel("Kurs (IDR)", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.grid(axis="x", linestyle=":", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    log.info(f"Grafik disimpan ke {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ══════════════════════════════════════════════
# 4. CEK MISSING VALUES
# ══════════════════════════════════════════════

def check_missing_values(df: pd.DataFrame) -> dict:
    """Periksa missing values per kolom, cetak ke terminal."""
    missing_counts = df.isnull().sum()
    total          = len(df)

    summary = pd.DataFrame({
        "Kolom"          : missing_counts.index,
        "Jumlah Missing" : missing_counts.values,
        "Persen (%)"     : (missing_counts.values / total * 100).round(4),
    })

    has_missing   = bool(missing_counts.any())
    missing_dates = df[df.isnull().any(axis=1)].index.tolist() if has_missing else []

    print("\n" + "="*55)
    print("  CEK MISSING VALUES")
    print("="*55)
    print(summary.to_string(index=False))
    print(f"\n  Total baris  : {total}")

    if has_missing:
        dates_str = [
            str(d.date()) if hasattr(d, "date") else str(d)
            for d in missing_dates
        ]
        print(f"  Baris missing: {len(dates_str)}")
        print(f"  Tanggal      : {dates_str}")
        log.warning(f"Ditemukan {len(dates_str)} baris dengan missing values.")
    else:
        print("  Hasil        : Tidak ada missing values.")
        log.info("Tidak ada missing values.")

    return {
        "has_missing"  : has_missing,
        "missing_dates": [
            str(d.date()) if hasattr(d, "date") else str(d)
            for d in missing_dates
        ],
        "summary"      : summary,
    }


# ══════════════════════════════════════════════
# 5. CEK OUTLIER  (metode IQR)
# ══════════════════════════════════════════════

def check_outliers(
    df: pd.DataFrame,
    columns: list = None,
    iqr_multiplier: float = 1.5,
) -> dict:
    if columns is None:
        columns = ["Open", "High", "Low", "Close"]

    results      = {}
    outlier_mask = pd.Series(False, index=df.index)

    print("\n" + "="*55)
    print(f"  CEK OUTLIER  (metode IQR, k={iqr_multiplier})")
    print("="*55)

    for col in columns:
        if col not in df.columns:
            continue
        s      = df[col].dropna()
        Q1, Q3 = s.quantile(0.25), s.quantile(0.75)
        IQR    = Q3 - Q1
        lb, ub = Q1 - iqr_multiplier * IQR, Q3 + iqr_multiplier * IQR
        mask   = (df[col] < lb) | (df[col] > ub)
        outlier_mask |= mask

        out_dates = [
            str(d.date()) if hasattr(d, "date") else str(d)
            for d in df[mask].index.tolist()
        ]
        results[col] = {
            "count"      : int(mask.sum()),
            "pct"        : round(mask.sum() / len(df) * 100, 4),
            "lower_bound": round(lb, 2),
            "upper_bound": round(ub, 2),
            "dates"      : out_dates,
        }

        status = (
            f"{mask.sum()} baris ({results[col]['pct']}%)"
            if mask.sum() > 0 else "Tidak ada"
        )
        print(f"  {col:<6} | Batas bawah: {lb:>12,.2f} | "
              f"Batas atas: {ub:>12,.2f} | Outlier: {status}")
        if out_dates:
            print(f"         | Tanggal: {out_dates}")

    total_outlier_rows = int(outlier_mask.sum())
    print(f"\n  Total baris outlier (>=1 kolom): {total_outlier_rows}")

    if total_outlier_rows == 0:
        log.info("Tidak ada outlier.")
    else:
        log.warning(f"Ditemukan {total_outlier_rows} baris outlier.")

    return {
        "results"           : results,
        "total_outlier_rows": total_outlier_rows,
        "has_outliers"      : total_outlier_rows > 0,
    }


# ══════════════════════════════════════════════
# 6. CEK DATA CORRUPT
# ══════════════════════════════════════════════

def check_corrupt_data(df: pd.DataFrame) -> dict:
    mask_below   = df["Open"] < df["Low"]
    mask_above   = df["Open"] > df["High"]
    corrupt_mask = mask_below | mask_above

    corrupt_df = df[corrupt_mask][["Open", "High", "Low", "Close"]].copy()
    corrupt_df["selisih_vs_Low"] = (
        df.loc[corrupt_mask, "Low"] - df.loc[corrupt_mask, "Open"]
    ).clip(lower=0).round(2)
    corrupt_df["selisih_vs_High"] = (
        df.loc[corrupt_mask, "Open"] - df.loc[corrupt_mask, "High"]
    ).clip(lower=0).round(2)
    corrupt_df["jenis_corrupt"] = np.where(
        mask_below[corrupt_mask], "Open < Low",
        np.where(mask_above[corrupt_mask], "Open > High", "?"),
    )

    count = int(corrupt_mask.sum())

    print("\n" + "="*55)
    print("  CEK DATA CORRUPT  (Open di luar range [Low, High])")
    print("="*55)

    if count > 0:
        print(f"  Ditemukan {count} baris data corrupt:\n")
        pd.set_option("display.float_format", "{:,.2f}".format)
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 120)
        print(corrupt_df.to_string())
        pd.reset_option("display.float_format")
        log.warning(f"Ditemukan {count} baris data corrupt.")
    else:
        print("  Hasil: Tidak ada data corrupt.")
        log.info("Tidak ada data corrupt.")

    return {
        "corrupt_df" : corrupt_df,
        "count"      : count,
        "has_corrupt": count > 0,
        "indices"    : [
            str(d.date()) if hasattr(d, "date") else str(d)
            for d in corrupt_df.index.tolist()
        ],
    }


# ══════════════════════════════════════════════
# 7. INTERPOLASI DATA CORRUPT
# ══════════════════════════════════════════════

def interpolate_corrupt_data(
    df: pd.DataFrame,
    corrupt_indices: list,
    save_path: Path = CLEAN_FILE,
) -> pd.DataFrame:
    if not corrupt_indices:
        log.info("Tidak ada data corrupt -- tidak perlu interpolasi.")
        df.to_csv(save_path)
        return df.copy()

    df_clean   = df.copy()
    corrupt_dt = pd.to_datetime(corrupt_indices)
    valid_idx  = [idx for idx in corrupt_dt if idx in df_clean.index]

    print("\n" + "="*55)
    print("  INTERPOLASI DATA CORRUPT")
    print("="*55)
    print(f"  Metode             : Linear interpolation + clipping")
    print(f"  Kolom target       : Open")
    print(f"  Kolom tidak diubah : High, Low, Close, Volume")
    print(f"  Jumlah baris       : {len(valid_idx)}")

    open_before = df_clean.loc[valid_idx, "Open"].copy()

    # Step 1: Set NaN pada baris corrupt
    df_clean.loc[valid_idx, "Open"] = np.nan

    # Step 2: Interpolasi linear time-aware
    df_clean["Open"] = df_clean["Open"].interpolate(method="time")
    df_clean["Open"] = df_clean["Open"].bfill().ffill()

    # Step 2b: Clipping untuk baris yang masih di luar [Low, High]
    still_below   = df_clean["Open"] < df_clean["Low"]
    still_above   = df_clean["Open"] > df_clean["High"]
    clipped_count = int(still_below.sum() + still_above.sum())
    if clipped_count > 0:
        df_clean.loc[still_below, "Open"] = df_clean.loc[still_below, "Low"]
        df_clean.loc[still_above, "Open"] = df_clean.loc[still_above, "High"]
        log.info(f"Clipping diterapkan pada {clipped_count} baris.")

    # Step 3: Tabel verifikasi
    print(f"\n  {'Tanggal':<14} {'Open Asli':>12} {'Open Baru':>12} "
          f"{'Low':>10} {'High':>10} {'Valid?':>8}")
    print("  " + "-"*68)

    all_valid = True
    for idx in valid_idx:
        o_before = open_before[idx]
        o_after  = df_clean.loc[idx, "Open"]
        low      = df_clean.loc[idx, "Low"]
        high     = df_clean.loc[idx, "High"]
        is_valid = low <= o_after <= high
        if not is_valid:
            all_valid = False
        status   = "OK" if is_valid else "GAGAL"
        date_str = str(idx.date()) if hasattr(idx, "date") else str(idx)
        print(f"  {date_str:<14} {o_before:>12,.2f} {o_after:>12,.2f} "
              f"{low:>10,.2f} {high:>10,.2f} {status:>8}")

    print()
    if all_valid:
        print("  Hasil: Semua nilai Open valid (dalam range [Low, High]).")
        log.info("Interpolasi berhasil -- semua nilai Open kini valid.")
    else:
        log.warning("Beberapa baris masih tidak valid setelah interpolasi + clipping.")

    df_clean.to_csv(save_path)
    log.info(f"Data bersih disimpan ke {save_path}  ({len(df_clean)} baris)")

    remaining = (
        (df_clean["Open"] < df_clean["Low"]) |
        (df_clean["Open"] > df_clean["High"])
    ).sum()
    print(f"  Verifikasi akhir: sisa data corrupt = {remaining} baris")

    return df_clean


# ══════════════════════════════════════════════
# 8. SPLIT TIME-BASED 80:20
# ══════════════════════════════════════════════

def split_data(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    train_path: Path = TRAIN_FILE,
    test_path: Path = TEST_FILE,
) -> tuple:
    n_total  = len(df)
    n_train  = int(n_total * train_ratio)
    n_test   = n_total - n_train

    df_train = df.iloc[:n_train].copy()
    df_test  = df.iloc[n_train:].copy()

    print("\n" + "="*55)
    print("  SPLIT DATA  (Time-based, 80:20)")
    print("="*55)
    print(f"  Total data  : {n_total} baris")
    print(f"  Training    : {n_train} baris  "
          f"({df_train.index.min().date()} -> {df_train.index.max().date()})")
    print(f"  Testing     : {n_test} baris  "
          f"({df_test.index.min().date()} -> {df_test.index.max().date()})")
    print(f"  Rasio aktual: {n_train/n_total*100:.1f}% : {n_test/n_total*100:.1f}%")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df_train.to_csv(train_path)
    df_test.to_csv(test_path)
    log.info(f"Split selesai -- Train: {n_train} baris, Test: {n_test} baris")
    log.info(f"Disimpan ke {train_path} dan {test_path}")

    return df_train, df_test

# ══════════════════════════════════════════════
# 9. STATISTIK DESKRIPTIF PER TAHUN
# ══════════════════════════════════════════════

def descriptive_stats_per_year(
    df: pd.DataFrame,
    column: str = "Close",
) -> pd.DataFrame:
    df_temp = df.copy()
    df_temp["Year"] = df_temp.index.year

    stats = (
        df_temp.groupby("Year")[column]
        .agg(
            Mean     = "mean",
            Std      = "std",
            Min      = "min",
            Max      = "max",
            Range    = lambda x: x.max() - x.min(),
        )
        .round(2)
    )
    stats["CV (%)"] = (stats["Std"] / stats["Mean"] * 100).round(4)

    print("\n" + "="*75)
    print(f"  STATISTIK DESKRIPTIF PER TAHUN  |  Kolom: {column}")
    print("="*75)
    pd.set_option("display.float_format", "{:,.2f}".format)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    print(stats.to_string())
    pd.reset_option("display.float_format")

    print("\n  Interpretasi CV:")
    for year, row in stats.iterrows():
        cv = row["CV (%)"]
        if cv < 1:
            level = "Rendah (stabil)"
        elif cv < 3:
            level = "Sedang"
        else:
            level = "Tinggi (fluktuatif)"
        print(f"    {year}: CV = {cv:.4f}%  →  {level}")

    return stats


# ══════════════════════════════════════════════
# 10. PIPELINE LENGKAP
# ══════════════════════════════════════════════

def run_preprocessing() -> tuple:
    df_raw = fetch_and_save()
    plot_price_movement(df_raw)
    check_missing_values(df_raw)
    check_outliers(df_raw)
    corrupt_result = check_corrupt_data(df_raw)
    df_clean = interpolate_corrupt_data(df_raw, corrupt_result["indices"])
    df_train, df_test = split_data(df_clean)

    # 9. Statistik deskriptif
    descriptive_stats_per_year(df_clean)

    print("\n" + "="*55)
    print("  PREPROCESSING SELESAI")
    print("="*55)
    print(f"  Dataset Awal.csv       -> {len(df_raw)} baris")
    print(f"  Dataset clean.csv     -> {len(df_clean)} baris")
    print(f"  training data.csv        -> {len(df_train)} baris")
    print(f"  testing data.csv         -> {len(df_test)} baris")
    print(f"  Harga USD/IDR.png     -> tersimpan")

    return df_train, df_test

# ══════════════════════════════════════════════
# 10. PIPELINE LENGKAP
# ══════════════════════════════════════════════

def run_preprocessing() -> tuple:
    # 1-2. Fetch & load
    df_raw = fetch_and_save()

    # 3. Grafik harga periode penelitian
    plot_price_movement(df_raw)

    # 4-6. Cek kualitas data
    check_missing_values(df_raw)
    check_outliers(df_raw)
    corrupt_result = check_corrupt_data(df_raw)

    # 7. Interpolasi data corrupt
    df_clean = interpolate_corrupt_data(df_raw, corrupt_result["indices"])

    # 8. Split + grafik
    df_train, df_test = split_data(df_clean)

    # 9. Statistik deskriptif
    descriptive_stats_per_year(df_clean)

    print("\n" + "="*55)
    print("  PREPROCESSING SELESAI")
    print("="*55)
    print(f"  Dataset Awal.csv       -> {len(df_raw)} baris")
    print(f"  Dataset clean.csv     -> {len(df_clean)} baris")
    print(f"  training data.csv        -> {len(df_train)} baris")
    print(f"  testing data.csv         -> {len(df_test)} baris")
    print(f"  Harga USD/IDR.png     -> tersimpan")

    return df_train, df_test


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════

if __name__ == "__main__":
    run_preprocessing()