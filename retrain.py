import logging
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from itertools import product as iproduct

import joblib
import numpy as np
import pandas as pd

log = logging.getLogger("retrain")

DATA_DIR    = Path("data")
LOG_DIR     = Path("logs")
MODELS_DIR  = Path("models")
RETRAIN_LOG = LOG_DIR  / "retrain_log.csv"

# Model aktif (selalu dipakai Flask untuk prediksi)
ACTIVE_MODELS  = DATA_DIR / "svr_models_multistep.pkl"
ACTIVE_SCALERS = DATA_DIR / "scalers_y_multistep.pkl"

WIB   = ZoneInfo("Asia/Jakarta")
TAU   = 19
M_MAX = 4

GS_SPACE = {
    "C"      : [0.01, 0.1, 1, 10, 100],
    "epsilon": [0.01, 0.1, 1, 10, 100],
    "gamma"  : [0.01, 0.1, 1, 10, 100],
}


def run_retrain() -> dict:
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.svm import SVR
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_absolute_percentage_error

    log.info("Pipeline retrain dimulai.")
    now       = datetime.now(WIB)
    timestamp = now.strftime("%Y%m%d_%H%M%S")

    # ── 1. Download 6 tahun data ──────────────────────────
    end_date   = now.date()
    start_date = (now - timedelta(days=365 * 6)).date()
    log.info(f"Download data: {start_date} → {end_date}")

    import yfinance as yf
    raw = yf.download(
        "USDIDR=X", start=str(start_date), end=str(end_date),
        auto_adjust=True, progress=False,
    )
    if raw.empty:
        raise RuntimeError("yfinance tidak mengembalikan data.")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Open", "High", "Low", "Close"]].copy()
    df.index.name = "Date"
    log.info(f"Data diunduh: {len(df)} baris")

    # ── 2. Preprocessing ─────────────────────────────────
    mask = (df["Open"] < df["Low"]) | (df["Open"] > df["High"])
    if mask.any():
        df.loc[mask, "Open"] = np.nan
        df["Open"] = df["Open"].interpolate(method="time").bfill().ffill()
        df.loc[df["Open"] < df["Low"],  "Open"] = df.loc[df["Open"] < df["Low"],  "Low"]
        df.loc[df["Open"] > df["High"], "Open"] = df.loc[df["Open"] > df["High"], "High"]
        log.info(f"Interpolasi {mask.sum()} baris corrupt.")
    df.dropna(inplace=True)

    # ── 3. Split 80:20 ───────────────────────────────────
    n         = len(df)
    n_train   = int(n * 0.8)
    train_raw = df.iloc[:n_train].copy()
    test_raw  = df.iloc[n_train:].copy()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_raw.to_csv(DATA_DIR / "data training.csv")
    test_raw.to_csv(DATA_DIR  / "data testing.csv")
    log.info(f"Split: train={len(train_raw)}, test={len(test_raw)}")

    # ── 4. Feature engineering ───────────────────────────
    n_train_rows = len(train_raw)
    df_full      = pd.concat([train_raw, test_raw])
    df_feat      = df_full.copy()

    for i in range(1, M_MAX + 1):
        df_feat[f"Close_lag_{i * TAU}"] = df_feat["Close"].shift(i * TAU)
    df_feat["Open"]  = df_feat["Open"].shift(1)
    df_feat["High"]  = df_feat["High"].shift(1)
    df_feat["Low"]   = df_feat["Low"].shift(1)
    df_feat.dropna(inplace=True)

    n_dropped        = len(df_full) - len(df_feat)
    n_train_feat     = n_train_rows - n_dropped
    train_df         = df_feat.iloc[:n_train_feat].copy()
    test_df          = df_feat.iloc[n_train_feat:].copy()

    selected_features = ["High", "Low"]
    cols_to_scale     = selected_features + ["Close"]

    scaler = MinMaxScaler()
    scaler.fit(train_df[cols_to_scale])

    train_scaled = train_df[cols_to_scale].copy()
    test_scaled  = test_df[cols_to_scale].copy()
    train_scaled[cols_to_scale] = scaler.transform(train_df[cols_to_scale])
    test_scaled[cols_to_scale]  = scaler.transform(test_df[cols_to_scale])

    train_scaled.to_csv(DATA_DIR / "Train Features.csv")
    test_scaled.to_csv(DATA_DIR  / "Test Features.csv")

    scaler_df = pd.DataFrame({
        "kolom"     : cols_to_scale,
        "min_train" : scaler.data_min_,
        "max_train" : scaler.data_max_,
    })
    scaler_df.to_csv(DATA_DIR / "scaler_params.csv", index=False)
    log.info(f"Feature engineering selesai. N sampel train: {n_train_feat}")

    # ── 5. Model one-step (Grid Search) ──────────────────
    X_train = train_scaled[selected_features].values
    y_train = train_scaled["Close"].values
    tscv    = TimeSeriesSplit(n_splits=5)

    best_mse_os    = np.inf
    best_params_os = {}
    for C, eps, gam in iproduct(GS_SPACE["C"], GS_SPACE["epsilon"], GS_SPACE["gamma"]):
        fold_mses = []
        for tr_idx, val_idx in tscv.split(X_train):
            m = SVR(kernel="rbf", C=C, epsilon=eps, gamma=gam)
            m.fit(X_train[tr_idx], y_train[tr_idx])
            fold_mses.append(np.mean((y_train[val_idx] - m.predict(X_train[val_idx])) ** 2))
        avg = np.mean(fold_mses)
        if avg < best_mse_os:
            best_mse_os    = avg
            best_params_os = {"C": C, "epsilon": eps, "gamma": gam}

    model_os = SVR(kernel="rbf", **best_params_os)
    model_os.fit(X_train, y_train)
    log.info(f"One-step best params: {best_params_os}")

    # ── 6. Multistep 5 horizon ───────────────────────────
    X_test    = test_scaled[selected_features].values
    close_all = pd.concat([train_raw["Close"], test_raw["Close"]])
    train_idx = train_scaled.index
    test_idx  = test_scaled.index

    models    = {}
    scalers_y = {}
    mape_per_h = {}

    for h in range(1, 6):
        shifted  = close_all.shift(-h)
        y_tr_raw = shifted.loc[train_idx].dropna().values
        y_te_raw = shifted.loc[test_idx].dropna().values
        n_tr     = len(y_tr_raw)
        n_te     = len(y_te_raw)
        X_tr     = X_train[:n_tr]
        X_te     = X_test[:n_te]

        scaler_y  = MinMaxScaler()
        y_tr_norm = scaler_y.fit_transform(y_tr_raw.reshape(-1, 1)).ravel()

        best_mse_h    = np.inf
        best_params_h = {}
        for C, eps, gam in iproduct(GS_SPACE["C"], GS_SPACE["epsilon"], GS_SPACE["gamma"]):
            fold_mses = []
            for tr_idx2, val_idx2 in tscv.split(X_tr):
                m = SVR(kernel="rbf", C=C, epsilon=eps, gamma=gam)
                m.fit(X_tr[tr_idx2], y_tr_norm[tr_idx2])
                fold_mses.append(np.mean((y_tr_norm[val_idx2] - m.predict(X_tr[val_idx2])) ** 2))
            avg = np.mean(fold_mses)
            if avg < best_mse_h:
                best_mse_h    = avg
                best_params_h = {"C": C, "epsilon": eps, "gamma": gam}

        model_h = SVR(kernel="rbf", **best_params_h)
        model_h.fit(X_tr, y_tr_norm)

        y_pred = scaler_y.inverse_transform(
            model_h.predict(X_te).reshape(-1, 1)
        ).ravel()
        mape = mean_absolute_percentage_error(y_te_raw, y_pred) * 100

        models[h]     = model_h
        scalers_y[h]  = scaler_y
        mape_per_h[h] = round(mape, 4)
        log.info(f"  t+{h}: MAPE={mape:.4f}%")

    avg_mape = round(np.mean(list(mape_per_h.values())), 4)
    log.info(f"Multistep selesai. Avg MAPE: {avg_mape:.4f}%")

    # ── 7. Prediksi 7 hari ke depan dengan model baru ────
    def get_scale(col):
        row = scaler_df[scaler_df["kolom"] == col].iloc[0]
        return row["min_train"], row["max_train"]

    h_min, h_max = get_scale("High")
    l_min, l_max = get_scale("Low")

    last_high = df["High"].iloc[-1]
    last_low  = df["Low"].iloc[-1]
    last_date = df.index[-1]

    high_norm = (last_high - h_min) / (h_max - h_min)
    low_norm  = (last_low  - l_min) / (l_max  - l_min)
    X_future  = np.array([[high_norm, low_norm]])

    future_dates = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1), periods=5
    )
    pred_per_h = {}
    for h in range(1, 6):
        y_pred_h = scalers_y[h].inverse_transform(
            models[h].predict(X_future).reshape(-1, 1)
        ).ravel()[0]
        pred_per_h[h] = {
            "tanggal"   : future_dates[h - 1].strftime("%Y-%m-%d"),
            "close_pred": round(float(y_pred_h), 2),
        }
        log.info(f"  Pred t+{h} ({future_dates[h-1].date()}): {y_pred_h:,.2f} IDR")

    # ── 8. Simpan model versi + model aktif ──────────────
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Model versi — untuk audit per periode
    versioned_models  = MODELS_DIR / f"svr_models_{timestamp}.pkl"
    versioned_scalers = MODELS_DIR / f"scalers_y_{timestamp}.pkl"
    joblib.dump(models,    versioned_models)
    joblib.dump(scalers_y, versioned_scalers)

    # Model aktif — yang dipakai Flask untuk prediksi real-time
    joblib.dump(models,    ACTIVE_MODELS)
    joblib.dump(scalers_y, ACTIVE_SCALERS)

    log.info(f"Model versi disimpan: {versioned_models.name}")
    log.info(f"Model aktif diperbarui.")

    # ── 9. Simpan retrain log ─────────────────────────────
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log_row = {
        "timestamp"       : now.strftime("%Y-%m-%d %H:%M:%S"),
        "data_start"      : str(start_date),
        "data_end"        : str(end_date),
        "n_sampel_train"  : n_train_feat,
        "avg_mape"        : avg_mape,
        **{f"pred_t{h}": pred_per_h[h]["close_pred"] for h in range(1, 6)},
        **{f"tgl_t{h}":  pred_per_h[h]["tanggal"]    for h in range(1, 6)},
        "model_file"      : versioned_models.name,
        "status"          : "success",
    }

    if RETRAIN_LOG.exists():
        df_log = pd.read_csv(RETRAIN_LOG)
        df_log = pd.concat([df_log, pd.DataFrame([log_row])], ignore_index=True)
    else:
        df_log = pd.DataFrame([log_row])

    df_log.to_csv(RETRAIN_LOG, index=False)
    log.info(f"Retrain log disimpan. Total record: {len(df_log)}")

    return {
        "avg_mape"  : avg_mape,
        "mape_per_h": mape_per_h,
        "pred_per_h": pred_per_h,
        "model_file": versioned_models.name,
    }