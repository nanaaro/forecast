import logging
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from flask import Flask, jsonify, render_template, request

# ──────────────────────────────────────────────
# Path konfigurasi
# ──────────────────────────────────────────────

DATA_DIR    = Path("data")
LOG_DIR     = Path("logs")

LOG_FILE    = LOG_DIR  / "app.log"
RETRAIN_LOG = LOG_DIR  / "retrain_log.csv"

ACTIVE_MODELS  = DATA_DIR / "svr_models_multistep.pkl"
ACTIVE_SCALERS = DATA_DIR / "scalers_y_multistep.pkl"
SCALER_FILE    = DATA_DIR / "scaler_params.csv"
TEST_RAW       = DATA_DIR / "data testing.csv"

HORIZONS = 5  # ← satu tempat, kalau mau ganti tinggal di sini

WIB = ZoneInfo("Asia/Jakarta")

# ──────────────────────────────────────────────
# Setup logging
# ──────────────────────────────────────────────

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("app")

# ──────────────────────────────────────────────
# Flask
# ──────────────────────────────────────────────

app = Flask(__name__)

# ──────────────────────────────────────────────
# Load model
# ──────────────────────────────────────────────

def load_models():
    if not ACTIVE_MODELS.exists() or not ACTIVE_SCALERS.exists():
        log.warning("Model aktif belum ada. Jalankan multistep.py terlebih dahulu.")
        return None, None
    models    = joblib.load(ACTIVE_MODELS)
    scalers_y = joblib.load(ACTIVE_SCALERS)
    log.info("Model multistep berhasil dimuat.")
    return models, scalers_y


models_cache, scalers_cache = load_models()

# ──────────────────────────────────────────────
# Fungsi prediksi
# ──────────────────────────────────────────────

def get_predictions():
    if models_cache is None:
        return None, None, None

    scaler_df = pd.read_csv(SCALER_FILE)

    def get_scale(col):
        row = scaler_df[scaler_df["kolom"] == col].iloc[0]
        return row["min_train"], row["max_train"]

    h_min, h_max = get_scale("High")
    l_min, l_max = get_scale("Low")

    raw        = pd.read_csv(TEST_RAW, index_col="Date", parse_dates=True)
    last_high  = raw["High"].iloc[-1]
    last_low   = raw["Low"].iloc[-1]
    last_close = raw["Close"].iloc[-1]
    last_date  = raw.index[-1]

    high_norm = (last_high - h_min) / (h_max - h_min)
    low_norm  = (last_low  - l_min) / (l_max  - l_min)
    X_future  = np.array([[high_norm, low_norm]])

    future_dates = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1), periods=HORIZONS  # ← pakai HORIZONS
    )

    predictions = []
    for h in range(1, HORIZONS + 1):  # ← pakai HORIZONS
        y_pred = scalers_cache[h].inverse_transform(
            models_cache[h].predict(X_future).reshape(-1, 1)
        ).ravel()[0]
        predictions.append({
            "horizon"   : f"t+{h}",
            "tanggal"   : future_dates[h - 1].strftime("%d %b %Y"),
            "close_pred": round(float(y_pred), 2),
        })

    return predictions, last_close, last_date


def get_historical(days: int = 30):
    raw  = pd.read_csv(TEST_RAW, index_col="Date", parse_dates=True)
    hist = raw["Close"].tail(days)
    return {
        "dates" : [d.strftime("%d %b %Y") for d in hist.index],
        "values": [round(float(v), 2) for v in hist.values],
    }


def get_last_mape():
    if not RETRAIN_LOG.exists():
        return "N/A"
    df = pd.read_csv(RETRAIN_LOG)
    if df.empty:
        return "N/A"
    return f"{df['avg_mape'].iloc[-1]:.4f}%"

# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route("/")
def dashboard():
    predictions, last_close, last_date = get_predictions()
    last_mape = get_last_mape()

    if predictions:
        pred_values  = [p["close_pred"] for p in predictions]
        pred_high    = f"{max(pred_values):,.2f}"
        pred_low     = f"{min(pred_values):,.2f}"
        last_close_f = f"{last_close:,.2f}"
        last_date_s  = last_date.strftime("%d %b %Y")
    else:
        pred_high = pred_low = last_close_f = last_date_s = "N/A"

    log.info(f"Dashboard diakses — {datetime.now(WIB).strftime('%Y-%m-%d %H:%M:%S')} WIB")

    return render_template(
        "dashboard.html",
        predictions  = predictions or [],
        last_close   = last_close_f,
        last_date    = last_date_s,
        pred_high    = pred_high,
        pred_low     = pred_low,
        last_mape    = last_mape,
        now          = datetime.now(WIB).strftime("%d %b %Y, %H:%M WIB"),
    )


@app.route("/history")
def history():
    records = []
    if RETRAIN_LOG.exists():
        df      = pd.read_csv(RETRAIN_LOG)
        records = df.to_dict("records")
    log.info(f"Riwayat diakses — {datetime.now(WIB).strftime('%Y-%m-%d %H:%M:%S')} WIB")
    return render_template(
        "history.html",
        records = records,
        now     = datetime.now(WIB).strftime("%d %b %Y, %H:%M WIB"),
    )


@app.route("/log")
def log_page():
    lines = []
    if LOG_FILE.exists():
        with open(LOG_FILE, encoding="utf-8") as f:
            lines = [l.rstrip() for l in f.readlines()[-100:]]
    return render_template(
        "log.html",
        lines = lines,
        now   = datetime.now(WIB).strftime("%d %b %Y, %H:%M WIB"),
    )


@app.route("/api/chart")
def api_chart():
    days = int(request.args.get("days", 30))
    hist = get_historical(days)
    predictions, _, _ = get_predictions()

    pred_dates  = [p["tanggal"]    for p in predictions] if predictions else []
    pred_values = [p["close_pred"] for p in predictions] if predictions else []

    return jsonify({
        "hist_dates" : hist["dates"],
        "hist_values": hist["values"],
        "pred_dates" : pred_dates,
        "pred_values": pred_values,
    })


@app.route("/retrain", methods=["POST"])
def retrain():
    log.info("=== RETRAIN MANUAL DIMULAI ===")
    try:
        from retrain import run_retrain
        result = run_retrain()

        global models_cache, scalers_cache
        models_cache, scalers_cache = load_models()

        log.info(f"Retrain manual selesai. Avg MAPE: {result['avg_mape']:.4f}%")
        return jsonify({
            "status"    : "ok",
            "message"   : f"Retrain selesai. Avg MAPE: {result['avg_mape']:.4f}%",
            "avg_mape"  : result["avg_mape"],
            "model_file": result["model_file"],
        })
    except Exception as e:
        log.error(f"Retrain manual gagal: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500

# ──────────────────────────────────────────────
# Scheduler
# ──────────────────────────────────────────────

def scheduled_retrain():
    log.info("=== RETRAIN TERJADWAL (Senin 09:00 WIB) DIMULAI ===")
    try:
        from retrain import run_retrain
        result = run_retrain()
        global models_cache, scalers_cache
        models_cache, scalers_cache = load_models()
        log.info(f"Retrain terjadwal selesai. Avg MAPE: {result['avg_mape']:.4f}%")
    except Exception as e:
        log.error(f"Retrain terjadwal gagal: {e}", exc_info=True)


def scheduled_update():
    predictions, last_close, _ = get_predictions()
    if predictions:
        log.info(
            f"[UPDATE HARIAN 08:00] Sistem aktif. "
            f"Referensi Close: {last_close:,.2f} IDR. "
            f"Prediksi t+1: {predictions[0]['close_pred']:,.2f} IDR"
        )
    else:
        log.warning("[UPDATE HARIAN 08:00] Model belum tersedia.")


scheduler = BackgroundScheduler(timezone=WIB)
scheduler.add_job(
    scheduled_retrain,
    CronTrigger(day_of_week="mon", hour=9, minute=0, timezone=WIB),
    id="weekly_retrain",
    name="Retrain Mingguan (Senin 09:00 WIB)",
)
scheduler.add_job(
    scheduled_update,
    CronTrigger(day_of_week="mon-fri", hour=8, minute=0, timezone=WIB),
    id="daily_update",
    name="Update Prediksi Harian (08:00 WIB)",
)
scheduler.start()
log.info("Scheduler aktif — retrain: Senin 09:00 | update: Senin-Jumat 08:00 WIB")

# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import os
    log.info("=== APLIKASI DIMULAI ===")
    port = int(os.environ.get("PORT", 5001))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)