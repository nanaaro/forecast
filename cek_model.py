"""
cek_model.py
------------
    python cek_model.py models/svr_models_20260629_090000.pkl
    python cek_model.py data/svr_models_multistep.pkl
"""

import sys
from pathlib import Path
from typing import Optional

import joblib


def cek_model(model_path: str, scaler_path: Optional[str] = None):
    model_path = Path(model_path)
    if not model_path.exists():
        print(f"❌ File tidak ditemukan: {model_path}")
        return

    print(f"=== Memuat model: {model_path.name} ===\n")
    models = joblib.load(model_path)

    print(f"Tipe objek        : {type(models)}")
    if isinstance(models, dict):
        print(f"Jumlah horizon    : {len(models)}")
        print(f"Key (horizon)     : {sorted(models.keys())}\n")

        for h in sorted(models.keys()):
            m = models[h]
            print(f"--- Horizon t+{h} ---")
            print(f"  Tipe model          : {type(m).__name__}")
            try:
                params = m.get_params()
                print(f"  Hyperparameter      : C={params.get('C')}, "
                      f"epsilon={params.get('epsilon')}, gamma={params.get('gamma')}, "
                      f"kernel={params.get('kernel')}")
            except AttributeError:
                print("  (Objek ini tidak punya get_params(), bukan model sklearn biasa)")

            try:
                n_sv = m.support_vectors_.shape[0]
                n_features = m.support_vectors_.shape[1]
                print(f"  Jumlah support vectors : {n_sv}")
                print(f"  Jumlah fitur input     : {n_features}")
            except AttributeError:
                print("  (Tidak ada atribut support_vectors_)")
            print()
    else:
        print("Objek bukan dict — ini kemungkinan model tunggal (one-step).")
        try:
            print(f"Hyperparameter: {models.get_params()}")
        except AttributeError:
            pass

    # Kalau ada file scaler pasangannya, tampilkan juga info range hasil scaling
    if scaler_path:
        scaler_path = Path(scaler_path)
        if scaler_path.exists():
            print(f"=== Memuat scaler: {scaler_path.name} ===\n")
            scalers_y = joblib.load(scaler_path)
            if isinstance(scalers_y, dict):
                for h in sorted(scalers_y.keys()):
                    s = scalers_y[h]
                    print(f"  Scaler horizon t+{h}: data_min_={s.data_min_}, data_max_={s.data_max_}")
        else:
            print(f"⚠️  File scaler tidak ditemukan: {scaler_path}")


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        model_arg = sys.argv[1]
    else:
        # Default: coba baca model AKTIF
        model_arg = "data/svr_models_multistep.pkl"
        print("(Tidak ada argumen, mencoba baca model aktif secara default)\n")

    # Coba tebak file scaler pasangannya secara otomatis
    scaler_arg = None
    if len(sys.argv) >= 3:
        scaler_arg = sys.argv[2]
    else:
        guess = model_arg.replace("svr_models_", "scalers_y_")
        if Path(guess).exists() and guess != model_arg:
            scaler_arg = guess

    cek_model(model_arg, scaler_arg)