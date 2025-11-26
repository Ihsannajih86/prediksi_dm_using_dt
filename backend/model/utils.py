# Backend/utils.py
"""
Utility untuk logging prediksi model.

Versi ini lebih robust:
- Header CSV selalu konsisten berdasarkan ALL_FEATURES.
- Payload boleh tidak lengkap → nilai hilang ditulis sebagai None.
- Jika logging gagal, dicatat ke prediction_log_error.txt (tidak mematikan API).
"""

import csv
from datetime import datetime
from pathlib import Path

from ..config import DATA_DIR

# use pathlib for paths
DATA_DIR_PATH = Path(DATA_DIR)
PRED_LOG = DATA_DIR_PATH / "prediction_log.csv"
ERROR_LOG = DATA_DIR_PATH / "prediction_log_error.txt"

# Import fitur dari preprocessor (module is sibling in same package)
try:
    from .preprocess import ALL_FEATURES
except Exception:
    ALL_FEATURES = []  # fallback: kosong, tidak akan crash


def log_prediction(features: dict, prediction: int, probability: float):
    """
    Logging prediksi:
    - features: payload input user
    - prediction: 0/1
    - probability: float

    CSV akan berisi:
    timestamp, <ALL_FEATURES>, prediction, probability
    """

    try:
        # Pastikan folder ada
        DATA_DIR_PATH.mkdir(parents=True, exist_ok=True)

        # Tentukan header CSV dengan urutan tetap
        header = ["timestamp"] + ALL_FEATURES + ["prediction", "probability"]

        # Isi value berdasarkan ALL_FEATURES agar tidak acak
        feature_values = [features.get(f, None) for f in ALL_FEATURES]

        row = [datetime.utcnow().isoformat() + "Z"] + feature_values + [prediction, probability]

        # Cek apakah perlu menulis header
        write_header = not PRED_LOG.exists()

        with PRED_LOG.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(header)
            writer.writerow(row)

    except Exception as e:
        # Fallback jika terjadi error (tidak boleh menghentikan prediksi)
        try:
            with ERROR_LOG.open("a", encoding="utf-8") as ef:
                ef.write(f"[{datetime.utcnow().isoformat()}] Logging Error: {e}\n")
        except Exception:
            pass  # total fallback
