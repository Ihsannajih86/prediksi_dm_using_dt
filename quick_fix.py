#!/usr/bin/env python
"""
quick_fix.py
Script sederhana untuk:
- Load DIABETES_CSV dari backend.config
- Train model dengan backend.model.decision_tree_model.train_and_save
- Print hasil meta
"""

from pathlib import Path
import sys
import traceback
import json


def main():
    # Root project = folder tempat script ini berada
    root = Path(__file__).resolve().parent

    # Pastikan root ada di sys.path supaya `backend` bisa di-import
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    try:
        from backend import config as cfg
        from backend.model.decision_tree_model import train_and_save
        import pandas as pd
    except Exception:
        print("❌ Gagal import backend.config atau backend.model.decision_tree_model.")
        traceback.print_exc()
        return 1

    # Ambil path dataset dari config
    csv_path = getattr(cfg, "DIABETES_CSV", None)
    if not csv_path:
        print("❌ DIABETES_CSV tidak didefinisikan di backend/config.py")
        return 2

    p = Path(csv_path)
    if not p.exists():
        print(f"❌ Dataset tidak ditemukan di: {p}")
        return 3

    print(f"📂 Menggunakan dataset: {p}")

    # Baca CSV
    try:
        df = pd.read_csv(p)
    except Exception:
        print("❌ Gagal membaca CSV.")
        traceback.print_exc()
        return 4

    # Training
    try:
        meta = train_and_save(df)
    except Exception:
        print("❌ Gagal melatih dan menyimpan model.")
        traceback.print_exc()
        return 5

    print("✅ Training selesai. Meta:")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.exit(rc)
