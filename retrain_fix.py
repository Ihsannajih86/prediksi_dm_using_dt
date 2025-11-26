#!/usr/bin/env python3
"""
retrain_fix.py — Script untuk retrain model dengan perbaikan preprocessing (robust).

Fungsi:
- Cari folder Backend/backend
- Panggil train_and_save (mendukung path atau pandas.DataFrame)
- Tampilkan meta (termasuk test_accuracy bila tersedia)
- Jalankan smoke-test predict_single menggunakan fitur aktual (ALL_FEATURES) bila tersedia
- Tampilkan lokasi model bundle yang tersimpan (best-effort)
"""

import sys
import traceback
from pathlib import Path
import inspect

def find_backend_dir(root: Path):
    candidates = [root / "Backend", root / "backend", root]
    for p in candidates:
        if p.is_dir() and ((p / "model").exists() or (p / "routes").exists() or (p / "config.py").exists()):
            return p
    # fallback
    for p in candidates[:2]:
        if p.exists() and p.is_dir():
            return p
    return None

def flexible_train(train_func, dataset_path: Path):
    """Panggil train_func, pass DataFrame jika perlu, atau path/str sebaliknya."""
    sig = inspect.signature(train_func)
    params = list(sig.parameters.values())
    expects_df = False
    if params:
        p0 = params[0]
        pname = p0.name.lower()
        ann = p0.annotation
        if pname in ("df", "dataframe", "data"):
            expects_df = True
        elif ann != inspect._empty and "dataframe" in str(ann).lower():
            expects_df = True

    if expects_df:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        return train_func(df)
    else:
        try:
            return train_func(dataset_path)
        except TypeError:
            return train_func(str(dataset_path))

def main():
    root = Path(__file__).resolve().parent
    print("🔧 Starting retrain_fix... (searching backend folder)")

    backend_dir = find_backend_dir(root)
    if not backend_dir:
        print("❌ Could not locate Backend directory. Expected 'Backend/' or 'backend/' in project root.")
        return 2
    print(f"ℹ️ Backend folder: {backend_dir}")

    # ensure imports work
    for p in (str(backend_dir), str(root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    # try load config (optional)
    config = None
    for name in ("Backend.config", "backend.config", "config"):
        try:
            config = __import__(name, fromlist=["*"])
            print(f"ℹ️ Loaded config module: {name}")
            break
        except Exception:
            config = None

    # determine dataset path
    dataset_path = None
    if config and hasattr(config, "DIABETES_CSV"):
        try:
            ds = Path(getattr(config, "DIABETES_CSV"))
            if ds.exists():
                dataset_path = ds
        except Exception:
            pass

    if dataset_path is None:
        # common locations
        candidates = [
            backend_dir / "data" / "diabetes.csv",
            root / "Backend" / "data" / "diabetes.csv",
            root / "backend" / "data" / "diabetes.csv",
            root / "data" / "diabetes.csv"
        ]
        for c in candidates:
            if c.exists():
                dataset_path = c
                break

    if dataset_path is None:
        print("❌ Could not find dataset 'diabetes.csv' in common locations. Please place it in Backend/data/diabetes.csv")
        return 3

    print(f"📁 Using dataset: {dataset_path}")

    # import decision_tree_model
    dt_mod = None
    tried = []
    for name in ("Backend.model.decision_tree_model", "backend.model.decision_tree_model", "model.decision_tree_model", "decision_tree_model"):
        tried.append(name)
        try:
            dt_mod = __import__(name, fromlist=["*"])
            print(f"ℹ️ Imported module: {name}")
            break
        except Exception:
            dt_mod = None
    if dt_mod is None:
        print("❌ Failed to import decision_tree_model. Tried:", tried)
        return 4

    if not hasattr(dt_mod, "train_and_save"):
        print("❌ train_and_save not found in decision_tree_model module.")
        return 5
    train_fn = getattr(dt_mod, "train_and_save")

    # train
    print("🔄 Training model (this may take a while)...")
    try:
        meta = flexible_train(train_fn, dataset_path)
        if isinstance(meta, dict):
            acc = meta.get("test_accuracy")
            print(f"✅ Training completed. test_accuracy: {acc if acc is not None else '[not provided]'}")
        else:
            print("✅ Training completed. (train_and_save returned non-dict)")
    except Exception:
        print("❌ Error during training:")
        traceback.print_exc()
        return 6

    # determine model path (best-effort)
    model_paths = []
    if config:
        try:
            mb = getattr(config, "MODEL_BUNDLE_PATH", None)
            if mb:
                model_paths.append(Path(mb))
        except Exception:
            pass
    model_paths.append(backend_dir / "models" / "decision_tree_bundle.pkl")
    model_paths.append(backend_dir / "models" / "decision_tree_model.pkl")
    model_paths.append(root / "models" / "decision_tree_bundle.pkl")

    found_model = None
    for p in model_paths:
        if p.exists():
            found_model = p
            break

    if found_model:
        print(f"💾 Model bundle saved at: {found_model}")
    else:
        print("⚠️ Could not locate model bundle automatically. Check your model save path in decision_tree_model.")

    # prepare prediction smoke-test
    predict_fn = getattr(dt_mod, "predict_single", None)
    if not predict_fn:
        print("⚠️ predict_single not found in decision_tree_model — skipping smoke-test.")
        return 0

    # try to obtain ALL_FEATURES from preprocess or meta
    ALL_FEATURES = None
    try:
        pp = None
        for name in ("Backend.model.preprocess", "backend.model.preprocess", "model.preprocess", "preprocess"):
            try:
                pp = __import__(name, fromlist=["*"])
                if hasattr(pp, "ALL_FEATURES"):
                    ALL_FEATURES = getattr(pp, "ALL_FEATURES")
                    print(f"ℹ️ Found ALL_FEATURES in {name}")
                    break
            except Exception:
                pp = None
    except Exception:
        ALL_FEATURES = None

    if ALL_FEATURES is None and isinstance(meta, dict) and "features" in meta:
        ALL_FEATURES = meta["features"]
        print("ℹ️ Using features list from meta.")

    if ALL_FEATURES is None:
        # fallback feature list (dataset-specific), adjust as needed
        ALL_FEATURES = [
            "age","gender","pulse_rate","systolic_bp","diastolic_bp","glucose",
            "height","weight","bmi","family_diabetes","hypertensive","family_hypertension",
            "cardiovascular_disease","stroke"
        ]
        print("⚠️ ALL_FEATURES not found; using fallback feature list.")

    # build sample with reasonable defaults
    sample = {}
    for feat in ALL_FEATURES:
        f = feat.lower()
        if "age" in f:
            sample[feat] = 45
        elif f in ("gender","sex"):
            sample[feat] = "male"
        elif "pulse" in f:
            sample[feat] = 72
        elif "systolic" in f:
            sample[feat] = 120
        elif "diastolic" in f:
            sample[feat] = 80
        elif "glucose" in f:
            sample[feat] = 110
        elif "height" in f:
            sample[feat] = 170
        elif "weight" in f:
            sample[feat] = 70
        elif "bmi" in f:
            sample[feat] = 24.2
        elif f in ("family_diabetes","family_hypertension","hypertensive","cardiovascular_disease","stroke"):
            sample[feat] = 0
        else:
            sample[feat] = 0

    print("🧪 Running prediction smoke-test with sample:", sample)
    try:
        out = predict_fn(sample)
        print("✅ Prediction smoke-test success. Output keys:", list(out.keys()) if isinstance(out, dict) else "[non-dict]")
        if isinstance(out, dict):
            prob = out.get("probability") or out.get("probability_pct") or out.get("prob")
            if prob is not None:
                print(f"   Probability: {prob}")
            print(f"   Prediction label/key preview: { {k: out.get(k) for k in ('prediction','label') if k in out} }")
    except Exception:
        print("❌ Prediction smoke-test failed:")
        traceback.print_exc()
        return 7

    print("\n🎉 retrain_fix completed successfully.")
    return 0

if __name__ == "__main__":
    rc = main()
    if rc == 0:
        print("✅ Done.")
    else:
        print(f"❌ Finished with exit code {rc}.")
    sys.exit(rc)
