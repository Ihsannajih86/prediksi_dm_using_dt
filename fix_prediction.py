#!/usr/bin/env python3
"""
fix_prediction.py — Robust retrain + smoke-test script.

Fitur:
- Mendeteksi project root dan folder 'Backend' atau 'backend'.
- Menghapus model bundle & meta sesuai Backend.config (jika tersedia), atau fallback ke paths umum.
- Memanggil train_and_save secara fleksibel (menerima path atau pandas.DataFrame).
- Melakukan test prediction dengan contoh payload berdasarkan ALL_FEATURES.
- Menampilkan pesan dan traceback saat terjadi error.
"""

from pathlib import Path
import sys
import os
import shutil
import inspect
import traceback

def find_backend_dir(root: Path):
    """Cari folder Backend atau backend di dalam root (atau root sendiri jika cocok)."""
    candidates = [
        root / "Backend",
        root / "backend",
        root  # in case user runs script from inside backend folder
    ]
    for c in candidates:
        if c.is_dir():
            # ensure it's not root pointing to unrelated folder
            # accept if contains model/ or routes/ or config.py
            if (c / "model").exists() or (c / "routes").exists() or (c / "config.py").exists():
                return c
    # fallback: pick first existing Backend/backend subdir
    for c in candidates[:2]:
        if c.exists():
            return c
    return None

def safe_import_module(mod_name, search_paths):
    """Coba import modul dengan menambahkan search_paths ke sys.path terlebih dahulu."""
    original_sys_path = sys.path.copy()
    try:
        for p in reversed(search_paths):
            sp = str(p)
            if sp not in sys.path:
                sys.path.insert(0, sp)
        __import__(mod_name)
        return sys.modules[mod_name]
    except Exception:
        # restore
        sys.path[:] = original_sys_path
        raise

def delete_if_exists(p: Path):
    try:
        if p.exists():
            p.unlink()
            print(f"✅ Deleted: {p}")
    except Exception as e:
        print(f"⚠️ Failed delete {p}: {e}")

def main():
    print("🔧 Running fix_prediction (robust) ...")
    root = Path(__file__).resolve().parent

    backend_dir = find_backend_dir(root)
    if backend_dir is None:
        print("❌ Could not locate Backend folder. Expected 'Backend/' or 'backend/' in project root.")
        print(f"Current dir: {root}")
        return 1

    print(f"ℹ️ Using backend folder: {backend_dir}")

    # Prepare sys.path so imports like 'from backend.model...' or 'from Backend.model...' work
    # Add project root and backend_dir to sys.path
    paths_to_add = [str(root), str(backend_dir)]
    for p in reversed(paths_to_add):
        if p not in sys.path:
            sys.path.insert(0, p)

    # Try import config to get model paths if available
    config = None
    config_module_names = ["Backend.config", "backend.config", "config"]
    for name in config_module_names:
        try:
            config = __import__(name, fromlist=["*"])
            print(f"ℹ️ Loaded config module: {name}")
            break
        except Exception:
            continue

    # If config loaded, try to get MODEL_BUNDLE_PATH & MODEL_META_PATH & DIABETES_CSV
    model_bundle_candidates = []
    model_meta_candidates = []
    dataset_candidate = None
    if config:
        try:
            mb = getattr(config, "MODEL_BUNDLE_PATH", None)
            mm = getattr(config, "MODEL_META_PATH", None)
            ds = getattr(config, "DIABETES_CSV", None)
            if mb:
                model_bundle_candidates.append(Path(mb))
            if mm:
                model_meta_candidates.append(Path(mm))
            if ds:
                dataset_candidate = Path(ds)
        except Exception:
            pass

    # Fallback common locations (both Backend and backend)
    fallback_bundle = backend_dir / "models" / "decision_tree_bundle.pkl"
    fallback_meta = backend_dir / "models" / "decision_tree_meta.json"
    model_bundle_candidates.append(fallback_bundle)
    model_meta_candidates.append(fallback_meta)

    # 1) Delete old model files
    print("🧹 Removing existing model files (if any)...")
    for p in model_bundle_candidates:
        delete_if_exists(p)
    for p in model_meta_candidates:
        delete_if_exists(p)

    # 2) import train_and_save
    train_mod = None
    train_func = None
    predict_func = None
    dt_module_names = ["Backend.model.decision_tree_model", "backend.model.decision_tree_model", "model.decision_tree_model", "decision_tree_model"]
    for modname in dt_module_names:
        try:
            train_mod = __import__(modname, fromlist=["*"])
            print(f"ℹ️ Imported module: {modname}")
            break
        except Exception:
            # print(f"debug: cannot import {modname}")
            continue

    if not train_mod:
        print("❌ Could not import decision_tree_model module. Tried:", dt_module_names)
        return 1

    # fetch train_and_save and predict_single
    if hasattr(train_mod, "train_and_save"):
        train_func = getattr(train_mod, "train_and_save")
    else:
        print("❌ train_and_save not found in decision_tree_model")
        return 1

    if hasattr(train_mod, "predict_single"):
        predict_func = getattr(train_mod, "predict_single")
    else:
        print("⚠️ predict_single not found in decision_tree_model — prediction test will be skipped later.")

    # 3) Prepare dataset argument: try dataset_candidate from config, else search common paths
    dataset_path = None
    possible_dataset_paths = []
    if dataset_candidate:
        possible_dataset_paths.append(dataset_candidate)
    # common names
    possible_dataset_paths.extend([
        backend_dir / "data" / "diabetes.csv",
        backend_dir / "data" / "diabetes.csv",
        root / "Backend" / "data" / "diabetes.csv",
        root / "backend" / "data" / "diabetes.csv",
        root / "data" / "diabetes.csv",
    ])
    for p in possible_dataset_paths:
        if p and p.exists():
            dataset_path = p
            break

    if not dataset_path:
        print("❌ Could not find dataset 'diabetes.csv' in expected locations. Looked at:")
        for p in possible_dataset_paths:
            print("  -", p)
        return 1

    print(f"📂 Dataset found: {dataset_path}")

    # 4) Call train_and_save flexibly
    print("🔄 Calling train_and_save ...")
    try:
        sig = inspect.signature(train_func)
        # Determine whether the first parameter expects a pandas.DataFrame or a path
        expects_df = False
        # Heuristic: parameter name 'df' or 'dataframe' or annotation pandas.DataFrame
        params = list(sig.parameters.values())
        if len(params) >= 1:
            p0 = params[0]
            pname = p0.name.lower()
            ann = p0.annotation
            if pname in ("df", "dataframe", "data"):
                expects_df = True
            elif ann != inspect._empty and (str(ann).lower().find("dataframe") != -1 or "pandas" in str(ann).lower()):
                expects_df = True

        # Import pandas only if needed
        if expects_df:
            import pandas as pd
            df = pd.read_csv(dataset_path)
            print("ℹ️ train_and_save expects DataFrame -> passing pandas.DataFrame")
            meta = train_func(df)
        else:
            # try passing path as string or Path
            try:
                meta = train_func(dataset_path)  # let function accept Path or str
            except TypeError:
                # fallback: pass string path
                meta = train_func(str(dataset_path))
        # meta should be a dict
        if isinstance(meta, dict):
            acc = meta.get("test_accuracy", None)
            acc_str = f"{acc:.4f}" if isinstance(acc, float) else str(acc)
            print(f"✅ Training completed. Test accuracy: {acc_str}")
        else:
            print("⚠️ train_and_save returned non-dict meta. Inspect returned value:")
            print(meta)
    except Exception as e:
        print("❌ Error during training:")
        traceback.print_exc()
        return 1

    # 5) Save paths of newly created model (best effort: read config constants)
    # Attempt to determine model bundle path from config if available
    new_bundle_paths = []
    new_meta_paths = []
    if config:
        try:
            mb = getattr(config, "MODEL_BUNDLE_PATH", None)
            mm = getattr(config, "MODEL_META_PATH", None)
            if mb:
                new_bundle_paths.append(Path(mb))
            if mm:
                new_meta_paths.append(Path(mm))
        except Exception:
            pass
    new_bundle_paths.append(backend_dir / "models" / "decision_tree_bundle.pkl")
    new_meta_paths.append(backend_dir / "models" / "decision_tree_meta.json")

    print("📁 Model bundle candidates after training:")
    for p in new_bundle_paths:
        print(" -", p)

    # 6) Smoke test predict_single using ALL_FEATURES if available
    if predict_func:
        print("🧪 Running prediction smoke-test...")
        # try to import ALL_FEATURES from preprocess if available
        preprocess_mod = None
        preprocess_names = ["Backend.model.preprocess", "backend.model.preprocess", "model.preprocess", "preprocess"]
        ALL_FEATURES = None
        for name in preprocess_names:
            try:
                preprocess_mod = __import__(name, fromlist=["*"])
                if hasattr(preprocess_mod, "ALL_FEATURES"):
                    ALL_FEATURES = getattr(preprocess_mod, "ALL_FEATURES")
                    print(f"ℹ️ Found ALL_FEATURES in {name}")
                    break
            except Exception:
                continue

        # if still not found, try to get features from meta returned earlier
        if ALL_FEATURES is None:
            if isinstance(meta, dict) and "features" in meta:
                ALL_FEATURES = meta["features"]
                print("ℹ️ Using features from meta")
        if ALL_FEATURES is None:
            # last resort: use a safe default list (older PIMA-style)
            ALL_FEATURES = [
                "age","gender","pulse_rate","systolic_bp","diastolic_bp","glucose",
                "height","weight","bmi","family_diabetes","hypertensive","family_hypertension",
                "cardiovascular_disease","stroke"
            ]
            print("⚠️ ALL_FEATURES not found; falling back to default feature list.")

        # build a dummy sample with sensible defaults
        sample = {}
        for feat in ALL_FEATURES:
            fl = feat.lower()
            if "age" in fl:
                sample[feat] = 45
            elif fl in ("gender","sex"):
                sample[feat] = "male"
            elif "pulse" in fl:
                sample[feat] = 72
            elif "systolic" in fl:
                sample[feat] = 120
            elif "diastolic" in fl:
                sample[feat] = 80
            elif "glucose" in fl:
                sample[feat] = 110
            elif "height" in fl:
                sample[feat] = 170
            elif "weight" in fl:
                sample[feat] = 70
            elif "bmi" in fl:
                sample[feat] = 24.2
            elif fl in ("family_diabetes","family_hypertension","hypertensive","cardiovascular_disease","stroke"):
                sample[feat] = 0
            else:
                sample[feat] = 0

        try:
            out = predict_func(sample)
            if isinstance(out, dict):
                pr = out.get("probability") or out.get("probability_pct") or out.get("prob") or None
                print("✅ Prediction smoke-test success.")
                print("   Prediction output keys:", list(out.keys()))
                if pr is not None:
                    print(f"   Probability: {pr}")
            else:
                print("✅ Prediction function returned (non-dict) result:", out)
        except Exception:
            print("❌ Prediction smoke-test failed:")
            traceback.print_exc()
            return 1
    else:
        print("⚠️ predict_single not available; skipping prediction smoke-test.")

    print("\n🎉 fix_prediction completed successfully.")
    print("▶️ To start server: python -m Backend.app  (or run your usual start command).")
    return 0

if __name__ == "__main__":
    exit_code = main()
    if exit_code == 0:
        print("✅ All done.")
    else:
        print("❌ Completed with errors.")
    sys.exit(exit_code)
