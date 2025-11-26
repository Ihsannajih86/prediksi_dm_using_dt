#!/usr/bin/env python3
"""
Backend/scripts/train_model.py

Robust training script for Decision Tree model.

Usage:
  python train_model.py                 # use DIABETES_CSV from config or fallback
  python train_model.py --data path.csv --test_size 0.2 --random_state 123
"""

import sys
import argparse
import json
import traceback
from pathlib import Path
import inspect

def find_backend_dir(start: Path):
    candidates = [start / "Backend", start / "backend", start]
    for p in candidates:
        if p.is_dir() and ((p / "model").exists() or (p / "routes").exists() or (p / "config.py").exists()):
            return p
    # relaxed fallback
    for p in candidates[:2]:
        if p.exists() and p.is_dir():
            return p
    return None

def ensure_sys_path(project_root: Path, backend_dir: Path):
    pr = str(project_root.resolve())
    bd = str(backend_dir.resolve())
    for p in (bd, pr):
        if p not in sys.path:
            sys.path.insert(0, p)

def flexible_train_call(train_func, dataset_path: Path, test_size: float, random_state: int):
    """Call train_func with DataFrame or path depending on signature."""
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
        # call with df and named params if available
        try:
            return train_func(df, test_size=test_size, random_state=random_state)
        except TypeError:
            return train_func(df)
    else:
        # try with (path, test_size, random_state) or (str(path), ...)
        try:
            return train_func(str(dataset_path), test_size=test_size, random_state=random_state)
        except TypeError:
            try:
                return train_func(dataset_path, test_size=test_size, random_state=random_state)
            except TypeError:
                # try basic single-arg call
                return train_func(str(dataset_path))

def main(argv):
    parser = argparse.ArgumentParser(description="Train Decision Tree model (robust wrapper).")
    parser.add_argument("--data", "-d", help="Path to diabetes.csv (overrides config)")
    parser.add_argument("--test_size", type=float, default=0.25, help="Test split size (float)")
    parser.add_argument("--random_state", type=int, default=42, help="Random state for reproducibility")
    parser.add_argument("--save_meta", action="store_true", help="Save returned meta to MODEL_META_PATH from config if available")
    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parents[1]  # scripts/ is inside Backend/, so parent = Backend, parent.parent = project root
    backend_dir = find_backend_dir(project_root)
    if backend_dir is None:
        print("❌ Could not locate Backend folder. Expected 'Backend/' or 'backend/' in project root.")
        print(f"Current dir: {project_root}")
        return 2

    ensure_sys_path(project_root, backend_dir)

    # try load config to get default dataset/model paths
    cfg = None
    try:
        for nm in ("Backend.config", "backend.config", "config"):
            try:
                cfg = __import__(nm, fromlist=["*"])
                break
            except Exception:
                cfg = None
    except Exception:
        cfg = None

    dataset_path = None
    if args.data:
        dataset_path = Path(args.data)
    else:
        if cfg and hasattr(cfg, "DIABETES_CSV"):
            try:
                dataset_path = Path(getattr(cfg, "DIABETES_CSV"))
            except Exception:
                dataset_path = None

    if not dataset_path or not dataset_path.exists():
        # fallback locations
        candidates = [
            backend_dir / "data" / "diabetes.csv",
            project_root / "Backend" / "data" / "diabetes.csv",
            project_root / "backend" / "data" / "diabetes.csv",
            project_root / "data" / "diabetes.csv",
        ]
        for c in candidates:
            if c and c.exists():
                dataset_path = c
                break

    if not dataset_path or not dataset_path.exists():
        print("❌ Dataset 'diabetes.csv' not found. Provide --data path or place CSV at Backend/data/diabetes.csv")
        for c in candidates:
            print("  -", c)
        return 3

    print(f"📁 Using dataset: {dataset_path}")

    # import decision_tree_model
    train_mod = None
    tried = []
    mod_names = ("Backend.model.decision_tree_model", "backend.model.decision_tree_model", "model.decision_tree_model", "decision_tree_model")
    for nm in mod_names:
        try:
            train_mod = __import__(nm, fromlist=["*"])
            print(f"ℹ️ Imported module: {nm}")
            break
        except Exception:
            tried.append(nm)
            train_mod = None

    if train_mod is None:
        print("❌ Could not import decision_tree_model module. Tried:", tried)
        return 4

    if not hasattr(train_mod, "train_and_save"):
        print("❌ decision_tree_model.train_and_save not found.")
        return 5

    train_func = getattr(train_mod, "train_and_save")

    # call training
    print("🔄 Training model (this may take a while)...")
    try:
        meta = flexible_train_call(train_func, dataset_path, args.test_size, args.random_state)
    except Exception:
        print("❌ Error during training:")
        traceback.print_exc()
        return 6

    # print meta as JSON
    try:
        meta_json = json.dumps(meta, indent=2, default=str)
    except Exception:
        meta_json = str(meta)
    print("\n=== TRAINING METADATA ===")
    print(meta_json)

    # optionally save meta to config.MODEL_META_PATH
    if args.save_meta and cfg and hasattr(cfg, "MODEL_META_PATH"):
        try:
            meta_path = Path(getattr(cfg, "MODEL_META_PATH"))
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta if isinstance(meta, dict) else {"meta": meta}, f, indent=2, default=str)
            print(f"💾 Saved meta to: {meta_path}")
        except Exception:
            print("⚠️ Failed to save meta to MODEL_META_PATH:")
            traceback.print_exc()

    print("✅ Training finished.")
    return 0

if __name__ == "__main__":
    rc = main(sys.argv[1:])
    if rc != 0:
        print(f"❌ Exited with code {rc}")
    sys.exit(rc)
