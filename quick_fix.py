#!/usr/bin/env python3
"""
quick_fix.py — Quick fixer for import/train/run workflow.

Usage:
  python quick_fix.py                # train (using Backend/data/diabetes.csv) then run server (port from config or 8000)
  python quick_fix.py --train-only   # only train and exit
  python quick_fix.py --no-run       # train but don't start server
  python quick_fix.py --dataset /path/to/diabetes.csv
  python quick_fix.py --port 8001
"""

import sys
import argparse
import traceback
from pathlib import Path

def find_backend_dir(start: Path) -> Path | None:
    """Find Backend or backend folder under start (or start itself)."""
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
    """Ensure imports like 'backend.*' or 'Backend.*' work."""
    pr = str(project_root.resolve())
    bd = str(backend_dir.resolve())
    for p in (bd, pr):
        if p not in sys.path:
            sys.path.insert(0, p)

def flexible_train(train_func, dataset_path: Path):
    """
    Call train_func in a flexible way:
    - if it expects a DataFrame, pass pandas.DataFrame
    - else try passing Path or str
    Returns meta (if dict) or whatever train_func returns.
    """
    import inspect
    sig = inspect.signature(train_func)
    params = list(sig.parameters.values())
    expects_df = False
    if params:
        name0 = params[0].name.lower()
        ann = params[0].annotation
        if name0 in ("df", "dataframe", "df_") or (ann != inspect._empty and "dataframe" in str(ann).lower()):
            expects_df = True

    if expects_df:
        import pandas as pd
        df = pd.read_csv(dataset_path)
        return train_func(df)
    else:
        try:
            # try Path first
            return train_func(dataset_path)
        except TypeError:
            return train_func(str(dataset_path))

def main(argv: list[str]):
    parser = argparse.ArgumentParser(description="Quick fix: train model and optionally run server.")
    parser.add_argument("--dataset", "-d", help="Path to diabetes.csv (optional).")
    parser.add_argument("--train-only", action="store_true", help="Only train, do not start server.")
    parser.add_argument("--no-run", action="store_true", help="Do not start server after training.")
    parser.add_argument("--port", type=int, help="Override server port.")
    parser.add_argument("--host", type=str, help="Override server host.")
    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parent
    backend_dir = find_backend_dir(project_root)
    if backend_dir is None:
        print("❌ Could not locate Backend folder. Expected 'Backend/' or 'backend/' in project root.")
        print("Current dir:", project_root)
        return 2

    print(f"ℹ️ Backend dir: {backend_dir}")

    # make imports work
    ensure_sys_path(project_root, backend_dir)

    # try to read config if exists
    config = None
    try:
        # Try multiple module names
        for nm in ("Backend.config", "backend.config", "config"):
            try:
                config = __import__(nm, fromlist=["*"])
                print(f"ℹ️ Loaded config module: {nm}")
                break
            except Exception:
                continue
    except Exception:
        config = None

    # determine dataset path
    ds_path = None
    if args.dataset:
        ds_path = Path(args.dataset)
    else:
        # try config DIABETES_CSV
        if config and hasattr(config, "DIABETES_CSV"):
            try:
                ds_path = Path(getattr(config, "DIABETES_CSV"))
            except Exception:
                ds_path = None
        # fallback common locations
        if not ds_path or not ds_path.exists():
            cand = [
                backend_dir / "data" / "diabetes.csv",
                project_root / "Backend" / "data" / "diabetes.csv",
                project_root / "backend" / "data" / "diabetes.csv",
                project_root / "data" / "diabetes.csv"
            ]
            for p in cand:
                if p.exists():
                    ds_path = p
                    break

    if not ds_path or not ds_path.exists():
        print("❌ Dataset 'diabetes.csv' not found. Searched common locations.")
        if args.dataset:
            print("Tried path:", args.dataset)
        else:
            print("Looked in Backend/data/diabetes.csv and other common places.")
        return 3

    print(f"📂 Using dataset: {ds_path}")

    # import train function
    train_mod = None
    mod_names = ("Backend.model.decision_tree_model", "backend.model.decision_tree_model",
                 "model.decision_tree_model", "decision_tree_model")
    for nm in mod_names:
        try:
            train_mod = __import__(nm, fromlist=["*"])
            print(f"ℹ️ Imported module: {nm}")
            break
        except Exception:
            continue

    if not train_mod:
        print("❌ Could not import decision_tree_model module. Tried:", mod_names)
        return 4

    if not hasattr(train_mod, "train_and_save"):
        print("❌ train_and_save not found in decision_tree_model module.")
        return 5

    train_func = getattr(train_mod, "train_and_save")

    # 1) Train
    print("🔄 Training model (this may take a while)...")
    try:
        meta = flexible_train(train_func, ds_path)
        if isinstance(meta, dict):
            acc = meta.get("test_accuracy")
            if acc is not None:
                print(f"✅ Training finished — test_accuracy: {acc:.4f}")
            else:
                print("✅ Training finished (meta provided but no test_accuracy).")
        else:
            print("✅ Training finished (returned non-dict).")
    except Exception:
        print("❌ Error during training:")
        traceback.print_exc()
        return 6

    # if user only wanted train
    if args.train_only or args.no_run:
        print("ℹ️ Exiting without starting server (train-only / no-run).")
        return 0

    # 2) Run server (attempt to use config host/port)
    host = "0.0.0.0"
    port = 8000
    if config:
        try:
            host = getattr(config, "SERVER_HOST", host)
        except Exception:
            pass
        try:
            port = int(getattr(config, "SERVER_PORT", port))
        except Exception:
            pass
    # override by CLI
    if args.host:
        host = args.host
    if args.port:
        port = args.port

    # import create_app
    app_mod = None
    app_mod_names = ("Backend.app", "backend.app", "app")
    for nm in app_mod_names:
        try:
            app_mod = __import__(nm, fromlist=["*"])
            print(f"ℹ️ Imported app module: {nm}")
            break
        except Exception:
            continue

    if not app_mod or not hasattr(app_mod, "create_app"):
        print("❌ Could not import Flask create_app from Backend.app. Tried:", app_mod_names)
        return 7

    create_app = getattr(app_mod, "create_app")
    try:
        app = create_app()
        print("✅ Flask app created.")
    except Exception:
        print("❌ create_app() failed:")
        traceback.print_exc()
        return 8

    # Run app (use_reloader=False to avoid double execution)
    try:
        print(f"🚀 Starting server at http://{host}:{port}  (use Ctrl+C to stop)")
        app.run(host=host, port=port, debug=True, use_reloader=False)
    except Exception:
        print("❌ Failed to start Flask app:")
        traceback.print_exc()
        return 9

    return 0

if __name__ == "__main__":
    exit_code = main(sys.argv[1:])
    if exit_code == 0:
        print("✅ quick_fix completed.")
    else:
        print(f"❌ quick_fix completed with exit code {exit_code}.")
    sys.exit(exit_code)
