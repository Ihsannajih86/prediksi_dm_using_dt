#!/usr/bin/env python3
"""
Backend/Scripts/evaluate_model.py

Evaluasi model yang tersimpan:
- Mencari dataset berdasarkan Backend.config.DIABETES_CSV (jika ada) atau fallback ke Backend/data/diabetes.csv
- Memuat model bundle (model + preprocessor) via load_bundle()
- Menentukan feature set secara dinamis (preprocessor.feature_order atau meta/features)
- Menentukan nama kolom target secara heuristik (diabetic / Outcome / outcome)
- Menghitung: accuracy, AUC (jika predict_proba), confusion matrix, classification report
- Print ringkasan dan simpan JSON report ke Backend/data/eval_report.json (opsional)
"""

import sys
import json
import traceback
from pathlib import Path

def find_backend_dir(root: Path):
    for candidate in (root / "Backend", root / "backend", root):
        if candidate.is_dir() and ((candidate / "model").exists() or (candidate / "routes").exists() or (candidate / "config.py").exists()):
            return candidate
    return None

def main():
    import pandas as pd
    from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report

    root = Path(__file__).resolve().parent.parent  # Scripts/ is inside Backend/ probably
    backend_dir = find_backend_dir(root)
    if backend_dir is None:
        print("❌ Could not find Backend folder (Backend/ or backend/). Aborting.")
        return 1

    # ensure imports work
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    # try load config to get dataset path
    DIABETES_CSV = None
    try:
        # try Backend.config or backend.config
        cfg = None
        for name in ("Backend.config", "backend.config", "config"):
            try:
                cfg = __import__(name, fromlist=["*"])
                break
            except Exception:
                cfg = None
        if cfg and hasattr(cfg, "DIABETES_CSV"):
            DIABETES_CSV = Path(getattr(cfg, "DIABETES_CSV"))
    except Exception:
        DIABETES_CSV = None

    # fallback dataset locations
    candidates = [
        DIABETES_CSV,
        backend_dir / "data" / "diabetes.csv",
        root / "Backend" / "data" / "diabetes.csv",
        root / "backend" / "data" / "diabetes.csv",
        root / "data" / "diabetes.csv",
    ]
    dataset_path = None
    for c in candidates:
        if c and Path(c).exists():
            dataset_path = Path(c)
            break

    if dataset_path is None:
        print("❌ Dataset 'diabetes.csv' not found in expected locations. Checked:")
        for c in candidates:
            print("  -", c)
        return 2

    print(f"📂 Using dataset: {dataset_path}")

    # import model loader
    dt_mod = None
    tried = []
    for name in ("Backend.model.decision_tree_model", "backend.model.decision_tree_model", "model.decision_tree_model"):
        try:
            dt_mod = __import__(name, fromlist=["*"])
            break
        except Exception as e:
            tried.append(name)
            dt_mod = None
    if dt_mod is None:
        print("❌ Could not import decision_tree_model. Tried:", tried)
        return 3

    if not hasattr(dt_mod, "load_bundle"):
        print("❌ decision_tree_model does not expose load_bundle().")
        return 4

    try:
        model, pre = dt_mod.load_bundle()
    except Exception:
        print("❌ Failed to load model bundle. Ensure you ran training and model bundle exists.")
        traceback.print_exc()
        return 5

    # determine feature columns expected by preprocessor
    feature_cols = None
    if hasattr(pre, "feature_order"):
        feature_cols = list(pre.feature_order)
    else:
        # try common attributes
        for attr in ("feature_order", "features", "preprocessor_features"):
            if hasattr(pre, attr):
                feature_cols = list(getattr(pre, attr))
                break

    # load dataframe
    df = pd.read_csv(dataset_path)
    print("ℹ️ Dataset loaded. Rows:", len(df))

    # heuristically find target column
    target_candidates = ["diabetic", "Diabetic", "outcome", "Outcome", "label", "y"]
    target_col = None
    for t in target_candidates:
        if t in df.columns:
            target_col = t
            break
    if target_col is None:
        # last resort: check for numeric column with 0/1 values and small unique counts
        for col in df.columns:
            if df[col].dropna().isin([0,1]).all() and df[col].nunique() <= 2:
                target_col = col
                print(f"ℹ️ Guessed target column: {target_col}")
                break

    if target_col is None:
        print("❌ Could not determine target column. Please ensure CSV contains 'diabetic' or 'Outcome' column.")
        return 6

    print(f"🎯 Using target column: {target_col}")

    # If feature_cols not found, try to infer from dataset minus target
    if not feature_cols:
        print("⚠️ Preprocessor feature list not found. Inferring features from dataset (excluding target).")
        feature_cols = [c for c in df.columns if c != target_col]
    # ensure all feature_cols exist in df
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        print("⚠️ Some expected feature columns are missing from dataset:", missing)
        # fallback: use intersection
        feature_cols = [c for c in feature_cols if c in df.columns]
        print("ℹ️ Using available features:", feature_cols)

    X_df = df[feature_cols].copy()
    y = df[target_col].copy()

    # transform with preprocessor
    try:
        X_proc = pre.transform(X_df)
    except Exception:
        # try fit_transform if transform fails (pre might not be fitted)
        try:
            if hasattr(pre, "fit_transform"):
                X_proc = pre.fit_transform(X_df)
            else:
                raise
        except Exception:
            print("❌ Preprocessor transform failed. Inspect preprocessor and dataset compatibility.")
            traceback.print_exc()
            return 7

    # predictions
    try:
        y_pred = model.predict(X_proc)
    except Exception:
        print("❌ model.predict failed on processed X. Traceback:")
        traceback.print_exc()
        return 8

    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_proc)[:, 1]
        except Exception:
            y_proba = None

    # compute metrics
    try:
        acc = accuracy_score(y, y_pred)
    except Exception:
        print("❌ Failed to compute accuracy. Traceback:")
        traceback.print_exc()
        return 9

    cm = confusion_matrix(y, y_pred)
    auc = None
    if y_proba is not None:
        try:
            auc = roc_auc_score(y, y_proba)
        except Exception:
            auc = None

    cls_report = classification_report(y, y_pred, digits=4, zero_division=0)

    # print results
    print("\n=== EVALUATION RESULTS ===")
    print(f"Accuracy : {acc:.4f}")
    if auc is not None:
        print(f"AUC      : {auc:.4f}")
    else:
        print("AUC      : (not available)")
    print("Confusion matrix:")
    print(cm)
    print("\nClassification report:")
    print(cls_report)

    # save summary
    try:
        out = {
            "dataset": str(dataset_path),
            "n_samples": int(len(df)),
            "features_used": feature_cols,
            "target": target_col,
            "accuracy": float(acc),
            "auc": float(auc) if auc is not None else None,
            "confusion_matrix": cm.tolist(),
            "classification_report": cls_report
        }
        out_dir = backend_dir / "data"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "eval_report.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\n✅ Evaluation summary saved to: {out_file}")
    except Exception:
        print("⚠️ Failed to save eval_report.json:")
        traceback.print_exc()

    return 0

if __name__ == "__main__":
    rc = main()
    sys.exit(rc)
