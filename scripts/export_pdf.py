#!/usr/bin/env python3
"""
export_pdf.py

Generate evaluation PDF for the trained Decision Tree model.

Features / fixes:
- Robust project-root / backend folder discovery.
- Loads model bundle via Backend.model.decision_tree_model.load_bundle() if available,
  otherwise falls back to common names.
- Loads dataset path from Backend.config.DIABETES_CSV if present, otherwise fallback to Backend/data/diabetes.csv.
- Determines FEATURES and TARGET from preprocessor or from typical defaults.
- Computes accuracy/precision/recall/f1 and confusion matrix, then writes a simple PDF using reportlab.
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

def load_bundle_flexible():
    """
    Try multiple import paths to load the model bundle.
    Prefer: Backend.model.decision_tree_model.load_bundle()
    Fallbacks: backend.model..., model..., model_bundle loader names.
    Return: (model, preprocessor, meta_dict)
    """
    tried = []
    dt_mod_names = [
        "Backend.model.decision_tree_model",
        "backend.model.decision_tree_model",
        "model.decision_tree_model",
    ]
    for modname in dt_mod_names:
        try:
            mod = __import__(modname, fromlist=["*"])
            if hasattr(mod, "load_bundle"):
                model, pre = mod.load_bundle()
                meta = {}
                # try to locate meta file or attributes
                return model, pre, meta
        except Exception as e:
            tried.append(modname)
    # last resort: try module 'model' with function load_model_bundle
    try:
        mod = __import__("model", fromlist=["*"])
        if hasattr(mod, "load_model_bundle"):
            bundle = mod.load_model_bundle()
            model = bundle.get("model") or bundle.get("estimator")
            pre = bundle.get("preprocessor") or bundle.get("imputer")
            meta = {k:v for k,v in bundle.items() if k not in ("model","preprocessor","estimator","imputer")}
            return model, pre, meta
    except Exception:
        pass
    raise ImportError(f"Could not load model bundle. Tried: {tried} and fallback options.")

def get_dataset_path(backend_dir: Path):
    # attempt to read config.DIABETES_CSV
    try:
        cfg = None
        for name in ("Backend.config", "backend.config", "config"):
            try:
                cfg = __import__(name, fromlist=["*"])
                break
            except Exception:
                cfg = None
        if cfg and hasattr(cfg, "DIABETES_CSV"):
            p = Path(getattr(cfg, "DIABETES_CSV"))
            if p.exists():
                return p
    except Exception:
        pass

    # fallback common locations
    cand = [
        backend_dir / "data" / "diabetes.csv",
        backend_dir.parent / "data" / "diabetes.csv",
        backend_dir / "diabetes.csv"
    ]
    for p in cand:
        if p and p.exists():
            return p
    raise FileNotFoundError("Dataset diabetes.csv not found in expected locations.")

def determine_features_and_target(preprocessor, model_meta, df_columns):
    """
    Determine FEATURES and TARGET:
    - If preprocessor has 'feature_order' / 'features' use that.
    - Else if model_meta contains 'features' use that.
    - Else fallback to intersection of common feature names with df_columns.
    Target: try diabetic / Outcome / outcome
    """
    FEATURES = None
    if preprocessor is not None:
        for attr in ("feature_order", "features", "preprocessor_features"):
            if hasattr(preprocessor, attr):
                FEATURES = list(getattr(preprocessor, attr))
                break

    if not FEATURES and isinstance(model_meta, dict) and "features" in model_meta:
        FEATURES = list(model_meta["features"])

    if not FEATURES:
        # common guess: columns except known target names
        common = ["age","gender","pulse_rate","systolic_bp","diastolic_bp","glucose","height","weight","bmi",
                  "family_diabetes","hypertensive","family_hypertension","cardiovascular_disease","stroke",
                  "pregnancies","bloodpressure","skinthickness","insulin","diabetespedigreefunction"]
        FEATURES = [c for c in df_columns if c.lower() in common]

    # Target detection
    target_candidates = ["diabetic","Diabetic","Outcome","outcome","label","y"]
    TARGET = None
    for t in target_candidates:
        if t in df_columns:
            TARGET = t
            break
    if TARGET is None:
        # try to guess numeric 0/1 column not in features
        for c in df_columns:
            if c not in FEATURES:
                # leave detection to later (we'll raise if not found)
                pass
    return FEATURES, TARGET

def generate_pdf(output_path: Path, meta: dict, eval_summary: dict, cmatrix):
    try:
        from reportlab.pdfgen import canvas
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import cm
    except Exception as e:
        raise RuntimeError("reportlab is required to generate PDF. Install with `pip install reportlab`.") from e

    c = canvas.Canvas(str(output_path), pagesize=A4)
    w, h = A4
    margin_x = 2 * cm
    y = h - 2 * cm

    # Header
    c.setFont("Helvetica-Bold", 18)
    c.drawString(margin_x, y, "Laporan Evaluasi Model — Diabetes Mellitus")
    y -= 1.2 * cm

    # Metadata
    c.setFont("Helvetica", 12)
    ver = meta.get("model_version", meta.get("version", "v1"))
    c.drawString(margin_x, y, f"Model Version : {ver}")
    y -= 0.6 * cm
    ta = meta.get("test_accuracy", eval_summary.get("accuracy", 0.0))
    c.drawString(margin_x, y, f"Test Accuracy (saved) : {float(ta):.4f}")
    y -= 1.0 * cm

    # Eval summary
    c.setFont("Helvetica-Bold", 14)
    c.drawString(margin_x, y, "Evaluasi Ulang pada Dataset:")
    y -= 1.0 * cm
    c.setFont("Helvetica", 12)
    c.drawString(margin_x, y, f"Akurasi  : {eval_summary['accuracy']:.4f}")
    y -= 0.6 * cm
    c.drawString(margin_x, y, f"Precision: {eval_summary['precision']:.4f}")
    y -= 0.6 * cm
    c.drawString(margin_x, y, f"Recall   : {eval_summary['recall']:.4f}")
    y -= 0.6 * cm
    c.drawString(margin_x, y, f"F1 Score : {eval_summary['f1']:.4f}")
    y -= 1.0 * cm

    # Confusion matrix
    c.setFont("Helvetica-Bold", 14)
    c.drawString(margin_x, y, "Confusion Matrix:")
    y -= 1.0 * cm
    c.setFont("Helvetica", 12)
    cm_lines = [", ".join(map(str, row)) for row in cmatrix.tolist()]
    for line in cm_lines:
        if y < 3 * cm:
            c.showPage()
            y = h - 2 * cm
            c.setFont("Helvetica", 12)
        c.drawString(margin_x, y, line)
        y -= 0.6 * cm

    # Footer
    c.setFont("Helvetica-Oblique", 10)
    c.drawString(margin_x, 1.5 * cm, "Catatan: Laporan evaluasi model — bukan diagnosis medis.")
    c.save()

def main():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]  # project root (one above scripts/)
    backend_dir = find_backend_dir(PROJECT_ROOT)
    if backend_dir is None:
        print("❌ Could not find Backend folder. Place this script under Backend/scripts/ or adjust paths.")
        return 1

    # ensure backend importable
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))

    # locate dataset
    try:
        dataset_path = get_dataset_path(backend_dir)
    except Exception as e:
        print("❌ Dataset not found:", e)
        return 2

    print(f"📂 Dataset used: {dataset_path}")

    # load bundle
    try:
        model, pre, meta = load_bundle_flexible()
    except Exception as e:
        print("❌ Failed to load model bundle:", e)
        traceback.print_exc()
        return 3

    # load dataset (pandas)
    try:
        import pandas as pd
        df = pd.read_csv(dataset_path)
    except Exception as e:
        print("❌ Failed to read dataset CSV:", e)
        traceback.print_exc()
        return 4

    # determine features and target
    FEATURES, TARGET = determine_features_and_target(pre, meta, list(df.columns))
    if not FEATURES:
        print("❌ Could not determine FEATURES.")
        return 5
    if not TARGET:
        # try common names
        for cand in ("diabetic","Diabetic","Outcome","outcome","label","y"):
            if cand in df.columns:
                TARGET = cand
                break
    if not TARGET:
        print("❌ Could not determine TARGET column (looked for diabetic/Outcome/etc).")
        return 6

    print(f"ℹ️ Using FEATURES: {FEATURES}")
    print(f"ℹ️ Using TARGET: {TARGET}")

    # build X/y
    X_df = df[[c for c in FEATURES if c in df.columns]].copy()
    y = df[TARGET].copy()

    # if preprocessor exists, transform; else assume X_df is ready
    try:
        if pre is not None and hasattr(pre, "transform"):
            X_proc = pre.transform(X_df)
        else:
            # try to handle if pre is an imputer (like SimpleImputer)
            if pre is not None and hasattr(pre, "transform"):
                X_proc = pre.transform(X_df)
            else:
                X_proc = X_df.values
    except Exception:
        # try fit_transform if transform fails
        try:
            if pre is not None and hasattr(pre, "fit_transform"):
                X_proc = pre.fit_transform(X_df)
            else:
                X_proc = X_df.values
        except Exception:
            print("❌ Preprocessor failed to transform X. Traceback:")
            traceback.print_exc()
            return 7

    # train/test split for evaluation (use deterministic split)
    try:
        from sklearn.model_selection import train_test_split
        Xtr, Xte, ytr, yte = train_test_split(X_proc, y, test_size=0.25, random_state=42, stratify=y if len(y.unique())>1 else None)
    except Exception:
        # fallback: no stratify
        Xtr, Xte, ytr, yte = train_test_split(X_proc, y, test_size=0.25, random_state=42)

    # if model expects specific shape, ensure Xte is numpy
    try:
        import numpy as np
        Xte = np.asarray(Xte)
    except Exception:
        pass

    # predictions
    try:
        ypred = model.predict(Xte)
    except Exception:
        print("❌ model.predict failed. Traceback:")
        traceback.print_exc()
        return 8

    # metrics
    try:
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
        acc = accuracy_score(yte, ypred)
        prec = precision_score(yte, ypred, zero_division=0)
        rec = recall_score(yte, ypred, zero_division=0)
        f1 = f1_score(yte, ypred, zero_division=0)
        cm = confusion_matrix(yte, ypred)
    except Exception:
        print("❌ Failed to compute metrics:")
        traceback.print_exc()
        return 9

    eval_summary = {"accuracy": float(acc), "precision": float(prec), "recall": float(rec), "f1": float(f1)}
    print("✅ Evaluation summary:", eval_summary)
    print("Confusion matrix:\n", cm)

    # prepare meta dict for PDF
    meta_out = {}
    if isinstance(meta, dict):
        meta_out = meta
    else:
        # try to extract some info if pre or model carries attributes
        meta_out = {"model_version": getattr(model, "version", "v1"), "test_accuracy": getattr(model, "test_accuracy", None)}

    # output PDF path
    output_pdf = PROJECT_ROOT / "evaluation_report.pdf"
    try:
        generate_pdf(output_pdf, meta_out, eval_summary, cm)
        print(f"✅ PDF generated at: {output_pdf}")
    except Exception:
        print("❌ Failed to generate PDF:")
        traceback.print_exc()
        return 10

    return 0

if __name__ == "__main__":
    rc = main()
    sys.exit(rc)
