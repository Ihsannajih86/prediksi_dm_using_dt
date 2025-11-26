# Backend/model/decision_tree_model.py
import os
import json
from datetime import datetime
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from ..config import MODEL_BUNDLE_PATH, MODEL_META_PATH, DEFAULT_TEST_SIZE, DEFAULT_RANDOM_STATE, DIABETES_CSV
from .preprocess import Preprocessor, ALL_FEATURES, TARGET

def _maybe_apply_smote(X_train, y_train):
    try:
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=DEFAULT_RANDOM_STATE)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        return X_res, y_res, True
    except Exception:
        try:
            y_counts = y_train.value_counts()
            if len(y_counts) <= 1:
                return X_train, y_train, False
            maj_count = int(y_counts.max())
            df_train = X_train.copy()
            df_train["_y"] = y_train.values
            parts = []
            for val, cnt in y_counts.items():
                part = df_train[df_train["_y"] == val]
                if cnt < maj_count:
                    reps = int(np.ceil(maj_count / max(1, cnt)))
                    parts.append(pd.concat([part] * reps, ignore_index=True))
                else:
                    parts.append(part)
            df_aug = pd.concat(parts, ignore_index=True)
            y_res = df_aug["_y"]
            X_res = df_aug.drop(columns=["_y"])
            return X_res, y_res, False
        except Exception:
            return X_train, y_train, False

def _ensure_model_dirs():
    p = Path(MODEL_BUNDLE_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)

def _read_input_data(data):
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if isinstance(data, (str, Path)):
        return pd.read_csv(str(data))
    raise ValueError("data must be a pandas.DataFrame or a path to CSV")

def _normalize_target_series(s: pd.Series) -> pd.Series:
    # robust normalization: accept numbers, yes/no, true/false, bahasa indonesian variants
    if s.dtype.kind in ("i", "u", "b"):
        return s.astype(int)
    s_num = pd.to_numeric(s, errors="coerce")
    if s_num.notna().all():
        unique_vals = sorted(set(s_num.dropna().unique()))
        if set(unique_vals).issubset({0,1}):
            return s_num.astype(int)
        else:
            s_mapped = s_num.fillna(0).apply(lambda x: 1 if x != 0 else 0).astype(int)
            return s_mapped
    s_str = s.astype(str).str.strip().str.lower()
    mapping = {
        "1": 1, "0": 0,
        "yes": 1, "y": 1, "true": 1, "t": 1, "positive": 1, "positif": 1, "ya": 1,
        "no": 0, "n": 0, "false": 0, "f": 0, "negative": 0, "negatif": 0, "tidak": 0, "tidak": 0, "non": 0
    }
    mapped = s_str.map(mapping)
    if mapped.notna().sum() >= int(0.6 * len(s)):
        if mapped.isna().any():
            bad_vals = sorted(set(s_str[mapped.isna()].unique()))
            raise ValueError(f"Target column contains unrecognized values: {bad_vals}. Normalize to 0/1 or yes/no.")
        return mapped.astype(int)
    # fallback: if exactly 2 unique strings, map second to 1
    uniq = sorted(set(s_str.unique()))
    if len(uniq) == 2:
        mapped_last = s_str.apply(lambda x: 1 if x == uniq[1] else 0)
        return mapped_last.astype(int)
    raise ValueError(f"Unable to normalize target values. Sample unique values: {sorted(set(s.dropna().unique()))}")

def train_and_save(data, test_size=DEFAULT_TEST_SIZE, random_state=DEFAULT_RANDOM_STATE, target=TARGET):
    df = _read_input_data(data)
    missing = [c for c in ALL_FEATURES + [target] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    X_raw = df[ALL_FEATURES].copy()
    try:
        y = _normalize_target_series(df[target].copy())
    except Exception as e:
        raise ValueError(f"Failed to normalize target column '{target}': {e}") from e

    pre = Preprocessor()
    X = pre.fit_transform(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,
        stratify=y if len(y.unique()) > 1 else None
    )

    X_train_r, y_train_r, used_smote = _maybe_apply_smote(X_train, y_train)

    base = DecisionTreeClassifier(class_weight="balanced", random_state=random_state)
    param_grid = {
        "max_depth": [3, 4, 5, 6, 8, None],
        "min_samples_split": [2, 4, 6, 8, 10],
        "criterion": ["gini", "entropy"]
    }
    gs = GridSearchCV(base, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
    gs.fit(X_train_r, y_train_r)
    best = gs.best_estimator_

    calibrated_model = None
    used_calibration = False
    model_to_save = best
    try:
        from sklearn.calibration import CalibratedClassifierCV
        calibrator = CalibratedClassifierCV(best, cv=5, method="sigmoid")
        calibrator.fit(X_train_r, y_train_r)
        calibrated_model = calibrator
        model_to_save = calibrated_model
        used_calibration = True
    except Exception:
        model_to_save = best
        used_calibration = False

    try:
        y_pred = model_to_save.predict(X_test)
        proba = model_to_save.predict_proba(X_test)[:, 1] if hasattr(model_to_save, "predict_proba") else None
    except Exception:
        y_pred = best.predict(X_test)
        proba = best.predict_proba(X_test)[:, 1] if hasattr(best, "predict_proba") else None
        used_calibration = False
        model_to_save = best

    acc = float(accuracy_score(y_test, y_pred))
    auc = float(roc_auc_score(y_test, proba)) if proba is not None else None
    cm = confusion_matrix(y_test, y_pred).tolist()

    _ensure_model_dirs()
    bundle = {"model": model_to_save, "preprocessor": pre, "calibrated": bool(used_calibration)}
    joblib.dump(bundle, MODEL_BUNDLE_PATH)

    fi = getattr(best, "feature_importances_", None)
    fi_map = {feat: float(round(v, 6)) for feat, v in zip(ALL_FEATURES, fi)} if fi is not None else {}

    meta = {
        "model_name": model_to_save.__class__.__name__,
        "model_version": "v1",
        "features": ALL_FEATURES,
        "target": target,
        "test_accuracy": acc,
        "roc_auc": auc,
        "confusion_matrix": cm,
        "algorithm": "Decision Tree",
        "trained_at": datetime.utcnow().isoformat() + "Z",
        "best_params": gs.best_params_,
        "used_smote": bool(used_smote),
        "used_calibration": bool(used_calibration),
        "model_path": str(Path(MODEL_BUNDLE_PATH).resolve()),
        "feature_importances": fi_map
    }

    try:
        Path(MODEL_META_PATH).parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_META_PATH, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    except Exception:
        print("⚠️ Warning: failed to save meta file:", MODEL_META_PATH)
    return meta

def load_bundle():
    if not os.path.exists(MODEL_BUNDLE_PATH):
        raise FileNotFoundError("Model bundle not found. Please train model first (call train_and_save or /api/train).")
    bundle = joblib.load(MODEL_BUNDLE_PATH)
    model = bundle.get("model") or bundle.get("estimator")
    pre = bundle.get("preprocessor") or bundle.get("imputer") or bundle.get("preproc")
    if model is None:
        raise ValueError("Loaded bundle does not contain 'model' object.")
    return model, pre

def predict_single(payload: dict):
    model, pre = load_bundle()
    payload_normalized = {}
    low_map = {k.lower(): k for k in payload.keys()}
    for feat in ALL_FEATURES:
        if feat in payload:
            payload_normalized[feat] = payload[feat]
        else:
            key_lower = feat.lower()
            if key_lower in low_map:
                payload_normalized[feat] = payload[low_map[key_lower]]
            else:
                if key_lower in payload:
                    payload_normalized[feat] = payload[key_lower]
                else:
                    payload_normalized[feat] = np.nan
    X = pd.DataFrame([payload_normalized], columns=ALL_FEATURES)
    try:
        X_proc = pre.transform(X)
    except Exception:
        if hasattr(pre, "fit_transform"):
            X_proc = pre.fit_transform(X)
        else:
            raise
    pred = int(model.predict(X_proc)[0])
    proba = float(model.predict_proba(X_proc)[0][1]) if hasattr(model, "predict_proba") else (1.0 if pred == 1 else 0.0)
    fi = getattr(model, "feature_importances_", None)
    fi_map = {feat: float(round(v, 6)) for feat, v in zip(ALL_FEATURES, fi)} if fi is not None else {}
    return {
        "prediction": pred,
        "label": "Diabetes Mellitus" if pred == 1 else "Non-Diabetes Mellitus",
        "probability": proba,
        "probability_pct": round(proba * 100, 2),
        "feature_importances": fi_map
    }

def get_feature_names():
    return list(ALL_FEATURES)

if __name__ == "__main__":
    try:
        df = pd.read_csv(DIABETES_CSV)
    except Exception as e:
        raise RuntimeError(f"Failed to read dataset at DIABETES_CSV: {DIABETES_CSV}") from e
    meta = train_and_save(df)
    print("Trained. Meta:", json.dumps(meta, indent=2))
