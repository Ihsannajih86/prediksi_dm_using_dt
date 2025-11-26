# backend/routes/api_routes.py
from flask import Blueprint, request, jsonify, current_app
import pandas as pd
from pathlib import Path
import json

# ---------------------------------------------------------
# CLEAN, FIXED IMPORTS (tidak ada lagi Backend…)
# ---------------------------------------------------------
from ..config import DIABETES_CSV, MODEL_META_PATH
from ..model.decision_tree_model import train_and_save, predict_single
from ..model.preprocess import ALL_FEATURES
from ..model.utils import log_prediction

api_bp = Blueprint("api", __name__, url_prefix="/api")


# ---------------------------------------------------------
# ENDPOINT: GET FEATURE LIST
# ---------------------------------------------------------
@api_bp.route("/features", methods=["GET"])
def features():
    return jsonify({"features": ALL_FEATURES})


# ---------------------------------------------------------
# HEALTH CHECK
# ---------------------------------------------------------
@api_bp.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


# ---------------------------------------------------------
# READ DATASET FUNCTION
# ---------------------------------------------------------
def _read_dataset(path_override: str | None = None):
    """Load CSV dataset for training."""
    paths_tried = []

    # 1. Override path (jika dikirim user)
    if path_override:
        p = Path(path_override)
        paths_tried.append(str(p))
        if p.exists():
            return pd.read_csv(p)

    # 2. Path dari config.py
    if DIABETES_CSV:
        p = Path(DIABETES_CSV)
        paths_tried.append(str(p))
        if p.exists():
            return pd.read_csv(p)

    # 3. Fallback lokasi umum
    for cand in (
        Path("backend/data/diabetes.csv"),
        Path("data/diabetes.csv")
    ):
        paths_tried.append(str(cand))
        if cand.exists():
            return pd.read_csv(cand)

    raise FileNotFoundError(f"Dataset not found. Tried: {paths_tried}")


# ---------------------------------------------------------
# TRAIN ENDPOINT
# ---------------------------------------------------------
@api_bp.route("/train", methods=["POST"])
def train():
    data = request.get_json(silent=True) or {}
    test_size = float(data.get("test_size", 0.25))
    random_state = int(data.get("random_state", 42))
    data_override = data.get("data")

    try:
        df = _read_dataset(data_override)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        current_app.logger.exception("Dataset read error")
        return jsonify({"error": "Failed to read dataset", "details": str(e)}), 500

    try:
        meta = train_and_save(df, test_size=test_size, random_state=random_state)
        return jsonify({"status": "trained", "meta": meta})
    except Exception as e:
        current_app.logger.exception("Train error")
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------
# MODEL INFO ENDPOINT
# ---------------------------------------------------------
@api_bp.route("/model-info", methods=["GET"])
def model_info():
    """Return model metadata file."""
    # Config path
    if MODEL_META_PATH and Path(MODEL_META_PATH).exists():
        try:
            with open(MODEL_META_PATH, "r", encoding="utf-8") as f:
                return jsonify(json.load(f))
        except Exception:
            current_app.logger.exception("Failed to read model meta")

    # Fallback
    for cand in (
        Path("backend/models/decision_tree_meta.json"),
    ):
        if cand.exists():
            try:
                with open(cand, "r", encoding="utf-8") as f:
                    return jsonify(json.load(f))
            except Exception:
                current_app.logger.exception("Failed to read fallback meta")

    return jsonify({"status": "no_model"})


# ---------------------------------------------------------
# PREDICT ENDPOINT
# ---------------------------------------------------------
@api_bp.route("/predict", methods=["POST"])
def predict():
    body = request.get_json(silent=True)

    if not body or not isinstance(body, dict):
        return jsonify({"error": "Invalid JSON body"}), 400

    # Normalisasi nama fitur
    payload = {}
    missing = []

    for f in ALL_FEATURES:
        # exact
        if f in body:
            payload[f] = body[f]
            continue
        # lowercase match
        for key in body.keys():
            if key.lower() == f.lower():
                payload[f] = body[key]
                break
        else:
            missing.append(f)

    if missing:
        return jsonify({"error": f"Missing features: {missing}"}), 400

    try:
        out = predict_single(payload)

        # Logging (tidak ganggu output)
        try:
            log_prediction(
                payload,
                int(out.get("prediction", 0)),
                float(out.get("probability", 0.0))
            )
        except Exception:
            current_app.logger.debug("log_prediction failed", exc_info=True)

        return jsonify(out)

    except FileNotFoundError:
        return jsonify({"error": "Model not trained yet"}), 400
    except Exception as e:
        current_app.logger.exception("Predict error")
        return jsonify({"error": str(e)}), 500
