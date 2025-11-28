# backend/routes/web_routes.py
from flask import Blueprint, render_template, send_from_directory, request, redirect, url_for, flash, current_app, jsonify
from pathlib import Path
import json
import csv
import requests

# Blueprint name `web_bp`
web_bp = Blueprint(
    "web",
    __name__,
    static_folder="../static",
    template_folder="../templates"
)

# Discover project root and frontend folder (flexible)
ROOT = Path(__file__).resolve().parents[2]  # project root
# prefer "Frontend" or "frontend"
if (ROOT / "Frontend").is_dir():
    FRONTEND = ROOT / "Frontend"
elif (ROOT / "frontend").is_dir():
    FRONTEND = ROOT / "frontend"
else:
    FRONTEND = None

# Try obtain META_PATH and LOG_PATH from config if available
try:
    from backend import config as _cfg
except Exception:
    try:
        from backend import config as _cfg
    except Exception:
        _cfg = None

if _cfg:
    META_PATH = Path(getattr(_cfg, "MODEL_META_PATH", ROOT / "backend" / "models" / "decision_tree_meta.json"))
    LOG_PATH = Path(getattr(_cfg, "DATA_DIR", ROOT / "backend" / "data")) / "prediction_log.csv"
else:
    META_PATH = ROOT / "backend" / "models" / "decision_tree_meta.json"
    LOG_PATH = ROOT / "backend" / "data" / "prediction_log.csv"


# ======================================================================
# 1) SERVE FRONTEND FILES (index.html)
# ======================================================================
@web_bp.get("/")
def home():
    """Serve halaman utama frontend (index.html)."""
    if FRONTEND:
        index_file = FRONTEND / "index.html"
        if index_file.exists():
            return send_from_directory(index_file.parent, index_file.name)
        else:
            return "Frontend index.html not found", 404
    return "Frontend folder not found on server", 404


# ======================================================================
# 2) SERVE FRONTEND ASSETS (css, js, images)
# ======================================================================
@web_bp.get("/<path:filename>")
def frontend_static(filename):
    """Serve file statis dari folder frontend."""
    if not FRONTEND:
        return "Frontend folder not configured on server", 404
    file_path = FRONTEND / filename
    if file_path.exists():
        return send_from_directory(FRONTEND, filename)
    return "File tidak ditemukan", 404


# ======================================================================
# 3) ADMIN DASHBOARD
# ======================================================================
@web_bp.get("/admin/dashboard")
def dashboard():
    """Render simple admin dashboard (uses template dashboard.html if exists)."""
    # Load model meta
    meta = {}
    accuracy = None
    model_version = "unknown"
    model_name = "unknown"
    if META_PATH.exists():
        try:
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
            accuracy = meta.get("test_accuracy")
            model_version = meta.get("model_version") or meta.get("version") or "v1"
            model_name = meta.get("model_name") or meta.get("algorithm") or "DecisionTree"
        except Exception:
            current_app.logger.exception("Failed to read meta file")

    # Count predictions in log CSV (ignore header)
    total_predictions = 0
    if LOG_PATH.exists():
        try:
            with LOG_PATH.open("r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                # subtract header if present
                total_predictions = max(0, sum(1 for _ in reader) - 1)
        except Exception:
            current_app.logger.exception("Failed to read predictions log")
            total_predictions = 0

    # If templates exist, render; otherwise return small JSON / plain HTML
    tpl = Path(__file__).resolve().parent.parent / "templates" / "dashboard.html"
    if tpl.exists():
        return render_template(
            "dashboard.html",
            accuracy=accuracy,
            model_version=model_version,
            model_name=model_name,
            total_predictions=total_predictions,
            retrained=False
        )
    # fallback simple page
    return (
        f"<h1>Admin Dashboard</h1>"
        f"<p>Model: {model_name} ({model_version})</p>"
        f"<p>Accuracy: {accuracy}</p>"
        f"<p>Total predictions logged: {total_predictions}</p>"
        f'<p><a href="/api/download-model-report" class="btn">Download Model Report PDF</a></p>'
    )


# ======================================================================
# 4) Retrain (calls internal API /api/train) — actually retrains the model
# ======================================================================
@web_bp.post("/admin/retrain")
def retrain():
    """
    Trigger retrain via internal API endpoint /api/train.
    We call via requests to the same server (http://localhost:PORT/api/train).
    If you run server on different host/port, adjust this behavior.
    """
    # determine local server base
    host = request.host_url.rstrip("/")  # includes scheme & host:port
    api_url = f"{host}/api/train"
    try:
        # allow overriding test_size/random_state from form (optional)
        test_size = request.form.get("test_size") or request.args.get("test_size")
        random_state = request.form.get("random_state") or request.args.get("random_state")
        body = {}
        if test_size:
            body["test_size"] = float(test_size)
        if random_state:
            body["random_state"] = int(random_state)
        resp = requests.post(api_url, json=body, timeout=60)
        if resp.status_code == 200:
            flash("Model berhasil dilatih ulang.", "success")
        else:
            flash(f"Retrain gagal: {resp.text}", "error")
    except Exception:
        current_app.logger.exception("Retrain (internal) failed")
        flash("Retrain gagal (internal error).", "error")
    return redirect(url_for("web.dashboard"))


# ======================================================================
# 5) Report Page
# ======================================================================
@web_bp.get("/admin/report")
def report():
    if META_PATH.exists():
        try:
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        except Exception:
            current_app.logger.exception("Unable to load meta file")
            meta = {}
    else:
        meta = {}

    tpl = Path(__file__).resolve().parent.parent / "templates" / "report.html"
    if tpl.exists():
        return render_template("report.html", meta=meta)
    # fallback simple JSON
    return jsonify(meta)