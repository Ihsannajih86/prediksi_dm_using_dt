# backend/routes/api_routes.py
from flask import Blueprint, request, jsonify, current_app, send_file
import pandas as pd
from pathlib import Path
import json
import tempfile
import os
import sys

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


# ---------------------------------------------------------
# PDF GENERATION ENDPOINTS
# ---------------------------------------------------------
@api_bp.route("/generate-pdf", methods=["POST"])
def generate_prediction_pdf():
    """Generate PDF for individual prediction results"""
    try:
        from reportlab.pdfgen import canvas
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import cm
        from reportlab.lib.utils import ImageReader
        import matplotlib.pyplot as plt
        import numpy as np
        from io import BytesIO
    except ImportError as e:
        return jsonify({"error": f"PDF generation dependencies missing: {str(e)}"}), 500

    try:
        data = request.get_json(silent=True) or {}
        
        if not data:
            return jsonify({"error": "No data provided"}), 400

        # Create temporary PDF file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            pdf_path = tmp_file.name

        # Generate PDF
        c = canvas.Canvas(pdf_path, pagesize=A4)
        width, height = A4
        margin_x = 2 * cm
        y = height - 2 * cm

        # Title
        c.setFont("Helvetica-Bold", 16)
        c.drawString(margin_x, y, "Laporan Prediksi Diabetes Mellitus")
        y -= 1.5 * cm

        # Patient Information
        c.setFont("Helvetica-Bold", 12)
        c.drawString(margin_x, y, "Data Pasien:")
        y -= 0.7 * cm
        
        c.setFont("Helvetica", 10)
        patient_info = [
            f"Usia: {data.get('age', 'N/A')} tahun",
            f"Gender: {data.get('gender', 'N/A')}",
            f"Tinggi Badan: {data.get('height', 'N/A')} cm",
            f"Berat Badan: {data.get('weight', 'N/A')} kg",
            f"BMI: {data.get('bmi', 'N/A')}",
            f"Glukosa: {data.get('glucose', 'N/A')} mg/dL",
            f"Denyut Nadi: {data.get('pulse_rate', 'N/A')} bpm",
            f"Tekanan Darah: {data.get('systolic_bp', 'N/A')}/{data.get('diastolic_bp', 'N/A')} mmHg",
        ]
        
        for info in patient_info:
            if y < 3 * cm:
                c.showPage()
                y = height - 2 * cm
                c.setFont("Helvetica", 10)
            c.drawString(margin_x, y, info)
            y -= 0.5 * cm

        y -= 0.5 * cm

        # Prediction Results
        c.setFont("Helvetica-Bold", 12)
        c.drawString(margin_x, y, "Hasil Prediksi:")
        y -= 0.7 * cm
        
        c.setFont("Helvetica", 10)
        prediction = data.get('prediction', 0)
        probability = data.get('probability', 0) * 100
        
        risk_level = "TINGGI" if prediction == 1 else "RENDAH"
        status_color = "Merah" if prediction == 1 else "Hijau"
        
        c.drawString(margin_x, y, f"Status Risiko Diabetes: {risk_level}")
        y -= 0.5 * cm
        c.drawString(margin_x, y, f"Tingkat Probabilitas: {probability:.2f}%")
        y -= 0.5 * cm
        c.drawString(margin_x, y, f"Indikator: {status_color}")
        y -= 1.0 * cm

        # Feature Importance
        feature_importance = data.get('feature_importance', {})
        if feature_importance:
            c.setFont("Helvetica-Bold", 12)
            c.drawString(margin_x, y, "Kontribusi Faktor Risiko:")
            y -= 0.7 * cm
            
            c.setFont("Helvetica", 10)
            # Sort by importance (descending)
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            for feature, importance in sorted_features[:8]:  # Show top 8 features
                if y < 3 * cm:
                    c.showPage()
                    y = height - 2 * cm
                    c.setFont("Helvetica", 10)
                
                importance_pct = importance * 100
                c.drawString(margin_x, y, f"{feature}: {importance_pct:.2f}%")
                y -= 0.5 * cm

        # Medical Advice
        y -= 1.0 * cm
        c.setFont("Helvetica-Bold", 12)
        c.drawString(margin_x, y, "Rekomendasi:")
        y -= 0.7 * cm
        
        c.setFont("Helvetica", 10)
        advice_lines = [
            "• Pertahankan pola makan sehat dan seimbang",
            "• Lakukan aktivitas fisik secara teratur (30 menit/hari)", 
            "• Monitor kadar gula darah secara berkala",
            "• Hindari konsumsi gula berlebihan dan makanan olahan",
            "• Pertahankan berat badan ideal",
            "• Konsultasi dengan dokter untuk pemeriksaan lebih lanjut"
        ]
        
        for advice in advice_lines:
            if y < 3 * cm:
                c.showPage()
                y = height - 2 * cm
                c.setFont("Helvetica", 10)
            c.drawString(margin_x, y, advice)
            y -= 0.5 * cm

        # Footer
        c.setFont("Helvetica-Oblique", 8)
        footer_text = "Hasil prediksi ini berdasarkan model machine learning dan bukan diagnosis medis definitif. Konsultasikan dengan tenaga medis profesional untuk diagnosis yang akurat."
        
        # Split long text
        words = footer_text.split()
        lines = []
        current_line = []
        for word in words:
            test_line = ' '.join(current_line + [word])
            if len(test_line) < 80:
                current_line.append(word)
            else:
                lines.append(' '.join(current_line))
                current_line = [word]
        if current_line:
            lines.append(' '.join(current_line))
        
        y -= 1.0 * cm
        for line in lines:
            if y < 2 * cm:
                c.showPage()
                y = height - 2 * cm
                c.setFont("Helvetica-Oblique", 8)
            c.drawString(margin_x, y, line)
            y -= 0.4 * cm

        c.save()

        # Return the PDF file
        return send_file(
            pdf_path,
            as_attachment=True,
            download_name=f"laporan_diabetes_{data.get('age', 'unknown')}_{data.get('gender', 'unknown')}.pdf",
            mimetype='application/pdf'
        )

    except Exception as e:
        current_app.logger.exception("PDF generation error")
        return jsonify({"error": f"PDF generation failed: {str(e)}"}), 500
    finally:
        # Clean up temporary file
        try:
            if 'pdf_path' in locals() and os.path.exists(pdf_path):
                os.unlink(pdf_path)
        except Exception:
            pass


@api_bp.route("/download-model-report", methods=["GET"])
def download_model_report():
    """Generate and download model evaluation PDF"""
    try:
        # Find and run the export_pdf script
        script_path = Path(__file__).resolve().parents[2] / "Scripts" / "export_pdf.py"
        
        if not script_path.exists():
            return jsonify({"error": "PDF export script not found"}), 404
            
        # Add Scripts directory to Python path
        scripts_dir = script_path.parent
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        
        # Run the script using subprocess
        import subprocess
        result = subprocess.run(
            [sys.executable, str(script_path)], 
            capture_output=True, 
            text=True, 
            cwd=scripts_dir,
            timeout=120  # 2 minutes timeout
        )
        
        if result.returncode == 0:
            # Look for the generated PDF
            possible_paths = [
                scripts_dir.parent / "model_evaluation_report.pdf",
                scripts_dir.parent / "evaluation_report.pdf", 
                Path.cwd() / "model_evaluation_report.pdf"
            ]
            
            pdf_found = None
            for path in possible_paths:
                if path.exists():
                    pdf_found = path
                    break
            
            if pdf_found:
                return send_file(
                    str(pdf_found),
                    as_attachment=True,
                    download_name="laporan_evaluasi_model_diabetes.pdf",
                    mimetype='application/pdf'
                )
            else:
                return jsonify({"error": "PDF generated but file not found"}), 500
        else:
            error_msg = result.stderr or "Unknown error"
            return jsonify({"error": f"PDF generation failed: {error_msg}"}), 500
            
    except subprocess.TimeoutExpired:
        return jsonify({"error": "PDF generation timeout"}), 500
    except Exception as e:
        current_app.logger.exception("Model report generation error")
        return jsonify({"error": f"Model report generation failed: {str(e)}"}), 500