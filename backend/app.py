# Backend/app.py
from flask import Flask, send_from_directory, jsonify
import os
from pathlib import Path
import logging

# load config
try:
    from .config import BASE_DIR, SERVER_HOST, SERVER_PORT
except Exception:
    # fallback if module path differs
    from backend.config import BASE_DIR, SERVER_HOST, SERVER_PORT

# try import flask_cors; if not installed, app will still run but CORS not enabled
try:
    from flask_cors import CORS
    _HAS_CORS = True
except Exception:
    _HAS_CORS = False

def _find_frontend_folder():
    """
    Cari folder frontend dalam BASE_DIR:
    - BASE_DIR/Frontend
    - BASE_DIR/frontend
    - project root / Frontend
    - project root / frontend
    Kembalikan Path atau None.
    """
    cand = [
        Path(BASE_DIR) / "Frontend",
        Path(BASE_DIR) / "frontend",
        Path(__file__).resolve().parents[1] / "Frontend",
        Path(__file__).resolve().parents[1] / "frontend",
        Path.cwd() / "Frontend",
        Path.cwd() / "frontend",
    ]
    for p in cand:
        if p.exists() and p.is_dir():
            return p
    return None

def create_app():
    frontend_folder = _find_frontend_folder()
    static_folder = str(frontend_folder) if frontend_folder is not None else None

    app = Flask(
        __name__,
        static_folder=static_folder,
        static_url_path=""
    )

    # enable CORS in dev if available
    if _HAS_CORS:
        CORS(app, resources={r"/api/*": {"origins": "*"}})
    else:
        app.logger.warning("flask_cors not installed — CORS not enabled. Install flask-cors for cross-origin support.")

    # set up logging
    logging.basicConfig(level=logging.INFO)
    app.logger.setLevel(logging.INFO)

    # register routes via centralized register function if available
    try:
        from .routes import register_routes
        register_routes(app)
        app.logger.info("Registered routes via register_routes")
    except Exception as e:
        app.logger.debug("register_routes import failed, trying api blueprint fallback", exc_info=True)
        try:
            from .routes.api_routes import api_bp
            app.register_blueprint(api_bp)
            app.logger.info("Registered api_bp fallback")
        except Exception:
            app.logger.debug("No backend routes registered (routes package missing or failed).", exc_info=True)

    # serve index if static folder exists
    if frontend_folder:
        @app.route("/")
        def index():
            return send_from_directory(str(frontend_folder), "index.html")

        @app.route("/<path:filename>")
        def serve_static(filename):
            # ensure path traversal protected by send_from_directory
            return send_from_directory(str(frontend_folder), filename)

    # simple health-check endpoint
    @app.route("/_ping")
    def ping():
        return jsonify({"status": "ok"})

    return app

if __name__ == "__main__":
    app = create_app()
    app.logger.info("Starting server - host=%s port=%s", SERVER_HOST, SERVER_PORT)
    # debug=True is useful locally; consider setting False in production
    app.run(host=SERVER_HOST, port=SERVER_PORT, debug=True)
