# Backend/app.py
from flask import Flask, send_from_directory, jsonify
import os
from pathlib import Path

# load config
try:
    from .config import BASE_DIR, SERVER_HOST, SERVER_PORT
except Exception:
    # fallback if module path differs
    from backend.config import BASE_DIR, SERVER_HOST, SERVER_PORT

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

    # register routes via centralized register function if available
    try:
        # import lazy so tests / scripts that don't have routes won't crash
        from .routes import register_routes
        register_routes(app)
    except Exception:
        try:
            # fallback: try old-style import of api blueprint
            from .routes.api_routes import api_bp
            app.register_blueprint(api_bp)
        except Exception:
            # no routes available — continue, keep basic endpoints
            app.logger.debug("No backend routes registered (routes package missing or failed).", exc_info=True)

    # serve index if static folder exists
    if frontend_folder:
        @app.route("/")
        def index():
            return send_from_directory(str(frontend_folder), "index.html")

        @app.route("/<path:filename>")
        def serve_static(filename):
            return send_from_directory(str(frontend_folder), filename)

    # simple health-check endpoint
    @app.route("/_ping")
    def ping():
        return jsonify({"status": "ok"})

    return app

if __name__ == "__main__":
    app = create_app()
    # debug=True is useful locally; consider setting to False in production
    app.run(host=SERVER_HOST, port=SERVER_PORT, debug=True)
