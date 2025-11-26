#!/usr/bin/env python3
"""
run_app.py — Reliable app runner to avoid import issues.

Features:
- Detect Backend/ backend folder automatically
- Load API and optional web blueprints via importlib (safe)
- Serve Frontend static folder if present
- Use SERVER_HOST / SERVER_PORT from Backend.config if available
- Enable CORS if flask_cors is installed (optional)
"""

import sys
import traceback
from pathlib import Path
import importlib.util
import importlib
import types

PROJECT_ROOT = Path(__file__).resolve().parent

def find_backend_dir(root: Path) -> Path | None:
    candidates = [root / "Backend", root / "backend", root]
    for p in candidates:
        if p.is_dir() and ((p / "model").exists() or (p / "routes").exists() or (p / "config.py").exists()):
            return p
    for p in candidates[:2]:
        if p.exists() and p.is_dir():
            return p
    return None

def load_module_from_path(name: str, path: Path) -> types.ModuleType:
    """Import module from path using importlib.util and return module."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def try_register_blueprint(app, module, candidates):
    """
    Try to find and register blueprint from module.
    'candidates' is list of attribute names to try (e.g. ['api', 'api_bp', 'bp']).
    Returns True if registered, False otherwise.
    """
    for attr in candidates:
        bp = getattr(module, attr, None)
        if bp is not None:
            try:
                app.register_blueprint(bp)
                print(f"✅ Registered blueprint '{attr}' from module {module.__name__}")
                return True
            except Exception as e:
                print(f"⚠️ Found blueprint '{attr}' but failed to register: {e}")
                traceback.print_exc()
                return False
    return False

def main():
    print("🔧 Starting run_app.py ...")
    backend_dir = find_backend_dir(PROJECT_ROOT)
    if backend_dir is None:
        print("❌ Could not find Backend folder (Backend/ or backend/). Aborting.")
        return 1
    print(f"ℹ️ Backend directory: {backend_dir}")

    # Ensure we can import backend modules
    for p in (str(backend_dir), str(PROJECT_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)

    # Try to load config to get server host/port
    server_host = "0.0.0.0"
    server_port = 8000
    config = None
    for cfg_name in ("Backend.config", "backend.config", "config"):
        try:
            config = importlib.import_module(cfg_name)
            print(f"ℹ️ Loaded config module: {cfg_name}")
            break
        except Exception:
            continue
    if config:
        try:
            server_host = getattr(config, "SERVER_HOST", server_host)
        except Exception:
            pass
        try:
            server_port = int(getattr(config, "SERVER_PORT", server_port))
        except Exception:
            pass

    # Import Flask (fail fast if not installed)
    try:
        from flask import Flask, send_from_directory
    except Exception as e:
        print("❌ Flask not installed or import failed:", e)
        return 2

    # Try to enable CORS if available
    use_cors = False
    try:
        from flask_cors import CORS
        use_cors = True
    except Exception:
        use_cors = False

    # Create app; set static_folder to Frontend if exists
    frontend_folder = None
    # Prefer Frontend inside backend_dir, else Frontend at project root
    cand_frontends = [
        backend_dir / "Frontend",
        backend_dir / "frontend",
        PROJECT_ROOT / "Frontend",
        PROJECT_ROOT / "frontend",
    ]
    for f in cand_frontends:
        if f.exists() and f.is_dir():
            frontend_folder = f
            break

    if frontend_folder:
        print(f"ℹ️ Serving static frontend from: {frontend_folder}")
        app = Flask(__name__, static_folder=str(frontend_folder), static_url_path="")
    else:
        app = Flask(__name__)

    app.config["SECRET_KEY"] = "dev-secret-change-me"
    app.config["JSON_SORT_KEYS"] = False

    if use_cors:
        try:
            CORS(app)
            print("ℹ️ CORS enabled (flask_cors detected).")
        except Exception as e:
            print("⚠️ Failed to enable CORS:", e)

    # Register health endpoint as fallback
    @app.route("/_ping")
    def _ping():
        return {"status": "ok"}

    # Load routes modules from backend/routes if exist
    routes_dir = backend_dir / "routes"
    if routes_dir.exists() and routes_dir.is_dir():
        # Look for api_routes.py and web_routes.py (optional)
        api_path = routes_dir / "api_routes.py"
        web_path = routes_dir / "web_routes.py"

        if api_path.exists():
            try:
                api_mod = load_module_from_path("project_api_routes", api_path)
                # candidates for blueprint attribute names
                tried = ["api", "api_bp", "bp", "blueprint", "api_blueprint"]
                registered = try_register_blueprint(app, api_mod, tried)
                if not registered:
                    # maybe module exposes blueprint via different name, try to inspect
                    for name, obj in vars(api_mod).items():
                        if hasattr(obj, "register") or getattr(obj, "name", None):
                            # try common blueprint characteristic
                            try:
                                app.register_blueprint(obj)
                                print(f"✅ Registered blueprint '{name}' from api_routes via fallback")
                                registered = True
                                break
                            except Exception:
                                continue
                if not registered:
                    print("⚠️ Could not find a recognizable blueprint in api_routes.py — check your module.")
            except Exception:
                print("❌ Failed to load api_routes.py:")
                traceback.print_exc()
        else:
            print("⚠️ api_routes.py not found in routes/ — API endpoints won't be registered.")

        if web_path.exists():
            try:
                web_mod = load_module_from_path("project_web_routes", web_path)
                tried_web = ["web", "web_bp", "web_bp", "web_blueprint", "web_routes", "web_bp"]
                registered_web = try_register_blueprint(app, web_mod, tried_web)
                if not registered_web:
                    # fallback: if web module defines function create_web_routes(app) call it
                    if hasattr(web_mod, "create_web_routes") and callable(web_mod.create_web_routes):
                        try:
                            web_mod.create_web_routes(app)
                            print("✅ Called create_web_routes(app) in web_routes.py")
                        except Exception:
                            print("⚠️ create_web_routes exists but failed:")
                            traceback.print_exc()
                    else:
                        print("⚠️ Could not find recognizable web blueprint or factory in web_routes.py.")
            except Exception:
                print("❌ Failed to load web_routes.py:")
                traceback.print_exc()
        else:
            print("ℹ️ web_routes.py not present (optional). Static frontend will still be served if available.")
    else:
        print("⚠️ routes/ directory not found in backend — skipping blueprint registration.")

    # If static frontend exists, ensure index route serves it
    if frontend_folder:
        @app.route("/")
        def index():
            try:
                return send_from_directory(str(frontend_folder), "index.html")
            except Exception:
                return {"error": "index.html not found in frontend folder"}, 404

        # serve other static files (fallback)
        @app.route("/<path:filename>")
        def frontend_files(filename):
            try:
                return send_from_directory(str(frontend_folder), filename)
            except Exception:
                return {"error": f"{filename} not found"}, 404

    # Start the server
    try:
        print(f"🚀 Starting Flask server at http://{server_host}:{server_port}")
        # Disable reloader to avoid double imports
        app.run(host=server_host, port=server_port, debug=True, use_reloader=False)
    except Exception:
        print("❌ Failed to start Flask server:")
        traceback.print_exc()
        return 3

    return 0

if __name__ == "__main__":
    rc = main()
    if rc == 0:
        print("✅ run_app.py finished.")
    else:
        print(f"❌ run_app.py exited with code {rc}.")
    sys.exit(rc)
