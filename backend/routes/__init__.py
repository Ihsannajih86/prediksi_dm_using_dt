# backend/routes/__init__.py

"""
Blueprint registry untuk API & Web routes.

Versi ini lebih aman dan fleksibel:
- Mendukung banyak nama blueprint (api_bp, api, bp, dll)
- Tidak error jika salah satu file route tidak ada
- Mengembalikan 'app' agar chaining bisa dipakai di create_app()
"""

import importlib

def _safe_load_module(module_path: str):
    """Load module with graceful fallback."""
    try:
        return importlib.import_module(module_path)
    except Exception:
        return None

def _try_register_blueprint(app, module, names):
    """
    Coba daftar blueprint dari list nama.
    names: list of possible attribute names.
    """
    if not module:
        return False

    for attr in names:
        bp = getattr(module, attr, None)
        if bp is not None:
            try:
                app.register_blueprint(bp)
                print(f"✅ Registered blueprint from {module.__name__}.{attr}")
                return True
            except Exception as e:
                print(f"⚠️ Blueprint '{attr}' found but failed to register: {e}")
                return False
    return False


def register_routes(app):
    """
    Register semua blueprint (API + Web) secara aman.
    Dipanggil oleh create_app() di Backend/app.py.
    """

    # --- API ROUTES ---
    api_module = _safe_load_module("backend.routes.api_routes")

    registered_api = _try_register_blueprint(
        app,
        api_module,
        names=["api_bp", "api", "bp", "api_blueprint"]
    )

    if not registered_api:
        print("⚠️ Tidak menemukan blueprint API yang valid di api_routes.py")

    # --- WEB ROUTES (opsional) ---
    web_module = _safe_load_module("backend.routes.web_routes")

    registered_web = _try_register_blueprint(
        app,
        web_module,
        names=["web_bp", "web", "bp", "web_blueprint"]
    )

    if not registered_web:
        print("ℹ️ web_routes tidak ditemukan atau tidak memiliki blueprint (ini opsional).")

    return app
