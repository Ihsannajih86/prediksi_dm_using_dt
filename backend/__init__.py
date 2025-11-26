# backend/__init__.py
"""
Backend package initializer.

Expose commonly used subpackages and ensure data/models directories exist if possible.
"""

__all__ = ["model", "routes"]

# ensure data / models dir exist if config provides helper
try:
    from .config import ensure_dirs
    try:
        ensure_dirs()
    except Exception:
        # do not raise on import time
        pass
except Exception:
    # config not importable at this time — ignore
    pass
