# Backend/config.py
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

DIABETES_CSV = os.path.join(DATA_DIR, "diabetes.csv")
MODEL_BUNDLE_PATH = os.path.join(MODELS_DIR, "decision_tree_bundle.pkl")
MODEL_META_PATH = os.path.join(MODELS_DIR, "decision_tree_meta.json")

# defaults
DEFAULT_TEST_SIZE = 0.25
DEFAULT_RANDOM_STATE = 42

# server defaults (used by runners)
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8000

def ensure_dirs():
    """Create DATA_DIR and MODELS_DIR if they don't exist."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

# Ensure directories on import (safe)
try:
    ensure_dirs()
except Exception:
    pass
