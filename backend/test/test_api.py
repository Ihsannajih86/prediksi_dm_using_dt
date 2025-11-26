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
