# Backend/test/test_model.py
import os
import pytest
import pandas as pd
from pathlib import Path

# Import config & model functions (tries backend package)
try:
    from backend.config import DIABETES_CSV, MODEL_BUNDLE_PATH
    from backend.model.decision_tree_model import train_and_save, load_bundle
except Exception:
    # allow tests to be run from project root as well
    import sys
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from backend.config import DIABETES_CSV, MODEL_BUNDLE_PATH
    from backend.model.decision_tree_model import train_and_save, load_bundle

SKIP_TRAIN = os.environ.get("SKIP_TRAIN", "").lower() in ("1", "true", "yes")


def test_dataset_exists():
    assert os.path.exists(DIABETES_CSV), f"Dataset not found at {DIABETES_CSV}"


@pytest.mark.skipif(SKIP_TRAIN, reason="Skipping heavy training in this environment (SKIP_TRAIN set)")
def test_training_and_bundle(tmp_path):
    """
    Train model (may take time). Ensures meta contains 'test_accuracy' and model bundle is saved.
    Uses the actual CSV referenced by DIABETES_CSV.
    """
    df = pd.read_csv(DIABETES_CSV)
    # call training (train_and_save accepts DataFrame or path normally)
    meta = train_and_save(df, test_size=0.25, random_state=42)

    assert isinstance(meta, dict), "train_and_save should return metadata dict"
    assert "test_accuracy" in meta, "Returned meta must contain 'test_accuracy'"
    assert os.path.exists(MODEL_BUNDLE_PATH), f"Model bundle not saved at {MODEL_BUNDLE_PATH}"


def test_load_bundle_or_skip():
    """
    Attempt to load existing bundle. If bundle absent, skip this test.
    """
    if not os.path.exists(MODEL_BUNDLE_PATH):
        pytest.skip(f"No model bundle found at {MODEL_BUNDLE_PATH} — run train first or disable skip")
    model, pre = load_bundle()
    assert model is not None
    # pre can be None in some setups, but presence of model is required
