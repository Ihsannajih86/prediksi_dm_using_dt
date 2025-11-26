# Backend/model/preprocess.py
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from typing import List, Optional

# canonical feature names required by the app
NUMERIC_FEATURES: List[str] = [
    "age", "pulse_rate", "systolic_bp", "diastolic_bp",
    "glucose", "height", "weight", "bmi"
]
CATEGORICAL_FEATURES: List[str] = ["gender"]
BINARY_FEATURES: List[str] = [
    "family_diabetes", "hypertensive", "family_hypertension",
    "cardiovascular_disease", "stroke"
]
ALL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
TARGET = "diabetic"

# alias mapping (best-effort)
_COLUMN_ALIASES = {
    "systolic": "systolic_bp", "sbp": "systolic_bp",
    "diastolic": "diastolic_bp", "dbp": "diastolic_bp",
    "pulse": "pulse_rate", "pulse_rate_bpm": "pulse_rate",
    "glucose_level": "glucose", "glucose_mg_dl": "glucose",
    "height_cm": "height", "weight_kg": "weight",
    "sex": "gender",
    "family_diabetes_history": "family_diabetes",
    "family_hypertention": "family_hypertension",
    "cardio": "cardiovascular_disease",
}

def _normalize_bool_series(s: pd.Series) -> pd.Series:
    def map_val(v):
        if pd.isna(v):
            return np.nan
        if isinstance(v, (int, float)) and not np.isnan(v):
            try:
                iv = int(v)
                if iv in (0, 1):
                    return iv
            except Exception:
                pass
        sv = str(v).strip().lower()
        if sv in ("1", "true", "t", "y", "yes", "ya", "v", "positive", "positif"):
            return 1
        if sv in ("0", "false", "f", "n", "no", "tidak", "neg", "negative", "negatif", "non"):
            return 0
        return np.nan
    return s.map(map_val)

def _encode_gender(s: pd.Series) -> pd.Series:
    def mg(v):
        if pd.isna(v):
            return np.nan
        if isinstance(v, (int, float)) and not np.isnan(v):
            iv = int(v)
            if iv in (0,1):
                return iv
        sv = str(v).strip().lower()
        if sv in ("m","male","l","laki","laki-laki","pria","man"):
            return 1
        if sv in ("f","female","p","perempuan","wanita","woman"):
            return 0
        return np.nan
    return s.map(mg)

class Preprocessor:
    def __init__(self, imputation_strategy: str = "median", scale: bool = True):
        self.imputer = SimpleImputer(strategy=imputation_strategy)
        self.scale = scale
        self.scaler: Optional[StandardScaler] = StandardScaler() if scale else None
        self.fitted: bool = False
        self.feature_order: List[str] = ALL_FEATURES.copy()

    @staticmethod
    def _apply_aliases(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        lower_map = {c.lower(): c for c in df.columns}
        for alias, canonical in _COLUMN_ALIASES.items():
            if canonical is None:
                continue
            if canonical in df.columns:
                continue
            if alias in lower_map:
                original = lower_map[alias]
                if canonical not in df.columns:
                    df[canonical] = df[original]
        return df

    def _prepare_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame")
        df = df.copy()
        df = self._apply_aliases(df)
        # ensure columns exist
        for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES:
            if c not in df.columns:
                df[c] = np.nan
        # coerce numeric
        for n in NUMERIC_FEATURES:
            df[n] = pd.to_numeric(df[n], errors="coerce")
        # encode gender & binary
        df["gender"] = _encode_gender(df["gender"]) if "gender" in df.columns else df["gender"]
        for b in BINARY_FEATURES:
            if b in df.columns:
                df[b] = _normalize_bool_series(df[b])
        # calculate bmi if possible (height cm, weight kg)
        try:
            missing_bmi = df["bmi"].isna()
            if "height" in df.columns and "weight" in df.columns:
                h = pd.to_numeric(df["height"], errors="coerce")
                w = pd.to_numeric(df["weight"], errors="coerce")
                with np.errstate(divide="ignore", invalid="ignore"):
                    calc = w / ((h/100.0)**2)
                can_calc = missing_bmi & calc.notna()
                if can_calc.any():
                    df.loc[can_calc, "bmi"] = calc.loc[can_calc]
        except Exception:
            pass
        return df[self.feature_order]

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        X = self._prepare_df(df)
        self.imputer.fit(X)
        X_imp = pd.DataFrame(self.imputer.transform(X), columns=self.feature_order)
        if self.scale and self.scaler is not None:
            try:
                self.scaler.fit(X_imp[NUMERIC_FEATURES])
            except Exception:
                self.scale = False
                self.scaler = None
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("Preprocessor must be fitted before transform().")
        X = self._prepare_df(df)
        X_imp = pd.DataFrame(self.imputer.transform(X), columns=self.feature_order)
        if self.scale and self.scaler is not None:
            try:
                X_imp[NUMERIC_FEATURES] = self.scaler.transform(X_imp[NUMERIC_FEATURES])
            except Exception:
                pass
        return X_imp[self.feature_order].copy()

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def get_feature_order(self) -> List[str]:
        return list(self.feature_order)
