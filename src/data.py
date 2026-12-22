"""Dataset loading and cleaning functions for all six diseases.

Important: These functions perform ONLY safe, row-independent cleaning
(fixing flipped labels, dropping ID columns, converting '?' or impossible zeros
to NaN). Missing-value imputation, scaling, encoding, and SMOTE happen inside
scikit-learn / imblearn Pipelines AFTER train_test_split to prevent data leakage.
"""

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from src.config import DISEASES


def load_disease_data(disease: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) with y strictly binary where 1 = disease and 0 = no disease."""
    if disease not in DISEASES:
        raise ValueError(f"Unknown disease '{disease}'. Expected one of: {list(DISEASES.keys())}")

    cfg = DISEASES[disease]

    if disease == "heart":
        df = pd.read_csv(cfg["file_path"])
        # Verified via exang/oldpeak/thalach: raw heart.csv labels are flipped.
        # Flip so 1 = heart disease, 0 = no heart disease (matches all other diseases).
        y = (1 - df[cfg["target_col"]]).astype(int)
        X = df.drop(columns=[cfg["target_col"]])
        return X, y

    if disease == "diabetes":
        df = pd.read_csv(cfg["file_path"])
        zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
        df[zero_as_missing] = df[zero_as_missing].replace(0, np.nan)
        y = df[cfg["target_col"]].astype(int)
        X = df.drop(columns=[cfg["target_col"]])
        return X, y

    if disease == "kidney":
        df = pd.read_csv(cfg["file_path"], na_values=["?", "\t?", " ?"])
        if "id" in df.columns:
            df = df.drop(columns=["id"])
        for col in df.columns:
            if df[col].dtype == "object" or df[col].dtype.name == "str":
                df[col] = df[col].str.strip()
        for col in ["pcv", "wc", "rc"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        y = df[cfg["target_col"]].map({"ckd": 1, "notckd": 0})
        if y.isnull().any():
            raise ValueError("Unexpected values in kidney classification column.")
        X = df.drop(columns=[cfg["target_col"]])
        return X, y.astype(int)

    if disease == "stroke":
        df = pd.read_csv(cfg["file_path"])
        if "id" in df.columns:
            df = df.drop(columns=["id"])
        y = df[cfg["target_col"]].astype(int)
        X = df.drop(columns=[cfg["target_col"]])
        return X, y

    if disease == "liver":
        df = pd.read_csv(cfg["file_path"])
        # Raw dataset: 1 = liver patient, 2 = healthy -> convert to 1 / 0
        y = (df[cfg["target_col"]] == 1).astype(int)
        X = df.drop(columns=[cfg["target_col"]])
        return X, y

    if disease == "breast_cancer":
        raw = load_breast_cancer(as_frame=True)
        df = raw.frame.copy()
        # Raw sklearn target: 0 = malignant (cancer), 1 = benign -> flip to 1 = malignant
        y = (df["target"] == 0).astype(int)
        X = df.drop(columns=["target"])
        return X, y

    raise ValueError(f"No loader implemented for '{disease}'.")
