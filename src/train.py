"""Repeatable training script for all six disease prediction models.

Run from the workspace root with:
    python -m src.train
"""

import json
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CV_FOLDS,
    DISEASE_NAMES,
    DISEASES,
    METRICS_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data import load_disease_data


def _build_preprocessor(
    num_cols: List[str], cat_cols: List[str], scale: bool
) -> ColumnTransformer:
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))

    transformers = [("num", Pipeline(num_steps), num_cols)]
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers)


def _build_candidates(
    num_cols: List[str], cat_cols: List[str], imbalanced: bool
) -> Dict[str, object]:
    if imbalanced:
        return {
            "Logistic Regression (balanced)": Pipeline(
                [
                    ("pre", _build_preprocessor(num_cols, cat_cols, scale=True)),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "Random Forest (balanced)": Pipeline(
                [
                    ("pre", _build_preprocessor(num_cols, cat_cols, scale=False)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=200,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "Logistic Regression (SMOTE)": ImbPipeline(
                [
                    ("pre", _build_preprocessor(num_cols, cat_cols, scale=True)),
                    ("smote", SMOTE(random_state=RANDOM_STATE)),
                    (
                        "clf",
                        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                    ),
                ]
            ),
            "Random Forest (SMOTE)": ImbPipeline(
                [
                    ("pre", _build_preprocessor(num_cols, cat_cols, scale=False)),
                    ("smote", SMOTE(random_state=RANDOM_STATE)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=200, random_state=RANDOM_STATE
                        ),
                    ),
                ]
            ),
        }

    return {
        "Logistic Regression": Pipeline(
            [
                ("pre", _build_preprocessor(num_cols, cat_cols, scale=True)),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("pre", _build_preprocessor(num_cols, cat_cols, scale=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200, random_state=RANDOM_STATE
                    ),
                ),
            ]
        ),
    }


def train_one(disease: str) -> Tuple[dict, str]:
    """Train candidate pipelines for one disease, save the best, and return metrics."""
    cfg = DISEASES[disease]
    X, y = load_disease_data(disease)

    # Split BEFORE any imputation, scaling, encoding, or resampling (zero leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    candidates = _build_candidates(num_cols, cat_cols, imbalanced=cfg["imbalanced"])

    all_results = {}
    for name, pipe in candidates.items():
        cv_scores = cross_val_score(
            pipe, X_train, y_train, cv=CV_FOLDS, scoring="recall"
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)

        all_results[name] = {
            "cv_recall_mean": round(float(cv_scores.mean()), 4),
            "cv_recall_std": round(float(cv_scores.std()), 4),
            "cv_recall_folds": [round(float(s), 4) for s in cv_scores],
            "test_recall": round(float(recall_score(y_test, y_pred)), 4),
            "test_precision": round(
                float(precision_score(y_test, y_pred, zero_division=0)), 4
            ),
            "test_f1": round(float(f1_score(y_test, y_pred)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "confusion_matrix": cm.tolist(),
            "false_negatives": int(cm[1, 0]),
            "false_positives": int(cm[0, 1]),
            "true_negatives": int(cm[0, 0]),
            "true_positives": int(cm[1, 1]),
        }

    # Select winner by highest 5-fold CV recall (tie-breaker: lower std, then higher ROC-AUC)
    best_name = max(
        all_results.keys(),
        key=lambda k: (
            all_results[k]["cv_recall_mean"],
            -all_results[k]["cv_recall_std"],
            all_results[k]["test_roc_auc"],
        ),
    )
    best_pipe = candidates[best_name]
    best_metrics = all_results[best_name]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODELS_DIR / f"{disease}_model.joblib")
    joblib.dump(list(X.columns), MODELS_DIR / f"{disease}_columns.joblib")

    record = {
        "display_name": cfg["display_name"],
        "dataset_source": cfg["dataset_source"],
        "rows": int(len(X)),
        "features": int(X.shape[1]),
        "positive_count": int(y.sum()),
        "negative_count": int((y == 0).sum()),
        "positive_rate": round(float(y.mean()), 4),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_positive_count": int(y_test.sum()),
        "best_model": best_name,
        "selected_metrics": best_metrics,
        "all_candidates": all_results,
    }
    return record, best_name


def main() -> None:
    print(f"Training {len(DISEASE_NAMES)} disease models (80/20 stratified split, random_state={RANDOM_STATE})...\n")
    metrics_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": {"test_size": TEST_SIZE, "random_state": RANDOM_STATE, "stratify": True},
        "cv_folds": CV_FOLDS,
        "primary_metric": "recall",
        "note": "For ALL six diseases, label 1 = disease and label 0 = no disease (heart and breast_cancer labels were flipped in src/data.py).",
        "diseases": {},
    }

    header = (
        f"{'Disease':15s} | {'Best Model':30s} | {'CV Recall':13s} | "
        f"{'Recall':6s} | {'Prec':6s} | {'F1':6s} | {'AUC':6s} | {'FN':4s}"
    )
    print(header)
    print("-" * len(header))

    for disease in DISEASE_NAMES:
        record, best_name = train_one(disease)
        metrics_payload["diseases"][disease] = record
        m = record["selected_metrics"]
        print(
            f"{disease:15s} | {best_name:30s} | "
            f"{m['cv_recall_mean']:.4f}±{m['cv_recall_std']:.4f} | "
            f"{m['test_recall']:.4f} | {m['test_precision']:.4f} | "
            f"{m['test_f1']:.4f} | {m['test_roc_auc']:.4f} | "
            f"{m['false_negatives']:>2d}/{record['test_positive_count']}"
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
        f.write("\n")

    print(f"\nSaved all 6 models, 6 column lists, and real metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
