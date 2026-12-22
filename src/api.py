"""FastAPI backend serving all six disease prediction models.

Run from the workspace root with:
    uvicorn src.api:app --reload
"""

import json
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from src.config import BASE_DIR, DISCLAIMER, DISEASE_NAMES, DISEASES, METRICS_PATH, MODELS_DIR
from src.data import load_disease_data

WEB_DIR = BASE_DIR / "web"

# In-memory cache populated once when the API starts up
LOADED_MODELS: Dict[str, Any] = {}
LOADED_COLUMNS: Dict[str, List[str]] = {}
INPUT_SCHEMAS: Dict[str, Type[BaseModel]] = {}
SAMPLE_PROFILES: Dict[str, Dict[str, Dict[str, Any]]] = {}


def _build_input_model(disease: str) -> Type[BaseModel]:
    """Dynamically build a strict Pydantic model from src.config.DISEASES."""
    field_definitions: Dict[str, Tuple[Any, Any]] = {}
    for col_name, spec in DISEASES[disease]["fields"].items():
        if spec["type"] == "int":
            py_type = int
            field_info = Field(
                ...,
                ge=int(spec["min"]),
                le=int(spec["max"]),
                description=f"{spec['label']} (range {spec['min']} to {spec['max']})",
            )
        elif spec["type"] == "float":
            py_type = float
            field_info = Field(
                ...,
                ge=float(spec["min"]),
                le=float(spec["max"]),
                description=f"{spec['label']} (range {spec['min']} to {spec['max']})",
            )
        elif spec["type"] == "category":
            py_type = Literal[tuple(spec["options"])]  # type: ignore[valid-type]
            field_info = Field(
                ...,
                description=f"{spec['label']} (allowed: {', '.join(spec['options'])})",
            )
        else:
            raise ValueError(f"Unsupported field type: {spec['type']}")

        field_definitions[col_name] = (py_type, field_info)

    model_name = f"{disease.title().replace('_', '')}Input"
    return create_model(
        model_name,
        __config__=ConfigDict(extra="forbid"),
        **field_definitions,
    )


def load_artifacts() -> None:
    """Load every model, column list, and Pydantic schema into memory once."""
    LOADED_MODELS.clear()
    LOADED_COLUMNS.clear()
    INPUT_SCHEMAS.clear()

    for disease in DISEASE_NAMES:
        model_path = MODELS_DIR / f"{disease}_model.joblib"
        cols_path = MODELS_DIR / f"{disease}_columns.joblib"
        if not model_path.exists() or not cols_path.exists():
            raise FileNotFoundError(
                f"Missing model artifacts for '{disease}'. Run 'python -m src.train' first."
            )
        LOADED_MODELS[disease] = joblib.load(model_path)
        LOADED_COLUMNS[disease] = joblib.load(cols_path)
        INPUT_SCHEMAS[disease] = _build_input_model(disease)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Multi-Disease Prediction API",
    description=(
        "Educational ML API predicting risk for heart disease, diabetes, chronic "
        "kidney disease, stroke, liver disease, and breast cancer. Not medical advice."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": "Invalid input payload.",
            "details": [
                {"field": ".".join(str(x) for x in err.get("loc", [])), "message": err.get("msg")}
                for err in exc.errors()
            ],
        },
    )


def _classify_risk(probability: float) -> Tuple[str, str]:
    if probability < 0.35:
        return (
            "low",
            "Model estimates a low probability. Keep up regular check-ups with a healthcare professional.",
        )
    if probability < 0.65:
        return (
            "medium",
            "Model estimates a moderate probability. Consider discussing these readings with a doctor.",
        )
    return (
        "high",
        "Model estimates a high probability. Please consult a qualified doctor for proper medical testing.",
    )


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _compute_sample_profiles(disease: str) -> Dict[str, Dict[str, Any]]:
    """Precompute real class-median/mode profiles directly from the cleaned dataset."""
    try:
        X, y = load_disease_data(disease)
    except Exception:
        return {}
    fields_spec = DISEASES[disease]["fields"]
    profiles: Dict[str, Dict[str, Any]] = {}
    for label, target_val in (("healthy", 0), ("disease", 1)):
        subset = X[y == target_val]
        profile: Dict[str, Any] = {}
        for col, spec in fields_spec.items():
            if col not in subset.columns:
                profile[col] = spec["default"]
                continue
            s = subset[col].dropna()
            if s.empty:
                profile[col] = spec["default"]
            elif spec["type"] == "category":
                mode_val = str(s.mode().iloc[0])
                profile[col] = mode_val if mode_val in spec["options"] else spec["default"]
            elif spec["type"] == "int":
                val = int(round(float(s.median())))
                profile[col] = max(int(spec["min"]), min(int(spec["max"]), val))
            else:
                val = round(float(s.median()), 4 if abs(float(spec["max"])) <= 2.0 else 2)
                profile[col] = max(float(spec["min"]), min(float(spec["max"]), val))
        profiles[label] = profile
    return profiles


def _explain_features(disease: str, row: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return top 6 global feature drivers or patient-specific signed LR contributions."""
    pipe = LOADED_MODELS.get(disease)
    columns = LOADED_COLUMNS.get(disease)
    if pipe is None or columns is None:
        return {"mode": "none", "caption": "", "items": []}
    try:
        pre = pipe.named_steps["pre"]
        clf = pipe.named_steps["clf"]
        try:
            feat_names = [n.replace("num__", "").replace("cat__", "") for n in pre.get_feature_names_out()]
        except Exception:
            feat_names = list(columns)

        if row is not None and hasattr(clf, "coef_"):
            df_row = pd.DataFrame([[row[c] for c in columns]], columns=columns)
            transformed = pre.transform(df_row)
            if hasattr(transformed, "toarray"):
                transformed = transformed.toarray()
            contribs = clf.coef_[0] * np.asarray(transformed)[0]
            pairs = sorted(zip(feat_names, contribs), key=lambda x: abs(x[1]), reverse=True)[:6]
            return {
                "mode": "signed",
                "caption": "Signed impact on this patient (+ raises risk, − lowers risk).",
                "items": [{"feature": f, "value": round(float(v), 4)} for f, v in pairs],
            }

        if hasattr(clf, "feature_importances_"):
            pairs = sorted(zip(feat_names, clf.feature_importances_), key=lambda x: x[1], reverse=True)[:6]
            return {
                "mode": "importance",
                "caption": "Top 6 features this Random Forest relies on most.",
                "items": [{"feature": f, "value": round(float(v), 4)} for f, v in pairs],
            }

        if hasattr(clf, "coef_"):
            pairs = sorted(zip(feat_names, np.abs(clf.coef_[0])), key=lambda x: x[1], reverse=True)[:6]
            return {
                "mode": "magnitude",
                "caption": "Top 6 features by coefficient strength in Logistic Regression.",
                "items": [{"feature": f, "value": round(float(v), 4)} for f, v in pairs],
            }
    except Exception:
        pass
    return {"mode": "none", "caption": "", "items": []}


@app.get("/", include_in_schema=False)
def serve_frontend():
    quiz_path = WEB_DIR / "quiz.html"
    if quiz_path.exists():
        return FileResponse(str(quiz_path))
    index_path = WEB_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse({"message": "API running. Visit /docs for interactive API docs."})


@app.get("/designs", include_in_schema=False)
def serve_designs():
    return FileResponse(str(WEB_DIR / "gallery.html"))


@app.get("/lab", include_in_schema=False)
def serve_lab():
    return FileResponse(str(WEB_DIR / "lab.html"))


@app.get("/quiz", include_in_schema=False)
def serve_quiz():
    return FileResponse(str(WEB_DIR / "quiz.html"))


@app.get("/notebook", include_in_schema=False)
def serve_notebook():
    return FileResponse(str(WEB_DIR / "notebook.html"))


@app.get("/studio", include_in_schema=False)
def serve_studio():
    return FileResponse(str(WEB_DIR / "studio.html"))


@app.get("/classic", include_in_schema=False)
def serve_classic():
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/metrics")
def get_metrics() -> Dict[str, Any]:
    """Return real evaluation metrics saved in models/metrics.json."""
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail={"error": "models/metrics.json not found. Run python -m src.train."})
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/samples/{disease}")
def get_samples(disease: str) -> Dict[str, Any]:
    """Return real dataset median profiles and top global feature drivers for one disease."""
    disease_key = disease.strip().lower()
    if disease_key not in DISEASES:
        raise HTTPException(status_code=404, detail={"error": f"Unknown disease '{disease}'."})
    if disease_key not in SAMPLE_PROFILES:
        SAMPLE_PROFILES[disease_key] = _compute_sample_profiles(disease_key)
    return {
        "disease": disease_key,
        "profiles": SAMPLE_PROFILES[disease_key],
        "drivers": _explain_features(disease_key, None),
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    """Check API health and confirm loaded models."""
    return {
        "status": "ok",
        "models_loaded": len(LOADED_MODELS),
        "diseases": sorted(LOADED_MODELS.keys()),
    }


@app.get("/diseases")
def list_diseases() -> Dict[str, Any]:
    """Return every supported disease and its input field metadata."""
    items = {}
    for disease in DISEASE_NAMES:
        cfg = DISEASES[disease]
        items[disease] = {
            "display_name": cfg["display_name"],
            "positive_label": cfg["positive_label"],
            "negative_label": cfg["negative_label"],
            "dataset_source": cfg["dataset_source"],
            "fields": cfg["fields"],
        }
    return {"diseases": items, "disclaimer": DISCLAIMER}


@app.post("/predict/{disease}")
def predict(disease: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate input with Pydantic and return prediction, probability, and risk level."""
    disease_key = disease.strip().lower()
    if disease_key not in DISEASES:
        raise HTTPException(
            status_code=404,
            detail={
                "error": f"Unknown disease '{disease}'.",
                "allowed_diseases": DISEASE_NAMES,
            },
        )

    if disease_key not in LOADED_MODELS:
        raise HTTPException(
            status_code=503,
            detail={"error": f"Model for '{disease_key}' is not loaded. Run 'python -m src.train'."},
        )

    schema = INPUT_SCHEMAS[disease_key]
    try:
        validated = schema.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error": f"Invalid input for '{disease_key}'.",
                "details": [
                    {
                        "field": ".".join(str(x) for x in err.get("loc", [])),
                        "message": err.get("msg"),
                    }
                    for err in exc.errors()
                ],
            },
        )

    columns = LOADED_COLUMNS[disease_key]
    row = validated.model_dump()
    df_input = pd.DataFrame([[row[col] for col in columns]], columns=columns)

    model = LOADED_MODELS[disease_key]
    pred = int(model.predict(df_input)[0])
    prob = float(model.predict_proba(df_input)[0, 1])
    prob_rounded = round(prob, 4)

    risk_level, risk_message = _classify_risk(prob)
    cfg = DISEASES[disease_key]

    return {
        "disease": disease_key,
        "display_name": cfg["display_name"],
        "prediction": pred,
        "label": cfg["positive_label"] if pred == 1 else cfg["negative_label"],
        "probability": prob_rounded,
        "probability_percent": round(prob * 100, 2),
        "risk_level": risk_level,
        "risk_message": risk_message,
        "drivers": _explain_features(disease_key, row),
        "disclaimer": DISCLAIMER,
    }
