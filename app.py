"""Streamlit web app for Krupali Nimje's Multi-Disease Prediction project.

Run from the workspace root (with FastAPI running in another terminal):
    streamlit run app.py
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

from src.config import MODELS_DIR
from src.data import load_disease_data

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
METRICS_PATH = MODELS_DIR / "metrics.json"

# Crisp modern Red & White dashboard palette (energetic, bright, zero muddy beige)
BG = "#F4F5F7"
WHITE = "#FFFFFF"
INK = "#111827"
MUTED = "#6B7280"
BORDER = "#E2E5EB"
ACCENT = "#E11D48"
ACCENT_DARK = "#BE123C"
ACCENT_SOFT = "#FFF1F2"

RISK_COLORS = {
    "low": "#059669",
    "medium": "#D97706",
    "high": "#E11D48",
}
RISK_BG = {
    "low": "#ECFDF5",
    "medium": "#FFFBEB",
    "high": "#FFF1F2",
}

MODEL_NOTES: Dict[str, str] = {
    "heart": "Raw heart.csv labels were flipped (verified via exang, oldpeak & thalach), so I corrected them to 1 = heart disease.",
    "diabetes": "Zeros in Glucose, BloodPressure, SkinThickness, Insulin, and BMI are treated as missing values inside the pipeline.",
    "kidney": "Small 400-row dataset that separates cleanly — 100% test accuracy does not guarantee perfection on real hospital data.",
    "stroke": "Only ~4.9% positive. Balanced Logistic Regression catches 80% of strokes at lower precision (13.8%).",
    "liver": "Mapped raw Dataset 1/2 to 1/0. SMOTE inside an imblearn Pipeline gave the strongest CV recall.",
    "breast_cancer": "Flipped sklearn's 0 = malignant target to 1 = malignant so recall tracks catching cancer cases.",
}

st.set_page_config(
    page_title="Multi-Disease Prediction — Krupali Nimje",
    page_icon="♥",
    layout="wide",
)


def apply_custom_css() -> None:
    """Crisp, compact full-width dashboard styling."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        .stApp {{
            background-color: {BG};
            color: {INK};
            font-family: 'Inter', sans-serif;
        }}
        .block-container {{
            max-width: 1440px;
            padding-top: 2rem !important;
            padding-bottom: 2rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
        }}
        h1, h2, h3 {{
            font-family: 'Inter', sans-serif !important;
            color: {INK} !important;
            letter-spacing: -0.025em;
        }}

        /* Compact top header bar */
        .topbar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
            background: {WHITE};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 14px 20px;
            margin-bottom: 14px;
        }}
        .topbar-title {{
            font-size: 1.45rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: {INK};
            margin: 0;
        }}
        .topbar-title span {{
            color: {ACCENT};
        }}
        .topbar-sub {{
            font-size: 0.84rem;
            color: {MUTED};
            margin: 2px 0 0 0;
        }}
        .topbar-warn {{
            background: {ACCENT_SOFT};
            border: 1px solid #FECDD3;
            color: {ACCENT_DARK};
            border-radius: 8px;
            padding: 6px 12px;
            font-size: 0.78rem;
            font-weight: 600;
            white-space: nowrap;
        }}

        /* Form card */
        div[data-testid="stForm"] {{
            background: {WHITE};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 16px 18px 14px 18px;
            box-shadow: 0 1px 3px rgba(17, 24, 39, 0.04);
        }}
        div[data-testid="stForm"] div[data-testid="stHorizontalBlock"] {{
            align-items: flex-end;
            gap: 0.65rem;
        }}
        div[data-testid="stForm"] label p {{
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            color: #374151 !important;
        }}

        /* Crisp inputs */
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div {{
            background-color: #F9FAFB !important;
            border: 1px solid #D1D5DB !important;
            border-radius: 8px !important;
        }}
        div[data-baseweb="input"] > div:focus-within,
        div[data-baseweb="select"] > div:focus-within {{
            border-color: {ACCENT} !important;
            background-color: {WHITE} !important;
            box-shadow: 0 0 0 2px rgba(225, 29, 72, 0.14) !important;
        }}

        /* Primary Predict button */
        .stFormSubmitButton > button {{
            background-color: {ACCENT} !important;
            color: {WHITE} !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 700 !important;
            font-size: 0.92rem !important;
            padding: 0.6rem 1.2rem !important;
            box-shadow: 0 2px 8px rgba(225, 29, 72, 0.25) !important;
        }}
        .stFormSubmitButton > button:hover {{
            background-color: {ACCENT_DARK} !important;
        }}

        /* Right-hand dashboard cards */
        .panel-card {{
            background: {WHITE};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 12px;
            box-shadow: 0 1px 3px rgba(17, 24, 39, 0.04);
        }}
        .panel-eyebrow {{
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {ACCENT};
            margin-bottom: 4px;
        }}
        .panel-heading {{
            font-size: 1.08rem;
            font-weight: 700;
            color: {INK};
            margin: 0 0 8px 0;
        }}
        .kpi-row {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 8px;
            margin: 8px 0 10px 0;
        }}
        .kpi-mini {{
            background: {BG};
            border: 1px solid {BORDER};
            border-radius: 8px;
            padding: 8px 6px;
            text-align: center;
        }}
        .kpi-mini-label {{
            font-size: 0.64rem;
            font-weight: 700;
            text-transform: uppercase;
            color: {MUTED};
        }}
        .kpi-mini-val {{
            font-size: 1rem;
            font-weight: 800;
            color: {INK};
            margin-top: 2px;
        }}
        .note-line {{
            font-size: 0.8rem;
            color: {MUTED};
            line-height: 1.45;
            margin: 0;
        }}

        /* Result hero card */
        .result-card {{
            border-radius: 12px;
            padding: 18px 20px;
            margin-bottom: 12px;
        }}
        .result-tag {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 3px 10px;
            border-radius: 999px;
            margin-bottom: 8px;
        }}
        .result-big {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 10px;
            margin-bottom: 8px;
        }}
        .result-label {{
            font-size: 1.25rem;
            font-weight: 800;
            color: {INK};
        }}
        .result-pct {{
            font-size: 1.65rem;
            font-weight: 800;
        }}

        /* Sidebar polish */
        section[data-testid="stSidebar"] {{
            border-right: 1px solid {BORDER};
        }}
        .sb-brand {{
            font-size: 1.15rem;
            font-weight: 800;
            color: {INK};
            letter-spacing: -0.02em;
        }}
        .sb-brand span {{
            color: {ACCENT};
        }}
        .sb-author {{
            font-size: 0.78rem;
            color: {MUTED};
            padding-bottom: 12px;
            border-bottom: 1px solid {BORDER};
            margin-bottom: 12px;
        }}
        .sb-box {{
            background: {BG};
            border: 1px solid {BORDER};
            border-radius: 8px;
            padding: 10px 12px;
            font-size: 0.79rem;
            line-height: 1.45;
            color: {MUTED};
            margin-top: 10px;
        }}

        /* Performance cards */
        .perf-card {{
            background: {WHITE};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 12px;
            box-shadow: 0 1px 3px rgba(17, 24, 39, 0.04);
        }}
        .perf-head {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            margin-bottom: 10px;
        }}
        .perf-name {{
            font-size: 1rem;
            font-weight: 700;
            color: {INK};
        }}
        .perf-model {{
            font-size: 0.7rem;
            font-weight: 600;
            color: {ACCENT_DARK};
            background: {ACCENT_SOFT};
            border: 1px solid #FECDD3;
            border-radius: 6px;
            padding: 2px 8px;
        }}
        .footer-line {{
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            font-size: 0.78rem;
            color: {MUTED};
            border-top: 1px solid {BORDER};
            padding-top: 12px;
            margin-top: 18px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=60)
def fetch_diseases() -> Dict[str, Any]:
    resp = requests.get(f"{API_URL}/diseases", timeout=5)
    resp.raise_for_status()
    return resp.json()["diseases"]


@st.cache_data(ttl=60)
def load_metrics() -> Dict[str, Any]:
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=300)
def compute_class_profiles(disease: str, fields_spec: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    try:
        X, y = load_disease_data(disease)
    except Exception:
        return {}

    profiles: Dict[str, Dict[str, Any]] = {}
    for profile_name, target_val in [("healthy", 0), ("disease", 1)]:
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
        profiles[profile_name] = profile
    return profiles


@st.cache_resource
def load_local_model_for_explain(disease: str):
    model_path = MODELS_DIR / f"{disease}_model.joblib"
    cols_path = MODELS_DIR / f"{disease}_columns.joblib"
    if not model_path.exists() or not cols_path.exists():
        return None, None
    return joblib.load(model_path), joblib.load(cols_path)


def explain_prediction(disease: str, payload: Dict[str, Any] | None = None) -> tuple[str, pd.DataFrame]:
    """Return top 6 global importances (if payload=None) or signed patient impact."""
    pipe, columns = load_local_model_for_explain(disease)
    if pipe is None or columns is None:
        return "", pd.DataFrame()

    try:
        pre = pipe.named_steps["pre"]
        clf = pipe.named_steps["clf"]
        try:
            feat_names = [n.replace("num__", "").replace("cat__", "") for n in pre.get_feature_names_out()]
        except Exception:
            feat_names = list(columns)

        if payload is not None and hasattr(clf, "coef_"):
            df_row = pd.DataFrame([[payload[c] for c in columns]], columns=columns)
            transformed = pre.transform(df_row)
            if hasattr(transformed, "toarray"):
                transformed = transformed.toarray()
            contribs = clf.coef_[0] * np.asarray(transformed)[0]
            df_imp = pd.DataFrame({"Feature": feat_names, "Impact": contribs})
            df_imp["Abs"] = df_imp["Impact"].abs()
            return (
                "Signed impact on this patient (+ pushes risk up, − pulls risk down).",
                df_imp.sort_values("Abs", ascending=False).head(6).drop(columns=["Abs"]),
            )

        if hasattr(clf, "feature_importances_"):
            df_imp = pd.DataFrame({"Feature": feat_names, "Importance": clf.feature_importances_})
            return (
                "Top 6 features this Random Forest weighs most.",
                df_imp.sort_values("Importance", ascending=False).head(6),
            )

        if hasattr(clf, "coef_"):
            df_imp = pd.DataFrame({"Feature": feat_names, "Weight": np.abs(clf.coef_[0])})
            return (
                "Top 6 features by coefficient magnitude in Logistic Regression.",
                df_imp.sort_values("Weight", ascending=False).head(6),
            )
    except Exception:
        return "", pd.DataFrame()

    return "", pd.DataFrame()


def _apply_profile_to_widgets(disease_key: str, values: Dict[str, Any]) -> None:
    for col_name, val in values.items():
        st.session_state[f"field_{disease_key}_{col_name}"] = val


def render_field(disease_key: str, col_name: str, spec: Dict[str, Any]):
    label = spec["label"]
    ftype = spec["type"]
    wkey = f"field_{disease_key}_{col_name}"
    if ftype == "category":
        options = spec["options"]
        if wkey not in st.session_state or st.session_state[wkey] not in options:
            st.session_state[wkey] = spec["default"] if spec["default"] in options else options[0]
        return st.selectbox(label, options=options, key=wkey)
    if ftype == "int":
        if wkey not in st.session_state:
            st.session_state[wkey] = int(spec["default"])
        return st.number_input(
            label,
            min_value=int(spec["min"]),
            max_value=int(spec["max"]),
            step=1,
            key=wkey,
        )
    if wkey not in st.session_state:
        st.session_state[wkey] = float(spec["default"])
    return st.number_input(
        label,
        min_value=float(spec["min"]),
        max_value=float(spec["max"]),
        step=0.01,
        format="%.4f" if abs(float(spec["max"])) <= 2.0 else "%.2f",
        key=wkey,
    )


apply_custom_css()

st.markdown(
    """
    <div class="topbar">
        <div>
            <div class="topbar-title">Multi-Disease <span>Prediction</span></div>
            <div class="topbar-sub">Built by Krupali Nimje · 6 recall-focused ML models served via FastAPI</div>
        </div>
        <div class="topbar-warn">Not medical advice · Educational demo</div>
    </div>
    """,
    unsafe_allow_html=True,
)


def render_prediction_page() -> None:
    try:
        diseases = fetch_diseases()
    except requests.RequestException as exc:
        st.error(
            f"Could not connect to the FastAPI backend at `{API_URL}`.\n\n"
            "Start it first with: `uvicorn src.api:app --reload`\n\n"
            f"Details: {exc}"
        )
        return

    metrics_data = load_metrics().get("diseases", {})
    disease_keys = list(diseases.keys())

    # Full-width 2-column dashboard: inputs left, live result & insights right
    left_col, right_col = st.columns([1.42, 1.0], gap="medium", vertical_alignment="top")

    with left_col:
        top_sel, top_b1, top_b2, top_b3 = st.columns([1.7, 0.9, 0.9, 0.65], vertical_alignment="bottom")
        with top_sel:
            selected_key = st.selectbox(
                "Disease model",
                options=disease_keys,
                format_func=lambda k: diseases[k]["display_name"],
            )
        info = diseases[selected_key]
        profiles = compute_class_profiles(selected_key, info["fields"])
        with top_b1:
            if profiles and st.button("Healthy sample", key=f"prof_low_{selected_key}", width="stretch"):
                _apply_profile_to_widgets(selected_key, profiles["healthy"])
                st.rerun()
        with top_b2:
            if profiles and st.button("Higher-risk", key=f"prof_high_{selected_key}", width="stretch"):
                _apply_profile_to_widgets(selected_key, profiles["disease"])
                st.rerun()
        with top_b3:
            if st.button("Reset", key=f"prof_reset_{selected_key}", width="stretch"):
                _apply_profile_to_widgets(
                    selected_key, {c: s["default"] for c, s in info["fields"].items()}
                )
                st.rerun()

        with st.form(key=f"form_{selected_key}", border=False):
            payload: Dict[str, Any] = {}
            field_items = list(info["fields"].items())

            if selected_key == "breast_cancer":
                st.caption("Pre-filled with dataset medians. Expand any group to edit.")
                groups = [
                    ("Mean Features", field_items[:10]),
                    ("Standard Error Features", field_items[10:20]),
                    ("Worst (Largest) Features", field_items[20:]),
                ]
                for group_title, items in groups:
                    with st.expander(group_title, expanded=(group_title == "Mean Features")):
                        for idx in range(0, len(items), 3):
                            cols = st.columns(3)
                            for c_idx, (col_name, spec) in enumerate(items[idx : idx + 3]):
                                with cols[c_idx]:
                                    payload[col_name] = render_field(selected_key, col_name, spec)
            else:
                # 3-column compact grid so all inputs + Predict fit above the fold
                for idx in range(0, len(field_items), 3):
                    cols = st.columns(3)
                    for c_idx, (col_name, spec) in enumerate(field_items[idx : idx + 3]):
                        with cols[c_idx]:
                            payload[col_name] = render_field(selected_key, col_name, spec)

            st.space("xsmall")
            submitted = st.form_submit_button("Run prediction", type="primary", width="stretch")

    if submitted:
        with st.spinner("Calling FastAPI..."):
            try:
                resp = requests.post(f"{API_URL}/predict/{selected_key}", json=payload, timeout=10)
            except requests.RequestException as exc:
                st.error(f"Request to API failed: {exc}")
                return

        if resp.status_code != 200:
            try:
                err_body = resp.json()
            except ValueError:
                err_body = resp.text
            st.error(f"API returned error {resp.status_code}: {err_body}")
            return

        result = resp.json()
        st.session_state["last_result"] = result
        st.session_state["last_payload"] = payload

        history: List[Dict[str, Any]] = st.session_state.setdefault("check_history", [])
        history.insert(
            0,
            {
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Condition": result["display_name"],
                "Probability": f"{float(result['probability_percent']):.1f}%",
                "Risk": result["risk_level"].upper(),
            },
        )
        st.session_state["check_history"] = history[:8]

    with right_col:
        rec = metrics_data.get(selected_key)
        note = MODEL_NOTES.get(selected_key, info["dataset_source"])
        last_res = st.session_state.get("last_result")
        showing_result = last_res and last_res.get("disease") == selected_key

        if showing_result:
            prob = float(last_res["probability"])
            pct = float(last_res["probability_percent"])
            risk = last_res["risk_level"]
            risk_color = RISK_COLORS.get(risk, ACCENT)
            risk_bg = RISK_BG.get(risk, ACCENT_SOFT)
            bar_width = min(max(prob * 100.0, 0.0), 100.0)

            st.markdown(
                f"""
                <div class="result-card" style="background:{risk_bg};border:1px solid {risk_color};">
                    <span class="result-tag" style="background:{risk_color};color:#FFFFFF;">{risk.upper()} RISK</span>
                    <div class="result-big">
                        <span class="result-label">{last_res['label']}</span>
                        <span class="result-pct" style="color:{risk_color};">{pct:.1f}%</span>
                    </div>
                    <div style="width:100%;height:10px;background:#FFFFFF;border-radius:999px;overflow:hidden;margin-bottom:10px;">
                        <div style="width:{bar_width:.1f}%;height:100%;background:{risk_color};border-radius:999px;"></div>
                    </div>
                    <p style="font-size:0.84rem;color:{INK};margin:0;line-height:1.45;">{last_res['risk_message']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            explain_cap, df_exp = explain_prediction(selected_key, st.session_state.get("last_payload"))
        else:
            if rec:
                m = rec["selected_metrics"]
                st.markdown(
                    f"""
                    <div class="panel-card">
                        <div class="panel-eyebrow">Active model snapshot</div>
                        <div class="panel-heading">{rec['display_name']} — {rec['best_model']}</div>
                        <div class="kpi-row">
                            <div class="kpi-mini"><div class="kpi-mini-label">CV Recall</div><div class="kpi-mini-val">{m['cv_recall_mean']:.2f}</div></div>
                            <div class="kpi-mini"><div class="kpi-mini-label">Recall</div><div class="kpi-mini-val">{m['test_recall']:.2f}</div></div>
                            <div class="kpi-mini"><div class="kpi-mini-label">AUC</div><div class="kpi-mini-val">{m['test_roc_auc']:.2f}</div></div>
                            <div class="kpi-mini"><div class="kpi-mini-label">Missed</div><div class="kpi-mini-val">{m['false_negatives']}/{rec['test_positive_count']}</div></div>
                        </div>
                        <p class="note-line"><strong>Note:</strong> {note}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            explain_cap, df_exp = explain_prediction(selected_key, None)

        if not df_exp.empty:
            with st.container(border=True):
                st.markdown(
                    "**What drove this result?**" if showing_result else "**Key features this model watches**"
                )
                st.caption(explain_cap)
                val_col = [c for c in df_exp.columns if c != "Feature"][0]
                st.bar_chart(
                    df_exp.set_index("Feature")[[val_col]],
                    horizontal=True,
                    height=205,
                    color=[ACCENT],
                )

        history = st.session_state.get("check_history", [])
        if history:
            hl, hr = st.columns([3, 1], vertical_alignment="bottom")
            with hl:
                st.markdown("**Recent checks**")
            with hr:
                if st.button("Clear", key="clear_log", width="stretch"):
                    st.session_state["check_history"] = []
                    st.rerun()
            st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)


def render_metrics_page() -> None:
    metrics = load_metrics()
    if not metrics:
        st.error(
            f"`{METRICS_PATH}` not found. Run `python -m src.train` first to generate real metrics."
        )
        return

    st.caption(
        f"Source: models/metrics.json · 80/20 stratified split (seed={metrics['split']['random_state']}) · "
        f"{metrics['cv_folds']}-fold recall · Updated {metrics.get('generated_at', 'unknown')[:10]}"
    )

    items = list(metrics["diseases"].items())
    for start in range(0, len(items), 3):
        cols = st.columns(3)
        for col, (key, rec) in zip(cols, items[start : start + 3]):
            m = rec["selected_metrics"]
            with col:
                st.markdown(
                    f"""
                    <div class="perf-card">
                        <div class="perf-head">
                            <div class="perf-name">{rec['display_name']}</div>
                            <span class="perf-model">{rec['best_model']}</span>
                        </div>
                        <div class="kpi-row">
                            <div class="kpi-mini"><div class="kpi-mini-label">Rec</div><div class="kpi-mini-val">{m['test_recall']:.2f}</div></div>
                            <div class="kpi-mini"><div class="kpi-mini-label">Prec</div><div class="kpi-mini-val">{m['test_precision']:.2f}</div></div>
                            <div class="kpi-mini"><div class="kpi-mini-label">F1</div><div class="kpi-mini-val">{m['test_f1']:.2f}</div></div>
                            <div class="kpi-mini"><div class="kpi-mini-label">AUC</div><div class="kpi-mini-val">{m['test_roc_auc']:.2f}</div></div>
                        </div>
                        <p class="note-line">CV {m['cv_recall_mean']:.3f} ± {m['cv_recall_std']:.3f} · FN {m['false_negatives']}/{rec['test_positive_count']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    rows = [
        {
            "Disease": rec["display_name"],
            "Winning Model": rec["best_model"],
            "Rows": rec["rows"],
            "Positive %": round(rec["positive_rate"] * 100, 1),
            "CV Recall": rec["selected_metrics"]["cv_recall_mean"],
            "CV Std": rec["selected_metrics"]["cv_recall_std"],
            "Test Recall": rec["selected_metrics"]["test_recall"],
            "Precision": rec["selected_metrics"]["test_precision"],
            "F1": rec["selected_metrics"]["test_f1"],
            "ROC-AUC": rec["selected_metrics"]["test_roc_auc"],
            "Missed (FN)": f"{rec['selected_metrics']['false_negatives']}/{rec['test_positive_count']}",
        }
        for rec in metrics["diseases"].values()
    ]
    df_table = pd.DataFrame(rows)

    c_left, c_right = st.columns([1.25, 1.0], gap="medium")
    with c_left:
        st.markdown("### Recall & ROC-AUC comparison")
        st.bar_chart(
            df_table.set_index("Disease")[["CV Recall", "Test Recall", "ROC-AUC"]],
            color=[ACCENT, INK, "#94A3B8"],
            height=300,
        )
    with c_right:
        st.markdown("### Summary table")
        st.dataframe(df_table, width="stretch", hide_index=True, height=300)

    st.markdown("### Confusion matrices & candidates tested")
    for key, rec in metrics["diseases"].items():
        m = rec["selected_metrics"]
        cm = m["confusion_matrix"]
        with st.expander(f"{rec['display_name']} — {rec['best_model']}"):
            st.caption(MODEL_NOTES.get(key, rec["dataset_source"]))
            cm_df = pd.DataFrame(
                cm,
                index=["Actual: Healthy (0)", "Actual: Disease (1)"],
                columns=["Pred: Healthy (0)", "Pred: Disease (1)"],
            )
            st.table(cm_df)
            cand_rows = [
                {
                    "Candidate": cname,
                    "CV Recall": cm_info["cv_recall_mean"],
                    "CV Std": cm_info["cv_recall_std"],
                    "Test Recall": cm_info["test_recall"],
                    "Precision": cm_info["test_precision"],
                    "F1": cm_info["test_f1"],
                    "ROC-AUC": cm_info["test_roc_auc"],
                    "FN": cm_info["false_negatives"],
                }
                for cname, cm_info in rec["all_candidates"].items()
            ]
            st.dataframe(pd.DataFrame(cand_rows), width="stretch", hide_index=True)


with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">Multi-Disease <span>ML</span></div>
        <div class="sb-author">Built by <strong>Krupali Nimje</strong></div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigation",
        ["Predict Disease", "Model Performance"],
        label_visibility="collapsed",
    )
    st.markdown(
        """
        <div class="sb-box">
            <strong style="color:#111827;">Why recall?</strong><br>
            In screening, missing a sick patient matters more than flagging someone for a follow-up test.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption(f"API: `{API_URL}`")
    st.caption("Educational demo · Not medical advice.")

if page == "Predict Disease":
    render_prediction_page()
else:
    render_metrics_page()

st.markdown(
    """
    <div class="footer-line">
        <span>Krupali Nimje · Multi-Disease Prediction</span>
        <span>Python · scikit-learn · FastAPI · Streamlit</span>
    </div>
    """,
    unsafe_allow_html=True,
)
