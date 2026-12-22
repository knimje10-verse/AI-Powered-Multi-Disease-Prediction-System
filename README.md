# Multi-Disease Prediction

> **Not medical advice.** This project is an educational machine learning application. It cannot diagnose, treat, or replace evaluation by a qualified healthcare professional.

A full-stack Python machine learning project that trains, evaluates, serves, and visualizes risk predictions for **six diseases** using leak-free scikit-learn / `imbalanced-learn` pipelines, a **FastAPI** backend, a **Streamlit** web app, and **pytest** automated tests.

---

## Screenshots

- `[Screenshot Placeholder: Streamlit Predict Disease page with probability bar and risk alert]`
- `[Screenshot Placeholder: Streamlit Model Performance page showing metrics table and bar chart]`
- `[Screenshot Placeholder: FastAPI interactive Swagger docs at /docs]`

---

## Supported Diseases & Datasets

For **all six models**, the target is standardized so **`1 = disease`** and **`0 = no disease`**:

| Disease Key | Display Name | Dataset Source | Rows | Features | Key Cleaning Notes |
|---|---|---|---|---|---|
| `heart` | Heart Disease | Local `data/heart.csv` (Cleveland-style clinical features) | 303 | 13 | Labels verified via `exang`/`oldpeak`/`thalach` and flipped (`target = 1 - target`) so `1 = heart disease`. |
| `diabetes` | Diabetes | Local `data/diabetes.csv` (Pima Indians Diabetes format) | 768 | 8 | Impossible zeros in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` replaced with `NaN`. |
| `kidney` | Chronic Kidney Disease | Local `data/kidney.csv` | 400 | 24 | Dropped `id`, replaced `?` / `\t?` with `NaN`, stripped tabs/whitespace, coerced `pcv`, `wc`, `rc` to numeric, mapped `ckd → 1`, `notckd → 0`. |
| `stroke` | Stroke Risk | Local `data/stroke.csv` | 5,110 | 10 | Dropped `id`; severely imbalanced (`4.9%` positive), handled with `class_weight='balanced'` / `SMOTE`. |
| `liver` | Liver Disease | Local `data/liver.csv` (Indian Liver Patient Dataset format) | 583 | 10 | Mapped raw `Dataset=1` (liver patient) → `1` and `2` (not) → `0`. |
| `breast_cancer` | Breast Cancer | `sklearn.datasets.load_breast_cancer` (Wisconsin Diagnostic) | 569 | 30 | Flipped raw sklearn target (`0 = malignant`) so `1 = malignant (cancer)`. |

---

## Real Model Performance (`models/metrics.json`)

Every model used an **80/20 stratified train/test split (`random_state=42`)** performed **before** any imputation, scaling, encoding, or `SMOTE`. Winners were selected by **5-fold cross-validation recall** on the training set.

| Disease | Winning Model | CV Recall (mean ± std) | Test Recall | Test Precision | Test F1 | Test ROC-AUC | Missed (FN) | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---|---|---|---|---|---|---|---|
| **Heart Disease** | Random Forest | `0.7727 ± 0.0643` | `0.7500` | `0.8750` | `0.8077` | `0.9210` | `7 / 28` | `[[30, 3], [7, 21]]` |
| **Diabetes** | Random Forest (balanced) | `0.7055 ± 0.0602` | `0.6852` | `0.6167` | `0.6491` | `0.8263` | `17 / 54` | `[[77, 23], [17, 37]]` |
| **Chronic Kidney Disease** | Random Forest | `0.9950 ± 0.0100` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0 / 50` | `[[30, 0], [0, 50]]` |
| **Stroke Risk** | Logistic Regression (balanced) | `0.7990 ± 0.0525` | `0.8000` | `0.1379` | `0.2353` | `0.8437` | `10 / 50` | `[[722, 250], [10, 40]]` |
| **Liver Disease** | Random Forest (SMOTE) | `0.8049 ± 0.0421` | `0.8795` | `0.7849` | `0.8295` | `0.7713` | `10 / 83` | `[[14, 20], [10, 73]]` |
| **Breast Cancer** | Logistic Regression | `0.9471 ± 0.0432` | `0.9286` | `0.9750` | `0.9512` | `0.9960` | `3 / 42` | `[[71, 1], [3, 39]]` |

*(Heart note: after flipping `heart.csv` to the medically correct labels, Random Forest edged out Logistic Regression on 5-fold CV recall: `0.7727` vs `0.7636`, though Logistic Regression achieved `0.8214` test recall on the 61-row split.)*

---

## Project Structure

```text
multi-disease-prediction/
├── data/                   # Raw CSV datasets (heart, diabetes, kidney, stroke, liver)
├── models/                 # Saved <disease>_model.joblib, <disease>_columns.joblib & metrics.json
├── notebooks/              # Exploration & baseline notebooks (01_heart to 06_breast_cancer)
├── src/
│   ├── __init__.py
│   ├── config.py           # Disease metadata, file paths, target names, validated input schemas
│   ├── data.py             # Safe dataset loaders & label/string cleaning
│   ├── train.py            # Repeatable training & evaluation pipeline -> models/metrics.json
│   └── api.py              # FastAPI service (/health, /diseases, /predict/{disease})
├── tests/
│   └── test_app.py         # pytest suite (health, model loading, valid & invalid predictions)
├── app.py                  # Streamlit web interface (Predict + Model Performance pages)
├── run.ps1                 # One-command Windows launcher for API + Streamlit
├── Dockerfile              # Container image definition
├── docker-compose.yml      # Runs FastAPI and Streamlit containers together
├── requirements.txt        # Pinned Python packages from venv
├── .gitignore
└── README.md
```

---

## Install & Run (Windows PowerShell)

### 1. Create and activate the virtual environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Train all 6 models & generate `models/metrics.json`
```powershell
python -m src.train
```

### 3. Run the web app (Guided Health Quiz + FastAPI backend)
```powershell
.\run.ps1
```
Or manually:
```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8010
```
- **Guided Health Quiz UI:** http://127.0.0.1:8010 (and `/quiz`)
- **Interactive API docs:** http://127.0.0.1:8010/docs
- **Health check:** http://127.0.0.1:8010/health
- **Field schemas:** http://127.0.0.1:8010/diseases
- **Real metrics JSON:** http://127.0.0.1:8010/metrics

### 4. Optional: Run the Streamlit prototype
```powershell
.\venv\Scripts\Activate.ps1
streamlit run app.py
```
- Web UI: http://localhost:8501

### Run automated tests
```powershell
pytest -v
```

### Optional: Run with Docker Compose
```powershell
docker compose up --build
```
*(Note: The Dockerfile uses `python:3.12-slim` while this local environment uses Python 3.15.2 — if any pinned package wheel differs across Python versions, adjust the base image tag or relax pins before building the container.)*

---

## Limitations

- **Small public datasets:** Several datasets have only 303–768 rows (`heart`, `kidney`, `breast_cancer`, `liver`, `diabetes`). Small test splits (61–154 rows) mean a single patient shifts recall or accuracy by 1–2%.
- **Screening trade-offs (Recall vs Precision):** Optimizing for recall reduces missed disease cases (false negatives) but increases false alarms (false positives).
- **Stroke low precision (`0.1379`):** Because only `4.9%` of rows in `stroke.csv` are positive, `Logistic Regression (balanced)` catches `80%` of strokes (`40/50`) but flags `250` healthy patients for follow-up.
- **Kidney near-perfect score (`1.0000` test AUC/F1):** The 400-row public CKD dataset is very cleanly separated; a perfect test score does **not** generalize to real hospital data without external validation.
- **No external clinical validation:** Models are trained strictly on public benchmark datasets and have not been validated by doctors or regulatory bodies.
- **Not medical advice:** Never use predictions from this project for diagnosis, medication, or emergency decisions.
