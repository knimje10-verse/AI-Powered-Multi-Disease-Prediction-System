"""Central configuration for all six diseases, paths, targets, and input schemas."""

from pathlib import Path
from typing import Any, Dict

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

DISCLAIMER = (
    "Not medical advice. This tool is an educational machine learning project "
    "and cannot diagnose, treat, or replace evaluation by a qualified doctor."
)


def _num(label: str, field_type: str, min_val: float, max_val: float, default: float) -> Dict[str, Any]:
    return {
        "label": label,
        "type": field_type,  # "int" or "float"
        "min": min_val,
        "max": max_val,
        "default": default,
    }


def _cat(label: str, options: list[str], default: str) -> Dict[str, Any]:
    return {
        "label": label,
        "type": "category",
        "options": options,
        "default": default,
    }


BREAST_CANCER_FIELDS: Dict[str, Dict[str, Any]] = {
    "mean radius": _num("Mean cell radius (mm)", "float", 0.0, 50.0, 13.37),
    "mean texture": _num("Mean texture (gray-scale std dev)", "float", 0.0, 60.0, 18.84),
    "mean perimeter": _num("Mean cell perimeter", "float", 0.0, 300.0, 86.24),
    "mean area": _num("Mean cell area", "float", 0.0, 5000.0, 551.1),
    "mean smoothness": _num("Mean smoothness", "float", 0.0, 0.5, 0.0959),
    "mean compactness": _num("Mean compactness", "float", 0.0, 1.0, 0.0926),
    "mean concavity": _num("Mean concavity", "float", 0.0, 1.0, 0.0615),
    "mean concave points": _num("Mean concave points", "float", 0.0, 0.5, 0.0335),
    "mean symmetry": _num("Mean symmetry", "float", 0.0, 0.6, 0.1792),
    "mean fractal dimension": _num("Mean fractal dimension", "float", 0.0, 0.3, 0.0615),
    "radius error": _num("Radius standard error", "float", 0.0, 10.0, 0.3242),
    "texture error": _num("Texture standard error", "float", 0.0, 10.0, 1.108),
    "perimeter error": _num("Perimeter standard error", "float", 0.0, 50.0, 2.287),
    "area error": _num("Area standard error", "float", 0.0, 1000.0, 24.53),
    "smoothness error": _num("Smoothness standard error", "float", 0.0, 0.1, 0.0064),
    "compactness error": _num("Compactness standard error", "float", 0.0, 0.5, 0.0204),
    "concavity error": _num("Concavity standard error", "float", 0.0, 1.0, 0.0259),
    "concave points error": _num("Concave points standard error", "float", 0.0, 0.2, 0.0109),
    "symmetry error": _num("Symmetry standard error", "float", 0.0, 0.2, 0.0187),
    "fractal dimension error": _num("Fractal dimension standard error", "float", 0.0, 0.1, 0.0032),
    "worst radius": _num("Worst (largest) radius", "float", 0.0, 60.0, 14.97),
    "worst texture": _num("Worst texture", "float", 0.0, 80.0, 25.41),
    "worst perimeter": _num("Worst perimeter", "float", 0.0, 400.0, 97.66),
    "worst area": _num("Worst area", "float", 0.0, 8000.0, 686.5),
    "worst smoothness": _num("Worst smoothness", "float", 0.0, 0.5, 0.1313),
    "worst compactness": _num("Worst compactness", "float", 0.0, 2.0, 0.2119),
    "worst concavity": _num("Worst concavity", "float", 0.0, 2.0, 0.2267),
    "worst concave points": _num("Worst concave points", "float", 0.0, 0.6, 0.0999),
    "worst symmetry": _num("Worst symmetry", "float", 0.0, 1.0, 0.2822),
    "worst fractal dimension": _num("Worst fractal dimension", "float", 0.0, 0.5, 0.08),
}

DISEASES: Dict[str, Dict[str, Any]] = {
    "heart": {
        "display_name": "Heart Disease",
        "file_path": DATA_DIR / "heart.csv",
        "target_col": "target",
        "positive_label": "Heart disease likely",
        "negative_label": "No heart disease likely",
        "imbalanced": False,
        "dataset_source": "Heart Disease CSV (Cleveland-style clinical features; labels flipped in code so 1 = heart disease)",
        "fields": {
            "age": _num("Age (years)", "int", 18, 120, 55),
            "sex": _num("Biological sex (1 = Male, 0 = Female)", "int", 0, 1, 1),
            "cp": _num("Chest pain type (0–3)", "int", 0, 3, 1),
            "trestbps": _num("Resting blood pressure (mm Hg)", "int", 70, 250, 130),
            "chol": _num("Serum cholesterol (mg/dL)", "int", 80, 650, 240),
            "fbs": _num("Fasting blood sugar > 120 mg/dL (1 = Yes, 0 = No)", "int", 0, 1, 0),
            "restecg": _num("Resting ECG results (0–2)", "int", 0, 2, 1),
            "thalach": _num("Maximum heart rate achieved (bpm)", "int", 50, 240, 153),
            "exang": _num("Exercise-induced chest pain / angina (1 = Yes, 0 = No)", "int", 0, 1, 0),
            "oldpeak": _num("ST depression induced by exercise", "float", 0.0, 10.0, 0.8),
            "slope": _num("Slope of peak exercise ST segment (0–2)", "int", 0, 2, 1),
            "ca": _num("Major vessels colored by fluoroscopy (0–4)", "int", 0, 4, 0),
            "thal": _num("Thalassemia test code (0–3)", "int", 0, 3, 2),
        },
    },
    "diabetes": {
        "display_name": "Diabetes",
        "file_path": DATA_DIR / "diabetes.csv",
        "target_col": "Outcome",
        "positive_label": "Diabetes likely",
        "negative_label": "No diabetes likely",
        "imbalanced": True,
        "dataset_source": "Pima Indians Diabetes CSV (zeros in 5 clinical fields treated as missing)",
        "fields": {
            "Pregnancies": _num("Number of pregnancies", "int", 0, 25, 3),
            "Glucose": _num("Plasma glucose level (mg/dL)", "float", 20.0, 300.0, 117.0),
            "BloodPressure": _num("Diastolic blood pressure (mm Hg)", "float", 20.0, 180.0, 72.0),
            "SkinThickness": _num("Triceps skin fold thickness (mm)", "float", 1.0, 120.0, 29.0),
            "Insulin": _num("2-hour serum insulin (mu U/mL)", "float", 1.0, 1000.0, 125.0),
            "BMI": _num("Body mass index (kg/m²)", "float", 10.0, 80.0, 32.3),
            "DiabetesPedigreeFunction": _num("Diabetes pedigree function (family history score)", "float", 0.05, 3.0, 0.372),
            "Age": _num("Age (years)", "int", 18, 120, 29),
        },
    },
    "kidney": {
        "display_name": "Chronic Kidney Disease",
        "file_path": DATA_DIR / "kidney.csv",
        "target_col": "classification",
        "positive_label": "Chronic kidney disease (CKD) likely",
        "negative_label": "No CKD likely",
        "imbalanced": False,
        "dataset_source": "Chronic Kidney Disease CSV (id dropped, whitespace/'?' cleaned, 1 = ckd)",
        "fields": {
            "age": _num("Age (years)", "float", 1.0, 120.0, 55.0),
            "bp": _num("Blood pressure (mm Hg)", "float", 40.0, 220.0, 80.0),
            "sg": _num("Urine specific gravity (e.g. 1.005–1.025)", "float", 1.0, 1.05, 1.02),
            "al": _num("Albumin level in urine (0–5)", "float", 0.0, 5.0, 0.0),
            "su": _num("Sugar level in urine (0–5)", "float", 0.0, 5.0, 0.0),
            "rbc": _cat("Red blood cells in urine", ["normal", "abnormal"], "normal"),
            "pc": _cat("Pus cells in urine", ["normal", "abnormal"], "normal"),
            "pcc": _cat("Pus cell clumps", ["notpresent", "present"], "notpresent"),
            "ba": _cat("Bacteria in urine", ["notpresent", "present"], "notpresent"),
            "bgr": _num("Blood glucose random (mg/dL)", "float", 20.0, 600.0, 121.0),
            "bu": _num("Blood urea (mg/dL)", "float", 1.0, 500.0, 42.0),
            "sc": _num("Serum creatinine (mg/dL)", "float", 0.1, 100.0, 1.3),
            "sod": _num("Sodium (mEq/L)", "float", 1.0, 200.0, 138.0),
            "pot": _num("Potassium (mEq/L)", "float", 1.0, 60.0, 4.4),
            "hemo": _num("Hemoglobin (g/dL)", "float", 2.0, 25.0, 12.65),
            "pcv": _num("Packed cell volume (%)", "float", 5.0, 70.0, 40.0),
            "wc": _num("White blood cell count (cells/cumm)", "float", 1000.0, 35000.0, 8000.0),
            "rc": _num("Red blood cell count (millions/cumm)", "float", 1.0, 10.0, 4.8),
            "htn": _cat("Hypertension (high blood pressure)", ["no", "yes"], "no"),
            "dm": _cat("Diabetes mellitus", ["no", "yes"], "no"),
            "cad": _cat("Coronary artery disease", ["no", "yes"], "no"),
            "appet": _cat("Appetite", ["good", "poor"], "good"),
            "pe": _cat("Pedal edema (swelling in feet)", ["no", "yes"], "no"),
            "ane": _cat("Anemia", ["no", "yes"], "no"),
        },
    },
    "stroke": {
        "display_name": "Stroke Risk",
        "file_path": DATA_DIR / "stroke.csv",
        "target_col": "stroke",
        "positive_label": "Elevated stroke risk",
        "negative_label": "Lower stroke risk",
        "imbalanced": True,
        "dataset_source": "Stroke Prediction CSV (id dropped; severely imbalanced at ~4.9% positive)",
        "fields": {
            "gender": _cat("Gender", ["Female", "Male", "Other"], "Female"),
            "age": _num("Age (years)", "float", 0.0, 120.0, 45.0),
            "hypertension": _num("Hypertension (1 = Yes, 0 = No)", "int", 0, 1, 0),
            "heart_disease": _num("History of heart disease (1 = Yes, 0 = No)", "int", 0, 1, 0),
            "ever_married": _cat("Ever married?", ["No", "Yes"], "Yes"),
            "work_type": _cat("Work type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"], "Private"),
            "Residence_type": _cat("Residence type", ["Urban", "Rural"], "Urban"),
            "avg_glucose_level": _num("Average blood glucose level (mg/dL)", "float", 40.0, 350.0, 91.88),
            "bmi": _num("Body mass index (kg/m²)", "float", 10.0, 100.0, 28.1),
            "smoking_status": _cat("Smoking status", ["never smoked", "formerly smoked", "smokes", "Unknown"], "never smoked"),
        },
    },
    "liver": {
        "display_name": "Liver Disease",
        "file_path": DATA_DIR / "liver.csv",
        "target_col": "Dataset",
        "positive_label": "Liver disease likely",
        "negative_label": "No liver disease likely",
        "imbalanced": True,
        "dataset_source": "Indian Liver Patient Dataset CSV (Dataset 1 = disease, 2 = healthy mapped to 1/0)",
        "fields": {
            "Age": _num("Age (years)", "int", 1, 120, 45),
            "Gender": _cat("Gender", ["Male", "Female"], "Male"),
            "Total_Bilirubin": _num("Total bilirubin (mg/dL)", "float", 0.1, 100.0, 1.0),
            "Direct_Bilirubin": _num("Direct bilirubin (mg/dL)", "float", 0.0, 40.0, 0.3),
            "Alkaline_Phosphotase": _num("Alkaline phosphatase (IU/L)", "int", 20, 3000, 208),
            "Alamine_Aminotransferase": _num("Alanine aminotransferase / ALT (IU/L)", "int", 5, 3000, 35),
            "Aspartate_Aminotransferase": _num("Aspartate aminotransferase / AST (IU/L)", "int", 5, 6000, 42),
            "Total_Protiens": _num("Total proteins (g/dL)", "float", 1.0, 12.0, 6.6),
            "Albumin": _num("Albumin (g/dL)", "float", 0.5, 7.0, 3.1),
            "Albumin_and_Globulin_Ratio": _num("Albumin and globulin ratio", "float", 0.1, 4.0, 0.93),
        },
    },
    "breast_cancer": {
        "display_name": "Breast Cancer",
        "file_path": None,  # Loaded from sklearn.datasets.load_breast_cancer
        "target_col": "target",
        "positive_label": "Malignant tumor likely",
        "negative_label": "Benign tumor likely",
        "imbalanced": False,
        "dataset_source": "scikit-learn load_breast_cancer (Wisconsin Diagnostic; flipped so 1 = malignant)",
        "fields": BREAST_CANCER_FIELDS,
    },
}

DISEASE_NAMES = list(DISEASES.keys())
