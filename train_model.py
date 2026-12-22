"""
train_model.py
Script pelatihan dan perbandingan 3 algoritma Machine Learning (CRISP-DM)
untuk dataset Student Dropout & Academic Success (UCI).

Cara menjalankan:
    python train_model.py
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    classification_report,
    confusion_matrix,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_CANDIDATES = [
    BASE_DIR / "data" / "student_dropout_academic_success.csv",
    BASE_DIR / "data" / "student_dropout_academic_success.csv.csv",
    BASE_DIR / "student_dropout_academic_success.csv",
    BASE_DIR / "student_dropout_academic_success.csv.csv",
]
MODEL_PATH = BASE_DIR / "model_dropout.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"

FEATURE_COLS = [
    "Age at enrollment",
    "Gender",
    "Scholarship holder",
    "Debtor",
    "Tuition fees up to date",
    "Admission grade",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
]

ENGINEERED_COLS = [
    "sem1_approval_rate",
    "sem2_approval_rate",
    "grade_change",
]

ALL_MODEL_COLS = FEATURE_COLS + ENGINEERED_COLS
CLASSES = ["Dropout", "Enrolled", "Graduate"]


def load_dataset(csv_path_or_buffer):
    """Membaca CSV dengan pemisah ';' atau ',' dan merapikan nama kolom."""
    df = pd.read_csv(csv_path_or_buffer, sep=";")
    if df.shape[1] == 1:
        if hasattr(csv_path_or_buffer, "seek"):
            csv_path_or_buffer.seek(0)
        df = pd.read_csv(csv_path_or_buffer, sep=",")
    df.columns = df.columns.str.strip()
    return df


def add_engineered_features(df):
    """Menambahkan fitur turunan secara konsisten untuk training & deployment."""
    out = df[FEATURE_COLS].copy()

    s1_enrolled = out["Curricular units 1st sem (enrolled)"].astype(float)
    s1_approved = out["Curricular units 1st sem (approved)"].astype(float)
    s2_enrolled = out["Curricular units 2nd sem (enrolled)"].astype(float)
    s2_approved = out["Curricular units 2nd sem (approved)"].astype(float)

    out["sem1_approval_rate"] = np.where(s1_enrolled > 0, s1_approved / s1_enrolled, 0.0)
    out["sem2_approval_rate"] = np.where(s2_enrolled > 0, s2_approved / s2_enrolled, 0.0)
    out["grade_change"] = (
        out["Curricular units 2nd sem (grade)"].astype(float)
        - out["Curricular units 1st sem (grade)"].astype(float)
    )
    return out[ALL_MODEL_COLS]


def train_and_evaluate(df):
    """Melatih & membandingkan 3 algoritma dengan Stratified 5-Fold GridSearchCV."""
    missing_cols = [c for c in FEATURE_COLS + ["Target"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom berikut tidak ditemukan di CSV: {missing_cols}")

    X = add_engineered_features(df)
    y = df["Target"].astype(str).str.strip()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "Logistic Regression": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]),
            {
                "clf__C": [0.1, 1.0, 10.0],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "Decision Tree": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", DecisionTreeClassifier(random_state=42)),
            ]),
            {
                "clf__max_depth": [4, 6, 10, None],
                "clf__min_samples_leaf": [5, 10, 20],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", RandomForestClassifier(random_state=42, n_jobs=-1)),
            ]),
            {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [6, 10, None],
                "clf__min_samples_leaf": [2, 5],
                "clf__class_weight": [None, "balanced"],
            },
        ),
    }

    results = []
    best_name = None
    best_score = -1.0
    best_estimator = None
    best_cm = None
    best_report = None

    for name, (pipe, param_grid) in candidates.items():
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="f1_macro",
            n_jobs=1,
        )
        grid.fit(X_train, y_train)

        est = grid.best_estimator_
        y_pred = est.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        f1_macro = float(f1_score(y_test, y_pred, average="macro"))
        prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        dropout_recall = float(
            recall_score(y_test == "Dropout", y_pred == "Dropout", zero_division=0)
        )

        results.append({
            "Model": name,
            "CV F1-Macro": round(float(grid.best_score_), 4),
            "Test Accuracy": round(acc, 4),
            "Test Precision (Macro)": round(prec_macro, 4),
            "Test Recall (Macro)": round(rec_macro, 4),
            "Test F1-Macro": round(f1_macro, 4),
            "Recall Dropout": round(dropout_recall, 4),
            "Best Params": grid.best_params_,
        })

        # Pilih model terbaik berdasarkan F1-Macro pada data uji (adil untuk 3 kelas tidak seimbang)
        if f1_macro > best_score:
            best_score = f1_macro
            best_name = name
            best_estimator = est
            best_cm = confusion_matrix(y_test, y_pred, labels=CLASSES).tolist()
            best_report = classification_report(
                y_test, y_pred, labels=CLASSES, output_dict=True, zero_division=0
            )

    summary = {
        "best_model": best_name,
        "best_f1_macro": round(best_score, 4),
        "classes": CLASSES,
        "feature_cols": FEATURE_COLS,
        "all_model_cols": ALL_MODEL_COLS,
        "comparison": results,
        "confusion_matrix": best_cm,
        "classification_report": best_report,
    }

    return best_estimator, summary


def find_default_csv():
    for path in DATA_CANDIDATES:
        if path.exists():
            return path
    return None


def main():
    csv_path = find_default_csv()
    if csv_path is None:
        raise FileNotFoundError(
            "File CSV tidak ditemukan. Letakkan 'student_dropout_academic_success.csv' "
            "di folder 'data/' atau sejajar dengan train_model.py."
        )

    print(f"Membaca dataset: {csv_path}")
    df = load_dataset(csv_path)
    print(f"Ukuran data: {df.shape[0]:,} baris x {df.shape[1]} kolom")

    print("\nMelatih 3 model dengan GridSearchCV (5-fold Stratified CV)...")
    best_model, summary = train_and_evaluate(df)

    joblib.dump(best_model, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== PERBANDINGAN MODEL ===")
    comp_df = pd.DataFrame(summary["comparison"]).drop(columns=["Best Params"])
    print(comp_df.to_string(index=False))
    print(f"\nModel terbaik: {summary['best_model']} (Test F1-Macro = {summary['best_f1_macro']:.4f})")
    print(f"Model disimpan ke   : {MODEL_PATH}")
    print(f"Ringkasan metrik ke : {METRICS_PATH}")


if __name__ == "__main__":
    main()
