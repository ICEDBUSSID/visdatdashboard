"""Modul prapemrosesan data untuk proyek StrokeSight.

Menangani pembersihan data, pemeriksaan kualitas data (missing value, duplikat,
outlier), pembagian data train/test terstratifikasi tanpa data leakage, serta
pembuatan ColumnTransformer untuk imputasi, scaling, dan one-hot encoding.
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Path absolut berbasis lokasi file ini (aman untuk cloud & lintas OS)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "healthcare-dataset-stroke-data.csv"

TARGET_COLUMN = "stroke"
NUMERIC_FEATURES = ["age", "avg_glucose_level", "bmi"]
BINARY_FEATURES = ["hypertension", "heart_disease"]
CATEGORICAL_FEATURES = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def load_raw_data(data_path: Path | str | None = None) -> pd.DataFrame:
    """Memuat dataset stroke dan melakukan pembersihan dasar non-parametrik.

    Pembersihan yang dilakukan:
    - Membuang kolom 'id' (bukan fitur prediktif).
    - Menghapus baris dengan gender == 'Other' (hanya 1 baris pada dataset).
    - Mengonversi kolom 'bmi' menjadi numerik (N/A -> NaN).
    """
    path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {path}")

    df = pd.read_csv(path)

    # Buang kolom id jika ada
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # Hapus baris gender == 'Other' (hanya 1 sampel di dataset)
    if "gender" in df.columns:
        df = df[df["gender"] != "Other"].copy()

    # Pastikan tipe numerik konsisten
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["avg_glucose_level"] = pd.to_numeric(df["avg_glucose_level"], errors="coerce")
    df["hypertension"] = df["hypertension"].astype(int)
    df["heart_disease"] = df["heart_disease"].astype(int)
    df["stroke"] = df["stroke"].astype(int)

    df = df.reset_index(drop=True)
    return df


def get_data_quality_report(df: pd.DataFrame) -> Dict[str, Any]:
    """Menghitung laporan kualitas data: missing values, duplikat, dan outlier IQR."""
    missing = df.isna().sum()
    missing_dict = {col: int(cnt) for col, cnt in missing.items() if cnt > 0}
    duplicates = int(df.duplicated().sum())

    outliers: Dict[str, Dict[str, float | int]] = {}
    for col in NUMERIC_FEATURES:
        series = df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((series < lower) | (series > upper)).sum())
        outliers[col] = {
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "lower_bound": round(lower, 2),
            "upper_bound": round(upper, 2),
            "outlier_count": count,
            "outlier_pct": round(count / len(series) * 100, 2),
        }

    stroke_counts = df[TARGET_COLUMN].value_counts().to_dict()
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": missing_dict,
        "duplicate_rows": duplicates,
        "outliers_iqr": outliers,
        "class_distribution": {int(k): int(v) for k, v in stroke_counts.items()},
        "positive_rate_pct": round(float(df[TARGET_COLUMN].mean() * 100), 2),
    }


def split_data(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Membagi dataset menjadi train dan test set secara stratified (80/20).

    Pemisahan dilakukan SEBELUM imputasi, scaling, maupun SMOTE agar tidak
    terjadi kebocoran data (data leakage).
    """
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor() -> ColumnTransformer:
    """Membangun ColumnTransformer untuk fitur numerik, biner, dan kategorikal.

    - Numerik (age, avg_glucose_level, bmi): imputasi median + StandardScaler
      (wajib untuk KNN agar skala jarak antar fitur seimbang).
    - Kategorikal: OneHotEncoder dengan handle_unknown='ignore'.
    - Biner (hypertension, heart_disease): diteruskan langsung (0/1).
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    return preprocessor
