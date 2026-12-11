"""Utilitas eksplorasi data (EDA) untuk dashboard dan StrokeSight Assistant.

Menyediakan statistik ringkas, data distribusi untuk visualisasi Plotly, serta
query terfilter berbasis dataset asli tanpa mengarang angka.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.preprocess import DEFAULT_DATA_PATH, NUMERIC_FEATURES, load_raw_data

try:
    import streamlit as st
    _cache_data = st.cache_data(show_spinner=False)
except Exception:  # pragma: no cover - fallback di luar konteks Streamlit
    def _cache_data(func):
        return lru_cache(maxsize=8)(func)


@_cache_data
def load_eda_dataframe(data_path: str | None = None) -> pd.DataFrame:
    """Memuat dataframe bersih (tanpa id dan gender 'Other') dengan cache."""
    path = Path(data_path) if data_path else DEFAULT_DATA_PATH
    df = load_raw_data(path)
    df["stroke_label"] = df["stroke"].map({0: "Tidak Stroke", 1: "Stroke"})
    return df


@_cache_data
def get_summary() -> Dict[str, Any]:
    """Mengembalikan statistik ringkas dataset untuk KPI dan chatbot."""
    df = load_eda_dataframe()
    total_rows = int(len(df))
    stroke_cases = int((df["stroke"] == 1).sum())
    non_stroke_cases = int((df["stroke"] == 0).sum())
    stroke_pct = round(float(stroke_cases / total_rows * 100), 2)

    return {
        "total_patients": total_rows,
        "stroke_cases": stroke_cases,
        "non_stroke_cases": non_stroke_cases,
        "stroke_rate_pct": stroke_pct,
        "avg_age": round(float(df["age"].mean()), 1),
        "median_age": round(float(df["age"].median()), 1),
        "avg_glucose": round(float(df["avg_glucose_level"].mean()), 1),
        "median_glucose": round(float(df["avg_glucose_level"].median()), 1),
        "avg_bmi": round(float(df["bmi"].dropna().mean()), 1),
        "median_bmi": round(float(df["bmi"].dropna().median()), 1),
        "bmi_missing_count": int(df["bmi"].isna().sum()),
        "hypertension_pct": round(float(df["hypertension"].mean() * 100), 2),
        "heart_disease_pct": round(float(df["heart_disease"].mean() * 100), 2),
        "gender_counts": {str(k): int(v) for k, v in df["gender"].value_counts().items()},
    }


@_cache_data
def get_distributions() -> Dict[str, Any]:
    """Menyiapkan data distribusi target, numerik, kategorikal, dan korelasi."""
    df = load_eda_dataframe()

    target_dist = {
        "Tidak Stroke (0)": int((df["stroke"] == 0).sum()),
        "Stroke (1)": int((df["stroke"] == 1).sum()),
    }

    numeric_corr = df[NUMERIC_FEATURES + ["hypertension", "heart_disease", "stroke"]].corr()
    corr_dict = {
        "columns": list(numeric_corr.columns),
        "matrix": [[round(float(val), 4) for val in row] for row in numeric_corr.to_numpy()],
    }

    categorical_cols = [
        "gender",
        "hypertension",
        "heart_disease",
        "ever_married",
        "work_type",
        "Residence_type",
        "smoking_status",
    ]
    cat_rates: Dict[str, List[Dict[str, Any]]] = {}
    for col in categorical_cols:
        grouped = (
            df.groupby(col, dropna=False)["stroke"]
            .agg(["count", "sum", "mean"])
            .reset_index()
        )
        cat_rates[col] = [
            {
                "category": str(row[col]),
                "total": int(row["count"]),
                "stroke_count": int(row["sum"]),
                "stroke_rate_pct": round(float(row["mean"] * 100), 2),
            }
            for _, row in grouped.iterrows()
        ]

    return {
        "target_distribution": target_dist,
        "correlation": corr_dict,
        "categorical_stroke_rates": cat_rates,
    }


def apply_eda_filters(df: pd.DataFrame, filters: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """Menerapkan filter dinamis ke dataframe EDA."""
    if not filters:
        return df

    filtered = df.copy()

    if filters.get("age_min") is not None:
        filtered = filtered[filtered["age"] >= float(filters["age_min"])]
    if filters.get("age_max") is not None:
        filtered = filtered[filtered["age"] <= float(filters["age_max"])]
    if filters.get("glucose_min") is not None:
        filtered = filtered[filtered["avg_glucose_level"] >= float(filters["glucose_min"])]
    if filters.get("glucose_max") is not None:
        filtered = filtered[filtered["avg_glucose_level"] <= float(filters["glucose_max"])]
    if filters.get("bmi_min") is not None:
        filtered = filtered[filtered["bmi"].fillna(-1) >= float(filters["bmi_min"])]
    if filters.get("bmi_max") is not None:
        filtered = filtered[filtered["bmi"].fillna(999) <= float(filters["bmi_max"])]

    for col in [
        "gender",
        "ever_married",
        "work_type",
        "Residence_type",
        "smoking_status",
    ]:
        val = filters.get(col)
        if val is not None and val != "Semua":
            if isinstance(val, list):
                if val:
                    filtered = filtered[filtered[col].isin(val)]
            else:
                filtered = filtered[filtered[col] == val]

    for bcol in ["hypertension", "heart_disease"]:
        val = filters.get(bcol)
        if val is not None and val != "Semua":
            if isinstance(val, list):
                if val:
                    filtered = filtered[filtered[bcol].isin([int(x) for x in val])]
            else:
                filtered = filtered[filtered[bcol] == int(val)]

    return filtered


def query_eda(
    group_by: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Menjalankan query EDA berfilter untuk dashboard dan chatbot.

    Parameters
    ----------
    group_by:
        Kolom pengelompokan ('gender', 'hypertension', 'heart_disease',
        'ever_married', 'work_type', 'Residence_type', 'smoking_status',
        'age_group', 'glucose_group', 'bmi_group', atau None).
    filters:
        Kamus filter opsional seperti {'age_min': 50, 'gender': 'Male', ...}.
    """
    df = load_eda_dataframe()
    filtered = apply_eda_filters(df, filters)
    total = int(len(filtered))

    if total == 0:
        return {
            "total_filtered": 0,
            "stroke_count": 0,
            "non_stroke_count": 0,
            "stroke_rate_pct": 0.0,
            "group_by": group_by,
            "groups": [],
            "filters_applied": filters or {},
            "note": "Tidak ada data pasien yang sesuai dengan filter tersebut.",
        }

    stroke_count = int((filtered["stroke"] == 1).sum())
    non_stroke_count = total - stroke_count
    stroke_rate_pct = round(float(stroke_count / total * 100), 2)

    groups_data: List[Dict[str, Any]] = []
    if group_by:
        work_df = filtered.copy()
        target_col = group_by

        if group_by == "age_group":
            bins = [0, 30, 45, 60, 75, 120]
            labels = ["< 30 thn", "30–44 thn", "45–59 thn", "60–74 thn", "75+ thn"]
            work_df["age_group"] = pd.cut(
                work_df["age"], bins=bins, labels=labels, right=False
            ).astype(str)
        elif group_by == "glucose_group":
            bins = [0, 100, 126, 500]
            labels = ["Normal (<100)", "Pra-diabetes (100–125)", "Tinggi (≥126)"]
            work_df["glucose_group"] = pd.cut(
                work_df["avg_glucose_level"], bins=bins, labels=labels, right=False
            ).astype(str)
        elif group_by == "bmi_group":
            valid_bmi = work_df.dropna(subset=["bmi"]).copy()
            bins = [0, 18.5, 25.0, 30.0, 150]
            labels = ["Kurus (<18.5)", "Normal (18.5–24.9)", "Overweight (25–29.9)", "Obesitas (≥30)"]
            valid_bmi["bmi_group"] = pd.cut(
                valid_bmi["bmi"], bins=bins, labels=labels, right=False
            ).astype(str)
            work_df = valid_bmi

        if target_col in work_df.columns:
            grouped = (
                work_df.groupby(target_col, dropna=False, observed=False)["stroke"]
                .agg(["count", "sum", "mean"])
                .reset_index()
            )
            for _, row in grouped.iterrows():
                cnt = int(row["count"])
                scnt = int(row["sum"])
                groups_data.append(
                    {
                        "category": str(row[target_col]),
                        "total": cnt,
                        "stroke_count": scnt,
                        "non_stroke_count": cnt - scnt,
                        "stroke_rate_pct": round(float(row["mean"] * 100), 2),
                    }
                )
            if group_by not in {"age_group", "glucose_group", "bmi_group"}:
                groups_data.sort(key=lambda x: x["stroke_rate_pct"], reverse=True)

    return {
        "total_filtered": total,
        "stroke_count": stroke_count,
        "non_stroke_count": non_stroke_count,
        "stroke_rate_pct": stroke_rate_pct,
        "avg_age": round(float(filtered["age"].mean()), 1),
        "avg_glucose": round(float(filtered["avg_glucose_level"].mean()), 1),
        "avg_bmi": round(float(filtered["bmi"].dropna().mean()), 1)
        if filtered["bmi"].notna().any()
        else None,
        "group_by": group_by,
        "groups": groups_data,
        "filters_applied": filters or {},
    }
