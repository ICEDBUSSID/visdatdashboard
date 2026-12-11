"""Modul evaluasi dan pemuat artefak metrik model StrokeSight."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

try:
    import streamlit as st
    _cache_data = st.cache_data(show_spinner=False)
except Exception:  # pragma: no cover
    def _cache_data(func):
        return lru_cache(maxsize=4)(func)


@_cache_data
def get_model_metrics() -> Dict[str, Any]:
    """Memuat metrik performa ketiga model dan perbandingan strategi imbalance."""
    metrics_path = MODELS_DIR / "metrics.json"
    if not metrics_path.exists():
        from src.train import run_training
        return run_training()

    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


@_cache_data
def get_chart_data() -> Dict[str, Any]:
    """Memuat data kurva ROC, PR, kalibrasi, feature importance, dan SHAP."""
    chart_path = MODELS_DIR / "chart_data.json"
    if not chart_path.exists():
        from src.train import run_training
        run_training()

    with open(chart_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_feature_importance(top_n: int = 10) -> Dict[str, Any]:
    """Mengembalikan top-N feature importance (RF & XGBoost) serta SHAP global."""
    charts = get_chart_data()
    feat_imp = charts.get("feature_importance", {})
    shap_data = charts.get("shap_summary", {})

    return {
        "random_forest": feat_imp.get("rf", [])[:top_n],
        "xgboost": feat_imp.get("xgb", [])[:top_n],
        "shap_global_xgboost": shap_data.get("global_importance", [])[:top_n],
    }
