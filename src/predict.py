"""Modul inferensi risiko stroke, simulasi what-if, dan penjelasan SHAP lokal."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from pydantic import BaseModel, Field, ValidationError

from config.fields import FIELDS_CONFIG
from config.risk import (
    RISK_THRESHOLD_HIGH,
    RISK_THRESHOLD_MEDIUM,
    RISK_THRESHOLD_VERY_HIGH,
    classify_risk_level,
)
from src.evaluate import get_model_metrics
from src.preprocess import ALL_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Ambang persentase risiko terkalibrasi diimpor dari config/risk.py

try:
    import streamlit as st
    _cache_resource = st.cache_resource(show_spinner=False)
except Exception:  # pragma: no cover
    def _cache_resource(func):
        return lru_cache(maxsize=2)(func)


class PatientInput(BaseModel):
    """Skema validasi input pasien menggunakan Pydantic."""

    gender: Literal["Male", "Female"] = Field(..., description="Jenis kelamin biologis")
    age: float = Field(..., ge=1.0, le=100.0, description="Usia pasien (1–100 tahun)")
    hypertension: int = Field(..., ge=0, le=1, description="Riwayat hipertensi (0/1)")
    heart_disease: int = Field(..., ge=0, le=1, description="Riwayat penyakit jantung (0/1)")
    ever_married: Literal["Yes", "No"] = Field(..., description="Status pernah menikah")
    work_type: Literal[
        "Private", "Self-employed", "Govt_job", "children", "Never_worked"
    ] = Field(..., description="Jenis pekerjaan")
    Residence_type: Literal["Urban", "Rural"] = Field(..., description="Tipe tempat tinggal")
    avg_glucose_level: float = Field(
        ..., ge=50.0, le=300.0, description="Rata-rata kadar glukosa darah (50–300 mg/dL)"
    )
    bmi: float = Field(..., ge=10.0, le=70.0, description="Indeks Massa Tubuh (10–70 kg/m²)")
    smoking_status: Literal[
        "never smoked", "formerly smoked", "smokes", "Unknown"
    ] = Field(..., description="Status merokok")


def validate_patient_data(patient_data: Dict[str, Any]) -> Dict[str, Any]:
    """Memvalidasi data input pasien dan mengembalikan dictionary bersih."""
    try:
        validated = PatientInput(**patient_data)
        return validated.model_dump()
    except ValidationError as exc:
        errors = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", []))
            label = FIELDS_CONFIG.get(loc, {}).get("label", loc)
            errors.append(f"{label}: {err.get('msg', 'nilai tidak valid')}")
        raise ValueError("Input pasien tidak valid — " + "; ".join(errors)) from exc


@_cache_resource
def load_models() -> Dict[str, Any]:
    """Memuat seluruh model terkalibrasi dan bundel SHAP (cached).

    Jika folder /models belum berisi artefak model, pelatihan otomatis dijalankan
    sekali sebagai cadangan agar aplikasi cloud tetap berjalan.
    """
    required_files = [
        MODELS_DIR / "knn_model.joblib",
        MODELS_DIR / "rf_model.joblib",
        MODELS_DIR / "xgb_model.joblib",
        MODELS_DIR / "shap_bundle.joblib",
        MODELS_DIR / "metrics.json",
    ]
    if not all(p.exists() for p in required_files):
        from src.train import run_training
        run_training()

    shap_bundle = joblib.load(MODELS_DIR / "shap_bundle.joblib")
    explainer = shap.TreeExplainer(shap_bundle["xgb_model"])

    return {
        "knn": joblib.load(MODELS_DIR / "knn_model.joblib"),
        "rf": joblib.load(MODELS_DIR / "rf_model.joblib"),
        "xgb": joblib.load(MODELS_DIR / "xgb_model.joblib"),
        "shap_preprocessor": shap_bundle["preprocessor"],
        "shap_feature_names": shap_bundle["feature_names"],
        "shap_explainer": explainer,
    }


# classify_risk_level diimpor dari config.risk agar konsisten di seluruh aplikasi


def _map_encoded_feature_to_base(encoded_name: str) -> str:
    """Memetakan nama fitur hasil OneHotEncoder kembali ke nama kolom asli."""
    for base in ALL_FEATURES:
        if encoded_name == base or encoded_name.startswith(f"{base}_"):
            return base
    return encoded_name


def _format_patient_value(feature_key: str, raw_value: Any) -> str:
    """Memformat nilai fitur pasien ke label bahasa Indonesia yang mudah dibaca."""
    cfg = FIELDS_CONFIG.get(feature_key, {})
    options = cfg.get("options")
    if isinstance(options, dict) and raw_value in options:
        return str(options[raw_value])
    if feature_key == "age":
        return f"{float(raw_value):.0f} tahun"
    if feature_key == "avg_glucose_level":
        return f"{float(raw_value):.1f} mg/dL"
    if feature_key == "bmi":
        return f"{float(raw_value):.1f} kg/m²"
    return str(raw_value)


def _compute_top_factors(
    models_bundle: Dict[str, Any],
    df_patient: pd.DataFrame,
    patient_dict: Dict[str, Any],
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    """Menghitung kontribusi SHAP lokal per fitur asli untuk satu pasien."""
    pre = models_bundle["shap_preprocessor"]
    feat_names = models_bundle["shap_feature_names"]
    explainer = models_bundle["shap_explainer"]

    X_trans = pre.transform(df_patient)
    shap_raw = explainer.shap_values(X_trans)
    if isinstance(shap_raw, list):
        shap_vec = np.asarray(shap_raw[-1], dtype=float).ravel()
    elif np.asarray(shap_raw).ndim == 3:
        shap_vec = np.asarray(shap_raw, dtype=float)[0, :, -1]
    else:
        shap_vec = np.asarray(shap_raw, dtype=float).ravel()

    # Gabungkan kontribusi one-hot kembali ke 10 fitur utama
    grouped_impact: Dict[str, float] = {f: 0.0 for f in ALL_FEATURES}
    for enc_name, val in zip(feat_names, shap_vec):
        base = _map_encoded_feature_to_base(str(enc_name))
        grouped_impact[base] = grouped_impact.get(base, 0.0) + float(val)

    ranked = sorted(
        grouped_impact.items(),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:top_n]

    factors: List[Dict[str, Any]] = []
    for feat_key, impact in ranked:
        cfg = FIELDS_CONFIG.get(feat_key, {})
        label = cfg.get("label", feat_key)
        val_display = _format_patient_value(feat_key, patient_dict[feat_key])
        if impact > 0.02:
            direction = "meningkatkan"
            desc = f"{label} ({val_display}) cenderung mendorong naik estimasi risiko."
        elif impact < -0.02:
            direction = "menurunkan"
            desc = f"{label} ({val_display}) cenderung menahan atau menurunkan risiko."
        else:
            direction = "netral"
            desc = f"{label} ({val_display}) berdampak kecil pada estimasi ini."

        factors.append(
            {
                "feature": feat_key,
                "label": label,
                "value_display": val_display,
                "impact": round(float(impact), 4),
                "abs_impact": round(float(abs(impact)), 4),
                "direction": direction,
                "explanation": desc,
            }
        )
    return factors


def predict_risk(
    patient_data: Dict[str, Any],
    model: str = "all",
) -> Dict[str, Any]:
    """Menghitung probabilitas risiko stroke dan faktor pengaruh utama.

    Parameters
    ----------
    patient_data:
        Kamus berisi 10 field input pasien.
    model:
        'knn', 'rf', 'xgb', 'best', atau 'all' (memakai model terbaik sebagai utama
        dan menyertakan probabilitas ketiga model).
    """
    clean_data = validate_patient_data(patient_data)
    models_bundle = load_models()
    metrics = get_model_metrics()
    best_key = metrics.get("best_model", {}).get("key", "xgb")

    df_patient = pd.DataFrame([clean_data])[ALL_FEATURES]

    all_probs: Dict[str, float] = {}
    all_percents: Dict[str, float] = {}
    for m_key in ["knn", "rf", "xgb"]:
        prob = float(models_bundle[m_key].predict_proba(df_patient)[0, 1])
        prob = float(np.clip(prob, 0.0, 1.0))
        all_probs[m_key] = round(prob, 4)
        all_percents[m_key] = round(prob * 100.0, 1)

    req_model = model.lower().strip()
    if req_model in {"all", "best", "bandingkan semua"}:
        active_key = best_key
    elif req_model in {"knn", "rf", "xgb"}:
        active_key = req_model
    else:
        raise ValueError("Parameter model harus salah satu dari: 'knn', 'rf', 'xgb', atau 'all'.")

    selected_prob = all_probs[active_key]
    selected_pct = all_percents[active_key]
    risk_level = classify_risk_level(selected_pct)
    top_factors = _compute_top_factors(models_bundle, df_patient, clean_data, top_n=5)

    return {
        "model": active_key,
        "model_name": metrics.get("models", {}).get(active_key, {}).get("name", active_key.upper()),
        "best_model_key": best_key,
        "probability": selected_prob,
        "risk_percent": selected_pct,
        "risk_level": risk_level,
        "all_models": all_probs,
        "all_models_percent": all_percents,
        "top_factors": top_factors,
        "patient_data": clean_data,
    }


def whatif_simulation(
    patient_data: Dict[str, Any],
    changes: Dict[str, Any],
    model: str = "all",
) -> Dict[str, Any]:
    """Mensimulasikan perubahan faktor gaya hidup/medis terhadap estimasi risiko."""
    if not changes:
        raise ValueError("Parameter 'changes' tidak boleh kosong untuk simulasi what-if.")

    before = predict_risk(patient_data, model=model)
    updated_data = dict(before["patient_data"])

    applied: Dict[str, Tuple[Any, Any]] = {}
    for k, v in changes.items():
        if k in ALL_FEATURES:
            applied[k] = (updated_data.get(k), v)
            updated_data[k] = v

    if not applied:
        raise ValueError("Tidak ada fitur valid yang dikenali dalam parameter 'changes'.")

    after = predict_risk(updated_data, model=model)
    diff_pct = round(after["risk_percent"] - before["risk_percent"], 1)

    return {
        "model": before["model"],
        "model_name": before["model_name"],
        "before_percent": before["risk_percent"],
        "before_level": before["risk_level"],
        "after_percent": after["risk_percent"],
        "after_level": after["risk_level"],
        "diff_percent": diff_pct,
        "before": before,
        "after": after,
        "changes_applied": {
            k: {
                "from": _format_patient_value(k, old_v),
                "to": _format_patient_value(k, new_v),
            }
            for k, (old_v, new_v) in applied.items()
        },
    }
