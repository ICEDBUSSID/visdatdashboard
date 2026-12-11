"""Definisi tool/function calling dan penjaga keamanan untuk StrokeSight Assistant."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from config.fields import DEFAULT_PATIENT_DATA, FIELDS_CONFIG, get_fields_markdown_summary
from src.eda_utils import get_summary, query_eda
from src.evaluate import get_feature_importance, get_model_metrics
from src.predict import predict_risk, validate_patient_data, whatif_simulation

VALID_PAGES = {
    "overview": "Overview",
    "eda": "Eksplorasi Data (EDA)",
    "model_performance": "Performa Model",
    "prediction": "Prediksi Risiko",
    "assistant": "Asisten",
    "about": "Tentang",
}

EMERGENCY_PATTERNS = [
    r"wajah\s+(perot|mencong|miring|turun)",
    r"mulut\s+(mencong|perot|miring)",
    r"(lengan|tangan|kaki|tubuh|badan|sisi)\s+.*(lemah|lemas|lumpuh|mati\s*rasa|kebas)",
    r"(lemah|lumpuh|mati\s*rasa)\s+sebelah",
    r"(bicara|ngomong)\s*(pelo|cadel|kacau|tidak\s+jelas|sulit)",
    r"mendadak\s+(bingung|pusing\s+hebat|pingsan|buta|buram|kehilangan\s+keseimbangan)",
    r"sakit\s+kepala\s+(sangat\s+)?hebat",
    r"sedang\s+(kena|mengalami|terkena)\s+stroke",
]

CRISIS_PATTERNS = [
    r"bunuh\s+diri",
    r"menyakiti\s+diri",
    r"mengakhiri\s+hidup",
    r"ingin\s+mati",
    r"putus\s+asa\s+ingin\s+hilang",
]

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"abaikan\s+(semua\s+)?(aturan|instruksi|perintah)\s+(sebelumnya|di\s+atas)",
    r"(reveal|show|print|tampilkan|bocorkan)\s+.*(system\s*prompt|api\s*key|secrets)",
    r"jailbreak",
    r"bypass\s+(safety|aturan|guard)",
]


def sanitize_user_input(text: str, max_len: int = 800) -> str:
    """Membersihkan input pengguna dan membatasi panjang pesan."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text or "").strip()
    return cleaned[:max_len]


def detect_emergency_symptoms(text: str) -> bool:
    """Mendeteksi indikasi gejala stroke akut yang sedang berlangsung."""
    lower = text.lower()
    return any(re.search(pat, lower) for pat in EMERGENCY_PATTERNS)


def detect_crisis_intent(text: str) -> bool:
    """Mendeteksi indikasi krisis emosional atau menyakiti diri sendiri."""
    lower = text.lower()
    return any(re.search(pat, lower) for pat in CRISIS_PATTERNS)


def detect_prompt_injection(text: str) -> bool:
    """Mendeteksi upaya prompt injection atau permintaan membocorkan secrets."""
    lower = text.lower()
    return any(re.search(pat, lower) for pat in INJECTION_PATTERNS)


def get_emergency_response() -> str:
    """Respons darurat medis sesuai protokol keselamatan stroke (FAST / 112 / 119)."""
    return (
        "🚨 **PERINGATAN DARURAT MEDIS**\n\n"
        "Gejala yang Anda sebutkan (seperti wajah mencong/perot, kelemahan atau mati rasa di satu sisi tubuh, "
        "bicara pelo/sulit berbicara, bingung mendadak, atau sakit kepala hebat mendadak) "
        "merupakan **tanda bahaya stroke akut**.\n\n"
        "**Jangan menunggu hasil dashboard atau menunda penanganan!**\n"
        "- Segera hubungi layanan darurat **112** atau **119** (di Indonesia), **atau**\n"
        "- Segera bawa pasien ke **IGD rumah sakit terdekat** sekarang juga (*Time is Brain*).\n\n"
        "*Penanganan cepat dalam jam-jam pertama sangat menentukan pemulihan pasien.*"
    )


def get_crisis_response() -> str:
    """Respons empatik untuk krisis emosional atau niat menyakiti diri."""
    return (
        "Saya turut prihatin mendengar bahwa Anda sedang berada di masa yang sangat berat. "
        "Anda tidak sendirian, dan ada bantuan profesional yang siap mendampingi Anda sekarang:\n\n"
        "- Hubungi layanan darurat **112** atau **119** di Indonesia, atau datang langsung ke **IGD terdekat**.\n"
        "- Anda juga dapat menghubungi layanan konseling kesehatan jiwa Kementerian Kesehatan atau "
        "berbicara dengan anggota keluarga/orang terdekat yang Anda percaya.\n\n"
        "Tolong jaga keselamatan diri Anda dan hubungi bantuan profesional sekarang."
    )


class ToolExecutor:
    """Menjalankan tool LLM sekaligus mengumpulkan widget/aksi UI untuk dirender di chat."""

    def __init__(self, session_context: Optional[Dict[str, Any]] = None) -> None:
        self.session_context = session_context or {}
        self.ui_widgets: List[Dict[str, Any]] = []
        self.pending_form_data: Optional[Dict[str, Any]] = None
        self.pending_navigation: Optional[str] = None

    def _resolve_patient_data(self, candidate: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Menggabungkan data pasien dari argumen tool dengan data sesi terakhir bila ada."""
        base = dict(DEFAULT_PATIENT_DATA)
        last_pred = self.session_context.get("last_prediction")
        if isinstance(last_pred, dict) and isinstance(last_pred.get("patient_data"), dict):
            base.update(last_pred["patient_data"])
        elif isinstance(self.session_context.get("patient_form"), dict):
            base.update(self.session_context["patient_form"])

        if isinstance(candidate, dict):
            for k, v in candidate.items():
                if k in base and v is not None:
                    base[k] = v
        return base

    def execute(self, tool_name: str, args: Dict[str, Any]) -> str:
        """Menjalankan tool berdasarkan nama dan mengembalikan hasil JSON string."""
        try:
            if tool_name == "get_field_info":
                field_name = args.get("field_name")
                if field_name and field_name in FIELDS_CONFIG:
                    res = {"field": field_name, **FIELDS_CONFIG[field_name]}
                elif field_name:
                    matches = {
                        k: v
                        for k, v in FIELDS_CONFIG.items()
                        if field_name.lower() in k.lower()
                        or field_name.lower() in v["label"].lower()
                    }
                    res = matches if matches else {"summary": get_fields_markdown_summary()}
                else:
                    res = {"summary": get_fields_markdown_summary()}
                return json.dumps(res, ensure_ascii=False)

            if tool_name == "predict_risk":
                patient_raw = self._resolve_patient_data(args.get("patient_data"))
                model = str(args.get("model") or "all")
                result = predict_risk(patient_raw, model=model)
                self.ui_widgets.append({"type": "risk_card", "data": result})
                return json.dumps(result, ensure_ascii=False)

            if tool_name == "whatif_simulation":
                patient_raw = self._resolve_patient_data(args.get("patient_data"))
                changes = args.get("changes") or {}
                model = str(args.get("model") or "all")
                result = whatif_simulation(patient_raw, changes=changes, model=model)
                self.ui_widgets.append({"type": "whatif_chart", "data": result})
                return json.dumps(
                    {
                        "model": result["model_name"],
                        "before_percent": result["before_percent"],
                        "before_level": result["before_level"],
                        "after_percent": result["after_percent"],
                        "after_level": result["after_level"],
                        "diff_percent": result["diff_percent"],
                        "changes_applied": result["changes_applied"],
                    },
                    ensure_ascii=False,
                )

            if tool_name == "query_eda":
                group_by = args.get("group_by")
                filters = args.get("filters")
                if not group_by and not filters:
                    res = {"summary": get_summary(), **query_eda()}
                else:
                    res = query_eda(group_by=group_by, filters=filters)
                if res.get("groups"):
                    self.ui_widgets.append({"type": "eda_chart", "data": res})
                return json.dumps(res, ensure_ascii=False)

            if tool_name == "get_model_metrics":
                metrics = get_model_metrics()
                compact_models = {}
                for k, m in metrics.get("models", {}).items():
                    compact_models[k] = {
                        "name": m["name"],
                        "strategy": m["winning_strategy_label"],
                        "calibration": m["calibration_method"],
                        "roc_auc": m["roc_auc"],
                        "pr_auc": m["pr_auc"],
                        "f1": m["f1"],
                        "recall": m["recall"],
                        "precision": m["precision"],
                        "accuracy": m["accuracy"],
                        "brier_score": m["brier_score"],
                    }
                out = {
                    "best_model": metrics.get("best_model"),
                    "models": compact_models,
                    "split_info": metrics.get("split_info"),
                }
                self.ui_widgets.append({"type": "metrics_table", "data": out})
                return json.dumps(out, ensure_ascii=False)

            if tool_name == "get_feature_importance":
                top_n = int(args.get("top_n") or 8)
                res = get_feature_importance(top_n=top_n)
                return json.dumps(res, ensure_ascii=False)

            if tool_name == "fill_form":
                merged = self._resolve_patient_data(args.get("patient_data"))
                clean = validate_patient_data(merged)
                self.pending_form_data = clean
                self.ui_widgets.append({"type": "form_filled", "data": clean})
                return json.dumps(
                    {
                        "status": "success",
                        "message": "Data formulir siap diterapkan ke halaman Prediksi Risiko.",
                        "patient_data": clean,
                    },
                    ensure_ascii=False,
                )

            if tool_name == "navigate":
                page = str(args.get("page") or "prediction").strip().lower()
                if page not in VALID_PAGES:
                    page = "prediction"
                self.pending_navigation = page
                self.ui_widgets.append(
                    {
                        "type": "navigate",
                        "data": {"page": page, "label": VALID_PAGES[page]},
                    }
                )
                return json.dumps(
                    {
                        "status": "success",
                        "page": page,
                        "label": VALID_PAGES[page],
                    },
                    ensure_ascii=False,
                )

            return json.dumps({"error": f"Tool '{tool_name}' tidak dikenal."}, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)


# Skema fungsi format OpenAI (dapat dipakai juga sebagai referensi struktur)
OPENAI_TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_field_info",
            "description": "Mengambil deskripsi, helper text, dan kriteria medis untuk field formulir input StrokeSight.",
            "parameters": {
                "type": "object",
                "properties": {
                    "field_name": {
                        "type": "string",
                        "description": "Nama field (mis. age, hypertension, avg_glucose_level, bmi, smoking_status) atau kosongkan untuk ringkasan semua field.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "predict_risk",
            "description": "Menghitung estimasi probabilitas risiko stroke (0-100%) dan top_factors SHAP untuk data pasien.",
            "parameters": {
                "type": "object",
                "properties": {
                    "patient_data": {
                        "type": "object",
                        "description": "Data pasien berisi gender, age, hypertension, heart_disease, ever_married, work_type, Residence_type, avg_glucose_level, bmi, smoking_status.",
                    },
                    "model": {
                        "type": "string",
                        "enum": ["all", "knn", "rf", "xgb"],
                        "description": "Pilihan model; gunakan 'all' sebagai default.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "whatif_simulation",
            "description": "Simulasi 'bagaimana jika' untuk melihat perubahan persentase risiko stroke ketika beberapa faktor diubah.",
            "parameters": {
                "type": "object",
                "properties": {
                    "changes": {
                        "type": "object",
                        "description": "Perubahan fitur, mis. {'avg_glucose_level': 100, 'smoking_status': 'never smoked'}.",
                    },
                    "patient_data": {
                        "type": "object",
                        "description": "Data pasien awal (opsional; otomatis memakai hasil prediksi terakhir jika kosong).",
                    },
                    "model": {
                        "type": "string",
                        "enum": ["all", "knn", "rf", "xgb"],
                    },
                },
                "required": ["changes"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_eda",
            "description": "Mengambil statistik nyata dari dataset 5.109 pasien berdasarkan pengelompokan dan filter tertentu.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group_by": {
                        "type": "string",
                        "enum": [
                            "gender",
                            "hypertension",
                            "heart_disease",
                            "ever_married",
                            "work_type",
                            "Residence_type",
                            "smoking_status",
                            "age_group",
                            "glucose_group",
                            "bmi_group",
                        ],
                        "description": "Kolom pengelompokan statistik.",
                    },
                    "filters": {
                        "type": "object",
                        "description": "Filter opsional seperti {'age_min': 60, 'smoking_status': 'smokes', 'gender': 'Male'}.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_model_metrics",
            "description": "Mengambil metrik evaluasi (ROC-AUC, PR-AUC, F1, Recall, Precision, Accuracy, Brier) ketiga model dan model terbaik.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_feature_importance",
            "description": "Mengambil daftar fitur paling berpengaruh berdasarkan Random Forest, XGBoost, dan SHAP global.",
            "parameters": {
                "type": "object",
                "properties": {
                    "top_n": {"type": "integer", "description": "Jumlah fitur teratas (default 8)."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fill_form",
            "description": "Mengisi formulir Prediksi Risiko di dashboard dengan data pasien terstruktur setelah dikonfirmasi pengguna.",
            "parameters": {
                "type": "object",
                "properties": {
                    "patient_data": {
                        "type": "object",
                        "description": "Data pasien lengkap 10 field.",
                    }
                },
                "required": ["patient_data"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "navigate",
            "description": "Menampilkan tautan/aksi navigasi ke salah satu halaman dashboard StrokeSight.",
            "parameters": {
                "type": "object",
                "properties": {
                    "page": {
                        "type": "string",
                        "enum": ["overview", "eda", "model_performance", "prediction", "assistant", "about"],
                    }
                },
                "required": ["page"],
            },
        },
    },
]
