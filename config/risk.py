"""Sumber kebenaran tunggal untuk ambang risiko stroke terkalibrasi & format angka Indonesia."""

from __future__ import annotations

from typing import Any, Dict, List

# Prevalensi stroke aktual pada dataset bersih (249 dari 5.109 pasien)
TOTAL_DATASET_PATIENTS = 5109
TOTAL_STROKE_CASES = 249
POPULATION_BASE_RATE_PCT = 4.87

# Ambang probabilitas risiko terkalibrasi (%)
RISK_THRESHOLD_MEDIUM = 5.0       # >= 5%   : Sedang (di atas rata-rata populasi ~4,9%)
RISK_THRESHOLD_HIGH = 15.0        # >= 15%  : Tinggi (3x lipat rata-rata populasi)
RISK_THRESHOLD_VERY_HIGH = 30.0   # >= 30%  : Sangat Tinggi (6x+ rata-rata populasi)

RISK_LEVELS: List[Dict[str, Any]] = [
    {
        "key": "low",
        "label": "Rendah",
        "range_label": "< 5%",
        "min_pct": 0.0,
        "max_pct": RISK_THRESHOLD_MEDIUM,
        "color": "#22C55E",
        "badge_class": "ss-badge-low",
        "summary": "Di bawah rata-rata populasi dataset (~4,9%). Pertahankan pola hidup sehat dan pemeriksaan rutin.",
    },
    {
        "key": "medium",
        "label": "Sedang",
        "range_label": "5–14,9%",
        "min_pct": RISK_THRESHOLD_MEDIUM,
        "max_pct": RISK_THRESHOLD_HIGH,
        "color": "#F5B301",
        "badge_class": "ss-badge-medium",
        "summary": "Di atas rata-rata populasi (~4,9%). Kontrol tekanan darah, gula darah, dan gaya hidup dapat menekan risiko.",
    },
    {
        "key": "high",
        "label": "Tinggi",
        "range_label": "15–29,9%",
        "min_pct": RISK_THRESHOLD_HIGH,
        "max_pct": RISK_THRESHOLD_VERY_HIGH,
        "color": "#F97316",
        "badge_class": "ss-badge-high",
        "summary": "Risiko meningkat signifikan (~3–6x rata-rata dataset). Disarankan evaluasi kesehatan berkala bersama tenaga medis.",
    },
    {
        "key": "very_high",
        "label": "Sangat Tinggi",
        "range_label": "≥ 30%",
        "min_pct": RISK_THRESHOLD_VERY_HIGH,
        "max_pct": 100.0,
        "color": "#EF4444",
        "badge_class": "ss-badge-vhigh",
        "summary": "Risiko jauh di atas rata-rata populasi (≥ 6x base rate). Segera konsultasikan faktor risiko dengan dokter.",
    },
]


def classify_risk_level(risk_percent: float) -> str:
    """Mengategorikan persentase risiko terkalibrasi ke 4 level: Rendah, Sedang, Tinggi, Sangat Tinggi."""
    val = float(risk_percent)
    if val < RISK_THRESHOLD_MEDIUM:
        return "Rendah"
    if val < RISK_THRESHOLD_HIGH:
        return "Sedang"
    if val < RISK_THRESHOLD_VERY_HIGH:
        return "Tinggi"
    return "Sangat Tinggi"


def get_risk_meta(risk_level_or_pct: str | float) -> Dict[str, Any]:
    """Mengambil metadata warna, kelas badge, rentang, dan ringkasan untuk level/persentase risiko."""
    label = (
        classify_risk_level(risk_level_or_pct)
        if isinstance(risk_level_or_pct, (int, float))
        else str(risk_level_or_pct)
    )
    norm = label.strip().lower()
    for item in RISK_LEVELS:
        if item["label"].lower() == norm:
            return item
    if "sangat" in norm:
        return RISK_LEVELS[3]
    if "tinggi" in norm:
        return RISK_LEVELS[2]
    if "sedang" in norm:
        return RISK_LEVELS[1]
    return RISK_LEVELS[0]


def get_threshold_legend_text() -> str:
    """Mengembalikan teks legenda ambang risiko terkalibrasi gaya Indonesia."""
    return (
        "Acuan ambang terkalibrasi (base rate dataset 4,87%): "
        "Rendah < 5% · Sedang 5–14,9% · Tinggi 15–29,9% · Sangat Tinggi ≥ 30%."
    )


def format_id_int(value: int | float) -> str:
    """Memformat bilangan bulat dengan pemisah ribuan titik (mis. 5.109)."""
    return f"{int(round(float(value))):,}".replace(",", ".")


def format_id_num(value: float, decimals: int = 1) -> str:
    """Memformat angka desimal gaya Indonesia: titik untuk ribuan, koma untuk desimal."""
    formatted = f"{float(value):,.{decimals}f}"
    return formatted.replace(",", "X").replace(".", ",").replace("X", ".")


def format_id_pct(value: float, decimals: int = 1) -> str:
    """Memformat persentase gaya Indonesia (mis. 22,5%)."""
    return f"{format_id_num(value, decimals=decimals)}%"
