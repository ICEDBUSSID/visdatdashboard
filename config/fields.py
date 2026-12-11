"""Konfigurasi terpusat untuk 10 field input pasien, kriteria medis, dan preset contoh.

Digunakan secara konsisten oleh form prediksi dan StrokeSight Assistant.
"""

from typing import Any, Dict, List, Tuple

# Definisi lengkap 10 fitur input sesuai dataset dan kebutuhan UI
FIELDS_CONFIG: Dict[str, Dict[str, Any]] = {
    "gender": {
        "group": "A. Data Demografis",
        "label": "Jenis Kelamin",
        "icon": "👤",
        "type": "select",
        "helper": "Jenis kelamin biologis pasien sesuai data rekam medis.",
        "help": (
            "Pilih jenis kelamin biologis pasien (Laki-laki / Perempuan). "
            "Kategori 'Other' tidak tersedia karena hanya terdapat 1 baris pada dataset asli "
            "dan telah dibersihkan saat prapemrosesan."
        ),
        "options": {
            "Male": "Laki-laki",
            "Female": "Perempuan",
        },
        "default": "Male",
        "criteria": "Pilihan valid: Laki-laki (Male) atau Perempuan (Female).",
    },
    "age": {
        "group": "A. Data Demografis",
        "label": "Usia (Tahun)",
        "icon": "🎂",
        "type": "number",
        "helper": "Rentang 1–100 tahun. Risiko stroke meningkat signifikan setelah usia 55 tahun.",
        "help": (
            "Usia pasien saat ini dalam satuan tahun (1–100). "
            "Usia merupakan salah satu prediktor terkuat risiko stroke karena perubahan "
            "elastisitas pembuluh darah seiring bertambahnya umur."
        ),
        "min": 1.0,
        "max": 100.0,
        "step": 1.0,
        "default": 45.0,
        "criteria": "Nilai valid: 1 hingga 100 tahun.",
    },
    "ever_married": {
        "group": "A. Data Demografis",
        "label": "Status Pernikahan",
        "icon": "💍",
        "type": "select",
        "helper": "Menunjukkan apakah pasien pernah atau sedang menikah.",
        "help": (
            "Status pernah menikah (Pernah/Sedang Menikah atau Belum Pernah Menikah). "
            "Pada dataset ini, variabel ini lebih banyak berkorelasi dengan usia pasien, "
            "bukan merupakan faktor risiko medis langsung."
        ),
        "options": {
            "Yes": "Pernah / Sedang Menikah",
            "No": "Belum Pernah Menikah",
        },
        "default": "Yes",
        "criteria": "Pilihan valid: Yes (Pernah/Sedang Menikah) atau No (Belum Pernah Menikah).",
    },
    "Residence_type": {
        "group": "A. Data Demografis",
        "label": "Tipe Tempat Tinggal",
        "icon": "🏘️",
        "type": "select",
        "helper": "Lingkungan tempat tinggal utama pasien saat ini.",
        "help": (
            "Lingkungan tempat tinggal utama pasien: Perkotaan (Urban) atau Pedesaan (Rural). "
            "Digunakan untuk melihat konteks demografis dan akses gaya hidup."
        ),
        "options": {
            "Urban": "Perkotaan (Urban)",
            "Rural": "Pedesaan (Rural)",
        },
        "default": "Urban",
        "criteria": "Pilihan valid: Urban (Perkotaan) atau Rural (Pedesaan).",
    },
    "work_type": {
        "group": "A. Data Demografis",
        "label": "Jenis Pekerjaan",
        "icon": "💼",
        "type": "select",
        "helper": "Kategori pekerjaan atau aktivitas utama pasien.",
        "help": (
            "Kategori aktivitas/pekerjaan utama pasien sesuai dataset: "
            "Swasta (Private), Wiraswasta (Self-employed), Pegawai Negeri/Pemerintah (Govt_job), "
            "Anak-anak/Pelajar kecil (children), atau Belum Pernah Bekerja (Never_worked)."
        ),
        "options": {
            "Private": "Swasta",
            "Self-employed": "Wiraswasta",
            "Govt_job": "Pegawai Negeri / Pemerintah",
            "children": "Anak-anak",
            "Never_worked": "Belum Pernah Bekerja",
        },
        "default": "Private",
        "criteria": "Salah satu dari: Private, Self-employed, Govt_job, children, Never_worked.",
    },
    "hypertension": {
        "group": "B. Rekam Medis",
        "label": "Riwayat Hipertensi",
        "icon": "🩺",
        "type": "binary",
        "helper": "Tekanan darah tinggi (≥ 140/90 mmHg atau sedang konsumsi obat antihipertensi).",
        "help": (
            "Apakah pasien pernah didiagnosis hipertensi (tekanan darah tinggi)? "
            "Kriteria klinis umum: tekanan darah sistolik ≥ 140 mmHg dan/atau diastolik ≥ 90 mmHg "
            "pada pengukuran berulang, atau sedang menjalani terapi obat antihipertensi."
        ),
        "options": {
            0: "Tidak (0)",
            1: "Ya (1)",
        },
        "default": 0,
        "criteria": "0 = Tidak ada riwayat hipertensi; 1 = Memiliki riwayat hipertensi (≥ 140/90 mmHg).",
    },
    "heart_disease": {
        "group": "B. Rekam Medis",
        "label": "Riwayat Penyakit Jantung",
        "icon": "❤️",
        "type": "binary",
        "helper": "Riwayat penyakit jantung koroner, gagal jantung, atau fibrilasi atrium.",
        "help": (
            "Apakah pasien memiliki riwayat penyakit jantung seperti penyakit jantung koroner, "
            "gagal jantung, atau gangguan irama jantung (mis. fibrilasi atrium)? "
            "Kondisi ini berkaitan erat dengan risiko stroke iskemik."
        ),
        "options": {
            0: "Tidak (0)",
            1: "Ya (1)",
        },
        "default": 0,
        "criteria": "0 = Tidak ada riwayat penyakit jantung; 1 = Memiliki riwayat penyakit jantung.",
    },
    "avg_glucose_level": {
        "group": "B. Rekam Medis",
        "label": "Rata-rata Kadar Glukosa Darah (mg/dL)",
        "icon": "🩸",
        "type": "number",
        "helper": "Rentang 50–300 mg/dL. Normal < 100, Pra-diabetes 100–125, Tinggi ≥ 126.",
        "help": (
            "Rata-rata kadar gula darah pasien dalam satuan mg/dL (rentang 50–300). "
            "Kriteria acuan kadar glukosa puasa: Normal < 100 mg/dL, "
            "Pra-diabetes 100–125 mg/dL, dan Diabetes / Tinggi ≥ 126 mg/dL."
        ),
        "min": 50.0,
        "max": 300.0,
        "step": 0.5,
        "default": 95.0,
        "criteria": "< 100 Normal | 100–125 Pra-diabetes | ≥ 126 Diabetes / Tinggi (rentang input 50–300 mg/dL).",
    },
    "bmi": {
        "group": "B. Rekam Medis",
        "label": "Indeks Massa Tubuh / BMI (kg/m²)",
        "icon": "⚖️",
        "type": "number",
        "helper": "Rentang 10–70 kg/m². Normal 18.5–24.9. Bisa dihitung dari tinggi & berat.",
        "help": (
            "Indeks Massa Tubuh (Body Mass Index) = Berat Badan (kg) / (Tinggi Badan (m))². "
            "Kategori WHO umum: Kurus < 18.5, Normal 18.5–24.9, "
            "Kelebihan berat badan 25–29.9, dan Obesitas ≥ 30."
        ),
        "min": 10.0,
        "max": 70.0,
        "step": 0.1,
        "default": 24.0,
        "criteria": "< 18.5 Kurus | 18.5–24.9 Normal | 25–29.9 Kelebihan berat badan | ≥ 30 Obesitas (rentang 10–70).",
    },
    "smoking_status": {
        "group": "C. Gaya Hidup",
        "label": "Status Merokok",
        "icon": "🚬",
        "type": "select",
        "helper": "Pilih 'Tidak Diketahui' bila riwayat merokok pasien tidak tercatat.",
        "help": (
            "Kebiasaan merokok pasien: Tidak Pernah Merokok (never smoked), "
            "Mantan Perokok (formerly smoked), Perokok Aktif (smokes), atau Tidak Diketahui (Unknown). "
            "Kategori 'Unknown' merupakan kategori asli pada dataset dan tetap dihitung oleh model."
        ),
        "options": {
            "never smoked": "Tidak Pernah Merokok",
            "formerly smoked": "Mantan Perokok",
            "smokes": "Perokok Aktif",
            "Unknown": "Tidak Diketahui",
        },
        "default": "never smoked",
        "criteria": "Salah satu dari: never smoked, formerly smoked, smokes, Unknown.",
    },
}

# Tiga preset data contoh untuk pengujian cepat oleh pengguna
PATIENT_PRESETS: Dict[str, Dict[str, Any]] = {
    "Dewasa Muda Sehat": {
        "description": "Usia 26 tahun, tanpa hipertensi/penyakit jantung, glukosa normal, BMI ideal, tidak merokok.",
        "data": {
            "gender": "Female",
            "age": 26.0,
            "hypertension": 0,
            "heart_disease": 0,
            "ever_married": "No",
            "work_type": "Private",
            "Residence_type": "Urban",
            "avg_glucose_level": 86.0,
            "bmi": 21.8,
            "smoking_status": "never smoked",
        },
    },
    "Paruh Baya Risiko Sedang": {
        "description": "Usia 54 tahun, pra-diabetes, kelebihan berat badan, mantan perokok.",
        "data": {
            "gender": "Male",
            "age": 54.0,
            "hypertension": 0,
            "heart_disease": 0,
            "ever_married": "Yes",
            "work_type": "Self-employed",
            "Residence_type": "Urban",
            "avg_glucose_level": 118.0,
            "bmi": 28.4,
            "smoking_status": "formerly smoked",
        },
    },
    "Lansia Risiko Tinggi": {
        "description": "Usia 74 tahun, hipertensi, penyakit jantung, glukosa tinggi (225 mg/dL), obesitas, perokok aktif.",
        "data": {
            "gender": "Male",
            "age": 74.0,
            "hypertension": 1,
            "heart_disease": 1,
            "ever_married": "Yes",
            "work_type": "Private",
            "Residence_type": "Urban",
            "avg_glucose_level": 225.0,
            "bmi": 32.5,
            "smoking_status": "smokes",
        },
    },
}

DEFAULT_PATIENT_DATA: Dict[str, Any] = {
    key: cfg["default"] for key, cfg in FIELDS_CONFIG.items()
}


def get_glucose_status(glucose: float) -> Tuple[str, str, str]:
    """Mengembalikan (label, level_css, ikon) untuk kadar glukosa darah."""
    if glucose < 100:
        return ("Normal (< 100 mg/dL)", "low", "🟢")
    if glucose < 126:
        return ("Pra-diabetes (100–125 mg/dL)", "medium", "🟡")
    return ("Diabetes / Tinggi (≥ 126 mg/dL)", "high", "🔴")


def get_bmi_status(bmi: float) -> Tuple[str, str, str]:
    """Mengembalikan (label, level_css, ikon) untuk kategori BMI."""
    if bmi < 18.5:
        return ("Kurus (< 18.5)", "medium", "🔵")
    if bmi < 25.0:
        return ("Normal (18.5–24.9)", "low", "🟢")
    if bmi < 30.0:
        return ("Kelebihan berat badan (25–29.9)", "medium", "🟡")
    return ("Obesitas (≥ 30)", "high", "🔴")


def get_fields_markdown_summary() -> str:
    """Ringkasan markdown seluruh field dan kriterianya untuk panel panduan atau chatbot."""
    lines: List[str] = []
    current_group = ""
    for key, cfg in FIELDS_CONFIG.items():
        if cfg["group"] != current_group:
            current_group = cfg["group"]
            lines.append(f"### {current_group}")
        lines.append(
            f"- **{cfg['icon']} {cfg['label']}** (`{key}`): {cfg['help']}  \n"
            f"  *Kriteria:* {cfg['criteria']}"
        )
    return "\n".join(lines)
