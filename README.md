# StrokeSight — Prediksi Risiko Stroke Berbasis Machine Learning

> **Proyek:** Prediksi Risiko Stroke Berdasarkan Rekam Medis dan Gaya Hidup Menggunakan K-Nearest Neighbors, Random Forest, dan XGBoost  
> **Website Online:** `https://strokesight.streamlit.app` *(perbarui setelah deploy)*

**StrokeSight** adalah aplikasi web interaktif berbasis **Streamlit** untuk eksplorasi data klinis, perbandingan performa tiga algoritma *machine learning* (KNN, Random Forest, XGBoost), estimasi persentase risiko stroke (0–100%) terkalibrasi, serta asisten AI **StrokeSight Assistant**.

---

## Fitur Utama

1. **Overview:** Ringkasan KPI dataset (5.109 pasien bersih, 249 kasus stroke / 4,87%) dan navigasi cepat.
2. **Eksplorasi Data (EDA):** Filter interaktif (usia, jenis kelamin, hipertensi, status merokok), donut target, histogram fitur numerik, tingkat stroke per kategori, dan heatmap korelasi.
3. **Performa Model:** Perbandingan metrik KNN vs Random Forest vs XGBoost, perbandingan strategi *imbalanced data* (SMOTE vs pembobotan kelas), ROC Curve, Precision-Recall Curve, Confusion Matrix, Calibration Curve, Feature Importance, dan SHAP Summary Plot.
4. **Prediksi Risiko:** Formulir 10 field dengan deskripsi, *tooltip* kriteria medis (`help=`), 3 preset contoh data, kalkulator BMI otomatis, badge status glukosa & BMI, gauge probabilitas terkalibrasi, perbandingan 3 model, dan faktor pengaruh lokal (SHAP).
5. **StrokeSight Assistant:** Tersedia di **semua halaman** lewat tombol melayang kanan bawah dan halaman penuh **Asisten** — mampu menjelaskan hasil prediksi, simulasi *what-if*, mengisi form dari percakapan, melakukan *query* statistik dataset asli, memandu dashboard, mendeteksi gejala darurat stroke (FAST / 112 / 119), serta bekerja dalam **Mode FAQ Terbatas** bila API key belum dikonfigurasi.

---

## Ringkasan Metodologi & Anti-Data Leakage

- **Dataset:** `data/healthcare-dataset-stroke-data.csv` (5.110 baris awal → 5.109 baris bersih setelah membuang `id` dan 1 baris `gender == "Other"`).
- **Split 80/20 Stratified (`random_state=42`):** Dilakukan **sebelum** imputasi median `bmi` (201 missing value), *StandardScaler* (wajib untuk KNN), *OneHotEncoder*, dan penanganan ketidakseimbangan kelas.
- **Mengapa Accuracy Bukan Metrik Utama?**  
  Karena dataset sangat tidak seimbang (~95,1% tidak stroke vs ~4,9% stroke), model naif yang menebak seluruh pasien "tidak stroke" tetap mendapat *Accuracy* ~95,1% dengan *Recall* 0%. Oleh karena itu evaluasi utama menggunakan **ROC-AUC, PR-AUC, Recall, dan F1 kelas positif**.

### Hasil Evaluasi Test Set (Terkalibrasi)

| Model | Strategi Imbalance Terbaik | Kalibrasi | ROC-AUC | PR-AUC | F1 (Positif) | Recall | Precision | Accuracy | Brier Score |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** ⭐ | Scale Pos Weight | Sigmoid | **0.8424** | **0.2633** | **0.3277** | 0.58 | **0.2283** | 0.8836 | **0.0416** |
| **Random Forest** | Class Weight Balanced | Sigmoid | 0.8226 | 0.2264 | 0.3077 | **0.72** | 0.1957 | 0.8415 | 0.0423 |
| **KNN** | SMOTE + KNN | Isotonic | 0.7723 | 0.1422 | 0.2048 | 0.60 | 0.1235 | 0.7720 | 0.0446 |

---

## Menjalankan & Melatih Secara Lokal (Hanya untuk Pengujian)

```bash
# 1. Buat virtual environment & instal dependensi
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

# 2. (Opsional) Latih ulang seluruh model dan simpan artefak ke /models
python src/train.py

# 3. (Opsional) Salin contoh secrets bila ingin mengaktifkan mode LLM penuh
cp .streamlit/secrets.toml.example .streamlit/secrets.toml

# 4. Jalankan dashboard Streamlit secara lokal untuk pengujian
streamlit run app.py
```

---

## Deployment ke Website Publik

Ikuti panduan lengkap di [DEPLOY.md](DEPLOY.md) untuk men-deploy aplikasi ke **Streamlit Community Cloud** (dengan Python 3.11 dan `app.py` sebagai titik masuk).

---

## Keterbatasan & Disclaimer

- Aplikasi ini dibuat untuk tujuan **edukasi dan penelitian**, **bukan alat diagnosis medis**.
- Model tidak menggantikan pemeriksaan dokter dan tidak mempertimbangkan parameter klinis tambahan di luar 10 fitur dataset (misalnya tekanan darah numerik pasti, profil lipid, atau riwayat keluarga).
- Jika mengalami gejala stroke mendadak (wajah mencong, lemah sebelah, bicara pelo), segera hubungi layanan darurat **112 / 119** atau menuju IGD terdekat.
