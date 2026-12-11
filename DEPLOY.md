# Panduan Deployment Website Publik — StrokeSight

Panduan langkah demi langkah untuk men-deploy aplikasi **StrokeSight** ke **Streamlit Community Cloud** sehingga dapat diakses publik melalui browser (desktop & HP) tanpa instalasi dan tanpa `localhost`.

---

## Prasyarat Sebelum Deploy

Pastikan seluruh artefak berikut sudah ada di repository (sudah disiapkan oleh skrip `python src/train.py`):
- `app.py` di **root repository**
- `requirements.txt` dengan versi library dipin
- `.streamlit/config.toml` dan `.streamlit/secrets.toml.example`
- `data/healthcare-dataset-stroke-data.csv`
- `models/` berisi `knn_model.joblib`, `rf_model.joblib`, `xgb_model.joblib`, `shap_bundle.joblib`, `metrics.json`, `chart_data.json` (masing-masing < 100 MB)
- Pastikan `.streamlit/secrets.toml` (jika ada secara lokal) **tidak ikut ter-commit** (sudah diabaikan di `.gitignore`).

---

## Langkah 1 — Inisialisasi Git & Push ke GitHub

1. Buat repository baru di GitHub (misalnya bernama `strokesight`, bersifat **Public** agar mudah di-deploy di tier gratis Streamlit Community Cloud).
2. Jalankan perintah berikut di terminal dari folder proyek:

```bash
git init
git add .
git status   # Pastikan .streamlit/secrets.toml dan .venv TIDAK masuk daftar commit
git commit -m "Initial commit: StrokeSight ML web dashboard"
git branch -M main
git remote add origin https://github.com/USERNAME_ANDA/strokesight.git
git push -u origin main
```

---

## Langkah 2 — Deploy di Streamlit Community Cloud

1. Buka [https://share.streamlit.io](https://share.streamlit.io) dan login menggunakan akun **GitHub** Anda.
2. Klik tombol **"Create app"** (atau **"New app"**) → pilih **"Yup, I have an app"** / **"Deploy a public app from GitHub"**.
3. Isi konfigurasi deployment:
   - **Repository:** `USERNAME_ANDA/strokesight`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL (opsional):** misalnya `strokesight` → menjadi `https://strokesight.streamlit.app`
4. Klik **"Advanced settings..."**:
   - **Python version:** pilih **`3.11`**
   - **Secrets:** tempel konfigurasi TOML berikut (sesuai `.streamlit/secrets.toml.example`):

```toml
LLM_PROVIDER = "gemini"
LLM_API_KEY = "MASUKKAN_API_KEY_GEMINI_ANDA"
LLM_MODEL = "gemini-2.5-flash"
```

   *(Jika Anda memakai OpenAI atau provider OpenAI-compatible, ganti `LLM_PROVIDER = "openai"`, `LLM_MODEL = "gpt-4o-mini"`, dan opsional `LLM_BASE_URL`.)*
   *(Catatan: Aplikasi tetap berjalan normal tanpa Secrets — chatbot otomatis masuk ke **Mode FAQ Terbatas**.)*

5. Klik **"Deploy!"** dan tunggu proses instalasi library & build container selesai (±2–5 menit).

---

## Langkah 3 — Verifikasi Website Publik

Setelah status berubah menjadi **Running**, buka tautan publik Anda (mis. `https://strokesight.streamlit.app`) di browser desktop maupun HP, lalu cek:
1. Semua 6 halaman terbuka lancar (**Overview**, **Eksplorasi Data**, **Performa Model**, **Prediksi Risiko**, **Asisten**, **Tentang**).
2. Form Prediksi Risiko dapat diisi (atau lewat tombol preset) dan tombol **Hitung Risiko** menghasilkan gauge persentase & faktor SHAP.
3. Tombol chatbot melayang di kanan bawah dan halaman **Asisten** berfungsi dengan baik.
4. Uji tampilan pada **mode terang (Light)** dan **mode gelap (Dark)** melalui menu **Settings → Theme**.

---

## Catatan Pemeliharaan & Update

- **Pembaruan otomatis:** Setiap kali Anda melakukan `git push` ke branch `main`, Streamlit Community Cloud akan memperbarui website secara otomatis.
- **Cold start (tidur):** Pada tier gratis, jika website tidak dibuka selama beberapa hari, aplikasi akan masuk mode tidur dan memerlukan beberapa detik untuk "bangun" saat pengunjung pertama membukanya kembali.
- **Perbarui link di `config/brand.py` & `README.md`:** Setelah mendapatkan URL resmi dan URL GitHub Anda, perbarui nilai `GITHUB_REPO_URL` dan `PUBLIC_APP_URL` di `config/brand.py`.

---

## Troubleshooting Umum

| Masalah | Penyebab Umum | Solusi |
|---|---|---|
| **Build gagal saat `pip install`** | Versi library tidak cocok dengan Python versi tertentu | Pastikan memilih **Python 3.11** di Advanced settings saat membuat app. |
| **`ModuleNotFoundError: No module named 'src'`** | Menjalankan dari path yang salah | Pastikan **Main file path** diisi `app.py` di root repository. |
| **Memori habis (MemoryError / App crash)** | Memuat ulang data besar tanpa cache atau model terlalu berat | Model sudah dikompres (`< 2 MB` per file) dan di-cache via `@st.cache_resource`. Hindari mengupload dataset tambahan berukuran raksasa. |
| **Push GitHub ditolak (`> 100 MB`)** | File model atau `.venv` ikut ter-commit | Pastikan `.venv` di `.gitignore` dan seluruh file di `models/` berukuran `< 100 MB`. |
| **Chatbot masuk Mode FAQ padahal sudah isi API key** | Kesalahan format TOML pada menu Secrets atau key belum disimpan | Periksa kembali menu **App Settings → Secrets**, pastikan kunci diapit tanda kutip ganda (`"..."`) tanpa karakter tersembunyi, lalu **Reboot app**. |

---

## Alternatif Cadangan: Hugging Face Spaces (SDK Streamlit)

Jika suatu saat Streamlit Community Cloud mengalami kendala kuota atau jaringan:
1. Buat Space baru di [https://huggingface.co/new-space](https://huggingface.co/new-space).
2. Pilih **Space SDK: Streamlit** dan **Python 3.11**.
3. Hubungkan atau push repository yang sama ke Hugging Face Space.
4. Tambahkan `LLM_PROVIDER`, `LLM_API_KEY`, dan `LLM_MODEL` pada menu **Settings → Variables and secrets** di Hugging Face Space.
