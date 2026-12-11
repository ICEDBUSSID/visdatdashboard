"""Halaman Tentang & Sumber Data — Metodologi, institusi, logo Universitas Teknokrat Indonesia."""

from __future__ import annotations

import streamlit as st

from config.brand import (
    BRAND_NAME,
    DEPLOYMENT_MODE_LABEL,
    GITHUB_REPO_URL,
    INSTITUTION_NAME,
    INSTITUTION_URL,
    PUBLIC_APP_URL,
    RESEARCH_TITLE,
    RESEARCHER_NAME,
    SUPERVISOR_NAME,
)
from config.risk import RISK_LEVELS, format_id_int, format_id_pct
from src.evaluate import get_model_metrics
from views.icons import card_heading
from views.ui_components import (
    render_footer,
    render_page_header,
    render_risk_badge_html,
    render_topbar,
    render_university_logo_block,
)


def render() -> None:
    render_topbar()
    render_page_header(
        "Tentang &",
        "Sumber Data",
        "Metodologi ilmiah, institusi penelitian, ambang risiko terkalibrasi, dan informasi website publik.",
        icon="info",
        accent="#0284C7",
    )

    metrics = get_model_metrics()
    split_info = metrics.get("split_info", {})

    # Kartu Identitas Penelitian & Logo Universitas Teknokrat Indonesia
    with st.container(border=True, key="card_about_uni"):
        c_logo, c_info = st.columns([0.85, 2.3], vertical_alignment="center")
        with c_logo:
            render_university_logo_block(variant="about")
        with c_info:
            st.markdown(card_heading(INSTITUTION_NAME, "building", accent="#0F9D8A"), unsafe_allow_html=True)
            st.markdown(f"**Judul Penelitian:** \"{RESEARCH_TITLE}\"")
            st.markdown(
                f"- **Peneliti:** {RESEARCHER_NAME}\n"
                f"- **Pembimbing:** {SUPERVISOR_NAME}\n"
                f"- **Situs Institusi:** [{INSTITUTION_URL}]({INSTITUTION_URL})"
            )
            st.caption(
                f"Status Deployment: **{DEPLOYMENT_MODE_LABEL}** · "
                f"Tautan Publik: [{PUBLIC_APP_URL}]({PUBLIC_APP_URL}) · "
                f"GitHub: [{GITHUB_REPO_URL}]({GITHUB_REPO_URL})"
            )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown(card_heading("Metodologi End-to-End", "cpu", accent="#6366F1"), unsafe_allow_html=True)
            st.markdown(
                f"""
                1. **Pembersihan Data:** Kolom `id` dibuang dan 1 baris `gender == 'Other'` dihapus sehingga tersisa **5.109 pasien** (249 positif stroke / ~4,87%).
                2. **Anti-Data Leakage:** Pembagian data **80/20 stratified** (`{format_id_int(split_info.get('train_rows', 4087))}` latih, `{format_id_int(split_info.get('test_rows', 1022))}` uji) dilakukan sebelum imputasi median BMI, *StandardScaler*, *OneHotEncoder*, maupun resampling.
                3. **Penanganan Imbalance:** Membandingkan **SMOTE** di dalam `imblearn.pipeline.Pipeline` melawan pembobotan kelas (`class_weight` / `scale_pos_weight`) pada 5-Fold Stratified CV.
                4. **Pemodelan & Kalibrasi:** Pelatihan **KNN, Random Forest, dan XGBoost**, dilanjutkan kalibrasi probabilitas (`CalibratedClassifierCV`) dan interpretabilitas lokal/global menggunakan **SHAP**.
                """
            )

    with c2:
        with st.container(border=True):
            st.markdown(card_heading("Keterbatasan & Etika Penggunaan", "shield-alert", accent="#F59E0B"), unsafe_allow_html=True)
            st.markdown(
                """
                - **Bukan Alat Diagnosis:** Model hanya menghasilkan estimasi probabilitas statistik dari dataset historis dan tidak menggantikan pemeriksaan dokter.
                - **Ketimpangan Kelas Ekstrem:** Rasio kasus positif hanya ~4,9%, sehingga tetap terdapat potensi *false positive* maupun *false negative*.
                - **Cakupan Fitur Terbatas:** Dataset tidak mencakup variabel klinis penting lain seperti nilai pasti tekanan darah sistolik/diastolik, kolesterol LDL/HDL, riwayat keluarga, atau aktivitas fisik.
                - **Privasi Sesi:** Input formulir dan riwayat chat hanya disimpan sementara di `st.session_state` per pengunjung dan tidak dicatat permanen di server.
                """
            )

    with st.container(border=True):
        st.markdown(card_heading("Dasar Ambang Kategori Risiko Terkalibrasi", "target", accent="#0F9D8A"), unsafe_allow_html=True)
        st.write(
            f"Karena prevalensi stroke pada dataset bersih hanya **{format_id_pct(4.87, 2)}** (249 dari 5.109 pasien) dan model telah "
            "dikalibrasi (`CalibratedClassifierCV`), probabilitas prediksi merepresentasikan peluang risiko aktual—bukan skor mentah 0–100% yang terpusat di 50%. "
            "Oleh sebab itu, ambang kategori ditetapkan relatif terhadap *base rate* populasi:"
        )
        t_cols = st.columns(4)
        for idx, lvl_meta in enumerate(RISK_LEVELS):
            with t_cols[idx]:
                st.markdown(
                    f"{render_risk_badge_html(lvl_meta['label'])}<br>"
                    f"<div style='margin-top:6px; font-weight:700;'>{lvl_meta['range_label']}</div>"
                    f"<div style='font-size:0.80rem; opacity:0.85; margin-top:2px;'>{lvl_meta['summary']}</div>",
                    unsafe_allow_html=True,
                )

    with st.container(border=True):
        st.markdown(card_heading("Sumber Dataset & Teknologi", "book", accent="#0284C7"), unsafe_allow_html=True)
        st.write(
            f"Dataset berasal dari *Stroke Prediction Dataset* (`healthcare-dataset-stroke-data.csv`, 5.110 baris awal x 12 kolom). "
            f"Aplikasi **{BRAND_NAME}** dibangun dalam satu stack **Python + Streamlit + Plotly + scikit-learn + XGBoost + imbalanced-learn + SHAP** "
            "dan di-deploy sebagai website publik di **Streamlit Community Cloud**."
        )

    render_footer()
