"""Titik masuk utama (entry point) website publik StrokeSight berbasis Streamlit."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

# Pastikan root proyek tersedia pada sys.path di lingkungan cloud maupun lokal
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.brand import (  # noqa: E402
    BRAND_NAME,
    META_DESCRIPTION,
    SIDEBAR_QUOTE,
    SIDEBAR_TAGLINE,
    TAB_TITLE,
)
from src.predict import load_models  # noqa: E402
from views import (  # noqa: E402
    about,
    assistant,
    eda,
    model_performance,
    overview,
    prediction,
)
from views.ui_components import (  # noqa: E402
    LOGO_PATH,
    load_global_css,
    render_chat_panel,
    render_university_logo_block,
)

# 1. Konfigurasi halaman (harus dipanggil pertama)
st.set_page_config(
    page_title=TAB_TITLE,
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🩺",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": f"**{BRAND_NAME}** — {META_DESCRIPTION}",
    },
)

if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = False
if "visual_fx" not in st.session_state:
    st.session_state["visual_fx"] = "Penuh"

# 2. Muat tema & desain UdaraKu-inspired (light/dark via session_state)
load_global_css()

# 3. Pastikan model siap (cached; bila /models kosong akan otomatis melatih sekali)
if not (ROOT_DIR / "models" / "metrics.json").exists():
    with st.spinner("Menyiapkan model Machine Learning untuk pertama kali... Mohon tunggu sebentar."):
        load_models()
else:
    load_models()


def _wrap_page(page_key: str, render_fn):
    """Membungkus fungsi render halaman dan mencatat halaman aktif untuk konteks chatbot."""
    def _runner():
        st.session_state["current_page_key"] = page_key
        render_fn()
    return _runner


# 5. Registrasi 6 halaman via st.navigation + st.Page (ikon garis Material seragam)
page_overview = st.Page(_wrap_page("overview", overview.render), title="Beranda", icon=":material/home:", url_path="beranda", default=True)
page_eda = st.Page(_wrap_page("eda", eda.render), title="Eksplorasi Data", icon=":material/bar_chart:", url_path="eksplorasi-data")
page_perf = st.Page(_wrap_page("model_performance", model_performance.render), title="Performa Model", icon=":material/trending_up:", url_path="performa-model")
page_pred = st.Page(_wrap_page("prediction", prediction.render), title="Prediksi Risiko", icon=":material/monitor_heart:", url_path="prediksi-risiko")
page_asst = st.Page(_wrap_page("assistant", assistant.render), title="Tanya Sight · Asisten AI", icon=":material/chat:", url_path="tanya-sight")
page_about = st.Page(_wrap_page("about", about.render), title="Tentang & Sumber Data", icon=":material/info:", url_path="tentang")

st.session_state["_pages"] = {
    "overview": page_overview,
    "eda": page_eda,
    "model_performance": page_perf,
    "prediction": page_pred,
    "assistant": page_asst,
    "about": page_about,
}

# 5. Sidebar kiri gelap: brand, navigasi, toggle Mode Gelap & kutipan
with st.sidebar:
    st.markdown(
        f"""
        <div class="ss-sidebar-brand">
            <div style="font-size:1.25rem; font-weight:800; font-family:'Plus Jakarta Sans',sans-serif; color:#FFFFFF;">
                {BRAND_NAME}
            </div>
            <div style="font-size:0.78rem; color:#94A3B8; margin-top:2px;">
                {SIDEBAR_TAGLINE}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

nav = st.navigation(
    {
        "Menu Utama": [page_overview, page_eda, page_perf, page_pred],
        "Asisten & Informasi": [page_asst, page_about],
    }
)

with st.sidebar:
    with st.container(key="sidebar_controls"):
        st.toggle(
            "Mode Gelap",
            key="dark_mode",
            help="Beralih antara tampilan terang (langit biru lembut) dan mode gelap (deep teal).",
        )
        st.select_slider(
            "Efek Visual",
            options=["Mati", "Ringan", "Penuh"],
            key="visual_fx",
            help="Penuh: semua animasi & partikel · Ringan: orb & gradient saja · Mati: statis.",
        )

    st.markdown(
        f'<div class="ss-sidebar-quote">“{SIDEBAR_QUOTE}”</div>',
        unsafe_allow_html=True,
    )
    render_university_logo_block(variant="sidebar")

nav.run()

# 7. Tombol chatbot melayang bulat di kanan bawah pada semua halaman (kecuali halaman Tanya Sight penuh)
if st.session_state.get("current_page_key") != "assistant":
    with st.container(key="chat_fab"):
        with st.popover("", icon=":material/chat:", help="Tanya Sight — Asisten AI"):
            render_chat_panel(mode="popover")
