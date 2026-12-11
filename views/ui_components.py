"""Komponen UI bersama untuk dashboard StrokeSight dan StrokeSight Assistant."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from chatbot.agent import MAX_SESSION_MESSAGES, chat, is_llm_configured
from config.brand import (
    BRAND_NAME,
    DEPLOYMENT_MODE_LABEL,
    FOOTER_DISCLAIMER,
    FOOTER_PRIMARY,
    GITHUB_REPO_URL,
    INSTITUTION_LOGO_LIGHT_PATH,
    INSTITUTION_LOGO_PATH,
    INSTITUTION_NAME,
    INSTITUTION_URL,
)
from config.fields import FIELDS_CONFIG
from config.risk import (
    format_id_int,
    format_id_num,
    format_id_pct,
    get_risk_meta,
)
from src.eda_utils import get_summary
from src.evaluate import get_model_metrics
from views.icons import svg_icon

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
LOGO_PATH = ASSETS_DIR / "logo.svg"
HERO_SKY_PATH = ASSETS_DIR / "hero_sky.svg"

# Palet konsisten untuk seluruh visualisasi Plotly
COLOR_NON_STROKE = "#14B8A6"  # Teal utama
COLOR_STROKE = "#F43F5E"      # Rose/merah lembut
COLOR_INDIGO = "#6366F1"      # Indigo aksen
COLOR_AMBER = "#F5B301"       # Kuning lembut
COLOR_SKY = "#38BDF8"         # Biru langit bercahaya (kartu gelap)


def is_dark_mode() -> bool:
    """Mengembalikan True bila pengguna mengaktifkan Mode Gelap di sidebar."""
    return bool(st.session_state.get("dark_mode", False))


def get_visual_fx() -> str:
    """Mengembalikan level efek visual: 'full', 'lite', atau 'off'."""
    val = str(st.session_state.get("visual_fx", "Penuh")).strip().lower()
    if val in {"ringan", "lite"}:
        return "lite"
    if val in {"mati", "off"}:
        return "off"
    return "full"


@st.cache_data(show_spinner=False)
def _read_css_cached(css_path_str: str) -> str:
    p = Path(css_path_str)
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _render_background_layers(fx_mode: str) -> None:
    """Merender lapisan background beranimasi (orb, grid, ECG, jaringan neuron CSS/SVG)."""
    if fx_mode == "off":
        return

    ecg_svg = (
        '<svg class="ss-bg-ecg {pos}" viewBox="0 0 1200 54" preserveAspectRatio="none" fill="none">'
        '<path d="M0 28 H220 L240 10 L256 44 L272 16 L284 28 H560 L578 12 L594 42 L610 18 L622 28 '
        'H900 L918 9 L934 45 L950 15 L962 28 H1200" '
        'stroke="{stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
    )
    ecg_color = "rgba(0, 229, 195, 0.52)" if is_dark_mode() else "rgba(6, 182, 212, 0.45)"

    neurons_svg = """
    <svg class="ss-bg-neurons" viewBox="0 0 1440 800" preserveAspectRatio="xMidYMid slice" fill="none">
      <g stroke="rgba(20,184,166,0.22)" stroke-width="1">
        <line x1="120" y1="140" x2="310" y2="220"/>
        <line x1="310" y1="220" x2="520" y2="120"/>
        <line x1="520" y1="120" x2="760" y2="260"/>
        <line x1="760" y1="260" x2="1040" y2="160"/>
        <line x1="1040" y1="160" x2="1290" y2="250"/>
        <line x1="180" y1="540" x2="410" y2="620"/>
        <line x1="410" y1="620" x2="680" y2="510"/>
        <line x1="680" y1="510" x2="960" y2="640"/>
        <line x1="960" y1="640" x2="1240" y2="520"/>
        <line x1="310" y1="220" x2="410" y2="620" stroke-dasharray="4 6"/>
        <line x1="760" y1="260" x2="680" y2="510" stroke-dasharray="4 6"/>
      </g>
      <g fill="#14B8A6">
        <circle class="ss-neuron-dot" cx="120" cy="140" r="3.5"/>
        <circle class="ss-neuron-dot-2" cx="310" cy="220" r="4.5" fill="#06B6D4"/>
        <circle class="ss-neuron-dot" cx="520" cy="120" r="3.5" fill="#6366F1"/>
        <circle class="ss-neuron-dot-2" cx="760" cy="260" r="4" fill="#00E5C3"/>
        <circle class="ss-neuron-dot" cx="1040" cy="160" r="4.5" fill="#38BDF8"/>
        <circle class="ss-neuron-dot-2" cx="1290" cy="250" r="3.5" fill="#8B5CF6"/>
        <circle class="ss-neuron-dot" cx="180" cy="540" r="3.5" fill="#06B6D4"/>
        <circle class="ss-neuron-dot-2" cx="410" cy="620" r="4" fill="#14B8A6"/>
        <circle class="ss-neuron-dot" cx="680" cy="510" r="4.5" fill="#6366F1"/>
        <circle class="ss-neuron-dot-2" cx="960" cy="640" r="3.5" fill="#EC4899"/>
        <circle class="ss-neuron-dot" cx="1240" cy="520" r="4" fill="#00E5C3"/>
      </g>
    </svg>
    """

    st.markdown(
        f"""
        <div class="ss-bg-stage" aria-hidden="true">
            <div class="ss-bg-grid"></div>
            <div class="ss-orb ss-orb-1"></div>
            <div class="ss-orb ss-orb-2"></div>
            <div class="ss-orb ss-orb-3"></div>
            <div class="ss-orb ss-orb-4"></div>
            <div class="ss-orb ss-orb-5"></div>
            {ecg_svg.format(pos="ss-bg-ecg-top", stroke=ecg_color)}
            {ecg_svg.format(pos="ss-bg-ecg-bottom", stroke=ecg_color)}
            {neurons_svg}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _inject_optional_particle_canvas(fx_mode: str, dark_mode: bool) -> None:
    """Menyisipkan canvas jaringan partikel ringan (<=48 titik) dengan fallback senyap."""
    try:
        active = "true" if fx_mode == "full" else "false"
        dark_js = "true" if dark_mode else "false"
        components.html(
            f"""
            <script>
            (function() {{
              try {{
                var doc = window.parent.document;
                var existing = doc.getElementById('ss-particle-canvas');
                var shouldRun = {active};
                var isDark = {dark_js};
                if (!shouldRun || (window.parent.matchMedia && window.parent.matchMedia('(prefers-reduced-motion: reduce)').matches)) {{
                  if (existing && existing.parentNode) existing.parentNode.removeChild(existing);
                  return;
                }}
                if (existing) {{
                  existing.dataset.dark = isDark ? '1' : '0';
                  return;
                }}
                var canvas = doc.createElement('canvas');
                canvas.id = 'ss-particle-canvas';
                canvas.dataset.dark = isDark ? '1' : '0';
                canvas.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;pointer-events:none;z-index:0;opacity:0.55;';
                doc.body.appendChild(canvas);
                var ctx = canvas.getContext('2d');
                if (!ctx) return;
                var w = 0, h = 0;
                function resize() {{
                  w = canvas.width = window.parent.innerWidth;
                  h = canvas.height = window.parent.innerHeight;
                }}
                resize();
                window.parent.addEventListener('resize', resize);
                var count = 42;
                var pts = [];
                for (var i = 0; i < count; i++) {{
                  pts.push({{
                    x: Math.random() * w,
                    y: Math.random() * h,
                    vx: (Math.random() - 0.5) * 0.38,
                    vy: (Math.random() - 0.5) * 0.38,
                    r: 1.4 + Math.random() * 1.6
                  }});
                }}
                var paused = false;
                doc.addEventListener('visibilitychange', function() {{ paused = doc.hidden; }});
                function tick() {{
                  if (!doc.getElementById('ss-particle-canvas')) return;
                  if (!paused) {{
                    ctx.clearRect(0, 0, w, h);
                    var darkNow = canvas.dataset.dark === '1';
                    var dotColor = darkNow ? 'rgba(0, 229, 195, 0.55)' : 'rgba(6, 182, 212, 0.42)';
                    var lineRgb = darkNow ? '56, 189, 248' : '15, 157, 138';
                    for (var i = 0; i < pts.length; i++) {{
                      var p = pts[i];
                      p.x += p.vx; p.y += p.vy;
                      if (p.x < 0 || p.x > w) p.vx *= -1;
                      if (p.y < 0 || p.y > h) p.vy *= -1;
                      ctx.beginPath();
                      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
                      ctx.fillStyle = dotColor;
                      ctx.fill();
                      for (var j = i + 1; j < pts.length; j++) {{
                        var q = pts[j];
                        var dx = p.x - q.x, dy = p.y - q.y;
                        var d2 = dx * dx + dy * dy;
                        if (d2 < 14400) {{
                          var alpha = (1 - d2 / 14400) * (darkNow ? 0.22 : 0.14);
                          ctx.strokeStyle = 'rgba(' + lineRgb + ',' + alpha.toFixed(3) + ')';
                          ctx.lineWidth = 0.9;
                          ctx.beginPath();
                          ctx.moveTo(p.x, p.y);
                          ctx.lineTo(q.x, q.y);
                          ctx.stroke();
                        }}
                      }}
                    }}
                  }}
                  window.parent.requestAnimationFrame(tick);
                }}
                window.parent.requestAnimationFrame(tick);
              }} catch (e) {{}}
            }})();
            </script>
            """,
            height=0,
        )
    except Exception:
        pass


def load_global_css() -> None:
    """Memuat CSS global dari assets/style.css, flag mode gelap, kontrol efek visual, & latar beranimasi."""
    css_path = ASSETS_DIR / "style.css"
    css_text = _read_css_cached(str(css_path))
    if css_text:
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)

    flags_html = []
    if is_dark_mode():
        flags_html.append('<div id="ss-dark-flag" style="display:none;"></div>')
    fx_mode = get_visual_fx()
    flags_html.append(f'<div id="ss-fx-{fx_mode}" style="display:none;"></div>')
    st.markdown("".join(flags_html), unsafe_allow_html=True)

    _render_background_layers(fx_mode)
    _inject_optional_particle_canvas(fx_mode, is_dark_mode())


def _file_to_data_uri(path: Path, mime: str = "image/png") -> Optional[str]:
    """Mengonversi file gambar lokal ke data URI base64 agar tajam dan portabel."""
    if not path.exists() or not path.is_file():
        return None
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def get_hero_svg_data_uri() -> Optional[str]:
    """Mengembalikan data URI untuk ilustrasi latar hero."""
    return _file_to_data_uri(HERO_SKY_PATH, mime="image/svg+xml")


def resolve_university_logo(prefer_light: bool = False) -> Optional[Path]:
    """Mengecek keberadaan file logo Universitas Teknokrat Indonesia secara aman."""
    light_path = ROOT_DIR / INSTITUTION_LOGO_LIGHT_PATH
    main_path = ROOT_DIR / INSTITUTION_LOGO_PATH
    if prefer_light and light_path.exists():
        return light_path
    if main_path.exists():
        return main_path
    if light_path.exists():
        return light_path
    return None


def render_university_logo_block(variant: str = "topbar") -> None:
    """Merender logo Universitas Teknokrat Indonesia pada topbar, sidebar, footer, atau halaman Tentang."""
    prefer_light = is_dark_mode() or variant == "sidebar"
    logo_file = resolve_university_logo(prefer_light=prefer_light)
    uri: Optional[str] = None
    if logo_file is not None:
        mime = "image/svg+xml" if logo_file.suffix.lower() == ".svg" else "image/png"
        uri = _file_to_data_uri(logo_file, mime=mime)

    if variant == "topbar":
        if uri is not None:
            st.markdown(
                f"""
                <div class="ss-uni-corner-logo">
                    <img src="{uri}" alt="Logo {INSTITUTION_NAME}" aria-label="Logo {INSTITUTION_NAME}" />
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="ss-uni-placeholder" aria-label="Logo Universitas">UTI</div>',
                unsafe_allow_html=True,
            )
        return

    if variant == "sidebar":
        img_tag = f'<img src="{uri}" alt="Logo {INSTITUTION_NAME}" />' if uri else ""
        st.markdown(
            f"""
            <div class="ss-sidebar-uni-credit">
                {img_tag}
                <div class="ss-sidebar-uni-text">
                    <strong>{INSTITUTION_NAME}</strong>
                    <span>Proyek Penelitian · {BRAND_NAME}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Varian halaman Tentang
    if logo_file is not None:
        st.image(str(logo_file), width=115)
    else:
        st.markdown(
            """
            <div style="border: 1.5px dashed rgba(15, 157, 138, 0.55); border-radius: 16px;
                        padding: 18px; text-align: center; max-width: 220px;">
                <div style="font-weight: 700; font-size: 0.92rem;">Logo UTI</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_topbar() -> None:
    """Merender top bar konsisten (kolom pencarian fungsional + pill status, dataset, notifikasi, WIB)."""
    metrics = get_model_metrics()
    summary = get_summary()
    best = metrics.get("best_model", {})
    best_name = str(best.get("name", "XGBoost")).replace("K-Nearest Neighbors (KNN)", "KNN")
    best_auc = float(best.get("roc_auc", 0.0))

    # Waktu WIB (UTC+7)
    wib_now = datetime.now(timezone(timedelta(hours=7)))
    hari_map = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]
    bulan_map = ["", "Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    tgl_str = f"{hari_map[wib_now.weekday()]}, {wib_now.day} {bulan_map[wib_now.month]} · {wib_now.strftime('%H:%M')} WIB"

    page_key = st.session_state.get("current_page_key", "overview")
    with st.container(key="topbar"):
        c_search, c_pills, c_bell, c_logo = st.columns(
            [1.1, 2.35, 0.36, 0.34], vertical_alignment="center"
        )
        with c_search:
            query = st.text_input(
                "Cari",
                placeholder="Cari halaman, fitur, atau istilah…",
                label_visibility="collapsed",
                key=f"topbar_search_{page_key}",
            )
        with c_pills:
            st.markdown(
                f"""
                <div class="ss-topbar-pills">
                    <span class="ss-top-pill"><span class="ss-dot-green"></span>Model aktif: {best_name} · AUC {format_id_num(best_auc, 2)}</span>
                    <span class="ss-top-pill">{svg_icon("database", 14, "#0F9D8A")} {format_id_int(summary['total_patients'])} pasien</span>
                    <span class="ss-top-pill">{svg_icon("calendar", 14, "#0284C7")} {tgl_str}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_bell:
            with st.popover("2", icon=":material/notifications:", help="Notifikasi & pengingat"):
                st.markdown("**Pemberitahuan StrokeSight**")
                st.info("**Disclaimer:** Hasil prediksi bersifat edukasi & penelitian, bukan diagnosis medis.")
                st.caption(f"Model terbaik saat ini: **{best.get('name', 'XGBoost')}** (ROC-AUC {format_id_num(best_auc, 4)}).")
        with c_logo:
            render_university_logo_block(variant="topbar")

        # Hasil pencarian cepat interaktif
        q_clean = (query or "").strip().lower()
        if q_clean:
            pages_reg = st.session_state.get("_pages", {})
            search_targets = [
                ("overview", "Beranda — Ringkasan, gauge risiko, ROC, tren & faktor pengaruh", ["beranda", "home", "overview", "ringkasan"]),
                ("eda", "Eksplorasi Data — Grafik distribusi, kategori & heatmap korelasi", ["eda", "eksplorasi", "grafik", "distribusi", "korelasi", "data"]),
                ("model_performance", "Performa Model — ROC-AUC, PR-AUC, Confusion Matrix, SHAP", ["performa", "model", "roc", "auc", "shap", "smote", "knn", "random forest", "xgboost", "kalibrasi"]),
                ("prediction", "Prediksi Risiko — Form 10 field rekam medis & gaya hidup", ["prediksi", "form", "hitung", "risiko", "kalkulator"]),
                ("assistant", "Tanya Sight (Asisten AI) — Tanya hasil, what-if & edukasi stroke", ["asisten", "chat", "tanya", "sight", "what-if", "chatbot"]),
                ("about", "Tentang & Sumber Data — Metodologi, keterbatasan & institusi", ["tentang", "metodologi", "sumber", "teknokrat", "penelitian"]),
            ]
            matched_pages = [
                (pk, desc)
                for pk, desc, kws in search_targets
                if q_clean in desc.lower() or any(q_clean in kw or kw in q_clean for kw in kws)
            ]
            matched_fields = [
                (fk, fc)
                for fk, fc in FIELDS_CONFIG.items()
                if q_clean in fk.lower() or q_clean in fc["label"].lower() or q_clean in fc["help"].lower()
            ]
            with st.container(border=True):
                st.markdown(f"**Hasil pencarian untuk `{query}`:**")
                if matched_pages:
                    for pk, desc in matched_pages[:3]:
                        if pk in pages_reg:
                            st.page_link(pages_reg[pk], label=desc, icon="➡️")
                if matched_fields:
                    for fk, fc in matched_fields[:3]:
                        st.markdown(f"- **{fc['icon']} {fc['label']}** (`{fk}`): {fc['criteria']}")
                if not matched_pages and not matched_fields:
                    st.caption("Tidak ada pintasan yang cocok. Coba kata kunci seperti `glukosa`, `ROC`, `SHAP`, `prediksi`, atau `asisten`.")


def render_page_header(
    title_plain: str,
    title_highlight: str,
    subtitle: str,
    icon: str = "activity",
    accent: str = "#0F9D8A",
) -> None:
    """Merender H1 responsif, ikon SVG identitas halaman, garis bawah beranimasi, dan subjudul."""
    st.markdown(
        f"""
        <div class="ss-page-header-box">
            <div style="display:flex; align-items:center; gap:12px;">
                <span class="ss-card-head-icon" style="width:40px; height:40px; border-radius:14px; color:{accent};">
                    {svg_icon(icon, size=22)}
                </span>
                <h1 class="ss-page-title" style="margin:0;">
                    {title_plain} <span class="ss-gradient-text">{title_highlight}</span>
                </h1>
            </div>
            <div class="ss-page-header-bar"></div>
            <p class="ss-page-subtitle" style="margin-top:8px;">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_badge_html(risk_level: str, risk_percent: Optional[float] = None) -> str:
    """Mengembalikan HTML pill badge berikon SVG untuk level risiko/status."""
    meta = get_risk_meta(risk_level)
    cls = meta["badge_class"]
    icon_name = "shield-alert" if meta["key"] in {"high", "very_high"} else "activity"
    pct_txt = f" ({format_id_pct(risk_percent, 1)})" if risk_percent is not None else ""
    return (
        f'<span class="ss-badge {cls}">'
        f'{svg_icon(icon_name, size=14)} Risiko {meta["label"]}{pct_txt}'
        f'</span>'
    )


def render_ring_gauge_html(pct: float, risk_level: str, subtitle: str = "risiko stroke") -> str:
    """Merender cincin gauge SVG/CSS conic-gradient beranimasi + pill level risiko di bawahnya."""
    meta = get_risk_meta(risk_level)
    angle = min(360.0, max(2.0, float(pct) * 3.6))
    return (
        f'<div class="ss-ring-gauge-box">'
        f'<div class="ss-ring-gauge" style="--ring-color:{meta["color"]}; --target-angle:{angle:.1f}deg; --ss-angle:{angle:.1f}deg;">'
        f'<div class="ss-ring-gauge-inner">'
        f'<div class="ss-ring-pct">{format_id_pct(pct, 1)}</div>'
        f'<div class="ss-ring-sub">{subtitle}</div>'
        f'</div></div>'
        f'<div class="ss-gauge-pill-wrap">{render_risk_badge_html(meta["label"])}</div>'
        f'</div>'
    )


def style_plotly_fig(
    fig: go.Figure,
    height: int = 380,
    show_legend: bool = True,
    force_dark: bool = False,
) -> go.Figure:
    """Menyelaraskan tampilan chart Plotly dengan Mode Terang / Mode Gelap + transisi halus."""
    dark = force_dark or is_dark_mode()
    font_color = "#F1F5F9" if dark else "#0F172A"
    axis_color = "#CBD5E1" if dark else "#334155"
    grid_color = "rgba(148, 163, 184, 0.18)" if dark else "rgba(15, 23, 42, 0.08)"

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color=font_color),
        title_font=dict(family="Plus Jakarta Sans, sans-serif", size=14, color=font_color),
        height=height,
        margin=dict(l=16, r=16, t=36, b=18),
        showlegend=show_legend,
        transition=dict(duration=450, easing="cubic-in-out"),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=axis_color, size=11),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        hoverlabel=dict(font_family="Inter, sans-serif", font_size=12),
    )
    fig.update_xaxes(
        gridcolor=grid_color,
        zerolinecolor=grid_color,
        tickfont=dict(color=axis_color),
        title_font=dict(color=axis_color),
    )
    fig.update_yaxes(
        gridcolor=grid_color,
        zerolinecolor=grid_color,
        tickfont=dict(color=axis_color),
        title_font=dict(color=axis_color),
    )
    return fig


def render_footer() -> None:
    """Merender footer hidup dengan gradient, logo Universitas Teknokrat Indonesia, & tautan."""
    prefer_light = is_dark_mode()
    logo_file = resolve_university_logo(prefer_light=prefer_light)
    img_html = ""
    if logo_file is not None:
        mime = "image/svg+xml" if logo_file.suffix.lower() == ".svg" else "image/png"
        uri = _file_to_data_uri(logo_file, mime=mime)
        if uri:
            img_html = f'<img src="{uri}" alt="Logo {INSTITUTION_NAME}" />'

    st.markdown(
        f"""
        <div class="ss-footer">
            <div class="ss-footer-brand">
                {img_html}
                <div>
                    <div><strong>{FOOTER_PRIMARY}</strong> · {DEPLOYMENT_MODE_LABEL}</div>
                    <div style="font-size: 0.77rem; margin-top: 2px;">{FOOTER_DISCLAIMER}</div>
                </div>
            </div>
            <div style="display:flex; gap:14px; align-items:center; flex-wrap:wrap;">
                <a href="{INSTITUTION_URL}" target="_blank" style="color: #0F9D8A; text-decoration: none; font-weight: 600;">Situs Kampus</a>
                <a href="{GITHUB_REPO_URL}" target="_blank" style="color: #0284C7; text-decoration: none; font-weight: 600;">Repository GitHub</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def switch_to_page(page_key: str) -> None:
    """Berpindah halaman secara aman menggunakan registry st.Page."""
    pages = st.session_state.get("_pages", {})
    target = pages.get(page_key)
    if target is not None:
        st.switch_page(target)


def _get_contextual_chips(page_key: str) -> List[str]:
    """Mengembalikan 4 chip saran kontekstual sesuai halaman yang sedang dibuka."""
    mapping = {
        "prediction": [
            "Jelaskan hasil prediksi saya",
            "Bagaimana jika saya berhenti merokok?",
            "Bantu isi formulir",
            "Apa arti kadar glukosa tinggi?",
        ],
        "model_performance": [
            "Model mana yang paling bagus?",
            "Mengapa accuracy bukan metrik utama?",
            "Apa itu SHAP?",
            "Bagaimana cara kerja SMOTE?",
        ],
        "eda": [
            "Berapa persen perokok yang terkena stroke?",
            "Kelompok usia mana yang paling berisiko?",
            "Ringkas statistik dataset ini",
            "Buka halaman Prediksi",
        ],
    }
    return mapping.get(
        page_key,
        [
            "Jelaskan hasil prediksi saya",
            "Bagaimana jika saya berhenti merokok?",
            "Bantu isi formulir",
            "Apa itu SHAP?",
        ],
    )


def _render_chat_widgets(widgets: List[Dict[str, Any]], key_prefix: str) -> None:
    """Merender komponen visual kaya (kartu risiko, chart what-if, tabel) di dalam chat."""
    for idx, widget in enumerate(widgets):
        w_type = widget.get("type")
        data = widget.get("data", {})

        if w_type == "risk_card" and isinstance(data, dict):
            with st.container(border=True):
                c1, c2 = st.columns([1.1, 1.4])
                c1.metric(
                    f"Estimasi ({data.get('model_name', 'Model')})",
                    f"{data.get('risk_percent', 0):.1f}%",
                )
                c2.markdown(
                    render_risk_badge_html(
                        str(data.get("risk_level", "Rendah")),
                        float(data.get("risk_percent", 0)),
                    ),
                    unsafe_allow_html=True,
                )
                all_m = data.get("all_models_percent", {})
                if all_m:
                    st.caption(
                        f"Perbandingan: KNN {all_m.get('knn', '-')}% · "
                        f"RF {all_m.get('rf', '-')}% · XGB {all_m.get('xgb', '-')}%"
                    )

        elif w_type == "whatif_chart" and isinstance(data, dict):
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=["Sebelum", "Sesudah"],
                        y=[data.get("before_percent", 0), data.get("after_percent", 0)],
                        marker_color=[COLOR_STROKE, COLOR_NON_STROKE],
                        text=[
                            f"{data.get('before_percent', 0):.1f}%",
                            f"{data.get('after_percent', 0):.1f}%",
                        ],
                        textposition="auto",
                    )
                ]
            )
            fig.update_layout(title="Simulasi What-If (% Risiko)")
            style_plotly_fig(fig, height=210, show_legend=False)
            st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_wi_{idx}")

        elif w_type == "eda_chart" and isinstance(data, dict):
            groups = data.get("groups", [])
            if groups:
                df_g = pd.DataFrame(groups)
                fig = go.Figure(
                    data=[
                        go.Bar(
                            x=df_g["category"],
                            y=df_g["stroke_rate_pct"],
                            marker_color=COLOR_NON_STROKE,
                            text=[f"{v:.1f}%" for v in df_g["stroke_rate_pct"]],
                            textposition="auto",
                        )
                    ]
                )
                fig.update_layout(
                    title=f"Tingkat Stroke (%) — {data.get('group_by', '')}",
                    yaxis_title="Stroke (%)",
                )
                style_plotly_fig(fig, height=220, show_legend=False)
                st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_eda_{idx}")

        elif w_type == "metrics_table" and isinstance(data, dict):
            models = data.get("models", {})
            if models:
                rows = [
                    {
                        "Model": m["name"],
                        "ROC-AUC": m["roc_auc"],
                        "PR-AUC": m["pr_auc"],
                        "F1": m["f1"],
                        "Recall": m["recall"],
                    }
                    for m in models.values()
                ]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        elif w_type in {"form_filled", "navigate"}:
            target_page = data.get("page", "prediction") if w_type == "navigate" else "prediction"
            btn_label = (
                f"🚀 Buka {data.get('label', 'Halaman Prediksi')}"
                if w_type == "navigate"
                else "🩺 Buka Formulir & Hitung Risiko"
            )
            if st.button(btn_label, key=f"{key_prefix}_nav_{idx}", type="primary"):
                switch_to_page(target_page)


def init_chat_state() -> None:
    """Inisialisasi state percakapan chatbot per sesi pengguna."""
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    if "chat_msg_count" not in st.session_state:
        st.session_state["chat_msg_count"] = 0
    if "chat_pending_prompt" not in st.session_state:
        st.session_state["chat_pending_prompt"] = None


def render_chat_panel(mode: str = "popover") -> None:
    """Merender panel chat Tanya Sight / StrokeSight Assistant."""
    init_chat_state()
    page_key = st.session_state.get("current_page_key", "overview")
    llm_ready = is_llm_configured()
    status_label = "Online" if llm_ready else "Online · Mode FAQ"

    col_h1, col_h2 = st.columns([4, 1.3])
    with col_h1:
        st.markdown(
            f"""
            <div>
                <div style="font-weight: 700; font-size: 0.98rem;">🧠 Tanya Sight · {BRAND_NAME}</div>
                <div style="font-size: 0.75rem; opacity: 0.8;">
                    <span class="ss-dot-green" style="margin-right:5px;"></span>{status_label}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_h2:
        if st.button("🗑️ Hapus", key=f"clear_chat_{mode}", help="Bersihkan riwayat percakapan"):
            st.session_state["chat_history"] = []
            st.session_state["chat_pending_prompt"] = None
            st.rerun()

    st.divider()

    msg_container = st.container(height=340 if mode == "popover" else 460, border=False)
    with msg_container:
        if not st.session_state["chat_history"]:
            with st.chat_message("assistant", avatar="🩺"):
                st.markdown(
                    "Halo! Saya **Tanya Sight** (*StrokeSight Assistant*). Saya siap membantu menjelaskan hasil "
                    "prediksi risiko, simulasi *what-if*, mengisi formulir, serta menjawab pertanyaan "
                    "tentang dataset dan model **KNN · Random Forest · XGBoost**."
                )
                if not llm_ready:
                    st.info(
                        "ℹ️ API key LLM belum diisi di secrets, sehingga asisten berjalan pada **Mode FAQ Terbatas**.",
                        icon="ℹ️",
                    )

        for i, msg in enumerate(st.session_state["chat_history"]):
            avatar = "🧑" if msg["role"] == "user" else "🩺"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    widgets = msg.get("widgets", [])
                    if widgets:
                        _render_chat_widgets(widgets, key_prefix=f"{mode}_m{i}")
                    if str(msg.get("content", "")).startswith("⚠️") and i == len(st.session_state["chat_history"]) - 1:
                        prev_user = next(
                            (m["content"] for m in reversed(st.session_state["chat_history"][:i]) if m["role"] == "user"),
                            None,
                        )
                        if prev_user and st.button("🔄 Coba lagi", key=f"retry_{mode}_{i}"):
                            st.session_state["chat_pending_prompt"] = prev_user
                            st.rerun()
                    with st.popover("📋 Salin", width="content"):
                        st.code(msg["content"], language="markdown")

    chips = _get_contextual_chips(page_key)
    st.caption("💡 Saran cepat:")
    chip_cols = st.columns(2)
    for idx, chip_text in enumerate(chips):
        with chip_cols[idx % 2]:
            if st.button(
                chip_text,
                key=f"chip_{mode}_{page_key}_{idx}",
                width="stretch",
            ):
                st.session_state["chat_pending_prompt"] = chip_text

    user_input = st.chat_input(
        "Tanyakan hasil risiko, simulasi, data, atau isi form...",
        key=f"chat_input_{mode}",
    )

    prompt_to_send = user_input or st.session_state.pop("chat_pending_prompt", None)

    if prompt_to_send:
        if st.session_state["chat_msg_count"] >= MAX_SESSION_MESSAGES:
            st.warning(
                f"Batas {MAX_SESSION_MESSAGES} pesan per sesi tercapai untuk menjaga kuota layanan publik. "
                "Klik **Hapus** atau muat ulang halaman untuk memulai sesi baru."
            )
        else:
            st.session_state["chat_msg_count"] += 1
            st.session_state["chat_history"].append(
                {"role": "user", "content": prompt_to_send}
            )

            context = {
                "current_page": page_key,
                "last_prediction": st.session_state.get("last_prediction"),
                "patient_form": st.session_state.get("patient_form"),
            }

            with msg_container:
                with st.chat_message("user", avatar="🧑"):
                    st.markdown(prompt_to_send)

                with st.chat_message("assistant", avatar="🩺"):
                    with st.spinner("Menyusun jawaban..."):
                        res = chat(
                            pesan=prompt_to_send,
                            riwayat=st.session_state["chat_history"][:-1],
                            konteks=context,
                        )
                        full_reply = st.write_stream(res["stream"])

                    executor = res["executor"]
                    if executor.pending_form_data:
                        st.session_state["patient_form"] = executor.pending_form_data
                        st.session_state["_sync_form_widgets"] = True

                    if executor.ui_widgets:
                        _render_chat_widgets(
                            executor.ui_widgets,
                            key_prefix=f"{mode}_new_{len(st.session_state['chat_history'])}",
                        )

            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": str(full_reply),
                    "widgets": executor.ui_widgets,
                }
            )
            if not user_input:
                st.rerun()

    st.caption("⚠️ Asisten AI bukan pengganti tenaga medis.")
