"""Halaman Beranda (Overview) — Hero, KPI, Ring Gauge, ROC, Donut, Radar, Tren & Insight."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from config.fields import PATIENT_PRESETS
from config.risk import (
    format_id_int,
    format_id_num,
    format_id_pct,
    get_risk_meta,
    get_threshold_legend_text,
)
from src.eda_utils import get_summary, load_eda_dataframe, query_eda
from src.evaluate import get_chart_data, get_feature_importance, get_model_metrics
from src.predict import predict_risk
from src.preprocess import ALL_FEATURES
from views.icons import card_heading, svg_icon
from views.ui_components import (
    COLOR_AMBER,
    COLOR_INDIGO,
    COLOR_NON_STROKE,
    COLOR_SKY,
    COLOR_STROKE,
    clean_html,
    get_hero_svg_data_uri,
    render_footer,
    render_ring_gauge_html,
    render_topbar,
    style_plotly_fig,
    switch_to_page,
)

FEATURE_LABELS_ID = {
    "age": ("calendar", "Usia"),
    "avg_glucose_level": ("droplet", "Kadar Glukosa"),
    "bmi": ("scale", "Indeks Massa Tubuh (BMI)"),
    "hypertension": ("heart-pulse", "Hipertensi"),
    "heart_disease": ("heart", "Penyakit Jantung"),
    "smoking_status": ("wind", "Status Merokok"),
    "work_type": ("briefcase", "Jenis Pekerjaan"),
    "ever_married": ("users", "Status Pernikahan"),
    "gender": ("user", "Jenis Kelamin"),
    "Residence_type": ("home-pin", "Tempat Tinggal"),
}


@st.cache_data(show_spinner=False)
def _aggregate_shap_percent() -> list[tuple[str, str, float]]:
    """Mengagregasi skor SHAP global menjadi persentase relatif per fitur utama."""
    fi = get_feature_importance(top_n=25).get("shap_global_xgboost", [])
    totals = {f: 0.0 for f in ALL_FEATURES}
    for item in fi:
        name = str(item["feature"])
        val = float(item["mean_abs_shap"])
        matched = next((base for base in ALL_FEATURES if name == base or name.startswith(f"{base}_")), None)
        if matched:
            totals[matched] += val

    grand = sum(totals.values()) or 1.0
    ranked = sorted(totals.items(), key=lambda x: x[1], reverse=True)[:6]
    out = []
    for k, v in ranked:
        icon_name, label = FEATURE_LABELS_ID.get(k, ("activity", k))
        out.append((icon_name, label, round(v / grand * 100.0, 1)))
    return out


@st.cache_data(show_spinner=False)
def _compute_auto_insights() -> list[tuple[str, str, str]]:
    """Menghasilkan insight otomatis berbasis data aktual 5.109 pasien."""
    df = load_eda_dataframe()
    base_rate = float(df["stroke"].mean() * 100.0) or 1.0

    senior = df[df["age"] >= 65]
    senior_rate = float(senior["stroke"].mean() * 100.0) if len(senior) else 0.0
    senior_mult = senior_rate / base_rate

    hyp_1 = df[df["hypertension"] == 1]
    hyp_0 = df[df["hypertension"] == 0]
    hyp_r1 = float(hyp_1["stroke"].mean() * 100.0) if len(hyp_1) else 0.0
    hyp_r0 = float(hyp_0["stroke"].mean() * 100.0) if len(hyp_0) else 0.0

    glu_hi = df[df["avg_glucose_level"] >= 140]
    glu_lo = df[df["avg_glucose_level"] < 140]
    glu_r1 = float(glu_hi["stroke"].mean() * 100.0) if len(glu_hi) else 0.0
    glu_r0 = float(glu_lo["stroke"].mean() * 100.0) if len(glu_lo) else 0.0

    return [
        (
            "#0F9D8A",
            "Usia ≥ 65 Tahun",
            f"Tingkat stroke mencapai <b>{format_id_pct(senior_rate, 1)}</b> — sekitar "
            f"<b>{format_id_num(senior_mult, 1)}×</b> lipat rata-rata populasi ({format_id_pct(base_rate, 2)}).",
        ),
        (
            "#6366F1",
            "Riwayat Hipertensi",
            f"Pasien dengan hipertensi memiliki tingkat stroke <b>{format_id_pct(hyp_r1, 1)}</b> "
            f"dibanding <b>{format_id_pct(hyp_r0, 1)}</b> pada pasien tanpa hipertensi.",
        ),
        (
            "#EC4899",
            "Kadar Glukosa Tinggi (≥ 140 mg/dL)",
            f"Kelompok glukosa tinggi mencatat tingkat stroke <b>{format_id_pct(glu_r1, 1)}</b> "
            f"vs <b>{format_id_pct(glu_r0, 1)}</b> pada kadar glukosa di bawah 140 mg/dL.",
        ),
    ]


def _sparkline_svg(color: str, points: str) -> str:
    return (
        f'<svg width="64" height="22" viewBox="0 0 64 22" fill="none" aria-hidden="true">'
        f'<polyline points="{points}" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        f"</svg>"
    )


def render() -> None:
    render_topbar()

    summary = get_summary()
    metrics = get_model_metrics()
    charts = get_chart_data()
    models_dict = metrics.get("models", {})
    best = metrics.get("best_model", {})
    best_auc = float(best.get("roc_auc", 0.0))

    # ======================== HERO BERANDA (TOMBOL DI DALAM HERO) ========================
    hero_uri = get_hero_svg_data_uri()
    bg_img_html = (
        f'<img src="{hero_uri}" alt="Ilustrasi kesehatan StrokeSight" class="ss-hero-bg-svg" />'
        if hero_uri
        else ""
    )

    with st.container(key="hero"):
        st.markdown(
            clean_html(
                f"""
                <div class="ss-hero-visual-layer">
                    {bg_img_html}
                    <div class="ss-hero-float-icons" aria-hidden="true">
                        <div class="ss-float-med-chip ss-chip-1">{svg_icon("heart-pulse", 18)}</div>
                        <div class="ss-float-med-chip ss-chip-2">{svg_icon("brain", 18)}</div>
                        <div class="ss-float-med-chip ss-chip-3">{svg_icon("droplet", 18)}</div>
                        <div class="ss-float-med-chip ss-chip-4">{svg_icon("scale", 18)}</div>
                    </div>
                    <div class="ss-hero-content">
                        <div class="ss-hero-badge"><span class="ss-dot-green"></span> PREDIKSI RISIKO STROKE · MACHINE LEARNING</div>
                        <h1 class="ss-hero-title">
                            <span class="ss-word-reveal">Kenali risiko strokemu sejak dini.</span>
                        </h1>
                        <p class="ss-hero-subtitle">
                            Pahami faktor risiko dari <b>{format_id_int(summary['total_patients'])} pasien</b> rekam medis
                            dan gaya hidup dengan bantuan tiga model machine learning: KNN, Random Forest, dan XGBoost.
                        </p>
                        <div class="ss-hero-ecg-wrap">
                            <svg width="260" height="28" viewBox="0 0 260 28" fill="none" aria-hidden="true">
                                <path class="ss-ecg-line" d="M2 15H54L66 4L78 24L90 9L100 15H158L168 6L178 22L188 10L196 15H258"
                                      stroke="#06B6D4" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
                            </svg>
                        </div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        c_btn1, c_btn2, _ = st.columns([1.05, 1.05, 2.7])
        with c_btn1:
            if st.button("Cek Risiko →", type="primary", width="stretch", key="hero_cta_pred"):
                switch_to_page("prediction")
        with c_btn2:
            if st.button("Lihat Analisis", icon=":material/bar_chart:", type="secondary", width="stretch", key="hero_cta_eda"):
                switch_to_page("eda")

    # ======================== BARIS KPI BERIKON & SPARKLINE ========================
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    kpis = [
        (k1, "Total Pasien", format_id_int(summary["total_patients"]), "Dataset bersih", "users", "#0F9D8A", "2,18 14,14 26,15 38,9 50,11 62,4"),
        (k2, "Kasus Stroke", format_id_int(summary["stroke_cases"]), f"Prevalensi {format_id_pct(summary['stroke_rate_pct'], 2)}", "heart-pulse", "#F43F5E", "2,16 14,17 26,13 38,14 50,8 62,6"),
        (k3, "Usia Rata-rata", f"{format_id_num(summary['avg_age'], 1)} thn", f"Median {format_id_num(summary['median_age'], 0)} thn", "calendar", "#0284C7", "2,15 14,12 26,13 38,10 50,8 62,7"),
        (k4, "Glukosa Rata-rata", f"{format_id_num(summary['avg_glucose'], 1)}", "mg/dL keseluruhan", "droplet", "#6366F1", "2,14 14,16 26,11 38,13 50,7 62,5"),
        (k5, "BMI Rata-rata", f"{format_id_num(summary['avg_bmi'], 1)}", "kg/m² terukur", "scale", "#8B5CF6", "2,13 14,11 26,14 38,10 50,9 62,8"),
        (k6, "AUC Terbaik", format_id_num(best_auc, 2), str(best.get("name", "XGBoost")).split("(")[0].strip(), "award", "#14B8A6", "2,18 14,14 26,10 38,8 50,5 62,3"),
    ]
    for col, lbl, val, sub, ico, acc, pts in kpis:
        with col:
            st.markdown(
                clean_html(
                    f"""
                    <div class="ss-kpi-card" style="--kpi-accent:{acc};">
                        <div class="ss-kpi-top">
                            <span class="ss-kpi-lbl">{lbl}</span>
                            <span style="color:{acc};">{svg_icon(ico, 16)}</span>
                        </div>
                        <div class="ss-kpi-val">{val}</div>
                        <div style="display:flex; align-items:center; justify-content:space-between; margin-top:4px;">
                            <span class="ss-kpi-sub">{sub}</span>
                            {_sparkline_svg(acc, pts)}
                        </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # ======================== BARIS KARTU 1 (40% + 60%) ========================
    col_left, col_right = st.columns([1.0, 1.45], gap="large")

    # --- KARTU KIRI (PUTIH): Prediksi Risiko Saat Ini ---
    with col_left:
        with st.container(border=True, key="card_risk"):
            h_l1, h_l2 = st.columns([1.35, 1.05], vertical_alignment="center")
            with h_l1:
                st.markdown(
                    card_heading("Prediksi Risiko Saat Ini", "heart-pulse", nowrap=True),
                    unsafe_allow_html=True,
                )
            with h_l2:
                has_last = isinstance(st.session_state.get("last_prediction"), dict)
                sample_options = (
                    ["Hasil terakhir saya", "Dewasa Muda Sehat", "Paruh Baya Risiko Sedang", "Lansia Risiko Tinggi"]
                    if has_last
                    else ["Paruh Baya Risiko Sedang", "Dewasa Muda Sehat", "Lansia Risiko Tinggi"]
                )
                chosen_sample = st.selectbox(
                    "Contoh pasien",
                    options=sample_options,
                    label_visibility="collapsed",
                    key="home_sample_select",
                )

            if chosen_sample == "Hasil terakhir saya" and has_last:
                pred = st.session_state["last_prediction"]
            else:
                pred = predict_risk(PATIENT_PRESETS[chosen_sample]["data"], model="all")

            pct = float(pred["risk_percent"])
            lvl = str(pred["risk_level"])
            meta = get_risk_meta(lvl)

            g_col, info_col = st.columns([1.0, 1.25], vertical_alignment="center")
            with g_col:
                st.markdown(render_ring_gauge_html(pct, lvl), unsafe_allow_html=True)

            with info_col:
                st.markdown(f"**Kategori: Risiko {lvl}**")
                st.caption(meta["summary"])

                all_m = pred["all_models_percent"]
                st.markdown(
                    clean_html(
                        f"""
                        <div class="ss-mini-stat-grid">
                            <div class="ss-mini-stat-item">
                                <div class="ss-mini-val">{format_id_pct(all_m['knn'], 1)}</div>
                                <div class="ss-mini-lbl">KNN</div>
                            </div>
                            <div class="ss-mini-stat-item">
                                <div class="ss-mini-val">{format_id_pct(all_m['rf'], 1)}</div>
                                <div class="ss-mini-lbl">Random Forest</div>
                            </div>
                            <div class="ss-mini-stat-item">
                                <div class="ss-mini-val">{format_id_pct(all_m['xgb'], 1)}</div>
                                <div class="ss-mini-lbl">XGBoost</div>
                            </div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

            st.caption(get_threshold_legend_text())
            if st.button("Hitung dengan data saya →", type="primary", key="home_calc_btn"):
                switch_to_page("prediction")

    # --- KARTU KANAN (GELAP DEEP TEAL): Perbandingan Performa Model (ROC Curve) ---
    with col_right:
        with st.container(border=True, key="card_dark_roc"):
            hd1, hd2 = st.columns([2.3, 1.0], vertical_alignment="center")
            with hd1:
                st.markdown(
                    card_heading("Perbandingan Performa Model (ROC Curve)", "trending-up", accent="#38BDF8"),
                    unsafe_allow_html=True,
                )
            with hd2:
                if st.button("Lihat Detail →", key="home_roc_detail"):
                    switch_to_page("model_performance")

            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Baseline Acak (0,50)",
                    line=dict(dash="dot", width=1.5, color="rgba(226,232,240,0.45)"),
                )
            )
            roc_palette = {"knn": COLOR_AMBER, "rf": COLOR_NON_STROKE, "xgb": COLOR_SKY}
            for m_key, cdata in charts.get("roc_curves", {}).items():
                fpr = cdata["fpr"]
                tpr = cdata["tpr"]
                step = max(1, len(fpr) // 10)
                short_name = {"knn": "KNN", "rf": "Random Forest", "xgb": "XGBoost"}[m_key]
                fig_roc.add_trace(
                    go.Scatter(
                        x=fpr,
                        y=tpr,
                        mode="lines",
                        name=f"{short_name} (AUC {format_id_num(cdata['auc'], 3)})",
                        line=dict(width=3, color=roc_palette.get(m_key, COLOR_SKY)),
                    )
                )
                fig_roc.add_trace(
                    go.Scatter(
                        x=fpr[::step],
                        y=tpr[::step],
                        mode="markers",
                        showlegend=False,
                        hoverinfo="skip",
                        marker=dict(size=6, color=roc_palette.get(m_key, COLOR_SKY)),
                    )
                )
            fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
            style_plotly_fig(fig_roc, height=305, show_legend=True, force_dark=True)
            st.plotly_chart(fig_roc, width="stretch", config={"displayModeBar": False}, key="ov_roc")

    # ======================== BARIS KARTU 2 (3 KOLOM) ========================
    c_donut, c_trend, c_imp = st.columns([1.0, 1.15, 1.15], gap="large")

    # --- KARTU 1: Donut Proporsi Stroke vs Non-Stroke ---
    with c_donut:
        with st.container(border=True, key="card_summary"):
            st.markdown(
                card_heading("Proporsi Stroke vs Non-Stroke", "pie-chart", accent="#F43F5E"),
                unsafe_allow_html=True,
            )
            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=["Tidak Stroke", "Stroke"],
                        values=[summary["non_stroke_cases"], summary["stroke_cases"]],
                        hole=0.62,
                        marker=dict(colors=[COLOR_NON_STROKE, COLOR_STROKE]),
                        textinfo="percent",
                        hovertemplate="<b>%{label}</b><br>Jumlah: %{value:,} pasien<br>Proporsi: %{percent}<extra></extra>",
                    )
                ]
            )
            fig_donut.update_layout(
                annotations=[
                    dict(
                        text=f"<b>{format_id_int(summary['total_patients'])}</b><br><span style='font-size:10px'>pasien</span>",
                        x=0.5,
                        y=0.5,
                        font=dict(size=15),
                        showarrow=False,
                    )
                ],
                margin=dict(l=8, r=8, t=12, b=8),
            )
            style_plotly_fig(fig_donut, height=225, show_legend=True)
            st.plotly_chart(fig_donut, width="stretch", config={"displayModeBar": False}, key="ov_donut")
            st.caption(
                f"Ketimpangan kelas ekstrem: hanya {format_id_int(summary['stroke_cases'])} kasus stroke "
                f"({format_id_pct(summary['stroke_rate_pct'], 2)}) dari {format_id_int(summary['total_patients'])} pasien."
            )

    # --- KARTU 2: Analisis Tren ---
    with c_trend:
        with st.container(border=True, key="card_trend"):
            t1, t2 = st.columns([1.35, 1.0], vertical_alignment="center")
            with t1:
                st.markdown(
                    card_heading("Analisis Tren", "activity", accent="#06B6D4"),
                    unsafe_allow_html=True,
                )
            with t2:
                axis_choice = st.selectbox(
                    "Sumbu",
                    options=["age_group", "glucose_group", "bmi_group"],
                    format_func=lambda x: {"age_group": "Usia", "glucose_group": "Glukosa", "bmi_group": "BMI"}[x],
                    label_visibility="collapsed",
                    key="home_trend_axis",
                )

            trend_res = query_eda(group_by=axis_choice)
            groups = trend_res.get("groups", [])
            fig_trend = go.Figure(
                data=[
                    go.Scatter(
                        x=[g["category"] for g in groups],
                        y=[g["stroke_rate_pct"] for g in groups],
                        mode="lines+markers",
                        line=dict(color=COLOR_NON_STROKE, width=3, shape="spline"),
                        marker=dict(size=8, color=COLOR_NON_STROKE),
                        fill="tozeroy",
                        fillcolor="rgba(20, 184, 166, 0.16)",
                        hovertemplate="<b>%{x}</b><br>Tingkat Stroke: %{y:.2f}%<extra></extra>",
                    )
                ]
            )
            fig_trend.update_layout(yaxis_title="Stroke (%)")
            style_plotly_fig(fig_trend, height=225, show_legend=False)
            st.plotly_chart(fig_trend, width="stretch", config={"displayModeBar": False}, key="ov_trend")
            st.caption(f"Sumber: dataset rekam medis {format_id_int(summary['total_patients'])} pasien.")

    # --- KARTU 3: Apa yang Memengaruhi Risiko Stroke? ---
    with c_imp:
        with st.container(border=True, key="card_importance"):
            st.markdown(
                card_heading("Faktor Pengaruh Teratas", "zap", accent="#6366F1"),
                unsafe_allow_html=True,
            )
            imp_items = _aggregate_shap_percent()
            bars_html = []
            for icon_name, label, pct_val in imp_items:
                bars_html.append(
                    clean_html(
                        f"""
                        <div class="ss-imp-row">
                            <div class="ss-imp-head">
                                <span style="display:inline-flex; align-items:center; gap:6px;">
                                    {svg_icon(icon_name, 14, "#0F9D8A")} {label}
                                </span>
                                <span>{format_id_pct(pct_val, 1)}</span>
                            </div>
                            <div class="ss-imp-track">
                                <div class="ss-imp-fill" style="width: {min(100.0, max(4.0, pct_val * 1.15)):.1f}%;"></div>
                            </div>
                        </div>
                        """
                    )
                )
            st.markdown("".join(bars_html), unsafe_allow_html=True)
            if st.button("Coba Simulasi →", type="primary", key="home_sim_btn"):
                st.session_state["chat_pending_prompt"] = (
                    "Bagaimana jika kadar glukosa saya turun ke 100 dan saya berhenti merokok?"
                )
                switch_to_page("assistant")
            st.caption("Kontribusi relatif global berdasarkan nilai SHAP pada model XGBoost.")

    # ======================== BARIS KARTU 3: RADAR 3 MODEL + INSIGHT OTOMATIS ========================
    c_rad, c_ins = st.columns([1.15, 1.0], gap="large")
    with c_rad:
        with st.container(border=True, key="card_home_radar"):
            st.markdown(
                card_heading("Radar Perbandingan 3 Model", "target", accent="#8B5CF6"),
                unsafe_allow_html=True,
            )
            cats = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
            fig_rad = go.Figure()
            rad_styles = {
                "knn": ("KNN", COLOR_AMBER, "rgba(245, 179, 1, 0.14)"),
                "rf": ("Random Forest", COLOR_NON_STROKE, "rgba(20, 184, 166, 0.16)"),
                "xgb": ("XGBoost", COLOR_INDIGO, "rgba(99, 102, 241, 0.18)"),
            }
            for m_key, (m_lbl, line_col, fill_col) in rad_styles.items():
                m_val = models_dict.get(m_key, {})
                vals = [
                    float(m_val.get("accuracy", 0)),
                    float(m_val.get("precision", 0)),
                    float(m_val.get("recall", 0)),
                    float(m_val.get("f1", 0)),
                    float(m_val.get("roc_auc", 0)),
                ]
                fig_rad.add_trace(
                    go.Scatterpolar(
                        r=vals + [vals[0]],
                        theta=cats + [cats[0]],
                        fill="toself",
                        fillcolor=fill_col,
                        line=dict(color=line_col, width=2.4),
                        name=m_lbl,
                    )
                )
            fig_rad.update_layout(
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(148,163,184,0.22)"),
                    angularaxis=dict(gridcolor="rgba(148,163,184,0.22)"),
                )
            )
            style_plotly_fig(fig_rad, height=275, show_legend=True)
            st.plotly_chart(fig_rad, width="stretch", config={"displayModeBar": False}, key="ov_radar")

    with c_ins:
        with st.container(border=True, key="card_home_insights"):
            st.markdown(
                card_heading("Insight Otomatis Dataset", "sparkles", accent="#EC4899"),
                unsafe_allow_html=True,
            )
            for acc_col, title_txt, desc_html in _compute_auto_insights():
                st.markdown(
                    clean_html(
                        f"""
                        <div class="ss-insight-pill" style="--insight-accent:{acc_col}; margin-bottom:10px;">
                            <div style="font-weight:700; margin-bottom:2px; color:{acc_col};">{title_txt}</div>
                            <div style="font-size:0.83rem; opacity:0.92;">{desc_html}</div>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

    render_footer()
