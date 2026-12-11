"""Halaman Prediksi Risiko — Fitur utama dengan form 10 field, validasi, gauge & SHAP."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.fields import (
    DEFAULT_PATIENT_DATA,
    FIELDS_CONFIG,
    PATIENT_PRESETS,
    get_bmi_status,
    get_fields_markdown_summary,
    get_glucose_status,
)
from config.risk import (
    format_id_int,
    format_id_num,
    format_id_pct,
    get_risk_meta,
    get_threshold_legend_text,
)
from src.eda_utils import get_summary, load_eda_dataframe
from src.evaluate import get_model_metrics
from src.predict import load_models, predict_risk, whatif_simulation
from src.preprocess import ALL_FEATURES
from views.icons import card_heading
from views.ui_components import (
    COLOR_AMBER,
    COLOR_INDIGO,
    COLOR_NON_STROKE,
    COLOR_SKY,
    COLOR_STROKE,
    render_footer,
    render_page_header,
    render_ring_gauge_html,
    render_risk_badge_html,
    render_topbar,
    style_plotly_fig,
    switch_to_page,
)

MODEL_OPTIONS = {
    "all": "Bandingkan Semua (Rekomendasi: Model Terbaik)",
    "xgb": "XGBoost",
    "rf": "Random Forest",
    "knn": "K-Nearest Neighbors (KNN)",
}


def _init_form_state() -> None:
    """Menginisialisasi state form dan menyinkronkan nilai ke widget bila diminta."""
    if "patient_form" not in st.session_state:
        st.session_state["patient_form"] = dict(DEFAULT_PATIENT_DATA)
    if "selected_model" not in st.session_state:
        st.session_state["selected_model"] = "all"
    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []

    need_sync = st.session_state.pop("_sync_form_widgets", False) or "w_gender" not in st.session_state
    if need_sync:
        data = st.session_state["patient_form"]
        st.session_state["w_gender"] = data["gender"]
        st.session_state["w_age_slider"] = int(round(float(data["age"])))
        st.session_state["w_age_num"] = float(data["age"])
        st.session_state["w_ever_married"] = data["ever_married"]
        st.session_state["w_Residence_type"] = data["Residence_type"]
        st.session_state["w_work_type"] = data["work_type"]
        st.session_state["w_hypertension"] = int(data["hypertension"])
        st.session_state["w_heart_disease"] = int(data["heart_disease"])
        st.session_state["w_avg_glucose_level"] = float(data["avg_glucose_level"])
        st.session_state["w_bmi"] = float(data["bmi"])
        st.session_state["w_smoking_status"] = data["smoking_status"]
        if "w_height_cm" not in st.session_state:
            st.session_state["w_height_cm"] = 165.0
        if "w_weight_kg" not in st.session_state:
            st.session_state["w_weight_kg"] = round(float(data["bmi"]) * (1.65**2), 1)
        st.session_state["w_model"] = st.session_state.get("selected_model", "all")


def _apply_preset(preset_data: Dict[str, Any]) -> None:
    """Menerapkan data preset contoh ke session_state lalu menyinkronkan widget."""
    st.session_state["patient_form"] = dict(preset_data)
    st.session_state["w_weight_kg"] = round(
        float(preset_data["bmi"]) * ((st.session_state.get("w_height_cm", 165.0) / 100.0) ** 2),
        1,
    )
    st.session_state["_sync_form_widgets"] = True
    st.rerun()


def _render_badge_line(label: str, level: str, icon: str) -> None:
    cls_map = {"low": "ss-badge-low", "medium": "ss-badge-medium", "high": "ss-badge-high"}
    cls = cls_map.get(level, "ss-badge-medium")
    st.markdown(
        f'<span class="ss-badge {cls}">{icon} {label}</span>',
        unsafe_allow_html=True,
    )


def render() -> None:
    _init_form_state()
    render_topbar()

    render_page_header(
        "Prediksi",
        "Risiko Stroke",
        "Masukkan data medis dan gaya hidup untuk memperkirakan persentase risiko stroke.",
        icon="heart-pulse",
        accent="#0F9D8A",
    )

    # Panel Panduan Pengisian
    with st.expander("📖 Panduan Pengisian & Kriteria Semua Field", expanded=False):
        st.markdown(get_fields_markdown_summary())

    # Tombol Preset Contoh Data & Reset
    with st.container(border=True):
        st.markdown("**⚡ Isi Contoh Data Cepat (Preset) atau Reset:**")
        p_cols = st.columns([1.2, 1.3, 1.3, 0.8])
        preset_names = list(PATIENT_PRESETS.keys())
        for idx, pname in enumerate(preset_names):
            with p_cols[idx]:
                if st.button(
                    pname,
                    key=f"preset_{idx}",
                    help=PATIENT_PRESETS[pname]["description"],
                    width="stretch",
                ):
                    _apply_preset(PATIENT_PRESETS[pname]["data"])
        with p_cols[3]:
            if st.button("🔄 Reset", key="reset_form_btn", width="stretch"):
                st.session_state["last_prediction"] = None
                _apply_preset(DEFAULT_PATIENT_DATA)

    col_form, col_res = st.columns([1.15, 1.0], gap="large")

    # ======================== KOLOM KIRI: FORM INPUT ========================
    with col_form:
        with st.form("stroke_prediction_form", border=False):
            # --- A. Data Demografis ---
            with st.container(border=True):
                st.markdown("#### A. Data Demografis")

                cfg_g = FIELDS_CONFIG["gender"]
                gender_val = st.selectbox(
                    f"{cfg_g['icon']} {cfg_g['label']}",
                    options=list(cfg_g["options"].keys()),
                    format_func=lambda k: cfg_g["options"][k],
                    help=cfg_g["help"],
                    key="w_gender",
                )
                st.caption(cfg_g["helper"])

                cfg_age = FIELDS_CONFIG["age"]
                c_age1, c_age2 = st.columns([1.6, 1])
                with c_age1:
                    age_slider = st.slider(
                        f"{cfg_age['icon']} {cfg_age['label']} (Slider)",
                        min_value=int(cfg_age["min"]),
                        max_value=int(cfg_age["max"]),
                        step=1,
                        help=cfg_age["help"],
                        key="w_age_slider",
                    )
                with c_age2:
                    age_num = st.number_input(
                        "Angka Usia",
                        min_value=float(cfg_age["min"]),
                        max_value=float(cfg_age["max"]),
                        step=1.0,
                        help="Anda dapat mengetik angka usia langsung atau menggeser slider di kiri.",
                        key="w_age_num",
                    )
                st.caption(cfg_age["helper"])

                c_dem1, c_dem2 = st.columns(2)
                with c_dem1:
                    cfg_m = FIELDS_CONFIG["ever_married"]
                    married_val = st.selectbox(
                        f"{cfg_m['icon']} {cfg_m['label']}",
                        options=list(cfg_m["options"].keys()),
                        format_func=lambda k: cfg_m["options"][k],
                        help=cfg_m["help"],
                        key="w_ever_married",
                    )
                    st.caption(cfg_m["helper"])

                with c_dem2:
                    cfg_r = FIELDS_CONFIG["Residence_type"]
                    residence_val = st.selectbox(
                        f"{cfg_r['icon']} {cfg_r['label']}",
                        options=list(cfg_r["options"].keys()),
                        format_func=lambda k: cfg_r["options"][k],
                        help=cfg_r["help"],
                        key="w_Residence_type",
                    )
                    st.caption(cfg_r["helper"])

                cfg_w = FIELDS_CONFIG["work_type"]
                work_val = st.selectbox(
                    f"{cfg_w['icon']} {cfg_w['label']}",
                    options=list(cfg_w["options"].keys()),
                    format_func=lambda k: cfg_w["options"][k],
                    help=cfg_w["help"],
                    key="w_work_type",
                )
                st.caption(cfg_w["helper"])

            # --- B. Rekam Medis ---
            with st.container(border=True):
                st.markdown("#### B. Rekam Medis")

                c_med1, c_med2 = st.columns(2)
                with c_med1:
                    cfg_hyp = FIELDS_CONFIG["hypertension"]
                    hyp_val = st.radio(
                        f"{cfg_hyp['icon']} {cfg_hyp['label']}",
                        options=[0, 1],
                        format_func=lambda k: cfg_hyp["options"][k],
                        help=cfg_hyp["help"],
                        horizontal=True,
                        key="w_hypertension",
                    )
                    st.caption(cfg_hyp["helper"])

                with c_med2:
                    cfg_hd = FIELDS_CONFIG["heart_disease"]
                    hd_val = st.radio(
                        f"{cfg_hd['icon']} {cfg_hd['label']}",
                        options=[0, 1],
                        format_func=lambda k: cfg_hd["options"][k],
                        help=cfg_hd["help"],
                        horizontal=True,
                        key="w_heart_disease",
                    )
                    st.caption(cfg_hd["helper"])

                cfg_glu = FIELDS_CONFIG["avg_glucose_level"]
                glu_val = st.number_input(
                    f"{cfg_glu['icon']} {cfg_glu['label']}",
                    min_value=float(cfg_glu["min"]),
                    max_value=float(cfg_glu["max"]),
                    step=float(cfg_glu["step"]),
                    help=cfg_glu["help"],
                    key="w_avg_glucose_level",
                )
                g_lbl, g_lvl, g_ico = get_glucose_status(float(glu_val))
                _render_badge_line(f"Status Glukosa: {g_lbl}", g_lvl, g_ico)
                st.caption(cfg_glu["helper"])

                cfg_bmi = FIELDS_CONFIG["bmi"]
                st.markdown(f"**{cfg_bmi['icon']} {cfg_bmi['label']}**")
                use_calc = st.toggle(
                    "🧮 Hitung BMI otomatis dari Tinggi (cm) & Berat (kg)",
                    value=False,
                    help="Aktifkan untuk menghitung BMI otomatis dari tinggi dan berat badan saat tombol Hitung Risiko ditekan.",
                    key="w_bmi_calc_mode",
                )
                tab_direct, tab_calc = st.tabs(["Isi BMI Langsung", "Tinggi & Berat Badan"])
                with tab_direct:
                    bmi_direct = st.number_input(
                        "Nilai BMI (kg/m²)",
                        min_value=float(cfg_bmi["min"]),
                        max_value=float(cfg_bmi["max"]),
                        step=float(cfg_bmi["step"]),
                        help=cfg_bmi["help"],
                        key="w_bmi",
                    )
                with tab_calc:
                    cb1, cb2 = st.columns(2)
                    with cb1:
                        height_cm = st.number_input(
                            "Tinggi Badan (cm)",
                            min_value=80.0,
                            max_value=230.0,
                            step=1.0,
                            key="w_height_cm",
                        )
                    with cb2:
                        weight_kg = st.number_input(
                            "Berat Badan (kg)",
                            min_value=15.0,
                            max_value=250.0,
                            step=0.5,
                            key="w_weight_kg",
                        )
                    st.caption("Jika toggle kalkulator aktif, BMI = Berat (kg) / (Tinggi (m))² dihitung otomatis.")

                active_bmi = (
                    round(float(weight_kg) / ((float(height_cm) / 100.0) ** 2), 1)
                    if use_calc and height_cm > 0
                    else float(bmi_direct)
                )
                if 10.0 <= active_bmi <= 70.0:
                    b_lbl, b_lvl, b_ico = get_bmi_status(active_bmi)
                    _render_badge_line(f"Status BMI ({active_bmi:.1f}): {b_lbl}", b_lvl, b_ico)
                else:
                    _render_badge_line(
                        f"BMI hasil hitungan ({active_bmi:.1f}) di luar rentang 10–70 kg/m²",
                        "high",
                        "⚠️",
                    )
                st.caption(cfg_bmi["helper"])

            # --- C. Gaya Hidup & Model ---
            with st.container(border=True):
                st.markdown("#### C. Gaya Hidup & Pilihan Model")
                cfg_smk = FIELDS_CONFIG["smoking_status"]
                smoking_val = st.selectbox(
                    f"{cfg_smk['icon']} {cfg_smk['label']}",
                    options=list(cfg_smk["options"].keys()),
                    format_func=lambda k: cfg_smk["options"][k],
                    help=cfg_smk["help"],
                    key="w_smoking_status",
                )
                st.caption(cfg_smk["helper"])

                selected_model = st.selectbox(
                    "🤖 Pilih Model Prediksi",
                    options=list(MODEL_OPTIONS.keys()),
                    format_func=lambda k: MODEL_OPTIONS[k],
                    help="Pilih 'Bandingkan Semua' untuk memakai model terbaik sekaligus melihat perbandingan ketiganya.",
                    key="w_model",
                )

            submitted = st.form_submit_button(
                "🔍 Hitung Risiko",
                type="primary",
                width="stretch",
            )

        if submitted:
            # Tentukan usia final bila slider atau input angka diubah
            prev_age = float(st.session_state["patient_form"]["age"])
            if abs(float(age_num) - prev_age) > 1e-6:
                final_age = float(age_num)
            elif abs(float(age_slider) - prev_age) > 1e-6:
                final_age = float(age_slider)
            else:
                final_age = float(age_num)

            final_bmi = (
                round(float(weight_kg) / ((float(height_cm) / 100.0) ** 2), 1)
                if use_calc
                else float(bmi_direct)
            )

            candidate_data = {
                "gender": gender_val,
                "age": final_age,
                "hypertension": int(hyp_val),
                "heart_disease": int(hd_val),
                "ever_married": married_val,
                "work_type": work_val,
                "Residence_type": residence_val,
                "avg_glucose_level": float(glu_val),
                "bmi": final_bmi,
                "smoking_status": smoking_val,
            }

            try:
                with st.spinner("Menghitung probabilitas risiko dan faktor SHAP..."):
                    result = predict_risk(candidate_data, model=selected_model)
                st.session_state["patient_form"] = result["patient_data"]
                st.session_state["selected_model"] = selected_model
                st.session_state["last_prediction"] = result
                st.session_state["_sync_form_widgets"] = True

                wib_now = datetime.now(timezone(timedelta(hours=7))).strftime("%H:%M:%S")
                hist = st.session_state.get("prediction_history", [])
                hist.append(
                    {
                        "Waktu": wib_now,
                        "Usia": int(round(result["patient_data"]["age"])),
                        "Glukosa": round(result["patient_data"]["avg_glucose_level"], 1),
                        "BMI": round(result["patient_data"]["bmi"], 1),
                        "Model": result["model_name"],
                        "Risiko (%)": result["risk_percent"],
                        "Level": result["risk_level"],
                    }
                )
                st.session_state["prediction_history"] = hist[-12:]
                st.toast("Prediksi risiko selesai dihitung", icon=":material/check_circle:")
                st.rerun()
            except ValueError as err:
                st.error(f"Validasi input gagal: {err}")
            except Exception:
                st.error(
                    "Terjadi kendala saat menghitung prediksi. Pastikan seluruh nilai berada "
                    "dalam rentang valid lalu coba lagi."
                )

    # ======================== KOLOM KANAN: HASIL PREDIKSI ========================
    with col_res:
        pred = st.session_state.get("last_prediction")
        if not pred:
            with st.container(border=True):
                st.markdown(
                    """
                    <div class="ss-empty-state">
                        <div class="ss-empty-icon">🩺</div>
                        <h3 style="margin-bottom: 6px;">Belum Ada Hasil Prediksi</h3>
                        <p style="opacity: 0.78; margin: 0;">
                            Isi formulir data demografis, rekam medis, dan gaya hidup di sebelah kiri
                            (atau pilih salah satu <b>Contoh Data</b>), lalu klik <b>Hitung Risiko</b>.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            metrics = get_model_metrics()
            best_key = metrics.get("best_model", {}).get("key", "xgb")

            with st.container(border=True):
                st.markdown(
                    card_heading("Hasil Estimasi Risiko Stroke", "heart-pulse", accent="#0F9D8A"),
                    unsafe_allow_html=True,
                )
                pct = float(pred["risk_percent"])
                lvl = str(pred["risk_level"])
                meta = get_risk_meta(lvl)

                c_g, c_txt = st.columns([1.0, 1.2], vertical_alignment="center")
                with c_g:
                    st.markdown(render_ring_gauge_html(pct, lvl), unsafe_allow_html=True)
                with c_txt:
                    st.markdown(f"**Model Aktif:** {pred['model_name']}")
                    st.markdown(f"**Kategori:** Risiko {lvl}")
                    st.caption(meta["summary"])
                st.caption(get_threshold_legend_text())

            # Perbandingan Probabilitas Ketiga Model
            with st.container(border=True):
                st.markdown(
                    card_heading("Perbandingan Probabilitas 3 Model", "bar-chart", accent="#0284C7"),
                    unsafe_allow_html=True,
                )
                all_pct = pred["all_models_percent"]
                labels = [
                    "KNN",
                    "Random Forest",
                    "XGBoost" + (" (Terbaik)" if best_key == "xgb" else ""),
                ]
                vals = [all_pct["knn"], all_pct["rf"], all_pct["xgb"]]
                fig_cmp = go.Figure(
                    data=[
                        go.Bar(
                            x=labels,
                            y=vals,
                            marker_color=[COLOR_AMBER, COLOR_NON_STROKE, COLOR_INDIGO],
                            text=[format_id_pct(v, 1) for v in vals],
                            textposition="auto",
                        )
                    ]
                )
                fig_cmp.update_layout(yaxis_title="Risiko (%)", yaxis_range=[0, max(35, max(vals) + 8)])
                style_plotly_fig(fig_cmp, height=225, show_legend=False)
                st.plotly_chart(fig_cmp, width="stretch", config={"displayModeBar": False}, key="pred_cmp")

            # Waterfall / Bar Kontribusi Faktor (SHAP)
            with st.container(border=True):
                st.markdown(
                    card_heading("Kontribusi Faktor Pasien (SHAP)", "zap", accent="#6366F1"),
                    unsafe_allow_html=True,
                )
                factors = pred.get("top_factors", [])
                if factors:
                    f_rev = list(reversed(factors))
                    fig_wf = go.Figure(
                        data=[
                            go.Bar(
                                y=[f["label"] for f in f_rev],
                                x=[f["impact"] for f in f_rev],
                                orientation="h",
                                marker_color=[
                                    COLOR_STROKE if f["impact"] > 0 else COLOR_NON_STROKE
                                    for f in f_rev
                                ],
                                text=[f"{f['impact']:+.3f}" for f in f_rev],
                                textposition="auto",
                            )
                        ]
                    )
                    fig_wf.update_layout(xaxis_title="Dampak SHAP (Log-Odds)")
                    style_plotly_fig(fig_wf, height=230, show_legend=False)
                    st.plotly_chart(fig_wf, width="stretch", config={"displayModeBar": False}, key="pred_wf")

                for factor in factors:
                    sign_txt = "↑ Meningkatkan" if factor["direction"] == "meningkatkan" else (
                        "↓ Menurunkan" if factor["direction"] == "menurunkan" else "• Netral"
                    )
                    st.markdown(
                        f"**{factor['label']}** (`{factor['value_display']}`) · *{sign_txt}*  \n"
                        f"<span style='font-size:0.84rem; opacity:0.85;'>{factor['explanation']}</span>",
                        unsafe_allow_html=True,
                    )

            # Visualisasi Lanjutan & What-If Langsung dalam Tabs (hemat waktu muat)
            tab_prof, tab_whatif, tab_hist = st.tabs(
                ["Profil vs Populasi", "Kurva Usia & What-If", "Riwayat Sesi"]
            )
            pdata = pred["patient_data"]

            with tab_prof:
                summary_pop = get_summary()
                df_pop = load_eda_dataframe()

                # Radar Profil Pasien vs Rata-rata Populasi
                smoke_score_p = 1.0 if pdata["smoking_status"] == "smokes" else (0.5 if pdata["smoking_status"] == "formerly smoked" else 0.0)
                smoke_score_pop = float((df_pop["smoking_status"] == "smokes").mean() + 0.5 * (df_pop["smoking_status"] == "formerly smoked").mean())
                cats_r = ["Usia", "Glukosa", "BMI", "Hipertensi", "Jantung", "Merokok"]
                p_vals = [
                    min(1.0, float(pdata["age"]) / 85.0),
                    min(1.0, float(pdata["avg_glucose_level"]) / 280.0),
                    min(1.0, float(pdata["bmi"]) / 55.0),
                    float(pdata["hypertension"]),
                    float(pdata["heart_disease"]),
                    smoke_score_p,
                ]
                pop_vals = [
                    min(1.0, float(summary_pop["avg_age"]) / 85.0),
                    min(1.0, float(summary_pop["avg_glucose"]) / 280.0),
                    min(1.0, float(summary_pop["avg_bmi"]) / 55.0),
                    float(df_pop["hypertension"].mean()),
                    float(df_pop["heart_disease"].mean()),
                    smoke_score_pop,
                ]
                fig_rad_p = go.Figure()
                fig_rad_p.add_trace(
                    go.Scatterpolar(
                        r=pop_vals + [pop_vals[0]],
                        theta=cats_r + [cats_r[0]],
                        fill="toself",
                        fillcolor="rgba(148,163,184,0.18)",
                        line=dict(color="#94A3B8", width=2, dash="dash"),
                        name="Rata-rata Populasi",
                    )
                )
                fig_rad_p.add_trace(
                    go.Scatterpolar(
                        r=p_vals + [p_vals[0]],
                        theta=cats_r + [cats_r[0]],
                        fill="toself",
                        fillcolor="rgba(20,184,166,0.22)",
                        line=dict(color=COLOR_NON_STROKE, width=2.5),
                        name="Profil Pasien",
                    )
                )
                fig_rad_p.update_layout(
                    polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(visible=True, range=[0, 1]))
                )
                style_plotly_fig(fig_rad_p, height=265)
                st.plotly_chart(fig_rad_p, width="stretch", config={"displayModeBar": False}, key="pred_rad")

                # Penanda Posisi pada Distribusi Populasi
                pos_metric = st.selectbox(
                    "Lihat posisi Anda pada distribusi:",
                    options=["age", "avg_glucose_level", "bmi"],
                    format_func=lambda k: {"age": "Usia (Tahun)", "avg_glucose_level": "Kadar Glukosa (mg/dL)", "bmi": "BMI (kg/m²)"}[k],
                    key="pred_pos_metric",
                )
                series_pop = df_pop[pos_metric].dropna()
                user_val = float(pdata[pos_metric])
                pctile = float((series_pop <= user_val).mean() * 100.0)
                fig_pos = go.Figure(
                    data=[
                        go.Histogram(
                            x=series_pop,
                            nbinsx=28,
                            marker_color="rgba(6, 182, 212, 0.55)",
                            name="Populasi",
                        )
                    ]
                )
                fig_pos.add_vline(
                    x=user_val,
                    line_width=2.5,
                    line_dash="dash",
                    line_color=COLOR_STROKE,
                    annotation_text=f"Anda ({format_id_num(user_val, 1)})",
                    annotation_position="top right",
                )
                style_plotly_fig(fig_pos, height=225, show_legend=False)
                st.plotly_chart(fig_pos, width="stretch", config={"displayModeBar": False}, key="pred_pos")
                st.caption(f"Nilai Anda berada pada persentil ke-{format_id_num(pctile, 0)} dari {format_id_int(len(series_pop))} data terukur.")

            with tab_whatif:
                # Kurva Risiko Menurut Usia (batch predict_proba agar instan tanpa hitung ulang SHAP)
                ages_grid = list(range(20, 86, 5))
                grid_rows = []
                for ag in ages_grid:
                    tmp = dict(pdata)
                    tmp["age"] = float(ag)
                    grid_rows.append(tmp)
                df_grid = pd.DataFrame(grid_rows)[ALL_FEATURES]
                active_clf = load_models()[pred["model"]]
                age_risks = [round(float(p) * 100.0, 1) for p in active_clf.predict_proba(df_grid)[:, 1]]
                fig_age_pd = go.Figure()
                fig_age_pd.add_trace(
                    go.Scatter(
                        x=ages_grid,
                        y=age_risks,
                        mode="lines+markers",
                        name="Kurva Risiko Usia",
                        line=dict(color=COLOR_INDIGO, width=2.8, shape="spline"),
                    )
                )
                fig_age_pd.add_trace(
                    go.Scatter(
                        x=[pdata["age"]],
                        y=[pct],
                        mode="markers",
                        name="Posisi Anda",
                        marker=dict(size=12, color=COLOR_STROKE, line=dict(color="#FFFFFF", width=2)),
                    )
                )
                fig_age_pd.update_layout(xaxis_title="Usia (Tahun)", yaxis_title="Estimasi Risiko (%)")
                style_plotly_fig(fig_age_pd, height=225)
                st.plotly_chart(fig_age_pd, width="stretch", config={"displayModeBar": False}, key="pred_age_pd")

                st.markdown("**Simulasi What-If Interaktif**")
                wi_glu = st.slider(
                    "Simulasi Kadar Glukosa (mg/dL)",
                    min_value=55.0,
                    max_value=280.0,
                    value=float(pdata["avg_glucose_level"]),
                    step=1.0,
                    key="wi_slider_glu",
                )
                wi_bmi = st.slider(
                    "Simulasi BMI (kg/m²)",
                    min_value=14.0,
                    max_value=55.0,
                    value=float(pdata["bmi"]),
                    step=0.5,
                    key="wi_slider_bmi",
                )
                wi_smoke = st.selectbox(
                    "Simulasi Status Merokok",
                    options=["never smoked", "formerly smoked", "smokes", "Unknown"],
                    index=["never smoked", "formerly smoked", "smokes", "Unknown"].index(pdata["smoking_status"]),
                    format_func=lambda k: FIELDS_CONFIG["smoking_status"]["options"][k],
                    key="wi_select_smoke",
                )
                wi_res = whatif_simulation(
                    pdata,
                    {"avg_glucose_level": wi_glu, "bmi": wi_bmi, "smoking_status": wi_smoke},
                    model=pred["model"],
                )
                diff = wi_res["diff_percent"]
                diff_col = "#22C55E" if diff < 0 else ("#EF4444" if diff > 0 else "#64748B")
                diff_arrow = "↓" if diff < 0 else ("↑" if diff > 0 else "=")
                st.markdown(
                    f"Sebelum: **{format_id_pct(wi_res['before_percent'], 1)}** → "
                    f"Sesudah: **{format_id_pct(wi_res['after_percent'], 1)}** "
                    f"<span style='color:{diff_col}; font-weight:700;'>({diff_arrow} {format_id_pct(abs(diff), 1)})</span>",
                    unsafe_allow_html=True,
                )
                fig_wi_live = go.Figure(
                    data=[
                        go.Bar(
                            x=["Sebelum", "Sesudah"],
                            y=[wi_res["before_percent"], wi_res["after_percent"]],
                            marker_color=[COLOR_STROKE if diff < 0 else COLOR_AMBER, COLOR_NON_STROKE],
                            text=[format_id_pct(wi_res["before_percent"], 1), format_id_pct(wi_res["after_percent"], 1)],
                            textposition="auto",
                        )
                    ]
                )
                fig_wi_live.update_layout(yaxis_title="Risiko (%)")
                style_plotly_fig(fig_wi_live, height=195, show_legend=False)
                st.plotly_chart(fig_wi_live, width="stretch", config={"displayModeBar": False}, key="pred_wi_live")

            with tab_hist:
                hist_list = st.session_state.get("prediction_history", [])
                if not hist_list:
                    st.caption("Belum ada riwayat prediksi di sesi ini.")
                else:
                    df_hist = pd.DataFrame(hist_list)
                    fig_hist_line = go.Figure(
                        data=[
                            go.Scatter(
                                x=df_hist["Waktu"],
                                y=df_hist["Risiko (%)"],
                                mode="lines+markers",
                                line=dict(color=COLOR_SKY, width=2.5),
                                marker=dict(size=8, color=COLOR_NON_STROKE),
                            )
                        ]
                    )
                    fig_hist_line.update_layout(yaxis_title="Risiko (%)")
                    style_plotly_fig(fig_hist_line, height=200, show_legend=False)
                    st.plotly_chart(fig_hist_line, width="stretch", config={"displayModeBar": False}, key="pred_hist_line")
                    st.dataframe(df_hist, hide_index=True, width="stretch")
                    st.caption("Disimpan sementara di memori sesi browser (`st.session_state`), tidak di server.")

            # CTA ke Chatbot + Disclaimer
            if st.button(
                "Tanya Asisten tentang hasil ini",
                icon=":material/chat:",
                type="primary",
                width="stretch",
            ):
                st.session_state["chat_pending_prompt"] = (
                    "Jelaskan hasil prediksi risiko stroke saya saat ini dan faktor yang paling memengaruhinya."
                )
                switch_to_page("assistant")

            st.info(
                "**Disclaimer:** Hasil ini bukan diagnosis medis, hanya alat bantu edukasi "
                "dan penelitian. Konsultasikan dengan tenaga medis untuk evaluasi kesehatan Anda."
            )

    render_footer()
