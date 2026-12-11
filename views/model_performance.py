"""Halaman Performa Model — Perbandingan KNN, Random Forest, XGBoost, Kurva & SHAP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.risk import format_id_num
from src.evaluate import get_chart_data, get_model_metrics
from views.icons import card_heading
from views.ui_components import (
    COLOR_AMBER,
    COLOR_INDIGO,
    COLOR_NON_STROKE,
    COLOR_SKY,
    COLOR_STROKE,
    render_footer,
    render_page_header,
    render_topbar,
    style_plotly_fig,
)

MODEL_COLORS = {
    "knn": COLOR_AMBER,
    "rf": COLOR_NON_STROKE,
    "xgb": COLOR_INDIGO,
}


def render() -> None:
    render_topbar()
    render_page_header(
        "Performa",
        "Model ML",
        "Bandingkan keandalan K-Nearest Neighbors, Random Forest, dan XGBoost pada test set.",
        icon="trending-up",
        accent="#6366F1",
    )

    metrics = get_model_metrics()
    charts = get_chart_data()
    models_dict = metrics.get("models", {})
    best = metrics.get("best_model", {})

    # Banner Model Terbaik + Catatan Metrik Imbalanced
    c_best, c_note = st.columns([1.3, 1])
    with c_best:
        with st.container(border=True):
            st.markdown(
                card_heading(f"Model Terbaik Otomatis: {best.get('name', '-')}", "award", accent="#6366F1"),
                unsafe_allow_html=True,
            )
            st.caption(f"Kriteria seleksi: {best.get('selection_criterion', '-')}")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("ROC-AUC", format_id_num(best.get("roc_auc", 0), 4))
            k2.metric("PR-AUC", format_id_num(best.get("pr_auc", 0), 4))
            k3.metric("F1 (Positif)", format_id_num(best.get("f1", 0), 4))
            k4.metric("Recall", format_id_num(best.get("recall", 0), 4))

    with c_note:
        with st.container(border=True):
            st.markdown(
                card_heading("Mengapa Bukan Accuracy?", "shield-alert", accent="#F59E0B"),
                unsafe_allow_html=True,
            )
            st.write(
                "Karena kelas positif stroke hanya **~4,9%**, model yang selalu menebak "
                "*'Tidak Stroke'* tetap meraih **Accuracy ~95,1%** namun **Recall = 0%**. "
                "Oleh sebab itu, **ROC-AUC**, **PR-AUC**, **Recall**, dan **F1-Score** "
                "dijadikan tolok ukur utama."
            )

    # Mini Gauge Metrik Utama Tiap Model + Grouped Bar Chart Perbandingan Metrik
    mg_cols = st.columns(3, gap="large")
    for idx, (m_key, m_val) in enumerate(models_dict.items()):
        accent_m = MODEL_COLORS.get(m_key, COLOR_INDIGO)
        with mg_cols[idx]:
            with st.container(border=True):
                st.markdown(
                    card_heading(m_val["name"], "cpu", accent=accent_m),
                    unsafe_allow_html=True,
                )
                g1, g2, g3 = st.columns(3)
                g1.metric("ROC-AUC", format_id_num(m_val["roc_auc"], 3))
                g2.metric("Recall", format_id_num(m_val["recall"], 3))
                g3.metric("F1-Score", format_id_num(m_val["f1"], 3))

    with st.container(border=True):
        st.markdown(
            card_heading("Perbandingan Metrik Berkelompok (3 Model)", "bar-chart", accent="#6366F1"),
            unsafe_allow_html=True,
        )
        metric_names = [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("f1", "F1-Score"), ("recall", "Recall"), ("precision", "Precision")]
        fig_grp = go.Figure()
        for m_key, m_val in models_dict.items():
            fig_grp.add_trace(
                go.Bar(
                    name=m_val["name"],
                    x=[lbl for _, lbl in metric_names],
                    y=[float(m_val.get(mk, 0)) for mk, _ in metric_names],
                    marker_color=MODEL_COLORS.get(m_key, COLOR_INDIGO),
                    text=[format_id_num(float(m_val.get(mk, 0)), 2) for mk, _ in metric_names],
                    textposition="auto",
                )
            )
        fig_grp.update_layout(barmode="group", yaxis_range=[0, 1.05], yaxis_title="Skor (0–1)")
        style_plotly_fig(fig_grp, height=280)
        st.plotly_chart(fig_grp, width="stretch", key="mp_grp")

    # Tabel Perbandingan 3 Model
    with st.container(border=True):
        st.markdown("#### 📋 Tabel Perbandingan Performa Test Set (Terkalibrasi)")
        rows = []
        for m_key, m in models_dict.items():
            rows.append(
                {
                    "Model": m["name"] + (" ⭐" if m_key == best.get("key") else ""),
                    "Strategi Menang": m["winning_strategy_label"],
                    "Kalibrasi": m["calibration_method"],
                    "ROC-AUC": m["roc_auc"],
                    "PR-AUC": m["pr_auc"],
                    "F1": m["f1"],
                    "Recall": m["recall"],
                    "Precision": m["precision"],
                    "Accuracy": m["accuracy"],
                    "Brier Score": m["brier_score"],
                    "Threshold Opt": m["optimal_threshold"],
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "Threshold optimal ditentukan hanya dari data latih (out-of-fold CV) untuk menyeimbangkan "
            "Precision dan Recall kelas stroke tanpa menyentuh test set."
        )

    # Perbandingan Strategi Imbalance (SMOTE vs Class Weight / Scale Pos Weight)
    with st.expander("🔍 Lihat Perbandingan Strategi Imbalance (SMOTE vs Pembobotan Kelas)", expanded=False):
        strat_rows = []
        for m_key, comp in metrics.get("strategy_comparisons", {}).items():
            win = comp.get("winning_strategy")
            for s_key, s_val in comp.get("strategies", {}).items():
                strat_rows.append(
                    {
                        "Model": models_dict[m_key]["name"],
                        "Strategi": s_val["label"] + (" ✅" if s_key == win else ""),
                        "CV ROC-AUC": s_val["cv_roc_auc"],
                        "CV F1": s_val["cv_f1"],
                        "CV Recall": s_val["cv_recall"],
                        "Test ROC-AUC (Raw)": s_val["test_roc_auc_uncalibrated"],
                        "Test PR-AUC (Raw)": s_val["test_pr_auc_uncalibrated"],
                    }
                )
        st.dataframe(pd.DataFrame(strat_rows), hide_index=True, width="stretch")

    # Kurva ROC & Precision-Recall Gabungan
    col_roc, col_pr = st.columns(2)
    with col_roc:
        with st.container(border=True, key="mp_card_dark_roc"):
            st.markdown("#### 📈 ROC Curve Gabungan")
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Acak (AUC = 0.50)",
                    line=dict(dash="dash", color="rgba(226,232,240,0.45)"),
                )
            )
            roc_dark_colors = {"knn": COLOR_AMBER, "rf": COLOR_NON_STROKE, "xgb": COLOR_SKY}
            for m_key, cdata in charts.get("roc_curves", {}).items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=cdata["fpr"],
                        y=cdata["tpr"],
                        mode="lines",
                        name=f"{models_dict[m_key]['name']} (AUC={cdata['auc']:.3f})",
                        line=dict(width=2.8, color=roc_dark_colors.get(m_key, COLOR_SKY)),
                    )
                )
            fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
            style_plotly_fig(fig_roc, height=360, force_dark=True)
            st.plotly_chart(fig_roc, width="stretch", key="mp_roc")
            st.caption("Kurva semakin mendekati sudut kiri atas menandakan pemisahan kelas positif yang lebih baik.")

    with col_pr:
        with st.container(border=True):
            st.markdown("#### 🎯 Precision-Recall Curve Gabungan")
            fig_pr = go.Figure()
            for m_key, cdata in charts.get("pr_curves", {}).items():
                fig_pr.add_trace(
                    go.Scatter(
                        x=cdata["recall"],
                        y=cdata["precision"],
                        mode="lines",
                        name=f"{models_dict[m_key]['name']} (PR-AUC={cdata['pr_auc']:.3f})",
                        line=dict(width=2.6, color=MODEL_COLORS.get(m_key, COLOR_INDIGO)),
                    )
                )
            fig_pr.update_layout(xaxis_title="Recall", yaxis_title="Precision")
            style_plotly_fig(fig_pr, height=360)
            st.plotly_chart(fig_pr, width="stretch", key="mp_pr")
            st.caption("PR-AUC sangat informatif untuk data imbalanced karena berfokus pada kualitas prediksi kelas stroke.")

    # Confusion Matrix Ketiga Model (Heatmap Beranotasi Berdampingan)
    with st.container(border=True):
        st.markdown(
            card_heading("Confusion Matrix Ketiga Model (Test Set 1.022 Pasien)", "layers", accent="#8B5CF6"),
            unsafe_allow_html=True,
        )
        cm_cols = st.columns(3, gap="medium")
        for idx, (m_key, m_val) in enumerate(models_dict.items()):
            cm = m_val["confusion_matrix"]
            z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
            with cm_cols[idx]:
                fig_cm = go.Figure(
                    data=go.Heatmap(
                        z=z,
                        x=["Pred: 0", "Pred: 1"],
                        y=["Akt: 0", "Akt: 1"],
                        text=[[f"TN: {cm['tn']}", f"FP: {cm['fp']}"], [f"FN: {cm['fn']}", f"TP: {cm['tp']}"]],
                        texttemplate="%{text}",
                        colorscale=[[0, "rgba(20,184,166,0.22)"], [1, "rgba(99,102,241,0.85)"]],
                        showscale=False,
                    )
                )
                fig_cm.update_layout(title=m_val["name"].replace("K-Nearest Neighbors (KNN)", "KNN"))
                style_plotly_fig(fig_cm, height=250, show_legend=False)
                st.plotly_chart(fig_cm, width="stretch", config={"displayModeBar": False}, key=f"mp_cm_{m_key}")
                st.caption(f"Threshold {format_id_num(m_val['optimal_threshold'], 3)} · TP={cm['tp']}, FN={cm['fn']}")

    # Calibration Curve
    with st.container(border=True):
        st.markdown(
            card_heading("Calibration Curve (Keandalan Probabilitas)", "target", accent="#0F9D8A"),
            unsafe_allow_html=True,
        )
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Kalibrasi Sempurna",
                line=dict(dash="dash", color="rgba(148,163,184,0.6)"),
            )
        )
        for m_key, cal_data in charts.get("calibration_curves", {}).items():
            cal = cal_data["calibrated"]
            fig_cal.add_trace(
                go.Scatter(
                    x=cal["mean_predicted_prob"],
                    y=cal["fraction_of_positives"],
                    mode="lines+markers",
                    name=f"{models_dict[m_key]['name']} (Brier={format_id_num(models_dict[m_key]['brier_score'], 4)})",
                    line=dict(width=2.4, color=MODEL_COLORS.get(m_key, COLOR_INDIGO)),
                )
            )
        fig_cal.update_layout(
            xaxis_title="Rata-rata Probabilitas Prediksi",
            yaxis_title="Proporsi Kasus Aktual",
        )
        style_plotly_fig(fig_cal, height=340)
        st.plotly_chart(fig_cal, width="stretch", key="mp_cal")
        st.caption(
            "Garis yang mendekati diagonal menunjukkan estimasi persentase risiko selaras dengan kejadian nyata."
        )

    # Feature Importance & SHAP Summary
    col_fi, col_shap = st.columns(2)
    with col_fi:
        with st.container(border=True):
            st.markdown("#### 🌲 Feature Importance (Random Forest vs XGBoost)")
            fi_choice = st.radio(
                "Sumber Importance",
                options=["xgb", "rf"],
                format_func=lambda x: "XGBoost" if x == "xgb" else "Random Forest",
                horizontal=True,
            )
            fi_list = charts.get("feature_importance", {}).get(fi_choice, [])[:10]
            df_fi = pd.DataFrame(fi_list).iloc[::-1]
            fig_fi = go.Figure(
                data=[
                    go.Bar(
                        x=df_fi["importance"],
                        y=df_fi["feature"],
                        orientation="h",
                        marker_color=COLOR_NON_STROKE if fi_choice == "rf" else COLOR_INDIGO,
                    )
                ]
            )
            fig_fi.update_layout(xaxis_title="Skor Importance")
            style_plotly_fig(fig_fi, height=340, show_legend=False)
            st.plotly_chart(fig_fi, width="stretch", key="mp_fi")
            st.caption("Menunjukkan seberapa sering/berpengaruh tiap fitur dalam pembentukan pohon keputusan.")

    with col_shap:
        with st.container(border=True, key="mp_card_dark_shap"):
            st.markdown("#### 🧠 SHAP Summary Plot (XGBoost)")
            beeswarm = charts.get("shap_summary", {}).get("beeswarm_top10", [])
            fig_shap = go.Figure()
            rng = np.random.default_rng(42)
            for idx, item in enumerate(reversed(beeswarm)):
                y_jitter = idx + rng.uniform(-0.22, 0.22, size=len(item["shap_values"]))
                fig_shap.add_trace(
                    go.Scatter(
                        x=item["shap_values"],
                        y=y_jitter,
                        mode="markers",
                        name=item["feature"],
                        marker=dict(
                            size=5.5,
                            opacity=0.78,
                            color=item["norm_feature_values"],
                            colorscale=[[0, COLOR_NON_STROKE], [0.5, COLOR_SKY], [1, COLOR_STROKE]],
                            showscale=(idx == 0),
                            colorbar=dict(title="Nilai Fitur", thickness=10) if idx == 0 else None,
                        ),
                        hovertemplate=f"<b>{item['feature']}</b><br>SHAP: %{{x:.3f}}<extra></extra>",
                    )
                )
            fig_shap.update_layout(
                xaxis_title="Nilai SHAP (Dampak ke Log-Odds Risiko)",
                yaxis=dict(
                    tickmode="array",
                    tickvals=list(range(len(beeswarm))),
                    ticktext=[item["feature"] for item in reversed(beeswarm)],
                ),
            )
            style_plotly_fig(fig_shap, height=380, show_legend=False, force_dark=True)
            st.plotly_chart(fig_shap, width="stretch", key="mp_shap")
            st.caption(
                "Titik ke kanan mendorong risiko naik; warna merah menandakan nilai fitur tinggi (mis. usia lanjut / glukosa tinggi)."
            )

    render_footer()
